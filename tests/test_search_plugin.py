from __future__ import annotations

import asyncio
import importlib
import io
import json
import sys
import threading
import time
import tomllib
import types
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest

_ROOT = Path(__file__).resolve().parents[1]


class _FakeResponse:
    def __init__(self, body: bytes | dict[str, Any]) -> None:
        if isinstance(body, dict):
            self._body = json.dumps(body).encode("utf-8")
        else:
            self._body = body

    def read(self, n: int = -1) -> bytes:
        return self._body if n < 0 else self._body[:n]

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *args: Any) -> None:
        return None


def _purge_search_modules() -> None:
    for name in list(sys.modules):
        if name == "hermes_venice_search" or name.startswith("hermes_venice_search."):
            sys.modules.pop(name, None)


@pytest.fixture
def search_plugin(monkeypatch: pytest.MonkeyPatch):
    """Import ``hermes_venice_search`` against minimal Hermes stubs and mocked HTTP."""
    secrets: dict[str, str] = {"VENICE_API_KEY": "test-venice-key"}
    config_data: dict[str, Any] = {}
    plugin_settings: dict[str, Any] = {}
    requests_log: list[dict[str, Any]] = []
    handler_box: list[Any] = [None]
    unscoped_flag: list[bool] = [False]

    class UnscopedSecretError(RuntimeError):
        pass

    def fake_get_secret(name: str) -> str | None:
        if unscoped_flag[0]:
            raise UnscopedSecretError(f"no scope for {name}")
        return secrets.get(name)

    def fake_get_provider_env(name: str) -> str:
        if unscoped_flag[0]:
            raise UnscopedSecretError(f"no scope for {name}")
        return (secrets.get(name) or "").strip()

    class FakeWebSearchProvider:
        def supports_search(self) -> bool:
            return True

        def supports_extract(self) -> bool:
            return False

    agent_mod = types.ModuleType("agent")
    secret_scope_mod = types.ModuleType("agent.secret_scope")
    secret_scope_mod.get_secret = fake_get_secret
    secret_scope_mod.UnscopedSecretError = UnscopedSecretError
    wsp_mod = types.ModuleType("agent.web_search_provider")
    wsp_mod.WebSearchProvider = FakeWebSearchProvider
    wsp_mod.get_provider_env = fake_get_provider_env
    agent_mod.secret_scope = secret_scope_mod
    agent_mod.web_search_provider = wsp_mod

    hermes_cli_mod = types.ModuleType("hermes_cli")
    hermes_config_mod = types.ModuleType("hermes_cli.config")
    hermes_config_mod.load_config = lambda: config_data
    hermes_cli_mod.config = hermes_config_mod

    monkeypatch.setitem(sys.modules, "agent", agent_mod)
    monkeypatch.setitem(sys.modules, "agent.secret_scope", secret_scope_mod)
    monkeypatch.setitem(sys.modules, "agent.web_search_provider", wsp_mod)
    monkeypatch.setitem(sys.modules, "hermes_cli", hermes_cli_mod)
    monkeypatch.setitem(sys.modules, "hermes_cli.config", hermes_config_mod)

    _purge_search_modules()
    module = importlib.import_module("hermes_venice_search")
    http_mod = importlib.import_module("hermes_venice_search._http")
    real_open_request = http_mod._open_request

    def fake_open_request(req: urllib.request.Request, timeout: float) -> _FakeResponse:
        raw_body = req.data or b""
        parsed_body = json.loads(raw_body.decode("utf-8")) if raw_body else None
        record = {
            "url": req.full_url,
            "method": req.get_method(),
            "authorization": req.get_header("Authorization"),
            "user_agent": req.get_header("User-agent"),
            "content_type": req.get_header("Content-type"),
            "accept": req.get_header("Accept"),
            "timeout": timeout,
            "payload": parsed_body,
        }
        requests_log.append(record)
        handler = handler_box[0]
        if handler is None:
            raise AssertionError("No HTTP handler configured for test")
        result = handler(record)
        if isinstance(result, BaseException):
            raise result
        if isinstance(result, _FakeResponse):
            return result
        return _FakeResponse(result)

    monkeypatch.setattr(http_mod, "_open_request", fake_open_request)

    registered: list[Any] = []

    class FakeCtx:
        def register_web_search_provider(self, provider: Any) -> None:
            registered.append(provider)

        def get_config(self, key: str, default: Any = None) -> Any:
            return plugin_settings.get(key, default)

    ctx = FakeCtx()
    module.register(ctx)
    assert len(registered) == 1
    provider = registered[0]

    harness = types.SimpleNamespace(
        module=module,
        http=http_mod,
        provider=provider,
        ctx=ctx,
        secrets=secrets,
        config=config_data,
        settings=plugin_settings,
        requests=requests_log,
        set_handler=lambda fn: handler_box.__setitem__(0, fn),
        set_unscoped=lambda flag: unscoped_flag.__setitem__(0, flag),
        real_open_request=real_open_request,
        base_cls=FakeWebSearchProvider,
    )
    yield harness
    _purge_search_modules()


def test_registration_identity_and_setup_schema(search_plugin) -> None:
    provider = search_plugin.provider
    assert isinstance(provider, search_plugin.base_cls)
    assert provider.name == "venice"
    assert provider.display_name == "Venice AI"
    assert provider.supports_search() is True
    assert provider.supports_extract() is True
    assert provider.is_available() is True

    schema = provider.get_setup_schema()
    assert schema["name"] == "Venice AI"
    assert schema["badge"] == "paid"
    assert schema["env_vars"] == [
        {
            "key": "VENICE_API_KEY",
            "prompt": "Venice API key",
            "url": "https://venice.ai/settings/api",
        }
    ]


def test_is_available_uses_hermes_helpers_and_ignores_os_environ(
    search_plugin, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = search_plugin.provider
    search_plugin.secrets.clear()
    monkeypatch.setenv("VENICE_API_KEY", "env-only-key-must-be-ignored")
    assert provider.is_available() is False

    search_plugin.secrets["VENICE_API_KEY"] = "   "
    assert provider.is_available() is False

    search_plugin.secrets["VENICE_API_KEY"] = "scoped-key"
    assert provider.is_available() is True

    search_plugin.set_unscoped(True)
    assert provider.is_available() is False
    search_plugin.set_unscoped(False)

    # Prefers agent.web_search_provider.get_provider_env (picks up .env-only keys)
    monkeypatch.setattr(
        sys.modules["agent.secret_scope"], "get_secret", lambda _name: None
    )
    assert provider.is_available() is True

    # Falls back to agent.secret_scope.get_secret on older Hermes without get_provider_env
    monkeypatch.delattr(sys.modules["agent.web_search_provider"], "get_provider_env")
    assert provider.is_available() is False
    monkeypatch.setattr(
        sys.modules["agent.secret_scope"],
        "get_secret",
        lambda name: "fallback-key" if name == "VENICE_API_KEY" else None,
    )
    assert provider.is_available() is True


def test_search_success_default_brave_and_normalizes_results(search_plugin) -> None:
    search_plugin.set_handler(
        lambda req: {
            "query": req["payload"]["query"],
            "results": [
                {
                    "title": "Result One",
                    "url": "https://example.com/one",
                    "content": "First snippet",
                    "date": "2026-11-20T00:00:00.000Z",
                },
                {
                    "title": "Result Two",
                    "url": "https://example.com/two",
                    "content": "Second snippet",
                    "date": "",
                },
                {"title": "Missing URL", "url": "   ", "content": "ignored"},
                "not-a-dict",
            ],
        }
    )

    result = search_plugin.provider.search("  decentralized AI  ", limit=5)

    assert result == {
        "success": True,
        "data": {
            "web": [
                {
                    "title": "Result One",
                    "url": "https://example.com/one",
                    "description": "First snippet",
                    "position": 1,
                    "date": "2026-11-20T00:00:00.000Z",
                },
                {
                    "title": "Result Two",
                    "url": "https://example.com/two",
                    "description": "Second snippet",
                    "position": 2,
                },
            ]
        },
    }
    assert len(search_plugin.requests) == 1
    req = search_plugin.requests[0]
    assert req["url"] == "https://api.venice.ai/api/v1/augment/search"
    assert req["method"] == "POST"
    assert req["authorization"] == "Bearer test-venice-key"
    assert (
        req["user_agent"]
        == f"venice-hermes-search-plugin/{search_plugin.module.__version__}"
    )
    assert req["payload"] == {
        "query": "decentralized AI",
        "limit": 5,
        "search_provider": "brave",
    }


def test_search_provider_config_precedence_and_live_reload(search_plugin) -> None:
    search_plugin.set_handler(lambda _req: {"query": "q", "results": []})

    # Falls back to web.venice.search_provider in config.yaml
    search_plugin.config["web"] = {"venice": {"search_provider": "exa"}}
    assert search_plugin.provider.search("test")["success"] is True
    assert search_plugin.requests[-1]["payload"]["search_provider"] == "exa"

    # Plugin setting (ctx.get_config) overrides config.yaml dynamically per call
    search_plugin.settings["search_provider"] = "Google"
    assert search_plugin.provider.search("test")["success"] is True
    assert search_plugin.requests[-1]["payload"]["search_provider"] == "google"

    # Invalid search_provider returns clean error without hitting network
    before = len(search_plugin.requests)
    search_plugin.settings["search_provider"] = "bing"
    bad = search_plugin.provider.search("test")
    assert bad["success"] is False
    assert "bing" in bad["error"]
    assert len(search_plugin.requests) == before


@pytest.mark.parametrize(
    ("raw_limit", "expected"),
    [
        (0, 1),
        (-3, 1),
        (1, 1),
        (10, 10),
        (20, 20),
        (50, 20),
        (100, 20),
        ("15", 15),
        (True, 5),
        ("invalid", 5),
    ],
)
def test_search_clamps_limit_to_venice_bounds(
    search_plugin, raw_limit: Any, expected: int
) -> None:
    search_plugin.set_handler(lambda _req: {"query": "q", "results": []})
    res = search_plugin.provider.search("hermes", limit=raw_limit)
    assert res["success"] is True
    assert search_plugin.requests[-1]["payload"]["limit"] == expected


def test_search_validates_query_and_missing_key(search_plugin) -> None:
    search_plugin.set_handler(lambda _req: {"query": "q", "results": []})

    empty = search_plugin.provider.search("   ")
    assert empty["success"] is False
    assert "non-empty" in empty["error"]

    too_long = search_plugin.provider.search("a" * 401)
    assert too_long["success"] is False
    assert "400" in too_long["error"]

    search_plugin.secrets.clear()
    no_key = search_plugin.provider.search("hello")
    assert no_key["success"] is False
    assert "VENICE_API_KEY" in no_key["error"]
    assert search_plugin.requests == []


def test_search_handles_http_network_and_payload_errors(search_plugin) -> None:
    def _http_err(code: int, body: dict[str, Any]) -> urllib.error.HTTPError:
        return urllib.error.HTTPError(
            "https://api.venice.ai/api/v1/augment/search",
            code,
            "Error",
            {},
            io.BytesIO(json.dumps(body).encode("utf-8")),
        )

    search_plugin.set_handler(
        lambda _req: _http_err(402, {"error": "Insufficient USD balance"})
    )
    res = search_plugin.provider.search("hello")
    assert res["success"] is False
    assert "Insufficient USD balance" in res["error"]

    search_plugin.set_handler(
        lambda _req: _http_err(
            400,
            {
                "error": "Invalid request parameters",
                "details": {
                    "_errors": [],
                    "query": {
                        "_errors": ["String must contain at most 400 character(s)"]
                    },
                },
                "venice_request_id": "req-0196val",
            },
        )
    )
    res = search_plugin.provider.search("hello")
    assert res["success"] is False
    assert "Invalid request parameters" in res["error"]
    assert "query: String must contain at most 400 character(s)" in res["error"]
    assert "request_id=req-0196val" in res["error"]

    search_plugin.set_handler(
        lambda _req: _http_err(
            429,
            {
                "message": "Rate limit exceeded",
                "venice_request_id": "req-0196abc",
                "inference_request_id": "inf-0196def",
            },
        )
    )
    res = search_plugin.provider.search("hello")
    assert res["success"] is False
    assert "Rate limit exceeded" in res["error"]
    assert "request_id=req-0196abc" in res["error"]
    assert "inference_request_id=inf-0196def" in res["error"]

    search_plugin.set_handler(lambda _req: urllib.error.URLError("DNS lookup failed"))
    res = search_plugin.provider.search("hello")
    assert res["success"] is False
    assert "Could not reach Venice API" in res["error"]

    search_plugin.set_handler(lambda _req: _FakeResponse(b"not json"))
    res = search_plugin.provider.search("hello")
    assert res["success"] is False
    assert "invalid JSON" in res["error"]

    search_plugin.set_handler(lambda _req: {"unexpected": True})
    res = search_plugin.provider.search("hello")
    assert res["success"] is False
    assert "results list" in res["error"]

    search_plugin.set_handler(
        lambda _req: _FakeResponse(
            b"x" * (search_plugin.http._MAX_SEARCH_RESPONSE_BYTES + 1)
        )
    )
    res = search_plugin.provider.search("hello")
    assert res["success"] is False
    assert "safety cap" in res["error"]


def test_base_url_override_and_https_loopback_guard(search_plugin) -> None:
    search_plugin.set_handler(lambda _req: {"query": "q", "results": []})

    # Plain HTTP to non-loopback host is refused
    search_plugin.secrets["VENICE_BASE_URL"] = "http://insecure.example/api/v1"
    refused = search_plugin.provider.search("hello")
    assert refused["success"] is False
    assert "non-HTTPS" in refused["error"]
    assert search_plugin.requests == []

    # Loopback HTTP is allowed
    search_plugin.secrets["VENICE_BASE_URL"] = "http://127.0.0.1:8080/v1/"
    ok = search_plugin.provider.search("hello")
    assert ok["success"] is True
    assert (
        search_plugin.requests[-1]["url"] == "http://127.0.0.1:8080/v1/augment/search"
    )

    # Plugin config base_url applies when VENICE_BASE_URL is absent
    search_plugin.secrets.pop("VENICE_BASE_URL")
    search_plugin.settings["base_url"] = "https://proxy.example/api/v1/"
    ok2 = search_plugin.provider.search("hello")
    assert ok2["success"] is True
    assert (
        search_plugin.requests[-1]["url"]
        == "https://proxy.example/api/v1/augment/search"
    )


def test_extract_scrapes_concurrently_preserves_order_and_isolates_failures(
    search_plugin,
) -> None:
    active = 0
    max_active = 0
    lock = threading.Lock()

    def handle(req: dict[str, Any]) -> dict[str, Any]:
        nonlocal active, max_active
        with lock:
            active += 1
            max_active = max(max_active, active)
        try:
            time.sleep(0.03)
            target = req["payload"]["url"]
            if "blocked" in target:
                raise urllib.error.HTTPError(
                    req["url"],
                    502,
                    "Bad Gateway",
                    {},
                    io.BytesIO(json.dumps({"error": "Site blocks scraping"}).encode()),
                )
            if "redirect" in target:
                return {
                    "url": "https://example.com/final-page",
                    "content": "# Final Title\n\nBody text.",
                    "format": "markdown",
                }
            return {
                "url": target,
                "content": f"# Heading for {target}\n\nClean markdown.",
                "format": "markdown",
            }
        finally:
            with lock:
                active -= 1

    search_plugin.set_handler(handle)

    urls = [
        "https://example.com/1",
        "https://blocked.example/2",
        "https://redirect.example/3",
        "https://example.com/4",
        "https://example.com/5",
    ]
    results = asyncio.run(
        search_plugin.provider.extract(
            urls, format="markdown", include_raw=True, max_chars=5000
        )
    )

    assert len(results) == 5
    # Concurrency is capped at MAX_CONCURRENT_SCRAPES (3)
    assert 1 <= max_active <= 3

    # Order is preserved and successful items match Hermes's extract contract
    assert results[0]["url"] == "https://example.com/1"
    assert results[0]["title"] == "Heading for https://example.com/1"
    assert results[0]["content"] == results[0]["raw_content"]
    assert results[0]["metadata"] == {
        "sourceURL": "https://example.com/1",
        "title": "Heading for https://example.com/1",
        "format": "markdown",
    }
    assert "error" not in results[0]

    # Single-URL failure is isolated to its entry
    assert results[1]["url"] == "https://blocked.example/2"
    assert results[1]["content"] == ""
    assert "Site blocks scraping" in results[1]["error"]
    assert results[1]["metadata"] == {"sourceURL": "https://blocked.example/2"}

    # Redirected URL keeps final URL in url and original URL in metadata.sourceURL
    assert results[2]["url"] == "https://example.com/final-page"
    assert results[2]["title"] == "Final Title"
    assert results[2]["metadata"]["sourceURL"] == "https://redirect.example/3"

    assert results[3]["url"] == "https://example.com/4"
    assert results[4]["url"] == "https://example.com/5"


def test_extract_edge_cases_empty_missing_key_and_invalid_search_provider(
    search_plugin,
) -> None:
    assert asyncio.run(search_plugin.provider.extract([])) == []

    # Invalid search_provider must not break extract-only usage
    search_plugin.settings["search_provider"] = "not-a-valid-search-provider"
    search_plugin.set_handler(
        lambda req: {
            "url": req["payload"]["url"],
            "content": "Plain text without heading",
            "format": "markdown",
        }
    )
    ok = asyncio.run(search_plugin.provider.extract(["https://example.com/doc"]))
    assert len(ok) == 1
    assert ok[0]["title"] == ""
    assert ok[0]["content"] == "Plain text without heading"

    # Missing API key yields per-URL errors without network calls
    search_plugin.secrets.clear()
    before = len(search_plugin.requests)
    failed = asyncio.run(
        search_plugin.provider.extract(
            ["https://example.com/a", "https://example.com/b"]
        )
    )
    assert len(failed) == 2
    assert all("VENICE_API_KEY" in item["error"] for item in failed)
    assert len(search_plugin.requests) == before


def test_http_uses_hermes_open_credentialed_url_and_no_redirect_fallback(
    search_plugin, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, float]] = []

    def fake_open_credentialed_url(
        req: urllib.request.Request, *, timeout: float
    ) -> _FakeResponse:
        calls.append((req.full_url, timeout))
        return _FakeResponse({"query": "hi", "results": []})

    urllib_security = types.ModuleType("hermes_cli.urllib_security")
    urllib_security.open_credentialed_url = fake_open_credentialed_url
    sys.modules["hermes_cli"].urllib_security = urllib_security
    monkeypatch.setitem(sys.modules, "hermes_cli.urllib_security", urllib_security)
    monkeypatch.setattr(
        search_plugin.http, "_open_request", search_plugin.real_open_request
    )

    res = search_plugin.provider.search("hi")
    assert res["success"] is True
    assert calls == [("https://api.venice.ai/api/v1/augment/search", 30.0)]

    # Fallback outside Hermes uses _NoRedirect
    built_handlers: list[Any] = []

    class FakeOpener:
        def open(self, req: urllib.request.Request, timeout: float) -> _FakeResponse:
            return _FakeResponse({"query": "hi", "results": []})

    def fake_build_opener(*handlers: Any) -> FakeOpener:
        built_handlers.extend(handlers)
        return FakeOpener()

    monkeypatch.setitem(sys.modules, "hermes_cli.urllib_security", None)
    monkeypatch.setattr(
        search_plugin.http.urllib.request, "build_opener", fake_build_opener
    )

    res2 = search_plugin.provider.search("hi")
    assert res2["success"] is True
    assert search_plugin.http._NoRedirect in built_handlers
    req = urllib.request.Request(
        "https://api.venice.ai/api/v1/augment/search",
        headers={"Authorization": "Bearer secret"},
    )
    assert (
        search_plugin.http._NoRedirect().redirect_request(
            req, None, 302, "Found", {}, "https://other.example/search"
        )
        is None
    )


def test_package_is_importable_outside_hermes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "agent", None)
    monkeypatch.setitem(sys.modules, "agent.web_search_provider", None)
    _purge_search_modules()
    try:
        module = importlib.import_module("hermes_venice_search")
        assert module.__version__ == "0.1.0"
        assert module.VeniceWebSearchProvider is None
        with pytest.raises(RuntimeError, match="Hermes Agent is not importable"):
            module.register(object())
    finally:
        _purge_search_modules()


def test_manifest_version_and_entry_point_are_in_sync() -> None:
    pyproject = tomllib.loads((_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    plugin_entries = pyproject["project"]["entry-points"]["hermes_agent.plugins"]
    assert plugin_entries["venice-search"] == "hermes_venice_search"
    assert (
        "hermes_venice_search"
        in pyproject["tool"]["uv"]["build-backend"]["module-name"]
    )

    manifest_text = (_ROOT / "src" / "hermes_venice_search" / "plugin.yaml").read_text(
        encoding="utf-8"
    )
    assert "name: venice-search" in manifest_text
    assert "kind: backend" in manifest_text
    assert "version: 0.1.0" in manifest_text
    assert "  - venice" in manifest_text
    assert "config_keys:" in manifest_text
    assert "  - web.venice" in manifest_text


def test_cli_install_search_copies_plugin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hermes_provider_venice_cli as cli

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    dest = cli.install_search()
    assert dest == tmp_path / "plugins" / "venice-search"
    assert (dest / "__init__.py").is_file()
    assert (dest / "provider.py").is_file()
    assert (dest / "_http.py").is_file()
    assert (dest / "plugin.yaml").is_file()

    with pytest.raises(FileExistsError):
        cli.install_search()

    assert cli.install_search(force=True) == dest
