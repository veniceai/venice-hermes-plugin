from __future__ import annotations

import base64
import importlib
import importlib.metadata
import io
import json
import sys
import types
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]


class _Headers(dict[str, str]):
    def get(self, key: str, default: Any = None) -> Any:
        for k, v in self.items():
            if k.lower() == key.lower():
                return v
        return default


class _Response:
    def __init__(
        self,
        body: bytes,
        *,
        content_type: str = "application/json",
        headers: dict[str, str] | None = None,
    ) -> None:
        self._body = body
        merged = {"Content-Type": content_type}
        if headers:
            merged.update(headers)
        self.headers = _Headers(merged)

    def __enter__(self) -> _Response:
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def read(self, size: int = -1) -> bytes:
        return self._body if size < 0 else self._body[:size]


def _json_response(
    payload: dict[str, Any], *, headers: dict[str, str] | None = None
) -> _Response:
    return _Response(
        json.dumps(payload).encode("utf-8"),
        content_type="application/json",
        headers=headers,
    )


def _http_error(code: int, payload: dict[str, Any]) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(
        url="https://api.venice.ai/api/v1/image/generate",
        code=code,
        msg="error",
        hdrs=None,  # type: ignore[arg-type]
        fp=io.BytesIO(json.dumps(payload).encode("utf-8")),
    )


@pytest.fixture
def image_plugin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Import ``hermes_image_gen_venice`` against fake Hermes modules and HTTP."""

    class ImageGenProvider:
        @property
        def name(self) -> str:
            raise NotImplementedError

        @property
        def display_name(self) -> str:
            return self.name.title()

    def resolve_aspect_ratio(value: str | None) -> str:
        cleaned = (value or "").strip().lower()
        return (
            cleaned if cleaned in ("landscape", "square", "portrait") else "landscape"
        )

    def normalize_reference_images(value: Any) -> list[str] | None:
        if isinstance(value, str):
            value = [value]
        if not isinstance(value, (list, tuple)):
            return None
        items = [s.strip() for s in value if isinstance(s, str) and s.strip()]
        return items or None

    saved_images: list[dict[str, Any]] = []

    def save_b64_image(
        b64_data: str, *, prefix: str = "image", extension: str = "png"
    ) -> Path:
        raw = base64.b64decode(b64_data)
        out = tmp_path / f"{prefix}_{len(saved_images)}.{extension}"
        out.write_bytes(raw)
        saved_images.append(
            {"path": out, "bytes": raw, "prefix": prefix, "extension": extension}
        )
        return out

    def success_response(
        *,
        image: str,
        model: str,
        prompt: str,
        aspect_ratio: str,
        provider: str,
        modality: str = "text",
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "success": True,
            "image": image,
            "model": model,
            "prompt": prompt,
            "aspect_ratio": aspect_ratio,
            "modality": modality,
            "provider": provider,
        }
        for k, v in (extra or {}).items():
            payload.setdefault(k, v)
        return payload

    def error_response(
        *,
        error: str,
        error_type: str = "provider_error",
        provider: str = "",
        model: str = "",
        prompt: str = "",
        aspect_ratio: str = "landscape",
    ) -> dict[str, Any]:
        return {
            "success": False,
            "image": None,
            "error": error,
            "error_type": error_type,
            "model": model,
            "prompt": prompt,
            "aspect_ratio": aspect_ratio,
            "provider": provider,
        }

    harness = types.SimpleNamespace(
        secrets={"VENICE_API_KEY": "test-venice-key"},
        config={},
        blocked_paths=set(),
        requests=[],
        pending=[],
        saved_images=saved_images,
        handler=None,
    )

    class UnscopedSecretError(RuntimeError):
        pass

    secret_scope = types.ModuleType("agent.secret_scope")
    secret_scope.UnscopedSecretError = UnscopedSecretError
    secret_scope.get_secret = lambda name, default=None: harness.secrets.get(
        name, default
    )

    file_safety = types.ModuleType("agent.file_safety")
    file_safety.get_read_block_error = lambda path: (
        "blocked secret file" if str(path) in harness.blocked_paths else None
    )

    image_gen_provider = types.ModuleType("agent.image_gen_provider")
    image_gen_provider.DEFAULT_ASPECT_RATIO = "landscape"
    image_gen_provider.ImageGenProvider = ImageGenProvider
    image_gen_provider.resolve_aspect_ratio = resolve_aspect_ratio
    image_gen_provider.normalize_reference_images = normalize_reference_images
    image_gen_provider.save_b64_image = save_b64_image
    image_gen_provider.success_response = success_response
    image_gen_provider.error_response = error_response

    agent = types.ModuleType("agent")
    agent.secret_scope = secret_scope
    agent.file_safety = file_safety
    agent.image_gen_provider = image_gen_provider

    hermes_cli = types.ModuleType("hermes_cli")
    hermes_cli_config = types.ModuleType("hermes_cli.config")
    hermes_cli_config.load_config = lambda: harness.config
    hermes_cli.config = hermes_cli_config

    monkeypatch.setitem(sys.modules, "agent", agent)
    monkeypatch.setitem(sys.modules, "agent.secret_scope", secret_scope)
    monkeypatch.setitem(sys.modules, "agent.file_safety", file_safety)
    monkeypatch.setitem(sys.modules, "agent.image_gen_provider", image_gen_provider)
    monkeypatch.setitem(sys.modules, "hermes_cli", hermes_cli)
    monkeypatch.setitem(sys.modules, "hermes_cli.config", hermes_cli_config)

    sys.modules.pop("hermes_image_gen_venice", None)
    module = importlib.import_module("hermes_image_gen_venice")
    harness.module = module
    harness.real_opener = module._OPENER
    harness.provider = module.VeniceImageGenProvider()

    class Opener:
        def open(self, req: urllib.request.Request, timeout: float) -> _Response:
            body_json = json.loads(req.data.decode("utf-8")) if req.data else None
            record = types.SimpleNamespace(
                url=req.full_url,
                method=req.get_method(),
                authorization=req.get_header("Authorization"),
                user_agent=req.get_header("User-agent"),
                body=body_json,
                timeout=timeout,
            )
            harness.requests.append(record)
            if harness.handler is None:
                raise OSError("no response configured")
            result = harness.handler(record)
            if isinstance(result, BaseException):
                raise result
            return result

    class Thread:
        def __init__(self, *, target, name: str, daemon: bool) -> None:
            self.target = target

        def start(self) -> None:
            harness.pending.append(self.target)

    def run_background() -> None:
        while harness.pending:
            harness.pending.pop(0)()

    harness.run_background = run_background
    monkeypatch.setattr(module, "_OPENER", Opener())
    monkeypatch.setattr(module, "threading", types.SimpleNamespace(Thread=Thread))
    yield harness
    sys.modules.pop("hermes_image_gen_venice", None)


_LIVE_IMAGE_CATALOG = {
    "data": [
        {
            "id": "venice-sd35",
            "type": "image",
            "model_spec": {
                "name": "Venice SD35",
                "privacy": "private",
                "offline": False,
                "constraints": {"widthHeightDivisor": 16},
                "pricing": {"generation": {"usd": 0.01}},
            },
        },
        {
            "id": "krea-2-turbo",
            "type": "image",
            "model_spec": {
                "name": "Krea 2 Turbo",
                "privacy": "private",
                "offline": False,
                "constraints": {
                    "defaultResolution": "1K",
                    "resolutions": ["1K", "2K"],
                    "aspectRatios": ["1:1", "16:9", "9:16"],
                    "defaultAspectRatio": "1:1",
                    "widthHeightDivisor": 8,
                },
                "pricing": {"resolutions": {"1K": {"usd": 0.04}, "2K": {"usd": 0.06}}},
            },
        },
        {
            "id": "flux-2-pro",
            "type": "image",
            "model_spec": {
                "name": "Flux 2 Pro",
                "privacy": "anonymized",
                "offline": False,
                "constraints": {
                    "aspectRatios": ["1:1", "16:9", "9:16"],
                    "defaultAspectRatio": "1:1",
                },
                "pricing": {"generation": {"usd": 0.03}},
            },
        },
        {
            "id": "seedream-v5-5",
            "type": "image",
            "model_spec": {
                "name": "Seedream V5.5",
                "privacy": "anonymized",
                "offline": False,
                "constraints": {
                    "defaultResolution": "1K",
                    "resolutions": ["1K", "1.5K", "2K", "4K"],
                    "aspectRatios": ["1:1", "16:9", "9:16"],
                    "defaultAspectRatio": "1:1",
                },
                "pricing": {
                    "resolutions": {"1K": {"usd": 0.0255}, "2K": {"usd": 0.051}}
                },
            },
        },
        {
            "id": "offline-model",
            "type": "image",
            "model_spec": {"name": "Offline", "offline": True},
        },
        {
            "id": "wrong-type-model",
            "type": "text",
            "model_spec": {"name": "Text Model", "offline": False},
        },
    ]
}

_LIVE_EDIT_CATALOG = {
    "data": [
        {
            "id": "firered-image-edit",
            "type": "inpaint",
            "model_spec": {
                "name": "FireRed",
                "privacy": "private",
                "offline": False,
                "constraints": {"combineImages": True},
                "pricing": {"inpaint": {"usd": 0.04}},
            },
        },
        {
            "id": "seedream-v5-5-edit",
            "type": "inpaint",
            "model_spec": {
                "name": "Seedream V5.5 Edit",
                "privacy": "anonymized",
                "offline": False,
                "constraints": {
                    "combineImages": True,
                    "maxInputImages": 10,
                    "resolutions": ["1K", "1.5K", "2K", "4K"],
                },
                "pricing": {"inpaint": {"usd": 0.0255}},
            },
        },
        {
            "id": "single-only-edit",
            "type": "inpaint",
            "model_spec": {
                "name": "Single Only",
                "privacy": "private",
                "offline": False,
                "constraints": {"combineImages": False},
            },
        },
    ]
}


def _seed_live_catalog(image_plugin) -> None:
    module = image_plugin.module
    module._catalogs[module.DEFAULT_BASE_URL] = module._Catalog(
        image_models=module._parse_models_payload(
            _LIVE_IMAGE_CATALOG, expected_type="image"
        ),
        edit_models=module._parse_models_payload(
            _LIVE_EDIT_CATALOG, expected_type="inpaint"
        ),
        fetched_at=module.time.monotonic(),
    )


def test_register_and_identity(image_plugin) -> None:
    registered = []
    ctx = types.SimpleNamespace(register_image_gen_provider=registered.append)

    image_plugin.module.register(ctx)

    assert len(registered) == 1
    provider = registered[0]
    assert provider.name == "venice"
    assert provider.display_name == "Venice AI"
    assert provider.default_model() == "krea-2-turbo"
    schema = provider.get_setup_schema()
    assert schema["name"] == "Venice AI"
    assert schema["env_vars"][0]["key"] == "VENICE_API_KEY"


def test_is_available_reads_secret_scope_without_network(image_plugin) -> None:
    assert image_plugin.provider.is_available() is True
    assert image_plugin.requests == []

    image_plugin.secrets.clear()
    assert image_plugin.provider.is_available() is False
    assert image_plugin.requests == []


def test_list_models_fetches_live_catalog_and_puts_default_first(image_plugin) -> None:
    def handler(req):
        if "type=image" in req.url:
            return _json_response(_LIVE_IMAGE_CATALOG)
        if "type=inpaint" in req.url:
            return _json_response(_LIVE_EDIT_CATALOG)
        raise AssertionError(f"unexpected URL {req.url}")

    image_plugin.handler = handler
    rows = image_plugin.provider.list_models()

    ids = [r["id"] for r in rows]
    assert ids[0] == "krea-2-turbo"
    assert "offline-model" not in ids
    assert "wrong-type-model" not in ids
    by_id = {r["id"]: r for r in rows}
    assert by_id["krea-2-turbo"]["price"] == "$0.04/1K"
    assert "Private" in by_id["krea-2-turbo"]["strengths"]
    assert by_id["venice-sd35"]["price"] == "$0.01/image"
    assert by_id["seedream-v5-5"]["price"] == "$0.0255/1K"
    assert "edit pair" in by_id["seedream-v5-5"]["strengths"]


def test_requests_send_plugin_user_agent(image_plugin) -> None:
    expected_ua = f"venice-hermes-image-plugin/{image_plugin.module.__version__}"
    fake_png = base64.b64encode(b"\x89PNG\r\n\x1a\nfake").decode("ascii")

    def handler(req):
        if "/models?type=image" in req.url:
            return _json_response(_LIVE_IMAGE_CATALOG)
        if "/models?type=inpaint" in req.url:
            return _json_response(_LIVE_EDIT_CATALOG)
        if req.url.endswith("/image/generate"):
            return _json_response({"images": [fake_png]})
        if req.url.endswith("/image/upscale"):
            return _Response(b"\x89PNG\r\n\x1a\nup", content_type="image/png")
        raise AssertionError(req.url)

    image_plugin.handler = handler
    res = image_plugin.provider.generate("A lighthouse", upscale=True)

    assert res["success"] is True
    assert len(image_plugin.requests) == 4
    assert all(req.user_agent == expected_ua for req in image_plugin.requests)


def test_list_models_falls_back_when_network_fails(image_plugin) -> None:
    rows = image_plugin.provider.list_models()
    assert rows[0]["id"] == "krea-2-turbo"
    assert len(rows) >= 5


def test_capabilities_is_nonblocking_and_tracks_active_model(image_plugin) -> None:
    # Cold cache: returns fallback capabilities immediately and queues background fetch.
    caps = image_plugin.provider.capabilities()
    assert image_plugin.requests == []
    assert len(image_plugin.pending) == 1
    assert caps["modalities"] == ["text", "image"]
    assert caps["supports_upscale"] is True
    assert caps["max_reference_images"] == 3
    assert caps["creative_controls"] == ["resolution"]

    # Seeded cache with seedream-v5-5 -> pairs with seedream-v5-5-edit (maxInputImages=10).
    _seed_live_catalog(image_plugin)
    image_plugin.config = {"image_gen": {"model": "seedream-v5-5"}}
    caps = image_plugin.provider.capabilities()
    assert caps["max_reference_images"] == 10
    assert caps["creative_controls"] == ["resolution"]

    # Pixel-based venice-sd35 has no resolution tiers -> omits creative_controls.
    image_plugin.config = {"image_gen": {"model": "venice-sd35"}}
    caps = image_plugin.provider.capabilities()
    assert "creative_controls" not in caps

    # Edit model with combineImages=False -> max_reference_images=1.
    image_plugin.config = {"image_gen": {"venice": {"edit_model": "single-only-edit"}}}
    caps = image_plugin.provider.capabilities()
    assert caps["max_reference_images"] == 1


def test_generate_text_to_image_for_all_sizing_families(image_plugin) -> None:
    _seed_live_catalog(image_plugin)
    fake_png = base64.b64encode(b"\x89PNG\r\nfake").decode("ascii")
    image_plugin.handler = lambda _req: _json_response(
        {"images": [fake_png]}, headers={"x-venice-is-blurred": "true"}
    )

    # 1. Default krea-2-turbo (resolution-tier model) + default safe_mode=True
    res = image_plugin.provider.generate(
        "Venice canal at dusk",
        aspect_ratio="landscape",
        resolution="2K",
        unknown_future_kwarg="ignored",
    )
    assert res["success"] is True
    assert res["model"] == "krea-2-turbo"
    assert res["provider"] == "venice"
    assert res["modality"] == "text"
    assert res["blurred"] is True
    assert Path(res["image"]).read_bytes() == b"\x89PNG\r\nfake"
    body = image_plugin.requests[-1].body
    assert body == {
        "model": "krea-2-turbo",
        "prompt": "Venice canal at dusk",
        "format": "png",
        "safe_mode": True,
        "hide_watermark": True,
        "aspect_ratio": "16:9",
        "resolution": "2K",
    }

    # 2. Aspect-ratio-only model (flux-2-pro): must NOT send width/height or resolution.
    # Also verify magic-byte sniffing saves JPEG bytes with .jpg even if format=webp was requested.
    fake_jpg = base64.b64encode(b"\xff\xd8\xff\xe0fakejpeg").decode("ascii")
    image_plugin.handler = lambda _req: _json_response({"images": [fake_jpg]})
    image_plugin.config = {
        "image_gen": {
            "model": "flux-2-pro",
            "venice": {"safe_mode": False, "format": "webp", "hide_watermark": False},
        }
    }
    res2 = image_plugin.provider.generate(
        "A red cube", aspect_ratio="portrait", resolution="2K"
    )
    assert res2["success"] is True
    assert Path(res2["image"]).suffix == ".jpg"
    body2 = image_plugin.requests[-1].body
    assert body2["aspect_ratio"] == "9:16"
    assert body2["safe_mode"] is False
    assert body2["format"] == "webp"
    assert body2["hide_watermark"] is False
    assert "width" not in body2
    assert "height" not in body2
    assert "resolution" not in body2

    # 3. Pixel-based model (venice-sd35): sends width & height aligned to divisor, no aspect_ratio
    image_plugin.config = {"image_gen": {"model": "venice-sd35"}}
    res3 = image_plugin.provider.generate("Oil painting", aspect_ratio="square")
    assert res3["success"] is True
    body3 = image_plugin.requests[-1].body
    assert body3["width"] == 1024
    assert body3["height"] == 1024
    assert "aspect_ratio" not in body3


def test_generate_single_and_multi_image_edit(image_plugin, tmp_path: Path) -> None:
    _seed_live_catalog(image_plugin)
    local_img = tmp_path / "source.png"
    local_img.write_bytes(b"\x89PNG\r\nsrc")
    edited_bytes = b"\x89PNG\r\nedited"
    image_plugin.handler = lambda _req: _Response(
        edited_bytes, content_type="image/png"
    )

    # Default model krea-2-turbo has no krea-2-turbo-edit -> falls back to firered-image-edit.
    res = image_plugin.provider.generate("Make it snowy", image_url=str(local_img))
    assert res["success"] is True
    assert res["modality"] == "image"
    assert res["model"] == "firered-image-edit"
    assert Path(res["image"]).read_bytes() == edited_bytes
    req = image_plugin.requests[-1]
    assert req.url.endswith("/image/edit")
    assert req.body["model"] == "firered-image-edit"
    assert req.body["image"].startswith("data:image/png;base64,")
    assert req.body["safe_mode"] is True
    assert "aspect_ratio" not in req.body

    # Seedream V5.5 auto-pairs with seedream-v5-5-edit; multiple sources route to /image/multi-edit with modelId.
    image_plugin.config = {"image_gen": {"model": "seedream-v5-5"}}
    res2 = image_plugin.provider.generate(
        "Combine both scenes",
        image_url="https://example.com/a.png",
        reference_image_urls=["https://example.com/b.png", "https://example.com/c.png"],
        resolution="2K",
    )
    assert res2["success"] is True
    assert res2["model"] == "seedream-v5-5-edit"
    req2 = image_plugin.requests[-1]
    assert req2.url.endswith("/image/multi-edit")
    assert req2.body["modelId"] == "seedream-v5-5-edit"
    assert "model" not in req2.body
    assert req2.body["images"] == [
        "https://example.com/a.png",
        "https://example.com/b.png",
        "https://example.com/c.png",
    ]
    assert req2.body["resolution"] == "2K"


def test_generate_upscale_success_and_graceful_fallback(image_plugin) -> None:
    _seed_live_catalog(image_plugin)
    orig_b64 = base64.b64encode(b"\x89PNG\r\norig").decode("ascii")
    upscaled_bytes = b"\x89PNG\r\nupscaled"

    def ok_handler(req):
        if req.url.endswith("/image/generate"):
            return _json_response({"images": [orig_b64]})
        if req.url.endswith("/image/upscale"):
            return _Response(upscaled_bytes, content_type="image/png")
        raise AssertionError(req.url)

    image_plugin.handler = ok_handler
    res = image_plugin.provider.generate("A lighthouse", upscale=True)
    assert res["success"] is True
    assert res["upscaled"] is True
    assert res["upscale_factor"] == 2
    assert Path(res["image"]).read_bytes() == upscaled_bytes
    upscale_req = image_plugin.requests[-1]
    assert upscale_req.body == {"image": orig_b64, "scale": 2, "creativity": 0.01}

    # Upscale failure preserves the original generated image.
    def fail_upscale(req):
        if req.url.endswith("/image/generate"):
            return _json_response({"images": [orig_b64]})
        if req.url.endswith("/image/upscale"):
            return _http_error(500, {"error": "upscale backend busy"})
        raise AssertionError(req.url)

    image_plugin.handler = fail_upscale
    res2 = image_plugin.provider.generate("A lighthouse", upscale=True)
    assert res2["success"] is True
    assert res2["upscaled"] is False
    assert "upscale backend busy" in res2["upscale_error"]
    assert Path(res2["image"]).read_bytes() == b"\x89PNG\r\norig"


def test_security_and_error_handling(image_plugin, tmp_path: Path) -> None:
    _seed_live_catalog(image_plugin)

    # Empty prompt
    res = image_plugin.provider.generate("   ")
    assert res["success"] is False
    assert res["error_type"] == "invalid_input"

    # Missing key
    image_plugin.secrets.clear()
    res = image_plugin.provider.generate("Hello")
    assert res["success"] is False
    assert res["error_type"] == "missing_credentials"
    image_plugin.secrets["VENICE_API_KEY"] = "secret-key-xyz"

    # Refuses non-HTTPS non-loopback base URL before sending key
    image_plugin.secrets["VENICE_BASE_URL"] = "http://example.com/api/v1"
    res = image_plugin.provider.generate("Hello")
    assert res["success"] is False
    assert res["error_type"] == "invalid_config"
    assert image_plugin.requests == []
    image_plugin.secrets.pop("VENICE_BASE_URL")

    # Local file blocked by Hermes file safety
    blocked = tmp_path / "secret.env"
    blocked.write_bytes(b"SECRET=1")
    image_plugin.blocked_paths.add(str(blocked))
    res = image_plugin.provider.generate("Edit", image_url=str(blocked))
    assert res["success"] is False
    assert res["error_type"] == "invalid_input"
    assert "blocked secret file" in res["error"]

    # HTTP 422 content policy error includes suggested_prompt & recommended_model
    image_plugin.handler = lambda _req: _http_error(
        422,
        {
            "error": "Prompt refused.",
            "suggested_prompt": "A safer scene",
            "recommended_model": "venice-sd35",
        },
    )
    res = image_plugin.provider.generate("Blocked prompt")
    assert res["success"] is False
    assert res["error_type"] == "content_policy_violation"
    assert "Suggested prompt: A safer scene" in res["error"]
    assert "Recommended model: venice-sd35" in res["error"]
    assert "secret-key-xyz" not in res["error"]

    # Redirects are disabled on the real opener
    assert any(
        isinstance(h, image_plugin.module._NoRedirect)
        for h in image_plugin.real_opener.handlers
    )


def test_importable_outside_hermes(monkeypatch: pytest.MonkeyPatch) -> None:
    sys.modules.pop("hermes_image_gen_venice", None)
    monkeypatch.setitem(sys.modules, "agent.image_gen_provider", None)
    module = importlib.import_module("hermes_image_gen_venice")
    assert module.VeniceImageGenProvider is None
    with pytest.raises(RuntimeError, match="Hermes Agent is not importable"):
        module.register(object())
    sys.modules.pop("hermes_image_gen_venice", None)


def test_image_plugin_manifest_version_and_entry_point() -> None:
    manifest_text = (ROOT / "src/hermes_image_gen_venice/plugin.yaml").read_text(
        encoding="utf-8"
    )
    manifest_version = next(
        line.partition(":")[2].strip()
        for line in manifest_text.splitlines()
        if line.startswith("version:")
    )
    assert "kind: backend" in manifest_text
    assert "name: venice-image" in manifest_text

    sys.modules.pop("hermes_image_gen_venice", None)
    module = importlib.import_module("hermes_image_gen_venice")
    assert module.__version__ == manifest_version
    sys.modules.pop("hermes_image_gen_venice", None)

    entry_points = {
        (ep.group, ep.name): ep.value
        for ep in importlib.metadata.distribution("hermes-provider-venice").entry_points
    }
    assert entry_points[("hermes_agent.plugins", "venice-image")] == (
        "hermes_image_gen_venice"
    )


def test_compatibility_installer_copies_only_image_plugin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hermes_provider_venice_cli as cli

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    destination = cli.install_image_gen()

    assert destination == tmp_path / "plugins" / "image_gen" / "venice-image"
    assert sorted(path.name for path in destination.iterdir()) == [
        "README.md",
        "__init__.py",
        "plugin.yaml",
    ]
