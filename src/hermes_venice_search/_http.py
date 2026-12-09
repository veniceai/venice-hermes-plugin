"""Shared HTTP, credential, config, and error helpers for ``venice-search``."""

from __future__ import annotations

import json
import logging
import urllib.error
import urllib.request
from typing import Any
from urllib.parse import urlparse

__version__ = "0.1.0"

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://api.venice.ai/api/v1"
_SEARCH_TIMEOUT_SECONDS = 30.0
_SCRAPE_TIMEOUT_SECONDS = 60.0
_MAX_SEARCH_RESPONSE_BYTES = 4 * 1024 * 1024
_MAX_SCRAPE_RESPONSE_BYTES = 10 * 1024 * 1024
_USER_AGENT = f"venice-hermes-search-plugin/{__version__}"


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    # Fallback outside Hermes: never follow redirects so VENICE_API_KEY is
    # never forwarded to another host.
    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> None:
        return None


def _open_request(request: urllib.request.Request, timeout: float) -> Any:
    """Open a credentialed request through Hermes's URL security helper.

    ``hermes_cli.urllib_security.open_credentialed_url`` installs Hermes's
    platform TLS trust store on demand, preserves user/proxy openers, and
    strips credentials on cross-origin redirects. Outside Hermes (or on an
    older release without that helper), falls back to a fresh no-redirect
    ``urllib`` opener.
    """
    try:
        from hermes_cli.urllib_security import open_credentialed_url
    except ImportError:
        return urllib.request.build_opener(_NoRedirect).open(request, timeout=timeout)
    return open_credentialed_url(request, timeout=timeout)


class VeniceAPIError(RuntimeError):
    """Structured error raised when a Venice HTTP request fails."""

    def __init__(self, message: str, *, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


def normalize_base_url(base_url: str) -> str:
    return base_url.strip().rstrip("/")


def can_send_credentials(url: str) -> bool:
    """Return ``True`` when an API key may be sent to *url*.

    Requires HTTPS, except for loopback hosts, so a plain ``http://`` base URL
    never carries the key across the network unencrypted.
    """
    try:
        parsed = urlparse(url)
    except ValueError:
        return False
    if parsed.scheme == "https":
        return True
    if parsed.scheme != "http":
        return False
    hostname = (parsed.hostname or "").lower()
    return (
        hostname in ("localhost", "::1")
        or hostname.endswith(".localhost")
        or hostname.startswith("127.")
    )


def get_secret(name: str) -> str | None:
    """Read a secret via Hermes's profile-aware credential helpers without touching os.environ.

    Prefers ``agent.web_search_provider.get_provider_env`` so keys stored only in
    ``~/.hermes/.env`` (not yet mirrored into ``os.environ``) are visible while
    still honoring active profile secret scopes and failing closed under
    multiplexing. Falls back to ``agent.secret_scope.get_secret`` on older
    Hermes releases without ``get_provider_env``.
    """
    try:
        from agent.secret_scope import UnscopedSecretError
    except ImportError:
        UnscopedSecretError = ()  # type: ignore[assignment,misc]

    try:
        from agent.web_search_provider import get_provider_env
    except ImportError:
        get_provider_env = None  # type: ignore[assignment]

    if callable(get_provider_env):
        try:
            value = get_provider_env(name)
        except UnscopedSecretError:
            return None
    else:
        try:
            from agent.secret_scope import get_secret as _hermes_secret
        except ImportError:
            return None
        try:
            value = _hermes_secret(name)
        except UnscopedSecretError:
            return None

    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped or None


def load_web_venice_config() -> dict[str, Any]:
    """Return the ``web.venice`` mapping from Hermes ``config.yaml``, or ``{}``."""
    try:
        from hermes_cli.config import load_config
    except ImportError:
        return {}
    try:
        cfg = load_config()
    except Exception as exc:
        logger.debug("Could not load Hermes config for web.venice: %s", exc)
        return {}
    if not isinstance(cfg, dict):
        return {}
    web_cfg = cfg.get("web")
    if not isinstance(web_cfg, dict):
        return {}
    venice_cfg = web_cfg.get("venice")
    return venice_cfg if isinstance(venice_cfg, dict) else {}


def resolve_base_url(
    *,
    plugin_base_url: str | None = None,
    venice_cfg: dict[str, Any] | None = None,
) -> str:
    env_url = get_secret("VENICE_BASE_URL")
    if env_url:
        return normalize_base_url(env_url)
    if isinstance(plugin_base_url, str) and plugin_base_url.strip():
        return normalize_base_url(plugin_base_url)
    cfg_url = (venice_cfg or {}).get("base_url")
    if isinstance(cfg_url, str) and cfg_url.strip():
        return normalize_base_url(cfg_url)
    return DEFAULT_BASE_URL


def _extract_error_detail(details: Any) -> str | None:
    """Extract the first human-readable validation message from a Venice ``DetailedError.details`` object."""
    if not isinstance(details, dict):
        return None
    root_errors = details.get("_errors")
    if isinstance(root_errors, list):
        for entry in root_errors:
            if isinstance(entry, str) and entry.strip():
                return entry.strip()
    for field, value in details.items():
        if field == "_errors":
            continue
        if isinstance(value, dict):
            field_errors = value.get("_errors")
            if isinstance(field_errors, list):
                for entry in field_errors:
                    if isinstance(entry, str) and entry.strip():
                        return f"{field}: {entry.strip()}"
        elif isinstance(value, str) and value.strip():
            return f"{field}: {value.strip()}"
    return None


def format_http_error(status: int, raw_body: bytes) -> str:
    message = f"Venice API returned HTTP {status}"
    if not raw_body:
        return message
    try:
        parsed = json.loads(raw_body.decode("utf-8", errors="replace"))
    except ValueError:
        text = raw_body.decode("utf-8", errors="replace").strip()
        return f"{message}: {text[:400]}" if text else message
    if not isinstance(parsed, dict):
        return message

    detail = parsed.get("error") or parsed.get("message")
    if isinstance(detail, dict):
        detail = detail.get("message") or json.dumps(detail)
    parts: list[str] = [str(detail) if detail else message]

    issues = parsed.get("issues")
    if isinstance(issues, list) and issues:
        first_issue = issues[0]
        if isinstance(first_issue, dict) and first_issue.get("message"):
            parts.append(str(first_issue["message"]))
    else:
        detailed_msg = _extract_error_detail(parsed.get("details"))
        if detailed_msg and detailed_msg not in parts[0]:
            parts.append(detailed_msg)

    id_parts: list[str] = []
    req_id = parsed.get("venice_request_id")
    if isinstance(req_id, str) and req_id.strip():
        id_parts.append(f"request_id={req_id.strip()}")
    inf_id = parsed.get("inference_request_id")
    if (
        isinstance(inf_id, str)
        and inf_id.strip()
        and inf_id.strip() != (req_id.strip() if isinstance(req_id, str) else "")
    ):
        id_parts.append(f"inference_request_id={inf_id.strip()}")
    if id_parts:
        parts.append(f"({', '.join(id_parts)})")
    return " ".join(parts)


def post_json(
    url: str,
    payload: dict[str, Any],
    api_key: str,
    *,
    timeout: float = _SEARCH_TIMEOUT_SECONDS,
    max_response_bytes: int = _MAX_SEARCH_RESPONSE_BYTES,
) -> Any:
    """POST JSON to Venice with Bearer auth and return the parsed JSON body."""
    if not can_send_credentials(url):
        raise VeniceAPIError(
            "Refusing to send VENICE_API_KEY over non-HTTPS, non-loopback URL."
        )
    encoded = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=encoded,
        method="POST",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": _USER_AGENT,
        },
    )
    try:
        with _open_request(request, timeout=timeout) as response:
            body = response.read(max_response_bytes + 1)
    except urllib.error.HTTPError as exc:
        try:
            err_body = exc.read(64 * 1024)
        except Exception:
            err_body = b""
        raise VeniceAPIError(
            format_http_error(exc.code, err_body), status=exc.code
        ) from exc
    except urllib.error.URLError as exc:
        raise VeniceAPIError(f"Could not reach Venice API: {exc.reason}") from exc
    except TimeoutError as exc:
        raise VeniceAPIError("Venice API request timed out.") from exc

    if len(body) > max_response_bytes:
        limit_mb = max_response_bytes // (1024 * 1024)
        raise VeniceAPIError(
            f"Venice API response exceeded the {limit_mb} MiB safety cap."
        )
    try:
        return json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise VeniceAPIError("Venice API returned invalid JSON.") from exc
