"""Shared HTTP, credential, config, and error helpers for ``venice-media``."""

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
_CATALOG_TTL_SECONDS = 300.0
_CATALOG_RETRY_SECONDS = 60.0
_CATALOG_TIMEOUT_SECONDS = 8.0
_REQUEST_TIMEOUT_SECONDS = 120.0
_MAX_CATALOG_BYTES = 8 * 1024 * 1024
_MAX_RESPONSE_IMAGE_BYTES = 50 * 1024 * 1024
_MAX_RESPONSE_VIDEO_BYTES = 200 * 1024 * 1024
_USER_AGENT = f"venice-hermes-media-plugin/{__version__}"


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
    """Open a request through Hermes's credentialed URL helper when available.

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

    def __init__(self, message: str, *, error_type: str = "provider_error") -> None:
        super().__init__(message)
        self.error_type = error_type


def catalog_key(base_url: str) -> str:
    return base_url.strip().rstrip("/")


def can_send_credentials(base_url: str) -> bool:
    """Return ``True`` when an API key may be sent to *base_url*.

    Requires HTTPS, except for loopback hosts, so a plain ``http://`` base URL
    never carries the key across the network unencrypted.
    """
    try:
        parsed = urlparse(base_url)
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


def is_positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def retry_blocked(
    failure: tuple[float, bool] | None, *, has_key: bool, now: float
) -> bool:
    if failure is None:
        return False
    failed_at, failed_with_key = failure
    return now - failed_at < _CATALOG_RETRY_SECONDS and (failed_with_key or not has_key)


def get_secret(name: str) -> str | None:
    """Read a secret from Hermes's active profile scope or profile .env without touching os.environ.

    Checks ``agent.secret_scope.get_secret`` first (authoritative under an active
    profile scope, and fail-closed under multiplexing). When no profile scope is
    bound and the key is not yet mirrored into the process environment, falls
    back to ``hermes_cli.config.get_env_value`` so keys saved only in
    ``~/.hermes/.env`` are still visible.
    """
    try:
        from agent.secret_scope import UnscopedSecretError
        from agent.secret_scope import get_secret as _hermes_secret
    except ImportError:
        return None
    try:
        value = _hermes_secret(name)
    except UnscopedSecretError:
        return None
    if isinstance(value, str) and value.strip():
        return value.strip()

    try:
        from agent.secret_scope import current_secret_scope
    except ImportError:
        current_secret_scope = None  # type: ignore[assignment]
    if callable(current_secret_scope) and current_secret_scope() is not None:
        return None

    try:
        from hermes_cli.config import get_env_value
    except ImportError:
        return None
    try:
        fallback = get_env_value(name)
    except UnscopedSecretError:
        return None
    except Exception:
        return None
    if not isinstance(fallback, str):
        return None
    stripped = fallback.strip()
    return stripped or None


def load_section_configs(section: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return ``(section_cfg, section_venice_cfg)`` from Hermes ``config.yaml``."""
    try:
        from hermes_cli.config import load_config
    except ImportError:
        return {}, {}
    try:
        cfg = load_config()
    except Exception as exc:
        logger.debug("Could not load Hermes config for %s: %s", section, exc)
        return {}, {}
    if not isinstance(cfg, dict):
        return {}, {}
    sec = cfg.get(section)
    if not isinstance(sec, dict):
        return {}, {}
    venice_cfg = sec.get("venice")
    return sec, venice_cfg if isinstance(venice_cfg, dict) else {}


def resolve_base_url(venice_cfg: dict[str, Any] | None = None) -> str:
    env_url = get_secret("VENICE_BASE_URL")
    if env_url:
        return catalog_key(env_url)
    cfg_url = (venice_cfg or {}).get("base_url")
    if isinstance(cfg_url, str) and cfg_url.strip():
        return catalog_key(cfg_url)
    return DEFAULT_BASE_URL


def error_type_for_status(status: int) -> str:
    return {
        400: "invalid_request",
        401: "authentication_error",
        402: "insufficient_balance",
        403: "permission_denied",
        404: "not_found",
        409: "conflict",
        413: "payload_too_large",
        415: "invalid_content_type",
        422: "content_policy_violation",
        429: "rate_limited",
        504: "timeout",
    }.get(status, "provider_error")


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

    suggested = parsed.get("suggested_prompt")
    if isinstance(suggested, str) and suggested.strip():
        parts.append(f"Suggested prompt: {suggested.strip()}")
    recommended = parsed.get("recommended_model")
    if isinstance(recommended, str) and recommended.strip():
        parts.append(f"Recommended model: {recommended.strip()}")

    credits_refunded = parsed.get("credits_refunded")
    if isinstance(credits_refunded, bool):
        parts.append(
            "Credits refunded." if credits_refunded else "Credits not refunded."
        )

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


def get_json(
    url: str,
    *,
    api_key: str | None = None,
    timeout: float = _CATALOG_TIMEOUT_SECONDS,
    max_bytes: int = _MAX_CATALOG_BYTES,
) -> Any:
    request = urllib.request.Request(url)
    if api_key and can_send_credentials(url):
        request.add_header("Authorization", f"Bearer {api_key}")
    request.add_header("Accept", "application/json")
    request.add_header("User-Agent", _USER_AGENT)
    with _open_request(request, timeout=timeout) as response:
        raw = response.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise ValueError("Venice JSON response exceeded size limit")
    return json.loads(raw.decode("utf-8"))


def post_json(
    url: str,
    payload: dict[str, Any],
    api_key: str,
    *,
    accept: str = "application/json, image/png, image/jpeg, image/webp, video/mp4",
    timeout: float = _REQUEST_TIMEOUT_SECONDS,
    max_body_bytes: int | None = None,
    max_response_bytes: int = _MAX_RESPONSE_IMAGE_BYTES,
) -> tuple[bytes, str, dict[str, str]]:
    if not can_send_credentials(url):
        raise VeniceAPIError(
            "Refusing to send VENICE_API_KEY over non-HTTPS, non-loopback URL.",
            error_type="invalid_config",
        )
    encoded = json.dumps(payload).encode("utf-8")
    if max_body_bytes is not None and len(encoded) > max_body_bytes:
        raise VeniceAPIError(
            f"Request payload ({len(encoded)} bytes) exceeds Venice's "
            f"{max_body_bytes // (1024 * 1024)} MiB limit.",
            error_type="payload_too_large",
        )
    request = urllib.request.Request(
        url,
        data=encoded,
        method="POST",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": accept,
            "User-Agent": _USER_AGENT,
        },
    )
    try:
        with _open_request(request, timeout=timeout) as response:
            body = response.read(max_response_bytes + 1)
            if len(body) > max_response_bytes:
                limit_mb = max_response_bytes // (1024 * 1024)
                raise VeniceAPIError(
                    f"Venice returned a media response exceeding the {limit_mb} MB safety cap.",
                    error_type="provider_error",
                )
            content_type = (
                (response.headers.get("Content-Type") or "")
                .split(";", 1)[0]
                .strip()
                .lower()
            )
            headers = {k.lower(): v for k, v in response.headers.items()}
            return body, content_type, headers
    except urllib.error.HTTPError as exc:
        try:
            err_body = exc.read(64 * 1024)
        except Exception:
            err_body = b""
        raise VeniceAPIError(
            format_http_error(exc.code, err_body),
            error_type=error_type_for_status(exc.code),
        ) from exc
    except urllib.error.URLError as exc:
        raise VeniceAPIError(
            f"Could not reach Venice API: {exc.reason}",
            error_type="network_error",
        ) from exc


def fetch_presigned_download(
    url: str,
    *,
    timeout: float = 180.0,
    max_response_bytes: int = _MAX_RESPONSE_VIDEO_BYTES,
) -> tuple[bytes, str]:
    """Download a finished video from a pre-signed ``download_url`` without sending credentials."""
    if not can_send_credentials(url):
        raise VeniceAPIError(
            "Refusing to download media from a non-HTTPS, non-loopback URL.",
            error_type="invalid_config",
        )
    request = urllib.request.Request(
        url,
        method="GET",
        headers={"User-Agent": _USER_AGENT, "Accept": "video/mp4, video/*, */*"},
    )
    try:
        with _open_request(request, timeout=timeout) as response:
            body = response.read(max_response_bytes + 1)
            if len(body) > max_response_bytes:
                limit_mb = max_response_bytes // (1024 * 1024)
                raise VeniceAPIError(
                    f"Downloaded video exceeded the {limit_mb} MB safety cap.",
                    error_type="provider_error",
                )
            content_type = (
                (response.headers.get("Content-Type") or "")
                .split(";", 1)[0]
                .strip()
                .lower()
            )
            return body, content_type
    except urllib.error.HTTPError as exc:
        try:
            err_body = exc.read(64 * 1024)
        except Exception:
            err_body = b""
        raise VeniceAPIError(
            format_http_error(exc.code, err_body),
            error_type=error_type_for_status(exc.code),
        ) from exc
    except urllib.error.URLError as exc:
        raise VeniceAPIError(
            f"Could not download media from Venice download URL: {exc.reason}",
            error_type="network_error",
        ) from exc


def revoke_presigned_download(url: str, *, timeout: float = 10.0) -> None:
    """Best-effort ``DELETE`` to revoke a single-purpose Venice ``download_url``."""
    if not can_send_credentials(url):
        return
    request = urllib.request.Request(
        url,
        method="DELETE",
        headers={"User-Agent": _USER_AGENT},
    )
    try:
        with _open_request(request, timeout=timeout):
            pass
    except Exception as exc:
        logger.debug("Could not revoke Venice download URL: %s", exc)
