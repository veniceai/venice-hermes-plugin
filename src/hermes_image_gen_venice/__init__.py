"""Venice AI image generation, editing, and upscaling plugin for Hermes Agent.

Venice exposes synchronous image APIs at https://api.venice.ai/api/v1:

* ``POST /image/generate`` — text-to-image generation
* ``POST /image/edit`` — single-image prompt-driven editing
* ``POST /image/multi-edit`` — multi-reference image editing
* ``POST /image/upscale`` — 2x/4x post-generation upscaling
* ``GET /models?type=image`` and ``GET /models?type=inpaint`` — live catalogs

Hermes loads this plugin via ``PluginManager`` (from a ``hermes plugins
install`` clone, ``$HERMES_HOME/plugins/image_gen/venice-image/``, or the
``hermes_agent.plugins`` Python entry point) and calls ``register(ctx)``.
"""

from __future__ import annotations

import base64
import json
import logging
import mimetypes
import threading
import time
import urllib.error
import urllib.request
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, NamedTuple
from urllib.parse import urlparse

__version__ = "0.1.0"

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://api.venice.ai/api/v1"
DEFAULT_MODEL = "krea-2-turbo"
DEFAULT_EDIT_MODEL = "firered-image-edit"
DEFAULT_FORMAT = "png"
DEFAULT_SAFE_MODE = True
DEFAULT_HIDE_WATERMARK = True
DEFAULT_UPSCALE_SCALE = 2
DEFAULT_UPSCALE_CREATIVITY = 0.01

_VALID_FORMATS = frozenset({"png", "webp", "jpeg"})
_CATALOG_TTL_SECONDS = 300.0
_CATALOG_RETRY_SECONDS = 60.0
_CATALOG_TIMEOUT_SECONDS = 8.0
_REQUEST_TIMEOUT_SECONDS = 120.0
_MAX_CATALOG_BYTES = 8 * 1024 * 1024
_MAX_RESPONSE_IMAGE_BYTES = 50 * 1024 * 1024
_MAX_SOURCE_IMAGE_BYTES = 25 * 1024 * 1024
_MAX_MULTI_EDIT_BODY_BYTES = 32 * 1024 * 1024
_USER_AGENT = f"venice-hermes-image-plugin/{__version__}"

_ASPECT_RATIO_MAP: dict[str, str] = {
    "landscape": "16:9",
    "square": "1:1",
    "portrait": "9:16",
}

# Dimensions divisible by both 8 and 16 so pixel-based models work out of the box.
_PIXEL_DIMENSIONS_MAP: dict[str, tuple[int, int]] = {
    "landscape": (1280, 720),
    "square": (1024, 1024),
    "portrait": (720, 1280),
}

_CONTENT_TYPE_EXTENSIONS: dict[str, str] = {
    "image/png": "png",
    "image/jpeg": "jpg",
    "image/jpg": "jpg",
    "image/webp": "webp",
}

_HERMES_RESOLUTION_ENUM = ("1K", "2K")

# Curated fallback catalog used when the live Venice catalog cannot be fetched.
_FALLBACK_IMAGE_MODELS: tuple[dict[str, Any], ...] = (
    {
        "id": "krea-2-turbo",
        "name": "Krea 2 Turbo",
        "privacy": "private",
        "constraints": {
            "defaultResolution": "1K",
            "resolutions": ["1K", "2K"],
            "aspectRatios": ["1:1", "16:9", "9:16", "3:2", "2:3", "4:3", "3:4"],
            "defaultAspectRatio": "1:1",
            "widthHeightDivisor": 8,
        },
        "pricing": {"resolutions": {"1K": {"usd": 0.04}, "2K": {"usd": 0.06}}},
    },
    {
        "id": "z-image-turbo",
        "name": "Z-Image Turbo",
        "privacy": "private",
        "constraints": {"widthHeightDivisor": 8},
        "pricing": {"generation": {"usd": 0.01}},
    },
    {
        "id": "venice-sd35",
        "name": "Venice SD35",
        "privacy": "private",
        "constraints": {"widthHeightDivisor": 16},
        "pricing": {"generation": {"usd": 0.01}},
    },
    {
        "id": "flux-2-pro",
        "name": "Flux 2 Pro",
        "privacy": "anonymized",
        "constraints": {
            "aspectRatios": ["1:1", "16:9", "9:16", "3:2", "2:3", "3:4", "4:5"],
            "defaultAspectRatio": "1:1",
            "widthHeightDivisor": 1,
        },
        "pricing": {"generation": {"usd": 0.03}},
    },
    {
        "id": "seedream-v5-5",
        "name": "Seedream V5.5",
        "privacy": "anonymized",
        "constraints": {
            "defaultResolution": "1K",
            "resolutions": ["1K", "1.5K", "2K", "4K"],
            "aspectRatios": ["1:1", "16:9", "9:16", "3:2", "2:3", "4:3", "3:4"],
            "defaultAspectRatio": "1:1",
            "widthHeightDivisor": 1,
        },
        "pricing": {"resolutions": {"1K": {"usd": 0.0255}, "2K": {"usd": 0.051}}},
    },
    {
        "id": "qwen-image-3",
        "name": "Qwen Image 3",
        "privacy": "anonymized",
        "constraints": {
            "defaultResolution": "1K",
            "resolutions": ["1K", "2K"],
            "aspectRatios": ["1:1", "16:9", "9:16", "3:2", "2:3", "3:4", "4:5"],
            "defaultAspectRatio": "1:1",
            "widthHeightDivisor": 1,
        },
        "pricing": {"resolutions": {"1K": {"usd": 0.04}, "2K": {"usd": 0.04}}},
    },
    {
        "id": "krea-3",
        "name": "Krea 3",
        "privacy": "anonymized",
        "constraints": {
            "defaultResolution": "1K",
            "resolutions": ["1K", "2K", "4K"],
            "aspectRatios": ["1:1", "16:9", "9:16", "3:2", "2:3", "3:4", "4:5"],
            "defaultAspectRatio": "1:1",
            "widthHeightDivisor": 1,
        },
        "pricing": {"resolutions": {"1K": {"usd": 0.07}, "2K": {"usd": 0.1}}},
    },
    {
        "id": "grok-imagine-image-2-0",
        "name": "Grok Imagine 2.0",
        "privacy": "private",
        "constraints": {
            "defaultResolution": "1K",
            "resolutions": ["1K", "2K"],
            "aspectRatios": ["1:1", "16:9", "9:16", "4:3", "3:2", "2:3", "3:4"],
            "defaultAspectRatio": "1:1",
            "widthHeightDivisor": 1,
        },
        "pricing": {"resolutions": {"1K": {"usd": 0.07}, "2K": {"usd": 0.1}}},
    },
    {
        "id": "gpt-image-2",
        "name": "GPT Image 2",
        "privacy": "anonymized",
        "constraints": {
            "defaultResolution": "1K",
            "resolutions": ["1K", "2K", "4K"],
            "aspectRatios": ["1:1", "16:9", "9:16", "3:2", "2:3", "4:3", "3:4"],
            "defaultAspectRatio": "1:1",
            "widthHeightDivisor": 1,
        },
        "pricing": {"resolutions": {"1K": {"usd": 0.27}, "2K": {"usd": 0.51}}},
    },
)

_FALLBACK_EDIT_MODELS: tuple[dict[str, Any], ...] = (
    {
        "id": "firered-image-edit",
        "name": "FireRed",
        "privacy": "private",
        "constraints": {"combineImages": True},
        "pricing": {"inpaint": {"usd": 0.04}},
    },
    {
        "id": "qwen-edit-uncensored",
        "name": "Qwen Edit Uncensored",
        "privacy": "private",
        "constraints": {"combineImages": True},
        "pricing": {"inpaint": {"usd": 0.04}},
    },
    {
        "id": "seedream-v5-5-edit",
        "name": "Seedream V5.5 Edit",
        "privacy": "anonymized",
        "constraints": {
            "combineImages": True,
            "maxInputImages": 10,
            "resolutions": ["1K", "1.5K", "2K", "4K"],
        },
        "pricing": {"inpaint": {"usd": 0.0255}},
    },
    {
        "id": "qwen-image-3-edit",
        "name": "Qwen Image 3 Edit",
        "privacy": "anonymized",
        "constraints": {"combineImages": True, "resolutions": ["1K", "2K"]},
        "pricing": {"inpaint": {"usd": 0.04}},
    },
    {
        "id": "krea-3-edit",
        "name": "Krea 3 Edit",
        "privacy": "anonymized",
        "constraints": {
            "combineImages": True,
            "maxInputImages": 8,
            "resolutions": ["1K", "2K", "4K"],
        },
        "pricing": {"inpaint": {"usd": 0.07}},
    },
    {
        "id": "grok-imagine-image-2-0-edit",
        "name": "Grok Imagine 2.0 Edit",
        "privacy": "private",
        "constraints": {
            "combineImages": True,
            "maxInputImages": 5,
            "resolutions": ["1K", "2K"],
        },
        "pricing": {"inpaint": {"usd": 0.07}},
    },
    {
        "id": "gpt-image-2-edit",
        "name": "GPT Image 2 Edit",
        "privacy": "anonymized",
        "constraints": {
            "combineImages": True,
            "maxInputImages": 16,
            "resolutions": ["1K", "2K", "4K"],
        },
        "pricing": {"inpaint": {"usd": 0.34}},
    },
)

_FALLBACK_IMAGE_MAP: dict[str, dict[str, Any]] = {
    entry["id"]: entry for entry in _FALLBACK_IMAGE_MODELS
}
_FALLBACK_EDIT_MAP: dict[str, dict[str, Any]] = {
    entry["id"]: entry for entry in _FALLBACK_EDIT_MODELS
}


class _Catalog(NamedTuple):
    image_models: dict[str, dict[str, Any]]
    edit_models: dict[str, dict[str, Any]]
    fetched_at: float  # time.monotonic()


_cache_lock = threading.Lock()
_catalogs: dict[str, _Catalog] = {}
# Base URL -> (time.monotonic() of failure, whether the request had an API key).
_failures: dict[str, tuple[float, bool]] = {}
_refreshing: set[str] = set()


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    # Never follow redirects, so VENICE_API_KEY is never forwarded to another host.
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


_OPENER = urllib.request.build_opener(_NoRedirect)


class _VeniceAPIError(RuntimeError):
    """Structured error raised when a Venice HTTP request fails."""

    def __init__(self, message: str, *, error_type: str = "provider_error") -> None:
        super().__init__(message)
        self.error_type = error_type


def _catalog_key(base_url: str) -> str:
    return base_url.strip().rstrip("/")


def _can_send_credentials(base_url: str) -> bool:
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


def _is_positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _retry_blocked(
    failure: tuple[float, bool] | None, *, has_key: bool, now: float
) -> bool:
    if failure is None:
        return False
    failed_at, failed_with_key = failure
    return now - failed_at < _CATALOG_RETRY_SECONDS and (failed_with_key or not has_key)


def _get_secret(name: str) -> str | None:
    """Read a secret from Hermes's active profile scope without touching os.environ."""
    try:
        from agent.secret_scope import UnscopedSecretError, get_secret
    except ImportError:
        return None
    try:
        value = get_secret(name)
    except UnscopedSecretError:
        return None
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped or None


def _load_image_gen_configs() -> tuple[dict[str, Any], dict[str, Any]]:
    """Return ``(image_gen_cfg, image_gen_venice_cfg)`` from config.yaml."""
    try:
        from hermes_cli.config import load_config
    except ImportError:
        return {}, {}
    try:
        cfg = load_config()
    except Exception as exc:
        logger.debug("Could not load Hermes config for venice-image: %s", exc)
        return {}, {}
    if not isinstance(cfg, dict):
        return {}, {}
    image_gen = cfg.get("image_gen")
    if not isinstance(image_gen, dict):
        return {}, {}
    venice_cfg = image_gen.get("venice")
    return image_gen, venice_cfg if isinstance(venice_cfg, dict) else {}


def _resolve_base_url(venice_cfg: dict[str, Any] | None = None) -> str:
    env_url = _get_secret("VENICE_BASE_URL")
    if env_url:
        return _catalog_key(env_url)
    cfg_url = (venice_cfg or {}).get("base_url")
    if isinstance(cfg_url, str) and cfg_url.strip():
        return _catalog_key(cfg_url)
    return DEFAULT_BASE_URL


def _resolve_safe_mode(venice_cfg: dict[str, Any]) -> bool:
    raw = venice_cfg.get("safe_mode")
    if isinstance(raw, bool):
        return raw
    return DEFAULT_SAFE_MODE


def _resolve_hide_watermark(venice_cfg: dict[str, Any]) -> bool:
    raw = venice_cfg.get("hide_watermark")
    if isinstance(raw, bool):
        return raw
    return DEFAULT_HIDE_WATERMARK


def _resolve_format(venice_cfg: dict[str, Any]) -> str:
    raw = venice_cfg.get("format")
    if isinstance(raw, str):
        normalized = raw.strip().lower()
        if normalized == "jpg":
            normalized = "jpeg"
        if normalized in _VALID_FORMATS:
            return normalized
    return DEFAULT_FORMAT


def _usd_amount(value: Any) -> Decimal | None:
    if isinstance(value, dict):
        value = value.get("usd")
    if value is None or isinstance(value, bool):
        return None
    try:
        return Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError):
        return None


def _format_usd(amount: Decimal) -> str:
    normalized = format(amount.normalize(), "f")
    if "." not in normalized:
        return f"${amount:.2f}"
    whole, _, frac = normalized.partition(".")
    if len(frac) < 2:
        return f"${whole}.{frac.ljust(2, '0')}"
    return f"${whole}.{frac[:4].rstrip('0') or '00'}"


def _format_price(pricing: Any) -> str:
    """Format a compact picker price string from Venice's ``model_spec.pricing``."""
    if not isinstance(pricing, dict):
        return ""
    flat = _usd_amount(pricing.get("generation"))
    if flat is not None:
        return f"{_format_usd(flat)}/image"
    resolutions = pricing.get("resolutions")
    if isinstance(resolutions, dict) and resolutions:
        preferred = resolutions.get("1K")
        if preferred is None:
            preferred = next(iter(resolutions.values()))
        amount = _usd_amount(preferred)
        if amount is not None:
            suffix = "/1K" if "1K" in resolutions else "/image"
            return f"{_format_usd(amount)}{suffix}"
    inpaint = _usd_amount(pricing.get("inpaint"))
    if inpaint is not None:
        return f"{_format_usd(inpaint)}/edit"
    return ""


def _parse_models_payload(
    payload: Any, *, expected_type: str
) -> dict[str, dict[str, Any]]:
    """Normalise a ``GET /models?type=...`` response into a catalog keyed by id."""
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, list):
        return {}

    models: dict[str, dict[str, Any]] = {}
    for raw_model in data:
        if not isinstance(raw_model, dict):
            continue
        model_id = raw_model.get("id")
        if not isinstance(model_id, str) or not model_id.strip():
            continue
        model_type = raw_model.get("type")
        if model_type and model_type != expected_type:
            continue

        model_spec = raw_model.get("model_spec")
        if not isinstance(model_spec, dict):
            model_spec = {}
        if model_spec.get("offline"):
            continue

        constraints = model_spec.get("constraints")
        pricing = model_spec.get("pricing")
        normalized_id = model_id.strip()
        models[normalized_id] = {
            "id": normalized_id,
            "name": str(model_spec.get("name") or normalized_id),
            "privacy": str(model_spec.get("privacy") or "").strip().lower(),
            "constraints": constraints if isinstance(constraints, dict) else {},
            "pricing": pricing if isinstance(pricing, dict) else {},
            "description": str(model_spec.get("description") or "").strip(),
        }
    return models


def _fetch_models_by_type(
    base_url: str,
    model_type: str,
    api_key: str | None,
    timeout: float,
) -> dict[str, dict[str, Any]] | None:
    request = urllib.request.Request(f"{base_url}/models?type={model_type}")
    if api_key and _can_send_credentials(base_url):
        request.add_header("Authorization", f"Bearer {api_key}")
    request.add_header("Accept", "application/json")
    request.add_header("User-Agent", _USER_AGENT)
    try:
        with _OPENER.open(request, timeout=timeout) as response:
            raw = response.read(_MAX_CATALOG_BYTES + 1)
        if len(raw) > _MAX_CATALOG_BYTES:
            raise ValueError("Venice catalog response is too large")
        return _parse_models_payload(
            json.loads(raw.decode("utf-8")), expected_type=model_type
        )
    except Exception as exc:
        logger.debug(
            "Venice %s model catalog fetch from %s failed: %s",
            model_type,
            base_url,
            exc,
        )
        return None


def _fetch_catalog(
    base_url: str,
    api_key: str | None,
    *,
    timeout: float = _CATALOG_TIMEOUT_SECONDS,
    force_refresh: bool = False,
) -> _Catalog | None:
    base = _catalog_key(base_url)
    if not base:
        return None
    if api_key and not _can_send_credentials(base):
        api_key = None

    with _cache_lock:
        cached = _catalogs.get(base)
        failure = _failures.get(base)
    now = time.monotonic()
    if not force_refresh:
        if cached and now - cached.fetched_at < _CATALOG_TTL_SECONDS:
            return cached
        if _retry_blocked(failure, has_key=bool(api_key), now=now):
            return cached

    image_models = _fetch_models_by_type(base, "image", api_key, timeout)
    edit_models = _fetch_models_by_type(base, "inpaint", api_key, timeout)
    if image_models is None and edit_models is None:
        with _cache_lock:
            _failures[base] = (time.monotonic(), bool(api_key))
        return cached

    catalog = _Catalog(
        image_models=(
            image_models
            if image_models is not None
            else (cached.image_models if cached else dict(_FALLBACK_IMAGE_MAP))
        ),
        edit_models=(
            edit_models
            if edit_models is not None
            else (cached.edit_models if cached else dict(_FALLBACK_EDIT_MAP))
        ),
        fetched_at=time.monotonic(),
    )
    with _cache_lock:
        _catalogs[base] = catalog
        _failures.pop(base, None)
    return catalog


def _refresh_in_background(base_url: str) -> None:
    base = _catalog_key(base_url)
    if not base:
        return
    api_key = _get_secret("VENICE_API_KEY")
    if api_key and not _can_send_credentials(base):
        api_key = None
    with _cache_lock:
        if base in _refreshing or _retry_blocked(
            _failures.get(base), has_key=bool(api_key), now=time.monotonic()
        ):
            return
        _refreshing.add(base)

    def refresh() -> None:
        try:
            _fetch_catalog(base, api_key, force_refresh=True)
        finally:
            with _cache_lock:
                _refreshing.discard(base)

    try:
        threading.Thread(
            target=refresh, name="venice-image-catalog-refresh", daemon=True
        ).start()
    except RuntimeError as exc:
        logger.debug("Could not start Venice image catalog refresh: %s", exc)
        with _cache_lock:
            _refreshing.discard(base)


def _cached_catalog(base_url: str) -> _Catalog | None:
    """Return cached catalog without blocking on network I/O."""
    base = _catalog_key(base_url)
    if not base:
        return None
    with _cache_lock:
        cached = _catalogs.get(base)
    if cached is None or time.monotonic() - cached.fetched_at >= _CATALOG_TTL_SECONDS:
        _refresh_in_background(base)
    return cached


def _effective_catalog_maps(
    catalog: _Catalog | None,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    if catalog is None:
        return _FALLBACK_IMAGE_MAP, _FALLBACK_EDIT_MAP
    return (
        catalog.image_models or _FALLBACK_IMAGE_MAP,
        catalog.edit_models or _FALLBACK_EDIT_MAP,
    )


def _format_strengths(
    entry: dict[str, Any], edit_models: dict[str, dict[str, Any]]
) -> str:
    parts: list[str] = []
    privacy = entry.get("privacy")
    if privacy == "private":
        parts.append("Private")
    elif privacy == "anonymized":
        parts.append("Anonymized")

    constraints = entry.get("constraints") or {}
    resolutions = constraints.get("resolutions")
    if isinstance(resolutions, list) and resolutions:
        clean_res = [str(item) for item in resolutions if item]
        if len(clean_res) >= 2:
            parts.append(f"{clean_res[0]}–{clean_res[-1]}")
        elif clean_res:
            parts.append(clean_res[0])

    if f"{entry['id']}-edit" in edit_models:
        parts.append("edit pair")
    return " · ".join(parts)


def _resolve_active_model(
    explicit: Any,
    image_gen_cfg: dict[str, Any],
    venice_cfg: dict[str, Any],
) -> str:
    for candidate in (
        explicit,
        venice_cfg.get("model"),
        image_gen_cfg.get("model"),
    ):
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
    return DEFAULT_MODEL


def _resolve_edit_model(
    active_model: str,
    venice_cfg: dict[str, Any],
    edit_models: dict[str, dict[str, Any]],
) -> str:
    if active_model in edit_models or active_model.endswith("-edit"):
        return active_model
    configured_edit = venice_cfg.get("edit_model")
    if isinstance(configured_edit, str) and configured_edit.strip():
        return configured_edit.strip()
    paired = f"{active_model}-edit"
    if paired in edit_models:
        return paired
    return DEFAULT_EDIT_MODEL


def _max_input_images(edit_metadata: dict[str, Any] | None) -> int:
    """Return Venice's input image cap for an edit model.

    Per Venice's multi-edit documentation: read ``constraints.maxInputImages``;
    when absent, the cap is 3 (or 1 when ``combineImages`` is ``false``).
    """
    constraints = (edit_metadata or {}).get("constraints") or {}
    if constraints.get("combineImages") is False:
        return 1
    max_inputs = constraints.get("maxInputImages")
    if _is_positive_int(max_inputs):
        return int(max_inputs)
    return 3


def _supported_hermes_resolutions(metadata: dict[str, Any] | None) -> list[str]:
    constraints = (metadata or {}).get("constraints") or {}
    resolutions = constraints.get("resolutions")
    if not isinstance(resolutions, list):
        return []
    supported = {str(item).strip().upper() for item in resolutions}
    return [value for value in _HERMES_RESOLUTION_ENUM if value in supported]


def _snap_dimension(value: int, divisor: int) -> int:
    if divisor <= 1:
        return value
    snapped = max(divisor, (value // divisor) * divisor)
    return snapped


def _pick_aspect_ratio(aspect_ratio: str, supported: list[Any]) -> str:
    desired = _ASPECT_RATIO_MAP.get(aspect_ratio, "16:9")
    supported_strs = [str(item).strip() for item in supported if item]
    if not supported_strs or desired in supported_strs:
        return desired
    # Fallback to common alternatives with matching orientation.
    orientation_fallbacks = {
        "landscape": ("16:9", "3:2", "4:3", "5:4", "1:1"),
        "square": ("1:1",),
        "portrait": ("9:16", "2:3", "3:4", "4:5", "1:1"),
    }
    for candidate in orientation_fallbacks.get(aspect_ratio, ("1:1",)):
        if candidate in supported_strs:
            return candidate
    return supported_strs[0]


def _build_generate_payload(
    model_id: str,
    prompt: str,
    aspect_ratio: str,
    *,
    metadata: dict[str, Any] | None,
    resolution: str | None = None,
    safe_mode: bool = DEFAULT_SAFE_MODE,
    output_format: str = DEFAULT_FORMAT,
    hide_watermark: bool = DEFAULT_HIDE_WATERMARK,
) -> dict[str, Any]:
    """Build a ``POST /image/generate`` body matching the model's sizing constraints."""
    payload: dict[str, Any] = {
        "model": model_id,
        "prompt": prompt,
        "format": output_format,
        "safe_mode": safe_mode,
        "hide_watermark": hide_watermark,
    }

    constraints = (metadata or {}).get("constraints") or {}
    aspect_ratios = constraints.get("aspectRatios")
    resolutions = constraints.get("resolutions")

    if isinstance(aspect_ratios, list) and aspect_ratios:
        payload["aspect_ratio"] = _pick_aspect_ratio(aspect_ratio, aspect_ratios)
        if isinstance(resolutions, list) and resolutions and resolution:
            requested_res = str(resolution).strip().upper()
            supported_res = {
                str(r).strip().upper(): str(r).strip() for r in resolutions
            }
            if requested_res in supported_res:
                payload["resolution"] = supported_res[requested_res]
    elif metadata is None:
        # Unknown model outside cached/fallback catalogs: send aspect_ratio rather
        # than pixel dimensions, since modern Venice models reject width/height.
        payload["aspect_ratio"] = _ASPECT_RATIO_MAP.get(aspect_ratio, "16:9")
    else:
        divisor_raw = constraints.get("widthHeightDivisor")
        divisor = int(divisor_raw) if _is_positive_int(divisor_raw) else 16
        raw_w, raw_h = _PIXEL_DIMENSIONS_MAP.get(aspect_ratio, (1280, 720))
        payload["width"] = _snap_dimension(raw_w, divisor)
        payload["height"] = _snap_dimension(raw_h, divisor)

    return payload


def _build_edit_request(
    edit_model: str,
    prompt: str,
    sources: list[str],
    *,
    edit_metadata: dict[str, Any] | None,
    resolution: str | None = None,
    safe_mode: bool = DEFAULT_SAFE_MODE,
    output_format: str = DEFAULT_FORMAT,
) -> tuple[str, dict[str, Any]]:
    """Return ``(endpoint_path, payload)`` for ``/image/edit`` or ``/image/multi-edit``.

    ``/image/edit`` accepts ``model`` and ``image``; ``/image/multi-edit``
    requires ``modelId`` and ``images`` (strict schema, ``additionalProperties:
    false``). ``aspect_ratio`` is intentionally omitted so Venice infers the
    source image's orientation rather than forcing Hermes's default landscape.
    """
    if len(sources) > 1:
        endpoint = "/image/multi-edit"
        payload: dict[str, Any] = {
            "modelId": edit_model,
            "prompt": prompt,
            "images": sources,
            "output_format": output_format,
            "safe_mode": safe_mode,
        }
    else:
        endpoint = "/image/edit"
        payload = {
            "model": edit_model,
            "prompt": prompt,
            "image": sources[0],
            "output_format": output_format,
            "safe_mode": safe_mode,
        }

    constraints = (edit_metadata or {}).get("constraints") or {}
    resolutions = constraints.get("resolutions")
    if isinstance(resolutions, list) and resolutions and resolution:
        requested_res = str(resolution).strip().upper()
        supported_res = {str(r).strip().upper(): str(r).strip() for r in resolutions}
        if requested_res in supported_res:
            payload["resolution"] = supported_res[requested_res]

    return endpoint, payload


def _check_local_read_allowed(path: Path) -> None:
    """Enforce Hermes's file-safety guard when reading local source images."""
    try:
        from agent.file_safety import get_read_block_error
    except ImportError:
        return
    error = get_read_block_error(str(path))
    if error:
        raise _VeniceAPIError(
            f"Refusing to read source image {path}: {error}",
            error_type="invalid_input",
        )


def _prepare_source_image(source: str) -> str:
    """Normalise a source image reference for Venice's JSON edit endpoints.

    ``http://``, ``https://``, and ``data:`` URLs pass through unchanged. Local
    file paths are checked against Hermes's file-safety guard, bounded to 25 MB,
    and encoded as data URLs.
    """
    cleaned = source.strip()
    if cleaned.startswith(("https://", "http://", "data:")):
        return cleaned

    path = Path(cleaned).expanduser()
    _check_local_read_allowed(path)
    if not path.is_file():
        raise _VeniceAPIError(
            f"Source image file does not exist: {path}",
            error_type="invalid_input",
        )
    size = path.stat().st_size
    if size <= 0:
        raise _VeniceAPIError(
            f"Source image file is empty: {path}",
            error_type="invalid_input",
        )
    if size > _MAX_SOURCE_IMAGE_BYTES:
        raise _VeniceAPIError(
            f"Source image file exceeds Venice's 25 MB limit: {path}",
            error_type="invalid_input",
        )
    raw = path.read_bytes()
    mime, _ = mimetypes.guess_type(str(path))
    if not mime or not mime.startswith("image/"):
        mime = "image/png"
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _error_type_for_status(status: int) -> str:
    return {
        400: "invalid_request",
        401: "authentication_error",
        402: "insufficient_balance",
        403: "permission_denied",
        404: "not_found",
        413: "payload_too_large",
        415: "invalid_content_type",
        422: "content_policy_violation",
        429: "rate_limited",
    }.get(status, "provider_error")


def _format_http_error(status: int, raw_body: bytes) -> str:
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
    parts: list[str] = []
    if detail:
        parts.append(str(detail))
    else:
        parts.append(message)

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
    return " ".join(parts)


def _post_json(
    url: str,
    payload: dict[str, Any],
    api_key: str,
    *,
    timeout: float = _REQUEST_TIMEOUT_SECONDS,
    max_body_bytes: int | None = None,
) -> tuple[bytes, str, dict[str, str]]:
    if not _can_send_credentials(url):
        raise _VeniceAPIError(
            "Refusing to send VENICE_API_KEY over non-HTTPS, non-loopback URL.",
            error_type="invalid_config",
        )
    encoded = json.dumps(payload).encode("utf-8")
    if max_body_bytes is not None and len(encoded) > max_body_bytes:
        raise _VeniceAPIError(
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
            "Accept": "application/json, image/png, image/jpeg, image/webp",
            "User-Agent": _USER_AGENT,
        },
    )
    try:
        with _OPENER.open(request, timeout=timeout) as response:
            body = response.read(_MAX_RESPONSE_IMAGE_BYTES + 1)
            if len(body) > _MAX_RESPONSE_IMAGE_BYTES:
                raise _VeniceAPIError(
                    "Venice returned an image response exceeding the 50 MB safety cap.",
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
        raise _VeniceAPIError(
            _format_http_error(exc.code, err_body),
            error_type=_error_type_for_status(exc.code),
        ) from exc
    except urllib.error.URLError as exc:
        raise _VeniceAPIError(
            f"Could not reach Venice API: {exc.reason}",
            error_type="network_error",
        ) from exc


def _extension_for_response(content_type: str, fallback_format: str) -> str:
    if content_type in _CONTENT_TYPE_EXTENSIONS:
        return _CONTENT_TYPE_EXTENSIONS[content_type]
    return "jpg" if fallback_format == "jpeg" else fallback_format


def _sniff_b64_extension(image_b64: str, fallback: str) -> str:
    """Detect the real image format from base64 magic bytes.

    Some Venice models (such as ``flux-2-pro``) return JPEG bytes inside a
    JSON response even when ``format: "png"`` was requested; sniffing the
    header keeps the saved filename extension accurate for viewers and
    messaging gateways.
    """
    try:
        # 16 base64 chars decode to 12 bytes, enough for PNG/JPEG/WEBP/GIF headers.
        head = base64.b64decode(image_b64[:16], validate=False)
    except Exception:
        return fallback
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if head.startswith(b"\xff\xd8\xff"):
        return "jpg"
    if len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "webp"
    if head.startswith((b"GIF87a", b"GIF89a")):
        return "gif"
    return fallback


def _parse_venice_headers(headers: dict[str, str]) -> dict[str, Any]:
    extra: dict[str, Any] = {}
    if headers.get("x-venice-is-blurred", "").strip().lower() == "true":
        extra["blurred"] = True
    if headers.get("x-venice-is-content-violation", "").strip().lower() == "true":
        extra["content_violation"] = True
    return extra


def _upscale_image_b64(
    base_url: str,
    api_key: str,
    image_b64: str,
    *,
    scale: int = DEFAULT_UPSCALE_SCALE,
    creativity: float = DEFAULT_UPSCALE_CREATIVITY,
) -> tuple[str, str]:
    body, content_type, _headers = _post_json(
        f"{base_url}/image/upscale",
        {"image": image_b64, "scale": scale, "creativity": creativity},
        api_key,
    )
    if not body:
        raise _VeniceAPIError(
            "Venice upscale endpoint returned an empty image.",
            error_type="empty_response",
        )
    ext = _extension_for_response(content_type, "png")
    return base64.b64encode(body).decode("ascii"), ext


def invalidate_catalog_cache() -> None:
    """Drop cached image and edit model catalogs."""
    with _cache_lock:
        _catalogs.clear()
        _failures.clear()


VeniceImageGenProvider: type[Any] | None = None

try:
    from agent.image_gen_provider import (
        DEFAULT_ASPECT_RATIO,
        ImageGenProvider,
        error_response,
        normalize_reference_images,
        resolve_aspect_ratio,
        save_b64_image,
        success_response,
    )
except ImportError:
    # Keep package metadata importable outside the Hermes Python environment.
    pass
else:

    class _VeniceImageGenProvider(ImageGenProvider):
        """Venice AI image generation, editing, and upscaling backend."""

        @property
        def name(self) -> str:
            return "venice"

        @property
        def display_name(self) -> str:
            return "Venice AI"

        def is_available(self) -> bool:
            return bool(_get_secret("VENICE_API_KEY"))

        def get_setup_schema(self) -> dict[str, Any]:
            return {
                "name": "Venice AI",
                "badge": "paid",
                "tag": (
                    "Privacy-first image generation, editing, and upscaling "
                    "(Krea 2 Turbo, Flux, Seedream, Qwen Image, GPT Image, SD3.5)"
                ),
                "env_vars": [
                    {
                        "key": "VENICE_API_KEY",
                        "prompt": "Venice API key",
                        "url": "https://venice.ai/settings/api",
                    }
                ],
            }

        def list_models(self) -> list[dict[str, Any]]:
            _, venice_cfg = _load_image_gen_configs()
            base_url = _resolve_base_url(venice_cfg)
            catalog = _fetch_catalog(base_url, _get_secret("VENICE_API_KEY"))
            image_models, edit_models = _effective_catalog_maps(catalog)

            rows: list[dict[str, Any]] = []
            ordered_ids = list(image_models)
            if DEFAULT_MODEL in image_models:
                ordered_ids.remove(DEFAULT_MODEL)
                ordered_ids.insert(0, DEFAULT_MODEL)

            for model_id in ordered_ids:
                entry = image_models[model_id]
                rows.append(
                    {
                        "id": model_id,
                        "display": entry.get("name") or model_id,
                        "strengths": _format_strengths(entry, edit_models),
                        "price": _format_price(entry.get("pricing")),
                    }
                )
            return rows

        def default_model(self) -> str:
            return DEFAULT_MODEL

        def capabilities(self) -> dict[str, Any]:
            image_gen_cfg, venice_cfg = _load_image_gen_configs()
            base_url = _resolve_base_url(venice_cfg)
            image_models, edit_models = _effective_catalog_maps(
                _cached_catalog(base_url)
            )
            active_model = _resolve_active_model(None, image_gen_cfg, venice_cfg)
            edit_model = _resolve_edit_model(active_model, venice_cfg, edit_models)

            caps: dict[str, Any] = {
                "modalities": ["text", "image"],
                "max_reference_images": _max_input_images(edit_models.get(edit_model)),
                "supports_upscale": True,
            }
            active_meta = image_models.get(active_model) or edit_models.get(
                active_model
            )
            if _supported_hermes_resolutions(active_meta):
                caps["creative_controls"] = ["resolution"]
            return caps

        def generate(
            self,
            prompt: str,
            aspect_ratio: str = DEFAULT_ASPECT_RATIO,
            *,
            image_url: str | None = None,
            reference_image_urls: list[str] | None = None,
            **kwargs: Any,
        ) -> dict[str, Any]:
            cleaned_prompt = (prompt or "").strip()
            aspect = resolve_aspect_ratio(aspect_ratio)
            image_gen_cfg, venice_cfg = _load_image_gen_configs()
            requested_model = _resolve_active_model(
                kwargs.get("model"), image_gen_cfg, venice_cfg
            )

            if not cleaned_prompt:
                return error_response(
                    error="Prompt is required and must be a non-empty string.",
                    error_type="invalid_input",
                    provider=self.name,
                    model=requested_model,
                    prompt="",
                    aspect_ratio=aspect,
                )

            api_key = _get_secret("VENICE_API_KEY")
            if not api_key:
                return error_response(
                    error=(
                        "VENICE_API_KEY is not set. Add it to ~/.hermes/.env "
                        "(create a key at https://venice.ai/settings/api)."
                    ),
                    error_type="missing_credentials",
                    provider=self.name,
                    model=requested_model,
                    prompt=cleaned_prompt,
                    aspect_ratio=aspect,
                )

            base_url = _resolve_base_url(venice_cfg)
            if not _can_send_credentials(base_url):
                return error_response(
                    error=(
                        "Refusing to send VENICE_API_KEY over non-HTTPS, "
                        "non-loopback URL."
                    ),
                    error_type="invalid_config",
                    provider=self.name,
                    model=requested_model,
                    prompt=cleaned_prompt,
                    aspect_ratio=aspect,
                )

            catalog = _fetch_catalog(base_url, api_key)
            image_models, edit_models = _effective_catalog_maps(catalog)
            safe_mode = _resolve_safe_mode(venice_cfg)
            output_format = _resolve_format(venice_cfg)
            hide_watermark = _resolve_hide_watermark(venice_cfg)
            resolution = kwargs.get("resolution")
            if not isinstance(resolution, str) or not resolution.strip():
                resolution = None
            should_upscale = bool(kwargs.get("upscale"))

            raw_sources: list[str] = []
            if isinstance(image_url, str) and image_url.strip():
                raw_sources.append(image_url.strip())
            raw_sources.extend(normalize_reference_images(reference_image_urls) or [])
            is_edit = bool(raw_sources)

            active_model = requested_model
            try:
                if is_edit:
                    active_model = _resolve_edit_model(
                        requested_model, venice_cfg, edit_models
                    )
                    edit_meta = edit_models.get(active_model)
                    cap = _max_input_images(edit_meta)
                    prepared_sources = [
                        _prepare_source_image(src) for src in raw_sources[:cap]
                    ]
                    endpoint, payload = _build_edit_request(
                        active_model,
                        cleaned_prompt,
                        prepared_sources,
                        edit_metadata=edit_meta,
                        resolution=resolution,
                        safe_mode=safe_mode,
                        output_format=output_format,
                    )
                    body, content_type, headers = _post_json(
                        f"{base_url}{endpoint}",
                        payload,
                        api_key,
                        max_body_bytes=(
                            _MAX_MULTI_EDIT_BODY_BYTES
                            if endpoint == "/image/multi-edit"
                            else None
                        ),
                    )
                    if not body:
                        raise _VeniceAPIError(
                            "Venice edit endpoint returned an empty image.",
                            error_type="empty_response",
                        )
                    image_b64 = base64.b64encode(body).decode("ascii")
                    ext = _extension_for_response(content_type, output_format)
                    extra = _parse_venice_headers(headers)
                    modality = "image"
                else:
                    gen_meta = image_models.get(active_model)
                    payload = _build_generate_payload(
                        active_model,
                        cleaned_prompt,
                        aspect,
                        metadata=gen_meta,
                        resolution=resolution,
                        safe_mode=safe_mode,
                        output_format=output_format,
                        hide_watermark=hide_watermark,
                    )
                    body, content_type, headers = _post_json(
                        f"{base_url}/image/generate", payload, api_key
                    )
                    extra = _parse_venice_headers(headers)
                    if content_type.startswith("image/"):
                        image_b64 = base64.b64encode(body).decode("ascii")
                        ext = _extension_for_response(content_type, output_format)
                    else:
                        try:
                            data = json.loads(body.decode("utf-8"))
                        except ValueError as exc:
                            raise _VeniceAPIError(
                                "Venice returned an unreadable JSON response.",
                                error_type="provider_error",
                            ) from exc
                        images = data.get("images") if isinstance(data, dict) else None
                        if (
                            not isinstance(images, list)
                            or not images
                            or not isinstance(images[0], str)
                            or not images[0].strip()
                        ):
                            raise _VeniceAPIError(
                                "Venice returned no image data.",
                                error_type="empty_response",
                            )
                        image_b64 = images[0].strip()
                        ext = "jpg" if output_format == "jpeg" else output_format
                    modality = "text"

                if should_upscale:
                    try:
                        image_b64, ext = _upscale_image_b64(
                            base_url, api_key, image_b64
                        )
                        extra["upscaled"] = True
                        extra["upscale_factor"] = DEFAULT_UPSCALE_SCALE
                    except Exception as exc:
                        logger.warning(
                            "Venice upscale failed; keeping original image: %s", exc
                        )
                        extra["upscaled"] = False
                        extra["upscale_error"] = str(exc)

                ext = _sniff_b64_extension(image_b64, ext)
                safe_prefix = (
                    f"venice_{active_model.replace('/', '_').replace(':', '_')}"
                )
                saved_path = save_b64_image(
                    image_b64, prefix=safe_prefix, extension=ext
                )
                return success_response(
                    image=str(saved_path),
                    model=active_model,
                    prompt=cleaned_prompt,
                    aspect_ratio=aspect,
                    provider=self.name,
                    modality=modality,
                    extra=extra or None,
                )
            except _VeniceAPIError as exc:
                return error_response(
                    error=str(exc),
                    error_type=exc.error_type,
                    provider=self.name,
                    model=active_model,
                    prompt=cleaned_prompt,
                    aspect_ratio=aspect,
                )
            except Exception as exc:
                return error_response(
                    error=str(exc),
                    error_type=type(exc).__name__,
                    provider=self.name,
                    model=active_model,
                    prompt=cleaned_prompt,
                    aspect_ratio=aspect,
                )

    VeniceImageGenProvider = _VeniceImageGenProvider


def register(ctx: Any) -> None:
    """Register the Venice AI image generation backend with Hermes Agent."""
    if VeniceImageGenProvider is None:
        raise RuntimeError(
            "Hermes Agent is not importable. Install this package in the "
            "same Python environment as Hermes Agent."
        )
    ctx.register_image_gen_provider(VeniceImageGenProvider())


__all__ = (
    "DEFAULT_EDIT_MODEL",
    "DEFAULT_MODEL",
    "VeniceImageGenProvider",
    "__version__",
    "invalidate_catalog_cache",
    "register",
)
