"""Venice AI text-to-video and image-to-video provider for Hermes Agent."""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from typing import Any, NamedTuple

from . import _http

logger = logging.getLogger(__name__)

DEFAULT_VIDEO_MODEL = "grok-imagine-1-5-private"
DEFAULT_POLL_INTERVAL_SECONDS = 5.0
DEFAULT_POLL_TIMEOUT_SECONDS = 600.0
_MAX_INLINE_IMAGE_CHARS = 16_000_000

_VARIANT_TOKEN_RE = re.compile(r"-(?:text|image|reference)-to-video(?=-|$)")
_DURATION_SECONDS_RE = re.compile(r"^(\d+)s?$", re.IGNORECASE)

_VIDEO_CONTENT_TYPE_EXTENSIONS: dict[str, str] = {
    "video/mp4": "mp4",
    "video/webm": "webm",
    "video/quicktime": "mov",
    "video/x-matroska": "mkv",
}

_FALLBACK_VIDEO_MODELS: tuple[dict[str, Any], ...] = (
    {
        "id": "grok-imagine-1-5-text-to-video-private",
        "name": "Grok Imagine 1.5",
        "privacy": "private",
        "constraints": {
            "model_type": "text-to-video",
            "aspect_ratios": ["16:9", "4:3", "3:2", "1:1", "2:3", "3:4", "9:16"],
            "resolutions": ["480p", "720p", "1080p"],
            "durations": [f"{s}s" for s in range(1, 16)],
            "audio": True,
            "audio_configurable": False,
        },
    },
    {
        "id": "grok-imagine-1-5-image-to-video-private",
        "name": "Grok Imagine 1.5",
        "privacy": "private",
        "constraints": {
            "model_type": "image-to-video",
            "aspect_ratios": [],
            "resolutions": ["480p", "720p", "1080p"],
            "durations": [f"{s}s" for s in range(1, 16)],
            "audio": True,
            "audio_configurable": False,
        },
    },
    {
        "id": "grok-imagine-1-5-reference-to-video-private",
        "name": "Grok Imagine 1.5 R2V",
        "privacy": "private",
        "constraints": {
            "model_type": "image-to-video",
            "aspect_ratios": ["16:9", "4:3", "3:2", "1:1", "2:3", "3:4", "9:16"],
            "resolutions": ["480p", "720p"],
            "durations": [f"{s}s" for s in range(1, 16)],
            "audio": True,
            "audio_configurable": False,
        },
    },
    {
        "id": "wan-2-7-text-to-video",
        "name": "Wan 2.7",
        "privacy": "anonymized",
        "constraints": {
            "model_type": "text-to-video",
            "aspect_ratios": ["16:9", "9:16", "1:1"],
            "resolutions": ["720p", "1080p"],
            "durations": ["5s", "10s", "15s"],
            "audio": False,
            "audio_configurable": False,
        },
    },
    {
        "id": "wan-2-7-image-to-video",
        "name": "Wan 2.7",
        "privacy": "anonymized",
        "constraints": {
            "model_type": "image-to-video",
            "aspect_ratios": [],
            "resolutions": ["720p", "1080p"],
            "durations": ["5s", "10s", "15s"],
            "audio": False,
            "audio_configurable": False,
        },
    },
    {
        "id": "minimax-h3-max-text-to-video",
        "name": "MiniMax H3 Max",
        "privacy": "private",
        "constraints": {
            "model_type": "text-to-video",
            "aspect_ratios": ["16:9", "21:9", "4:3", "1:1", "3:4", "9:16"],
            "resolutions": ["480P", "768P", "1080P"],
            "durations": [f"{s}s" for s in range(5, 16)],
            "audio": True,
            "audio_configurable": False,
        },
    },
    {
        "id": "minimax-h3-max-image-to-video",
        "name": "MiniMax H3 Max",
        "privacy": "private",
        "constraints": {
            "model_type": "image-to-video",
            "aspect_ratios": [],
            "resolutions": ["480P", "768P", "1080P"],
            "durations": [f"{s}s" for s in range(5, 16)],
            "audio": True,
            "audio_configurable": False,
        },
    },
    {
        "id": "kling-o3-pro-text-to-video",
        "name": "Kling O3 Pro",
        "privacy": "anonymized",
        "constraints": {
            "model_type": "text-to-video",
            "aspect_ratios": ["16:9", "9:16", "1:1"],
            "resolutions": [],
            "durations": [f"{s}s" for s in range(3, 16)],
            "audio": True,
            "audio_configurable": True,
        },
    },
    {
        "id": "kling-o3-pro-image-to-video",
        "name": "Kling O3 Pro",
        "privacy": "anonymized",
        "constraints": {
            "model_type": "image-to-video",
            "aspect_ratios": [],
            "resolutions": [],
            "durations": [f"{s}s" for s in range(3, 16)],
            "audio": True,
            "audio_configurable": True,
        },
    },
    {
        "id": "vidu-q3-text-to-video",
        "name": "Vidu Q3",
        "privacy": "anonymized",
        "constraints": {
            "model_type": "text-to-video",
            "aspect_ratios": ["16:9", "9:16", "4:3", "3:4", "1:1"],
            "resolutions": ["360p", "540p", "720p", "1080p"],
            "durations": ["3s", "5s", "8s", "10s", "12s", "14s", "16s"],
            "audio": True,
            "audio_configurable": False,
        },
    },
    {
        "id": "vidu-q3-image-to-video",
        "name": "Vidu Q3",
        "privacy": "anonymized",
        "constraints": {
            "model_type": "image-to-video",
            "aspect_ratios": [],
            "resolutions": ["360p", "540p", "720p", "1080p"],
            "durations": ["3s", "5s", "8s", "10s", "12s", "14s", "16s"],
            "audio": True,
            "audio_configurable": False,
        },
    },
)


class _VideoCatalog(NamedTuple):
    models: dict[str, dict[str, Any]]
    families: dict[str, dict[str, Any]]
    fetched_at: float


_cache_lock = threading.Lock()
_catalogs: dict[str, _VideoCatalog] = {}
_failures: dict[str, tuple[float, bool]] = {}
_refreshing: set[str] = set()


def _family_id_for(model_id: str) -> str:
    return _VARIANT_TOKEN_RE.sub("", model_id).strip("-") or model_id


def _variant_role(model_id: str, model_type: str) -> str | None:
    if model_type not in ("text-to-video", "image-to-video"):
        return None
    if "-reference-to-video" in model_id:
        return "reference"
    if model_type == "image-to-video":
        return "image"
    return "text"


def _build_families(models: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    families: dict[str, dict[str, Any]] = {}
    for model_id, entry in models.items():
        constraints = entry.get("constraints") or {}
        role = _variant_role(model_id, str(constraints.get("model_type") or ""))
        if role is None:
            continue
        fam_id = _family_id_for(model_id)
        family = families.setdefault(
            fam_id,
            {
                "id": fam_id,
                "name": entry.get("name") or fam_id,
                "privacy": entry.get("privacy") or "",
                "variants": {},
            },
        )
        # Prefer non-R2V display name for the family label.
        if role == "text" and entry.get("name"):
            family["name"] = entry["name"]
        if entry.get("privacy"):
            family["privacy"] = entry["privacy"]
        family["variants"][role] = entry
    return families


def _parse_video_payload(payload: Any) -> dict[str, dict[str, Any]]:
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
        if model_type and model_type != "video":
            continue
        spec = raw_model.get("model_spec")
        if not isinstance(spec, dict):
            spec = {}
        if spec.get("offline"):
            continue
        constraints = spec.get("constraints")
        normalized_id = model_id.strip()
        models[normalized_id] = {
            "id": normalized_id,
            "name": str(spec.get("name") or normalized_id),
            "privacy": str(spec.get("privacy") or "").strip().lower(),
            "constraints": constraints if isinstance(constraints, dict) else {},
        }
    return models


_FALLBACK_VIDEO_MAP: dict[str, dict[str, Any]] = {
    entry["id"]: entry for entry in _FALLBACK_VIDEO_MODELS
}
_FALLBACK_FAMILIES: dict[str, dict[str, Any]] = _build_families(_FALLBACK_VIDEO_MAP)


def _fetch_video_catalog(
    base_url: str,
    api_key: str | None,
    *,
    timeout: float = _http._CATALOG_TIMEOUT_SECONDS,
    force_refresh: bool = False,
) -> _VideoCatalog | None:
    base = _http.catalog_key(base_url)
    if not base:
        return None
    if api_key and not _http.can_send_credentials(base):
        api_key = None

    with _cache_lock:
        cached = _catalogs.get(base)
        failure = _failures.get(base)
    now = time.monotonic()
    if not force_refresh:
        if cached and now - cached.fetched_at < _http._CATALOG_TTL_SECONDS:
            return cached
        if _http.retry_blocked(failure, has_key=bool(api_key), now=now):
            return cached

    try:
        payload = _http.get_json(
            f"{base}/models?type=video", api_key=api_key, timeout=timeout
        )
        models = _parse_video_payload(payload)
    except Exception as exc:
        logger.debug("Venice video model catalog fetch from %s failed: %s", base, exc)
        with _cache_lock:
            _failures[base] = (time.monotonic(), bool(api_key))
        return cached

    catalog = _VideoCatalog(
        models=models,
        families=_build_families(models),
        fetched_at=time.monotonic(),
    )
    with _cache_lock:
        _catalogs[base] = catalog
        _failures.pop(base, None)
    return catalog


def _refresh_in_background(base_url: str) -> None:
    base = _http.catalog_key(base_url)
    if not base:
        return
    api_key = _http.get_secret("VENICE_API_KEY")
    if api_key and not _http.can_send_credentials(base):
        api_key = None
    with _cache_lock:
        if base in _refreshing or _http.retry_blocked(
            _failures.get(base), has_key=bool(api_key), now=time.monotonic()
        ):
            return
        _refreshing.add(base)

    def refresh() -> None:
        try:
            _fetch_video_catalog(base, api_key, force_refresh=True)
        finally:
            with _cache_lock:
                _refreshing.discard(base)

    try:
        threading.Thread(
            target=refresh, name="venice-video-catalog-refresh", daemon=True
        ).start()
    except RuntimeError as exc:
        logger.debug("Could not start Venice video catalog refresh: %s", exc)
        with _cache_lock:
            _refreshing.discard(base)


def _cached_video_catalog(base_url: str) -> _VideoCatalog | None:
    base = _http.catalog_key(base_url)
    if not base:
        return None
    with _cache_lock:
        cached = _catalogs.get(base)
    if (
        cached is None
        or time.monotonic() - cached.fetched_at >= _http._CATALOG_TTL_SECONDS
    ):
        _refresh_in_background(base)
    return cached


def _effective_video_catalog(
    catalog: _VideoCatalog | None,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    if catalog is None or not catalog.families:
        return _FALLBACK_VIDEO_MAP, _FALLBACK_FAMILIES
    return catalog.models, catalog.families


def _parse_durations(constraints: dict[str, Any]) -> list[tuple[int, str]]:
    raw = constraints.get("durations")
    if not isinstance(raw, list):
        return []
    parsed: list[tuple[int, str]] = []
    for item in raw:
        text = str(item).strip()
        match = _DURATION_SECONDS_RE.match(text)
        if match:
            parsed.append((int(match.group(1)), text))
    parsed.sort(key=lambda pair: pair[0])
    return parsed


def _pick_duration(
    requested: int | None, constraints: dict[str, Any]
) -> tuple[int, str]:
    supported = _parse_durations(constraints)
    if not supported:
        seconds = int(requested) if isinstance(requested, int) and requested > 0 else 5
        return seconds, f"{seconds}s"
    target = int(requested) if isinstance(requested, int) and requested > 0 else 5
    best = min(supported, key=lambda pair: (abs(pair[0] - target), pair[0] > target))
    return best


def _pick_resolution(requested: str | None, constraints: dict[str, Any]) -> str | None:
    raw = constraints.get("resolutions")
    if not isinstance(raw, list) or not raw:
        return None
    supported = [str(item).strip() for item in raw if str(item).strip()]
    if not supported:
        return None
    if requested:
        req_lower = requested.strip().lower()
        for value in supported:
            if value.lower() == req_lower:
                return value
    # Prefer 720p as balanced default when available, else first supported value.
    for preferred in ("720p", "768p", "1080p", "480p"):
        for value in supported:
            if value.lower() == preferred:
                return value
    return supported[0]


def _pick_aspect_ratio(
    requested: str | None, constraints: dict[str, Any]
) -> str | None:
    raw = constraints.get("aspect_ratios")
    if not isinstance(raw, list) or not raw:
        return None
    supported = [str(item).strip() for item in raw if str(item).strip()]
    if not supported:
        return None
    if requested:
        req = requested.strip()
        for value in supported:
            if value.lower() == req.lower():
                return value
    for fallback in ("16:9", "1:1", "9:16"):
        if fallback in supported:
            return fallback
    return supported[0]


def _resolve_active_video_model(
    explicit: Any,
    video_gen_cfg: dict[str, Any],
    venice_cfg: dict[str, Any],
) -> str:
    for candidate in (
        explicit,
        _http.get_secret("VENICE_VIDEO_MODEL"),
        venice_cfg.get("model"),
        video_gen_cfg.get("model"),
    ):
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
    return DEFAULT_VIDEO_MODEL


def _resolve_target_variant(
    selected: str,
    *,
    models: dict[str, dict[str, Any]],
    families: dict[str, dict[str, Any]],
    has_image: bool,
    has_refs: bool,
) -> tuple[str, dict[str, Any] | None, str]:
    """Return ``(venice_model_id, metadata, modality)`` for a video request."""
    modality = "image" if (has_image or has_refs) else "text"

    # Exact raw Venice model ID configured by the user.
    if selected in models:
        return selected, models[selected], modality

    family = families.get(selected)
    if family is None:
        return selected, None, modality

    variants: dict[str, dict[str, Any]] = family["variants"]
    if has_refs and "reference" in variants:
        chosen = variants["reference"]
        return chosen["id"], chosen, "image"
    if (has_image or has_refs) and "image" in variants:
        chosen = variants["image"]
        return chosen["id"], chosen, "image"
    if (has_image or has_refs) and "reference" in variants:
        chosen = variants["reference"]
        return chosen["id"], chosen, "image"
    if not (has_image or has_refs) and "text" in variants:
        chosen = variants["text"]
        return chosen["id"], chosen, "text"

    if has_image or has_refs:
        raise _http.VeniceAPIError(
            f"Video model '{selected}' does not support image-to-video. "
            "Omit image_url for text-to-video or pick a model family that "
            "supports image-to-video.",
            error_type="modality_unsupported",
        )
    raise _http.VeniceAPIError(
        f"Video model '{selected}' requires an input image (image_url).",
        error_type="modality_unsupported",
    )


def _build_queue_payload(
    venice_model_id: str,
    prompt: str,
    *,
    metadata: dict[str, Any] | None,
    image_url: str | None = None,
    reference_image_urls: list[str] | None = None,
    duration: int | None = None,
    aspect_ratio: str | None = None,
    resolution: str | None = None,
    negative_prompt: str | None = None,
    audio: bool | None = None,
) -> tuple[dict[str, Any], int, str]:
    """Return ``(payload, duration_seconds, effective_aspect_ratio)`` for ``POST /video/queue``."""
    constraints = (metadata or {}).get("constraints") or {}
    dur_seconds, dur_str = _pick_duration(duration, constraints)

    payload: dict[str, Any] = {
        "model": venice_model_id,
        "prompt": prompt,
        "duration": dur_str,
    }

    eff_aspect = _pick_aspect_ratio(aspect_ratio, constraints)
    if eff_aspect:
        payload["aspect_ratio"] = eff_aspect

    eff_resolution = _pick_resolution(resolution, constraints)
    if eff_resolution:
        payload["resolution"] = eff_resolution

    if negative_prompt and negative_prompt.strip():
        payload["negative_prompt"] = negative_prompt.strip()

    if audio is not None and constraints.get("audio_configurable") is True:
        payload["audio"] = bool(audio)

    is_reference_variant = "-reference-to-video" in venice_model_id
    refs = [
        s.strip()
        for s in (reference_image_urls or [])
        if isinstance(s, str) and s.strip()
    ]
    if is_reference_variant:
        all_refs: list[str] = []
        if image_url and image_url.strip():
            all_refs.append(image_url.strip())
        all_refs.extend(refs)
        if all_refs:
            payload["reference_image_urls"] = all_refs[:7]
    elif image_url and image_url.strip():
        payload["image_url"] = image_url.strip()
    elif refs:
        payload["image_url"] = refs[0]

    return payload, dur_seconds, eff_aspect or (aspect_ratio or "")


def _format_video_strengths(family: dict[str, Any]) -> str:
    parts: list[str] = []
    privacy = family.get("privacy")
    if privacy == "private":
        parts.append("Private")
    elif privacy == "anonymized":
        parts.append("Anonymized")

    variants = family.get("variants") or {}
    modes: list[str] = []
    if "text" in variants:
        modes.append("T2V")
    if "image" in variants:
        modes.append("I2V")
    if "reference" in variants:
        modes.append("R2V")
    if modes:
        parts.append("/".join(modes))

    sample = variants.get("text") or variants.get("image") or variants.get("reference")
    constraints = (sample or {}).get("constraints") or {}
    durs = _parse_durations(constraints)
    if durs:
        parts.append(
            f"{durs[0][0]}–{durs[-1][0]}s" if len(durs) > 1 else f"{durs[0][0]}s"
        )
    if constraints.get("audio") is True:
        parts.append("audio")
    return " · ".join(parts)


def _family_modalities(family: dict[str, Any]) -> list[str]:
    variants = family.get("variants") or {}
    modalities: list[str] = []
    if "text" in variants:
        modalities.append("text")
    if "image" in variants or "reference" in variants:
        modalities.append("image")
    return modalities or ["text"]


def _resolve_poll_settings(venice_cfg: dict[str, Any]) -> tuple[float, float]:
    interval = venice_cfg.get("poll_interval_seconds")
    timeout = venice_cfg.get("timeout_seconds")
    poll_interval = (
        float(interval)
        if isinstance(interval, (int, float))
        and not isinstance(interval, bool)
        and interval > 0
        else DEFAULT_POLL_INTERVAL_SECONDS
    )
    poll_timeout = (
        float(timeout)
        if isinstance(timeout, (int, float))
        and not isinstance(timeout, bool)
        and timeout > 0
        else DEFAULT_POLL_TIMEOUT_SECONDS
    )
    return poll_interval, poll_timeout


def invalidate_video_catalog_cache() -> None:
    with _cache_lock:
        _catalogs.clear()
        _failures.clear()


VeniceVideoGenProvider: type[Any] | None = None

try:
    from agent.video_gen_provider import (
        COMMON_ASPECT_RATIOS,
        COMMON_RESOLUTIONS,
        DEFAULT_ASPECT_RATIO,
        DEFAULT_RESOLUTION,
        VideoGenProvider,
        error_response,
        save_bytes_video,
        success_response,
    )
except ImportError:
    pass
else:

    class _VeniceVideoGenProvider(VideoGenProvider):
        """Venice AI async text-to-video and image-to-video backend."""

        @property
        def name(self) -> str:
            return "venice"

        @property
        def display_name(self) -> str:
            return "Venice AI"

        def is_available(self) -> bool:
            return bool(_http.get_secret("VENICE_API_KEY"))

        def get_setup_schema(self) -> dict[str, Any]:
            return {
                "name": "Venice AI",
                "badge": "paid",
                "tag": (
                    "Privacy-first text-to-video & image-to-video "
                    "(Grok Imagine 1.5 Private, Wan 2.7, MiniMax H3, Kling O3, Vidu Q3)"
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
            _, venice_cfg = _http.load_section_configs("video_gen")
            base_url = _http.resolve_base_url(venice_cfg)
            catalog = _fetch_video_catalog(base_url, _http.get_secret("VENICE_API_KEY"))
            _, families = _effective_video_catalog(catalog)

            ordered_ids = list(families)
            if DEFAULT_VIDEO_MODEL in families:
                ordered_ids.remove(DEFAULT_VIDEO_MODEL)
                ordered_ids.insert(0, DEFAULT_VIDEO_MODEL)

            rows: list[dict[str, Any]] = []
            for fam_id in ordered_ids:
                fam = families[fam_id]
                rows.append(
                    {
                        "id": fam_id,
                        "display": fam.get("name") or fam_id,
                        "strengths": _format_video_strengths(fam),
                        "modalities": _family_modalities(fam),
                    }
                )
            return rows

        def default_model(self) -> str:
            return DEFAULT_VIDEO_MODEL

        def capabilities(self) -> dict[str, Any]:
            video_gen_cfg, venice_cfg = _http.load_section_configs("video_gen")
            base_url = _http.resolve_base_url(venice_cfg)
            models, families = _effective_video_catalog(_cached_video_catalog(base_url))
            selected = _resolve_active_video_model(None, video_gen_cfg, venice_cfg)

            family = families.get(selected)
            if family is not None:
                variants = family["variants"]
                modalities = _family_modalities(family)
                all_variants = list(variants.values())
                has_ref = "reference" in variants
            elif selected in models:
                entry = models[selected]
                mtype = str((entry.get("constraints") or {}).get("model_type") or "")
                modalities = ["image"] if mtype == "image-to-video" else ["text"]
                all_variants = [entry]
                has_ref = "-reference-to-video" in selected
            else:
                fallback = families.get(DEFAULT_VIDEO_MODEL)
                variants = fallback["variants"] if fallback else {}
                modalities = (
                    _family_modalities(fallback) if fallback else ["text", "image"]
                )
                all_variants = list(variants.values())
                has_ref = "reference" in variants

            ratios: list[str] = []
            resolutions: list[str] = []
            dur_values: list[int] = []
            supports_audio = False
            for variant in all_variants:
                c = variant.get("constraints") or {}
                for r in c.get("aspect_ratios") or []:
                    r_str = str(r).strip()
                    if r_str and r_str != "adaptive" and r_str not in ratios:
                        ratios.append(r_str)
                for res in c.get("resolutions") or []:
                    res_low = str(res).strip().lower()
                    if res_low and res_low not in resolutions:
                        resolutions.append(res_low)
                for sec, _label in _parse_durations(c):
                    dur_values.append(sec)
                if c.get("audio_configurable") is True or c.get("audio") is True:
                    supports_audio = True

            return {
                "modalities": modalities,
                "aspect_ratios": ratios or list(COMMON_ASPECT_RATIOS),
                "resolutions": resolutions or list(COMMON_RESOLUTIONS),
                "min_duration": min(dur_values) if dur_values else 1,
                "max_duration": max(dur_values) if dur_values else 15,
                "supports_audio": supports_audio,
                "supports_negative_prompt": True,
                "supports_seed": False,
                "supports_upscale": False,
                "max_reference_images": 7 if has_ref else 0,
                "max_inline_image_chars": _MAX_INLINE_IMAGE_CHARS,
            }

        def generate(
            self,
            prompt: str,
            *,
            model: str | None = None,
            image_url: str | None = None,
            reference_image_urls: list[str] | None = None,
            duration: int | None = None,
            aspect_ratio: str = DEFAULT_ASPECT_RATIO,
            resolution: str = DEFAULT_RESOLUTION,
            negative_prompt: str | None = None,
            audio: bool | None = None,
            seed: int | None = None,
            **kwargs: Any,
        ) -> dict[str, Any]:
            del seed, kwargs  # Venice /video/queue has no seed; ignore unknown kwargs.
            cleaned_prompt = (prompt or "").strip()
            video_gen_cfg, venice_cfg = _http.load_section_configs("video_gen")
            selected_model = _resolve_active_video_model(
                model, video_gen_cfg, venice_cfg
            )

            if not cleaned_prompt:
                return error_response(
                    error="Prompt is required and must be a non-empty string.",
                    error_type="invalid_input",
                    provider=self.name,
                    model=selected_model,
                    prompt="",
                    aspect_ratio=aspect_ratio,
                )

            api_key = _http.get_secret("VENICE_API_KEY")
            if not api_key:
                return error_response(
                    error=(
                        "VENICE_API_KEY is not set. Add it to ~/.hermes/.env "
                        "(create a key at https://venice.ai/settings/api)."
                    ),
                    error_type="missing_credentials",
                    provider=self.name,
                    model=selected_model,
                    prompt=cleaned_prompt,
                    aspect_ratio=aspect_ratio,
                )

            base_url = _http.resolve_base_url(venice_cfg)
            if not _http.can_send_credentials(base_url):
                return error_response(
                    error=(
                        "Refusing to send VENICE_API_KEY over non-HTTPS, "
                        "non-loopback URL."
                    ),
                    error_type="invalid_config",
                    provider=self.name,
                    model=selected_model,
                    prompt=cleaned_prompt,
                    aspect_ratio=aspect_ratio,
                )

            catalog = _fetch_video_catalog(base_url, api_key)
            models, families = _effective_video_catalog(catalog)
            clean_image = (
                image_url.strip()
                if isinstance(image_url, str) and image_url.strip()
                else None
            )
            clean_refs = [
                r.strip()
                for r in (reference_image_urls or [])
                if isinstance(r, str) and r.strip()
            ]
            poll_interval, poll_timeout = _resolve_poll_settings(venice_cfg)

            venice_model = selected_model
            try:
                venice_model, metadata, modality = _resolve_target_variant(
                    selected_model,
                    models=models,
                    families=families,
                    has_image=bool(clean_image),
                    has_refs=bool(clean_refs),
                )
                queue_payload, dur_seconds, eff_aspect = _build_queue_payload(
                    venice_model,
                    cleaned_prompt,
                    metadata=metadata,
                    image_url=clean_image,
                    reference_image_urls=clean_refs,
                    duration=duration,
                    aspect_ratio=aspect_ratio,
                    resolution=resolution,
                    negative_prompt=negative_prompt,
                    audio=audio,
                )

                q_body, _q_ct, _q_headers = _http.post_json(
                    f"{base_url}/video/queue",
                    queue_payload,
                    api_key,
                    accept="application/json",
                )
                try:
                    q_data = json.loads(q_body.decode("utf-8"))
                except ValueError as exc:
                    raise _http.VeniceAPIError(
                        "Venice /video/queue returned unreadable JSON.",
                        error_type="provider_error",
                    ) from exc

                queue_id = (
                    str(q_data.get("queue_id") or "").strip()
                    if isinstance(q_data, dict)
                    else ""
                )
                if not queue_id:
                    raise _http.VeniceAPIError(
                        "Venice /video/queue did not return a queue_id.",
                        error_type="provider_error",
                    )
                if isinstance(q_data.get("model"), str) and q_data["model"].strip():
                    venice_model = q_data["model"].strip()
                download_url = (
                    q_data.get("download_url").strip()
                    if isinstance(q_data.get("download_url"), str)
                    and q_data["download_url"].strip()
                    else None
                )

                video_bytes, content_type = self._poll_for_video(
                    base_url,
                    api_key,
                    venice_model=venice_model,
                    queue_id=queue_id,
                    download_url=download_url,
                    poll_interval=poll_interval,
                    poll_timeout=poll_timeout,
                )
                ext = _VIDEO_CONTENT_TYPE_EXTENSIONS.get(content_type, "mp4")
                safe_prefix = (
                    f"venice_{venice_model.replace('/', '_').replace(':', '_')}"
                )
                saved_path = save_bytes_video(
                    video_bytes, prefix=safe_prefix, extension=ext
                )
                return success_response(
                    video=str(saved_path),
                    model=venice_model,
                    prompt=cleaned_prompt,
                    modality=modality,
                    aspect_ratio=eff_aspect,
                    duration=dur_seconds,
                    provider=self.name,
                    extra={"queue_id": queue_id},
                )
            except _http.VeniceAPIError as exc:
                return error_response(
                    error=str(exc),
                    error_type=exc.error_type,
                    provider=self.name,
                    model=venice_model,
                    prompt=cleaned_prompt,
                    aspect_ratio=aspect_ratio,
                )
            except Exception as exc:
                return error_response(
                    error=str(exc),
                    error_type=type(exc).__name__,
                    provider=self.name,
                    model=venice_model,
                    prompt=cleaned_prompt,
                    aspect_ratio=aspect_ratio,
                )

        def _poll_for_video(
            self,
            base_url: str,
            api_key: str,
            *,
            venice_model: str,
            queue_id: str,
            download_url: str | None,
            poll_interval: float,
            poll_timeout: float,
        ) -> tuple[bytes, str]:
            deadline = time.monotonic() + poll_timeout
            while True:
                body, content_type, _headers = _http.post_json(
                    f"{base_url}/video/retrieve",
                    {
                        "model": venice_model,
                        "queue_id": queue_id,
                        "delete_media_on_completion": True,
                    },
                    api_key,
                    accept="video/mp4, application/json",
                    max_response_bytes=_http._MAX_RESPONSE_VIDEO_BYTES,
                )
                if content_type.startswith("video/"):
                    if not body:
                        raise _http.VeniceAPIError(
                            "Venice returned an empty video response.",
                            error_type="empty_response",
                        )
                    return body, content_type

                try:
                    status_data = json.loads(body.decode("utf-8"))
                except ValueError as exc:
                    raise _http.VeniceAPIError(
                        "Venice /video/retrieve returned an unreadable status body.",
                        error_type="provider_error",
                    ) from exc

                status = (
                    str(status_data.get("status") or "").strip().upper()
                    if isinstance(status_data, dict)
                    else ""
                )
                if status == "COMPLETED":
                    if not download_url:
                        raise _http.VeniceAPIError(
                            f"Venice job {queue_id} completed without video bytes "
                            "or a download_url.",
                            error_type="empty_response",
                        )
                    video_bytes, dl_ct = _http.fetch_presigned_download(download_url)
                    if not video_bytes:
                        raise _http.VeniceAPIError(
                            f"Downloaded video for job {queue_id} was empty.",
                            error_type="empty_response",
                        )
                    _http.revoke_presigned_download(download_url)
                    return video_bytes, dl_ct

                if status in ("", "PROCESSING", "QUEUED", "PENDING"):
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise _http.VeniceAPIError(
                            f"Video job {queue_id} did not finish within "
                            f"{int(poll_timeout)}s (last status: {status or 'PROCESSING'}).",
                            error_type="timeout",
                        )
                    time.sleep(min(poll_interval, remaining))
                    continue

                err_msg = (
                    status_data.get("error") or status_data.get("message")
                    if isinstance(status_data, dict)
                    else None
                )
                raise _http.VeniceAPIError(
                    str(err_msg)
                    if err_msg
                    else f"Venice video job {queue_id} ended with status {status!r}.",
                    error_type="job_failed",
                )

    VeniceVideoGenProvider = _VeniceVideoGenProvider
