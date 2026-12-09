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


def _clear_media_modules() -> None:
    for name in list(sys.modules):
        if name == "hermes_media_venice" or name.startswith("hermes_media_venice."):
            sys.modules.pop(name, None)


@pytest.fixture
def media_plugin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Import ``hermes_media_venice`` against fake Hermes modules and HTTP."""

    class ImageGenProvider:
        @property
        def name(self) -> str:
            raise NotImplementedError

        @property
        def display_name(self) -> str:
            return self.name.title()

    class VideoGenProvider:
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
    saved_videos: list[dict[str, Any]] = []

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

    def save_bytes_video(
        raw: bytes, *, prefix: str = "video", extension: str = "mp4"
    ) -> Path:
        out = tmp_path / f"{prefix}_{len(saved_videos)}.{extension}"
        out.write_bytes(raw)
        saved_videos.append(
            {"path": out, "bytes": raw, "prefix": prefix, "extension": extension}
        )
        return out

    def image_success(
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

    def image_error(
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

    def video_success(
        *,
        video: str,
        model: str,
        prompt: str,
        modality: str = "text",
        aspect_ratio: str = "",
        duration: int = 0,
        provider: str,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "success": True,
            "video": video,
            "model": model,
            "prompt": prompt,
            "modality": modality,
            "aspect_ratio": aspect_ratio,
            "duration": int(duration) if duration else 0,
            "provider": provider,
        }
        for k, v in (extra or {}).items():
            payload.setdefault(k, v)
        return payload

    def video_error(
        *,
        error: str,
        error_type: str = "provider_error",
        provider: str = "",
        model: str = "",
        prompt: str = "",
        aspect_ratio: str = "",
    ) -> dict[str, Any]:
        return {
            "success": False,
            "video": None,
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
        sleeps=[],
        saved_images=saved_images,
        saved_videos=saved_videos,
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
    image_gen_provider.success_response = image_success
    image_gen_provider.error_response = image_error

    video_gen_provider = types.ModuleType("agent.video_gen_provider")
    video_gen_provider.COMMON_ASPECT_RATIOS = ("16:9", "9:16", "1:1")
    video_gen_provider.COMMON_RESOLUTIONS = ("480p", "720p", "1080p")
    video_gen_provider.DEFAULT_ASPECT_RATIO = "16:9"
    video_gen_provider.DEFAULT_RESOLUTION = "720p"
    video_gen_provider.VideoGenProvider = VideoGenProvider
    video_gen_provider.save_bytes_video = save_bytes_video
    video_gen_provider.success_response = video_success
    video_gen_provider.error_response = video_error

    agent = types.ModuleType("agent")
    agent.secret_scope = secret_scope
    agent.file_safety = file_safety
    agent.image_gen_provider = image_gen_provider
    agent.video_gen_provider = video_gen_provider

    hermes_cli = types.ModuleType("hermes_cli")
    hermes_cli_config = types.ModuleType("hermes_cli.config")
    hermes_cli_config.load_config = lambda: harness.config
    hermes_cli.config = hermes_cli_config

    monkeypatch.setitem(sys.modules, "agent", agent)
    monkeypatch.setitem(sys.modules, "agent.secret_scope", secret_scope)
    monkeypatch.setitem(sys.modules, "agent.file_safety", file_safety)
    monkeypatch.setitem(sys.modules, "agent.image_gen_provider", image_gen_provider)
    monkeypatch.setitem(sys.modules, "agent.video_gen_provider", video_gen_provider)
    monkeypatch.setitem(sys.modules, "hermes_cli", hermes_cli)
    monkeypatch.setitem(sys.modules, "hermes_cli.config", hermes_cli_config)

    _clear_media_modules()
    module = importlib.import_module("hermes_media_venice")
    http_mod = importlib.import_module("hermes_media_venice._http")
    image_mod = importlib.import_module("hermes_media_venice._image")
    video_mod = importlib.import_module("hermes_media_venice._video")

    harness.module = module
    harness.http = http_mod
    harness.image_mod = image_mod
    harness.video_mod = video_mod
    harness.real_open_request = http_mod._open_request
    harness.image_provider = module.VeniceImageGenProvider()
    harness.video_provider = module.VeniceVideoGenProvider()

    def fake_open_request(req: urllib.request.Request, timeout: float) -> _Response:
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

    now = [1_000.0]

    def fake_sleep(seconds: float) -> None:
        harness.sleeps.append(seconds)
        now[0] += seconds

    fake_time = types.SimpleNamespace(monotonic=lambda: now[0], sleep=fake_sleep)
    monkeypatch.setattr(http_mod, "_open_request", fake_open_request)
    monkeypatch.setattr(image_mod, "threading", types.SimpleNamespace(Thread=Thread))
    monkeypatch.setattr(video_mod, "threading", types.SimpleNamespace(Thread=Thread))
    monkeypatch.setattr(image_mod, "time", fake_time)
    monkeypatch.setattr(video_mod, "time", fake_time)
    yield harness
    _clear_media_modules()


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

_LIVE_VIDEO_CATALOG = {
    "data": [
        {
            "id": "wan-2-7-text-to-video",
            "type": "video",
            "model_spec": {
                "name": "Wan 2.7",
                "privacy": "anonymized",
                "offline": False,
                "constraints": {
                    "model_type": "text-to-video",
                    "aspect_ratios": ["16:9", "9:16", "1:1"],
                    "resolutions": ["720p", "1080p"],
                    "durations": ["5s", "10s", "15s"],
                    "audio": False,
                    "audio_configurable": False,
                },
            },
        },
        {
            "id": "wan-2-7-image-to-video",
            "type": "video",
            "model_spec": {
                "name": "Wan 2.7",
                "privacy": "anonymized",
                "offline": False,
                "constraints": {
                    "model_type": "image-to-video",
                    "aspect_ratios": [],
                    "resolutions": ["720p", "1080p"],
                    "durations": ["5s", "10s", "15s"],
                    "audio": False,
                    "audio_configurable": False,
                },
            },
        },
        {
            "id": "grok-imagine-1-5-text-to-video-private",
            "type": "video",
            "model_spec": {
                "name": "Grok Imagine 1.5",
                "privacy": "private",
                "offline": False,
                "constraints": {
                    "model_type": "text-to-video",
                    "aspect_ratios": ["16:9", "1:1", "9:16"],
                    "resolutions": ["480p", "720p", "1080p"],
                    "durations": ["1s", "3s", "5s", "10s", "15s"],
                    "audio": True,
                    "audio_configurable": False,
                },
            },
        },
        {
            "id": "grok-imagine-1-5-image-to-video-private",
            "type": "video",
            "model_spec": {
                "name": "Grok Imagine 1.5",
                "privacy": "private",
                "offline": False,
                "constraints": {
                    "model_type": "image-to-video",
                    "aspect_ratios": [],
                    "resolutions": ["480p", "720p", "1080p"],
                    "durations": ["1s", "3s", "5s", "10s", "15s"],
                    "audio": True,
                    "audio_configurable": False,
                },
            },
        },
        {
            "id": "grok-imagine-1-5-reference-to-video-private",
            "type": "video",
            "model_spec": {
                "name": "Grok Imagine 1.5 R2V",
                "privacy": "private",
                "offline": False,
                "constraints": {
                    "model_type": "image-to-video",
                    "aspect_ratios": ["16:9", "1:1", "9:16"],
                    "resolutions": ["480p", "720p"],
                    "durations": ["1s", "3s", "5s", "10s", "15s"],
                    "audio": True,
                    "audio_configurable": False,
                },
            },
        },
        {
            "id": "minimax-h3-max-text-to-video",
            "type": "video",
            "model_spec": {
                "name": "MiniMax H3 Max",
                "privacy": "private",
                "offline": False,
                "constraints": {
                    "model_type": "text-to-video",
                    "aspect_ratios": ["16:9", "9:16"],
                    "resolutions": ["480P", "768P", "1080P"],
                    "durations": ["5s", "10s"],
                    "audio": True,
                    "audio_configurable": True,
                },
            },
        },
        {
            "id": "topaz-video-upscale",
            "type": "video",
            "model_spec": {
                "name": "Topaz Upscale",
                "privacy": "anonymized",
                "offline": False,
                "constraints": {"model_type": "video"},
            },
        },
    ]
}


def _seed_image_catalog(media_plugin) -> None:
    mod = media_plugin.image_mod
    mod._catalogs[media_plugin.http.DEFAULT_BASE_URL] = mod._ImageCatalog(
        image_models=mod._parse_models_payload(
            _LIVE_IMAGE_CATALOG, expected_type="image"
        ),
        edit_models=mod._parse_models_payload(
            _LIVE_EDIT_CATALOG, expected_type="inpaint"
        ),
        fetched_at=mod.time.monotonic(),
    )


def _seed_video_catalog(media_plugin) -> None:
    mod = media_plugin.video_mod
    models = mod._parse_video_payload(_LIVE_VIDEO_CATALOG)
    mod._catalogs[media_plugin.http.DEFAULT_BASE_URL] = mod._VideoCatalog(
        models=models,
        families=mod._build_families(models),
        fetched_at=mod.time.monotonic(),
    )


def test_register_wires_both_image_and_video_providers(media_plugin) -> None:
    img_registered = []
    vid_registered = []
    ctx = types.SimpleNamespace(
        register_image_gen_provider=img_registered.append,
        register_video_gen_provider=vid_registered.append,
    )

    media_plugin.module.register(ctx)

    assert len(img_registered) == 1
    assert len(vid_registered) == 1
    assert img_registered[0].name == "venice"
    assert img_registered[0].default_model() == "krea-2-turbo"
    assert vid_registered[0].name == "venice"
    assert vid_registered[0].default_model() == "grok-imagine-1-5-private"


def test_image_catalog_capabilities_and_sizing_families(media_plugin) -> None:
    _seed_image_catalog(media_plugin)
    fake_png = base64.b64encode(b"\x89PNG\r\n\x1a\nfake").decode("ascii")
    media_plugin.handler = lambda _req: _json_response(
        {"images": [fake_png]}, headers={"x-venice-is-blurred": "true"}
    )

    # 1. Default krea-2-turbo (resolution-tier); safe_mode omitted to follow key setting
    res = media_plugin.image_provider.generate(
        "Venice canal at dusk",
        aspect_ratio="landscape",
        resolution="2K",
        unknown_future_kwarg="ignored",
    )
    assert res["success"] is True
    assert res["model"] == "krea-2-turbo"
    assert res["blurred"] is True
    assert Path(res["image"]).suffix == ".png"
    assert media_plugin.requests[-1].body == {
        "model": "krea-2-turbo",
        "prompt": "Venice canal at dusk",
        "format": "png",
        "hide_watermark": True,
        "aspect_ratio": "16:9",
        "resolution": "2K",
    }
    assert "safe_mode" not in media_plugin.requests[-1].body

    # 2. Aspect-ratio-only model (flux-2-pro) + explicit safe_mode=False + JPEG sniffing
    fake_jpg = base64.b64encode(b"\xff\xd8\xff\xe0fakejpeg").decode("ascii")
    media_plugin.handler = lambda _req: _json_response({"images": [fake_jpg]})
    media_plugin.config = {
        "image_gen": {
            "model": "flux-2-pro",
            "venice": {"safe_mode": False, "format": "webp", "hide_watermark": False},
        }
    }
    res2 = media_plugin.image_provider.generate(
        "A red cube", aspect_ratio="portrait", resolution="2K"
    )
    assert res2["success"] is True
    assert Path(res2["image"]).suffix == ".jpg"
    body2 = media_plugin.requests[-1].body
    assert body2["aspect_ratio"] == "9:16"
    assert body2["safe_mode"] is False
    assert "width" not in body2 and "height" not in body2 and "resolution" not in body2

    # 3. Pixel-based model (venice-sd35) + explicit safe_mode=True override
    media_plugin.config = {
        "image_gen": {"model": "venice-sd35", "venice": {"safe_mode": True}}
    }
    res3 = media_plugin.image_provider.generate("Oil painting", aspect_ratio="square")
    assert res3["success"] is True
    assert media_plugin.requests[-1].body["width"] == 1024
    assert media_plugin.requests[-1].body["height"] == 1024
    assert media_plugin.requests[-1].body["safe_mode"] is True
    assert "aspect_ratio" not in media_plugin.requests[-1].body


def test_image_single_multi_edit_and_upscale(media_plugin, tmp_path: Path) -> None:
    _seed_image_catalog(media_plugin)
    src = tmp_path / "source.png"
    src.write_bytes(b"\x89PNG\r\n\x1a\nsrc")
    edited = b"\x89PNG\r\n\x1a\nedited"
    upscaled = b"\x89PNG\r\n\x1a\nupscaled"

    def handler(req):
        if req.url.endswith(("/image/edit", "/image/multi-edit")):
            return _Response(edited, content_type="image/png")
        if req.url.endswith("/image/upscale"):
            return _Response(upscaled, content_type="image/png")
        raise AssertionError(req.url)

    media_plugin.handler = handler

    # Single edit with upscale
    res = media_plugin.image_provider.generate(
        "Make it snowy", image_url=str(src), upscale=True
    )
    assert res["success"] is True
    assert res["model"] == "firered-image-edit"
    assert res["upscaled"] is True
    assert Path(res["image"]).read_bytes() == upscaled
    assert media_plugin.requests[-2].url.endswith("/image/edit")
    assert media_plugin.requests[-2].body["model"] == "firered-image-edit"
    assert media_plugin.requests[-1].url.endswith("/image/upscale")

    # Multi-edit auto-pairs seedream-v5-5-edit with modelId + images
    media_plugin.config = {"image_gen": {"model": "seedream-v5-5"}}
    res2 = media_plugin.image_provider.generate(
        "Combine",
        image_url="https://example.com/a.png",
        reference_image_urls=["https://example.com/b.png"],
    )
    assert res2["success"] is True
    assert res2["model"] == "seedream-v5-5-edit"
    req2 = media_plugin.requests[-1]
    assert req2.url.endswith("/image/multi-edit")
    assert req2.body["modelId"] == "seedream-v5-5-edit"
    assert "model" not in req2.body


def test_video_catalog_families_and_capabilities(media_plugin) -> None:
    media_plugin.handler = lambda req: (
        _json_response(_LIVE_VIDEO_CATALOG)
        if "type=video" in req.url
        else (_ for _ in ()).throw(AssertionError(req.url))
    )

    rows = media_plugin.video_provider.list_models()
    ids = [r["id"] for r in rows]
    assert ids[0] == "grok-imagine-1-5-private"
    assert "wan-2-7" in ids
    assert "minimax-h3-max" in ids
    assert (
        "topaz-video-upscale" not in ids
    )  # video-to-video excluded from T2V/I2V picker

    caps = media_plugin.video_provider.capabilities()
    assert caps["modalities"] == ["text", "image"]
    assert caps["min_duration"] == 1
    assert caps["max_duration"] == 15
    assert caps["max_reference_images"] == 7
    assert caps["supports_audio"] is True

    # MiniMax text-only in mock catalog -> modalities == ["text"], max_reference_images == 0
    media_plugin.config = {"video_gen": {"model": "minimax-h3-max"}}
    caps_mm = media_plugin.video_provider.capabilities()
    assert caps_mm["modalities"] == ["text"]
    assert caps_mm["max_reference_images"] == 0


def test_video_generate_inline_mp4_and_modality_routing(media_plugin) -> None:
    _seed_video_catalog(media_plugin)
    poll_count = [0]
    mp4_bytes = b"\x00\x00\x00\x18ftypmp42fakevideo"

    def handler(req):
        if req.url.endswith("/video/queue"):
            return _json_response({"queue_id": "job-123", "model": req.body["model"]})
        if req.url.endswith("/video/retrieve"):
            poll_count[0] += 1
            if poll_count[0] == 1:
                return _json_response({"status": "PROCESSING"})
            return _Response(mp4_bytes, content_type="video/mp4")
        raise AssertionError(req.url)

    media_plugin.handler = handler

    # Text-to-video on wan-2-7: clamps duration=7 -> "5s", sends aspect_ratio + resolution
    res = media_plugin.video_provider.generate(
        "Ocean waves at dawn",
        model="wan-2-7",
        duration=7,
        aspect_ratio="16:9",
        resolution="1080p",
        negative_prompt="blurry",
    )
    assert res["success"] is True
    assert res["model"] == "wan-2-7-text-to-video"
    assert res["modality"] == "text"
    assert res["duration"] == 5
    assert res["queue_id"] == "job-123"
    assert Path(res["video"]).read_bytes() == mp4_bytes
    assert media_plugin.sleeps == [5.0]
    queue_body = media_plugin.requests[0].body
    assert queue_body == {
        "model": "wan-2-7-text-to-video",
        "prompt": "Ocean waves at dawn",
        "duration": "5s",
        "aspect_ratio": "16:9",
        "resolution": "1080p",
        "negative_prompt": "blurry",
    }

    # Image-to-video on wan-2-7: routes to image variant and omits aspect_ratio (empty in constraints)
    poll_count[0] = 0
    res_i2v = media_plugin.video_provider.generate(
        "Animate the lighthouse",
        model="wan-2-7",
        image_url="data:image/png;base64,AAAA",
        duration=10,
        resolution="720p",
    )
    assert res_i2v["success"] is True
    assert res_i2v["model"] == "wan-2-7-image-to-video"
    assert res_i2v["modality"] == "image"
    i2v_body = media_plugin.requests[3].body
    assert i2v_body["image_url"] == "data:image/png;base64,AAAA"
    assert "aspect_ratio" not in i2v_body

    # Uppercase resolution casing preserved (minimax-h3-max expects "768P") + audio_configurable=True
    poll_count[0] = 0
    res_mm = media_plugin.video_provider.generate(
        "City timelapse",
        model="minimax-h3-max",
        resolution="768p",
        audio=False,
    )
    assert res_mm["success"] is True
    mm_body = next(
        r.body
        for r in reversed(media_plugin.requests)
        if r.url.endswith("/video/queue")
    )
    assert mm_body["resolution"] == "768P"
    assert mm_body["audio"] is False


def test_video_generate_presigned_download_url_and_revocation(media_plugin) -> None:
    _seed_video_catalog(media_plugin)
    download_url = "https://private-share.venice.ai/v1/share/read/abc123"
    mp4_bytes = b"\x00\x00\x00\x18ftypmp42private"

    def handler(req):
        if req.url.endswith("/video/queue"):
            return _json_response(
                {
                    "queue_id": "priv-1",
                    "model": req.body["model"],
                    "download_url": download_url,
                }
            )
        if req.url.endswith("/video/retrieve"):
            return _json_response({"status": "COMPLETED"})
        if req.url == download_url and req.method == "GET":
            return _Response(mp4_bytes, content_type="video/mp4")
        if req.url == download_url and req.method == "DELETE":
            return _Response(b"", content_type="text/plain")
        raise AssertionError(f"unexpected {req.method} {req.url}")

    media_plugin.handler = handler

    # Reference-to-video on default grok-imagine-1-5-private
    res = media_plugin.video_provider.generate(
        "Orbit around subject",
        image_url="https://example.com/a.png",
        reference_image_urls=["https://example.com/b.png"],
        duration=4,
    )
    assert res["success"] is True
    assert res["model"] == "grok-imagine-1-5-reference-to-video-private"
    assert res["modality"] == "image"
    assert Path(res["video"]).read_bytes() == mp4_bytes

    # Pre-signed GET & DELETE must NEVER include VENICE_API_KEY Authorization header
    dl_reqs = [r for r in media_plugin.requests if r.url == download_url]
    assert [r.method for r in dl_reqs] == ["GET", "DELETE"]
    assert all(r.authorization is None for r in dl_reqs)
    # Queue request used reference_image_urls and omitted audio (audio_configurable=False)
    queue_req = media_plugin.requests[0]
    assert queue_req.body["reference_image_urls"] == [
        "https://example.com/a.png",
        "https://example.com/b.png",
    ]
    assert "audio" not in queue_req.body


def test_video_timeout_and_failure_errors(media_plugin) -> None:
    _seed_video_catalog(media_plugin)
    media_plugin.config = {
        "video_gen": {"venice": {"poll_interval_seconds": 5, "timeout_seconds": 10}}
    }

    def always_processing(req):
        if req.url.endswith("/video/queue"):
            return _json_response({"queue_id": "slow-job", "model": req.body["model"]})
        if req.url.endswith("/video/retrieve"):
            return _json_response({"status": "PROCESSING"})
        raise AssertionError(req.url)

    media_plugin.handler = always_processing
    res = media_plugin.video_provider.generate("Slow render")
    assert res["success"] is False
    assert res["error_type"] == "timeout"
    assert "slow-job" in res["error"]

    # Text-only family rejects image_url cleanly
    res_mod = media_plugin.video_provider.generate(
        "Animate", model="minimax-h3-max", image_url="https://example.com/a.png"
    )
    assert res_mod["success"] is False
    assert res_mod["error_type"] == "modality_unsupported"


def test_user_agent_and_security_guards(media_plugin, tmp_path: Path) -> None:
    expected_ua = f"venice-hermes-media-plugin/{media_plugin.module.__version__}"
    _seed_image_catalog(media_plugin)
    fake_png = base64.b64encode(b"\x89PNG\r\n\x1a\nfake").decode("ascii")
    media_plugin.handler = lambda _req: _json_response({"images": [fake_png]})

    res = media_plugin.image_provider.generate("A lighthouse")
    assert res["success"] is True
    assert all(req.user_agent == expected_ua for req in media_plugin.requests)

    # Insecure non-loopback HTTP base URL refused before any network request
    media_plugin.requests.clear()
    media_plugin.secrets["VENICE_BASE_URL"] = "http://example.com/api/v1"
    for prov in (media_plugin.image_provider, media_plugin.video_provider):
        err = prov.generate("Hello")
        assert err["success"] is False and err["error_type"] == "invalid_config"
    assert media_plugin.requests == []
    media_plugin.secrets.pop("VENICE_BASE_URL")

    # Blocked local file refused on image edit
    blocked = tmp_path / "secret.env"
    blocked.write_bytes(b"SECRET=1")
    media_plugin.blocked_paths.add(str(blocked))
    err_blocked = media_plugin.image_provider.generate("Edit", image_url=str(blocked))
    assert (
        err_blocked["success"] is False and err_blocked["error_type"] == "invalid_input"
    )

    # HTTP 422 content policy error includes hints and never leaks key
    media_plugin.secrets["VENICE_API_KEY"] = "secret-key-xyz"
    media_plugin.handler = lambda _req: _http_error(
        422,
        {
            "error": "Prompt refused.",
            "suggested_prompt": "A safer scene",
            "recommended_model": "venice-sd35",
        },
    )
    err_422 = media_plugin.image_provider.generate("Blocked")
    assert err_422["error_type"] == "content_policy_violation"
    assert "Suggested prompt: A safer scene" in err_422["error"]
    assert "secret-key-xyz" not in err_422["error"]

    # Format HTTP error surfaces credits_refunded and request IDs
    refunded_msg = media_plugin.http.format_http_error(
        422,
        json.dumps(
            {
                "error": "Content policy violation",
                "credits_refunded": True,
                "venice_request_id": "req-0196abc",
                "inference_request_id": "inf-0196def",
            }
        ).encode("utf-8"),
    )
    assert "Content policy violation" in refunded_msg
    assert "Credits refunded." in refunded_msg
    assert "request_id=req-0196abc" in refunded_msg
    assert "inference_request_id=inf-0196def" in refunded_msg

    not_refunded_msg = media_plugin.http.format_http_error(
        422,
        json.dumps(
            {
                "error": "Output rejected",
                "credits_refunded": False,
                "venice_request_id": "req-0196xyz",
            }
        ).encode("utf-8"),
    )
    assert "Credits not refunded." in not_refunded_msg
    assert "request_id=req-0196xyz" in not_refunded_msg
    assert "inference_request_id" not in not_refunded_msg


def test_http_uses_hermes_open_credentialed_url_and_no_redirect_fallback(
    media_plugin, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, float]] = []

    def fake_open_credentialed_url(
        req: urllib.request.Request, *, timeout: float
    ) -> _Response:
        calls.append((req.full_url, timeout))
        return _json_response({"data": []})

    urllib_security = types.ModuleType("hermes_cli.urllib_security")
    urllib_security.open_credentialed_url = fake_open_credentialed_url
    sys.modules["hermes_cli"].urllib_security = urllib_security
    monkeypatch.setitem(sys.modules, "hermes_cli.urllib_security", urllib_security)
    monkeypatch.setattr(
        media_plugin.http, "_open_request", media_plugin.real_open_request
    )

    assert media_plugin.http.get_json(
        "https://api.venice.ai/api/v1/models?type=image", api_key="secret", timeout=4.0
    ) == {"data": []}
    assert calls == [("https://api.venice.ai/api/v1/models?type=image", 4.0)]

    built_handlers: list[Any] = []

    class FakeOpener:
        def open(self, req: urllib.request.Request, timeout: float) -> _Response:
            return _json_response({"data": []})

    def fake_build_opener(*handlers: Any) -> FakeOpener:
        built_handlers.extend(handlers)
        return FakeOpener()

    monkeypatch.setitem(sys.modules, "hermes_cli.urllib_security", None)
    monkeypatch.setattr(
        media_plugin.http.urllib.request, "build_opener", fake_build_opener
    )

    assert media_plugin.http.get_json(
        "https://api.venice.ai/api/v1/models?type=image", api_key="secret"
    ) == {"data": []}
    assert media_plugin.http._NoRedirect in built_handlers
    req = urllib.request.Request(
        "https://api.venice.ai/api/v1/models?type=image",
        headers={"Authorization": "Bearer secret"},
    )
    assert (
        media_plugin.http._NoRedirect().redirect_request(
            req, None, 302, "Found", {}, "https://elsewhere.example/models"
        )
        is None
    )


def test_importable_outside_hermes(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_media_modules()
    monkeypatch.setitem(sys.modules, "agent.image_gen_provider", None)
    monkeypatch.setitem(sys.modules, "agent.video_gen_provider", None)
    module = importlib.import_module("hermes_media_venice")
    assert module.VeniceImageGenProvider is None
    assert module.VeniceVideoGenProvider is None
    with pytest.raises(RuntimeError, match="Hermes Agent is not importable"):
        module.register(object())
    _clear_media_modules()


def test_media_plugin_manifest_version_entry_point_and_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest_text = (ROOT / "src/hermes_media_venice/plugin.yaml").read_text(
        encoding="utf-8"
    )
    manifest_version = next(
        line.partition(":")[2].strip()
        for line in manifest_text.splitlines()
        if line.startswith("version:")
    )
    assert "kind: backend" in manifest_text
    assert "name: venice-media" in manifest_text

    _clear_media_modules()
    module = importlib.import_module("hermes_media_venice")
    assert module.__version__ == manifest_version
    _clear_media_modules()

    entry_points = {
        (ep.group, ep.name): ep.value
        for ep in importlib.metadata.distribution("hermes-provider-venice").entry_points
    }
    assert entry_points[("hermes_agent.plugins", "venice-media")] == (
        "hermes_media_venice"
    )

    import hermes_provider_venice_cli as cli

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    destination = cli.install_media()
    assert destination == tmp_path / "plugins" / "venice-media"
    assert sorted(path.name for path in destination.iterdir()) == [
        "README.md",
        "__init__.py",
        "_http.py",
        "_image.py",
        "_video.py",
        "plugin.yaml",
    ]


def test_get_secret_falls_back_to_dotenv_when_unscoped_and_respects_bound_scope(
    media_plugin, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hermes_media_venice._http as media_http

    media_plugin.secrets.clear()
    dotenv_values = {"VENICE_API_KEY": "dotenv-only-key"}
    monkeypatch.setattr(
        sys.modules["hermes_cli.config"],
        "get_env_value",
        lambda name: dotenv_values.get(name),
        raising=False,
    )

    # No bound profile scope: falls back to hermes_cli.config.get_env_value (.env)
    monkeypatch.setattr(
        sys.modules["agent.secret_scope"],
        "current_secret_scope",
        lambda: None,
        raising=False,
    )
    assert media_http.get_secret("VENICE_API_KEY") == "dotenv-only-key"
    assert media_plugin.image_provider.is_available() is True
    assert media_plugin.video_provider.is_available() is True

    # Bound profile scope missing the key: stays authoritative and does not fall back
    monkeypatch.setattr(
        sys.modules["agent.secret_scope"],
        "current_secret_scope",
        lambda: {},
        raising=False,
    )
    assert media_http.get_secret("VENICE_API_KEY") is None
    assert media_plugin.image_provider.is_available() is False
    assert media_plugin.video_provider.is_available() is False

    # Multiplex fail-closed UnscopedSecretError: never falls back
    unscoped_cls = sys.modules["agent.secret_scope"].UnscopedSecretError
    monkeypatch.setattr(
        sys.modules["agent.secret_scope"],
        "get_secret",
        lambda _name, default=None: (_ for _ in ()).throw(unscoped_cls("no scope")),
    )
    monkeypatch.setattr(
        sys.modules["agent.secret_scope"],
        "current_secret_scope",
        lambda: None,
        raising=False,
    )
    assert media_http.get_secret("VENICE_API_KEY") is None
