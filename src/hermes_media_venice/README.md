# Venice AI Media (Image & Video) for Hermes Agent

Adds [Venice AI](https://venice.ai) as both an **image-generation** (`image_generate`) and **video-generation** (`video_generate`) backend in [Hermes Agent](https://github.com/NousResearch/hermes-agent), in one plugin.

Requires Hermes Agent 0.22.6 or newer.

## Install

```bash
hermes plugins install venice-media
hermes plugins enable venice-media
```

Or straight from GitHub:

```bash
hermes plugins install veniceai/venice-hermes-plugin#src/hermes_media_venice
hermes plugins enable venice-media
```

If `VENICE_API_KEY` isn't set, Hermes asks for it during setup. Create a key at [venice.ai/settings/api](https://venice.ai/settings/api), or add it to `~/.hermes/.env`:

```bash
VENICE_API_KEY=your-key-here
```

## Configure

Each modality is opted into independently — enabling `venice-media` registers both backends, and Hermes only routes to the ones you select in `hermes tools` (**Image Generation** / **Video Generation**) or `~/.hermes/config.yaml`:

### Image generation

```yaml
image_gen:
  provider: venice
  model: krea-2-turbo
  venice:
    # safe_mode: true               # optional override; omit to follow your API key's safeMode setting
    edit_model: firered-image-edit  # optional override; auto-pairs <model>-edit when available
    format: png                     # png (default), webp, or jpeg
    hide_watermark: true            # default: true
```

### Video generation

```yaml
video_gen:
  provider: venice
  model: grok-imagine-1-5-private   # model family (routes T2V / I2V / R2V automatically) or raw Venice ID
  venice:
    poll_interval_seconds: 5        # default: 5s
    timeout_seconds: 600            # default: 600s (10 min)
```

To send requests through another endpoint, such as a proxy, set `VENICE_BASE_URL` in `~/.hermes/.env` (or `image_gen.venice.base_url` / `video_gen.venice.base_url`).

## What it does

### Image generation (`image_generate`)
- Lists Venice's live image models (`GET /models?type=image`) in `hermes tools` with privacy labels and pricing, defaulting to `krea-2-turbo` (`Private · 1K–2K`), with curated fallbacks when offline.
- Adapts sizing parameters per model from Venice's live constraints: `aspect_ratio` + `resolution` (`1K`/`2K`) for resolution-tier models (`krea-2-turbo`, `seedream-v5-5`, `qwen-image-3`, `krea-3`, `gpt-image-2`), `aspect_ratio` only for aspect-ratio models (`flux-2-pro`), and divisor-aligned `width`/`height` for pixel-based models (`venice-sd35`, `z-image-turbo`).
- Supports image editing via `POST /image/edit` (single image) and `POST /image/multi-edit` (multiple references, up to each model's `maxInputImages`), automatically pairing `<model>-edit` when available or falling back to `firered-image-edit`.
- Supports opt-in 2× post-generation upscaling via `POST /image/upscale` when Hermes passes `upscale=true`.
- Omits `safe_mode` by default so your Venice API key's `safeMode` setting governs (off for newly created keys, on for legacy keys); set `image_gen.venice.safe_mode: true` or `false` to override per request.

### Video generation (`video_generate`)
- Lists Venice's live video model families (`GET /models?type=video`) in `hermes tools`, defaulting to `grok-imagine-1-5-private` (`Private · T2V/I2V/R2V · 1–15s · audio`), with curated fallbacks when offline.
- Automatically routes text-to-video, image-to-video, and reference-to-video variants within the selected model family based on whether `image_url` / `reference_image_urls` are supplied, clamping `duration`, `aspect_ratio`, and `resolution` to each model's live constraints.
- Handles Venice's async `POST /video/queue` → `POST /video/retrieve` workflow, including both inline `video/mp4` responses (with `delete_media_on_completion: true`) and private pre-signed `download_url` responses (downloaded without sending `VENICE_API_KEY`, then revoked via `DELETE`).

## Privacy, billing, and network access

- Prompts, optional source/reference images, and `VENICE_API_KEY` are sent to `api.venice.ai` (or `VENICE_BASE_URL` if set) with `User-Agent: venice-hermes-media-plugin/<version>`.
- Every image generation, edit, upscale, and video queue call spends Venice API credits with no separate Hermes approval prompt. Video jobs are billed at queue time (`POST /video/queue`), so the plugin never auto-retries queue calls.
- Venice's catalog marks each model as `private` or `anonymized`. Private models (such as `krea-2-turbo`, `z-image-turbo`, `venice-sd35`, `firered-image-edit`, `grok-imagine-1-5-*-private`, and `minimax-h3-max-*`) run on Venice's private infrastructure; anonymized models route upstream to third-party vendors. See the [Venice documentation](https://docs.venice.ai) for details.
- For video models that return a pre-signed `download_url`, the plugin downloads the MP4 from that HTTPS URL without attaching `VENICE_API_KEY` and sends a best-effort `DELETE` to revoke the link immediately afterward.
- The plugin fetches Venice's image, edit, and video catalogs (`GET /models?type=image`, `type=inpaint`, `type=video`) and caches them in memory for five minutes, refreshing on a short-lived background thread when stale during capability lookups.
- `VENICE_API_KEY` is read through Hermes's profile secret scope and sent only over HTTPS or to a loopback address. Requests go through Hermes's credentialed HTTP helper, which uses your system TLS trust store and strips credentials on cross-origin redirects (or refuses redirects when run outside Hermes).
- Generated images are written to `$HERMES_HOME/cache/generated/images/` and generated videos to `$HERMES_HOME/cache/generated/videos/`. Local source images passed for editing are checked against Hermes's file-safety guard before being read. The plugin collects no telemetry.

## Uninstall

```bash
hermes plugins remove venice-media
```
