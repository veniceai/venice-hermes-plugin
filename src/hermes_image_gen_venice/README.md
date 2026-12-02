# Venice AI Image Generation for Hermes Agent

Adds [Venice AI](https://venice.ai) as an image-generation, editing, and upscaling backend for [Hermes Agent](https://github.com/NousResearch/hermes-agent)'s `image_generate` tool.

Requires Hermes Agent 0.22.6 or newer.

## Install

```bash
hermes plugins install venice-image
hermes plugins enable venice-image
```

Or straight from GitHub:

```bash
hermes plugins install veniceai/venice-hermes-plugin#src/hermes_image_gen_venice
hermes plugins enable venice-image
```

If `VENICE_API_KEY` isn't set, Hermes asks for it during setup. Create a key at [venice.ai/settings/api](https://venice.ai/settings/api), or add it to `~/.hermes/.env`:

```bash
VENICE_API_KEY=your-key-here
```

## Configure

Select Venice interactively with `hermes tools` → **Image Generation** → **Venice AI**, or set it in `~/.hermes/config.yaml`:

```yaml
image_gen:
  provider: venice
  model: krea-2-turbo
```

Optional Venice-specific settings under `image_gen.venice`:

```yaml
image_gen:
  provider: venice
  model: krea-2-turbo
  venice:
    safe_mode: true          # default: true (blur mature content); set false to disable
    edit_model: firered-image-edit  # optional override; auto-pairs <model>-edit when available
    format: png              # png (default), webp, or jpeg
    hide_watermark: true     # default: true
```

To send requests through another endpoint, such as a proxy, set `VENICE_BASE_URL` in `~/.hermes/.env` (or `image_gen.venice.base_url`).

## What it does

- Lists Venice's live image models (`GET /models?type=image`) in `hermes tools` with privacy labels and pricing, defaulting to `krea-2-turbo` (`Private · 1K–2K`), with curated fallbacks when the catalog cannot be fetched.
- Adapts sizing parameters per model from Venice's live constraints: `aspect_ratio` + `resolution` (`1K`/`2K`) for resolution-tier models (such as `krea-2-turbo`, `seedream-v5-5`, `qwen-image-3`, `krea-3`, `gpt-image-2`), `aspect_ratio` only for aspect-ratio models (`flux-2-pro`), and `width`/`height` for pixel-based models (`venice-sd35`, `z-image-turbo`).
- Supports image-to-image editing via `POST /image/edit` (single source) and `POST /image/multi-edit` (multiple references, up to each edit model's `maxInputImages`), automatically pairing `<model>-edit` when available or falling back to `firered-image-edit`.
- Supports opt-in 2× post-generation upscaling via `POST /image/upscale` when Hermes passes `upscale=true`.
- Keeps `safe_mode: true` by default (matching Venice's API default); users can opt out via `image_gen.venice.safe_mode: false`.

## Privacy, billing, and network access

- Prompts, optional source/reference images, and `VENICE_API_KEY` are sent to `api.venice.ai` (or `VENICE_BASE_URL` if set).
- Every generation, edit, and upscale call spends Venice API credits with no separate Hermes approval prompt.
- Venice's catalog marks each model as `private` or `anonymized`. Private models (such as `krea-2-turbo`, `z-image-turbo`, `venice-sd35`, and `firered-image-edit`) run on Venice's private infrastructure; anonymized models (such as `flux-2-pro`, `seedream-v5-5`, `qwen-image-3`, `krea-3`, and `gpt-image-2`) are routed upstream to third-party vendors. See the [Venice documentation](https://docs.venice.ai) for details.
- The plugin fetches Venice's image and edit model catalogs (`GET /models?type=image` and `GET /models?type=inpaint`) and caches them in memory for five minutes, refreshing on a short-lived background thread when stale during capability lookups.
- `VENICE_API_KEY` is read through Hermes's profile secret scope, sent only over HTTPS or to a loopback address, and requests never follow redirects.
- Generated, edited, and upscaled images are written to Hermes's image cache (`$HERMES_HOME/cache/generated/images/`) via `agent.image_gen_provider.save_b64_image`. Local source images passed for editing are checked against Hermes's file-safety guard before being read. The plugin collects no telemetry.

## Uninstall

```bash
hermes plugins remove venice-image
```
