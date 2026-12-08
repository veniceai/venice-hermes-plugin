# Releasing

Releases ship through the Hermes plugin catalog, which installs the plugin from
GitHub at a reviewed, pinned commit. Nothing is published to PyPI or any other
package index.

1. Choose a new version and update it in:
   - `pyproject.toml`
   - `src/hermes_provider_venice/__init__.py`
   - `src/hermes_provider_venice/plugin.yaml`

2. Refresh the lockfile and run the checks:

   ```bash
   uv lock
   uv run pytest -q
   uv run ruff check .
   uv run ruff format --check .
   ```

3. Merge the release to `main`, then tag the merge commit and push the tag:

   ```bash
   git switch main
   git pull --ff-only
   git tag -s v<version> -m v<version>
   git push origin v<version>
   ```

4. Create a GitHub release for the tag that says what changed since the last
   release:

   ```bash
   gh release create v<version> --verify-tag --notes-file notes.md
   ```

5. Submit the merge commit to the catalog, as described below.

# Submitting to the Hermes plugin catalog

The [Hermes plugin catalog](https://hermes-agent.nousresearch.com/docs/developer-guide/plugins/catalog-submission)
installs the plugin from GitHub at an exact commit. Catalog users get a release
only after a reviewed pull request to `NousResearch/hermes-agent` pins it.

1. Merge the release to `main` and copy its full 40-character commit SHA.
   Never rewrite history past a pinned commit: the catalog delists entries whose
   commit disappears.

2. Run the catalog check from [`DEVELOPMENT.md`](../DEVELOPMENT.md) on that
   commit and fix every failure and warning.

3. Open a pull request that adds `plugin-catalog/venice.yaml`. Leave `tier` as
   `community`; Nous maintainers set `verified` for plugins published by the
   vendor itself. Keep `requires_hermes` and `version` equal to `plugin.yaml`.

   ```yaml
   name: venice
   title: Venice AI
   repo: https://github.com/veniceai/venice-hermes-plugin
   sha: <full commit SHA>
   subdir: src/hermes_provider_venice
   description: "Venice AI — privacy-first, OpenAI-compatible inference. Disclosure — sends your prompts, tool definitions, tool results and VENICE_API_KEY to api.venice.ai (or VENICE_BASE_URL); Venice passes requests for models its catalog marks anonymized, such as Claude, GPT and Gemini, on to the company that serves them. The plugin downloads Venice's model catalog with your key, sometimes on a short-lived background thread, keeps it in memory only, and reads or writes no files."
   maintainer: veniceai
   tier: community
   category: models
   requires_hermes: ">=0.22.6"
   docs_url: https://github.com/veniceai/venice-hermes-plugin#readme
   version: "<version>"
   capabilities:
     provides_tools: []
     provides_hooks: []
     provides_middleware: []
     requires_env:
       - VENICE_API_KEY
   ```

4. In the pull request description, say what the plugin does, that it uses only
   `ProviderProfile` hooks (`build_extra_body`, `build_api_kwargs_extras`,
   `fetch_models`, `live_context_length`, `get_usage_cost`,
   `invalidate_catalog_cache` and the `model_capabilities` field), and repeat the
   disclosure.

To ship a later release to catalog users, open a new pull request that changes
`sha` and `version` together.

## Media plugin catalog entry (`venice-media`)

To submit the companion media (image + video) plugin, run the catalog check on
`src/hermes_media_venice` and add `plugin-catalog/venice-media.yaml`:

```yaml
name: venice-media
title: Venice AI Media (Image & Video)
repo: https://github.com/veniceai/venice-hermes-plugin
sha: <full commit SHA>
subdir: src/hermes_media_venice
description: "Venice AI image generation, editing, upscaling, and video generation backends for image_generate (image_gen.provider: venice, default krea-2-turbo) and video_generate (video_gen.provider: venice, default grok-imagine-1-5-private) in one plugin. Disclosure — sends prompts, optional source/reference images, and VENICE_API_KEY (read through Hermes secret scope) to api.venice.ai (or VENICE_BASE_URL); every generation, edit, upscale, and video queue call spends Venice credits with no separate Hermes approval prompt. Private models run on Venice infrastructure and anonymized models route upstream to third-party vendors; image safe_mode follows your API key's safeMode setting unless explicitly overridden in config. Downloads Venice's image/edit/video catalogs into an in-memory cache, routes HTTP through Hermes's credentialed URL helper, downloads completed private videos from pre-signed download_url links without sending VENICE_API_KEY (then revokes them via DELETE), validates local edit source paths via Hermes file safety, and saves outputs under $HERMES_HOME/cache/generated/images/ and $HERMES_HOME/cache/generated/videos/. No telemetry, shell commands, self-updates, or extra Python dependencies."
maintainer: veniceai
tier: community
category: tools
requires_hermes: ">=0.22.6"
docs_url: https://github.com/veniceai/venice-hermes-plugin/tree/main/src/hermes_media_venice#readme
version: "<media plugin version>"
capabilities:
  provides_tools: []
  provides_hooks: []
  provides_middleware: []
  requires_env:
    - VENICE_API_KEY
```

## Web search plugin catalog entry (`venice-search`)

To submit the companion web search & scraping plugin, run the catalog check on
`src/hermes_venice_search` and add `plugin-catalog/venice-search.yaml`:

```yaml
name: venice-search
title: Venice AI Web Search & Scraping
repo: https://github.com/veniceai/venice-hermes-plugin
sha: <full commit SHA>
subdir: src/hermes_venice_search
description: "Venice AI web search and Markdown page scraping backend for Hermes's web_search and web_extract tools (web.backend: venice, or web.search_backend / web.extract_backend independently), using POST /augment/search (Brave ZDR default, Exa ZDR, or anonymized Google) and POST /augment/scrape. Disclosure — sends search queries, scrape target URLs, and VENICE_API_KEY (read through Hermes's profile-aware credential helper) to api.venice.ai (or VENICE_BASE_URL); every search and scrape spends Venice credits with no separate Hermes approval prompt. Brave and Exa use Zero Data Retention; Google proxies anonymized queries through Venice. Routes HTTP through Hermes's credentialed URL helper, registers one web provider, and has no new tools, hooks, background processes, file writes, telemetry, self-updates, or extra Python dependencies."
maintainer: veniceai
tier: community
category: web
requires_hermes: ">=0.22.6"
docs_url: https://github.com/veniceai/venice-hermes-plugin/tree/main/src/hermes_venice_search#readme
version: "<search plugin version>"
known_issues:
  - >-
    Set web.cache_enabled: false if you switch search_provider (brave / exa / google)
    mid-session or run multiple profiles with different search_provider settings in the
    same gateway process. Hermes's shared search cache omits plugin settings and profile
    names, so repeated queries can reuse cached results from another provider within the TTL.
capabilities:
  provides_tools: []
  provides_hooks: []
  provides_middleware: []
  requires_env:
    - VENICE_API_KEY
```
