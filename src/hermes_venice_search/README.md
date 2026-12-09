# Venice AI Web Search & Scraping for Hermes Agent

Adds [Venice AI](https://venice.ai) as a **web search** (`web_search`) and **page extraction** (`web_extract`) backend in [Hermes Agent](https://github.com/NousResearch/hermes-agent), backed by Venice's standalone `POST /augment/search` and `POST /augment/scrape` APIs.

Requires Hermes Agent 0.22.6 or newer.

## Install

```bash
hermes plugins install venice-search
hermes plugins enable venice-search
```

Or straight from GitHub:

```bash
hermes plugins install veniceai/venice-hermes-plugin#src/hermes_venice_search
hermes plugins enable venice-search
```

If `VENICE_API_KEY` isn't set, Hermes asks for it during setup. Create a key at [venice.ai/settings/api](https://venice.ai/settings/api), or add it to `~/.hermes/.env`:

```bash
VENICE_API_KEY=your-key-here
```

## Configure

Select **Venice AI** in `hermes tools` → **Web Search & Extract**, or set it in `~/.hermes/config.yaml`:

```yaml
web:
  backend: venice
```

You can also pair Venice with another backend per capability:

```yaml
web:
  search_backend: venice
  extract_backend: venice
```

### Choosing an upstream search provider

Venice's `/augment/search` supports three upstream engines at the same per-search price:

| Provider | Privacy | Good fit |
| --- | --- | --- |
| `exa` *(default)* | Zero Data Retention (ZDR) | Coding, technical research, and general web search |
| `brave` | Zero Data Retention (ZDR) | Fast everyday lookups and search-to-scrape workflows |
| `google` | Anonymized queries proxied through Venice | Richer snippets / page excerpts |

Configure `search_provider` in the plugin settings (`hermes plugins config venice-search`) or in `~/.hermes/config.yaml`:

```yaml
web:
  backend: venice
  venice:
    search_provider: exa  # exa (default), brave, or google
```

To send requests through another endpoint, such as a proxy, set `VENICE_BASE_URL` in `~/.hermes/.env` (or `base_url` in plugin settings / `web.venice.base_url`).

## What it does

- **Web search (`web_search` → `POST /augment/search`):** Sends the query (up to 400 characters) and clamped result count (`1`–`20`) to Venice and returns structured titles, URLs, snippets, positions, and dates when present.
- **Page extraction (`web_extract` → `POST /augment/scrape`):** Scrapes selected public URLs concurrently (bounded to 3 parallel requests per batch) and returns clean Markdown (regardless of the requested `format`, since `/augment/scrape` returns Markdown only), isolating per-URL errors (such as sites that block automated access) so other URLs in the batch still succeed.
- Works with **any** chat model configured in Hermes, not only Venice chat models.

## Privacy, billing, and network access

- Search queries, target URLs for scraping, and `VENICE_API_KEY` are sent to `api.venice.ai` (or `VENICE_BASE_URL` if set) with `User-Agent: venice-hermes-search-plugin/<version>`.
- Every `web_search` and `web_extract` call spends Venice API credits with no separate Hermes approval prompt.
- `exa` (default) and `brave` use Zero Data Retention (queries are not stored or logged); `google` proxies anonymized queries through Venice's infrastructure without associating your identity.
- `VENICE_API_KEY` is read through Hermes's profile-aware credential helper (`agent.web_search_provider.get_provider_env` / `agent.secret_scope`) and sent only over HTTPS or to a loopback address. Requests go through Hermes's credentialed HTTP helper, which uses your system TLS trust store and strips credentials on cross-origin redirects (or refuses redirects when run outside Hermes).
- Hermes enables `web.keyless_rescue: true` by default, which can retry a failed search or fully-failed scrape batch once against Hermes's anonymous keyless backends (Exa, Parallel, Firecrawl, Keenable). If you want queries and target URLs to never leave Venice on error, set `web.keyless_rescue: false` in `~/.hermes/config.yaml`.
- The plugin writes no files, starts no background threads or processes, and collects no telemetry. Hermes's own web tool pipeline handles SSRF filtering, website policy checks, truncation, and caching.

### Shared search cache note

Hermes's built-in in-memory search cache keys on `(provider, query, limit)` and does not include plugin settings or Hermes profile names. If you switch `search_provider` (`brave` / `exa` / `google`) mid-session or run multiple profiles with different `search_provider` settings in the same gateway process, set `web.cache_enabled: false` in `~/.hermes/config.yaml`.

## Uninstall

```bash
hermes plugins remove venice-search
```
