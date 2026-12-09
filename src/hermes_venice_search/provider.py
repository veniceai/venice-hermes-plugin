"""Venice AI web search and page scraping provider for Hermes Agent."""

from __future__ import annotations

import asyncio
import logging
import re
from typing import Any

from . import _http

logger = logging.getLogger(__name__)

DEFAULT_SEARCH_PROVIDER = "brave"
VALID_SEARCH_PROVIDERS = frozenset({"brave", "exa", "google"})
DEFAULT_SEARCH_LIMIT = 5
MAX_SEARCH_LIMIT = 20
MAX_QUERY_LENGTH = 400
MAX_CONCURRENT_SCRAPES = 3

_API_KEY_ENV = "VENICE_API_KEY"
_API_KEY_URL = "https://venice.ai/settings/api"
_HEADING_RE = re.compile(r"^\s*#\s+(.+?)\s*$", re.MULTILINE)


def _missing_key_message() -> str:
    return (
        f"{_API_KEY_ENV} is not set. Create a key at {_API_KEY_URL} "
        "and add it to ~/.hermes/.env or configure it via `hermes tools`."
    )


def _search_fail(message: str) -> dict[str, Any]:
    return {"success": False, "error": f"Venice web search: {message}"}


def _extract_fail_entry(url: str, error: str) -> dict[str, Any]:
    return {
        "url": url,
        "title": "",
        "content": "",
        "raw_content": "",
        "error": error,
        "metadata": {"sourceURL": url},
    }


def _extract_markdown_title(markdown: str) -> str:
    match = _HEADING_RE.search(markdown)
    if not match:
        return ""
    return match.group(1).strip().rstrip("#").strip()


def _clamp_limit(limit: Any) -> int:
    if isinstance(limit, bool):
        return DEFAULT_SEARCH_LIMIT
    try:
        parsed = int(limit)
    except (TypeError, ValueError):
        return DEFAULT_SEARCH_LIMIT
    return max(1, min(parsed, MAX_SEARCH_LIMIT))


def _normalize_search_results(payload: Any, limit: int) -> dict[str, Any]:
    if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
        raise _http.VeniceAPIError(
            "Venice search response must contain a results list."
        )

    web_results: list[dict[str, Any]] = []
    for item in payload["results"][:limit]:
        if not isinstance(item, dict):
            continue
        url = item.get("url")
        if not isinstance(url, str) or not url.strip():
            continue
        title = item.get("title")
        content = item.get("content")
        date = item.get("date")
        row: dict[str, Any] = {
            "title": title if isinstance(title, str) else "",
            "url": url.strip(),
            "description": content if isinstance(content, str) else "",
            "position": len(web_results) + 1,
        }
        if isinstance(date, str) and date.strip():
            row["date"] = date.strip()
        web_results.append(row)
    return {"success": True, "data": {"web": web_results}}


def _scrape_single_url(
    scrape_endpoint: str, target_url: str, api_key: str
) -> dict[str, Any]:
    try:
        payload = _http.post_json(
            scrape_endpoint,
            {"url": target_url},
            api_key,
            timeout=_http._SCRAPE_TIMEOUT_SECONDS,
            max_response_bytes=_http._MAX_SCRAPE_RESPONSE_BYTES,
        )
    except _http.VeniceAPIError as exc:
        logger.debug("Venice scrape failed for %s: %s", target_url, exc)
        return _extract_fail_entry(target_url, str(exc))
    except Exception as exc:
        logger.warning("Unexpected error scraping %s via Venice: %s", target_url, exc)
        return _extract_fail_entry(target_url, f"Venice scrape failed: {exc}")

    if not isinstance(payload, dict) or not isinstance(payload.get("content"), str):
        return _extract_fail_entry(
            target_url, "Venice scrape response did not contain page content."
        )

    content = payload["content"]
    returned_url = payload.get("url")
    final_url = (
        returned_url.strip()
        if isinstance(returned_url, str) and returned_url.strip()
        else target_url
    )
    title = _extract_markdown_title(content)
    fmt = payload.get("format")
    metadata: dict[str, Any] = {"sourceURL": target_url, "title": title}
    if isinstance(fmt, str) and fmt.strip():
        metadata["format"] = fmt.strip()

    return {
        "url": final_url,
        "title": title,
        "content": content,
        "raw_content": content,
        "metadata": metadata,
    }


def _read_plugin_config(ctx: Any, key: str, default: Any = None) -> Any:
    if ctx is None:
        return default
    getter = getattr(ctx, "get_config", None)
    if not callable(getter):
        return default
    try:
        return getter(key, default)
    except Exception as exc:
        logger.debug("Could not read plugin config key %r: %s", key, exc)
        return default


def _build_provider_class() -> type[Any] | None:
    try:
        from agent.web_search_provider import WebSearchProvider
    except ImportError:
        return None

    class _VeniceWebSearchProvider(WebSearchProvider):
        """Venice AI search (``/augment/search``) and scrape (``/augment/scrape``) backend."""

        def __init__(self, ctx: Any = None) -> None:
            # Resolve config and secrets on every call: one backend process can
            # serve multiple Hermes profiles.
            self._ctx = ctx

        @property
        def name(self) -> str:
            return "venice"

        @property
        def display_name(self) -> str:
            return "Venice AI"

        def is_available(self) -> bool:
            return bool(_http.get_secret(_API_KEY_ENV))

        def supports_search(self) -> bool:
            return True

        def supports_extract(self) -> bool:
            return True

        def get_setup_schema(self) -> dict[str, Any]:
            return {
                "name": self.display_name,
                "badge": "paid",
                "tag": (
                    "Private web search (Brave/Exa ZDR, anonymized Google) "
                    "+ Markdown page scraping."
                ),
                "env_vars": [
                    {
                        "key": _API_KEY_ENV,
                        "prompt": "Venice API key",
                        "url": _API_KEY_URL,
                    }
                ],
            }

        def _resolve_base_url(self) -> str:
            venice_cfg = _http.load_web_venice_config()
            plugin_base_url = _read_plugin_config(self._ctx, "base_url")
            return _http.resolve_base_url(
                plugin_base_url=(
                    plugin_base_url if isinstance(plugin_base_url, str) else None
                ),
                venice_cfg=venice_cfg,
            )

        def _resolve_search_provider(self) -> str:
            venice_cfg = _http.load_web_venice_config()
            raw_provider = _read_plugin_config(self._ctx, "search_provider")
            if raw_provider is None or (
                isinstance(raw_provider, str) and not raw_provider.strip()
            ):
                raw_provider = venice_cfg.get(
                    "search_provider", DEFAULT_SEARCH_PROVIDER
                )
            if not isinstance(raw_provider, str):
                raise ValueError(
                    "search_provider must be a string (brave, exa, or google)"
                )
            provider_name = raw_provider.strip().lower()
            if provider_name not in VALID_SEARCH_PROVIDERS:
                allowed = ", ".join(sorted(VALID_SEARCH_PROVIDERS))
                raise ValueError(
                    f"Unsupported Venice search_provider {raw_provider!r}; expected one of: {allowed}"
                )
            return provider_name

        def search(
            self, query: str, limit: int = DEFAULT_SEARCH_LIMIT
        ) -> dict[str, Any]:
            api_key = _http.get_secret(_API_KEY_ENV)
            if not api_key:
                return _search_fail(_missing_key_message())
            if not isinstance(query, str) or not query.strip():
                return _search_fail("query must be a non-empty string.")
            cleaned_query = query.strip()
            if len(cleaned_query) > MAX_QUERY_LENGTH:
                return _search_fail(
                    f"query must be at most {MAX_QUERY_LENGTH} characters."
                )

            try:
                search_provider = self._resolve_search_provider()
            except ValueError as exc:
                return _search_fail(str(exc))

            base_url = self._resolve_base_url()
            clamped_limit = _clamp_limit(limit)
            endpoint = f"{base_url}/augment/search"
            payload = {
                "query": cleaned_query,
                "limit": clamped_limit,
                "search_provider": search_provider,
            }
            try:
                response = _http.post_json(
                    endpoint,
                    payload,
                    api_key,
                    timeout=_http._SEARCH_TIMEOUT_SECONDS,
                    max_response_bytes=_http._MAX_SEARCH_RESPONSE_BYTES,
                )
                return _normalize_search_results(response, clamped_limit)
            except _http.VeniceAPIError as exc:
                logger.warning("Venice search error: %s", exc)
                return _search_fail(str(exc))
            except Exception as exc:
                logger.warning("Unexpected Venice search error: %s", exc)
                return _search_fail(f"unexpected error: {exc}")

        async def extract(self, urls: list[str], **kwargs: Any) -> list[dict[str, Any]]:
            del (
                kwargs
            )  # Hermes passes format/include_raw/max_chars; Venice returns Markdown.
            if not urls:
                return []

            api_key = _http.get_secret(_API_KEY_ENV)
            if not api_key:
                msg = _missing_key_message()
                return [_extract_fail_entry(url, msg) for url in urls]

            base_url = self._resolve_base_url()
            endpoint = f"{base_url}/augment/scrape"
            if not _http.can_send_credentials(endpoint):
                msg = (
                    "Refusing to send VENICE_API_KEY over non-HTTPS, non-loopback URL."
                )
                return [_extract_fail_entry(url, msg) for url in urls]

            semaphore = asyncio.Semaphore(MAX_CONCURRENT_SCRAPES)

            async def _bounded(target_url: str) -> dict[str, Any]:
                async with semaphore:
                    return await asyncio.to_thread(
                        _scrape_single_url, endpoint, target_url, api_key
                    )

            return list(await asyncio.gather(*(_bounded(url) for url in urls)))

    return _VeniceWebSearchProvider


VeniceWebSearchProvider: type[Any] | None = _build_provider_class()
