"""Venice AI web search and scraping plugin (``venice-search``) for Hermes Agent.

Registers ``VeniceWebSearchProvider`` (``web.backend: venice``, or
independently via ``web.search_backend: venice`` / ``web.extract_backend: venice``),
backed by Venice's ``POST /augment/search`` and ``POST /augment/scrape`` endpoints.

Hermes loads this plugin via ``PluginManager`` (from a ``hermes plugins
install`` clone, ``$HERMES_HOME/plugins/venice-search/``, or the
``hermes_agent.plugins`` Python entry point) and calls ``register(ctx)``.
"""

from __future__ import annotations

from typing import Any

from ._http import __version__
from .provider import (
    DEFAULT_SEARCH_PROVIDER,
    VALID_SEARCH_PROVIDERS,
    VeniceWebSearchProvider,
)


def register(ctx: Any) -> None:
    """Register the Venice AI web search and extract backend with Hermes Agent."""
    if VeniceWebSearchProvider is None:
        raise RuntimeError(
            "Hermes Agent is not importable. Install this package in the "
            "same Python environment as Hermes Agent."
        )
    ctx.register_web_search_provider(VeniceWebSearchProvider(ctx))


__all__ = (
    "DEFAULT_SEARCH_PROVIDER",
    "VALID_SEARCH_PROVIDERS",
    "VeniceWebSearchProvider",
    "__version__",
    "register",
)
