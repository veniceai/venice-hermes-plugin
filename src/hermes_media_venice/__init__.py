"""Venice AI image and video generation plugin (``venice-media``) for Hermes Agent.

Registers both:

* ``VeniceImageGenProvider`` (``image_gen.provider: venice``) — text-to-image,
  single/multi-image editing, and 2x post-generation upscaling.
* ``VeniceVideoGenProvider`` (``video_gen.provider: venice``) — async
  text-to-video, image-to-video, and reference-to-video.

Hermes loads this plugin via ``PluginManager`` (from a ``hermes plugins
install`` clone, ``$HERMES_HOME/plugins/venice-media/``, or the
``hermes_agent.plugins`` Python entry point) and calls ``register(ctx)``.
"""

from __future__ import annotations

from typing import Any

from ._http import __version__
from ._image import (
    DEFAULT_EDIT_MODEL,
    DEFAULT_MODEL,
    VeniceImageGenProvider,
    invalidate_image_catalog_cache,
)
from ._video import (
    DEFAULT_VIDEO_MODEL,
    VeniceVideoGenProvider,
    invalidate_video_catalog_cache,
)


def invalidate_catalog_cache() -> None:
    """Drop cached image, edit, and video model catalogs."""
    invalidate_image_catalog_cache()
    invalidate_video_catalog_cache()


def register(ctx: Any) -> None:
    """Register the Venice AI image and video generation backends with Hermes Agent."""
    if VeniceImageGenProvider is None and VeniceVideoGenProvider is None:
        raise RuntimeError(
            "Hermes Agent is not importable. Install this package in the "
            "same Python environment as Hermes Agent."
        )
    if VeniceImageGenProvider is not None and hasattr(
        ctx, "register_image_gen_provider"
    ):
        ctx.register_image_gen_provider(VeniceImageGenProvider())
    if VeniceVideoGenProvider is not None and hasattr(
        ctx, "register_video_gen_provider"
    ):
        ctx.register_video_gen_provider(VeniceVideoGenProvider())


__all__ = (
    "DEFAULT_EDIT_MODEL",
    "DEFAULT_MODEL",
    "DEFAULT_VIDEO_MODEL",
    "VeniceImageGenProvider",
    "VeniceVideoGenProvider",
    "__version__",
    "invalidate_catalog_cache",
    "register",
)
