"""Compatibility CLI for installing the Venice provider into Hermes.

Current Hermes releases can discover packaged plugins through entry points.
For older releases, or when this package is installed outside Hermes's Python
environment, this command copies the plugin into the user plugin directory.

It lives outside the ``hermes_provider_venice`` plugin directory, which is the
directory the Hermes plugin catalog installs.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
import sys
from pathlib import Path

PLUGIN_NAME = "venice"
PLUGIN_PACKAGE = "hermes_provider_venice"
MEDIA_PLUGIN_NAME = "venice-media"
MEDIA_PLUGIN_PACKAGE = "hermes_media_venice"
SEARCH_PLUGIN_NAME = "venice-search"
SEARCH_PLUGIN_PACKAGE = "hermes_venice_search"


def _hermes_home() -> Path:
    env = os.environ.get("HERMES_HOME")
    if env:
        return Path(env).expanduser()
    return Path.home() / ".hermes"


def _package_dir(package: str) -> Path:
    spec = importlib.util.find_spec(package)
    if spec is None or spec.origin is None:
        raise RuntimeError(f"{package} is not installed in this environment.")
    return Path(spec.origin).resolve().parent


def _plugin_dir() -> Path:
    return _package_dir(PLUGIN_PACKAGE)


def _copy_plugin(src: Path, dest: Path, *, force: bool = False) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.exists():
        if not force:
            raise FileExistsError(
                f"Already installed at {dest}\nRe-run with --force to replace it."
            )
        shutil.rmtree(dest)

    shutil.copytree(
        src,
        dest,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
    )
    return dest


def install(*, force: bool = False) -> Path:
    src = _plugin_dir()
    dest = _hermes_home() / "plugins" / "model-providers" / PLUGIN_NAME
    return _copy_plugin(src, dest, force=force)


def install_media(*, force: bool = False) -> Path:
    src = _package_dir(MEDIA_PLUGIN_PACKAGE)
    dest = _hermes_home() / "plugins" / MEDIA_PLUGIN_NAME
    return _copy_plugin(src, dest, force=force)


def install_search(*, force: bool = False) -> Path:
    src = _package_dir(SEARCH_PLUGIN_PACKAGE)
    dest = _hermes_home() / "plugins" / SEARCH_PLUGIN_NAME
    return _copy_plugin(src, dest, force=force)


def status() -> None:
    dest = _hermes_home() / "plugins" / "model-providers" / PLUGIN_NAME
    init = dest / "__init__.py"
    if init.is_file():
        print(f"installed: {dest}")
    else:
        print(f"not installed (expected {dest})")
        sys.exit(1)
    media_dest = _hermes_home() / "plugins" / MEDIA_PLUGIN_NAME
    if (media_dest / "__init__.py").is_file():
        print(f"media installed: {media_dest}")
    search_dest = _hermes_home() / "plugins" / SEARCH_PLUGIN_NAME
    if (search_dest / "__init__.py").is_file():
        print(f"search installed: {search_dest}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="hermes-provider-venice",
        description="Install the Venice AI provider plugins into Hermes Agent",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    install_p = sub.add_parser(
        "install",
        help="Copy the provider into $HERMES_HOME/plugins/model-providers/venice/",
    )
    install_p.add_argument(
        "--force",
        action="store_true",
        help="Replace an existing install",
    )

    install_media_p = sub.add_parser(
        "install-media",
        help="Copy the media (image + video) plugin into $HERMES_HOME/plugins/venice-media/",
    )
    install_media_p.add_argument(
        "--force",
        action="store_true",
        help="Replace an existing install",
    )

    install_search_p = sub.add_parser(
        "install-search",
        help="Copy the web search + scrape plugin into $HERMES_HOME/plugins/venice-search/",
    )
    install_search_p.add_argument(
        "--force",
        action="store_true",
        help="Replace an existing install",
    )

    sub.add_parser("status", help="Check whether the provider is installed")

    args = parser.parse_args(argv)

    if args.cmd == "install":
        try:
            dest = install(force=args.force)
        except (FileExistsError, RuntimeError) as exc:
            print(exc, file=sys.stderr)
            sys.exit(1)
        print(f"Installed Venice provider → {dest}")
        print()
        print("Next steps:")
        print("  1. Add VENICE_API_KEY to ~/.hermes/.env")
        print("     (create a key at https://venice.ai/settings/api)")
        print("  2. hermes -z 'hello' --provider venice -m zai-org-glm-5-2")
        print("     or set model.provider: venice in config.yaml")
        return

    if args.cmd == "install-media":
        try:
            dest = install_media(force=args.force)
        except (FileExistsError, RuntimeError) as exc:
            print(exc, file=sys.stderr)
            sys.exit(1)
        print(f"Installed Venice media plugin → {dest}")
        print()
        print("Next steps:")
        print("  1. Add VENICE_API_KEY to ~/.hermes/.env")
        print("  2. hermes plugins enable venice-media")
        print("  3. hermes config set image_gen.provider venice")
        print("     hermes config set video_gen.provider venice")
        return

    if args.cmd == "install-search":
        try:
            dest = install_search(force=args.force)
        except (FileExistsError, RuntimeError) as exc:
            print(exc, file=sys.stderr)
            sys.exit(1)
        print(f"Installed Venice web search plugin → {dest}")
        print()
        print("Next steps:")
        print("  1. Add VENICE_API_KEY to ~/.hermes/.env")
        print("  2. hermes plugins enable venice-search")
        print("  3. hermes config set web.backend venice")
        return

    if args.cmd == "status":
        status()
        return
