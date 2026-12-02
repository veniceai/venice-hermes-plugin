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
IMAGE_PLUGIN_NAME = "venice-image"
IMAGE_PLUGIN_PACKAGE = "hermes_image_gen_venice"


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


def install_image_gen(*, force: bool = False) -> Path:
    src = _package_dir(IMAGE_PLUGIN_PACKAGE)
    dest = _hermes_home() / "plugins" / "image_gen" / IMAGE_PLUGIN_NAME
    return _copy_plugin(src, dest, force=force)


def status() -> None:
    dest = _hermes_home() / "plugins" / "model-providers" / PLUGIN_NAME
    init = dest / "__init__.py"
    if init.is_file():
        print(f"installed: {dest}")
    else:
        print(f"not installed (expected {dest})")
        sys.exit(1)
    image_dest = _hermes_home() / "plugins" / "image_gen" / IMAGE_PLUGIN_NAME
    if (image_dest / "__init__.py").is_file():
        print(f"image-gen installed: {image_dest}")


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

    install_img_p = sub.add_parser(
        "install-image",
        help="Copy the image-gen plugin into $HERMES_HOME/plugins/image_gen/venice-image/",
    )
    install_img_p.add_argument(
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

    if args.cmd == "install-image":
        try:
            dest = install_image_gen(force=args.force)
        except (FileExistsError, RuntimeError) as exc:
            print(exc, file=sys.stderr)
            sys.exit(1)
        print(f"Installed Venice image-gen plugin → {dest}")
        print()
        print("Next steps:")
        print("  1. Add VENICE_API_KEY to ~/.hermes/.env")
        print("  2. hermes plugins enable image_gen/venice-image")
        print("  3. hermes config set image_gen.provider venice")
        return

    if args.cmd == "status":
        status()
        return
