#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""Insert one bundled-vision entry into the UWP model catalogue.

The llamacpp MSIX carries a vision projector read-only in InstalledPath while
the text GGUF downloads to LocalState. The bundled catalogue is the source of
truth for that lane; the unified/Store lanes keep the text-only catalogue
untouched and do not run this script.

Usage: inject-bundled-mmproj.py <manifest.json> <entry.json>
"""

import json
import sys
from pathlib import Path


def fail(message: str) -> "NoReturn":
    print(f"inject-bundled-mmproj: {message}", file=sys.stderr)
    raise SystemExit(1)


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        fail("usage: inject-bundled-mmproj.py <manifest.json> <entry.json>")
    manifest_path = Path(argv[1])
    entry_path = Path(argv[2])

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        entry = json.loads(entry_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        fail(f"cannot read catalogue or entry: {exc}")

    if not isinstance(manifest, dict) or not isinstance(manifest.get("models"), list):
        fail(f"{manifest_path} is not a model catalogue")
    if not isinstance(entry, dict):
        fail(f"{entry_path} is not an object")
    name = entry.get("name")
    if not isinstance(name, str) or not name:
        fail(f"{entry_path} has no name")
    mmproj = entry.get("mmproj")
    if not isinstance(mmproj, str) or not mmproj:
        fail(f"{entry_path} has no top-level mmproj path")
    files = entry.get("files")
    if not isinstance(files, list) or not files:
        fail(f"{entry_path} has no files[]")
    for item in files:
        if not isinstance(item, dict) or not item.get("filename"):
            fail(f"{entry_path} has a file without a filename")
        # The projector is bundled; a files[] mmproj row would make the
        # provisioner look for it in LocalState and try to download it.
        if str(item.get("role", "")).lower() == "mmproj":
            fail(f"{entry_path} must use the top-level mmproj field, not files[].role")

    models = [item for item in manifest["models"] if item.get("name") != name]
    models.append(entry)
    manifest["models"] = models
    manifest_path.write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n",
                             encoding="utf-8")
    print(f"inject-bundled-mmproj: {name} -> {manifest_path} ({len(models)} entries)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
