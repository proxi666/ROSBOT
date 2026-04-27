#!/usr/bin/env python3
"""Filter gitingest dumps by removing hygiene/binary files and summarize contents."""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Iterable, Tuple

GIT_HEADER_RE = re.compile(r"^=+\s*\nFILE:\s*(?P<path>.+?)\n=+\s*$", re.MULTILINE)

SKIP_EXTS = {
    ".dae",
    ".stl",
    ".obj",
    ".glb",
    ".gltf",
    ".ply",
    ".svg",
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".gif",
    ".ico",
    ".pdf",
    ".psd",
    ".bin",
    ".pb",
    ".onnx",
    ".so",
    ".dylib",
    ".dll",
    ".a",
    ".zip",
    ".tar",
    ".gz",
    ".drawio",
}

SKIP_BASENAMES = {
    "LICENSE",
    "NOTICE",
    "LICENSE.txt",
    "NOTICE.txt",
    "CODE_OF_CONDUCT.md",
    "CODE-OF-CONDUCT.md",
    "CONTRIBUTING.md",
    "CONTRIBUTING.rst",
    ".pre-commit-config.yaml",
    "setup.cfg",
    ".flake8",
    ".pylintrc",
    "pylintrc",
    ".clang-format",
    ".clang-tidy",
    ".editorconfig",
    "mypy.ini",
    "pytest.ini",
    "tox.ini",
}

# Draw.io exports show up as XML blobs even when the extension is .xml; we
# detect the signature to drop them before embedding.
DRAWIO_XML_MARKERS = (
    "<mxfile",
    "<mxgraphmodel",
)


def iter_blocks(text: str) -> Iterable[Tuple[str, str]]:
    matches = list(GIT_HEADER_RE.finditer(text))
    if not matches:
        yield "__single__", text
        return
    for i, match in enumerate(matches):
        path = match.group("path").strip()
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        yield path, text[start:end].lstrip("\n")


def is_drawio_xml(content: str) -> bool:
    head = content.lstrip().lower()[:512]
    return any(marker in head for marker in DRAWIO_XML_MARKERS)


def should_drop(path: str, content: str) -> bool:
    from pathlib import PurePosixPath

    rel = path.replace("\\", "/")
    pp = PurePosixPath(rel)
    name = pp.name
    ext = pp.suffix.lower()

    if ext in SKIP_EXTS:
        return True
    if name in SKIP_BASENAMES:
        return True
    lower = name.lower()
    if lower.startswith("contributing") or lower.startswith("code_of_conduct") or lower.startswith("code-of-conduct"):
        return True
    if "ament_lint" in rel or "ament_flake8" in rel or "ament_pep257" in rel or "lint" in name.lower():
        return True
    if ext == ".xml" and is_drawio_xml(content):
        return True
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Filter gitingest files and drop large/binary assets.")
    parser.add_argument("input_dir", type=Path, help="Directory containing *.gitingest.txt dumps")
    parser.add_argument("output_dir", type=Path, help="Directory to write filtered dumps")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    total_removed = 0
    total_kept = 0
    for gitingest_path in sorted(args.input_dir.glob("*.gitingest.txt")):
        raw = gitingest_path.read_text(encoding="utf-8", errors="ignore")
        kept_blocks = []
        removed_blocks = []
        for path, content in iter_blocks(raw):
            if should_drop(path, content):
                removed_blocks.append((path, content))
                total_removed += 1
                continue
            kept_blocks.append((path, content))
            total_kept += 1

        out_path = args.output_dir / gitingest_path.name
        with out_path.open("w", encoding="utf-8") as f:
            for path, content in kept_blocks:
                f.write("=" * 63 + "\n")
                f.write(f"FILE: {path}\n")
                f.write("=" * 63 + "\n")
                f.write(content.rstrip("\n") + "\n\n")

        removed_summary = ", ".join(sorted({Path(p).suffix.lower() for p, _ in removed_blocks if Path(p).suffix}))
        print(f"{gitingest_path.name}: kept {len(kept_blocks)}, removed {len(removed_blocks)} ({removed_summary or 'none'})")

    print(f"Overall kept blocks: {total_kept}, removed: {total_removed}")


if __name__ == "__main__":
    main()
