#!/usr/bin/env python3

import argparse
import json
import os
import re
from fnmatch import fnmatch
from pathlib import Path, PurePosixPath
from typing import Dict, Iterable, List, Optional, Tuple

# ---- Splitters (LangChain) ---------------------------------------------------
try:
    # Newer splitters live in langchain_text_splitters
    from langchain_text_splitters import (
        RecursiveCharacterTextSplitter,
        Language,
        PythonCodeTextSplitter,
    )
    HAVE_NEW_SPLITTERS = True
except Exception:
    # Fallback to core (older LC installs)
    from langchain.text_splitter import RecursiveCharacterTextSplitter, Language
    try:
        from langchain.text_splitter import PythonCodeTextSplitter  # type: ignore
    except Exception:
        PythonCodeTextSplitter = None  # not critical; we'll fallback
    HAVE_NEW_SPLITTERS = False


# ----------------------------- Helpers ----------------------------------------

GIT_INGEST_FILE_RE = re.compile(r"^=+\s*\nFILE:\s*(?P<path>.+?)\n=+\s*$", re.MULTILINE)

DOC_EXTS = {".rst", ".md", ".markdown"}
CODE_EXTS = {
    ".py", ".cpp", ".cc", ".cxx", ".c", ".hpp", ".h", ".hh", ".hxx",
    ".xml", ".launch.py", ".yaml", ".yml", ".toml",
}


BINARY_OR_ASSET_EXTS = {
    ".dae",
    ".stl",
    ".obj",
    ".glb",
    ".gltf",
    ".ply",
    ".svg",
    ".drawio",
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
    ".dll",
    ".dylib",
    ".a",
    ".jar",
    ".zip",
    ".tar",
    ".gz",
}

DRAWIO_XML_MARKERS = (
    "<mxfile",
    "<mxgraphmodel",
)


def is_drawio_xml(text: str) -> bool:
    head = text.lstrip().lower()[:512]
    return any(marker in head for marker in DRAWIO_XML_MARKERS)


HYGIENE_GLOBS = [
    "license",
    "license.*",
    "notice",
    "notice.*",
    "contributing",
    "contributing.*",
    "code_of_conduct",
    "code_of_conduct.*",
    "code-of-conduct",
    "code-of-conduct.*",
    ".pre-commit*",
    "setup.cfg",
]

HYGIENE_EXACT = {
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

HYGIENE_SUFFIXES = (
    "lint.py",
    "lint.yaml",
    "lint.yml",
    "lint.toml",
)

HYGIENE_PARTIALS = (
    "ament_lint",
    "ament_flake8",
    "ament_pep257",
    "ament_cpplint",
    "ament_clang_format",
)

LANGCHAIN_LANG_BY_EXT = {
    ".py": Language.PYTHON,
    ".cpp": Language.CPP,
    ".cc": Language.CPP,
    ".cxx": Language.CPP,
    ".c": Language.CPP,         # treat C like CPP for splitter purposes
    ".hpp": Language.CPP,
    ".h": Language.CPP,
    ".hh": Language.CPP,
    ".hxx": Language.CPP,
    ".java": Language.JAVA,
    ".js": Language.JS,
    ".ts": Language.TS,
    ".go": Language.GO,
    ".rs": Language.RUST,
    ".php": Language.PHP,
    ".rb": Language.RUBY,
    ".scala": Language.SCALA,
    ".swift": Language.SWIFT,
    ".kt": Language.KOTLIN,
}

def read_text(p: Path) -> str:
    return p.read_text(encoding="utf-8", errors="ignore")

def iter_files(root: Path) -> Iterable[Path]:
    for p in root.rglob("*"):
        if p.is_file():
            yield p

def parse_gitingest_blocks(text: str) -> Iterable[Tuple[str, str]]:
    """
    Parse a typical gitingest dump of the form:

    ================================================================
    FILE: path/to/file.ext
    ================================================================
    <content...>
    (then next file header ...)

    Returns (file_path, file_content)
    """
    # Find all headers with their indices
    headers = list(GIT_INGEST_FILE_RE.finditer(text))
    if not headers:
        # Not a gitingest; treat as a single blob with unknown path
        yield ("__gitingest_single_blob__", text)
        return

    for i, m in enumerate(headers):
        path = m.group("path").strip()
        start = m.end()
        end = headers[i + 1].start() if i + 1 < len(headers) else len(text)
        content = text[start:end].lstrip("\n")
        # Trim any fence blocks like ``` we sometimes see
        content = content.strip()
        yield (path, content)


def is_drawio_diagram(content: str) -> bool:
    head = content.lstrip()[:2048]
    if "<mxfile" in head:
        return True
    return False


def should_skip_file(path_str: str) -> bool:
    posix_path = path_str.replace("\\", "/")
    parts = [part.lower() for part in PurePosixPath(posix_path).parts]
    basename = parts[-1] if parts else ""
    basename_lower = basename.lower()

    ext = Path(basename).suffix.lower()
    if ext in BINARY_OR_ASSET_EXTS:
        return True

    if basename_lower in HYGIENE_EXACT:
        return True

    for glob_pat in HYGIENE_GLOBS:
        if fnmatch(basename_lower, glob_pat):
            return True

    for suffix in HYGIENE_SUFFIXES:
        if basename_lower.endswith(suffix):
            return True

    for partial in HYGIENE_PARTIALS:
        if partial in basename_lower:
            return True

    # Also skip if any directory component is itself a hygiene filename
    for part in parts:
        if Path(part).suffix.lower() in BINARY_OR_ASSET_EXTS:
            return True
        if part in HYGIENE_EXACT:
            return True
        for glob_pat in HYGIENE_GLOBS:
            if fnmatch(part, glob_pat):
                return True
        if any(part.endswith(suffix) for suffix in HYGIENE_SUFFIXES):
            return True
        if any(partial in part for partial in HYGIENE_PARTIALS):
            return True

    return False

def guess_is_docs(path: str) -> bool:
    ext = Path(path).suffix.lower()
    if ext in DOC_EXTS:
        return True
    # Some docs are in .txt (reST) or Sphinx confs
    if ext in {".txt"} and "/doc" in path or "/docs" in path:
        return True
    return False

def guess_is_code(path: str) -> bool:
    ext = Path(path).suffix.lower()
    return ext in CODE_EXTS

def build_docs_splitter() -> RecursiveCharacterTextSplitter:
    """
    Docs need section/paragraph awareness. We bias separators
    to keep headings + their following text together and avoid
    sentence fragmentation in reST/Markdown.
    """
    # Target 3.5–5k chars ≈ ~800–1200 tokens; 10–15% overlap
    return RecursiveCharacterTextSplitter(
        separators=[
            # reST/Markdown headings and blocks
            "\n\n.. _",         # reST targets/labels
            "\n\n#### ",        # ATX h4
            "\n\n### ",         # ATX h3
            "\n\n## ",          # ATX h2
            "\n\n# ",           # ATX h1
            "\n\n.. image::",   # keep images with nearby text
            "\n\n.. code-block::",
            "\n\n.. admonition::",
            "\n\n",             # paragraph
            "\n",               # line
        ],
        chunk_size=4000,
        chunk_overlap=400,
        length_function=len,
        is_separator_regex=False,
    )

def build_code_splitter_for_ext(ext: str) -> RecursiveCharacterTextSplitter:
    """
    Try language-aware code splitter; fallback to recursive char window.
    """
    lang = LANGCHAIN_LANG_BY_EXT.get(ext.lower())
    if lang is not None:
        try:
            return RecursiveCharacterTextSplitter.from_language(
                language=lang,
                # Code wants tighter windows for fast compile-level Q&A
                chunk_size=2200,      # ≈ 400–800 toks depending on code density
                chunk_overlap=220
            )
        except Exception:
            pass

    # Special case: Python often benefits from an indent-aware splitter
    if ext.lower() == ".py" and PythonCodeTextSplitter:
        try:
            return PythonCodeTextSplitter(chunk_size=2200, chunk_overlap=220)
        except Exception:
            pass

    # Fallback: safe recursive
    return RecursiveCharacterTextSplitter(
        separators=["\nclass ", "\ndef ", "\n/**", "\n///", "\n/*", "\n//", "\n\n", "\n"],
        chunk_size=2200,
        chunk_overlap=220,
        length_function=len,
        is_separator_regex=False,
    )

def chunk_text(text: str, splitter: RecursiveCharacterTextSplitter) -> List[str]:
    chunks = splitter.split_text(text)
    # Clean trailing fences/artifacts if present
    cleaned = []
    for c in chunks:
        c = c.strip()
        if c.startswith("```") and c.endswith("```"):
            c = c.strip("`").strip()
        cleaned.append(c)
    return cleaned

def emit(documents: List[Dict], out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for d in documents:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")


def _strip_gitingest_suffix(path: Path) -> str:
    name = path.name
    if name.endswith(".gitingest.txt"):
        return name[: -len(".gitingest.txt")]
    if name.endswith(".txt"):
        return path.stem
    return path.stem


def _expand_gitingest_sources(path_like: str, default_tag: str, prefer_docs: bool) -> List[Tuple[str, Path, bool]]:
    path = Path(path_like)
    if path.is_dir():
        files = sorted(path.rglob("*.gitingest.txt")) or sorted(path.rglob("*.txt"))
        if not files:
            raise SystemExit(f"No gitingest dumps found under {path}")
        return [(_strip_gitingest_suffix(f), f, prefer_docs) for f in files]
    return [(default_tag, path, prefer_docs)]


def _is_directory_target(path: Path) -> bool:
    if path.exists():
        return path.is_dir()
    return path.suffix == ""

# ----------------------------- Main pipeline ----------------------------------

def chunk_docs_from_root(docs_root: Path, repo_tag: str) -> List[Dict]:
    splitter = build_docs_splitter()
    out: List[Dict] = []
    for p in iter_files(docs_root):
        rel_path = str(p.relative_to(docs_root)).replace(os.sep, "/")
        if should_skip_file(rel_path):
            continue
        ext = p.suffix.lower()
        if ext not in DOC_EXTS and ext not in {".txt"}:
            continue
        text = read_text(p)
        if is_drawio_diagram(text):
            continue
        for idx, chunk in enumerate(chunk_text(text, splitter)):
            out.append({
                "text": chunk,
                "metadata": {
                    "repo": repo_tag,
                    "type": "docs",
                    "path": rel_path,
                    "ext": ext,
                    "chunk_id": f"{rel_path}:{idx}",
                }
            })
    return out

def chunk_from_gitingest(gitingest_path: Path, repo_tag: str, prefer_docs: bool=False) -> List[Dict]:
    """
    Parse a gitingest dump and chunk each file with an appropriate strategy.
    If prefer_docs=True, anything not recognized as code is treated as docs.
    """
    raw = read_text(gitingest_path)
    out: List[Dict] = []
    for file_path, content in parse_gitingest_blocks(raw):
        if should_skip_file(file_path):
            continue
        if is_drawio_diagram(content):
            continue
        ext = Path(file_path).suffix.lower()
        if ext == ".xml" and is_drawio_xml(content):
            # draw.io exports serialized as XML; skip to avoid massive token explosions
            continue
        if guess_is_code(file_path):
            splitter = build_code_splitter_for_ext(ext)
            ftype = "code"
        elif prefer_docs or guess_is_docs(file_path):
            splitter = build_docs_splitter()
            ftype = "docs"
        else:
            # Unknown → safe docs splitter to preserve prose context
            splitter = build_docs_splitter()
            ftype = "docs"

        chunks = chunk_text(content, splitter)
        for idx, chunk in enumerate(chunks):
            out.append({
                "text": chunk,
                "metadata": {
                    "repo": repo_tag,
                    "type": ftype,
                    "path": file_path,
                    "ext": ext or "__none__",
                    "chunk_id": f"{file_path}:{idx}",
                }
            })
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code-gitingest", type=str, help="Path to navigation2 repo gitingest dump")
    ap.add_argument("--docs-root", type=str, help="Path to docs.nav2.org source tree (root dir)")
    ap.add_argument("--docs-gitingest", type=str, help="Path to docs gitingest dump (alternative to --docs-root)")
    ap.add_argument("--repo-tag-code", type=str, default="nav2-code", help="Repo tag label for code")
    ap.add_argument("--repo-tag-docs", type=str, default="nav2-docs", help="Repo tag label for docs")
    ap.add_argument("--out", type=str, default="./chunks_ros2.jsonl", help="Output JSONL")
    args = ap.parse_args()

    out_path = Path(args.out)

    code_sources: List[Tuple[str, Path, bool]] = []
    if args.code_gitingest:
        code_sources.extend(_expand_gitingest_sources(args.code_gitingest, args.repo_tag_code, False))

    docs_sources: List[Tuple[str, Path, bool]] = []
    if args.docs_gitingest:
        docs_sources.extend(_expand_gitingest_sources(args.docs_gitingest, args.repo_tag_docs, True))

    docs_root_chunks: List[Dict] = []
    if args.docs_root and os.path.isdir(args.docs_root):
        docs_root_chunks = chunk_docs_from_root(Path(args.docs_root), repo_tag=args.repo_tag_docs)

    total_inputs = len(code_sources) + len(docs_sources) + (1 if docs_root_chunks else 0)
    if total_inputs == 0:
        raise SystemExit("No inputs provided. Use --code-gitingest and/or (--docs-root | --docs-gitingest).")

    multiple_outputs = total_inputs > 1

    if multiple_outputs and not _is_directory_target(out_path):
        raise SystemExit("When processing multiple inputs, --out must point to a directory (use a path without extension).")

    if multiple_outputs:
        out_path.mkdir(parents=True, exist_ok=True)
        grand_total = 0

        for repo_tag, gitingest_path, prefer_docs in code_sources:
            docs = chunk_from_gitingest(gitingest_path, repo_tag=repo_tag, prefer_docs=prefer_docs)
            dest = out_path / f"{_strip_gitingest_suffix(gitingest_path)}.jsonl"
            emit(docs, dest)
            grand_total += len(docs)
            print(f"Wrote {len(docs)} chunks → {dest}")

        for repo_tag, gitingest_path, prefer_docs in docs_sources:
            docs = chunk_from_gitingest(gitingest_path, repo_tag=repo_tag, prefer_docs=prefer_docs)
            dest = out_path / f"{_strip_gitingest_suffix(gitingest_path)}.jsonl"
            emit(docs, dest)
            grand_total += len(docs)
            print(f"Wrote {len(docs)} chunks → {dest}")

        if docs_root_chunks:
            dest = out_path / f"{args.repo_tag_docs}.jsonl"
            emit(docs_root_chunks, dest)
            grand_total += len(docs_root_chunks)
            print(f"Wrote {len(docs_root_chunks)} chunks → {dest}")

        print(f"Total chunks written: {grand_total}")
        return

    # Single output path
    all_docs: List[Dict] = []
    for repo_tag, gitingest_path, prefer_docs in code_sources:
        all_docs += chunk_from_gitingest(gitingest_path, repo_tag=repo_tag, prefer_docs=prefer_docs)

    for repo_tag, gitingest_path, prefer_docs in docs_sources:
        all_docs += chunk_from_gitingest(gitingest_path, repo_tag=repo_tag, prefer_docs=prefer_docs)

    all_docs += docs_root_chunks

    emit(all_docs, out_path)
    print(f"Wrote {len(all_docs)} chunks → {out_path}")

if __name__ == "__main__":
    main()
