#!/usr/bin/env python3
"""
Convert a folder of ROS2 PDF books into a chunked JSONL dataset.

Each line in the output JSONL looks like:

{
  "text": "<chunk markdown>",
  "metadata": {
    "type": "docs",
    "source": "book",
    "ext": ".md",
    "path": "/abs/path/to/book.pdf",
    "book_title": "Innovative Robotics with ROS2 and Python",
    "chunk_index": 0,
    "headings": ["Chapter 1: Intro", "ROS 2 Basics"]
  }
}

You can then feed this JSONL into the same enrichment / filtering
pipeline you already use for your GitHub + website chunks.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import List, Tuple

from docling.document_converter import DocumentConverter  # pip install docling
from langchain_text_splitters import (                    # pip install langchain-text-splitters
    RecursiveCharacterTextSplitter,
)


# ---------------------------------------------------------------------------
# Simple markdown-aware chunker
# ---------------------------------------------------------------------------

HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+(.*)$")


def split_markdown_into_chunks(
    markdown: str,
    max_chars: int = 1500,
    overlap_chars: int = 200,
) -> List[Tuple[str, List[str]]]:
    """
    Very simple markdown chunker:
    - splits by double newline into paragraphs
    - accumulates up to `max_chars`
    - keeps track of the last few headings for metadata

    Returns: list of (chunk_text, headings_list)
    """
    # Optional: use LangChain recursive splitter on top of markdown
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=max_chars,
        chunk_overlap=overlap_chars,
        separators=["\n\n", "\n", " ", ""],
    )

    # First let the splitter do the heavy lifting
    raw_chunks = splitter.split_text(markdown)

    chunks: List[Tuple[str, List[str]]] = []
    headings_stack: List[str] = []

    for text in raw_chunks:
        # Update heading context from this chunk
        for line in text.splitlines():
            m = HEADING_RE.match(line)
            if m:
                heading = m.group(1).strip()
                headings_stack.append(heading)

        # Keep only the last 3 headings as "context"
        context_headings = headings_stack[-3:] if headings_stack else []

        chunks.append((text, context_headings))

    return chunks


# ---------------------------------------------------------------------------
# Book processing
# ---------------------------------------------------------------------------


def process_book(
    pdf_path: Path,
    converter: DocumentConverter,
    out_fh,
    max_chars: int,
    overlap_chars: int,
) -> int:
    """
    Convert a single PDF to markdown, chunk it, and append JSONL lines
    to the open file handle `out_fh`.

    Returns: number of chunks written.
    """
    print(f"[+] Converting {pdf_path.name}")
    result = converter.convert(str(pdf_path))
    md = result.document.export_to_markdown()

    # Derive a simple title from file name (you can tweak later if needed)
    book_title = pdf_path.stem.replace("_", " ").replace("-", " ").strip()

    chunks = split_markdown_into_chunks(md, max_chars=max_chars, overlap_chars=overlap_chars)

    written = 0
    for idx, (chunk_text, headings) in enumerate(chunks):
        record = {
            "text": chunk_text,
            "metadata": {
                # Keep aligned with your existing downstream scripts
                "type": "docs",        # so your enrich script can treat it as docs
                "source": "book",      # distinguish from github / websites
                "ext": ".md",          # the chunk text is markdown
                "path": str(pdf_path), # original source
                "book_title": book_title,
                "chunk_index": idx,
                "headings": headings,
            },
        }
        out_fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        written += 1

    print(f"    → {written} chunks")
    return written


def build_dataset(
    books_dir: Path,
    out_path: Path,
    max_chars: int,
    overlap_chars: int,
) -> None:
    """
    Walk `books_dir` for .pdf files and write a single JSONL file at `out_path`.
    """
    pdf_files = sorted(p for p in books_dir.glob("*.pdf") if p.is_file())
    if not pdf_files:
        raise SystemExit(f"No PDFs found in {books_dir}")

    out_path.parent.mkdir(parents=True, exist_ok=True)

    converter = DocumentConverter()  # reuse one instance for all books

    total_chunks = 0
    with out_path.open("w", encoding="utf-8") as out_fh:
        for pdf in pdf_files:
            total_chunks += process_book(
                pdf_path=pdf,
                converter=converter,
                out_fh=out_fh,
                max_chars=max_chars,
                overlap_chars=overlap_chars,
            )

    print(f"\nDone. Wrote {total_chunks} chunks → {out_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser(description="Build ROS2 book JSONL dataset from PDFs.")
    ap.add_argument(
        "--books-dir",
        type=Path,
        required=True,
        help="Folder containing ROS2 PDF books.",
    )
    ap.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output JSONL file path.",
    )
    ap.add_argument(
        "--max-chars",
        type=int,
        default=1500,
        help="Approx max characters per chunk (default: 1500).",
    )
    ap.add_argument(
        "--overlap",
        type=int,
        default=200,
        help="Character overlap between chunks (default: 200).",
    )

    args = ap.parse_args()

    build_dataset(
        books_dir=args.books_dir,
        out_path=args.out,
        max_chars=args.max_chars,
        overlap_chars=args.overlap,
    )


if __name__ == "__main__":
    main()
