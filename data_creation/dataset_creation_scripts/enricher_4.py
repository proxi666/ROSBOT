#!/usr/bin/env python3
import argparse
import json
import pathlib
import re
import sys
from pathlib import Path

HEADING_UNDERLINE = re.compile(r"^([^\n]+)\n([=-]{3,})\s*$", re.M)  # RST underlined title
ATX_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+(.*)$", re.M)          # Markdown # Title
RST_LABEL = re.compile(r"^\s*\.\.\s*_([A-Za-z0-9\-_:.]+):\s*$", re.M)

# very light heuristic for names in C++/C/Python
SYMBOL_RE = re.compile(
    r"""
    (?:
      \bclass\s+([A-Za-z_]\w+)\b                # class Foo
      |
      \bstruct\s+([A-Za-z_]\w+)\b               # struct Bar
      |
      \b([A-Za-z_]\w+)\s*\(                     # baz(  -> function-ish
    )
    """,
    re.M | re.X,
)

CODE_EXTS = {".py",".cpp",".cc",".cxx",".c",".hpp",".hh",".hxx",".h"}

def first_heading(text:str):
    # Try ATX (# Title)
    m = ATX_HEADING.search(text)
    if m: return m.group(1).strip()
    # Try RST underlines
    m = HEADING_UNDERLINE.search(text)
    if m: return m.group(1).strip()
    return None

def section_label(text:str):
    m = RST_LABEL.search(text)
    return m.group(1) if m else None

def extract_symbols(text:str, ext:str):
    if ext not in CODE_EXTS:
        return []
    names = set()
    for m in SYMBOL_RE.finditer(text):
        for g in m.groups():
            if g and len(g) < 64:  # avoid silly captures
                names.add(g)
    # prune obvious non-symbols
    bad = {"if","for","while","switch","return"}
    names = [n for n in names if n not in bad]
    return sorted(names)[:25]

def infer_package(path_str:str):
    parts = pathlib.PurePosixPath(path_str).parts
    # e.g., nav2_mppi_controller/test/critics_tests.cpp -> nav2_mppi_controller
    return parts[0] if parts else None

def _process_file(inp: Path, out: Path) -> int:
    count = 0
    out.parent.mkdir(parents=True, exist_ok=True)
    with inp.open("r", encoding="utf-8") as fin, out.open("w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            md = d.get("metadata", {})
            ext = (md.get("ext") or "").lower()

            if md.get("type") == "docs":
                t = first_heading(d["text"])
                if t:
                    md["title"] = t
                lbl = section_label(d["text"])
                if lbl:
                    md["section_label"] = lbl

            if md.get("type") == "code":
                syms = extract_symbols(d["text"], ext)
                if syms:
                    md["symbols"] = syms
                pkg = infer_package(md.get("path", ""))
                if pkg:
                    md["package"] = pkg

            d["metadata"] = md
            fout.write(json.dumps(d, ensure_ascii=False) + "\n")
            count += 1
    return count


def run(inp: str, out: str):
    in_path = Path(inp)
    out_path = Path(out)

    if in_path.is_dir():
        if out_path.exists() and out_path.is_file():
            raise SystemExit("When --in points to a directory, --out must be a directory as well.")
        if not out_path.exists():
            out_path.mkdir(parents=True, exist_ok=True)
        elif not out_path.is_dir():
            raise SystemExit("When --in points to a directory, --out must be a directory.")

        total = 0
        files = sorted(in_path.glob("*.jsonl"))
        if not files:
            raise SystemExit(f"No JSONL files found in directory {in_path}")
        for source in files:
            target = out_path / f"{source.stem}_enriched.jsonl"
            processed = _process_file(source, target)
            total += processed
            print(f"Enriched {processed} chunks → {target}")
        print(f"Total enriched chunks: {total}")
        return

    processed = _process_file(in_path, out_path)
    print(f"Enriched {processed} chunks → {out_path}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True, help="Input chunks JSONL")
    ap.add_argument("--out", dest="out", required=True, help="Output enriched JSONL")
    args = ap.parse_args()
    run(args.inp, args.out)
