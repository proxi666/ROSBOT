#!/usr/bin/env python3
"""
Add Gemini (via langchain_google_genai) descriptions to ROS2 GitHub code chunks.

Input JSONL (ros2_github.jsonl):
  {"text": "...", "metadata": {...}}

Behavior:
- If metadata["type"] == "code":
    -> call Gemini via GoogleGenerativeAI
    -> generate a short natural language description
    -> store metadata["llm_description"]
- Otherwise:
    -> copy record unchanged

Output:
  same JSONL shape, with llm_description added for code chunks.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAI

load_dotenv()

GEMINI_MODEL_NAME = "gemini-2.5-flash"  # adjust if needed, for example "gemini-2.0-flash"
MAX_WORKERS = 6
BATCH_SIZE = 64
MAX_RETRIES = 3
RETRY_BACKOFF_SECONDS = 2.0


def init_gemini_llm() -> GoogleGenerativeAI:
    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("GOOGLE_API_KEY env var is not set")

    # LangChain takes care of configuring the client
    llm = GoogleGenerativeAI(
        model=GEMINI_MODEL_NAME,
        temperature=0.1,
        max_output_tokens=256,
    )
    return llm


def build_prompt_for_code(text: str, md: Dict[str, Any]) -> str:
    """
    Build a prompt to explain a ROS 2 code chunk, using metadata as hints.
    """
    repo = md.get("repo")
    path = md.get("path")
    package = md.get("package")
    symbols = md.get("symbols")
    title = md.get("title")
    section_label = md.get("section_label")
    ros_distro = md.get("ros_distro")
    ext = md.get("ext")

    max_len = 4000
    snippet = text[:max_len]

    lines = []
    lines.append(
        "You are analyzing a ROS 2 code chunk from a robotics repository. "
        "Explain what this code does and how it fits in a ROS 2 system."
    )
    lines.append(
        "Write a concise description in 2 to 4 sentences using clear technical language. "
        "Mention important ROS 2 concepts such as nodes, topics, services, actions, parameters, "
        "lifecycle, Nav2, MoveIt2, ros2_control, tf2, and so on if they are relevant."
    )
    lines.append("Do not rewrite the code. Only describe the behavior and purpose.")
    lines.append("")
    lines.append("Context from metadata (may be partially empty):")
    lines.append(f"- repo: {repo}")
    lines.append(f"- path: {path}")
    lines.append(f"- package: {package}")
    lines.append(f"- symbols: {symbols}")
    lines.append(f"- title: {title}")
    lines.append(f"- section_label: {section_label}")
    lines.append(f"- ros_distro: {ros_distro}")
    lines.append(f"- ext: {ext}")
    lines.append("")
    lines.append("Code chunk:")
    lines.append(snippet)
    lines.append("")
    lines.append(
        "Return only the description text. "
        "Do not include JSON, quotes, bullet points, or meta commentary."
    )

    return "\n".join(lines)


def call_gemini_with_retry(llm: GoogleGenerativeAI, prompt: str) -> str:
    last_err: Exception | None = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            # In langchain_google_genai, invoke returns a plain string for LLMs
            text = llm.invoke(prompt)
            if not text or not text.strip():
                raise ValueError("Empty response from Gemini")
            return text.strip()
        except Exception as e:
            last_err = e
            if attempt < MAX_RETRIES:
                wait = RETRY_BACKOFF_SECONDS * attempt
                print(f"[WARN] Gemini call failed (attempt {attempt}), retrying in {wait:.1f}s: {e}")
                time.sleep(wait)
            else:
                print(f"[WARN] Gemini failed after {MAX_RETRIES} attempts, leaving llm_description empty: {e}")
                return ""
    raise last_err  # type: ignore


def process_record(llm: GoogleGenerativeAI, rec: Dict[str, Any]) -> Dict[str, Any]:
    md = rec.get("metadata", {}) or {}
    chunk_type = md.get("type")

    if chunk_type != "code":
        return rec

    if md.get("llm_description"):
        return rec

    text = rec.get("text", "")
    if not text.strip():
        return rec

    prompt = build_prompt_for_code(text, md)
    desc = call_gemini_with_retry(llm, prompt)
    md["llm_description"] = desc
    rec["metadata"] = md
    return rec


def process_file(llm: GoogleGenerativeAI, in_path: Path, out_path: Path):
    print(f"[INFO] Input:  {in_path}")
    print(f"[INFO] Output: {out_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    total = 0
    with in_path.open("r", encoding="utf-8") as fin, out_path.open("w", encoding="utf-8") as fout:
        batch: List[Tuple[int, Dict[str, Any]]] = []
        idx = 0

        def flush_batch():
            nonlocal batch, total
            if not batch:
                return

            results: List[Tuple[int, Dict[str, Any]]] = [None] * len(batch)  # type: ignore

            with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
                fut2pos = {}
                for pos, (_, rec) in enumerate(batch):
                    fut = ex.submit(process_record, llm, rec)
                    fut2pos[fut] = pos

                for fut in as_completed(fut2pos):
                    pos = fut2pos[fut]
                    try:
                        new_rec = fut.result()
                    except Exception as e:
                        print(f"[ERROR] process_record failed, keeping original record: {e}")
                        new_rec = batch[pos][1]
                    results[pos] = (batch[pos][0], new_rec)

            results.sort(key=lambda x: x[0])
            for _, rec in results:
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

            total += len(batch)
            print(f"[INFO] Processed {total} records so far")
            batch = []

        for line in fin:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                print("[WARN] Skipping invalid JSON line")
                continue

            batch.append((idx, rec))
            idx += 1

            if len(batch) >= BATCH_SIZE:
                flush_batch()

        flush_batch()

    print(f"[INFO] Done. Total records written: {total}")


def main():
    parser = argparse.ArgumentParser(
        description="Add Gemini (langchain_google_genai) descriptions to ROS2 GitHub code chunks."
    )
    parser.add_argument(
        "--in",
        dest="in_path",
        type=Path,
        required=True,
        help="Input JSONL file, e.g. dataset/ros2_github.jsonl",
    )
    parser.add_argument(
        "--out",
        dest="out_path",
        type=Path,
        required=True,
        help="Output JSONL file, e.g. dataset/ros2_github_llmcode.jsonl",
    )
    args = parser.parse_args()

    llm = init_gemini_llm()
    process_file(llm, args.in_path, args.out_path)


if __name__ == "__main__":
    main()
