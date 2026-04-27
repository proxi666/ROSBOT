#!/usr/bin/env python3
import argparse
import asyncio
import json
from pathlib import Path
from typing import List, Dict, Iterable, Tuple
from urllib.parse import urlparse

from crawl4ai import AsyncWebCrawler
from crawl4ai.async_configs import BrowserConfig, CrawlerRunConfig
from crawl4ai.deep_crawling import BFSDeepCrawlStrategy
from crawl4ai.content_scraping_strategy import LXMLWebScrapingStrategy

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except Exception:
    from langchain.text_splitter import RecursiveCharacterTextSplitter  # type: ignore


# ------------- Splitter helpers ---------------

def build_docs_splitter() -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        separators=[
            "\n\n.. _",
            "\n\n#### ",
            "\n\n### ",
            "\n\n## ",
            "\n\n# ",
            "\n\n.. image::",
            "\n\n.. code-block::",
            "\n\n.. admonition::",
            "\n\n",
            "\n",
        ],
        chunk_size=4000,
        chunk_overlap=400,
        length_function=len,
        is_separator_regex=False,
    )


def chunk_text(text: str, splitter: RecursiveCharacterTextSplitter) -> List[str]:
    chunks = splitter.split_text(text)
    cleaned = []
    for c in chunks:
        c = c.strip()
        if c.startswith("```") and c.endswith("```"):
            c = c.strip("`").strip()
        if c:
            cleaned.append(c)
    return cleaned


# ------------- URL handling helpers -----------

def should_keep_url(seed_url: str, url: str) -> bool:
    """
    Decide whether a crawled page should be kept in the JSONL output.

    - Only keep same-domain URLs.
    - For docs.ros.org, control.ros.org, industrial-training, restrict to Humble.
    - For robotics.stackexchange.com, keep only question pages (`/questions/...`).
    """
    seed = urlparse(seed_url)
    parsed = urlparse(url)

    if parsed.netloc != seed.netloc:
        return False

    host = parsed.netloc.lower()
    path = parsed.path or "/"

    # Strict Humble filters for versioned docs
    if host == "docs.ros.org":
        return "/en/humble/" in path

    if host == "control.ros.org":
        return "/humble/" in path

    if host == "industrial-training.readthedocs.io":
        return "/en/humble/" in path

    # Q&A site: keep only question pages and question lists
    if host == "robotics.stackexchange.com":
        # Tag pages like /questions/tagged/ros2 and
        # actual questions like /questions/12345/some-title
        return path.startswith("/questions")

    # Other hosts (nav2.org, micro.ros.org, autoware docs, roboticsbackend, etc.)
    return True


def load_seed_urls(sources_file: Path) -> List[str]:
    urls: List[str] = []
    for raw in sources_file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "#" in line:
            line = line.split("#", 1)[0].strip()
        if line.startswith("http://") or line.startswith("https://"):
            urls.append(line)
    return urls


def infer_repo_tag(url: str) -> str:
    parsed = urlparse(url)
    host = parsed.netloc.lower().replace(".", "_")
    path_parts = [p for p in parsed.path.lower().split("/") if p]
    tag = host
    if "humble" in path_parts:
        tag += "__humble"
    return tag


def extract_markdown_text(result) -> str:
    md = getattr(result, "markdown", None)
    if md is None:
        return ""
    fit = getattr(md, "fit_markdown", None)
    raw = getattr(md, "raw_markdown", None)
    if isinstance(fit, str) and fit.strip():
        return fit
    if isinstance(raw, str) and raw.strip():
        return raw
    return str(md)


def url_to_path_and_ext(url: str) -> Tuple[str, str]:
    parsed = urlparse(url)
    path = parsed.path or "/"
    name = path.rsplit("/", 1)[-1]
    if "." in name:
        ext = "." + name.split(".")[-1].lower()
    else:
        ext = "__none__"
    return path, ext


def classify_chunk_type(url: str) -> Tuple[str, str]:
    """
    Return (chunk_type, source) for a given URL.

    - Q&A pages from robotics.stackexchange.com -> type='qa', source='robotics_se'
    - Everything else -> type='docs', source inferred from host.
    """
    parsed = urlparse(url)
    host = parsed.netloc.lower()

    if host == "robotics.stackexchange.com" and parsed.path.startswith("/questions"):
        return "qa", "robotics_se"

    # Default docs
    return "docs", host


# ------------- Crawl and JSONL pipeline -------

async def crawl_seed(
    crawler: AsyncWebCrawler,
    seed_url: str,
    docs_splitter: RecursiveCharacterTextSplitter,
    max_depth: int,
    max_pages: int,
    min_words: int,
):
    repo_tag = infer_repo_tag(seed_url)

    strategy = BFSDeepCrawlStrategy(
        max_depth=max_depth,
        include_external=False,
        max_pages=max_pages,
    )

    run_config = CrawlerRunConfig(
        deep_crawl_strategy=strategy,
        scraping_strategy=LXMLWebScrapingStrategy(),
        verbose=True,
    )

    print(f"[seed] Crawling {seed_url} with repo tag '{repo_tag}'")

    results = await crawler.arun(seed_url, config=run_config)

    print(f"[seed] {seed_url} -> {len(results)} pages")

    for res in results:
        if not getattr(res, "success", True):
            continue

        url = res.url
        if not should_keep_url(seed_url, url):
            continue

        text = extract_markdown_text(res).strip()
        if not text:
            continue

        if len(text.split()) < min_words:
            continue

        path, ext = url_to_path_and_ext(url)
        depth = (res.metadata or {}).get("depth", 0)

        chunk_type, source = classify_chunk_type(url)

        chunks = chunk_text(text, docs_splitter)

        for idx, chunk in enumerate(chunks):
            yield {
                "text": chunk,
                "metadata": {
                    "repo": repo_tag,
                    "type": chunk_type,        # 'docs' or 'qa'
                    "source": source,          # 'robotics_se' or host name
                    "url": url,
                    "path": path,
                    "ext": ext,
                    "chunk_id": f"{url}:{idx}",
                    "depth": depth,
                },
            }


async def crawl_all(
    sources_file: Path,
    out_path: Path,
    max_depth: int,
    max_pages: int,
    min_words: int,
):
    seed_urls = load_seed_urls(sources_file)
    if not seed_urls:
        raise SystemExit(f"No URLs found in {sources_file}")

    print(f"Loaded {len(seed_urls)} seeds from {sources_file}")

    docs_splitter = build_docs_splitter()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    browser_cfg = BrowserConfig(
        headless=True,
        text_mode=True,
        verbose=True,
    )

    total_chunks = 0

    async with AsyncWebCrawler(config=browser_cfg) as crawler:
        with out_path.open("w", encoding="utf-8") as fout:
            for seed in seed_urls:
                async for record in _crawl_seed_stream(
                    crawler,
                    seed,
                    docs_splitter,
                    max_depth,
                    max_pages,
                    min_words,
                ):
                    fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                    total_chunks += 1

    print(f"\nDone. Wrote {total_chunks} chunks -> {out_path}")


async def _crawl_seed_stream(
    crawler: AsyncWebCrawler,
    seed_url: str,
    docs_splitter: RecursiveCharacterTextSplitter,
    max_depth: int,
    max_pages: int,
    min_words: int,
):
    async for record in crawl_seed(
        crawler,
        seed_url,
        docs_splitter,
        max_depth,
        max_pages,
        min_words,
    ):
        yield record


def main():
    ap = argparse.ArgumentParser(
        description="Deep crawl ROS2 docs and ROS-related Q&A into RAG-ready JSONL."
    )
    ap.add_argument(
        "--sources-file",
        type=str,
        required=True,
        help="Path to ros2_humble_sources.yaml (list of seed URLs, comments allowed).",
    )
    ap.add_argument(
        "--out",
        type=str,
        required=True,
        help="Output .jsonl file path.",
    )
    ap.add_argument(
        "--max-depth",
        type=int,
        default=2,
        help="Deep crawl max depth (0 = only seed page).",
    )
    ap.add_argument(
        "--max-pages",
        type=int,
        default=150,
        help="Maximum pages per seed URL.",
    )
    ap.add_argument(
        "--min-words",
        type=int,
        default=50,
        help="Minimum word count per page before chunking.",
    )
    args = ap.parse_args()

    sources_file = Path(args.sources_file)
    out_path = Path(args.out)

    asyncio.run(
        crawl_all(
            sources_file=sources_file,
            out_path=out_path,
            max_depth=args.max_depth,
            max_pages=args.max_pages,
            min_words=args.min_words,
        )
    )


if __name__ == "__main__":
    main()
