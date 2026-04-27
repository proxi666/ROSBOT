#!/usr/bin/env python3
"""Download GitIngest dumps for GitHub repositories listed in a config file."""

from __future__ import annotations

import argparse
import sys
import json
import re
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, Iterable, List, Tuple, Union

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
CONFIG_DEFAULT = SCRIPT_DIR / "repos.yaml"
OUT_DIR_DEFAULT = PROJECT_ROOT / "gitingest" / "manual"
GITINGEST_API = "https://gitingest.com/api/ingest"
MAX_FILE_SIZE_KB_DEFAULT = 102400  # 100 MB cap used by the UI slider

RepoEntry = Union[str, Dict[str, str]]


def _parse_simple_lines(text: str) -> List[RepoEntry]:
    """Parse newline-separated URLs or minimal YAML-style entries."""

    entries: List[RepoEntry] = []
    pending_dict: Dict[str, str] | None = None

    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue

        if stripped.startswith("- "):
            stripped = stripped[2:].strip()

        if stripped.startswith("url:"):
            if pending_dict is None:
                pending_dict = {}
            pending_dict["url"] = stripped.split(":", 1)[1].strip()
            continue

        if stripped.startswith("ref:"):
            if pending_dict is None:
                pending_dict = {}
            pending_dict["ref"] = stripped.split(":", 1)[1].strip()
            continue

        if stripped.endswith(":"):
            # Section header such as "repos:" or plain text label.
            continue

        if stripped.startswith("http://") or stripped.startswith("https://"):
            if pending_dict:
                if "url" not in pending_dict:
                    pending_dict["url"] = stripped
                entries.append(pending_dict)
                pending_dict = None
            else:
                entries.append(stripped)
            continue

        # Reset pending dict on unrecognized content.
        pending_dict = None

    if pending_dict:
        entries.append(pending_dict)

    return entries


def load_config(path: Path) -> List[RepoEntry]:
    """Load repository entries from YAML or plain text."""

    text = path.read_text(encoding="utf-8")

    try:
        import yaml  # type: ignore
    except ModuleNotFoundError:
        yaml = None  # type: ignore

    if yaml is not None:  # pragma: no cover - optional dependency
        data = yaml.safe_load(text)
        if isinstance(data, dict):
            repos = data.get("repos", [])
            if isinstance(repos, list):
                return repos
        elif isinstance(data, list):
            return data
        elif isinstance(data, str):
            entries = _parse_simple_lines(data)
            if entries and not any(isinstance(item, str) and " " in item for item in entries):
                return entries

    return _parse_simple_lines(text)


def parse_repo_url(url: str) -> Tuple[str, str, str | None]:
    """Extract owner, repo, and optional ref from a GitHub URL."""

    parsed = urllib.parse.urlparse(url)
    if "github.com" not in parsed.netloc.lower():
        raise ValueError("URL must point to github.com")

    path_parts = [part for part in parsed.path.split("/") if part]
    if len(path_parts) < 2:
        raise ValueError("GitHub URL must include owner and repository name")

    owner, repo = path_parts[0], path_parts[1]
    repo = repo[:-4] if repo.endswith(".git") else repo

    ref: str | None = None
    if len(path_parts) >= 4 and path_parts[2] == "tree":
        ref = path_parts[3]

    query = urllib.parse.parse_qs(parsed.query)
    if "ref" in query and query["ref"]:
        ref = query["ref"][0]

    if parsed.fragment:
        ref = parsed.fragment

    return owner, repo, ref


def _safe_part(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value)


def build_filename(owner: str, repo: str, ref: str | None) -> str:
    owner_safe = _safe_part(owner)
    repo_safe = _safe_part(repo)
    suffix = f"__{_safe_part(ref)}" if ref else ""
    return f"{owner_safe}__{repo_safe}{suffix}.gitingest.txt"


def request_digest_url(input_url: str) -> str:
    payload = {
        "input_text": input_url,
        "token": "",
        "max_file_size": str(MAX_FILE_SIZE_KB_DEFAULT),
        "pattern_type": "exclude",
        "pattern": "",
    }

    request = urllib.request.Request(
        GITINGEST_API,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "User-Agent": "gitingest-downloader/1.0",
        },
    )

    try:
        with urllib.request.urlopen(request) as resp:
            result = json.load(resp)
    except urllib.error.HTTPError as exc:  # pragma: no cover - network
        message = getattr(exc, "reason", str(exc))
        raise RuntimeError(f"GitIngest API error ({exc.code}): {message}") from exc

    if not isinstance(result, dict):
        raise RuntimeError("Unexpected response type from GitIngest API.")

    if error := result.get("error"):
        raise RuntimeError(f"GitIngest API reported an error: {error}")

    digest_url = result.get("digest_url")
    if not digest_url:
        raise RuntimeError("Missing digest_url in GitIngest API response.")

    return digest_url


def stream_download(url: str, destination: Path) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "gitingest-downloader/1.0"})

    try:
        with urllib.request.urlopen(request) as resp:
            destination.parent.mkdir(parents=True, exist_ok=True)
            with destination.open("wb") as fh:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    fh.write(chunk)
    except urllib.error.URLError as exc:  # pragma: no cover - network
        raise RuntimeError(f"Failed to download digest from {url}: {exc}") from exc


def download_gitingest(owner: str, repo: str, destination: Path, ref: str | None, original_url: str) -> None:
    digest_url = request_digest_url(original_url)
    stream_download(digest_url, destination)


def normalize_entry(entry: RepoEntry) -> Tuple[str, str | None]:
    if isinstance(entry, str):
        return entry, None
    url = entry.get("url")
    if not url:
        raise ValueError("Missing 'url' in repo entry")
    return url, entry.get("ref")


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download GitIngest dumps for GitHub repositories.")
    parser.add_argument("--config", type=Path, default=CONFIG_DEFAULT, help="Path to config file with GitHub URLs.")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR_DEFAULT, help="Directory to store .gitingest.txt files.")
    parser.add_argument("--force", action="store_true", help="Overwrite existing files instead of skipping.")
    args = parser.parse_args(list(argv) if argv is not None else None)

    if not args.config.exists():
        print(f"Config file not found: {args.config}", file=sys.stderr)
        return 1

    try:
        entries = load_config(args.config)
    except Exception as exc:
        print(f"Failed to read config: {exc}", file=sys.stderr)
        return 1

    if not entries:
        print("No repositories defined in config.", file=sys.stderr)
        return 1

    for entry in entries:
        try:
            url, ref_override = normalize_entry(entry)
            owner, repo, ref_from_url = parse_repo_url(url)
            ref = ref_override or ref_from_url
        except Exception as exc:
            print(f"Skipping entry {entry!r}: {exc}", file=sys.stderr)
            continue

        filename = build_filename(owner, repo, ref)
        dest_path = args.out_dir / filename

        if dest_path.exists():
            size = dest_path.stat().st_size
            if size > 0 and not args.force:
                print(f"Skipping existing {dest_path}")
                continue
            if size == 0:
                print(f"Re-downloading empty file {dest_path}")

        try:
            download_gitingest(owner, repo, dest_path, ref, url)
        except Exception as exc:
            print(f"Failed to fetch {owner}/{repo}: {exc}", file=sys.stderr)
            if dest_path.exists():
                dest_path.unlink(missing_ok=True)
            continue

        print(f"Saved {dest_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
