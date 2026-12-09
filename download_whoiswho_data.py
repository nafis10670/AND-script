#!/usr/bin/env python3
"""Download official WhoIsWho na-v3 train JSON from AMiner CDN (works on Windows)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Iterable, Tuple

import requests

CDN_BASE = "https://lfs.aminer.cn/misc/ND-data"
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    )
}

FILES = ("train_author.json", "train_pub.json")


def cdn_url(version: str, filename: str) -> str:
    return f"{CDN_BASE}/na-{version}/{filename}"


def download_file(url: str, dest: str, chunk_size: int = 1024 * 1024) -> None:
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    if os.path.isfile(dest):
        print(f"Already exists, skipping: {dest}")
        return

    print(f"Downloading {url}")
    print(f"         -> {dest}")
    with requests.get(url, headers=HEADERS, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        done = 0
        with open(dest, "wb") as out:
            for chunk in resp.iter_content(chunk_size=chunk_size):
                if not chunk:
                    continue
                out.write(chunk)
                done += len(chunk)
                if total:
                    pct = 100.0 * done / total
                    print(f"\r  {pct:5.1f}% ({done:,} / {total:,} bytes)", end="", flush=True)
        print()

    with open(dest, "r", encoding="utf-8") as f:
        json.load(f)
    print(f"OK: {dest}")


def download_version(version: str, out_dir: str, files: Iterable[str] = FILES) -> None:
    for name in files:
        url = cdn_url(version, name)
        dest = os.path.join(out_dir, name)
        download_file(url, dest)


def main() -> None:
    ap = argparse.ArgumentParser(description="Download WhoIsWho train JSON from AMiner CDN")
    ap.add_argument("--version", default="v3", choices=("v2", "v3"), help="Dataset version")
    ap.add_argument("--out-dir", default="v3", help="Output directory")
    args = ap.parse_args()

    try:
        download_version(args.version, os.path.abspath(args.out_dir))
    except requests.HTTPError as exc:
        print(f"Download failed: {exc}", file=sys.stderr)
        sys.exit(1)

    author_path = os.path.join(args.out_dir, "train_author.json")
    pub_path = os.path.join(args.out_dir, "train_pub.json")
    with open(author_path, encoding="utf-8") as f:
        n_names = len(json.load(f))
    with open(pub_path, encoding="utf-8") as f:
        n_papers = len(json.load(f))
    print(f"\nDone: {n_names} atomic names, {n_papers:,} papers in {args.out_dir}/")


if __name__ == "__main__":
    main()
