#!/usr/bin/env python3
"""
Fetch paper references and author affiliations from Semantic Scholar API.

Produces  s2_index.pkl  in the same format as  v18_index.pkl  so that
wu_disambiguator.py can use it with  --index s2_index.pkl  unchanged.

Pickle format:
    {
        "key_to_v18": {
            "__doi__<doi>": {
                "aminer_id":   str,          # Semantic Scholar paperId
                "references":  [paperId, ...],
                "author_orgs": {lower_name: affiliation, ...},
                "doi":         str,
            }
        },
        "cited_by": {
            paperId: {set of citing paperIds}
        }
    }

Usage:
    python fetch_semantic_scholar.py --csv dblp_data/dblp_subset_30_atomic.csv
    python fetch_semantic_scholar.py --csv dblp_data/dblp_subset_30_atomic.csv --out s2_index_30.pkl
    python fetch_semantic_scholar.py --csv dblp_data/dblp_subset.csv --out s2_index.pkl --workers 16
"""

import argparse
import os
import pickle
import queue
import re
import threading
import time
from collections import defaultdict

import pandas as pd
import requests
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
API_KEY      = "bXfM4EU6ROaEQ51q2goS04d2YGCb9rFH66Wdu3iJ"
BATCH_SIZE   = 500          # S2 supports up to 500 IDs per batch request
FIELDS       = "paperId,externalIds,references.paperId,authors.name,authors.affiliations"
MAX_RPS      = 90           # max requests per second across all workers (key limit is 100)
MAX_RETRIES  = 5
BACKOFF_BASE = 2.0          # exponential backoff base (seconds)
CHECKPOINT   = "s2_checkpoint.pkl"
SAVE_EVERY   = 100          # save checkpoint every N batches

BATCH_URL = "https://api.semanticscholar.org/graph/v1/paper/batch"
HEADERS   = {
    "x-api-key": API_KEY,
    "Content-Type": "application/json",
}


# ---------------------------------------------------------------------------
# Rate limiter (token bucket, shared across all threads)
# ---------------------------------------------------------------------------
class RateLimiter:
    def __init__(self, max_rps: float):
        self._lock     = threading.Lock()
        self._interval = 1.0 / max_rps
        self._next_ok  = time.monotonic()

    def acquire(self):
        with self._lock:
            now = time.monotonic()
            wait = self._next_ok - now
            if wait > 0:
                time.sleep(wait)
            self._next_ok = time.monotonic() + self._interval


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def normalize_doi(doi_str: str) -> str:
    if not doi_str:
        return ""
    return re.sub(r"^https?://doi\.org/", "", str(doi_str).strip().lower())


def load_dois(csv_path: str) -> list:
    print(f"Loading DOIs from: {csv_path}")
    df = pd.read_csv(csv_path, usecols=["ee"], dtype=str)
    dois = (
        df["ee"]
        .dropna()
        .apply(normalize_doi)
        .pipe(lambda s: s[s != ""])
        .unique()
        .tolist()
    )
    print(f"  {len(dois):,} unique DOIs found")
    return dois


def fetch_batch(doi_batch: list, session: requests.Session,
                limiter: RateLimiter) -> list:
    ids     = [f"DOI:{d}" for d in doi_batch]
    payload = {"ids": ids}
    params  = {"fields": FIELDS}

    for attempt in range(MAX_RETRIES):
        limiter.acquire()
        try:
            resp = session.post(BATCH_URL, json=payload, params=params, timeout=60)
            if resp.status_code == 200:
                return resp.json()
            if resp.status_code == 429:
                wait = BACKOFF_BASE ** (attempt + 2)
                tqdm.write(f"  Rate-limited (429). Sleeping {wait:.0f}s ...")
                time.sleep(wait)
            elif resp.status_code >= 500:
                wait = BACKOFF_BASE ** (attempt + 1)
                tqdm.write(f"  Server error {resp.status_code}. Sleeping {wait:.0f}s ...")
                time.sleep(wait)
            else:
                tqdm.write(f"  HTTP {resp.status_code}: {resp.text[:200]}")
                return []
        except requests.exceptions.RequestException as e:
            wait = BACKOFF_BASE ** (attempt + 1)
            tqdm.write(f"  Request failed ({e}). Sleeping {wait:.0f}s ...")
            time.sleep(wait)

    tqdm.write(f"  Giving up on batch after {MAX_RETRIES} retries.")
    return []


def parse_paper(paper: dict) -> dict | None:
    if not paper:
        return None
    paper_id = paper.get("paperId") or ""
    if not paper_id:
        return None

    ext = paper.get("externalIds") or {}
    doi = normalize_doi(ext.get("DOI") or "")

    references = [
        r["paperId"]
        for r in (paper.get("references") or [])
        if r and r.get("paperId")
    ]

    author_orgs = {}
    for a in (paper.get("authors") or []):
        name = (a.get("name") or "").strip().lower()
        if not name:
            continue
        affiliations = a.get("affiliations") or []
        org = affiliations[0] if affiliations else ""
        author_orgs[name] = org

    return {
        "aminer_id":   paper_id,
        "references":  references,
        "author_orgs": author_orgs,
        "doi":         doi,
    }


# ---------------------------------------------------------------------------
# Worker thread
# ---------------------------------------------------------------------------

def worker(task_q: queue.Queue, result_q: queue.Queue,
           limiter: RateLimiter, stop_event: threading.Event):
    session = requests.Session()
    session.headers.update(HEADERS)

    while not stop_event.is_set():
        try:
            batch_idx, doi_batch = task_q.get(timeout=1)
        except queue.Empty:
            continue

        results = fetch_batch(doi_batch, session, limiter)
        result_q.put((batch_idx, doi_batch, results))
        task_q.task_done()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def build_index(csv_path: str, out_pkl: str, n_workers: int):
    dois = load_dois(csv_path)

    # Resume from checkpoint
    key_to_v18: dict = {}
    done_dois:  set  = set()
    if os.path.exists(CHECKPOINT):
        print(f"Resuming from checkpoint: {CHECKPOINT}")
        with open(CHECKPOINT, "rb") as f:
            ckpt = pickle.load(f)
        key_to_v18 = ckpt.get("key_to_v18", {})
        done_dois  = ckpt.get("done_dois", set())
        print(f"  {len(done_dois):,} DOIs already fetched")

    remaining = [d for d in dois if d not in done_dois]
    print(f"  {len(remaining):,} DOIs remaining to fetch")
    if not remaining:
        print("Nothing to fetch!")
        return

    batches = [remaining[i:i+BATCH_SIZE] for i in range(0, len(remaining), BATCH_SIZE)]
    print(f"  {len(batches):,} batches of {BATCH_SIZE}  |  {n_workers} workers")

    limiter   = RateLimiter(MAX_RPS)
    task_q    = queue.Queue(maxsize=n_workers * 4)
    result_q  = queue.Queue()
    stop_event = threading.Event()

    threads = []
    for _ in range(n_workers):
        t = threading.Thread(target=worker,
                             args=(task_q, result_q, limiter, stop_event),
                             daemon=True)
        t.start()
        threads.append(t)

    found     = 0
    not_found = 0
    completed = 0
    total     = len(batches)

    # Producer thread to feed task_q
    def producer():
        for idx, batch in enumerate(batches):
            task_q.put((idx, batch))
        task_q.join()          # wait until all tasks consumed
        stop_event.set()

    prod_thread = threading.Thread(target=producer, daemon=True)
    prod_thread.start()

    lock = threading.Lock()

    with tqdm(total=total, desc="S2 batches", unit="batch") as pbar:
        while completed < total:
            try:
                batch_idx, doi_batch, results = result_q.get(timeout=5)
            except queue.Empty:
                if stop_event.is_set() and result_q.empty():
                    break
                continue

            for doi, paper in zip(doi_batch, results or [None] * len(doi_batch)):
                done_dois.add(doi)
                parsed = parse_paper(paper)
                if parsed:
                    key_to_v18[f"__doi__{doi}"] = parsed
                    found += 1
                else:
                    not_found += 1

            completed += 1
            pbar.set_postfix(found=found, not_found=not_found)
            pbar.update(1)

            # Periodic checkpoint
            if completed % SAVE_EVERY == 0:
                with open(CHECKPOINT, "wb") as f:
                    pickle.dump(
                        {"key_to_v18": key_to_v18, "done_dois": done_dois}, f,
                        protocol=pickle.HIGHEST_PROTOCOL
                    )
                tqdm.write(f"  Checkpoint saved: {completed}/{total} batches, "
                           f"{len(key_to_v18):,} papers")

    prod_thread.join(timeout=5)

    print(f"\nFetch complete:")
    print(f"  Found in S2  : {found:,}")
    print(f"  Not in S2    : {not_found:,}")
    print(f"  Total stored : {len(key_to_v18):,}")

    # Build cited_by inverted index
    print("\nBuilding cited_by inverted index ...")
    cited_by: dict = defaultdict(set)
    for rec in tqdm(key_to_v18.values(), desc="Inverting refs"):
        citing_id = rec["aminer_id"]
        for ref_id in rec["references"]:
            cited_by[ref_id].add(citing_id)
    cited_by = dict(cited_by)
    print(f"  cited_by entries: {len(cited_by):,}")

    # Save final index
    payload = {"key_to_v18": key_to_v18, "cited_by": cited_by}
    print(f"\nSaving to: {out_pkl}")
    with open(out_pkl, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)

    size_mb = os.path.getsize(out_pkl) / 1024 / 1024
    print(f"Saved ({size_mb:.1f} MB)")

    if os.path.exists(CHECKPOINT):
        os.remove(CHECKPOINT)
        print("Checkpoint removed.")


def main():
    parser = argparse.ArgumentParser(
        description="Fetch Semantic Scholar data for DBLP papers"
    )
    parser.add_argument("--csv",     required=True,
                        help="DBLP subset CSV (with ee/DOI column)")
    parser.add_argument("--out",     default="s2_index.pkl",
                        help="Output pickle (default: s2_index.pkl)")
    parser.add_argument("--workers", type=int, default=10,
                        help="Parallel HTTP workers (default: 10)")
    args = parser.parse_args()

    if not os.path.exists(args.csv):
        print(f"ERROR: CSV not found: {args.csv}")
        return

    build_index(args.csv, args.out, args.workers)
    print("\nDone. Run disambiguation with:")
    print(f"  python wu_disambiguator.py --csv {args.csv} --index {args.out}")


if __name__ == "__main__":
    main()
