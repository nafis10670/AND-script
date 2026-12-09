#!/usr/bin/env python3
"""
Phase 1 of Wu et al. (2019) replication.

Streams DBLP-Citation-network-V18.jsonl once and builds two lookup structures,
saved as v18_index.pkl:

    key_to_v18  : dblp_key  -> {aminer_id, references, author_orgs}
    cited_by    : aminer_id -> set of aminer_ids that cite it

Only V18 records that match a key present in the DBLP subset CSV are retained,
keeping memory manageable.

Usage:
    python stream_v18_index.py --csv dblp_data/dblp_subset.csv
    python stream_v18_index.py --csv dblp_data/dblp_subset_30_atomic.csv --out v18_index_30.pkl
"""

import argparse
import json
import os
import pickle
import re
from collections import defaultdict

import pandas as pd
from tqdm import tqdm


def normalize_doi(doi_str: str) -> str:
    """Strip URL prefix so DOIs are comparable bare strings."""
    if not doi_str:
        return ""
    return re.sub(r"^https?://doi\.org/", "", str(doi_str).strip().lower())


def load_dblp_keys(csv_path: str):
    """Return the set of DBLP keys and DOIs present in the subset CSV."""
    print(f"Loading DBLP subset keys from: {csv_path}")
    df = pd.read_csv(csv_path, usecols=["key", "ee"], dtype=str)
    keys = set(df["key"].dropna().str.strip())
    dois = set()
    for ee in df["ee"].dropna():
        d = normalize_doi(ee)
        if d:
            dois.add(d)
    print(f"  {len(keys):,} unique DBLP keys | {len(dois):,} unique DOIs")
    return keys, dois


def count_jsonl_lines(path: str) -> int:
    """Fast line count for progress bar."""
    count = 0
    with open(path, "rb") as f:
        for _ in f:
            count += 1
    return count


def build_index(jsonl_path: str, subset_keys: set, subset_dois: set, out_pkl: str):
    """
    Stream V18 JSONL and build:
        key_to_v18  : dblp_key -> {aminer_id, references, author_orgs}
        cited_by    : aminer_id -> set of citing aminer_ids

    author_orgs is a dict  {normalized_author_name: org_string}
    """
    print(f"\nCounting lines in {jsonl_path} ...")
    total_lines = count_jsonl_lines(jsonl_path)
    print(f"  {total_lines:,} lines found")

    key_to_v18: dict = {}
    # Temporary: all_refs[aminer_id] = list of reference aminer_ids
    # We build cited_by from this after the streaming pass.
    all_refs: dict = {}

    matched_by_key = 0
    matched_by_doi = 0
    skipped = 0

    print("\nStreaming V18 ...")
    with open(jsonl_path, encoding="utf-8", errors="replace") as f:
        for line in tqdm(f, total=total_lines, desc="V18 stream", mininterval=2):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue

            aminer_id = rec.get("id", "")
            if not aminer_id:
                continue

            references = rec.get("references") or []

            # Build author_orgs: {normalized_name -> org}
            author_orgs = {}
            for a in rec.get("authors") or []:
                name = (a.get("name") or "").strip()
                org = (a.get("org") or "").strip()
                if name:
                    author_orgs[name.lower()] = org

            # Try key-based match first
            matched = False
            for url in rec.get("url") or []:
                # V18 url looks like "db/conf/vldb/AgrawalS94"
                dblp_key = str(url).strip()
                if dblp_key.startswith("db/"):
                    dblp_key = dblp_key[3:]
                if dblp_key in subset_keys:
                    key_to_v18[dblp_key] = {
                        "aminer_id": aminer_id,
                        "references": references,
                        "author_orgs": author_orgs,
                    }
                    all_refs[aminer_id] = references
                    matched = True
                    matched_by_key += 1
                    break

            if matched:
                continue

            # Fallback: DOI match
            doi = normalize_doi(rec.get("doi") or "")
            if doi and doi in subset_dois:
                # We don't know the exact DBLP key here — store under doi temporarily.
                # wu_disambiguator.py will join by key first, then by doi.
                key_to_v18[f"__doi__{doi}"] = {
                    "aminer_id": aminer_id,
                    "references": references,
                    "author_orgs": author_orgs,
                    "doi": doi,
                }
                all_refs[aminer_id] = references
                matched_by_doi += 1
            else:
                skipped += 1

    print(f"\nMatched by DBLP key : {matched_by_key:,}")
    print(f"Matched by DOI      : {matched_by_doi:,}")
    print(f"Skipped (no match)  : {skipped:,}")
    print(f"Total retained      : {matched_by_key + matched_by_doi:,}")

    # Build inverted index: cited_by[aminer_id] = {set of papers that cite it}
    print("\nBuilding cited_by inverted index ...")
    cited_by: dict = defaultdict(set)
    for citing_id, refs in tqdm(all_refs.items(), desc="Inverting refs"):
        for ref_id in refs:
            cited_by[ref_id].add(citing_id)
    cited_by = dict(cited_by)

    print(f"cited_by entries    : {len(cited_by):,}")

    # Save
    payload = {
        "key_to_v18": key_to_v18,
        "cited_by": cited_by,
    }
    print(f"\nSaving index to: {out_pkl}")
    with open(out_pkl, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)

    size_mb = os.path.getsize(out_pkl) / 1024 / 1024
    print(f"Saved ({size_mb:.1f} MB)")


def main():
    parser = argparse.ArgumentParser(
        description="Build V18 enrichment index for Wu et al. replication"
    )
    parser.add_argument(
        "--csv",
        required=True,
        help="DBLP subset CSV (dblp_subset.csv or dblp_subset_30_atomic.csv)",
    )
    parser.add_argument(
        "--v18",
        default="DBLP-Citation-network-V18.jsonl",
        help="Path to DBLP-Citation-network-V18.jsonl",
    )
    parser.add_argument(
        "--out",
        default="v18_index.pkl",
        help="Output pickle file (default: v18_index.pkl)",
    )
    args = parser.parse_args()

    if not os.path.exists(args.v18):
        print(f"ERROR: V18 file not found: {args.v18}")
        return
    if not os.path.exists(args.csv):
        print(f"ERROR: CSV file not found: {args.csv}")
        return

    subset_keys, subset_dois = load_dblp_keys(args.csv)
    build_index(args.v18, subset_keys, subset_dois, args.out)
    print("\nDone.")


if __name__ == "__main__":
    main()
