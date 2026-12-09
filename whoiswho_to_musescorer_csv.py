#!/usr/bin/env python3
"""
Convert WhoIsWho train JSON to MuseScorer CSV format.

Usage:
  python whoiswho_to_musescorer_csv.py --data-dir v3 --out v3/whoiswho_musescorer.csv
  python whoiswho_to_musescorer_csv.py --train-author v3/train_author.json --train-pub v3/train_pub.json --limit-names 5
"""

from __future__ import annotations

import argparse
import os
import sys

import pandas as pd

from whoiswho_wu_disambiguator import build_dataframe, load_whoiswho_train


def _join_pipe(values) -> str:
    if values is None:
        return ""
    if isinstance(values, float) and pd.isna(values):
        return ""
    if isinstance(values, str):
        return values.strip()
    if isinstance(values, list):
        return " | ".join(str(v).strip() for v in values if v and str(v).strip())
    return str(values).strip()


def convert_to_musescorer_csv(
    train_author_path: str,
    train_pub_path: str,
    out_path: str,
    limit_names: int | None = None,
) -> pd.DataFrame:
    train_author, train_pub = load_whoiswho_train(train_author_path, train_pub_path)
    df = build_dataframe(train_author, train_pub, limit_names=limit_names)
    if len(df) == 0:
        print("No rows built.")
        return df

    out = pd.DataFrame(
        {
            "atomic_name": df["atomic_name"],
            "author": df["author_id"].astype(str),
            "pubtype": "article",
            "year": df["year"],
            "title": df["title"],
            "venue": df["venue"],
            "key": df["paper_id"].astype(str),
            "ee": "",
            "url": "",
            "pub_id": df["paper_id"].astype(str),
            "paper_id": df["paper_id"].astype(str),
            "coauthors": df["coauthors"].apply(_join_pipe),
            "keywords": df["keywords"].apply(_join_pipe),
            "institution": df["institution"].fillna("").astype(str),
            "source": "whoiswho",
        }
    )

    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    out.to_csv(out_path, index=False)
    print(f"Wrote {len(out):,} rows, {out['atomic_name'].nunique():,} atomic names -> {out_path}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="WhoIsWho JSON -> MuseScorer CSV")
    ap.add_argument("--data-dir", default=None, help="Folder with train_author.json and train_pub.json")
    ap.add_argument("--train-author", default=None)
    ap.add_argument("--train-pub", default=None)
    ap.add_argument("--out", default=None, help="Output CSV path")
    ap.add_argument("--limit-names", type=int, default=None)
    args = ap.parse_args()

    if args.data_dir:
        train_author = os.path.join(args.data_dir, "train_author.json")
        train_pub = os.path.join(args.data_dir, "train_pub.json")
        out_path = args.out or os.path.join(args.data_dir, "whoiswho_musescorer.csv")
    else:
        train_author = args.train_author or "v3/train_author.json"
        train_pub = args.train_pub or "v3/train_pub.json"
        out_path = args.out or "v3/whoiswho_musescorer.csv"

    if not os.path.isfile(train_author) or not os.path.isfile(train_pub):
        print(f"Missing {train_author} or {train_pub}", file=sys.stderr)
        sys.exit(1)

    convert_to_musescorer_csv(train_author, train_pub, out_path, limit_names=args.limit_names)


if __name__ == "__main__":
    main()
