#!/usr/bin/env python3
"""
Evaluate benchmark outputs: Wu graph, post-merge, MuseScorer (combined).

Usage:
  python evaluate_benchmark.py --output-dir results/mistral
  python evaluate_benchmark.py --wu results/mistral/wu_graph.csv --postmerge results/mistral/postmerge_smart_v2.csv --musescorer-dir results/mistral/musescorer
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from whoiswho_llm_postmerge import pairwise_prf


def eval_csv(csv_path: str, label_col: str, pred_col: str = "cluster_id") -> Dict[str, Any]:
    df = pd.read_csv(csv_path)
    if label_col not in df.columns or pred_col not in df.columns:
        raise ValueError(f"{csv_path}: missing {label_col} or {pred_col}")
    y_true = df[label_col].astype(str).tolist()
    y_pred = df[pred_col].astype(int).tolist()
    p, r, f1 = pairwise_prf(y_true, y_pred)
    return {
        "file": csv_path,
        "records": len(df),
        "true_labels": df[label_col].nunique(),
        "predicted_clusters": df[pred_col].nunique(),
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1": round(f1, 4),
    }


def combine_musescorer_outputs(musescorer_dir: str, pattern: str = "*_improved_faiss_k*.csv") -> Optional[pd.DataFrame]:
    paths = sorted(glob.glob(os.path.join(musescorer_dir, pattern)))
    if not paths:
        return None
    frames = [pd.read_csv(p) for p in paths]
    return pd.concat(frames, ignore_index=True)


def eval_musescorer_dir(musescorer_dir: str, model: str = "") -> Optional[Dict[str, Any]]:
    combined = combine_musescorer_outputs(musescorer_dir)
    if combined is None or len(combined) == 0:
        return None
    label_col = "author" if "author" in combined.columns else "author_id"
    if "cluster_id" not in combined.columns:
        return None
    y_true = combined[label_col].astype(str).tolist()
    y_pred = combined["cluster_id"].astype(int).tolist()
    p, r, f1 = pairwise_prf(y_true, y_pred)
    return {
        "method": "MuseScorer improved",
        "model": model or None,
        "file": musescorer_dir,
        "n_output_files": len(glob.glob(os.path.join(musescorer_dir, "*_improved_faiss_k*.csv"))),
        "records": len(combined),
        "true_labels": combined[label_col].nunique(),
        "predicted_clusters": combined["cluster_id"].nunique(),
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1": round(f1, 4),
    }


def write_metrics_md(rows: List[Dict[str, Any]], out_path: str) -> None:
    lines = [
        "# Benchmark Metrics",
        "",
        "| Method | Model | Records | P | R | F1 |",
        "|--------|-------|---------|---|---|-----|",
    ]
    for row in rows:
        method = row.get("method", "?")
        model = row.get("model") or "—"
        rec = row.get("records", "")
        p = row.get("precision", "")
        r = row.get("recall", "")
        f1 = row.get("f1", "")
        lines.append(f"| {method} | {model} | {rec} | {p} | {r} | {f1} |")
    lines.append("")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def discover_and_evaluate(output_dir: str, model: str = "") -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []

    wu_path = os.path.join(output_dir, "wu_graph.csv")
    if os.path.isfile(wu_path):
        m = eval_csv(wu_path, "author_id")
        m["method"] = "Wu graph baseline"
        m["model"] = None
        rows.append(m)

    pm_path = os.path.join(output_dir, "postmerge_smart_v2.csv")
    if os.path.isfile(pm_path):
        m = eval_csv(pm_path, "author_id")
        m["method"] = "Post-merge smart v2"
        m["model"] = model or None
        rows.append(m)

    ms_dir = os.path.join(output_dir, "musescorer")
    if os.path.isdir(ms_dir):
        m = eval_musescorer_dir(ms_dir, model=model)
        if m:
            rows.append(m)
    else:
        # Flat layout: CSVs directly in output_dir
        m = eval_musescorer_dir(output_dir, model=model)
        if m and m.get("n_output_files", 0) > 0:
            rows.append(m)

    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate benchmark method outputs")
    ap.add_argument("--output-dir", default=None, help="Benchmark output directory to scan")
    ap.add_argument("--wu", default=None, help="Wu graph CSV")
    ap.add_argument("--postmerge", default=None, help="Post-merge CSV")
    ap.add_argument("--musescorer-dir", default=None, help="Directory of per-name MuseScorer CSVs")
    ap.add_argument("--model", default="", help="LLM model label for post-merge / MuseScorer rows")
    ap.add_argument("--out-json", default=None, help="Write metrics JSON (default: <output-dir>/metrics.json)")
    ap.add_argument("--out-md", default=None, help="Write metrics markdown (default: <output-dir>/metrics.md)")
    args = ap.parse_args()

    rows: List[Dict[str, Any]] = []

    if args.output_dir:
        rows = discover_and_evaluate(args.output_dir, model=args.model)
        out_json = args.out_json or os.path.join(args.output_dir, "metrics.json")
        out_md = args.out_md or os.path.join(args.output_dir, "metrics.md")
    else:
        out_json = args.out_json or "metrics.json"
        out_md = args.out_md or "metrics.md"
        if args.wu and os.path.isfile(args.wu):
            m = eval_csv(args.wu, "author_id")
            m["method"] = "Wu graph baseline"
            m["model"] = None
            rows.append(m)
        if args.postmerge and os.path.isfile(args.postmerge):
            m = eval_csv(args.postmerge, "author_id")
            m["method"] = "Post-merge smart v2"
            m["model"] = args.model or None
            rows.append(m)
        if args.musescorer_dir and os.path.isdir(args.musescorer_dir):
            m = eval_musescorer_dir(args.musescorer_dir, model=args.model)
            if m:
                rows.append(m)

    if not rows:
        print("No results to evaluate.", file=sys.stderr)
        sys.exit(1)

    os.makedirs(os.path.dirname(os.path.abspath(out_json)) or ".", exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    write_metrics_md(rows, out_md)

    print(f"Wrote {out_json} and {out_md}")
    for row in rows:
        print(
            f"  {row.get('method')}: P={row.get('precision')} R={row.get('recall')} F1={row.get('f1')}"
        )


if __name__ == "__main__":
    main()
