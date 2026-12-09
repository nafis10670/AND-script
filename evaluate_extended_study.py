#!/usr/bin/env python3
"""Evaluate AND outputs with both pooled and official per-name macro metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import pandas as pd

from and_baseline_common import (
    bootstrap_mean_ci,
    evaluate_dataframe,
    load_cluster_csv,
    paired_bootstrap_difference,
    save_json,
)

DEFAULT_OUTPUTS = {
    "W0": "wu_metadata/wu_graph.csv",
    "W1": "wu_citations/wu_graph.csv",
    "R1": "rule_merge/clusters.csv",
    "P0": "llm_on_metadata/postmerge.csv",
    "P1": "llm_llama33_dual_p50/postmerge.csv",
    "A1": "abl_no_dual/postmerge.csv",
    "A2": "abl_mistral_dual_p50/postmerge.csv",
    "A3": "abl_llama33_dual_p20/postmerge.csv",
    "T1": "threshold_merge/clusters.csv",
    "U2": "specter2_hac/clusters.csv",
    "S1": "pairwise_logistic/clusters.csv",
    "S2": "pairwise_lgbm/clusters.csv",
    "SND": "official_snd/clusters.csv",
}


def markdown(rows: list[dict], metric: str) -> str:
    title = "Official macro per-name" if metric == "macro" else "Global micro"
    lines = [
        f"# Extended AND study — {title}",
        "",
        "| ID | Records | P | R | F1 | F1 95% CI | Clusters |",
        "|----|---------|---|---|----|-----------|----------|",
    ]
    for row in rows:
        m = row[metric]
        ci = row["macro_f1_ci"] if metric == "macro" else None
        ci_text = f"[{ci[0]:.4f}, {ci[1]:.4f}]" if ci else "—"
        lines.append(
            f"| {row['id']} | {row['records']} | {m['precision']:.4f} | "
            f"{m['recall']:.4f} | {m['f1']:.4f} | {ci_text} | "
            f"{row['pred_clusters']} |"
        )
    return "\n".join(lines) + "\n"


def parse_comparison(value: str) -> tuple[str, str]:
    if "=" not in value:
        raise ValueError(f"--comparison must be LEFT=RIGHT, got {value!r}")
    left, right = (part.strip() for part in value.split("=", 1))
    if not left or not right:
        raise ValueError(f"--comparison must be LEFT=RIGHT, got {value!r}")
    if left == right:
        raise ValueError(f"--comparison sides must differ, got {value!r}")
    return left, right


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--study-dir", required=True)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument(
        "--method",
        action="append",
        default=[],
        help="Additional/override method as ID=relative-or-absolute.csv",
    )
    ap.add_argument(
        "--comparison",
        action="append",
        default=[],
        help="Additional paired macro-F1 comparison as LEFT=RIGHT",
    )
    ap.add_argument("--bootstrap", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    study = Path(args.study_dir).resolve()
    out = Path(args.out_dir).resolve() if args.out_dir else study / "extended_evaluation"
    out.mkdir(parents=True, exist_ok=True)

    paths: Dict[str, Path] = {key: study / rel for key, rel in DEFAULT_OUTPUTS.items()}
    for item in args.method:
        if "=" not in item:
            raise SystemExit(f"--method must be ID=path, got {item!r}")
        key, raw = item.split("=", 1)
        path = Path(raw)
        if path.is_absolute():
            paths[key] = path
        elif path.is_file():
            paths[key] = path.resolve()
        else:
            paths[key] = study / path

    rows: list[dict] = []
    per_method: Dict[str, pd.DataFrame] = {}
    expected_keys: set[tuple[str, str]] | None = None
    expected_id: str | None = None
    for method_id, path in paths.items():
        if not path.is_file():
            continue
        df = load_cluster_csv(path)
        keys = set(zip(df["atomic_name"].astype(str), df["paper_id"].astype(str)))
        if expected_keys is None:
            expected_keys, expected_id = keys, method_id
        elif keys != expected_keys:
            raise SystemExit(
                f"Paper/name set mismatch: {method_id} has {len(keys)} rows but "
                f"{expected_id} has {len(expected_keys)}. Missing={len(expected_keys-keys)}, "
                f"extra={len(keys-expected_keys)}. Evaluate only outputs from the same run."
            )
        result = evaluate_dataframe(df)
        per_name = result.pop("per_name")
        low, high = bootstrap_mean_ci(
            per_name["f1"], seed=args.seed, n_boot=args.bootstrap
        )
        row = {
            "id": method_id,
            "file": str(path),
            **result,
            "macro_f1_ci": [low, high],
        }
        rows.append(row)
        per_method[method_id] = per_name
        per_name.insert(0, "method", method_id)

    if not rows:
        raise SystemExit(f"No result CSVs found under {study}")

    pd.concat(per_method.values(), ignore_index=True).to_csv(
        out / "per_name_metrics.csv", index=False
    )
    save_json(out / "summary_all.json", rows)
    save_json(out / "summary_micro.json", [{**r, "metrics": r["micro"]} for r in rows])
    save_json(out / "summary_macro.json", [{**r, "metrics": r["macro"]} for r in rows])
    (out / "summary_micro.md").write_text(markdown(rows, "micro"), encoding="utf-8")
    (out / "summary_macro.md").write_text(markdown(rows, "macro"), encoding="utf-8")

    significance: Dict[str, dict] = {}
    comparison_pairs: list[tuple[str, str]] = []
    for left in per_method:
        for right in ("W1", "R1", "P1"):
            if left == right or right not in per_method:
                continue
            comparison_pairs.append((left, right))
    try:
        comparison_pairs.extend(parse_comparison(item) for item in args.comparison)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    seen: set[tuple[str, str]] = set()
    for left, right in comparison_pairs:
        if (left, right) in seen:
            continue
        seen.add((left, right))
        missing = [method for method in (left, right) if method not in per_method]
        if missing:
            raise SystemExit(
                f"Unknown method(s) in --comparison {left}={right}: {missing}"
            )
        significance[f"{left}_minus_{right}"] = paired_bootstrap_difference(
            per_method[left],
            per_method[right],
            seed=args.seed,
            n_boot=args.bootstrap,
        )
    save_json(out / "significance.json", significance)
    print(f"Evaluated {len(rows)} methods; wrote {out}")


if __name__ == "__main__":
    main()
