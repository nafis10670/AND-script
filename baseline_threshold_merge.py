#!/usr/bin/env python3
"""Interpretable score-threshold judge over the exact R1/P1 candidate pool."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Iterable, Tuple

import numpy as np
import pandas as pd

from and_baseline_common import (
    apply_pair_decisions,
    build_candidate_table,
    evaluate_dataframe,
    load_cluster_csv,
    make_cluster_ids_global,
    make_name_folds,
    save_json,
    validate_name_folds,
)


def add_score(pairs: pd.DataFrame) -> pd.DataFrame:
    pairs = pairs.copy()
    pairs["score"] = (
        0.22 * pairs["coauthor_jaccard"]
        + 0.08 * np.minimum(pairs["shared_coauthors"] / 4.0, 1.0)
        + 0.18 * pairs["keyword_jaccard"]
        + 0.05 * np.minimum(pairs["shared_keywords"] / 6.0, 1.0)
        + 0.17 * pairs["same_institution"]
        + 0.08 * pairs["venue_jaccard"]
        + 0.12 * pairs["title_token_jaccard"]
        + 0.10 * pairs["reference_jaccard"]
        - 0.10 * np.minimum(pairs["year_gap"] / 15.0, 1.0)
    )
    return pairs


def accepted_map(pairs: pd.DataFrame, threshold: float) -> Dict[Tuple[str, int, int], bool]:
    return {
        (str(row.atomic_name), int(row.cluster_a), int(row.cluster_b)): bool(
            row.score >= threshold
        )
        for row in pairs.itertuples()
    }


def choose_threshold(
    train_df: pd.DataFrame, train_pairs: pd.DataFrame, grid: Iterable[float]
) -> tuple[float, list[dict]]:
    history: list[dict] = []
    best = (-1.0, float("inf"), 1.0)
    for threshold in grid:
        predicted, merges = apply_pair_decisions(
            train_df,
            accepted_map(train_pairs, float(threshold)),
            candidate_table=train_pairs,
        )
        macro_f1 = evaluate_dataframe(predicted)["macro"]["f1"]
        history.append(
            {
                "threshold": float(threshold),
                "macro_f1": float(macro_f1),
                "merges": int(merges),
            }
        )
        # Prefer higher F1, then fewer merges, then higher threshold.
        key = (macro_f1, -merges, float(threshold))
        if key > best:
            best = key
    return float(best[2]), history


def run(
    input_csv: str,
    output_dir: str,
    n_splits: int = 5,
    seed: int = 42,
    limit_names: int | None = None,
) -> Path:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = load_cluster_csv(input_csv)
    names = sorted(df["atomic_name"].astype(str).unique())
    if limit_names:
        names = names[:limit_names]
        df = df[df["atomic_name"].isin(names)].copy()
    folds = make_name_folds(names, n_splits=n_splits, seed=seed)
    validate_name_folds(folds, names)
    pairs = add_score(build_candidate_table(df))
    pairs["fold"] = pairs["atomic_name"].map(folds)
    pairs.to_csv(out / "candidate_features.csv", index=False)
    save_json(out / "folds.json", folds)

    grid = np.round(np.linspace(-0.05, 0.8, 35), 4)
    outputs: list[pd.DataFrame] = []
    fold_records: list[dict] = []
    for fold in sorted(set(folds.values())):
        test_names = {name for name, value in folds.items() if value == fold}
        train_df = df[~df["atomic_name"].isin(test_names)].copy()
        test_df = df[df["atomic_name"].isin(test_names)].copy()
        train_pairs = pairs[pairs["fold"] != fold]
        test_pairs = pairs[pairs["fold"] == fold]
        threshold, history = choose_threshold(train_df, train_pairs, grid)
        predicted, merges = apply_pair_decisions(
            test_df, accepted_map(test_pairs, threshold), candidate_table=test_pairs
        )
        outputs.append(predicted)
        fold_records.append(
            {
                "fold": fold,
                "test_names": sorted(test_names),
                "threshold": threshold,
                "candidate_pairs": int(len(test_pairs)),
                "accepted_decisions": int((test_pairs["score"] >= threshold).sum()),
                "effective_merges": int(merges),
                "selection_history": history,
            }
        )

    result = make_cluster_ids_global(pd.concat(outputs, ignore_index=True))
    result_path = out / "clusters.csv"
    result.to_csv(result_path, index=False)
    save_json(out / "fold_results.json", fold_records)
    metrics = evaluate_dataframe(result)
    metrics.pop("per_name")
    save_json(out / "metrics.json", metrics)
    print(f"Threshold baseline: macro F1={metrics['macro']['f1']:.4f}; {result_path}")
    return result_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="W1 cluster CSV")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit-names", type=int)
    args = ap.parse_args()
    run(args.input, args.output_dir, args.folds, args.seed, args.limit_names)


if __name__ == "__main__":
    main()
