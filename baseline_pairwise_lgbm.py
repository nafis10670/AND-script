#!/usr/bin/env python3
"""Leakage-safe supervised pair judges over the exact R1/P1 candidate pool."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from and_baseline_common import (
    apply_pair_decisions,
    build_candidate_table,
    evaluate_dataframe,
    load_cluster_csv,
    make_cluster_ids_global,
    make_name_folds,
    save_json,
)

FEATURES = [
    "shared_coauthors",
    "coauthor_jaccard",
    "shared_keywords",
    "keyword_jaccard",
    "same_institution",
    "institution_jaccard",
    "same_venue",
    "venue_jaccard",
    "title_token_jaccard",
    "reference_jaccard",
    "year_gap",
    "cluster_size_a",
    "cluster_size_b",
    "embedding_cosine",
]


def load_embedding_cache(cache_dir: str) -> Dict[str, np.ndarray]:
    root = Path(cache_dir)
    ids = json.loads((root / "specter2_paper_ids.json").read_text(encoding="utf-8"))
    matrix = np.load(root / "specter2_embeddings.npy", mmap_mode="r")
    if len(ids) != len(matrix):
        raise ValueError("SPECTER2 cache ID/matrix length mismatch")
    return {str(pid): matrix[i] for i, pid in enumerate(ids)}


def probabilities_to_map(
    pairs: pd.DataFrame, probabilities: Sequence[float], threshold: float
) -> Dict[Tuple[str, int, int], bool]:
    return {
        (str(row.atomic_name), int(row.cluster_a), int(row.cluster_b)): bool(p >= threshold)
        for row, p in zip(pairs.itertuples(), probabilities)
    }


def choose_probability_threshold(
    validation_df: pd.DataFrame,
    validation_pairs: pd.DataFrame,
    probabilities: np.ndarray,
) -> tuple[float, list[dict]]:
    history: list[dict] = []
    for threshold in np.linspace(0.05, 0.95, 19):
        predicted, merges = apply_pair_decisions(
            validation_df,
            probabilities_to_map(validation_pairs, probabilities, float(threshold)),
            candidate_table=validation_pairs,
        )
        f1 = evaluate_dataframe(predicted)["macro"]["f1"]
        history.append(
            {"threshold": float(threshold), "macro_f1": float(f1), "merges": merges}
        )
    selected = max(
        history, key=lambda row: (row["macro_f1"], -row["merges"], row["threshold"])
    )
    return float(selected["threshold"]), history


def classifier_metrics(labels: np.ndarray, probs: np.ndarray) -> dict:
    if len(set(labels.tolist())) < 2:
        return {"roc_auc": None, "average_precision": None}
    return {
        "roc_auc": float(roc_auc_score(labels, probs)),
        "average_precision": float(average_precision_score(labels, probs)),
    }


def fit_models(
    train_pairs: pd.DataFrame, validation_pairs: pd.DataFrame, seed: int
):
    x_train = train_pairs[FEATURES].fillna(0.0).to_numpy(float)
    y_train = train_pairs["label"].to_numpy(int)
    x_val = validation_pairs[FEATURES].fillna(0.0).to_numpy(float)
    y_val = validation_pairs["label"].to_numpy(int)
    if len(set(y_train.tolist())) < 2:
        constant = int(y_train[0]) if len(y_train) else 0
        logistic = DummyClassifier(strategy="constant", constant=constant).fit(
            x_train if len(x_train) else np.zeros((1, len(FEATURES))),
            y_train if len(y_train) else np.array([constant]),
        )
        lgbm = logistic
        return logistic, lgbm

    logistic = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=seed
        ),
    ).fit(x_train, y_train)
    try:
        import lightgbm as lgb
    except ImportError as exc:
        raise SystemExit("Install LightGBM: pip install lightgbm>=4.0") from exc
    lgbm = lgb.LGBMClassifier(
        n_estimators=800,
        learning_rate=0.03,
        num_leaves=31,
        max_depth=-1,
        subsample=0.9,
        colsample_bytree=0.9,
        class_weight="balanced",
        random_state=seed,
        verbosity=-1,
    )
    fit_kwargs = {}
    if len(validation_pairs) and len(set(y_val.tolist())) >= 2:
        fit_kwargs = {
            "eval_set": [(x_val, y_val)],
            "callbacks": [lgb.early_stopping(40, verbose=False)],
        }
    lgbm.fit(x_train, y_train, **fit_kwargs)
    return logistic, lgbm


def positive_probability(model, matrix: np.ndarray) -> np.ndarray:
    probs = model.predict_proba(matrix)
    classes = list(model.classes_)
    if 1 not in classes:
        return np.ones(len(matrix)) if classes and classes[0] == 1 else np.zeros(len(matrix))
    return probs[:, classes.index(1)]


def run(
    input_csv: str,
    output_dir: str,
    embedding_cache: str,
    n_splits: int = 5,
    seed: int = 42,
    limit_names: int | None = None,
) -> tuple[Path, Path]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = load_cluster_csv(input_csv)
    names = sorted(df["atomic_name"].astype(str).unique())
    if limit_names:
        names = names[:limit_names]
        df = df[df["atomic_name"].isin(names)].copy()
    folds = make_name_folds(names, n_splits, seed)
    embeddings = load_embedding_cache(embedding_cache)
    pairs = build_candidate_table(df, embedding_lookup=embeddings)
    pairs["fold"] = pairs["atomic_name"].map(folds)
    pairs.to_csv(out / "candidate_features.csv", index=False)
    save_json(out / "folds.json", folds)

    outputs: Dict[str, list[pd.DataFrame]] = {"logistic": [], "lgbm": []}
    fold_records: list[dict] = []
    unique_folds = sorted(set(folds.values()))
    for test_fold in unique_folds:
        validation_fold = unique_folds[(unique_folds.index(test_fold) + 1) % len(unique_folds)]
        train_pairs = pairs[
            ~pairs["fold"].isin({test_fold, validation_fold})
        ].copy()
        validation_pairs = pairs[pairs["fold"] == validation_fold].copy()
        test_pairs = pairs[pairs["fold"] == test_fold].copy()
        test_names = {name for name, value in folds.items() if value == test_fold}
        validation_names = {
            name for name, value in folds.items() if value == validation_fold
        }
        validation_df = df[df["atomic_name"].isin(validation_names)]
        test_df = df[df["atomic_name"].isin(test_names)]
        logistic, lgbm = fit_models(train_pairs, validation_pairs, seed + test_fold)
        record = {
            "test_fold": test_fold,
            "validation_fold": validation_fold,
            "test_names": sorted(test_names),
            "train_pairs": int(len(train_pairs)),
            "validation_pairs": int(len(validation_pairs)),
            "test_pairs": int(len(test_pairs)),
            "models": {},
        }
        for model_name, model in (("logistic", logistic), ("lgbm", lgbm)):
            x_val = validation_pairs[FEATURES].fillna(0.0).to_numpy(float)
            x_test = test_pairs[FEATURES].fillna(0.0).to_numpy(float)
            val_probs = positive_probability(model, x_val)
            test_probs = positive_probability(model, x_test)
            threshold, history = choose_probability_threshold(
                validation_df, validation_pairs, val_probs
            )
            predicted, merges = apply_pair_decisions(
                test_df,
                probabilities_to_map(test_pairs, test_probs, threshold),
                candidate_table=test_pairs,
            )
            outputs[model_name].append(predicted)
            model_info = {
                "probability_threshold": threshold,
                "effective_merges": int(merges),
                "validation_pair_metrics": classifier_metrics(
                    validation_pairs["label"].to_numpy(int), val_probs
                ),
                "test_pair_metrics": classifier_metrics(
                    test_pairs["label"].to_numpy(int), test_probs
                ),
                "threshold_history": history,
            }
            if model_name == "lgbm" and hasattr(model, "feature_importances_"):
                model_info["feature_importance"] = dict(
                    zip(FEATURES, [float(v) for v in model.feature_importances_])
                )
            record["models"][model_name] = model_info
        fold_records.append(record)

    paths: list[Path] = []
    for model_name, frames in outputs.items():
        model_out = out.parent / f"pairwise_{model_name}"
        model_out.mkdir(parents=True, exist_ok=True)
        result = make_cluster_ids_global(pd.concat(frames, ignore_index=True))
        path = model_out / "clusters.csv"
        result.to_csv(path, index=False)
        metrics = evaluate_dataframe(result)
        metrics.pop("per_name")
        save_json(model_out / "metrics.json", metrics)
        paths.append(path)
        print(f"{model_name}: macro F1={metrics['macro']['f1']:.4f}; {path}")
    save_json(out / "fold_results.json", fold_records)
    return paths[0], paths[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--embedding-cache", required=True)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit-names", type=int)
    args = ap.parse_args()
    run(
        args.input,
        args.output_dir,
        args.embedding_cache,
        args.folds,
        args.seed,
        args.limit_names,
    )


if __name__ == "__main__":
    main()
