#!/usr/bin/env python3
"""Shared, leakage-safe utilities for the extended WhoIsWho baselines."""

from __future__ import annotations

import ast
import hashlib
import json
import math
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd

from whoiswho_llm_postmerge import (
    UnionFind,
    best_representative,
    pairwise_prf,
    parse_list_cell,
    smart_candidate_pairs,
)

REQUIRED_COLUMNS = {"atomic_name", "author_id", "paper_id", "cluster_id"}


def load_cluster_csv(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    if df.duplicated(["atomic_name", "paper_id"]).any():
        raise ValueError(f"{path} contains duplicate (atomic_name, paper_id) rows")
    return df


def pairwise_metrics(y_true: Sequence[Any], y_pred: Sequence[Any]) -> Dict[str, float]:
    p, r, f1 = pairwise_prf(list(y_true), list(y_pred))
    return {"precision": p, "recall": r, "f1": f1}


def official_pairwise_metrics(
    y_true: Sequence[Any], y_pred: Sequence[Any]
) -> Dict[str, float]:
    """Efficient equivalent of WhoIsWho SNDeval.pairwise_evaluate."""
    true_counts = Counter(y_true)
    pred_counts = Counter(y_pred)
    joint_counts = Counter(zip(y_true, y_pred))
    true_pairs = sum(n * (n - 1) // 2 for n in true_counts.values())
    pred_pairs = sum(n * (n - 1) // 2 for n in pred_counts.values())
    tp = sum(n * (n - 1) // 2 for n in joint_counts.values())
    # Official SNDeval defines all metrics as zero when TP == 0.
    if tp == 0:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    precision = tp / pred_pairs
    recall = tp / true_pairs
    f1 = 2 * precision * recall / (precision + recall)
    return {"precision": precision, "recall": recall, "f1": f1}


def per_name_metrics(df: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for name, gdf in df.groupby("atomic_name", sort=True):
        m = official_pairwise_metrics(
            gdf["author_id"].astype(str).tolist(),
            gdf["cluster_id"].astype(str).tolist(),
        )
        rows.append(
            {
                "atomic_name": name,
                "records": int(len(gdf)),
                "true_authors": int(gdf["author_id"].nunique()),
                "pred_clusters": int(gdf["cluster_id"].nunique()),
                **m,
            }
        )
    return pd.DataFrame(rows)


def evaluate_dataframe(df: pd.DataFrame) -> Dict[str, Any]:
    micro = pairwise_metrics(
        df["author_id"].astype(str).tolist(),
        df["cluster_id"].astype(str).tolist(),
    )
    per_name = per_name_metrics(df)
    macro = {
        key: float(per_name[key].mean()) if len(per_name) else 0.0
        for key in ("precision", "recall", "f1")
    }
    return {
        "records": int(len(df)),
        "names": int(df["atomic_name"].nunique()),
        "true_authors": int(df["author_id"].nunique()),
        "pred_clusters": int(df["cluster_id"].nunique()),
        "micro": micro,
        "macro": macro,
        "per_name": per_name,
    }


def bootstrap_mean_ci(
    values: Sequence[float], seed: int = 42, n_boot: int = 2000
) -> Tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    if len(arr) == 0:
        return 0.0, 0.0
    rng = np.random.default_rng(seed)
    samples = rng.choice(arr, size=(n_boot, len(arr)), replace=True).mean(axis=1)
    low, high = np.quantile(samples, [0.025, 0.975])
    return float(low), float(high)


def paired_bootstrap_difference(
    left: pd.DataFrame,
    right: pd.DataFrame,
    metric: str = "f1",
    seed: int = 42,
    n_boot: int = 5000,
) -> Dict[str, float]:
    merged = left[["atomic_name", metric]].merge(
        right[["atomic_name", metric]], on="atomic_name", suffixes=("_left", "_right")
    )
    diffs = (
        merged[f"{metric}_left"].to_numpy(float)
        - merged[f"{metric}_right"].to_numpy(float)
    )
    if len(diffs):
        rng = np.random.default_rng(seed)
        samples = rng.choice(
            diffs, size=(n_boot, len(diffs)), replace=True
        ).mean(axis=1)
        low, high = (float(v) for v in np.quantile(samples, [0.025, 0.975]))
        probability = float(np.mean(samples > 0))
    else:
        low, high, probability = 0.0, 0.0, 0.0
    return {
        "n_names": int(len(diffs)),
        "mean_difference": float(diffs.mean()) if len(diffs) else 0.0,
        "ci95_low": low,
        "ci95_high": high,
        "bootstrap_probability_left_better": probability,
        "fraction_names_left_better": float(np.mean(diffs > 0)) if len(diffs) else 0.0,
    }


def make_name_folds(
    names: Iterable[str], n_splits: int = 5, seed: int = 42
) -> Dict[str, int]:
    names = sorted(set(str(n) for n in names))
    if not names:
        return {}
    n_splits = max(2, min(n_splits, len(names)))
    keyed = sorted(
        names,
        key=lambda n: hashlib.sha256(f"{seed}:{n}".encode("utf-8")).hexdigest(),
    )
    return {name: i % n_splits for i, name in enumerate(keyed)}


def validate_name_folds(folds: Mapping[str, int], names: Iterable[str]) -> None:
    expected = set(str(n) for n in names)
    actual = set(folds)
    if expected != actual:
        raise ValueError(
            f"Fold/name mismatch: missing={sorted(expected-actual)[:5]}, "
            f"extra={sorted(actual-expected)[:5]}"
        )
    if len(set(folds.values())) < 2:
        raise ValueError("At least two non-empty folds are required")


def candidate_pairs_for_name(
    gdf: pd.DataFrame,
    max_pairs: int = 50,
    require_dual_signal: bool = True,
) -> List[Tuple[int, int, str]]:
    pairs = smart_candidate_pairs(
        gdf,
        min_shared_coauthors=2,
        min_shared_keywords=2,
        require_dual_signal=require_dual_signal,
    )
    return pairs if max_pairs < 0 else pairs[:max_pairs]


def _tokens(series: pd.Series, column: str) -> set[str]:
    out: set[str] = set()
    if column not in series.index:
        return out
    for value in series[column].tolist():
        for token in parse_list_cell(value):
            token = str(token).strip().lower()
            if token:
                out.add(token)
    return out


def _strings(series: pd.Series, column: str) -> set[str]:
    if column not in series.columns:
        return set()
    return {
        str(v).strip().lower()
        for v in series[column].tolist()
        if str(v).strip() and str(v).lower() != "nan"
    }


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def _year_range(gdf: pd.DataFrame) -> Tuple[int | None, int | None]:
    if "year" not in gdf.columns:
        return None, None
    vals = pd.to_numeric(gdf["year"], errors="coerce").dropna().astype(int)
    return (int(vals.min()), int(vals.max())) if len(vals) else (None, None)


def _title_tokens(gdf: pd.DataFrame) -> set[str]:
    if "title" not in gdf.columns:
        return set()
    return {
        token
        for title in gdf["title"].fillna("").astype(str)
        for token in re.findall(r"[a-z0-9]+", title.lower())
        if len(token) > 2
    }


def cluster_pair_features(
    gdf: pd.DataFrame,
    c1: int,
    c2: int,
    embedding_lookup: Mapping[str, np.ndarray] | None = None,
) -> Dict[str, float]:
    a = gdf[gdf["cluster_id"].astype(int) == int(c1)]
    b = gdf[gdf["cluster_id"].astype(int) == int(c2)]
    co_a, co_b = _tokens(a, "coauthors"), _tokens(b, "coauthors")
    kw_a, kw_b = _tokens(a, "keywords"), _tokens(b, "keywords")
    inst_a, inst_b = _strings(a, "institution_norm"), _strings(b, "institution_norm")
    venue_a, venue_b = _strings(a, "venue"), _strings(b, "venue")
    ref_a, ref_b = _tokens(a, "references"), _tokens(b, "references")
    title_a, title_b = _title_tokens(a), _title_tokens(b)
    y1a, y2a = _year_range(a)
    y1b, y2b = _year_range(b)
    year_gap = 0.0
    if y1a is not None and y1b is not None:
        year_gap = float(max(0, max(y1a, y1b) - min(y2a or y1a, y2b or y1b)))
    features: Dict[str, float] = {
        "shared_coauthors": float(len(co_a & co_b)),
        "coauthor_jaccard": jaccard(co_a, co_b),
        "shared_keywords": float(len(kw_a & kw_b)),
        "keyword_jaccard": jaccard(kw_a, kw_b),
        "same_institution": float(bool(inst_a & inst_b)),
        "institution_jaccard": jaccard(inst_a, inst_b),
        "same_venue": float(bool(venue_a & venue_b)),
        "venue_jaccard": jaccard(venue_a, venue_b),
        "title_token_jaccard": jaccard(title_a, title_b),
        "reference_jaccard": jaccard(ref_a, ref_b),
        "year_gap": year_gap,
        "cluster_size_a": float(len(a)),
        "cluster_size_b": float(len(b)),
    }
    if embedding_lookup:
        def centroid(frame: pd.DataFrame) -> np.ndarray | None:
            vals = [
                embedding_lookup[str(pid)]
                for pid in frame["paper_id"]
                if str(pid) in embedding_lookup
            ]
            return np.mean(vals, axis=0) if vals else None

        ea, eb = centroid(a), centroid(b)
        cosine = 0.0
        if ea is not None and eb is not None:
            denom = float(np.linalg.norm(ea) * np.linalg.norm(eb))
            cosine = float(np.dot(ea, eb) / denom) if denom else 0.0
        features["embedding_cosine"] = cosine
    return features


def representative_pair_label(gdf: pd.DataFrame, c1: int, c2: int) -> int:
    a = gdf[gdf["cluster_id"].astype(int) == int(c1)]
    b = gdf[gdf["cluster_id"].astype(int) == int(c2)]
    return int(str(best_representative(a)["author_id"]) == str(best_representative(b)["author_id"]))


def cluster_purity(gdf: pd.DataFrame, cluster_id: int) -> float:
    rows = gdf[gdf["cluster_id"].astype(int) == int(cluster_id)]
    counts = rows["author_id"].astype(str).value_counts()
    return float(counts.iloc[0] / len(rows)) if len(rows) else 0.0


def build_candidate_table(
    df: pd.DataFrame,
    max_pairs: int = 50,
    require_dual_signal: bool = True,
    embedding_lookup: Mapping[str, np.ndarray] | None = None,
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for name, gdf in df.groupby("atomic_name", sort=True):
        for rank, (c1, c2, signal) in enumerate(
            candidate_pairs_for_name(gdf, max_pairs, require_dual_signal)
        ):
            rows.append(
                {
                    "atomic_name": name,
                    "cluster_a": int(c1),
                    "cluster_b": int(c2),
                    "candidate_rank": rank,
                    "signal": signal,
                    "label": representative_pair_label(gdf, c1, c2),
                    "purity_a": cluster_purity(gdf, c1),
                    "purity_b": cluster_purity(gdf, c2),
                    **cluster_pair_features(gdf, c1, c2, embedding_lookup),
                }
            )
    return pd.DataFrame(rows)


def apply_pair_decisions(
    df: pd.DataFrame,
    accepted: Mapping[Tuple[str, int, int], bool],
    candidate_table: pd.DataFrame | None = None,
) -> Tuple[pd.DataFrame, int]:
    out = df.copy()
    new_ids = pd.Series(-1, index=out.index, dtype=int)
    next_id = 0
    merges = 0
    candidate_by_name: Dict[str, List[Tuple[int, int]]] = {}
    if candidate_table is not None and len(candidate_table):
        for name, rows in candidate_table.groupby("atomic_name", sort=False):
            candidate_by_name[str(name)] = [
                (int(row.cluster_a), int(row.cluster_b)) for row in rows.itertuples()
            ]
    for name, gdf in out.groupby("atomic_name", sort=True):
        clusters = sorted(gdf["cluster_id"].astype(int).unique())
        uf = UnionFind(clusters)
        pairs = candidate_by_name.get(str(name))
        if pairs is None:
            pairs = [(c1, c2) for c1, c2, _ in candidate_pairs_for_name(gdf)]
        for c1, c2 in pairs:
            key = (str(name), int(c1), int(c2))
            if accepted.get(key, False) and uf.union(c1, c2):
                merges += 1
        roots: Dict[int, int] = {}
        for cluster in clusters:
            root = uf.find(cluster)
            if root not in roots:
                roots[root] = next_id
                next_id += 1
        for idx, row in gdf.iterrows():
            new_ids.at[idx] = roots[uf.find(int(row["cluster_id"]))]
    out["cluster_id"] = new_ids
    if (out["cluster_id"] < 0).any():
        raise RuntimeError("Failed to assign all output cluster IDs")
    return out, merges


def make_cluster_ids_global(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    keys = list(zip(out["atomic_name"].astype(str), out["cluster_id"].astype(str)))
    out["cluster_id"] = pd.factorize(
        pd.MultiIndex.from_tuples(keys), sort=True
    )[0].astype(int)
    return out


def save_json(path: str | Path, data: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)

