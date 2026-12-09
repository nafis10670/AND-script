#!/usr/bin/env python3
"""SPECTER2 paper embeddings followed by per-name agglomerative clustering."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Sequence

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist

from and_baseline_common import (
    evaluate_dataframe,
    load_cluster_csv,
    make_cluster_ids_global,
    make_name_folds,
    save_json,
)
from whoiswho_llm_postmerge import parse_list_cell

BASE_MODEL = "allenai/specter2_base"
ADAPTER_MODEL = "allenai/specter2"


def paper_text(row: pd.Series, sep: str = " [SEP] ") -> str:
    title = str(row.get("title") or "").strip()
    abstract = str(row.get("abstract") or "").strip()
    if abstract and abstract.lower() != "nan":
        extra = abstract
    else:
        extra = " ".join(str(v) for v in parse_list_cell(row.get("keywords")))
    return (title + sep + extra).strip()


def encode_specter2(
    df: pd.DataFrame,
    cache_dir: Path,
    batch_size: int = 16,
    device: str | None = None,
) -> Dict[str, np.ndarray]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    matrix_path = cache_dir / "specter2_embeddings.npy"
    ids_path = cache_dir / "specter2_paper_ids.json"
    metadata_path = cache_dir / "specter2_metadata.json"
    expected_ids = df["paper_id"].astype(str).tolist()
    if matrix_path.is_file() and ids_path.is_file():
        ids = json.loads(ids_path.read_text(encoding="utf-8"))
        matrix = np.load(matrix_path, mmap_mode="r")
        if ids == expected_ids and len(matrix) == len(ids):
            return {pid: matrix[i] for i, pid in enumerate(ids)}

    try:
        import torch
        from adapters import AutoAdapterModel
        from huggingface_hub import snapshot_download
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise SystemExit(
            "SPECTER2 requires: pip install transformers adapters torch"
        ) from exc

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoAdapterModel.from_pretrained(BASE_MODEL)
    adapter_dir = cache_dir / "specter2_adapter"
    if not (adapter_dir / "adapter_config.json").is_file():
        # A real local_dir avoids Windows symlink privileges required by the
        # default Hugging Face snapshot cache.
        snapshot_download(ADAPTER_MODEL, local_dir=adapter_dir)
    adapter_name = model.load_adapter(
        str(adapter_dir), load_as="proximity", set_active=True
    )
    model.set_active_adapters(adapter_name or "proximity")
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()
    texts = [paper_text(row, tokenizer.sep_token or " [SEP] ") for _, row in df.iterrows()]
    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch = tokenizer(
                texts[start : start + batch_size],
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
                return_token_type_ids=False,
            )
            batch = {key: value.to(device) for key, value in batch.items()}
            output = model(**batch)
            emb = output.last_hidden_state[:, 0, :].detach().cpu().numpy()
            emb /= np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
            chunks.append(emb.astype(np.float32))
    matrix = np.concatenate(chunks) if chunks else np.empty((0, 768), np.float32)
    np.save(matrix_path, matrix)
    ids_path.write_text(json.dumps(expected_ids), encoding="utf-8")
    save_json(
        metadata_path,
        {
            "base_model": BASE_MODEL,
            "adapter": ADAPTER_MODEL,
            "device": device,
            "batch_size": batch_size,
            "records": len(expected_ids),
        },
    )
    return {pid: matrix[i] for i, pid in enumerate(expected_ids)}


def name_linkages(
    df: pd.DataFrame,
    embeddings: Dict[str, np.ndarray],
    max_name_size: int = 5000,
) -> Dict[str, np.ndarray | None]:
    result: Dict[str, np.ndarray | None] = {}
    for name, gdf in df.groupby("atomic_name", sort=True):
        if len(gdf) == 1:
            result[str(name)] = None
            continue
        if len(gdf) > max_name_size:
            raise RuntimeError(
                f"{name} has {len(gdf)} papers; HAC would require excessive O(n^2) memory. "
                "Raise --max-name-size only on a machine with sufficient RAM."
            )
        matrix = np.vstack([embeddings[str(pid)] for pid in gdf["paper_id"]])
        distances = pdist(matrix, metric="cosine")
        result[str(name)] = linkage(distances, method="average")
    return result


def labels_for_threshold(
    df: pd.DataFrame, trees: Dict[str, np.ndarray | None], threshold: float
) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    for name, gdf in df.groupby("atomic_name", sort=True):
        part = gdf.copy()
        tree = trees[str(name)]
        if tree is None:
            part["cluster_id"] = 0
        else:
            part["cluster_id"] = fcluster(tree, t=threshold, criterion="distance") - 1
        parts.append(part)
    return make_cluster_ids_global(pd.concat(parts, ignore_index=True))


def run(
    input_csv: str,
    output_dir: str,
    cache_dir: str,
    n_splits: int = 5,
    seed: int = 42,
    limit_names: int | None = None,
    batch_size: int = 16,
    device: str | None = None,
    max_name_size: int = 5000,
) -> Path:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = load_cluster_csv(input_csv)
    names = sorted(df["atomic_name"].astype(str).unique())
    if limit_names:
        names = names[:limit_names]
        df = df[df["atomic_name"].isin(names)].copy()
    folds = make_name_folds(names, n_splits, seed)
    save_json(out / "folds.json", folds)
    embeddings = encode_specter2(df, Path(cache_dir), batch_size, device)
    trees = name_linkages(df, embeddings, max_name_size)

    thresholds = np.round(np.linspace(0.05, 0.95, 19), 4)
    predictions = {
        float(t): labels_for_threshold(df, trees, float(t)) for t in thresholds
    }
    fold_records: list[dict] = []
    heldout: list[pd.DataFrame] = []
    for fold in sorted(set(folds.values())):
        test_names = {name for name, value in folds.items() if value == fold}
        train_names = set(names) - test_names
        history: list[dict] = []
        for threshold, pred in predictions.items():
            train_pred = pred[pred["atomic_name"].isin(train_names)]
            f1 = evaluate_dataframe(train_pred)["macro"]["f1"]
            history.append({"threshold": threshold, "macro_f1": f1})
        selected = max(history, key=lambda row: (row["macro_f1"], -row["threshold"]))[
            "threshold"
        ]
        heldout.append(
            predictions[selected][
                predictions[selected]["atomic_name"].isin(test_names)
            ].copy()
        )
        fold_records.append(
            {
                "fold": fold,
                "test_names": sorted(test_names),
                "threshold": selected,
                "selection_history": history,
            }
        )

    result = make_cluster_ids_global(pd.concat(heldout, ignore_index=True))
    path = out / "clusters.csv"
    result.to_csv(path, index=False)
    save_json(out / "fold_results.json", fold_records)
    metrics = evaluate_dataframe(result)
    metrics.pop("per_name")
    save_json(out / "metrics.json", metrics)
    print(f"SPECTER2+HAC: macro F1={metrics['macro']['f1']:.4f}; {path}")
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Any full-schema Wu CSV")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit-names", type=int)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--device")
    ap.add_argument("--max-name-size", type=int, default=5000)
    args = ap.parse_args()
    run(
        args.input,
        args.output_dir,
        args.cache_dir,
        args.folds,
        args.seed,
        args.limit_names,
        args.batch_size,
        args.device,
        args.max_name_size,
    )


if __name__ == "__main__":
    main()
