#!/usr/bin/env python3
"""Fast pairwise P/R/F1 evaluation — avoids slow sklearn ARI/AMI for large datasets."""
import sys
import pandas as pd
from collections import Counter


def pairwise_prf(y_true, y_pred):
    def to_ids(labels):
        mapping = {u: i for i, u in enumerate(set(labels))}
        return [mapping[l] for l in labels]
    t_ids = to_ids(y_true)
    p_ids = to_ids(y_pred)
    def count_pairs(labels):
        return sum(c * (c - 1) // 2 for c in Counter(labels).values())
    n_true_pairs = count_pairs(t_ids)
    n_pred_pairs = count_pairs(p_ids)
    tp = sum(c * (c - 1) // 2 for c in Counter(zip(t_ids, p_ids)).values())
    prec = tp / n_pred_pairs if n_pred_pairs else (1.0 if n_true_pairs == 0 else 0.0)
    rec  = tp / n_true_pairs if n_true_pairs else (1.0 if n_pred_pairs == 0 else 0.0)
    f1   = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return prec, rec, f1


def main():
    csv_path = sys.argv[1] if len(sys.argv) > 1 else "wu_test_output.csv"
    label    = sys.argv[2] if len(sys.argv) > 2 else csv_path

    df = pd.read_csv(csv_path)
    y_true = df["author"].fillna("").astype(str).tolist()
    y_pred = df["cluster_id"].fillna(-1).astype(int).tolist()

    prec, rec, f1 = pairwise_prf(y_true, y_pred)

    n_true    = df["author"].nunique()
    n_pred    = df["cluster_id"].nunique()
    sizes     = df.groupby("cluster_id").size()

    print()
    print("=" * 60)
    print(f"EVALUATION: {label}")
    print("=" * 60)
    print(f"Records              : {len(df):,}")
    print(f"True authors         : {n_true:,}")
    print(f"Predicted clusters   : {n_pred:,}")
    print(f"Avg cluster size     : {len(df)/n_pred:.2f}")
    print()
    print(f"Pairwise Precision   : {prec:.4f}")
    print(f"Pairwise Recall      : {rec:.4f}")
    print(f"Pairwise F1          : {f1:.4f}")
    print()
    print("Cluster size distribution:")
    print(f"  Singletons  (1)    : {(sizes == 1).sum():,}")
    print(f"  Small       (2-3)  : {((sizes >= 2) & (sizes <= 3)).sum():,}")
    print(f"  Medium      (4-10) : {((sizes >= 4) & (sizes <= 10)).sum():,}")
    print(f"  Large       (>10)  : {(sizes > 10).sum():,}")


if __name__ == "__main__":
    main()
