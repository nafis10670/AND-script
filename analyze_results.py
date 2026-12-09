#!/usr/bin/env python3
"""Analyze Wu et al. replication output to understand quality."""
import pandas as pd

df = pd.read_csv("wu_real_output.csv")

author_counts = df.groupby("author").size()
cluster_counts = df.groupby("cluster_id").size()

print("=" * 60)
print("TRUE AUTHOR DISTRIBUTION")
print("=" * 60)
print(f"Total records      : {len(df):,}")
print(f"True unique authors: {df['author'].nunique():,}")
print(f"Avg papers/author  : {len(df)/df['author'].nunique():.1f}")
print()
print("True author sizes:")
print(f"  Singletons (1)   : {(author_counts == 1).sum():,}")
print(f"  Small      (2-3) : {((author_counts >= 2) & (author_counts <= 3)).sum():,}")
print(f"  Medium     (4-10): {((author_counts >= 4) & (author_counts <= 10)).sum():,}")
print(f"  Large      (>10) : {(author_counts > 10).sum():,}")
print(f"  Very large (>100): {(author_counts > 100).sum():,}")

print()
print("=" * 60)
print("CLUSTER SIZE vs TRUE AUTHOR SIZE")
print("=" * 60)
print(f"Predicted clusters : {df['cluster_id'].nunique():,}")
print(f"True authors       : {df['author'].nunique():,}")
print(f"Ratio (pred/true)  : {df['cluster_id'].nunique() / df['author'].nunique():.1f}x over-splitting")

print()
print("=" * 60)
print("PER-NAME ANALYSIS")
print("=" * 60)
for name in sorted(df["atomic_name"].unique()):
    sub = df[df["atomic_name"] == name]
    n_true = sub["author"].nunique()
    n_pred = sub["cluster_id"].nunique()
    n_rows = len(sub)
    singletons = (sub.groupby("cluster_id").size() == 1).sum()
    print(f"  {name:<12} rows={n_rows:>7,}  true={n_true:>5,}  pred={n_pred:>6,}  "
          f"singletons={singletons:>6,}  ratio={n_pred/n_true:.1f}x")

print()
print("=" * 60)
print("WHY F1 IS LOW")
print("=" * 60)
true_pairs = sum(c * (c-1) // 2 for c in author_counts)
pred_pairs = sum(c * (c-1) // 2 for c in cluster_counts)
print(f"True pairs (same author)   : {true_pairs:,}")
print(f"Predicted pairs (same clust): {pred_pairs:,}")
print(f"Expected F1 upper bound if all pred clusters = true singletons: ~0 (massive under-merging)")
print()
print("The most ambiguous DBLP names (30 selected) have ~51k true authors")
print("spread across 30 name groups (~1700 distinct persons per name).")
print("Each true author averages", round(len(df)/df["author"].nunique(), 1), "papers.")
print("Papers by the SAME author in DIFFERENT research areas or time")
print("periods may share no co-authors or references, making them")
print("impossible to connect without additional signals (email, ORCID).")
