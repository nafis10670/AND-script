#!/usr/bin/env python3
"""
Evaluation script to calculate clustering quality metrics (F1, ARI, AMI, V-measure)
for author disambiguation results.
"""

import pandas as pd
from sklearn.metrics import adjusted_rand_score, adjusted_mutual_info_score, v_measure_score
from collections import Counter
import sys


def pairwise_prf(y_true, y_pred):
    """
    Calculate pairwise Precision, Recall, F1 for clustering.
    Efficiently computes using cluster counts instead of enumerating all pairs.
    """
    n = len(y_true)
    if n <= 1:
        return 1.0, 1.0, 1.0
    
    # Convert labels to integer IDs
    def to_ids(labels):
        uniques = list(set(labels))
        mapping = {u: i for i, u in enumerate(uniques)}
        return [mapping[l] for l in labels]
    
    t_ids = to_ids(y_true)
    p_ids = to_ids(y_pred)
    
    # Count pairs in each clustering
    def count_pairs(labels):
        counts = Counter(labels)
        return sum(c * (c - 1) // 2 for c in counts.values())
    
    n_true_pairs = count_pairs(t_ids)
    n_pred_pairs = count_pairs(p_ids)
    
    # Count True Positives (pairs in same cluster in both true and predicted)
    intersection_counts = Counter(zip(t_ids, p_ids))
    tp = sum(c * (c - 1) // 2 for c in intersection_counts.values())
    
    precision = tp / n_pred_pairs if n_pred_pairs > 0 else (1.0 if n_true_pairs == 0 else 0.0)
    recall = tp / n_true_pairs if n_true_pairs > 0 else (1.0 if n_pred_pairs == 0 else 0.0)
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    
    return precision, recall, f1


def evaluate_clustering(csv_path, method_name):
    """Evaluate clustering quality for a given output CSV"""
    print(f"\n{'='*70}")
    print(f"Evaluating: {method_name}")
    print(f"File: {csv_path}")
    print(f"{'='*70}")
    
    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        print(f"ERROR: Could not read {csv_path}: {e}")
        return None
    
    # Check required columns
    if "author" not in df.columns or "cluster_id" not in df.columns:
        print(f"ERROR: Missing required columns (author, cluster_id)")
        return None
    
    # Extract ground truth and predictions
    y_true = df["author"].fillna("").astype(str).tolist()
    y_pred = df["cluster_id"].fillna(-1).astype(int).tolist()
    
    n_records = len(y_true)
    n_true_authors = len(set(y_true))
    n_pred_clusters = len(set(y_pred))
    
    # Calculate metrics
    prec, rec, f1 = pairwise_prf(y_true, y_pred)
    ari = adjusted_rand_score(y_true, y_pred)
    ami = adjusted_mutual_info_score(y_true, y_pred)
    v = v_measure_score(y_true, y_pred)
    
    # Display results
    print(f"\nDataset Statistics:")
    print(f"  Records:                {n_records:,}")
    print(f"  True authors:           {n_true_authors:,}")
    print(f"  Predicted clusters:     {n_pred_clusters:,}")
    print(f"  Avg cluster size:       {n_records / n_pred_clusters:.2f}")
    
    print(f"\nClustering Quality Metrics:")
    print(f"  Pairwise Precision:     {prec:.4f}")
    print(f"  Pairwise Recall:        {rec:.4f}")
    print(f"  Pairwise F1:            {f1:.4f}  <- Primary quality metric")
    print(f"  Adjusted Rand Index:    {ari:.4f}")
    print(f"  Adjusted Mutual Info:   {ami:.4f}")
    print(f"  V-measure:              {v:.4f}")
    
    return {
        "method": method_name,
        "file": csv_path,
        "n_records": n_records,
        "n_true_authors": n_true_authors,
        "n_pred_clusters": n_pred_clusters,
        "avg_cluster_size": n_records / n_pred_clusters,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "ari": ari,
        "ami": ami,
        "v_measure": v
    }


def compare_methods(results):
    """Display side-by-side comparison of methods"""
    if len(results) < 2:
        return
    
    print(f"\n{'='*70}")
    print(f"COMPARISON SUMMARY")
    print(f"{'='*70}")
    
    # Find common ground: subset comparison if needed
    muse = results[0]
    replica = results[1]
    
    print(f"\nNote: MuseScorer evaluated on full dataset ({muse['n_records']:,} records)")
    print(f"      Replica evaluated on subset ({replica['n_records']:,} records)")
    print(f"      Direct comparison limited - different dataset sizes")
    
    print(f"\n{'Metric':<25} {'MuseScorer':>15} {'Replica':>15} {'Winner':>15}")
    print(f"{'-'*70}")
    
    metrics = [
        ("Records", "n_records", False),
        ("Predicted Clusters", "n_pred_clusters", False),
        ("Avg Cluster Size", "avg_cluster_size", False),
        ("Pairwise Precision", "precision", True),
        ("Pairwise Recall", "recall", True),
        ("Pairwise F1", "f1", True),
        ("ARI", "ari", True),
        ("AMI", "ami", True),
        ("V-measure", "v_measure", True),
    ]
    
    for label, key, is_metric in metrics:
        val_muse = muse.get(key, 0)
        val_replica = replica.get(key, 0)
        
        if isinstance(val_muse, float) and is_metric:
            winner = "MuseScorer" if val_muse > val_replica else "Replica" if val_replica > val_muse else "Tie"
            print(f"{label:<25} {val_muse:>15.4f} {val_replica:>15.4f} {winner:>15}")
        elif isinstance(val_muse, float):
            print(f"{label:<25} {val_muse:>15.2f} {val_replica:>15.2f} {'-':>15}")
        else:
            print(f"{label:<25} {val_muse:>15,} {val_replica:>15,} {'-':>15}")
    
    print(f"\n{'='*70}")
    print(f"KEY FINDINGS:")
    print(f"{'='*70}")
    
    if muse['f1'] > replica['f1']:
        diff = muse['f1'] - replica['f1']
        print(f"  MuseScorer has HIGHER F1 score: {muse['f1']:.4f} vs {replica['f1']:.4f} (+{diff:.4f})")
    elif replica['f1'] > muse['f1']:
        diff = replica['f1'] - muse['f1']
        print(f"  Replica has HIGHER F1 score: {replica['f1']:.4f} vs {muse['f1']:.4f} (+{diff:.4f})")
    else:
        print(f"  Both methods have EQUAL F1 scores: {muse['f1']:.4f}")
    
    print(f"\n  Precision vs Recall trade-off:")
    print(f"    MuseScorer: P={muse['precision']:.4f}, R={muse['recall']:.4f}")
    print(f"    Replica:    P={replica['precision']:.4f}, R={replica['recall']:.4f}")
    
    if muse['precision'] > replica['precision'] and muse['recall'] < replica['recall']:
        print(f"    -> MuseScorer prefers precision (fewer false positives)")
    elif replica['precision'] > muse['precision'] and replica['recall'] < muse['recall']:
        print(f"    -> Replica prefers precision (fewer false positives)")
    elif muse['recall'] > replica['recall'] and muse['precision'] < replica['precision']:
        print(f"    -> MuseScorer prefers recall (fewer false negatives)")
    elif replica['recall'] > muse['recall'] and replica['precision'] < muse['precision']:
        print(f"    -> Replica prefers recall (fewer false negatives)")
    
    print()


def main():
    print("="*70)
    print("AUTHOR DISAMBIGUATION - CLUSTERING QUALITY EVALUATION")
    print("="*70)
    
    # Evaluate both methods
    results = []
    
    # MuseScorer Baseline (full dataset)
    muse_result = evaluate_clustering(
        "y_zhang_baseline_clusters.csv",
        "MuseScorer Baseline (Full Dataset: 57,097 records)"
    )
    if muse_result:
        results.append(muse_result)
    
    # Replica (500 records subset)
    replica_result = evaluate_clustering(
        "replica_y_zhang_500_records.csv",
        "Replica with Ollama LLM (Subset: 500 records)"
    )
    if replica_result:
        results.append(replica_result)
    
    # Compare methods
    if len(results) >= 2:
        compare_methods(results)
    
    print("\n" + "="*70)
    print("Evaluation complete!")
    print("="*70)


if __name__ == "__main__":
    main()


