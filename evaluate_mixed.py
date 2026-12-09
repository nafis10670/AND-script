#!/usr/bin/env python3
"""
Evaluate clustering performance on mixed dataset with multiple atomic names.
"""

import pandas as pd
import numpy as np
from sklearn.metrics import adjusted_rand_score, adjusted_mutual_info_score, v_measure_score
from collections import defaultdict
from typing import List, Tuple

def pairwise_metrics(y_true: List[int], y_pred: List[int]) -> Tuple[float, float, float]:
    """
    Calculate pairwise precision, recall, and F1 score.
    
    Pairwise approach:
    - True Positive (TP): pair in same true cluster AND same predicted cluster
    - False Positive (FP): pair in different true clusters BUT same predicted cluster
    - False Negative (FN): pair in same true cluster BUT different predicted clusters
    """
    n = len(y_true)
    
    tp = fp = fn = 0
    
    for i in range(n):
        for j in range(i + 1, n):
            same_true = (y_true[i] == y_true[j])
            same_pred = (y_pred[i] == y_pred[j])
            
            if same_true and same_pred:
                tp += 1
            elif not same_true and same_pred:
                fp += 1
            elif same_true and not same_pred:
                fn += 1
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    
    return precision, recall, f1

def evaluate_mixed_clustering(clusters_csv: str, original_csv: str) -> dict:
    """
    Evaluate clustering performance on mixed dataset.
    
    Args:
        clusters_csv: Output from MuseScorer with cluster_id
        original_csv: Original dataset with true author labels
    
    Returns:
        Dictionary with evaluation metrics
    """
    print(f"\n{'='*70}")
    print(f"EVALUATING MIXED DATASET CLUSTERING")
    print(f"{'='*70}")
    
    # Load data
    df_clusters = pd.read_csv(clusters_csv)
    df_original = pd.read_csv(original_csv)
    
    print(f"Clustered records: {len(df_clusters)}")
    print(f"Original records: {len(df_original)}")
    
    # Merge on key fields to align
    df_merged = pd.merge(
        df_original[['atomic_name', 'author', 'title', 'year', 'venue']],
        df_clusters[['atomic_name', 'author', 'title', 'year', 'venue', 'cluster_id']],
        on=['atomic_name', 'author', 'title', 'year', 'venue'],
        how='inner'
    )
    
    print(f"Matched records: {len(df_merged)}")
    
    # Create ground truth labels (map author names to numeric IDs)
    author_to_id = {author: idx for idx, author in enumerate(df_merged['author'].unique())}
    y_true = [author_to_id[author] for author in df_merged['author']]
    y_pred = df_merged['cluster_id'].tolist()
    
    # Calculate metrics
    print(f"\nCalculating metrics...")
    
    # Overall metrics
    precision, recall, f1 = pairwise_metrics(y_true, y_pred)
    ari = adjusted_rand_score(y_true, y_pred)
    ami = adjusted_mutual_info_score(y_true, y_pred)
    v_measure = v_measure_score(y_true, y_pred)
    
    results = {
        "total_records": len(df_merged),
        "true_authors": len(author_to_id),
        "predicted_clusters": df_merged['cluster_id'].nunique(),
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "ari": ari,
        "ami": ami,
        "v_measure": v_measure
    }
    
    # Per atomic name metrics
    atomic_results = {}
    for atomic_name in df_merged['atomic_name'].unique():
        subset = df_merged[df_merged['atomic_name'] == atomic_name]
        
        # Create labels for this subset
        author_to_id_subset = {author: idx for idx, author in enumerate(subset['author'].unique())}
        y_true_subset = [author_to_id_subset[author] for author in subset['author']]
        y_pred_subset = subset['cluster_id'].tolist()
        
        prec_sub, rec_sub, f1_sub = pairwise_metrics(y_true_subset, y_pred_subset)
        ari_sub = adjusted_rand_score(y_true_subset, y_pred_subset)
        
        atomic_results[atomic_name] = {
            "records": len(subset),
            "true_authors": len(author_to_id_subset),
            "predicted_clusters": subset['cluster_id'].nunique(),
            "precision": prec_sub,
            "recall": rec_sub,
            "f1_score": f1_sub,
            "ari": ari_sub
        }
    
    # Print results
    print(f"\n{'='*70}")
    print(f"OVERALL RESULTS")
    print(f"{'='*70}")
    print(f"Records: {results['total_records']}")
    print(f"True authors: {results['true_authors']}")
    print(f"Predicted clusters: {results['predicted_clusters']}")
    print(f"\nPairwise Metrics:")
    print(f"  Precision: {results['precision']:.4f}")
    print(f"  Recall:    {results['recall']:.4f}")
    print(f"  F1 Score:  {results['f1_score']:.4f}")
    print(f"\nClustering Metrics:")
    print(f"  Adjusted Rand Index: {results['ari']:.4f}")
    print(f"  Adjusted Mutual Info: {results['ami']:.4f}")
    print(f"  V-measure: {results['v_measure']:.4f}")
    
    print(f"\n{'='*70}")
    print(f"PER ATOMIC NAME RESULTS")
    print(f"{'='*70}")
    for atomic_name, metrics in atomic_results.items():
        print(f"\n{atomic_name}:")
        print(f"  Records: {metrics['records']}")
        print(f"  True authors: {metrics['true_authors']}")
        print(f"  Predicted clusters: {metrics['predicted_clusters']}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall:    {metrics['recall']:.4f}")
        print(f"  F1 Score:  {metrics['f1_score']:.4f}")
        print(f"  ARI:       {metrics['ari']:.4f}")
    
    # Save results
    results_df = pd.DataFrame([results])
    results_df.to_csv('mixed_evaluation_results.csv', index=False)
    
    atomic_df = pd.DataFrame.from_dict(atomic_results, orient='index')
    atomic_df.index.name = 'atomic_name'
    atomic_df.to_csv('mixed_evaluation_per_name.csv')
    
    print(f"\n{'='*70}")
    print(f"Results saved to:")
    print(f"  - mixed_evaluation_results.csv")
    print(f"  - mixed_evaluation_per_name.csv")
    print(f"{'='*70}")
    
    return results, atomic_results

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Evaluate mixed dataset clustering")
    parser.add_argument("--clusters", default="mixed_musescorer_clusters.csv", 
                       help="Clustered output CSV")
    parser.add_argument("--original", default="mixed_dataset.csv",
                       help="Original dataset CSV")
    
    args = parser.parse_args()
    
    results, atomic_results = evaluate_mixed_clustering(args.clusters, args.original)
