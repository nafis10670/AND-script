#!/usr/bin/env python3
"""Evaluate the improved MuseScorer on the small 200-record dataset."""

import pandas as pd
from sklearn.metrics import adjusted_rand_score, adjusted_mutual_info_score, v_measure_score
from collections import Counter

def pairwise_prf(y_true, y_pred):
    """Calculate pairwise Precision, Recall, F1"""
    n = len(y_true)
    if n <= 1:
        return 1.0, 1.0, 1.0
    
    def to_ids(labels):
        uniques = list(set(labels))
        mapping = {u: i for i, u in enumerate(uniques)}
        return [mapping[l] for l in labels]
    
    t_ids = to_ids(y_true)
    p_ids = to_ids(y_pred)
    
    def count_pairs(labels):
        counts = Counter(labels)
        return sum(c * (c - 1) // 2 for c in counts.values())
    
    n_true_pairs = count_pairs(t_ids)
    n_pred_pairs = count_pairs(p_ids)
    
    intersection_counts = Counter(zip(t_ids, p_ids))
    tp = sum(c * (c - 1) // 2 for c in intersection_counts.values())
    
    precision = tp / n_pred_pairs if n_pred_pairs > 0 else 0.0
    recall = tp / n_true_pairs if n_true_pairs > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    
    return precision, recall, f1


print("="*70)
print("EVALUATION: Improved MuseScorer (K=15, Enhanced Features)")
print("="*70)

# Load improved results
df_improved = pd.read_csv('y_zhang_improved_k15.csv')
print(f"\nImproved MuseScorer (K=15):")
print(f"  Records: {len(df_improved)}")
print(f"  True authors: {df_improved['author'].nunique()}")
print(f"  Predicted clusters: {df_improved['cluster_id'].nunique()}")
print(f"  Avg cluster size: {len(df_improved) / df_improved['cluster_id'].nunique():.2f}")

y_true_imp = df_improved['author'].tolist()
y_pred_imp = df_improved['cluster_id'].tolist()

prec_imp, rec_imp, f1_imp = pairwise_prf(y_true_imp, y_pred_imp)
ari_imp = adjusted_rand_score(y_true_imp, y_pred_imp)
ami_imp = adjusted_mutual_info_score(y_true_imp, y_pred_imp)
v_imp = v_measure_score(y_true_imp, y_pred_imp)

print(f"\n  Pairwise Precision: {prec_imp:.4f}")
print(f"  Pairwise Recall:    {rec_imp:.4f}")
print(f"  Pairwise F1:        {f1_imp:.4f}  <- PRIMARY METRIC")
print(f"  ARI:                {ari_imp:.4f}")
print(f"  AMI:                {ami_imp:.4f}")
print(f"  V-measure:          {v_imp:.4f}")

# Now run original MuseScorer on same 200 records for comparison
print("\n" + "="*70)
print("Running Original MuseScorer (K=5) on same 200 records for comparison...")
print("="*70)

import subprocess
import time

start = time.time()
result = subprocess.run([
    'python', 'muse_scorer_disambiguation.py',
    '--csv', 'y_zhang_small_200.csv',
    '--name', 'Y Zhang',
    '--out', 'y_zhang_original_k5_200.csv',
    '--llm_model', 'mistral',
    '--prompt_method', 'baseline',
    '--comparison_k', '5'
], capture_output=True, text=True)
elapsed = time.time() - start

if result.returncode == 0:
    print(f"Original MuseScorer completed in {elapsed:.1f} seconds")
    
    df_original = pd.read_csv('y_zhang_original_k5_200.csv')
    print(f"\nOriginal MuseScorer (K=5):")
    print(f"  Records: {len(df_original)}")
    print(f"  True authors: {df_original['author'].nunique()}")
    print(f"  Predicted clusters: {df_original['cluster_id'].nunique()}")
    print(f"  Avg cluster size: {len(df_original) / df_original['cluster_id'].nunique():.2f}")
    
    y_true_orig = df_original['author'].tolist()
    y_pred_orig = df_original['cluster_id'].tolist()
    
    prec_orig, rec_orig, f1_orig = pairwise_prf(y_true_orig, y_pred_orig)
    ari_orig = adjusted_rand_score(y_true_orig, y_pred_orig)
    ami_orig = adjusted_mutual_info_score(y_true_orig, y_pred_orig)
    v_orig = v_measure_score(y_true_orig, y_pred_orig)
    
    print(f"\n  Pairwise Precision: {prec_orig:.4f}")
    print(f"  Pairwise Recall:    {rec_orig:.4f}")
    print(f"  Pairwise F1:        {f1_orig:.4f}  <- PRIMARY METRIC")
    print(f"  ARI:                {ari_orig:.4f}")
    print(f"  AMI:                {ami_orig:.4f}")
    print(f"  V-measure:          {v_orig:.4f}")
    
    # Comparison
    print("\n" + "="*70)
    print("COMPARISON: Improved (K=15) vs Original (K=5)")
    print("="*70)
    
    print(f"\n{'Metric':<25} {'Original K=5':>15} {'Improved K=15':>15} {'Change':>15}")
    print("-"*70)
    print(f"{'Clusters':<25} {df_original['cluster_id'].nunique():>15} {df_improved['cluster_id'].nunique():>15} {df_improved['cluster_id'].nunique() - df_original['cluster_id'].nunique():>15}")
    print(f"{'Avg Cluster Size':<25} {len(df_original) / df_original['cluster_id'].nunique():>15.2f} {len(df_improved) / df_improved['cluster_id'].nunique():>15.2f} {(len(df_improved) / df_improved['cluster_id'].nunique()) - (len(df_original) / df_original['cluster_id'].nunique()):>15.2f}")
    print(f"{'Precision':<25} {prec_orig:>15.4f} {prec_imp:>15.4f} {prec_imp - prec_orig:>15.4f}")
    print(f"{'Recall':<25} {rec_orig:>15.4f} {rec_imp:>15.4f} {rec_imp - rec_orig:>15.4f}")
    print(f"{'F1 Score':<25} {f1_orig:>15.4f} {f1_imp:>15.4f} {f1_imp - f1_orig:>15.4f}")
    print(f"{'ARI':<25} {ari_orig:>15.4f} {ari_imp:>15.4f} {ari_imp - ari_orig:>15.4f}")
    print(f"{'AMI':<25} {ami_orig:>15.4f} {ami_imp:>15.4f} {ami_imp - ami_orig:>15.4f}")
    print(f"{'V-measure':<25} {v_orig:>15.4f} {v_imp:>15.4f} {v_imp - v_orig:>15.4f}")
    
    print("\n" + "="*70)
    print("SUMMARY:")
    print("="*70)
    
    if f1_imp > f1_orig:
        improvement = ((f1_imp - f1_orig) / f1_orig) * 100 if f1_orig > 0 else float('inf')
        print(f"[SUCCESS] Improved MuseScorer achieved {improvement:.1f}% better F1 score!")
        print(f"  F1: {f1_orig:.4f} -> {f1_imp:.4f} (+{f1_imp - f1_orig:.4f})")
    else:
        print(f"[INFO] Original MuseScorer performed better on this dataset")
        print(f"  F1: {f1_orig:.4f} vs {f1_imp:.4f}")
    
    print(f"\nKey improvements:")
    print(f"  - Higher K value: 5 -> 15 (3x more neighbors)")
    print(f"  - Enhanced features: Added pubtype and conference codes")
    print(f"  - Better prompts: More detailed LLM instructions")
else:
    print(f"Error running original MuseScorer: {result.stderr}")

print("\n" + "="*70)


