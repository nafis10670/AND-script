#!/usr/bin/env python3
"""
Evaluate FAISS + Author Features MuseScorer Performance
"""
import pandas as pd
import numpy as np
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
    
    if n_true_pairs == 0 or n_pred_pairs == 0:
        return 0.0, 0.0, 0.0
    
    intersection_counts = Counter(zip(t_ids, p_ids))
    tp = sum(c * (c - 1) // 2 for c in intersection_counts.values())
    
    precision = tp / n_pred_pairs if n_pred_pairs > 0 else 0.0
    recall = tp / n_true_pairs if n_true_pairs > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    
    return precision, recall, f1

# Load results
print('='*70)
print('PERFORMANCE EVALUATION: FAISS + Author Features')
print('='*70)

# Load the new FAISS-based results
df_faiss = pd.read_csv('y_zhang_improved_faiss_k15.csv')
print(f'\n[1] FAISS + Author Features (K=15):')
print(f'    Records: {len(df_faiss)}')
print(f'    True authors: {df_faiss["author"].nunique()}')
print(f'    Predicted clusters: {df_faiss["cluster_id"].nunique()}')
print(f'    Avg cluster size: {len(df_faiss) / df_faiss["cluster_id"].nunique():.2f}')

y_true = df_faiss['author'].tolist()
y_pred = df_faiss['cluster_id'].tolist()

p, r, f1 = pairwise_prf(y_true, y_pred)
ari = adjusted_rand_score(y_true, y_pred)
ami = adjusted_mutual_info_score(y_true, y_pred)
v = v_measure_score(y_true, y_pred)

print(f'\n    Pairwise Precision: {p:.4f}')
print(f'    Pairwise Recall:    {r:.4f}')
print(f'    Pairwise F1:        {f1:.4f}  <- PRIMARY METRIC')
print(f'    ARI:                {ari:.4f}')
print(f'    AMI:                {ami:.4f}')
print(f'    V-measure:          {v:.4f}')

# Compare with previous version
print(f'\n' + '='*70)
print('COMPARISON WITH PREVIOUS VERSIONS')
print('='*70)

try:
    df_old = pd.read_csv('y_zhang_improved_k15.csv')
    print(f'\n[2] Previous Improved (K=15, no FAISS):')
    print(f'    Predicted clusters: {df_old["cluster_id"].nunique()}')
    
    y_true_old = df_old['author'].tolist()
    y_pred_old = df_old['cluster_id'].tolist()
    
    p_old, r_old, f1_old = pairwise_prf(y_true_old, y_pred_old)
    ari_old = adjusted_rand_score(y_true_old, y_pred_old)
    ami_old = adjusted_mutual_info_score(y_true_old, y_pred_old)
    v_old = v_measure_score(y_true_old, y_pred_old)
    
    print(f'    Pairwise Precision: {p_old:.4f}')
    print(f'    Pairwise Recall:    {r_old:.4f}')
    print(f'    Pairwise F1:        {f1_old:.4f}')
    print(f'    ARI:                {ari_old:.4f}')
    print(f'    AMI:                {ami_old:.4f}')
    print(f'    V-measure:          {v_old:.4f}')
    
    print(f'\n[3] IMPROVEMENT (FAISS vs Previous):')
    print(f'    F1 Score:    {f1_old:.4f} -> {f1:.4f} ({(f1-f1_old)/f1_old*100:+.1f}%)')
    print(f'    Precision:   {p_old:.4f} -> {p:.4f} ({(p-p_old)/p_old*100:+.1f}%)')
    print(f'    Recall:      {r_old:.4f} -> {r:.4f} ({(r-r_old)/r_old*100:+.1f}%)')
    print(f'    ARI:         {ari_old:.4f} -> {ari:.4f} ({(ari-ari_old)/ari_old*100:+.1f}%)')
    
except FileNotFoundError:
    print('\n[Note: Previous version file not found for comparison]')

# Compare with original baseline
try:
    df_baseline = pd.read_csv('y_zhang_baseline_clusters.csv')
    df_baseline_200 = df_baseline.head(200)  # First 200 records
    
    print(f'\n[4] Original Baseline (K=5):')
    print(f'    Predicted clusters: {df_baseline_200["cluster_id"].nunique()}')
    
    y_true_base = df_baseline_200['author'].tolist()
    y_pred_base = df_baseline_200['cluster_id'].tolist()
    
    p_base, r_base, f1_base = pairwise_prf(y_true_base, y_pred_base)
    
    print(f'    Pairwise F1:        {f1_base:.4f}')
    
except FileNotFoundError:
    print('\n[Note: Baseline file not found]')

print(f'\n' + '='*70)
print('SUMMARY')
print('='*70)
print(f'New FAISS + Author Features Model:')
print(f'  - F1 Score: {f1:.4f}')
print(f'  - Precision: {p:.4f} (high = accurate merging)')
print(f'  - Recall: {r:.4f} (moderate = finding ~{r*100:.0f}% of true pairs)')
print(f'  - Clusters: {df_faiss["cluster_id"].nunique()} (vs {df_faiss["author"].nunique()} true authors)')
print(f'  - Singletons: {sum(df_faiss.groupby("cluster_id").size() == 1)} ({sum(df_faiss.groupby("cluster_id").size() == 1)/len(df_faiss)*100:.1f}%)')
print(f'\nKey Insights:')
if p > 0.9:
    print(f'  + Excellent precision: When it merges, it is almost always correct')
if r < 0.5:
    print(f'  - Low recall: Missing many true author connections (too conservative)')
    print(f'    Reason: LLM being cautious when evidence is weak')
print('='*70)


