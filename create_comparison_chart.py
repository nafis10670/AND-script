#!/usr/bin/env python3
"""Create visualization comparing MuseScorer and Replica clustering results."""

import matplotlib.pyplot as plt
import numpy as np

# Data from evaluation
methods = ['MuseScorer\n(53,731 records)', 'Replica\n(500 records)']
precision = [0.0267, 0.0177]
recall = [0.0050, 0.6776]
f1 = [0.0084, 0.0345]
time_taken = [16.77, 1.14]  # hours
colors = ['#3498db', '#e74c3c']

# Create figure with subplots
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Author Disambiguation: MuseScorer vs Replica\nClustering Quality Evaluation', 
             fontsize=16, fontweight='bold', y=0.995)

# Plot 1: Precision, Recall, F1 comparison (grouped bar)
ax = axes[0, 0]
x = np.arange(len(methods))
width = 0.25

bars1 = ax.bar(x - width, precision, width, label='Precision', color='#2ecc71', alpha=0.8, edgecolor='black')
bars2 = ax.bar(x, recall, width, label='Recall', color='#e67e22', alpha=0.8, edgecolor='black')
bars3 = ax.bar(x + width, f1, width, label='F1 Score', color='#9b59b6', alpha=0.8, edgecolor='black')

ax.set_ylabel('Score', fontsize=12, fontweight='bold')
ax.set_title('Clustering Quality Metrics', fontsize=13, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(methods, fontsize=10)
ax.legend(fontsize=10, loc='upper left')
ax.grid(axis='y', alpha=0.3, linestyle='--')
ax.set_ylim(0, max(recall) * 1.1)

# Add value labels on bars
for bars in [bars1, bars2, bars3]:
    for bar in bars:
        height = bar.get_height()
        if height > 0.05:
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.4f}', ha='center', va='bottom', fontsize=8, fontweight='bold')

# Plot 2: F1 Score comparison (horizontal bar)
ax = axes[0, 1]
bars = ax.barh(methods, f1, color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)
ax.set_xlabel('F1 Score', fontsize=12, fontweight='bold')
ax.set_title('F1 Score Comparison', fontsize=13, fontweight='bold')
ax.set_xlim(0, max(f1) * 1.3)

for i, (v, bar) in enumerate(zip(f1, bars)):
    ax.text(v + 0.0015, i, f'{v:.4f}', va='center', fontsize=11, fontweight='bold')
    
    # Add percentage improvement
    if i == 1:  # Replica
        improvement = ((f1[1] - f1[0]) / f1[0]) * 100
        ax.text(v / 2, i - 0.15, f'+{improvement:.0f}%', va='center', 
               fontsize=9, style='italic', color='darkgreen')

ax.grid(axis='x', alpha=0.3, linestyle='--')

# Plot 3: Processing time comparison
ax = axes[1, 0]
bars = ax.barh(methods, time_taken, color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)
ax.set_xlabel('Time (hours)', fontsize=12, fontweight='bold')
ax.set_title('Processing Time', fontsize=13, fontweight='bold')

for i, (v, bar) in enumerate(zip(time_taken, bars)):
    ax.text(v + 0.3, i, f'{v:.2f}h', va='center', fontsize=11, fontweight='bold')

ax.grid(axis='x', alpha=0.3, linestyle='--')

# Plot 4: Radar/Spider chart for overall comparison
ax = axes[1, 1]

# Normalize metrics for radar chart
categories = ['Precision', 'Recall', 'F1', 'Speed']
muse_scores = [
    precision[0] / max(precision),  # Normalized precision
    recall[0] / max(recall),        # Normalized recall
    f1[0] / max(f1),                # Normalized F1
    1.0 / time_taken[0] * 10        # Normalized speed (inverse of time)
]
replica_scores = [
    precision[1] / max(precision),
    recall[1] / max(recall),
    f1[1] / max(f1),
    1.0 / time_taken[1] * 10
]

x = np.arange(len(categories))
width = 0.35

bars1 = ax.bar(x - width/2, muse_scores, width, label='MuseScorer', 
               color='#3498db', alpha=0.8, edgecolor='black')
bars2 = ax.bar(x + width/2, replica_scores, width, label='Replica', 
               color='#e74c3c', alpha=0.8, edgecolor='black')

ax.set_ylabel('Normalized Score', fontsize=12, fontweight='bold')
ax.set_title('Performance Profile (Normalized)', fontsize=13, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(categories, fontsize=10)
ax.legend(fontsize=10, loc='upper left')
ax.grid(axis='y', alpha=0.3, linestyle='--')
ax.set_ylim(0, 1.2)

# Add value labels
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        if height > 0.05:
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.2f}', ha='center', va='bottom', fontsize=8)

plt.tight_layout()
plt.savefig('clustering_evaluation_comparison.png', dpi=300, bbox_inches='tight')
print('[SUCCESS] Visualization saved: clustering_evaluation_comparison.png')
print(f'  Size: {14}x{10} inches at 300 DPI')

