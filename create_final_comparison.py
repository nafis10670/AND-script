#!/usr/bin/env python3
"""
Create comprehensive comparison of all MuseScorer versions
"""
import matplotlib.pyplot as plt
import numpy as np

# Data from evaluation results
versions = ['Baseline\n(K=5)', 'Improved\n(K=15)', 'FAISS+Features\n(K=15)']
f1_scores = [0.1785, 0.5179, 0.7021]
precision = [0.4746, 0.9592, 0.9048]
recall = [0.1065, 0.3547, 0.5736]
ari = [0.1699, 0.5144, 0.6990]
clusters = [157, 149, 141]
singletons = [None, None, 108]

# Create figure with subplots
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle('MuseScorer Evolution: Baseline → Improved → FAISS+Author Features', 
             fontsize=16, fontweight='bold')

# F1 Score comparison
ax1 = axes[0, 0]
bars1 = ax1.bar(versions, f1_scores, color=['#e74c3c', '#f39c12', '#27ae60'], alpha=0.8)
ax1.set_ylabel('F1 Score', fontsize=12)
ax1.set_title('F1 Score Progression', fontsize=13, fontweight='bold')
ax1.set_ylim([0, 1])
ax1.grid(axis='y', alpha=0.3)
for i, (bar, val) in enumerate(zip(bars1, f1_scores)):
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2., height + 0.02,
             f'{val:.3f}', ha='center', va='bottom', fontweight='bold', fontsize=11)
    if i > 0:
        improvement = ((f1_scores[i] - f1_scores[i-1]) / f1_scores[i-1]) * 100
        ax1.text(bar.get_x() + bar.get_width()/2., height/2,
                f'+{improvement:.0f}%', ha='center', va='center', 
                fontsize=10, color='white', fontweight='bold')

# Precision vs Recall
ax2 = axes[0, 1]
x = np.arange(len(versions))
width = 0.35
bars2a = ax2.bar(x - width/2, precision, width, label='Precision', color='#3498db', alpha=0.8)
bars2b = ax2.bar(x + width/2, recall, width, label='Recall', color='#e67e22', alpha=0.8)
ax2.set_ylabel('Score', fontsize=12)
ax2.set_title('Precision vs Recall', fontsize=13, fontweight='bold')
ax2.set_xticks(x)
ax2.set_xticklabels(versions)
ax2.legend()
ax2.set_ylim([0, 1])
ax2.grid(axis='y', alpha=0.3)
for bars in [bars2a, bars2b]:
    for bar in bars:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                f'{height:.2f}', ha='center', va='bottom', fontsize=9)

# ARI Score
ax3 = axes[0, 2]
bars3 = ax3.bar(versions, ari, color=['#e74c3c', '#f39c12', '#27ae60'], alpha=0.8)
ax3.set_ylabel('ARI Score', fontsize=12)
ax3.set_title('Adjusted Rand Index', fontsize=13, fontweight='bold')
ax3.set_ylim([0, 1])
ax3.grid(axis='y', alpha=0.3)
for bar, val in zip(bars3, ari):
    height = bar.get_height()
    ax3.text(bar.get_x() + bar.get_width()/2., height + 0.02,
             f'{val:.3f}', ha='center', va='bottom', fontweight='bold', fontsize=11)

# Number of clusters
ax4 = axes[1, 0]
bars4 = ax4.bar(versions, clusters, color=['#e74c3c', '#f39c12', '#27ae60'], alpha=0.8)
ax4.axhline(y=114, color='red', linestyle='--', linewidth=2, label='True Authors (114)')
ax4.set_ylabel('Number of Clusters', fontsize=12)
ax4.set_title('Clustering Granularity', fontsize=13, fontweight='bold')
ax4.legend()
ax4.grid(axis='y', alpha=0.3)
for bar, val in zip(bars4, clusters):
    height = bar.get_height()
    ax4.text(bar.get_x() + bar.get_width()/2., height + 2,
             f'{val}', ha='center', va='bottom', fontweight='bold', fontsize=11)

# Key improvements table
ax5 = axes[1, 1]
ax5.axis('off')
improvements_text = """
KEY IMPROVEMENTS

FAISS + Author Features:
✓ F1: 0.70 (+293% vs Baseline)
✓ Recall: 0.57 (+62% vs Improved)
✓ Precision: 0.90 (maintained)
✓ ARI: 0.70 (+36% vs Improved)

New Features:
• Co-author signatures
• Author name normalization
• Venue code extraction
• Temporal patterns
• Centroid-based clusters
• FAISS vector search
"""
ax5.text(0.1, 0.9, improvements_text, transform=ax5.transAxes,
         fontsize=11, verticalalignment='top', fontfamily='monospace',
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

# Performance profile (radar chart)
ax6 = axes[1, 2]
categories = ['F1', 'Precision', 'Recall', 'ARI']
baseline_vals = [0.1785, 0.4746, 0.1065, 0.1699]
improved_vals = [0.5179, 0.9592, 0.3547, 0.5144]
faiss_vals = [0.7021, 0.9048, 0.5736, 0.6990]

angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
baseline_vals += baseline_vals[:1]
improved_vals += improved_vals[:1]
faiss_vals += faiss_vals[:1]
angles += angles[:1]

ax6 = plt.subplot(2, 3, 6, projection='polar')
ax6.plot(angles, baseline_vals, 'o-', linewidth=2, label='Baseline', color='#e74c3c')
ax6.fill(angles, baseline_vals, alpha=0.15, color='#e74c3c')
ax6.plot(angles, improved_vals, 'o-', linewidth=2, label='Improved', color='#f39c12')
ax6.fill(angles, improved_vals, alpha=0.15, color='#f39c12')
ax6.plot(angles, faiss_vals, 'o-', linewidth=2, label='FAISS+Features', color='#27ae60')
ax6.fill(angles, faiss_vals, alpha=0.25, color='#27ae60')
ax6.set_xticks(angles[:-1])
ax6.set_xticklabels(categories)
ax6.set_ylim(0, 1)
ax6.set_title('Performance Profile', fontsize=13, fontweight='bold', pad=20)
ax6.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
ax6.grid(True)

plt.tight_layout()
plt.savefig('musescorer_comparison.png', dpi=300, bbox_inches='tight')
print("Saved comparison chart to: musescorer_comparison.png")
plt.close()

print("\n" + "="*70)
print("FINAL RESULTS SUMMARY")
print("="*70)
print(f"\nFAISS + Author Features achieved:")
print(f"  • F1 Score: 0.7021 (70.2%)")
print(f"  • Precision: 0.9048 (90.5%)")
print(f"  • Recall: 0.5736 (57.4%)")
print(f"  • ARI: 0.6990")
print(f"\nImprovement over Baseline:")
print(f"  • F1: +293% (0.1785 → 0.7021)")
print(f"  • Recall: +439% (0.1065 → 0.5736)")
print(f"\nKey Success Factors:")
print(f"  1. FAISS for efficient vector search")
print(f"  2. Co-author signature matching")
print(f"  3. Enhanced author-specific features")
print(f"  4. Centroid-based cluster representation")
print(f"  5. Improved LLM prompting")
print("="*70)


