#!/usr/bin/env python3
"""
Analyze phi4's clustering behavior from terminal outputs before crashes.
Extract clustering statistics at different progress points.
"""

import re
from collections import Counter

def parse_terminal_output(filepath):
    """Parse terminal output to extract clustering progress."""
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Extract all progress lines
    pattern = r'\[(\d+)/200\] Clusters: (\d+), Rate: ([\d.]+) rec/sec, ETA: ([\d.]+) min'
    matches = re.findall(pattern, content)
    
    progress_data = []
    for match in matches:
        progress_data.append({
            'record': int(match[0]),
            'clusters': int(match[1]),
            'rate': float(match[2]),
            'eta': float(match[3])
        })
    
    return progress_data

def analyze_clustering_behavior(data):
    """Analyze how clusters grow over time."""
    if not data:
        return None
    
    # Key milestones
    milestones = {}
    for entry in data:
        rec = entry['record']
        if rec in [10, 20, 50, 100, 150, 191]:
            milestones[rec] = entry
    
    # Calculate clustering rate (new clusters per record)
    cluster_growth = []
    for i in range(1, len(data)):
        records_processed = data[i]['record'] - data[i-1]['record']
        clusters_added = data[i]['clusters'] - data[i-1]['clusters']
        if records_processed > 0:
            cluster_growth.append({
                'at_record': data[i]['record'],
                'new_clusters': clusters_added,
                'records_span': records_processed,
                'cluster_rate': clusters_added / records_processed
            })
    
    return {
        'progress_data': data,
        'milestones': milestones,
        'cluster_growth': cluster_growth,
        'final_record': data[-1]['record'],
        'final_clusters': data[-1]['clusters'],
        'avg_rate': sum(d['rate'] for d in data) / len(data)
    }

print("="*70)
print("PHI4 PARTIAL RUN ANALYSIS")
print("="*70)

# Analyze first run (crashed at 191)
print("\n[RUN 1] First attempt - crashed at record 191")
print("-" * 70)
terminal_file1 = r"c:\Users\ishfa\.cursor\projects\c-Users-ishfa-OneDrive-University-of-South-Florida-Research-author-ambiguation-script\terminals\10.txt"

try:
    data1 = parse_terminal_output(terminal_file1)
    analysis1 = analyze_clustering_behavior(data1)
    
    print(f"Records processed: {analysis1['final_record']}/200 ({analysis1['final_record']/2:.0f}%)")
    print(f"Clusters created: {analysis1['final_clusters']}")
    print(f"Average cluster size: {analysis1['final_record'] / analysis1['final_clusters']:.2f}")
    print(f"Average processing rate: {analysis1['avg_rate']:.3f} rec/sec")
    
    print("\n[Clustering Milestones]")
    for rec, entry in sorted(analysis1['milestones'].items()):
        avg_size = rec / entry['clusters']
        print(f"  At record {rec:3d}: {entry['clusters']:2d} clusters (avg size: {avg_size:.2f})")
    
    # Cluster growth analysis
    print("\n[Cluster Growth Pattern]")
    print("  Records    New Clusters    Rate (clusters/record)")
    growth_segments = [
        (1, 50),
        (51, 100),
        (101, 150),
        (151, 191)
    ]
    
    for start, end in growth_segments:
        segment_data = [g for g in analysis1['cluster_growth'] if start <= g['at_record'] <= end]
        if segment_data:
            avg_growth = sum(g['cluster_rate'] for g in segment_data) / len(segment_data)
            total_new = sum(g['new_clusters'] for g in segment_data)
            print(f"  {start:3d}-{end:3d}:   {total_new:2d} clusters     {avg_growth:.3f}")
    
    # Projected full run stats
    print("\n[Projected Final Results if completed]")
    # Linear extrapolation
    cluster_rate = analysis1['final_clusters'] / analysis1['final_record']
    projected_clusters = int(200 * cluster_rate)
    projected_avg_size = 200 / projected_clusters
    
    print(f"  Projected clusters at 200 records: ~{projected_clusters}")
    print(f"  Projected avg cluster size: ~{projected_avg_size:.2f}")
    print(f"  Expected time to completion: ~{(200 - analysis1['final_record']) / analysis1['avg_rate'] / 60:.1f} more minutes")
    
except Exception as e:
    print(f"Error analyzing Run 1: {e}")

# Analyze second run (crashed at 136)
print("\n" + "="*70)
print("[RUN 2] Second attempt - crashed at record 136")
print("-" * 70)
terminal_file2 = r"c:\Users\ishfa\.cursor\projects\c-Users-ishfa-OneDrive-University-of-South-Florida-Research-author-ambiguation-script\terminals\11.txt"

try:
    data2 = parse_terminal_output(terminal_file2)
    analysis2 = analyze_clustering_behavior(data2)
    
    print(f"Records processed: {analysis2['final_record']}/200 ({analysis2['final_record']/2:.0f}%)")
    print(f"Clusters created: {analysis2['final_clusters']}")
    print(f"Average cluster size: {analysis2['final_record'] / analysis2['final_clusters']:.2f}")
    print(f"Average processing rate: {analysis2['avg_rate']:.3f} rec/sec")
    
    print("\n[Clustering Milestones]")
    for rec, entry in sorted(analysis2['milestones'].items()):
        if rec <= analysis2['final_record']:
            avg_size = rec / entry['clusters']
            print(f"  At record {rec:3d}: {entry['clusters']:2d} clusters (avg size: {avg_size:.2f})")
    
    # Projected stats
    cluster_rate = analysis2['final_clusters'] / analysis2['final_record']
    projected_clusters = int(200 * cluster_rate)
    
    print(f"\n[Projected] ~{projected_clusters} clusters at 200 records")
    
except Exception as e:
    print(f"Error analyzing Run 2: {e}")

# Compare with mistral success
print("\n" + "="*70)
print("COMPARISON: PHI4 vs MISTRAL (K=15, 200 records)")
print("="*70)

print("\nPhi4 (crashed at 191):")
print(f"  - Clusters at 191: 30")
print(f"  - Avg cluster size: {191/30:.2f}")
print(f"  - Projected final: ~31-32 clusters")
print(f"  - Processing rate: ~0.09 rec/sec")
print(f"  - Status: CRASHED before completion")

print("\nMistral (completed successfully):")
print(f"  - Final clusters: 17")
print(f"  - Avg cluster size: 11.76")
print(f"  - Processing rate: 1.05 rec/sec")
print(f"  - F1 Score: 0.0235 (very low - over-clustering)")
print(f"  - Status: COMPLETED but poor performance")

print("\n" + "="*70)
print("KEY FINDINGS")
print("="*70)

print("\n1. PHI4 STABILITY:")
print("   - Consistently crashes around record 136-191")
print("   - Likely Ollama timeout or memory issue")
print("   - Phi4 (9.1 GB) is too resource-intensive")

print("\n2. PHI4 CLUSTERING BEHAVIOR:")
print("   - Was creating MORE clusters (30 at 191 records)")
print("   - More conservative than mistral (17 clusters)")
print("   - If phi4 completed: would have ~31-32 clusters")
print("   - This is STILL too few (should be ~142 for true authors)")

print("\n3. SPEED COMPARISON:")
print("   - Phi4: ~0.09 rec/sec = 11 seconds per record")
print("   - Mistral: ~1.05 rec/sec = 1 second per record")
print("   - Mistral is 11x FASTER than phi4")

print("\n4. CLUSTERING QUALITY (both poor):")
print("   - Phi4 projected: 31-32 clusters vs 142 true authors")
print("   - Mistral actual: 17 clusters vs 142 true authors")
print("   - BOTH severely under-cluster (merge too many authors)")
print("   - Root cause: Mixed atomic names confusing the model")

print("\n5. RECOMMENDATION:")
print("   [OK] Use MISTRAL (stable, fast)")
print("   [NO] Avoid PHI4 (unstable, crashes)")
print("   [!] Fix prompt to prevent cross-atomic-name merging")
print("   [!] Add atomic name as PRIMARY matching criterion")

print("\n" + "="*70)
