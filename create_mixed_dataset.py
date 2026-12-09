#!/usr/bin/env python3
"""
Create a mixed dataset with 2-3 atomic names for better disambiguation testing.

This script extracts records from multiple atomic names to avoid the bias
of having only one name repeated throughout the dataset.
"""

import pandas as pd
from collections import Counter
import sys

def get_atomic_name_stats(csv_path, max_rows=500000):
    """Get statistics on atomic names in the dataset."""
    print("Scanning dataset for atomic names...")
    atomic_counts = Counter()
    
    chunk_iter = pd.read_csv(csv_path, chunksize=100000)
    total_scanned = 0
    
    for chunk in chunk_iter:
        for name in chunk['atomic_name']:
            atomic_counts[name] += 1
        total_scanned += len(chunk)
        if total_scanned >= max_rows:
            break
    
    return atomic_counts

def create_mixed_dataset(
    csv_path, 
    output_path,
    target_names=None,
    records_per_name=200,
    max_total=600
):
    """
    Create a mixed dataset with multiple atomic names.
    
    Args:
        csv_path: Path to the full DBLP subset
        output_path: Where to save the mixed dataset
        target_names: List of atomic names to include (if None, auto-select)
        records_per_name: Target records per atomic name
        max_total: Maximum total records in output
    """
    
    if target_names is None:
        # Auto-select diverse atomic names
        print("\nAuto-selecting atomic names...")
        stats = get_atomic_name_stats(csv_path)
        
        # Show top candidates
        print("\nTop atomic names by frequency:")
        for name, count in stats.most_common(20):
            print(f"  {name}: {count} records")
        
        # Select 3 names with good coverage (not too common, not too rare)
        # Prefer names between 500-5000 records
        candidates = [(name, count) for name, count in stats.items() 
                     if 500 <= count <= 10000]
        
        if len(candidates) < 3:
            # Fall back to most common names
            candidates = stats.most_common(10)
        
        # Pick names with different initials for diversity
        selected = []
        used_initials = set()
        
        for name, count in candidates:
            initial = name.split()[0]  # First letter
            if initial not in used_initials:
                selected.append(name)
                used_initials.add(initial)
            if len(selected) >= 3:
                break
        
        target_names = selected[:3]
    
    print(f"\nSelected atomic names: {target_names}")
    
    # Extract records for each atomic name
    all_records = []
    
    for atomic_name in target_names:
        print(f"\nExtracting records for: {atomic_name}")
        df_chunks = []
        found = 0
        
        chunk_iter = pd.read_csv(csv_path, chunksize=100000)
        
        for chunk in chunk_iter:
            matching = chunk[chunk['atomic_name'] == atomic_name]
            if len(matching) > 0:
                df_chunks.append(matching)
                found += len(matching)
                print(f"  Found {found} records so far...")
            if found >= records_per_name:
                break
        
        if df_chunks:
            df_name = pd.concat(df_chunks, ignore_index=True).head(records_per_name)
            all_records.append(df_name)
            print(f"  Added {len(df_name)} records for {atomic_name}")
            
            # Show some stats
            print(f"  Unique actual authors: {df_name['author'].nunique()}")
            print(f"  Top 3 actual authors:")
            for author, count in df_name["author"].value_counts().head(3).items():
                print(f"    - {author}: {count} papers")
    
    if not all_records:
        print("ERROR: No records found!")
        return
    
    # Combine all records
    final_df = pd.concat(all_records, ignore_index=True)
    
    # Shuffle to mix the names
    final_df = final_df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Limit total size
    final_df = final_df.head(max_total)
    
    # Save
    final_df.to_csv(output_path, index=False)
    
    print(f"\n{'='*60}")
    print(f"MIXED DATASET CREATED: {output_path}")
    print(f"{'='*60}")
    print(f"Total records: {len(final_df)}")
    print(f"Atomic names: {final_df['atomic_name'].nunique()}")
    print(f"\nAtomic name distribution:")
    for name, count in final_df['atomic_name'].value_counts().items():
        print(f"  {name}: {count} records")
    
    print(f"\nUnique actual authors: {final_df['author'].nunique()}")
    print(f"\nPublication type distribution:")
    for pubtype, count in final_df['pubtype'].value_counts().items():
        print(f"  {pubtype}: {count}")
    
    print(f"\nYear range: {final_df['year'].min()} - {final_df['year'].max()}")
    
    return final_df

if __name__ == "__main__":
    # Configuration
    INPUT_CSV = "dblp_data/dblp_subset.csv"
    OUTPUT_CSV = "mixed_dataset.csv"
    
    # Option 1: Auto-select 3 diverse names
    print("Creating mixed dataset with auto-selected atomic names...")
    create_mixed_dataset(
        csv_path=INPUT_CSV,
        output_path=OUTPUT_CSV,
        target_names=None,  # Auto-select
        records_per_name=200,
        max_total=600
    )
    
    # Option 2: Manual selection (uncomment and modify as needed)
    # create_mixed_dataset(
    #     csv_path=INPUT_CSV,
    #     output_path=OUTPUT_CSV,
    #     target_names=["Y Zhang", "J Smith", "M Chen"],
    #     records_per_name=200,
    #     max_total=600
    # )
