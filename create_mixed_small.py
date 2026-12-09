#!/usr/bin/env python3
"""
Create a small mixed dataset with ~50 records for quick testing.
"""

import pandas as pd

print("Creating small mixed dataset (50 records)...")

# Load the full mixed dataset
df = pd.read_csv('mixed_dataset.csv')

# Take ~17 records from each atomic name (total ~50)
small_chunks = []
for atomic_name in df['atomic_name'].unique():
    subset = df[df['atomic_name'] == atomic_name].head(17)
    small_chunks.append(subset)

df_small = pd.concat(small_chunks, ignore_index=True)

# Shuffle
df_small = df_small.sample(frac=1, random_state=42).reset_index(drop=True)

# Save
df_small.to_csv('mixed_small.csv', index=False)

print(f"\nCreated mixed_small.csv")
print(f"Total records: {len(df_small)}")
print(f"\nPer atomic name:")
for name in df_small['atomic_name'].unique():
    count = len(df_small[df_small['atomic_name'] == name])
    n_authors = df_small[df_small['atomic_name'] == name]['author'].nunique()
    print(f"  {name}: {count} records, {n_authors} unique authors")
print(f"\nTotal unique authors: {df_small['author'].nunique()}")
