#!/usr/bin/env python3
"""
Create a 200-record mixed dataset with 3 atomic names for fair comparison.
"""

import pandas as pd

print("Creating 200-record mixed dataset...")

# Load the full mixed dataset
df = pd.read_csv('mixed_dataset.csv')

# Take ~67 records from each atomic name (total ~200)
small_chunks = []
for atomic_name in df['atomic_name'].unique():
    subset = df[df['atomic_name'] == atomic_name].head(67)
    small_chunks.append(subset)

df_200 = pd.concat(small_chunks, ignore_index=True)

# Shuffle
df_200 = df_200.sample(frac=1, random_state=42).reset_index(drop=True)

# Trim to exactly 200
df_200 = df_200.head(200)

# Save
df_200.to_csv('mixed_200.csv', index=False)

print(f"\nCreated mixed_200.csv")
print(f"Total records: {len(df_200)}")
print(f"\nPer atomic name:")
for name in df_200['atomic_name'].unique():
    count = len(df_200[df_200['atomic_name'] == name])
    n_authors = df_200[df_200['atomic_name'] == name]['author'].nunique()
    print(f"  {name}: {count} records, {n_authors} unique authors")
print(f"\nTotal unique authors: {df_200['author'].nunique()}")
