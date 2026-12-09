#!/usr/bin/env python3
"""Create a small Y Zhang dataset for testing improved MuseScorer."""

import pandas as pd

print("Reading Y Zhang records...")
df_chunks = []
chunk_iter = pd.read_csv('dblp_data/dblp_subset.csv', chunksize=100000)
found = 0

for chunk in chunk_iter:
    y_zhang = chunk[chunk['atomic_name'] == 'Y Zhang']
    if len(y_zhang) > 0:
        df_chunks.append(y_zhang)
        found += len(y_zhang)
    if found >= 200:
        break

df = pd.concat(df_chunks, ignore_index=True).head(200)
df.to_csv('y_zhang_small_200.csv', index=False)

print(f'Created dataset with {len(df)} records')
print(f'Unique authors: {df["author"].nunique()}')
print(f'\nTop 10 most frequent authors:')
for author, count in df["author"].value_counts().head(10).items():
    print(f'  {author}: {count} papers')
print(f'\nPubtype distribution:')
print(df["pubtype"].value_counts().to_dict())


