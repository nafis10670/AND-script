#!/usr/bin/env python3
"""Quick test to diagnose the issue"""

import pandas as pd
import ollama
import sys

print("Test 1: Loading data...")
try:
    df = pd.read_csv('mixed_dataset.csv')
    print(f"[OK] Loaded {len(df)} records")
except Exception as e:
    print(f"[FAIL] Failed to load data: {e}")
    sys.exit(1)

print("\nTest 2: Testing Ollama connection...")
try:
    client = ollama.Client()
    response = client.chat(
        model='phi4',
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Say 'OK' if you can hear me."}
        ]
    )
    print(f"[OK] Ollama response: {response['message']['content']}")
except Exception as e:
    print(f"[FAIL] Ollama failed: {e}")
    sys.exit(1)

print("\nTest 3: Testing embedding generation...")
try:
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer('all-MiniLM-L6-v2')
    test_texts = ["This is a test", "Another test"]
    embeddings = model.encode(test_texts)
    print(f"[OK] Generated embeddings: shape={embeddings.shape}")
except Exception as e:
    print(f"[FAIL] Embedding failed: {e}")
    sys.exit(1)

print("\nTest 4: Testing FAISS...")
try:
    import faiss
    import numpy as np
    test_embeddings = np.random.rand(10, 384).astype('float32')
    faiss.normalize_L2(test_embeddings)
    index = faiss.IndexFlatIP(384)
    index.add(test_embeddings)
    D, I = index.search(test_embeddings[0:1], 5)
    print(f"[OK] FAISS working: found {len(I[0])} neighbors")
except Exception as e:
    print(f"[FAIL] FAISS failed: {e}")
    sys.exit(1)

print("\n[OK] All tests passed!")
