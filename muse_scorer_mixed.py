#!/usr/bin/env python3
"""
MuseScorer for mixed datasets with multiple atomic names.
Enhanced with FAISS, author-specific features, and centroid-based representations.
"""

import pandas as pd
import numpy as np
import ollama
import argparse
import time
import sys
import re
from sentence_transformers import SentenceTransformer
import faiss
from collections import Counter
from typing import List, Dict

# ======================================================================
# Feature Extraction Functions
# ======================================================================

def extract_venue_from_key(key: str) -> str:
    """Extract venue/conference info from DBLP key."""
    if not key or pd.isna(key):
        return ""
    parts = str(key).split('/')
    if len(parts) >= 2:
        return parts[1].upper()  # e.g., "ICML", "JMLR"
    return ""


def extract_coauthors_from_key(key: str) -> List[str]:
    """Extract co-author initials/codes from DBLP key."""
    if not key or pd.isna(key):
        return []
    try:
        parts = str(key).split('/')
        if len(parts) >= 3:
            author_code = parts[2]  # e.g., "SmithJ21" or "0001TZY15"
            # Remove year suffix (last 2-4 digits)
            author_code = re.sub(r'\d{2,4}$', '', author_code)
            return [author_code] if author_code else []
    except Exception:
        pass
    return []

def normalize_author_name(name: str) -> str:
    """Normalize author name for matching."""
    if not name or pd.isna(name):
        return ""
    name = re.sub(r'[^\w\s-]', '', str(name).lower())
    name = ' '.join(name.split())
    return name

def extract_author_name_parts(name: str) -> Dict[str, str]:
    """Extract first, middle, last name components."""
    if not name or pd.isna(name):
        return {"first": "", "middle": "", "last": "", "normalized": ""}
    name_clean = re.sub(r'[^\w\s-]', '', str(name))
    parts = name_clean.split()
    result = {"first": "", "middle": "", "last": "", "normalized": normalize_author_name(name)}
    if len(parts) == 1:
        result["last"] = parts[0]
    elif len(parts) == 2:
        result["first"] = parts[0]
        result["last"] = parts[1]
    elif len(parts) >= 3:
        result["first"] = parts[0]
        result["middle"] = " ".join(parts[1:-1])
        result["last"] = parts[-1]
    return result

def compute_temporal_span(years: List[int]) -> Dict[str, any]:
    """Compute temporal statistics for a set of years."""
    if not years:
        return {"min": None, "max": None, "span": 0, "count": 0}
    years_clean = [y for y in years if y and not pd.isna(y)]
    if not years_clean:
        return {"min": None, "max": None, "span": 0, "count": 0}
    years_int = [int(y) for y in years_clean]
    return {
        "min": min(years_int),
        "max": max(years_int),
        "span": max(years_int) - min(years_int),
        "count": len(years_int)
    }

# ======================================================================
# Enhanced Description Creation
# ======================================================================

def create_enhanced_author_record_description(row: Dict) -> str:
    """Create an enhanced text description with author-specific features."""
    parts = []

    def safe_text(value):
        if value is None or pd.isna(value):
            return ""
        if isinstance(value, float):
            if value != value:
                return ""
            return str(value)
        return str(value)

    author = safe_text(row.get("author"))
    title = safe_text(row.get("title"))
    venue = safe_text(row.get("venue"))
    year = safe_text(row.get("year"))
    pubtype = safe_text(row.get("pubtype"))
    key = safe_text(row.get("key"))

    # Extract venue code and co-authors from key
    venue_code = extract_venue_from_key(key)
    coauthor_codes = extract_coauthors_from_key(key)

    # Author name information
    if author:
        parts.append(f"Author: {author}")
        name_parts = extract_author_name_parts(author)
        if name_parts["last"]:
            parts.append(f"LastName: {name_parts['last']}")

    # Title (truncated)
    if title:
        parts.append(f"Title: {title[:200]}")

    # Venue information
    if venue:
        parts.append(f"Venue: {venue[:100]}")
    if venue_code:
        parts.append(f"VenueCode: {venue_code}")

    # Year
    if year:
        parts.append(f"Year: {year}")

    # Publication type
    if pubtype:
        pubtype_readable = {
            'inproceedings': 'Conference',
            'article': 'Journal',
            'incollection': 'BookChapter',
            'book': 'Book'
        }.get(pubtype.lower(), pubtype)
        parts.append(f"Type: {pubtype_readable}")

    # Co-author signature
    if coauthor_codes:
        parts.append(f"CoauthorSig: {','.join(coauthor_codes)}")

    return " | ".join(parts)

# ======================================================================
# Cluster Profile Creation (Centroid-based)
# ======================================================================

def create_cluster_profile(records_df: pd.DataFrame, embeddings: np.ndarray, indices: List[int]) -> Dict[str, any]:
    """
    Create a cluster profile using centroid embedding and aggregated features.
    This prevents representation drift from concatenation.
    """
    cluster_embeddings = embeddings[indices]
    cluster_records = records_df.iloc[indices]
    
    # Use centroid embedding
    centroid = np.mean(cluster_embeddings, axis=0)
    
    # Aggregate features
    authors = cluster_records['author'].tolist()
    years = cluster_records['year'].tolist()
    venues = cluster_records['venue'].tolist()
    titles = cluster_records['title'].tolist()
    keys = cluster_records['key'].tolist()
    
    # Most common co-authors
    all_coauthors = []
    for key in keys:
        all_coauthors.extend(extract_coauthors_from_key(key))
    coauthor_counter = Counter(all_coauthors)
    top_coauthors = [ca for ca, _ in coauthor_counter.most_common(3)]
    
    # Most common venue codes (from key)
    venue_codes = [extract_venue_from_key(k) for k in keys]
    venue_counter = Counter(venue_codes)
    top_venues = [vc for vc, _ in venue_counter.most_common(2)]
    
    # Temporal span
    temporal = compute_temporal_span(years)
    
    # Last names
    last_names = [extract_author_name_parts(a)['last'] for a in authors]
    last_name_counter = Counter(last_names)
    most_common_lastname = last_name_counter.most_common(1)[0][0] if last_name_counter else "UNK"
    
    return {
        "centroid": centroid,
        "size": len(indices),
        "years": temporal,
        "top_coauthors": top_coauthors,
        "top_venues": top_venues,
        "last_name": most_common_lastname,
        "sample_titles": titles[:3],
        "authors": authors,
        "indices": indices
    }

# ======================================================================
# LLM Agent
# ======================================================================

class OllamaAgent:
    def __init__(self, model_name, comparison_k):
        self.model_name = model_name
        self.system_prompt = self.create_enhanced_system_prompt(comparison_k)
        self.client = ollama.Client()

    def create_enhanced_system_prompt(self, comparison_k):
        sys_prompt = f"""You are an expert author disambiguation agent.

TASK: Determine if an input publication belongs to the same author as existing author clusters.

INPUT:
1. input_author_record: A publication with metadata (author name, title, venue, year, type, co-author signature)
2. comparison_clusters: Dictionary of cluster_ID -> cluster_profile showing existing author profiles

CRITICAL AUTHOR IDENTITY SIGNALS (in priority order):
1. **Co-author signatures (CoauthorSig)**: Same co-authors = VERY STRONG signal of same person
2. **Full author names (Author, LastName)**: Exact match = strong signal
3. **Venue codes (VenueCode)**: Same conference/journal series = strong signal  
4. **Research topics**: Similar keywords in titles = moderate signal
5. **Temporal consistency**: Years within career span = baseline requirement
6. **Publication venues**: Consistent venues = moderate signal

DECISION RULES:
- If input clearly belongs to an EXISTING cluster based on strong signals above:
    → Return: cluster_ID (the number)
- If input does NOT match any cluster (different person, different research area):
    → Return: -1
- When uncertain or weak signals: Return -1 (be conservative)

RESPONSE FORMAT: <cluster_ID_or_-1><SPACE><brief_reason>

EXAMPLES:
✓ "3 Same CoauthorSig (SmithJ) and VenueCode (ICML), same research area (ML)"
✓ "7 Same full author name (Yuan-Ting Zhang) and venue (IEEE TMI), similar medical imaging topics"
✓ "-1 Different CoauthorSig, different venues (biology vs hardware), unrelated topics"
✓ "-1 Same conference but completely different topics (NLP vs robotics), likely different person"

IMPORTANT: Only match if multiple strong signals align. Single weak signal is not enough.
Absolutely do not provide any extra text beyond the required format."""
        return sys_prompt

    def ollama_chat(self, user_message):
        try:
            response = self.client.chat(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": user_message}
                ]
            )
            return response['message']['content'].strip()
        except Exception as e:
            print(f"Ollama error: {e}")
            return "-1 error"

    def annotate_record(self, record_desc: str, comparison_clusters: Dict[int, Dict]) -> str:
        """Generate annotation by comparing record to clusters."""
        if not comparison_clusters:
            return "-1 no clusters yet"
        
        cluster_info = "comparison_clusters:\n"
        for cid, profile in comparison_clusters.items():
            cluster_info += f"  Cluster {cid}: size={profile['size']}, years={profile['years']}, "
            cluster_info += f"last_name={profile['last_name']}, top_coauthors={profile['top_coauthors']}, "
            cluster_info += f"venues={profile['top_venues']}, sample_titles={profile['sample_titles'][:2]}\n"
        
        user_msg = f"input_author_record:\n{record_desc}\n\n{cluster_info}"
        return self.ollama_chat(user_msg)

# ======================================================================
# Main Disambiguation Function
# ======================================================================

def run_mixed_musescorer(csv_path: str, comparison_k: int = 10, llm_model: str = "phi4", output_file: str = None):
    """
    Run MuseScorer on mixed dataset with multiple atomic names.
    """
    print(f"\n{'='*70}")
    print(f"MUSESCORER - MIXED DATASET MODE")
    print(f"{'='*70}")
    print(f"Input: {csv_path}")
    print(f"K (neighbors): {comparison_k}")
    print(f"LLM model: {llm_model}")
    
    # Load data
    print("\nLoading dataset...")
    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} records")
    print(f"Atomic names: {df['atomic_name'].unique()}")
    print(f"Unique authors: {df['author'].nunique()}")
    
    # Add pub_id
    df['pub_id'] = range(len(df))
    
    # Generate embeddings
    print("\nGenerating embeddings...")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    
    descriptions = []
    for idx, row in df.iterrows():
        desc = create_enhanced_author_record_description(row.to_dict())
        descriptions.append(desc)
    
    embeddings = model.encode(descriptions, show_progress_bar=True)
    embeddings = embeddings.astype('float32')
    
    # Normalize for cosine similarity
    faiss.normalize_L2(embeddings)
    
    # Build FAISS index
    print(f"\nBuilding FAISS index...", flush=True)
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)  # Inner product = cosine similarity for normalized vectors
    print(f"FAISS index created with dimension {dimension}", flush=True)
    
    # Initialize clusters
    pub_id_to_cluster = {}
    clusters = {}
    next_cluster_id = 0
    
    # Initialize agent
    print(f"\nInitializing Ollama agent with model: {llm_model}...", flush=True)
    agent = OllamaAgent(llm_model, comparison_k)
    print(f"Agent initialized successfully", flush=True)
    
    print(f"\nProcessing records...", flush=True)
    start_time = time.time()
    
    for idx, row in df.iterrows():
        pub_id = row['pub_id']
        
        # Progress update every record (with line break for logging)
        if idx % 5 == 0 or idx < 10:
            elapsed = time.time() - start_time
            rate = (idx + 1) / elapsed if elapsed > 0 else 0
            remaining = (len(df) - idx - 1) / rate if rate > 0 else 0
            print(f"[{idx+1}/{len(df)}] Clusters: {len(clusters)}, Rate: {rate:.2f} rec/sec, ETA: {remaining/60:.1f} min", flush=True)
        
        if index.ntotal == 0:
            # First record - create first cluster
            pub_id_to_cluster[pub_id] = next_cluster_id
            clusters[next_cluster_id] = create_cluster_profile(df, embeddings, [idx])
            next_cluster_id += 1
            
            # Add to FAISS
            index.add(embeddings[idx:idx+1])
        else:
            # Search for K nearest neighbors
            query_embedding = embeddings[idx:idx+1]
            D, I = index.search(query_embedding, min(comparison_k, index.ntotal))
            
            # Get clusters of nearest neighbors
            neighbor_clusters = {}
            for neighbor_idx in I[0]:
                if neighbor_idx < len(df):
                    neighbor_pub_id = df.iloc[neighbor_idx]['pub_id']
                    if neighbor_pub_id in pub_id_to_cluster:
                        cluster_id = pub_id_to_cluster[neighbor_pub_id]
                        if cluster_id not in neighbor_clusters:
                            neighbor_clusters[cluster_id] = clusters[cluster_id]
            
            # Get LLM decision
            record_desc = descriptions[idx]
            response = agent.annotate_record(record_desc, neighbor_clusters)
            
            # Parse response
            parts = response.split(None, 1)
            if parts:
                try:
                    decision = int(parts[0])
                    if decision in clusters:
                        # Add to existing cluster
                        pub_id_to_cluster[pub_id] = decision
                        clusters[decision] = create_cluster_profile(
                            df, embeddings, clusters[decision]['indices'] + [idx]
                        )
                    else:
                        # Create new cluster
                        pub_id_to_cluster[pub_id] = next_cluster_id
                        clusters[next_cluster_id] = create_cluster_profile(df, embeddings, [idx])
                        next_cluster_id += 1
                except ValueError:
                    # Create new cluster
                    pub_id_to_cluster[pub_id] = next_cluster_id
                    clusters[next_cluster_id] = create_cluster_profile(df, embeddings, [idx])
                    next_cluster_id += 1
            else:
                # Create new cluster
                pub_id_to_cluster[pub_id] = next_cluster_id
                clusters[next_cluster_id] = create_cluster_profile(df, embeddings, [idx])
                next_cluster_id += 1
            
            # Add to FAISS
            index.add(embeddings[idx:idx+1])
    
    elapsed_time = time.time() - start_time
    
    # Assign clusters to dataframe
    df['cluster_id'] = df['pub_id'].map(pub_id_to_cluster)
    
    # Save results
    if output_file is None:
        output_file = f'mixed_musescorer_k{comparison_k}_clusters.csv'
    
    df[['atomic_name', 'author', 'pubtype', 'year', 'title', 'venue', 'key', 'ee', 'url', 'pub_id', 'cluster_id']].to_csv(
        output_file, index=False
    )
    
    print(f"\n{'='*70}")
    print(f"RESULTS:")
    print(f"{'='*70}")
    print(f"Output file: {output_file}")
    print(f"Records processed: {len(df)}")
    print(f"Clusters created: {df['cluster_id'].nunique()}")
    print(f"Average cluster size: {len(df) / df['cluster_id'].nunique():.2f}")
    print(f"Time taken: {elapsed_time:.1f} seconds ({elapsed_time/60:.1f} minutes)")
    print(f"Records per second: {len(df) / elapsed_time:.2f}")
    
    # Per atomic name stats
    print(f"\nPer atomic name statistics:")
    for atomic_name in df['atomic_name'].unique():
        subset = df[df['atomic_name'] == atomic_name]
        n_clusters = subset['cluster_id'].nunique()
        n_authors = subset['author'].nunique()
        print(f"  {atomic_name}: {len(subset)} records, {n_clusters} clusters, {n_authors} true authors")
    
    # Cluster size distribution
    cluster_sizes = df.groupby('cluster_id').size()
    print(f"\nCluster size distribution:")
    print(f"  Singletons (size=1): {sum(cluster_sizes == 1)}")
    print(f"  Small (2-3): {sum((cluster_sizes >= 2) & (cluster_sizes <= 3))}")
    print(f"  Medium (4-10): {sum((cluster_sizes >= 4) & (cluster_sizes <= 10))}")
    print(f"  Large (>10): {sum(cluster_sizes > 10)}")
    
    return output_file, elapsed_time


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MuseScorer for mixed datasets")
    parser.add_argument("--csv", required=True, help="Input CSV file")
    parser.add_argument("--k", type=int, default=10, help="K value for KNN (default: 10)")
    parser.add_argument("--llm", default="phi4", help="Ollama model name")
    parser.add_argument("--out", default=None, help="Output file path")
    
    args = parser.parse_args()
    
    output_file, elapsed_time = run_mixed_musescorer(
        args.csv,
        comparison_k=args.k,
        llm_model=args.llm,
        output_file=args.out
    )
    
    print(f"\n[SUCCESS] Complete! Output saved to: {output_file}")
