#!/usr/bin/env python3
"""
Improved MuseScorer with Author-Specific Features and FAISS

Major Improvements:
- FAISS vector database for efficient top-K retrieval
- Co-author extraction and matching
- Author name variant detection
- Temporal patterns and career timeline analysis
- Centroid-based cluster representations (fixes representation drift)
- Enhanced LLM prompts focused on author identity
- Better clustering logic with cluster profiles
"""

import os
import pickle
import numpy as np
import torch
try:
    import faiss
except ImportError:
    print("WARNING: faiss-cpu not installed. Install with: pip install faiss-cpu")
    import sys
    sys.exit(1)
from sentence_transformers import SentenceTransformer
import ollama
import pandas as pd
from tqdm import tqdm
import re
import argparse
import csv
import json
import time
import hashlib
from typing import Dict, List, Tuple, Set
from collections import defaultdict, Counter


def generate_pub_id(row):
    """Generate a consistent deterministic ID for a publication record."""
    def safe_str(val):
        if pd.isna(val): return ""
        s = str(val).strip()
        if s.endswith(".0"):
            return s[:-2]
        return s

    title = safe_str(row.get("title"))
    year = safe_str(row.get("year"))
    venue = safe_str(row.get("venue"))
    
    text = f'{title}||{year}||{venue}'
    return hashlib.md5(text.encode("utf-8")).hexdigest()[:16]


def parse_pipe_list(val) -> List[str]:
    """Parse pipe-separated list from CSV cell."""
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return []
    if isinstance(val, list):
        return [str(v).strip() for v in val if v and str(v).strip()]
    s = str(val).strip()
    if not s or s == "[]":
        return []
    if s.startswith("[") and s.endswith("]"):
        try:
            parsed = json.loads(s.replace("'", '"'))
            if isinstance(parsed, list):
                return [str(v).strip() for v in parsed if v and str(v).strip()]
        except Exception:
            pass
    return [x.strip() for x in s.split(" | ") if x.strip()]


def normalize_venue_tokens(venue: str) -> Set[str]:
    if not venue or pd.isna(venue):
        return set()
    s = re.sub(r"[^\w\s]+", " ", str(venue).lower())
    return {t for t in s.split() if len(t) > 2}


def venue_match_code(venue: str) -> str:
    """Short venue label for WhoIsWho (no DBLP key)."""
    toks = normalize_venue_tokens(venue)
    if not toks:
        return ""
    return sorted(toks)[0][:20]


def is_whoiswho_dataframe(df: pd.DataFrame) -> bool:
    if df is None or len(df) == 0:
        return False
    if "source" in df.columns and (df["source"] == "whoiswho").any():
        return True
    if "paper_id" in df.columns and "coauthors" in df.columns:
        return True
    return False


def extract_venue_from_key(key: str) -> str:
    """Extract venue/conference info from DBLP key."""
    if not key or pd.isna(key):
        return ""
    # DBLP keys like "conf/icml/SmithJ21" → extract "icml"
    # or "journals/jmlr/SmithJ21" → extract "jmlr"
    parts = str(key).split('/')
    if len(parts) >= 2:
        return parts[1].upper()  # e.g., "ICML", "JMLR"
    return ""


def extract_coauthors_from_key(key: str) -> List[str]:
    """
    Extract co-author initials/codes from DBLP key.
    DBLP keys encode authors: conf/icml/SmithJ21 means Smith and J (another author).
    Extract the author code portion.
    """
    if not key or pd.isna(key):
        return []
    try:
        parts = str(key).split('/')
        if len(parts) >= 3:
            author_code = parts[2]  # e.g., "SmithJ21" or "0001TZY15"
            # Remove year suffix (last 2-4 digits)
            author_code = re.sub(r'\d{2,4}$', '', author_code)
            # Split camelCase or extract patterns
            # For simplicity, return as single token (co-author signature)
            return [author_code] if author_code else []
    except:
        pass
    return []


def normalize_author_name(name: str) -> str:
    """Normalize author name for comparison."""
    if not name or pd.isna(name):
        return ""
    name = re.sub(r"[^\w\s-]", "", str(name).lower())
    name = " ".join(name.split())
    return name


def normalize_institution(inst: str) -> str:
    if not inst or pd.isna(inst):
        return ""
    s = re.sub(r"[^\w\s]+", " ", str(inst).lower())
    return " ".join(s.split())


def whoiswho_postmerge_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Merge WhoIsWho clusters that share strong coauthor/keyword/institution signals."""
    if "cluster_id" not in df.columns or len(df) == 0:
        return df

    cluster_features: Dict[int, Tuple[Set[str], Set[str], Set[str]]] = {}
    for cid, grp in df.groupby("cluster_id"):
        coauth: Set[str] = set()
        kws: Set[str] = set()
        insts: Set[str] = set()
        for _, row in grp.iterrows():
            co_list = row.get("coauthors") or []
            if isinstance(co_list, str):
                co_list = parse_pipe_list(co_list)
            for c in co_list:
                n = normalize_author_name(c)
                if n:
                    coauth.add(n)
            kw_list = row.get("keywords") or []
            if isinstance(kw_list, str):
                kw_list = parse_pipe_list(kw_list)
            for k in kw_list:
                n = str(k).lower().strip()
                if n:
                    kws.add(n)
            ins = normalize_institution(row.get("institution", ""))
            if ins:
                insts.add(ins)
        cluster_features[int(cid)] = (coauth, kws, insts)

    parent = {c: c for c in cluster_features}

    def find(c: int) -> int:
        while parent[c] != c:
            parent[c] = parent[parent[c]]
            c = parent[c]
        return c

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    cids = sorted(cluster_features.keys())
    for i, c1 in enumerate(cids):
        co1, kw1, in1 = cluster_features[c1]
        for c2 in cids[i + 1 :]:
            co2, kw2, in2 = cluster_features[c2]
            shared_co = len(co1 & co2)
            shared_kw = len(kw1 & kw2)
            shared_in = len(in1 & in2)
            if (
                shared_co >= 3
                or (shared_co >= 2 and shared_kw >= 3 and shared_in >= 1)
                or (shared_co >= 2 and shared_kw >= 5)
            ):
                union(c1, c2)

    root_to_id: Dict[int, int] = {}
    next_id = 0
    new_ids = []
    for cid in df["cluster_id"].astype(int).tolist():
        root = find(int(cid))
        if root not in root_to_id:
            root_to_id[root] = next_id
            next_id += 1
        new_ids.append(root_to_id[root])
    out = df.copy()
    out["cluster_id"] = new_ids
    return out


def register_cluster_coauthors(
    coauthor_to_clusters: Dict[str, Set[int]], cluster_id: int, coauthor_set: Set[str]
) -> None:
    for co in coauthor_set:
        if co:
            coauthor_to_clusters.setdefault(co, set()).add(cluster_id)


def unregister_cluster_coauthors(
    coauthor_to_clusters: Dict[str, Set[int]], cluster_id: int, coauthor_set: Set[str]
) -> None:
    for co in coauthor_set:
        if co and co in coauthor_to_clusters:
            coauthor_to_clusters[co].discard(cluster_id)


def update_cluster_in_index(
    coauthor_to_clusters: Dict[str, Set[int]],
    cluster_id: int,
    old_profile: Dict | None,
    new_profile: Dict,
) -> None:
    if old_profile:
        unregister_cluster_coauthors(
            coauthor_to_clusters, cluster_id, old_profile.get("coauthor_set", set())
        )
    register_cluster_coauthors(
        coauthor_to_clusters, cluster_id, new_profile.get("coauthor_set", set())
    )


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


def create_enhanced_author_record_description(row: Dict[str, str]) -> str:
    """Create an enhanced text description with author-specific features."""
    parts = []
    def safe_text(value):
        if value is None or pd.isna(value):
            return ""
        if isinstance(value, float):
            if value != value:  # NaN
                return ""
            return str(value)
        return str(value)

    author = safe_text(row.get("author"))
    title = safe_text(row.get("title"))
    venue = safe_text(row.get("venue"))
    year = safe_text(row.get("year"))
    pubtype = safe_text(row.get("pubtype"))
    key = safe_text(row.get("key"))
    coauthors = row.get("coauthors") or []
    if isinstance(coauthors, str):
        coauthors = parse_pipe_list(coauthors)
    coauthor_count = row.get("coauthor_count")
    keywords = row.get("keywords") or []
    if isinstance(keywords, str):
        keywords = parse_pipe_list(keywords)
    institution = safe_text(row.get("institution"))
    
    # Extract venue code and co-authors from key (DBLP) or venue column (WhoIsWho)
    venue_code = extract_venue_from_key(key) if key and "/" in str(key) else venue_match_code(venue)
    coauthor_codes = extract_coauthors_from_key(key) if key and "/" in str(key) else []
    
    # Author name information
    if author:
        parts.append(f"Author: {author}")
        # Add normalized name for better matching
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
    
    # Co-author signature (important for disambiguation!)
    if coauthor_codes:
        parts.append(f"CoauthorSig: {','.join(coauthor_codes)}")

    # Actual co-authors from publication
    if coauthors:
        parts.append(f"Coauthors: {', '.join(coauthors[:10])}")
    if coauthor_count is not None and str(coauthor_count).strip() != "":
        parts.append(f"CoauthorCount: {coauthor_count}")

    if keywords:
        parts.append(f"Keywords: {', '.join(keywords[:8])}")

    if institution:
        parts.append(f"Institution: {institution[:100]}")
    
    return " | ".join(parts)


def create_cluster_profile(records_df: pd.DataFrame, embeddings: np.ndarray, indices: List[int]) -> Dict[str, any]:
    """
    Create a cluster profile from multiple records using centroids and aggregated features.
    This fixes the representation drift problem.
    """
    if len(indices) == 0:
        return None
    
    # Compute centroid embedding
    cluster_embeddings = embeddings[indices]
    centroid = np.mean(cluster_embeddings, axis=0)
    
    # Aggregate features
    cluster_records = records_df.iloc[indices]
    
    # Extract common features
    years = cluster_records['year'].dropna().tolist()
    temporal = compute_temporal_span(years)
    
    venues = cluster_records['venue'].dropna().tolist()
    venue_counts = Counter(venues)
    top_venues = [v for v, c in venue_counts.most_common(3)]
    
    # Extract venue codes / tokens
    venue_codes = []
    venue_tokens: Set[str] = set()
    for _, vrow in cluster_records.iterrows():
        v = vrow.get("venue")
        if v and not pd.isna(v):
            venue_tokens.update(normalize_venue_tokens(str(v)))
        key = vrow.get("key")
        if key and not pd.isna(key) and "/" in str(key):
            code = extract_venue_from_key(key)
            if code:
                venue_codes.append(code)
        elif v and not pd.isna(v):
            code = venue_match_code(str(v))
            if code:
                venue_codes.append(code)
    venue_code_counts = Counter(venue_codes)
    top_venue_codes = [v for v, c in venue_code_counts.most_common(3)]
    
    # Co-author patterns (from keys) + actual coauthors (from data)
    coauthor_sigs = []
    for key in cluster_records['key'].dropna():
        sigs = extract_coauthors_from_key(key)
        coauthor_sigs.extend(sigs)
    coauthor_sig_counts = Counter(coauthor_sigs)
    top_coauthor_sigs = [c for c, cnt in coauthor_sig_counts.most_common(5)]

    coauthor_names = []
    if 'coauthors' in cluster_records.columns:
        for coauthor_list in cluster_records['coauthors'].dropna().tolist():
            if isinstance(coauthor_list, list):
                coauthor_names.extend(coauthor_list)
            elif isinstance(coauthor_list, str):
                coauthor_names.extend(parse_pipe_list(coauthor_list))
    coauthor_name_counts = Counter(coauthor_names)
    top_coauthors = [c for c, cnt in coauthor_name_counts.most_common(8)]
    coauthor_set = {normalize_author_name(c) for c in coauthor_names if c}

    keyword_names = []
    if "keywords" in cluster_records.columns:
        for kw_list in cluster_records["keywords"].dropna().tolist():
            if isinstance(kw_list, list):
                keyword_names.extend(str(k).lower().strip() for k in kw_list if k)
            elif isinstance(kw_list, str):
                keyword_names.extend(k.lower().strip() for k in parse_pipe_list(kw_list))
    keyword_set = {k for k in keyword_names if k}
    top_keywords = [k for k, _ in Counter(keyword_names).most_common(8)]

    institution_names = []
    if "institution" in cluster_records.columns:
        for ins in cluster_records["institution"].dropna().tolist():
            n = normalize_institution(ins)
            if n:
                institution_names.append(n)
    institution_set = set(institution_names)
    top_institutions = [i for i, _ in Counter(institution_names).most_common(3)]
    
    # Author names
    authors = cluster_records['author'].dropna().unique().tolist()
    author_norms = [normalize_author_name(a) for a in authors if a]
    author_last_names = [extract_author_name_parts(a)["last"].lower() for a in authors if a]
    
    return {
        "centroid": centroid,
        "size": len(indices),
        "years": temporal,
        "venues": top_venues,
        "venue_codes": top_venue_codes,
        "coauthors": top_coauthors,
        "coauthor_sigs": top_coauthor_sigs,
        "coauthor_set": coauthor_set,
        "keywords": top_keywords,
        "keyword_set": keyword_set,
        "venue_tokens": venue_tokens,
        "institutions": top_institutions,
        "institution_set": institution_set,
        "authors": authors,
        "author_norms": author_norms,
        "author_last_names": author_last_names,
        "indices": indices
    }


class OllamaAgent:
    def __init__(self, model_name, atomic_name, comparison_k, whoiswho_mode: bool = False):
        self.model_name = model_name
        self.whoiswho_mode = whoiswho_mode
        self.system_prompt = self.create_enhanced_system_prompt(atomic_name, comparison_k, whoiswho_mode)
        self.client = ollama.Client()

    def create_enhanced_system_prompt(self, atomic_name, comparison_k, whoiswho_mode: bool = False):
        display_name = atomic_name.replace("_", " ") if whoiswho_mode else atomic_name
        if whoiswho_mode:
            signal_block = """CRITICAL AUTHOR IDENTITY SIGNALS (in priority order):
1. **Coauthors**: Shared co-author names = VERY STRONG signal of same person
2. **Keywords**: Overlapping research keywords = strong signal
3. **Venue**: Same journal/conference series = moderate signal
4. **Institution**: Same affiliation = moderate signal
5. **Research topics**: Similar titles = moderate signal
6. **Temporal consistency**: Years within a plausible career span = baseline requirement

NOTE: Author IDs are opaque labels — do NOT match on Author field alone."""
            decision_block = """DECISION RULES:
- If input clearly belongs to an EXISTING cluster based on strong signals above:
    → Return: cluster_ID (the number)
- If input does NOT match any cluster (different person, different research area):
    → Return: -1
- When 2+ coauthors overlap with a cluster, return that cluster_id (merge)
- When 1 coauthor and 2+ keywords overlap, return that cluster_id
- Only return -1 when no cluster shares meaningful coauthor/keyword/institution overlap

RESPONSE FORMAT: <cluster_ID_or_-1><SPACE><brief_reason>

IMPORTANT: Prefer merging when coauthor or keyword evidence aligns. Do not split the same person across clusters.
Absolutely do not provide any extra text beyond the required format."""
        else:
            signal_block = """CRITICAL AUTHOR IDENTITY SIGNALS (in priority order):
1. **Co-author signatures (CoauthorSig)**: Same co-authors = VERY STRONG signal of same person
2. **Full author names (Author, LastName)**: Exact match = strong signal
3. **Venue codes (VenueCode)**: Same conference/journal series = strong signal  
4. **Research topics**: Similar keywords in titles = moderate signal
5. **Temporal consistency**: Years within career span = baseline requirement
6. **Publication venues**: Consistent venues = moderate signal"""
            decision_block = """DECISION RULES:
- If input clearly belongs to an EXISTING cluster based on strong signals above:
    → Return: cluster_ID (the number)
- If input does NOT match any cluster (different person, different research area):
    → Return: -1
- When uncertain or weak signals: Return -1 (be conservative)

RESPONSE FORMAT: <cluster_ID_or_-1><SPACE><brief_reason>

IMPORTANT: Only match if multiple strong signals align. Single weak signal is not enough.
Absolutely do not provide any extra text beyond the required format."""

        return f"""You are an expert author disambiguation agent for the atomic name "{display_name}".

TASK: Determine if an input publication belongs to the same author as existing author clusters.

INPUT:
1. input_author_record: A publication with metadata (title, venue, year, coauthors, keywords, institution)
2. comparison_clusters: Dictionary of cluster_ID -> cluster_profile showing existing author profiles

{signal_block}

{decision_block}"""

    def ollama_chat(self, user_message):
        try:
            response = self.client.chat(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": user_message}
                ]
            )
            return response['message']['content']
        except Exception as e:
            print(f"Ollama error: {e}")
            return "-1 Error in LLM call"


def embed_texts(texts, embedder):
    embeddings = embedder.encode(texts, convert_to_numpy=True)
    return embeddings.astype('float32')


def format_cluster_profile_for_llm(cluster_id: int, profile: Dict, top_record_desc: str) -> str:
    """Format cluster profile as a concise string for LLM."""
    parts = []
    
    # Size
    parts.append(f"Size: {profile['size']} papers")
    
    # Years
    if profile['years']['min']:
        parts.append(f"Years: {profile['years']['min']}-{profile['years']['max']}")
    
    # Top venues
    if profile['venues']:
        parts.append(f"Venues: {', '.join(profile['venues'][:2])}")
    
    # Venue codes
    if profile['venue_codes']:
        parts.append(f"VenueCodes: {', '.join(profile['venue_codes'][:3])}")
    
    # Co-author signatures (CRITICAL!)
    if profile.get('coauthor_sigs'):
        parts.append(f"CoauthorSigs: {', '.join(profile['coauthor_sigs'][:3])}")

    # Actual co-author names
    if profile.get('coauthors'):
        parts.append(f"Coauthors: {', '.join(profile['coauthors'][:3])}")

    if profile.get('keywords'):
        parts.append(f"Keywords: {', '.join(profile['keywords'][:5])}")
    
    # Author names
    if profile['authors']:
        parts.append(f"Authors: {', '.join(profile['authors'][:2])}")
    
    # Example publication
    parts.append(f"ExamplePub: {top_record_desc}")
    
    return " | ".join(parts)


def sanitize_filename_part(value: str) -> str:
    value = re.sub(r"[^\w\s-]", "", value.strip())
    value = re.sub(r"\s+", "_", value)
    return value or "unknown"


def musescorer_checkpoint_path(output_dir: str, llm_model: str, k: int) -> str:
    safe_model = sanitize_filename_part(llm_model)
    return os.path.join(output_dir, f"musescorer_{safe_model}_k{k}.ckpt.json")


def load_musescorer_checkpoint(path: str) -> dict:
    if not path or not os.path.isfile(path):
        return {"completed": [], "outputs": {}}
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    data.setdefault("completed", [])
    data.setdefault("outputs", {})
    return data


def save_musescorer_checkpoint(path: str, data: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def filter_atomic_names(
    atomic_names: List[str],
    names_file: str | None = None,
    name_from: int | None = None,
    name_to: int | None = None,
) -> List[str]:
    if names_file:
        with open(names_file, "r", encoding="utf-8") as f:
            wanted = {line.strip() for line in f if line.strip()}
        return [n for n in atomic_names if n in wanted]
    if name_from is not None or name_to is not None:
        start = name_from if name_from is not None else 0
        end = name_to if name_to is not None else len(atomic_names) - 1
        return atomic_names[start : end + 1]
    return atomic_names


def run_improved_musescorer(
    csv_path,
    atomic_name,
    comparison_k=15,
    llm_model="mistral",
    log_every=50,
    output_dir=".",
):
    """
    Run improved MuseScorer with:
    - FAISS vector database
    - Author-specific features
    - Centroid-based cluster representations
    - Enhanced LLM prompts
    """
    
    print(f"\n{'='*70}")
    print(f"IMPROVED MUSESCORER v2.0 - FAISS + Author Features")
    print(f"{'='*70}\n")
    
    # Load data
    print(f"Loading data for '{atomic_name}'...")
    df_all = pd.read_csv(csv_path)
    df = df_all[df_all['atomic_name'] == atomic_name].reset_index(drop=True)
    
    if len(df) == 0:
        print(f"No records found for {atomic_name}")
        return None, 0
    
    print(f"Loaded {len(df)} records")
    print(f"Unique authors (ground truth): {df['author'].nunique()}")

    whoiswho_mode = is_whoiswho_dataframe(df) or is_whoiswho_dataframe(df_all)
    if whoiswho_mode:
        print("Dataset mode: WhoIsWho (coauthor/keyword/venue signals)")
    
    # Ensure pub_id
    if 'pub_id' not in df.columns:
        df['pub_id'] = df.apply(generate_pub_id, axis=1)
    
    # Co-authors: from CSV (WhoIsWho) or grouped by publication key (DBLP)
    if whoiswho_mode and "coauthors" in df.columns:
        df["coauthors"] = df["coauthors"].apply(parse_pipe_list)
    else:
        key_to_authors = {}
        if 'key' in df_all.columns and 'author' in df_all.columns:
            key_groups = df_all[['key', 'author']].dropna().groupby('key')['author'].apply(list)
            key_to_authors = key_groups.to_dict()

        def build_coauthors(row):
            key = row.get('key')
            author = row.get('author')
            if not key or pd.isna(key):
                return []
            authors = key_to_authors.get(key, [])
            if not authors:
                return []
            author_norm = normalize_author_name(author)
            coauthors = [a for a in authors if normalize_author_name(a) != author_norm]
            seen = set()
            uniq = []
            for a in coauthors:
                if a not in seen:
                    uniq.append(a)
                    seen.add(a)
            return uniq

        df['coauthors'] = df.apply(build_coauthors, axis=1)

    if "keywords" in df.columns:
        df["keywords"] = df["keywords"].apply(parse_pipe_list)
    else:
        df["keywords"] = [[] for _ in range(len(df))]

    if "institution" in df.columns:
        df["institution_norm"] = df["institution"].apply(normalize_institution)
    else:
        df["institution_norm"] = ""

    df['coauthor_count'] = df['coauthors'].apply(lambda lst: len(lst) if isinstance(lst, list) else 0)
    if whoiswho_mode:
        df['venue_code'] = df['venue'].apply(venue_match_code)
    else:
        df['venue_code'] = df['key'].apply(extract_venue_from_key)

    # Create enhanced descriptions with author-specific features
    print("\nCreating enhanced descriptions with author-specific features...")
    df['description'] = df.apply(lambda row: create_enhanced_author_record_description(row.to_dict()), axis=1)
    
    # Load embedding model
    print("Loading embedding model...")
    embedder = SentenceTransformer('all-mpnet-base-v2')
    
    # Embed all records
    print("Generating semantic embeddings...")
    embeddings = embed_texts(df['description'].tolist(), embedder)
    embedding_dim = embeddings.shape[1]
    
    # Build FAISS index
    print(f"\nBuilding FAISS index for efficient top-K retrieval (K={comparison_k})...")
    index = faiss.IndexFlatIP(embedding_dim)  # Inner Product (cosine similarity with normalized vectors)
    # Normalize embeddings for cosine similarity
    faiss.normalize_L2(embeddings)
    index.add(embeddings)
    print(f"FAISS index built with {index.ntotal} vectors")
    
    # Initialize LLM agent
    agent = OllamaAgent(llm_model, atomic_name, comparison_k, whoiswho_mode=whoiswho_mode)
    
    # Cluster management
    clusters = {}  # cluster_id -> cluster_profile
    pub_id_to_cluster = {}  # pub_id -> cluster_id
    coauthor_to_clusters: Dict[str, Set[int]] = {}
    next_cluster_id = 0

    def add_new_cluster(record_idx: int) -> int:
        nonlocal next_cluster_id
        cid = next_cluster_id
        profile = create_cluster_profile(df, embeddings, [record_idx])
        register_cluster_coauthors(coauthor_to_clusters, cid, profile.get("coauthor_set", set()))
        clusters[cid] = profile
        next_cluster_id += 1
        return cid

    def merge_into_cluster(cluster_id: int, record_idx: int) -> None:
        old_profile = clusters[cluster_id]
        new_indices = old_profile["indices"] + [record_idx]
        new_profile = create_cluster_profile(df, embeddings, new_indices)
        update_cluster_in_index(coauthor_to_clusters, cluster_id, old_profile, new_profile)
        clusters[cluster_id] = new_profile
    
    start_time = time.time()
    
    # Process each record sequentially
    print(f"\nProcessing {len(df)} records with LLM-guided clustering...")
    if log_every and log_every > 0:
        print(f"Progress log: every {log_every} records")
    pbar = tqdm(range(len(df)), desc="Annotating", mininterval=1, dynamic_ncols=True)
    year_threshold = 15 if whoiswho_mode else 7
    gating_threshold = 1 if whoiswho_mode else 2
    for idx in pbar:
        pub_id = df.iloc[idx]['pub_id']
        input_desc = df.iloc[idx]['description']
        input_embedding = embeddings[idx:idx+1]
        input_author = df.iloc[idx]['author']
        input_year = df.iloc[idx]['year']
        input_venue = df.iloc[idx].get('venue', '')
        input_venue_code = df.iloc[idx]['venue_code']
        input_coauthors = df.iloc[idx]['coauthors'] if 'coauthors' in df.columns else []
        input_keywords = df.iloc[idx]['keywords'] if 'keywords' in df.columns else []
        input_institution = df.iloc[idx].get('institution_norm', '') or ''
        input_coauthor_set = {
            normalize_author_name(c) for c in input_coauthors if isinstance(input_coauthors, list)
        }
        input_keyword_set = {
            str(k).lower().strip() for k in input_keywords if isinstance(input_keywords, list) and k
        }
        input_venue_tokens = normalize_venue_tokens(str(input_venue) if input_venue is not None else "")
        input_author_parts = extract_author_name_parts(input_author)
        
        # Find K+1 nearest neighbors using FAISS (including self)
        k_search = min(comparison_k + 1, len(df))
        distances, indices = index.search(input_embedding, k_search)
        neighbor_indices = [i for i in indices[0] if i != idx][:comparison_k]
        
        # Find which neighbors belong to existing clusters
        existing_clusters_nearby = {}
        for neighbor_idx in neighbor_indices:
            neighbor_pub_id = df.iloc[neighbor_idx]['pub_id']
            if neighbor_pub_id in pub_id_to_cluster:
                cluster_id = pub_id_to_cluster[neighbor_pub_id]
                if cluster_id not in existing_clusters_nearby:
                    existing_clusters_nearby[cluster_id] = cluster_id

        # WhoIsWho: also pull clusters sharing coauthors (not only FAISS neighbors)
        if whoiswho_mode and input_coauthor_set:
            for co in input_coauthor_set:
                for cluster_id in coauthor_to_clusters.get(co, set()):
                    if cluster_id in clusters:
                        existing_clusters_nearby[cluster_id] = cluster_id
        
        # If no existing clusters nearby, create new cluster
        if not existing_clusters_nearby:
            pub_id_to_cluster[pub_id] = add_new_cluster(idx)
            continue

        # Temporal filtering: discard clusters far outside the year range
        filtered_clusters = {}
        for cluster_id in existing_clusters_nearby:
            profile = clusters[cluster_id]
            years = profile.get('years', {})
            if input_year and not pd.isna(input_year) and years.get('min') is not None:
                try:
                    year_int = int(input_year)
                    min_year = int(years.get('min'))
                    max_year = int(years.get('max'))
                    if year_int < min_year - year_threshold or year_int > max_year + year_threshold:
                        continue
                except Exception:
                    pass
            filtered_clusters[cluster_id] = cluster_id

        if not filtered_clusters:
            pub_id_to_cluster[pub_id] = add_new_cluster(idx)
            continue

        # WhoIsWho: auto-merge on very strong metadata match (skip LLM)
        if whoiswho_mode:
            best_auto = None
            best_auto_score = 0
            for cluster_id in filtered_clusters:
                profile = clusters[cluster_id]
                score = 0
                co_inter = input_coauthor_set.intersection(profile.get("coauthor_set", set()))
                if len(co_inter) >= 2:
                    score += 4
                elif len(co_inter) == 1:
                    score += 1
                kw_inter = input_keyword_set.intersection(profile.get("keyword_set", set()))
                if len(kw_inter) >= 3:
                    score += 3
                elif len(kw_inter) >= 1:
                    score += 1
                if input_institution and input_institution in profile.get("institution_set", set()):
                    score += 2
                if input_venue_tokens and profile.get("venue_tokens"):
                    if len(input_venue_tokens.intersection(profile["venue_tokens"])) >= 2:
                        score += 2
                    elif len(input_venue_tokens.intersection(profile["venue_tokens"])) >= 1:
                        score += 1
                if score > best_auto_score:
                    best_auto_score = score
                    best_auto = cluster_id
            if best_auto is not None and best_auto_score >= 4:
                pub_id_to_cluster[pub_id] = best_auto
                merge_into_cluster(best_auto, idx)
                continue

        # LLM gating: WhoIsWho uses coauthor/keyword/venue; DBLP uses name/coauthor/venue-code
        strong_candidates = {}
        for cluster_id in filtered_clusters:
            profile = clusters[cluster_id]
            signals = 0

            if not whoiswho_mode:
                # Name signal (DBLP display names)
                input_norm = normalize_author_name(input_author)
                input_last = (input_author_parts.get("last") or "").lower()
                if input_norm and input_norm in profile.get("author_norms", []):
                    signals += 1
                elif input_last and input_last in profile.get("author_last_names", []):
                    signals += 1

            # Co-author overlap signal
            cluster_coauthor_set = profile.get("coauthor_set", set())
            if input_coauthor_set and cluster_coauthor_set:
                inter = input_coauthor_set.intersection(cluster_coauthor_set)
                union = input_coauthor_set.union(cluster_coauthor_set)
                jaccard = len(inter) / len(union) if union else 0
                if len(inter) > 0 or jaccard >= 0.15:
                    signals += 1

            # Keyword overlap (WhoIsWho)
            cluster_keyword_set = profile.get("keyword_set", set())
            if input_keyword_set and cluster_keyword_set:
                kw_inter = input_keyword_set.intersection(cluster_keyword_set)
                if len(kw_inter) >= 2 or (len(kw_inter) >= 1 and len(input_keyword_set) <= 4):
                    signals += 1

            # Venue signal
            if input_venue_code and input_venue_code in profile.get("venue_codes", []):
                signals += 1
            elif whoiswho_mode and input_venue_tokens:
                cluster_vt = profile.get("venue_tokens", set())
                if cluster_vt and len(input_venue_tokens.intersection(cluster_vt)) >= 1:
                    signals += 1

            if whoiswho_mode and input_institution:
                if input_institution in profile.get("institution_set", set()):
                    signals += 1

            if signals >= gating_threshold:
                strong_candidates[cluster_id] = cluster_id

        if not strong_candidates:
            pub_id_to_cluster[pub_id] = add_new_cluster(idx)
            continue
        
        # Build comparison dict with cluster profiles
        comparison_dict = {}
        for cluster_id in strong_candidates:
            profile = clusters[cluster_id]
            # Use the first record in cluster as example
            example_idx = profile['indices'][0]
            example_desc = df.iloc[example_idx]['description']
            profile_str = format_cluster_profile_for_llm(cluster_id, profile, example_desc)
            comparison_dict[cluster_id] = profile_str
        
        # Ask LLM
        user_message = f"""input_author_record: {input_desc}

comparison_clusters: {json.dumps(comparison_dict, ensure_ascii=False)}

Your annotation:"""
        
        response = agent.ollama_chat(user_message)
        
        # Parse response
        match = re.match(r'^(-?\d+)', response.strip())
        if match:
            annotation_id = int(match.group(1))
            if annotation_id == -1 and whoiswho_mode and strong_candidates:
                best_fb = None
                best_fb_co = 0
                for cid in strong_candidates:
                    inter = input_coauthor_set.intersection(
                        clusters[cid].get("coauthor_set", set())
                    )
                    if len(inter) > best_fb_co:
                        best_fb_co = len(inter)
                        best_fb = cid
                if best_fb is not None and (
                    best_fb_co >= 2 or (best_fb_co >= 1 and len(strong_candidates) == 1)
                ):
                    annotation_id = best_fb
            if annotation_id == -1:
                pub_id_to_cluster[pub_id] = add_new_cluster(idx)
            elif annotation_id in strong_candidates:
                pub_id_to_cluster[pub_id] = annotation_id
                merge_into_cluster(annotation_id, idx)
            else:
                pub_id_to_cluster[pub_id] = add_new_cluster(idx)
        else:
            pub_id_to_cluster[pub_id] = add_new_cluster(idx)

        if log_every and log_every > 0 and (idx + 1) % log_every == 0:
            elapsed = time.time() - start_time
            rate = (idx + 1) / elapsed if elapsed > 0 else 0
            tqdm.write(
                f"[progress] {idx + 1}/{len(df)} "
                f"({(idx + 1) / len(df) * 100:.1f}%) "
                f"| clusters={len(clusters)} "
                f"| elapsed={elapsed/60:.1f}m "
                f"| rate={rate:.2f}/s"
            )
    
    elapsed_time = time.time() - start_time
    
    # Assign clusters to dataframe
    df['cluster_id'] = df['pub_id'].map(pub_id_to_cluster)

    pre_merge_clusters = df['cluster_id'].nunique()
    if whoiswho_mode and os.environ.get("MUSESCORER_WHOISWHO_POSTMERGE", "0") == "1":
        df = whoiswho_postmerge_dataframe(df)
        if df['cluster_id'].nunique() < pre_merge_clusters:
            print(
                f"WhoIsWho post-merge: {pre_merge_clusters} -> {df['cluster_id'].nunique()} clusters"
            )
    
    # Save results
    safe_name = sanitize_filename_part(atomic_name)
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, f"{safe_name}_improved_faiss_k{comparison_k}.csv")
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
    
    # Cluster size distribution
    cluster_sizes = df.groupby('cluster_id').size()
    print(f"\nCluster size distribution:")
    print(f"  Singletons (size=1): {sum(cluster_sizes == 1)}")
    print(f"  Small (2-3): {sum((cluster_sizes >= 2) & (cluster_sizes <= 3))}")
    print(f"  Medium (4-10): {sum((cluster_sizes >= 4) & (cluster_sizes <= 10))}")
    print(f"  Large (>10): {sum(cluster_sizes > 10)}")
    
    return output_file, elapsed_time


def run_improved_musescorer_all(
    csv_path,
    comparison_k=15,
    llm_model="mistral",
    log_every=50,
    output_dir=".",
    checkpoint_path: str | None = None,
    resume: bool = False,
    fresh: bool = False,
    names_file: str | None = None,
    name_from: int | None = None,
    name_to: int | None = None,
):
    print(f"\n{'='*70}")
    print("IMPROVED MUSESCORER v2.0 - RUN ALL ATOMIC NAMES")
    print(f"{'='*70}\n")

    os.makedirs(output_dir, exist_ok=True)
    ckpt_path = checkpoint_path or musescorer_checkpoint_path(output_dir, llm_model, comparison_k)
    if fresh and os.path.isfile(ckpt_path):
        os.remove(ckpt_path)

    ckpt = load_musescorer_checkpoint(ckpt_path) if resume else {"completed": [], "outputs": {}}
    completed_set = set(ckpt.get("completed") or [])

    df = pd.read_csv(csv_path)
    if "atomic_name" not in df.columns:
        print("Error: 'atomic_name' column not found in input CSV.")
        return []

    atomic_names = sorted(df["atomic_name"].dropna().unique().tolist())
    atomic_names = filter_atomic_names(atomic_names, names_file, name_from, name_to)
    if not atomic_names:
        print("No atomic names to process after filtering.")
        return []

    print(f"Processing {len(atomic_names)} atomic name(s); output_dir={output_dir}")

    results = []
    for name in atomic_names:
        safe = sanitize_filename_part(name)
        expected_out = os.path.join(output_dir, f"{safe}_improved_faiss_k{comparison_k}.csv")
        if resume and name in completed_set and os.path.isfile(expected_out):
            print(f"[skip] {name} (checkpoint)")
            results.append((name, expected_out, 0.0))
            continue

        output_file, elapsed_time = run_improved_musescorer(
            csv_path,
            name,
            comparison_k=comparison_k,
            llm_model=llm_model,
            log_every=log_every,
            output_dir=output_dir,
        )
        if output_file:
            ckpt.setdefault("completed", [])
            ckpt.setdefault("outputs", {})
            if name not in ckpt["completed"]:
                ckpt["completed"].append(name)
            ckpt["outputs"][name] = output_file
            save_musescorer_checkpoint(ckpt_path, ckpt)
            results.append((name, output_file, elapsed_time))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Improved MuseScorer with enhanced features")
    parser.add_argument("--csv", required=True, help="Input CSV file")
    parser.add_argument("--name", help="Atomic name to disambiguate")
    parser.add_argument("--k", type=int, default=15, help="K value for KNN (default: 15)")
    parser.add_argument("--llm", default="mistral", help="Ollama model name")
    parser.add_argument("--all", action="store_true", help="Run on all atomic names in the CSV")
    parser.add_argument("--log-every", type=int, default=50, help="Print progress every N records (0 to disable)")
    parser.add_argument("--output-dir", default=".", help="Directory for output CSV files")
    parser.add_argument("--checkpoint", default=None, help="Checkpoint JSON (default: <output-dir>/musescorer_<model>_k<K>.ckpt.json)")
    parser.add_argument("--resume", action="store_true", help="Skip atomic names already in checkpoint")
    parser.add_argument("--fresh", action="store_true", help="Delete checkpoint before running")
    parser.add_argument("--names-file", default=None, help="File with one atomic_name per line (HPC job array)")
    parser.add_argument("--name-from", type=int, default=None, help="Start index in sorted atomic names (inclusive)")
    parser.add_argument("--name-to", type=int, default=None, help="End index in sorted atomic names (inclusive)")
    
    args = parser.parse_args()
    
    if args.all:
        results = run_improved_musescorer_all(
            args.csv,
            comparison_k=args.k,
            llm_model=args.llm,
            log_every=args.log_every,
            output_dir=args.output_dir,
            checkpoint_path=args.checkpoint,
            resume=args.resume,
            fresh=args.fresh,
            names_file=args.names_file,
            name_from=args.name_from,
            name_to=args.name_to,
        )
        if results:
            print("\n[SUCCESS] Complete! Output files:")
            for name, output_file, _ in results:
                print(f"  {name}: {output_file}")
    else:
        if not args.name:
            parser.error("--name is required unless --all is set")
        output_file, elapsed_time = run_improved_musescorer(
            args.csv,
            args.name,
            comparison_k=args.k,
            llm_model=args.llm,
            log_every=args.log_every,
            output_dir=args.output_dir,
        )
        print(f"\n[SUCCESS] Complete! Output saved to: {output_file}")

