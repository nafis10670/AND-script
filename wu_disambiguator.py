#!/usr/bin/env python3
"""
Wu et al. (2019) Author Disambiguation — Replication
=====================================================
Replicates the hybrid graph-based author disambiguation method described in:

    Wu, Wang & Evans (2019). "Large teams develop and small teams disrupt
    science and technology." Nature, 566, 378–382.
    https://doi.org/10.1038/s41586-019-0941-9

Method (Methods section, "Dataset of name-disambiguated WOS scholars"):
  1. For each unique atomic name (first-initial + last-name), construct a
     network of papers connected by a similarity measure considering:
       - shared co-authors  (Jaccard)
       - shared references  (Jaccard)
       - co-citations       (normalized count)
  2. Disconnected components of this network = distinct author identities.
  3. Merge disconnected clusters that share institution metadata
     (semi-supervised step from Schulz et al. 2014).

Usage:
    # Run on small dev set (requires v18_index_30.pkl):
    python wu_disambiguator.py --csv dblp_data/dblp_subset_30_atomic.csv \\
                               --index v18_index_30.pkl

    # Run on full dataset (requires v18_index.pkl):
    python wu_disambiguator.py --csv dblp_data/dblp_subset.csv \\
                               --index v18_index.pkl

    # Threshold sweep for tuning:
    python wu_disambiguator.py --csv dblp_data/dblp_subset_30_atomic.csv \\
                               --index v18_index_30.pkl --sweep

    # Single atomic name:
    python wu_disambiguator.py --csv dblp_data/dblp_subset_30_atomic.csv \\
                               --index v18_index_30.pkl --name "Y Zhang"
"""

import argparse
import hashlib
import os
import pickle
import re
import time
from collections import defaultdict
from itertools import combinations
from typing import Dict, List, Optional, Set, Tuple

import networkx as nx
import pandas as pd
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Similarity weights (co-author dominates per Schulz et al. 2014)
# ---------------------------------------------------------------------------
W_COAUTHOR   = 0.5
W_REFERENCE  = 0.3
W_COCITATION = 0.2

DEFAULT_THETA = 0.1          # Edge threshold — tune with --sweep
COCITATION_NORM = 10.0       # Divisor to normalise co-citation count to [0,1]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def generate_pub_id(row: dict) -> str:
    """Deterministic ID from title + year + venue (matches muse_scorer_improved.py)."""
    def safe(v):
        if v is None or (isinstance(v, float) and v != v):
            return ""
        s = str(v).strip()
        return s[:-2] if s.endswith(".0") else s

    text = f'{safe(row.get("title"))}||{safe(row.get("year"))}||{safe(row.get("venue"))}'
    return hashlib.md5(text.encode("utf-8")).hexdigest()[:16]


def normalize_name(name: str) -> str:
    """Lowercase, remove punctuation, collapse spaces."""
    if not name:
        return ""
    name = re.sub(r"[^\w\s-]", "", str(name).lower())
    return " ".join(name.split())


def normalize_doi(doi_str: str) -> str:
    """Strip URL prefix."""
    if not doi_str:
        return ""
    return re.sub(r"^https?://doi\.org/", "", str(doi_str).strip().lower())


# ---------------------------------------------------------------------------
# Phase 2: Load enrichment index and enrich the DBLP dataframe
# ---------------------------------------------------------------------------

def load_index(pkl_path: str) -> Tuple[dict, dict]:
    """Load key_to_v18 and cited_by from the pickle built by stream_v18_index.py."""
    print(f"Loading V18 index from: {pkl_path}")
    with open(pkl_path, "rb") as f:
        payload = pickle.load(f)
    key_to_v18 = payload["key_to_v18"]
    cited_by   = payload["cited_by"]
    print(f"  key_to_v18 entries : {len(key_to_v18):,}")
    print(f"  cited_by entries   : {len(cited_by):,}")
    return key_to_v18, cited_by


def enrich_dataframe(df_all: pd.DataFrame, key_to_v18: dict) -> pd.DataFrame:
    """
    Join V18 data onto the DBLP dataframe to add:
        aminer_id    : str  (AMiner paper ID)
        references   : list of aminer_ids cited by this paper
        institution  : str  (author's organisation from V18)

    Uses vectorised pandas operations (no iterrows) for performance on large CSVs.
    Falls back to DOI-based matching when DBLP key is absent from index.
    """
    print("\nEnriching DBLP dataframe with V18 data ...")

    # Split index into key-based and DOI-based lookups
    key_direct = {k: v for k, v in key_to_v18.items() if not k.startswith("__doi__")}
    doi_to_v18 = {v["doi"]: v for k, v in key_to_v18.items() if k.startswith("__doi__")}

    # Flat lookup tables for vectorised map()
    key_to_aid  = {k: v["aminer_id"]  for k, v in key_direct.items()}
    key_to_refs = {k: v["references"] for k, v in key_direct.items()}
    key_to_orgs = {k: v.get("author_orgs", {}) for k, v in key_direct.items()}

    doi_to_aid  = {doi: v["aminer_id"]  for doi, v in doi_to_v18.items()}
    doi_to_refs = {doi: v["references"] for doi, v in doi_to_v18.items()}
    doi_to_orgs = {doi: v.get("author_orgs", {}) for doi, v in doi_to_v18.items()}

    df_all = df_all.copy()
    keys   = df_all["key"].fillna("").astype(str).str.strip()
    dois   = df_all["ee"].fillna("").astype(str).apply(normalize_doi)

    # --- aminer_id ---
    aid_by_key = keys.map(key_to_aid)
    aid_by_doi = dois.map(doi_to_aid)
    df_all["aminer_id"] = aid_by_key.where(aid_by_key.notna(), aid_by_doi).fillna("")

    # --- references ---
    ref_by_key = keys.map(key_to_refs)
    ref_by_doi = dois.map(doi_to_refs)
    df_all["references"] = ref_by_key.where(ref_by_key.notna(), ref_by_doi).apply(
        lambda x: x if isinstance(x, list) else []
    )

    # --- institution (requires per-row author name lookup within author_orgs dict) ---
    orgs_by_key = keys.map(key_to_orgs)
    orgs_by_doi = dois.map(doi_to_orgs)
    orgs_series = orgs_by_key.where(orgs_by_key.notna(), orgs_by_doi)

    authors_lower = df_all["author"].fillna("").astype(str).str.lower()
    authors_norm  = authors_lower.apply(normalize_name)

    def _get_inst(row_tuple):
        orgs, al, an = row_tuple
        if not isinstance(orgs, dict):
            return ""
        return orgs.get(al) or orgs.get(an) or ""

    df_all["institution"] = list(map(
        _get_inst,
        zip(orgs_series, authors_lower, authors_norm)
    ))

    # --- stats ---
    hit_key = aid_by_key.notna().sum()
    hit_doi = (aid_by_key.isna() & aid_by_doi.notna()).sum()
    miss    = df_all["aminer_id"].eq("").sum()
    print(f"  Matched by key  : {hit_key:,}")
    print(f"  Matched by DOI  : {hit_doi:,}")
    print(f"  No V18 match    : {miss:,}")

    # --- co-authors (same logic as muse_scorer_improved.py) ---
    key_to_authors = (
        df_all[["key", "author"]]
        .dropna()
        .groupby("key")["author"]
        .apply(list)
        .to_dict()
    )

    def build_coauthors(row):
        k      = row.get("key")
        author = row.get("author")
        if not k or pd.isna(k):
            return []
        authors     = key_to_authors.get(k, [])
        author_norm = normalize_name(author)
        seen, uniq  = set(), []
        for a in authors:
            if normalize_name(a) != author_norm and a not in seen:
                uniq.append(a)
                seen.add(a)
        return uniq

    df_all["coauthors"] = df_all.apply(build_coauthors, axis=1)

    return df_all


# ---------------------------------------------------------------------------
# Phase 3: Similarity function + graph construction
# ---------------------------------------------------------------------------

def compute_similarity(
    pa: dict,
    pb: dict,
    cited_by: dict,
) -> float:
    """
    Combined similarity of two papers sharing the same atomic name.

    S = W_COAUTHOR * jaccard(coauthors)
      + W_REFERENCE * jaccard(references)
      + W_COCITATION * min(|cocitations| / COCITATION_NORM, 1)
    """
    # Signal 1: co-author Jaccard
    ca: Set[str] = set(pa.get("coauthors") or [])
    cb: Set[str] = set(pb.get("coauthors") or [])
    s1 = len(ca & cb) / len(ca | cb) if ca | cb else 0.0

    # Signal 2: reference Jaccard
    ra: Set[str] = set(pa.get("references") or [])
    rb: Set[str] = set(pb.get("references") or [])
    s2 = len(ra & rb) / len(ra | rb) if ra | rb else 0.0

    # Signal 3: co-citation count
    aid_a = pa.get("aminer_id", "")
    aid_b = pb.get("aminer_id", "")
    if aid_a and aid_b:
        citers_a = cited_by.get(aid_a, set())
        citers_b = cited_by.get(aid_b, set())
        s3 = min(len(citers_a & citers_b) / COCITATION_NORM, 1.0)
    else:
        s3 = 0.0

    return W_COAUTHOR * s1 + W_REFERENCE * s2 + W_COCITATION * s3


def build_similarity_graph(
    group_df: pd.DataFrame,
    cited_by: dict,
    theta: float,
    max_inv_size: int = 500,
) -> nx.Graph:
    """
    Build undirected graph; add edge between papers with similarity >= theta.

    Uses an inverted-index optimisation: only pairs that share at least one
    co-author, reference, or co-citer are evaluated. This reduces complexity
    from O(n²) to O(n * avg_neighbours), making large name groups (10k+ papers)
    tractable.

    max_inv_size: tokens (co-authors/references) appearing in more than this
    many papers within the group are skipped — they are too common to be
    discriminative and would explode the candidate-pair count.
    """
    G = nx.Graph()
    indices = list(group_df.index)
    G.add_nodes_from(indices)

    rows = {idx: group_df.loc[idx].to_dict() for idx in indices}

    # --- Inverted indices ---
    coauth_inv: Dict[str, List[int]] = defaultdict(list)   # coauthor  -> [idx,...]
    ref_inv:    Dict[str, List[int]] = defaultdict(list)   # reference -> [idx,...]
    cocite_inv: Dict[str, List[int]] = defaultdict(list)   # co-citer  -> [idx,...]

    for idx in indices:
        row = rows[idx]
        for ca in (row.get("coauthors") or []):
            coauth_inv[ca].append(idx)
        for ref in (row.get("references") or []):
            ref_inv[ref].append(idx)
        aid = row.get("aminer_id", "")
        if aid:
            for citer in cited_by.get(aid, set()):
                cocite_inv[citer].append(idx)

    # Collect candidate pairs — skip tokens that are too common (non-discriminative)
    candidate_pairs: Set[Tuple[int, int]] = set()
    for inv in (coauth_inv, ref_inv, cocite_inv):
        for token_indices in inv.values():
            n = len(token_indices)
            if n < 2 or n > max_inv_size:
                continue
            for a, b in combinations(token_indices, 2):
                candidate_pairs.add((min(a, b), max(a, b)))

    # Score only candidate pairs
    for i, j in candidate_pairs:
        score = compute_similarity(rows[i], rows[j], cited_by)
        if score >= theta:
            G.add_edge(i, j, weight=score)

    return G


# ---------------------------------------------------------------------------
# Phase 4: Institution-based Union-Find merge
# ---------------------------------------------------------------------------

class UnionFind:
    def __init__(self, elements):
        self.parent = {e: e for e in elements}
        self.rank   = {e: 0 for e in elements}

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, x, y):
        rx, ry = self.find(x), self.find(y)
        if rx == ry:
            return
        if self.rank[rx] < self.rank[ry]:
            rx, ry = ry, rx
        self.parent[ry] = rx
        if self.rank[rx] == self.rank[ry]:
            self.rank[rx] += 1


def merge_by_institution(
    components: List[Set],
    group_df: pd.DataFrame,
) -> List[Set]:
    """
    Merge connected components that share the same institution string.
    This is the semi-supervised step from Wu et al. (2019):
    'emails and institutions ... connect 72% of remaining papers'.
    """
    # Map each index to its component id
    idx_to_comp: Dict[int, int] = {}
    for comp_id, comp in enumerate(components):
        for idx in comp:
            idx_to_comp[idx] = comp_id

    uf = UnionFind(range(len(components)))

    # institution string -> set of component IDs
    inst_to_comps: Dict[str, Set[int]] = defaultdict(set)
    for idx, row in group_df.iterrows():
        inst = str(row.get("institution") or "").strip()
        if inst:
            comp_id = idx_to_comp.get(idx)
            if comp_id is not None:
                inst_to_comps[inst].add(comp_id)

    for inst, comp_ids in inst_to_comps.items():
        comp_list = list(comp_ids)
        for k in range(1, len(comp_list)):
            uf.union(comp_list[0], comp_list[k])

    # Rebuild components using merged labels
    merged: Dict[int, Set] = defaultdict(set)
    for comp_id, comp in enumerate(components):
        root = uf.find(comp_id)
        merged[root].update(comp)

    return list(merged.values())


# ---------------------------------------------------------------------------
# Core disambiguation loop
# ---------------------------------------------------------------------------

def disambiguate_name(
    atomic_name: str,
    group_df: pd.DataFrame,
    cited_by: dict,
    theta: float,
    max_inv_size: int = 500,
) -> Dict[int, int]:
    """
    Run disambiguation for one atomic name.
    Returns {dataframe_index -> cluster_id}.
    """
    G = build_similarity_graph(group_df, cited_by, theta, max_inv_size=max_inv_size)
    components = list(nx.connected_components(G))

    # Institution merge (Phase 4)
    components = merge_by_institution(components, group_df)

    # Assign globally-unique cluster IDs (using atomic_name prefix for readability)
    index_to_cluster: Dict[int, int] = {}
    for comp_id, comp in enumerate(components):
        for idx in comp:
            index_to_cluster[idx] = comp_id

    return index_to_cluster


# ---------------------------------------------------------------------------
# Phase 5: Main entry point — run all names, save output CSV
# ---------------------------------------------------------------------------

MAX_INV_SIZE = 100   # Skip tokens appearing in > this many papers (non-discriminative)


def run_wu_disambiguator(
    csv_path: str,
    index_pkl: str,
    theta: float = DEFAULT_THETA,
    max_inv_size: int = MAX_INV_SIZE,
    atomic_name_filter: Optional[str] = None,
    out_path: Optional[str] = None,
) -> pd.DataFrame:

    print(f"\n{'='*70}")
    print(f"WU ET AL. (2019) AUTHOR DISAMBIGUATION  theta={theta}  max_inv_size={max_inv_size}")
    print(f"{'='*70}\n")

    # --- Load data ---
    print(f"Loading DBLP CSV: {csv_path}")
    df_all = pd.read_csv(csv_path, dtype=str)
    print(f"  {len(df_all):,} rows, {df_all['atomic_name'].nunique():,} atomic names")

    if atomic_name_filter:
        df_all = df_all[df_all["atomic_name"] == atomic_name_filter].reset_index(drop=True)
        print(f"  Filtered to '{atomic_name_filter}': {len(df_all):,} rows")
        if len(df_all) == 0:
            print("  ERROR: No rows found for that name.")
            return df_all

    # --- Load V18 index ---
    key_to_v18, cited_by = load_index(index_pkl)

    # --- Enrich ---
    df_all = enrich_dataframe(df_all, key_to_v18)

    # Add pub_id
    df_all["pub_id"] = df_all.apply(
        lambda r: generate_pub_id(r.to_dict()), axis=1
    )

    # --- Disambiguate per atomic name ---
    print("\nDisambiguating ...")
    t0 = time.time()

    all_cluster_ids = pd.Series(-1, index=df_all.index, dtype=int)
    atomic_names    = sorted(df_all["atomic_name"].dropna().unique())
    global_cluster_counter = 0  # Ensures integer IDs unique across all names

    for atomic_name in tqdm(atomic_names, desc="Names"):
        mask     = df_all["atomic_name"] == atomic_name
        group_df = df_all[mask]
        if len(group_df) == 0:
            continue

        idx_to_local = disambiguate_name(
            atomic_name, group_df, cited_by, theta, max_inv_size=max_inv_size
        )

        # Map local cluster IDs (0, 1, 2, ...) to globally unique integers
        local_max = max(idx_to_local.values(), default=-1)
        for df_idx, local_id in idx_to_local.items():
            all_cluster_ids.at[df_idx] = global_cluster_counter + local_id
        global_cluster_counter += local_max + 1

    elapsed = time.time() - t0
    df_all["cluster_id"] = all_cluster_ids

    # --- Summary ---
    n_clusters = df_all["cluster_id"].nunique()
    n_true     = df_all["author"].nunique()
    print(f"\n{'='*70}")
    print(f"RESULTS  (theta={theta})")
    print(f"{'='*70}")
    print(f"Records            : {len(df_all):,}")
    print(f"True authors       : {n_true:,}")
    print(f"Predicted clusters : {n_clusters:,}")
    print(f"Avg cluster size   : {len(df_all)/n_clusters:.2f}")
    print(f"Time               : {elapsed:.1f}s ({elapsed/60:.1f} min)")

    # Cluster size distribution
    sizes = df_all.groupby("cluster_id").size()
    print(f"\nCluster size distribution:")
    print(f"  Singletons  (1)   : {(sizes == 1).sum():,}")
    print(f"  Small       (2-3) : {((sizes >= 2) & (sizes <= 3)).sum():,}")
    print(f"  Medium      (4-10): {((sizes >= 4) & (sizes <= 10)).sum():,}")
    print(f"  Large       (>10) : {(sizes > 10).sum():,}")

    # --- Save output ---
    output_cols = [
        "atomic_name", "author", "pubtype", "year", "title",
        "venue", "key", "ee", "url", "pub_id", "cluster_id",
    ]
    output_cols = [c for c in output_cols if c in df_all.columns]

    if out_path is None:
        name_tag = (
            atomic_name_filter.replace(" ", "_") if atomic_name_filter else "all"
        )
        out_path = f"wu_clusters_{name_tag}_theta{theta}.csv"

    df_all[output_cols].to_csv(out_path, index=False)
    print(f"\nOutput saved to: {out_path}")

    return df_all


# ---------------------------------------------------------------------------
# Threshold sweep
# ---------------------------------------------------------------------------

def threshold_sweep(
    csv_path: str,
    index_pkl: str,
    thetas: List[float] = None,
):
    """
    Run disambiguation across multiple theta values and report clustering
    quality metrics using the same pairwise P/R/F1 as evaluate_clustering.py.
    """
    from sklearn.metrics import adjusted_rand_score, v_measure_score
    from collections import Counter

    if thetas is None:
        thetas = [0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3]

    def pairwise_prf(y_true, y_pred):
        def to_ids(labels):
            mapping = {u: i for i, u in enumerate(set(labels))}
            return [mapping[l] for l in labels]
        t_ids = to_ids(y_true)
        p_ids = to_ids(y_pred)
        def count_pairs(labels):
            return sum(c * (c-1) // 2 for c in Counter(labels).values())
        n_true_pairs = count_pairs(t_ids)
        n_pred_pairs = count_pairs(p_ids)
        tp = sum(c*(c-1)//2 for c in Counter(zip(t_ids, p_ids)).values())
        prec = tp / n_pred_pairs if n_pred_pairs else (1.0 if n_true_pairs == 0 else 0.0)
        rec  = tp / n_true_pairs if n_true_pairs else (1.0 if n_pred_pairs == 0 else 0.0)
        f1   = 2*prec*rec/(prec+rec) if prec+rec else 0.0
        return prec, rec, f1

    print(f"\n{'='*70}")
    print(f"THRESHOLD SWEEP on {csv_path}")
    print(f"{'='*70}")
    print(f"{'theta':>8}  {'Prec':>8}  {'Rec':>8}  {'F1':>8}  {'ARI':>8}  {'Clusters':>10}")
    print("-" * 65)

    best_f1, best_theta = -1, None

    for theta in thetas:
        df = run_wu_disambiguator(csv_path, index_pkl, theta=theta, max_inv_size=MAX_INV_SIZE, out_path=os.devnull)
        y_true = df["author"].fillna("").astype(str).tolist()
        y_pred = df["cluster_id"].fillna(-1).astype(int).tolist()
        prec, rec, f1 = pairwise_prf(y_true, y_pred)
        ari = adjusted_rand_score(y_true, y_pred)
        n_clust = df["cluster_id"].nunique()
        print(f"{theta:>8.3f}  {prec:>8.4f}  {rec:>8.4f}  {f1:>8.4f}  {ari:>8.4f}  {n_clust:>10,}")
        if f1 > best_f1:
            best_f1, best_theta = f1, theta

    print("-" * 65)
    print(f"Best theta = {best_theta}  (F1 = {best_f1:.4f})")
    return best_theta


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Wu et al. (2019) author disambiguation replication"
    )
    parser.add_argument(
        "--csv",
        required=True,
        help="DBLP subset CSV (dblp_data/dblp_subset.csv or dblp_subset_30_atomic.csv)",
    )
    parser.add_argument(
        "--index",
        default="v18_index.pkl",
        help="V18 enrichment index pickle (built by stream_v18_index.py)",
    )
    parser.add_argument(
        "--theta",
        type=float,
        default=DEFAULT_THETA,
        help=f"Similarity edge threshold (default: {DEFAULT_THETA})",
    )
    parser.add_argument(
        "--name",
        default=None,
        help="Run on a single atomic name only (e.g. 'Y Zhang')",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Output CSV path (auto-generated if not specified)",
    )
    parser.add_argument(
        "--max-inv-size",
        type=int,
        default=MAX_INV_SIZE,
        help=f"Max papers per inverted-index token (default: {MAX_INV_SIZE}). "
             "Tokens appearing in more papers are skipped as non-discriminative.",
    )
    parser.add_argument(
        "--sweep",
        action="store_true",
        help="Sweep theta values [0.05, 0.1, 0.15, 0.2, 0.3] and report metrics",
    )
    parser.add_argument(
        "--eval",
        action="store_true",
        help="Run evaluate_clustering.py on the output after disambiguation",
    )
    args = parser.parse_args()

    if not os.path.exists(args.index):
        print(f"ERROR: Index file not found: {args.index}")
        print("Run stream_v18_index.py first to build it.")
        return

    if args.sweep:
        threshold_sweep(args.csv, args.index)
        return

    df = run_wu_disambiguator(
        csv_path=args.csv,
        index_pkl=args.index,
        theta=args.theta,
        max_inv_size=args.max_inv_size,
        atomic_name_filter=args.name,
        out_path=args.out,
    )

    if args.eval and args.out:
        print(f"\nRunning evaluation on {args.out} ...")
        import subprocess, sys
        subprocess.run([sys.executable, "evaluate_clustering.py"], check=False)


if __name__ == "__main__":
    main()
