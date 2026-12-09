#!/usr/bin/env python3
"""
Wu et al. (2019)–style author disambiguation on **WhoIsWho (na-v3) train** data.

Without a citation index, signals are:
  - co-authors, keywords, institution (Jaccard each).

With `--citation-index` (from `whoiswho_fetch_citations.py`), OpenAlex / S2 references
and in-corpus co-citation are merged — closer to Wu et al. (co-author + references + co-citation).

Usage:
  python whoiswho_fetch_citations.py --train-author v3/train_author.json --train-pub v3/train_pub.json
  python whoiswho_wu_disambiguator.py --citation-index v3/whoiswho_citations.pkl ...

  python whoiswho_wu_disambiguator.py --train-author v3/train_author.json --train-pub v3/train_pub.json
  python whoiswho_wu_disambiguator.py ... --theta 0.15 --out whoiswho_clusters.csv
  python whoiswho_wu_disambiguator.py ... --sweep
  python whoiswho_wu_disambiguator.py ... --limit-names 5
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import re
import time
from collections import Counter, defaultdict
from itertools import combinations
from typing import Any, Dict, List, Optional, Set, Tuple

import networkx as nx
import pandas as pd
from tqdm import tqdm

# Weights — metadata only (no citation pickle)
W_COAUTHOR_META = 0.50
W_KEYWORD_META = 0.25
W_INST_META = 0.25

# Weights — with citation index (Wu-like + small keyword/inst)
W_COAUTHOR = 0.45
W_REFERENCE = 0.28
W_COCITATION = 0.17
W_KEYWORD = 0.05
W_INST = 0.05
COCITATION_NORM = 10.0

DEFAULT_THETA = 0.12
MAX_INV_SIZE = 100


def normalize_name(name: str) -> str:
    if not name:
        return ""
    name = re.sub(r"[^\w\s-]", "", str(name).lower())
    return " ".join(name.split())


def atomic_to_target(atomic_key: str) -> str:
    """WhoIsWho name key e.g. guanhua_du -> guanhua du."""
    return normalize_name(atomic_key.replace("_", " "))


def normalize_org_tokens(org: str) -> Set[str]:
    if not org or not str(org).strip():
        return set()
    s = re.sub(r"[^\w\s]+", " ", str(org).lower())
    toks = {t for t in s.split() if len(t) > 2}
    return toks


def focal_org_and_coauthors(
    pub: dict, atomic_key: str
) -> Tuple[str, List[str], Set[str], List[str], str]:
    """
    Returns:
      focal_org raw string,
      coauthor display names (excluding focal),
      keyword list (lowercased strings),
      venue string,
      year string
    """
    target = atomic_to_target(atomic_key)
    authors = pub.get("authors") or []
    focal_org = ""
    co_names: List[str] = []
    for a in authors:
        nm = (a.get("name") or "").strip()
        if normalize_name(nm) == target:
            focal_org = (a.get("org") or "").strip()
        else:
            if nm:
                co_names.append(nm)
    kws = [str(k).lower().strip() for k in (pub.get("keywords") or []) if k]
    venue = str(pub.get("venue") or "").strip()
    year = str(pub.get("year") or "").strip()
    return focal_org, co_names, kws, venue, year


def jaccard(a: Set[str], b: Set[str]) -> float:
    if not a and not b:
        return 0.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def compute_similarity_whoiswho(
    pa: dict,
    pb: dict,
    cited_by: Optional[Dict[str, Set[str]]] = None,
) -> float:
    ca = set(pa.get("coauthors") or [])
    cb = set(pb.get("coauthors") or [])
    s_co = jaccard(ca, cb)

    ka = set(pa.get("keywords") or [])
    kb = set(pb.get("keywords") or [])
    s_kw = jaccard(ka, kb)

    oa = normalize_org_tokens(pa.get("institution") or "")
    ob = normalize_org_tokens(pb.get("institution") or "")
    s_inst = jaccard(oa, ob)

    if cited_by is None:
        return (
            W_COAUTHOR_META * s_co
            + W_KEYWORD_META * s_kw
            + W_INST_META * s_inst
        )

    ra = set(pa.get("references") or [])
    rb = set(pb.get("references") or [])
    s_ref = jaccard(ra, rb)

    aid = pa.get("ext_id") or ""
    bid = pb.get("ext_id") or ""
    if aid and bid:
        cit_a = cited_by.get(aid) or set()
        cit_b = cited_by.get(bid) or set()
        s_coc = min(len(cit_a & cit_b) / COCITATION_NORM, 1.0)
    else:
        s_coc = 0.0

    return (
        W_COAUTHOR * s_co
        + W_REFERENCE * s_ref
        + W_COCITATION * s_coc
        + W_KEYWORD * s_kw
        + W_INST * s_inst
    )


class UnionFind:
    def __init__(self, elements):
        self.parent = {e: e for e in elements}
        self.rank = {e: 0 for e in elements}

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


def merge_by_institution(components: List[Set], group_df: pd.DataFrame) -> List[Set]:
    """Merge components sharing the same normalized institution string."""
    idx_to_comp: Dict[int, int] = {}
    for comp_id, comp in enumerate(components):
        for idx in comp:
            idx_to_comp[idx] = comp_id

    uf = UnionFind(range(len(components)))
    inst_to_comps: Dict[str, Set[int]] = defaultdict(set)

    for idx, row in group_df.iterrows():
        inst = str(row.get("institution_norm") or "").strip()
        if inst:
            comp_id = idx_to_comp.get(idx)
            if comp_id is not None:
                inst_to_comps[inst].add(comp_id)

    for comp_ids in inst_to_comps.values():
        cl = list(comp_ids)
        for k in range(1, len(cl)):
            uf.union(cl[0], cl[k])

    merged: Dict[int, Set] = defaultdict(set)
    for comp_id, comp in enumerate(components):
        root = uf.find(comp_id)
        merged[root].update(comp)

    return list(merged.values())


def build_similarity_graph_whoiswho(
    group_df: pd.DataFrame,
    theta: float,
    max_inv_size: int = MAX_INV_SIZE,
    cited_by: Optional[Dict[str, Set[str]]] = None,
) -> nx.Graph:
    G = nx.Graph()
    indices = list(group_df.index)
    G.add_nodes_from(indices)
    rows = {idx: group_df.loc[idx].to_dict() for idx in indices}

    coauth_inv: Dict[str, List[int]] = defaultdict(list)
    kw_inv: Dict[str, List[int]] = defaultdict(list)
    inst_tok_inv: Dict[str, List[int]] = defaultdict(list)
    venue_inv: Dict[str, List[int]] = defaultdict(list)
    ref_inv: Dict[str, List[int]] = defaultdict(list)
    cocite_inv: Dict[str, List[int]] = defaultdict(list)

    for idx in indices:
        row = rows[idx]
        for ca in row.get("coauthors") or []:
            coauth_inv[str(ca)].append(idx)
        for kw in row.get("keywords") or []:
            kw_inv[str(kw).lower()[:80]].append(idx)
        for t in normalize_org_tokens(row.get("institution") or ""):
            inst_tok_inv[t].append(idx)
        v = (row.get("venue") or "").strip()
        if v:
            venue_inv[v[:120]].append(idx)
        if cited_by is not None:
            for ref in row.get("references") or []:
                ref_inv[str(ref)].append(idx)
            aid = row.get("ext_id") or ""
            if aid:
                for citer in cited_by.get(aid, set()):
                    cocite_inv[str(citer)].append(idx)

    invs = [coauth_inv, kw_inv, inst_tok_inv, venue_inv]
    if cited_by is not None:
        invs.extend([ref_inv, cocite_inv])

    candidate_pairs: Set[Tuple[int, int]] = set()
    for inv in invs:
        for _tok, token_indices in inv.items():
            n = len(token_indices)
            if n < 2 or n > max_inv_size:
                continue
            for a, b in combinations(token_indices, 2):
                candidate_pairs.add((min(a, b), max(a, b)))

    for i, j in candidate_pairs:
        score = compute_similarity_whoiswho(rows[i], rows[j], cited_by=cited_by)
        if score >= theta:
            G.add_edge(i, j, weight=score)

    return G


def disambiguate_name_group(
    group_df: pd.DataFrame,
    theta: float,
    max_inv_size: int = MAX_INV_SIZE,
    cited_by: Optional[Dict[str, Set[str]]] = None,
) -> Dict[int, int]:
    G = build_similarity_graph_whoiswho(
        group_df, theta, max_inv_size=max_inv_size, cited_by=cited_by
    )
    components = list(nx.connected_components(G))
    components = merge_by_institution(components, group_df)
    index_to_cluster: Dict[int, int] = {}
    for comp_id, comp in enumerate(components):
        for idx in comp:
            index_to_cluster[idx] = comp_id
    return index_to_cluster


def pairwise_prf(y_true: List, y_pred: List) -> Tuple[float, float, float]:
    def to_ids(labels):
        mapping = {u: i for i, u in enumerate(set(labels))}
        return [mapping[l] for l in labels]

    t_ids = to_ids(y_true)
    p_ids = to_ids(y_pred)

    def count_pairs(labels):
        return sum(c * (c - 1) // 2 for c in Counter(labels).values())

    n_true_pairs = count_pairs(t_ids)
    n_pred_pairs = count_pairs(p_ids)
    tp = sum(c * (c - 1) // 2 for c in Counter(zip(t_ids, p_ids)).values())
    prec = tp / n_pred_pairs if n_pred_pairs else (1.0 if n_true_pairs == 0 else 0.0)
    rec = tp / n_true_pairs if n_true_pairs else (1.0 if n_pred_pairs == 0 else 0.0)
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return prec, rec, f1


def load_whoiswho_train(
    train_author_path: str, train_pub_path: str
) -> Tuple[Dict, Dict]:
    print(f"Loading {train_author_path} ...")
    with open(train_author_path, "r", encoding="utf-8") as f:
        train_author = json.load(f)
    print(f"Loading {train_pub_path} (may take a few minutes) ...")
    with open(train_pub_path, "r", encoding="utf-8") as f:
        train_pub = json.load(f)
    print(f"  {len(train_author):,} atomic names, {len(train_pub):,} papers")
    return train_author, train_pub


def build_dataframe(
    train_author: dict,
    train_pub: dict,
    limit_names: int | None = None,
) -> pd.DataFrame:
    rows = []
    names = sorted(train_author.keys())
    if limit_names:
        names = names[:limit_names]

    for atomic_name in tqdm(names, desc="Building rows"):
        name_block = train_author[atomic_name]
        for author_id, paper_ids in name_block.items():
            for pid in paper_ids:
                pub = train_pub.get(pid)
                if not pub:
                    continue
                org, coauthors, kws, venue, year = focal_org_and_coauthors(
                    pub, atomic_name
                )
                # Normalized institution for merging (first 200 chars, lowercased)
                inst_norm = re.sub(r"\s+", " ", org.lower())[:200].strip()
                rows.append(
                    {
                        "atomic_name": atomic_name,
                        "author_id": author_id,
                        "paper_id": pid,
                        "title": pub.get("title") or "",
                        "venue": venue,
                        "year": year,
                        "institution": org,
                        "institution_norm": inst_norm,
                        "coauthors": coauthors,
                        "keywords": kws,
                        "ext_id": "",
                        "references": [],
                    }
                )

    return pd.DataFrame(rows)


def load_citation_index(path: str) -> Tuple[Dict[str, str], Dict[str, List[str]], Dict[str, Set[str]]]:
    """Load pickle from whoiswho_fetch_citations.py."""
    with open(path, "rb") as f:
        payload = pickle.load(f)
    p2e = payload.get("paper_to_ext_id") or {}
    p2r = payload.get("paper_to_refs") or {}
    raw_cb = payload.get("cited_by") or {}
    cited_by: Dict[str, Set[str]] = {}
    for k, v in raw_cb.items():
        cited_by[k] = set(v) if not isinstance(v, set) else v
    return p2e, p2r, cited_by


def apply_citation_index(df: pd.DataFrame, p2e: dict, p2r: dict) -> pd.DataFrame:
    df = df.copy()

    def _ext(pid):
        return (p2e.get(pid) or "") or ""

    def _refs(pid):
        return list(p2r.get(pid) or [])

    df["ext_id"] = df["paper_id"].map(_ext)
    df["references"] = df["paper_id"].map(_refs)
    return df


def cluster_dataframe(
    df_all: pd.DataFrame,
    theta: float,
    max_inv_size: int = MAX_INV_SIZE,
    verbose: bool = True,
    cited_by: Optional[Dict[str, Set[str]]] = None,
) -> pd.DataFrame:
    """Run clustering only (copy: adds cluster_id)."""
    df_all = df_all.copy()
    if len(df_all) == 0:
        return df_all

    t0 = time.time()
    all_cluster = pd.Series(-1, index=df_all.index, dtype=int)
    global_counter = 0
    atomic_names = sorted(df_all["atomic_name"].unique())

    desc = "Disambiguating names" if verbose else None
    for aname in tqdm(atomic_names, desc=desc, disable=not verbose):
        mask = df_all["atomic_name"] == aname
        group_df = df_all[mask]
        if len(group_df) == 0:
            continue
        idx_to_local = disambiguate_name_group(
            group_df, theta, max_inv_size=max_inv_size, cited_by=cited_by
        )
        local_max = max(idx_to_local.values(), default=-1)
        for df_idx, lid in idx_to_local.items():
            all_cluster.at[df_idx] = global_counter + lid
        global_counter += local_max + 1

    df_all["cluster_id"] = all_cluster
    elapsed = time.time() - t0

    y_true = df_all["author_id"].astype(str).tolist()
    y_pred = df_all["cluster_id"].astype(int).tolist()
    prec, rec, f1 = pairwise_prf(y_true, y_pred)

    n_clust = df_all["cluster_id"].nunique()
    n_true = df_all["author_id"].nunique()

    if verbose:
        print(f"\n{'='*60}")
        print(
            "WHOISWHO - Wu-style graph clustering ("
            + ("citation index" if cited_by else "metadata only")
            + ")"
        )
        print(f"{'='*60}")
        print(f"Papers           : {len(df_all):,}")
        print(f"True authors     : {n_true:,}")
        print(f"Predicted clusters: {n_clust:,}")
        print(f"theta            : {theta}")
        print(f"Time (clustering): {elapsed:.1f}s")
        print(f"\nPairwise Precision : {prec:.4f}")
        print(f"Pairwise Recall    : {rec:.4f}")
        print(f"Pairwise F1        : {f1:.4f}")
    else:
        print(
            f"theta={theta:.3f}  P={prec:.4f}  R={rec:.4f}  F1={f1:.4f}  "
            f"clusters={n_clust:,}  ({elapsed:.1f}s)"
        )

    return df_all


def run(
    train_author_path: str,
    train_pub_path: str,
    theta: float = DEFAULT_THETA,
    limit_names: int | None = None,
    max_inv_size: int = MAX_INV_SIZE,
    out_path: str | None = None,
    citation_index_path: str | None = None,
) -> pd.DataFrame:
    train_author, train_pub = load_whoiswho_train(train_author_path, train_pub_path)
    df_all = build_dataframe(train_author, train_pub, limit_names=limit_names)
    if len(df_all) == 0:
        print("No rows built — check paths and JSON.")
        return df_all

    cited_by: Optional[Dict[str, Set[str]]] = None
    if citation_index_path:
        if not os.path.isfile(citation_index_path):
            print(f"WARNING: citation index not found: {citation_index_path}")
        else:
            print(f"Loading citation index: {citation_index_path}")
            p2e, p2r, cited_by = load_citation_index(citation_index_path)
            df_all = apply_citation_index(df_all, p2e, p2r)
            n_ext = (df_all["ext_id"].astype(str).str.len() > 0).sum()
            n_ref = df_all["references"].map(len).gt(0).sum()
            print(f"  Rows with ext_id    : {n_ext:,} / {len(df_all):,}")
            print(f"  Rows with >=1 ref   : {n_ref:,} / {len(df_all):,}")

    print(f"\nBuilt dataframe: {len(df_all):,} papers")
    df_all = cluster_dataframe(
        df_all,
        theta,
        max_inv_size=max_inv_size,
        verbose=True,
        cited_by=cited_by,
    )

    if out_path:
        df_all.to_csv(out_path, index=False)
        print(f"\nSaved: {out_path}")

    return df_all


def sweep(
    train_author_path: str,
    train_pub_path: str,
    thetas: List[float] | None = None,
    limit_names: int | None = None,
    citation_index_path: str | None = None,
):
    if thetas is None:
        thetas = [0.05, 0.08, 0.10, 0.12, 0.15, 0.18, 0.20, 0.25, 0.30]

    train_author, train_pub = load_whoiswho_train(train_author_path, train_pub_path)
    df_base = build_dataframe(train_author, train_pub, limit_names=limit_names)
    if len(df_base) == 0:
        print("No rows built.")
        return

    cited_by: Optional[Dict[str, Set[str]]] = None
    if citation_index_path and os.path.isfile(citation_index_path):
        print(f"Loading citation index: {citation_index_path}")
        p2e, p2r, cited_by = load_citation_index(citation_index_path)
        df_base = apply_citation_index(df_base, p2e, p2r)

    print(f"\nBuilt dataframe once: {len(df_base):,} papers")
    print(f"\nSweep thetas: {thetas}")
    best_f1, best_t = -1.0, None
    for th in thetas:
        df = cluster_dataframe(
            df_base,
            theta=th,
            max_inv_size=MAX_INV_SIZE,
            verbose=False,
            cited_by=cited_by,
        )
        y_true = df["author_id"].astype(str).tolist()
        y_pred = df["cluster_id"].astype(int).tolist()
        _, _, f1 = pairwise_prf(y_true, y_pred)
        if f1 > best_f1:
            best_f1, best_t = f1, th

    print(f"\nBest theta = {best_t}  (F1 = {best_f1:.4f})")


def main():
    ap = argparse.ArgumentParser(description="Wu-style clustering on WhoIsWho train")
    ap.add_argument("--train-author", default="v3/train_author.json")
    ap.add_argument("--train-pub", default="v3/train_pub.json")
    ap.add_argument("--theta", type=float, default=DEFAULT_THETA)
    ap.add_argument("--out", default="whoiswho_wu_clusters.csv")
    ap.add_argument("--limit-names", type=int, default=None, help="Only first N names (debug)")
    ap.add_argument(
        "--citation-index",
        default=None,
        help="Pickle from whoiswho_fetch_citations.py (OpenAlex/S2 refs + co-citation)",
    )
    ap.add_argument("--sweep", action="store_true")
    args = ap.parse_args()

    if not os.path.isfile(args.train_author) or not os.path.isfile(args.train_pub):
        print("Missing train_author.json or train_pub.json — check paths.")
        return

    if args.sweep:
        sweep(
            args.train_author,
            args.train_pub,
            limit_names=args.limit_names,
            citation_index_path=args.citation_index,
        )
    else:
        run(
            args.train_author,
            args.train_pub,
            theta=args.theta,
            limit_names=args.limit_names,
            out_path=args.out,
            citation_index_path=args.citation_index,
        )


if __name__ == "__main__":
    main()
