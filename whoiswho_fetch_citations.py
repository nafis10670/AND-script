#!/usr/bin/env python3
"""
Build a citation index for WhoIsWho papers by resolving DOIs and/or OpenAlex / Semantic Scholar.

WhoIsWho train_pub.json usually has NO dedicated `doi` field. This script:
  1. Tries to extract a DOI from title + abstract (regex).
  2. Resolves the work via OpenAlex (by DOI, or by publication_year + title.search).
  3. Optionally enriches references via Semantic Scholar batch API when DOI is known.

Output pickle format (for whoiswho_wu_disambiguator.py):
  {
    "paper_to_ext_id": { whoiswho_paper_id: "oa:W123" | "s2:..." },
    "paper_to_refs":   { whoiswho_paper_id: ["oa:W...", "s2:...", ...] },
    "cited_by":        { ext_id: set of ext_id }  # citing papers (from our corpus only)
  }

Set OPENALEX_MAILTO ( polite pool ) and optionally OPENALEX_API_KEY / --openalex-api-key.

Usage:
  python whoiswho_fetch_citations.py --train-author v3/train_author.json --train-pub v3/train_pub.json
  python whoiswho_fetch_citations.py ... --out v3/whoiswho_citations.pkl --limit-papers 500
  python whoiswho_fetch_citations.py ... --openalex-api-key %OPENALEX_API_KEY%
  python whoiswho_fetch_citations.py ... --s2-api-key YOUR_KEY   # optional S2 merge when DOI known
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import re
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import quote

import requests
from tqdm import tqdm

OPENALEX_BASE = "https://api.openalex.org"
DEFAULT_OPENALEX_MAILTO = os.environ.get("OPENALEX_MAILTO", "your.email@example.com")
S2_BATCH_URL = "https://api.semanticscholar.org/graph/v1/paper/batch"
S2_FIELDS = "paperId,externalIds,references.paperId"

DOI_RE = re.compile(r"\b(10\.\d{4,9}/[^\s\]\}\"\'<>,]+)", re.IGNORECASE)

SESSION = requests.Session()
SESSION.headers.update(
    {"User-Agent": "WhoIsWhoCitationFetcher/1.0 (research; mailto:see OPENALEX_MAILTO)"}
)


def openalex_mailto() -> str:
    return os.environ.get("OPENALEX_MAILTO", DEFAULT_OPENALEX_MAILTO).strip()


def openalex_api_key_value(openalex_api_key: Optional[str] = None) -> str:
    return (openalex_api_key or os.environ.get("OPENALEX_API_KEY", "")).strip()


def openalex_query_params(openalex_api_key: Optional[str] = None) -> Dict[str, str]:
    """mailto + optional api_key (see https://docs.openalex.org/how-to-use-the-api/rate-limits-and-authentication)."""
    p: Dict[str, str] = {"mailto": openalex_mailto()}
    key = openalex_api_key_value(openalex_api_key)
    if key:
        p["api_key"] = key
    return p


def normalize_doi(s: str) -> str:
    if not s:
        return ""
    s = re.sub(r"^https?://(dx\.)?doi\.org/", "", str(s).strip(), flags=re.I)
    return s.lower().rstrip(".,;)")


def extract_doi_from_text(title: str, abstract: str) -> str:
    for blob in (title or "", abstract or ""):
        m = DOI_RE.search(blob)
        if m:
            return normalize_doi(m.group(1))
    return ""


def oa_short_id(url_or_id: str) -> str:
    if not url_or_id:
        return ""
    s = str(url_or_id).rstrip("/")
    if "/" in s:
        s = s.split("/")[-1]
    return s if s.startswith("W") else f"W{s}" if s.isdigit() else s


def work_to_ext_id(work: dict) -> str:
    wid = work.get("id") or ""
    return "oa:" + oa_short_id(wid)


def work_to_ref_ids(work: dict) -> List[str]:
    out = []
    for u in work.get("referenced_works") or []:
        out.append("oa:" + oa_short_id(u))
    return out


def fetch_openalex_work_by_doi(
    doi: str, openalex_api_key: Optional[str] = None
) -> Optional[dict]:
    doi = normalize_doi(doi)
    if not doi:
        return None
    url = f"{OPENALEX_BASE}/works/https://doi.org/{quote(doi)}"
    params = openalex_query_params(openalex_api_key)
    try:
        r = SESSION.get(url, params=params, timeout=30)
        if r.status_code == 200:
            return r.json()
    except requests.RequestException:
        pass
    url = f"{OPENALEX_BASE}/works"
    params = {
        **openalex_query_params(openalex_api_key),
        "filter": f"doi:{doi}",
        "per_page": 1,
    }
    try:
        r = SESSION.get(url, params=params, timeout=30)
        if r.status_code == 200:
            res = r.json()
            rlist = res.get("results") or []
            if rlist:
                return rlist[0]
    except requests.RequestException:
        pass
    return None


def norm_title(t: str) -> str:
    t = re.sub(r"\s+", " ", (t or "").lower().strip())
    return re.sub(r"[^\w\s]", "", t)


def fetch_openalex_work_by_title_year(
    title: str, year: str, openalex_api_key: Optional[str] = None
) -> Optional[dict]:
    """Resolve via OpenAlex `search` + publication_year filter; prefer exact title match."""
    t = (title or "").strip()
    if len(t) < 12:
        return None
    try:
        yi = int(str(year).strip()[:4])
    except ValueError:
        yi = None
    params: Dict[str, Any] = {
        **openalex_query_params(openalex_api_key),
        "search": t[:500],
        "per_page": 50,
    }
    if yi is not None:
        params["filter"] = f"publication_year:{yi}"
    url = f"{OPENALEX_BASE}/works"
    try:
        r = SESSION.get(url, params=params, timeout=40)
        if r.status_code != 200:
            return None
        results = (r.json() or {}).get("results") or []
        nt = norm_title(t)
        for w in results:
            if norm_title(w.get("title") or "") == nt:
                return w
        if results:
            return results[0]
    except requests.RequestException:
        pass
    return None


def fetch_s2_by_doi_batch(
    dois: List[str], api_key: Optional[str]
) -> Dict[str, dict]:
    """doi (normalized) -> paper dict from S2 batch."""
    if not api_key or not dois:
        return {}
    headers = {"x-api-key": api_key, "Content-Type": "application/json"}
    out: Dict[str, dict] = {}
    batch_size = 100
    for i in range(0, len(dois), batch_size):
        chunk = dois[i : i + batch_size]
        ids = [f"DOI:{normalize_doi(d)}" for d in chunk]
        try:
            r = SESSION.post(
                S2_BATCH_URL,
                headers=headers,
                params={"fields": S2_FIELDS},
                json={"ids": ids},
                timeout=60,
            )
            if r.status_code != 200:
                time.sleep(2.0)
                continue
            for d, p in zip(chunk, r.json() or []):
                if p:
                    out[normalize_doi(d)] = p
        except requests.RequestException:
            time.sleep(2.0)
        time.sleep(0.05)
    return out


def collect_paper_ids(train_author: dict) -> Set[str]:
    ids: Set[str] = set()
    for _name, block in train_author.items():
        for _aid, pids in block.items():
            ids.update(pids)
    return ids


def build_index(
    train_author_path: str,
    train_pub_path: str,
    out_pkl: str,
    s2_api_key: Optional[str],
    openalex_api_key: Optional[str] = None,
    limit_papers: Optional[int] = None,
    sleep_s: float = 0.11,
    checkpoint_every: int = 500,
) -> None:
    oa_key = openalex_api_key_value(openalex_api_key)
    print(f"OpenAlex mailto: {openalex_mailto()}")
    if oa_key:
        print("OpenAlex API key: set (authenticated requests)")
    else:
        print("OpenAlex API key: not set — using anonymous pool")

    print(f"Loading {train_author_path} ...")
    with open(train_author_path, "r", encoding="utf-8") as f:
        train_author = json.load(f)
    print(f"Loading {train_pub_path} ...")
    with open(train_pub_path, "r", encoding="utf-8") as f:
        train_pub = json.load(f)

    want = collect_paper_ids(train_author)
    paper_ids = [p for p in want if p in train_pub]
    if limit_papers:
        paper_ids = paper_ids[: limit_papers]
    print(f"Papers to resolve: {len(paper_ids):,} (train_author papers that exist in train_pub)")

    paper_to_ext_id: Dict[str, str] = {}
    paper_to_refs: Dict[str, List[str]] = {}

    ckpt_path = out_pkl + ".partial.pkl"
    if os.path.isfile(ckpt_path):
        print(f"Resuming from {ckpt_path} ...")
        with open(ckpt_path, "rb") as f:
            ck = pickle.load(f)
        paper_to_ext_id = ck.get("paper_to_ext_id", {})
        paper_to_refs = ck.get("paper_to_refs", {})

    n_new = 0
    for pid in tqdm(paper_ids):
        if pid in paper_to_ext_id:
            continue
        pub = train_pub.get(pid) or {}
        title = pub.get("title") or ""
        abstract = pub.get("abstract") or ""
        year = str(pub.get("year") or "")

        doi = extract_doi_from_text(title, abstract)
        work = None
        if doi:
            work = fetch_openalex_work_by_doi(doi, oa_key or None)
        if not work:
            work = fetch_openalex_work_by_title_year(title, year, oa_key or None)

        refs: List[str] = []
        ext = ""
        if work:
            ext = work_to_ext_id(work)
            refs = work_to_ref_ids(work)

        paper_to_ext_id[pid] = ext
        paper_to_refs[pid] = refs
        n_new += 1
        time.sleep(sleep_s)

        if n_new % checkpoint_every == 0:
            with open(ckpt_path, "wb") as f:
                pickle.dump(
                    {"paper_to_ext_id": paper_to_ext_id, "paper_to_refs": paper_to_refs},
                    f,
                    protocol=pickle.HIGHEST_PROTOCOL,
                )

    # Optional: merge Semantic Scholar reference paperIds (prefix s2:)
    s2_refs_by_pid: Dict[str, List[str]] = {}

    if s2_api_key:
        unique_dois: List[str] = []
        for pid in paper_ids:
            pub = train_pub.get(pid) or {}
            d = extract_doi_from_text(pub.get("title") or "", pub.get("abstract") or "")
            if d:
                unique_dois.append(normalize_doi(d))
        unique_dois = list(dict.fromkeys(unique_dois))
        if unique_dois:
            print(f"\nFetching S2 references for {len(unique_dois):,} unique DOIs (batched) ...")
        d2p: Dict[str, List[str]] = {}
        for pid in paper_ids:
            pub = train_pub.get(pid) or {}
            d = extract_doi_from_text(pub.get("title") or "", pub.get("abstract") or "")
            if d:
                d2p.setdefault(normalize_doi(d), []).append(pid)

        s2_map = fetch_s2_by_doi_batch(unique_dois, s2_api_key) if unique_dois else {}
        for doi, pids in d2p.items():
            paper = s2_map.get(doi)
            if not paper:
                continue
            s2_refs = [
                f"s2:{r['paperId']}"
                for r in (paper.get("references") or [])
                if r and r.get("paperId")
            ]
            s2_self = paper.get("paperId") or ""
            for pid in pids:
                s2_refs_by_pid[pid] = s2_refs
                if s2_self and not paper_to_ext_id.get(pid, ""):
                    paper_to_ext_id[pid] = f"s2:{s2_self}"

    for pid in paper_ids:
        base = paper_to_refs.get(pid, [])
        extra = s2_refs_by_pid.get(pid, [])
        # Merge unique preserving order
        seen = set()
        merged = []
        for x in base + extra:
            if x not in seen:
                seen.add(x)
                merged.append(x)
        paper_to_refs[pid] = merged

    # cited_by: ext_id of cited work -> set of ext_ids of citing papers (our corpus)
    cited_by: Dict[str, Set[str]] = defaultdict(set)
    for pid in paper_ids:
        citing = paper_to_ext_id.get(pid) or ""
        if not citing:
            continue
        for r in paper_to_refs.get(pid, []):
            cited_by[r].add(citing)

    cited_by = {k: v for k, v in cited_by.items()}

    payload = {
        "paper_to_ext_id": paper_to_ext_id,
        "paper_to_refs": paper_to_refs,
        "cited_by": cited_by,
    }

    print(f"\nSaving {out_pkl} ...")
    with open(out_pkl, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    if os.path.isfile(ckpt_path):
        os.remove(ckpt_path)
        print("Removed checkpoint.")

    n_ext = sum(1 for v in paper_to_ext_id.values() if v)
    n_refs = sum(1 for v in paper_to_refs.values() if v)
    print(f"Resolved external id: {n_ext:,} / {len(paper_ids):,}")
    print(f"Papers with >=1 ref : {n_refs:,} / {len(paper_ids):,}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-author", default="v3/train_author.json")
    ap.add_argument("--train-pub", default="v3/train_pub.json")
    ap.add_argument("--out", default="v3/whoiswho_citations.pkl")
    ap.add_argument("--limit-papers", type=int, default=None)
    ap.add_argument(
        "--openalex-api-key",
        default=os.environ.get("OPENALEX_API_KEY"),
        help="OpenAlex API key (or set env OPENALEX_API_KEY)",
    )
    ap.add_argument("--s2-api-key", default=os.environ.get("SEMANTIC_SCHOLAR_API_KEY"))
    ap.add_argument("--sleep", type=float, default=0.11, help="Delay between OpenAlex calls")
    args = ap.parse_args()

    build_index(
        args.train_author,
        args.train_pub,
        args.out,
        s2_api_key=args.s2_api_key,
        openalex_api_key=args.openalex_api_key,
        limit_papers=args.limit_papers,
        sleep_s=args.sleep,
    )
    print("\nUse with:")
    print(f"  python whoiswho_wu_disambiguator.py --citation-index {args.out} ...")


if __name__ == "__main__":
    main()
