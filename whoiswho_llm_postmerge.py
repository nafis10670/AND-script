#!/usr/bin/env python3
"""
LLM post-merge on WhoIsWho disambiguator output.

Acts as a smart reviewer on top of the graph baseline: finds cluster pairs the
graph may have split incorrectly and asks the LLM YES/NO: same real person?

Candidate pair selection (--mode smart, default):
  1. Co-author overlap   — clusters sharing >=1 common co-author (strongest signal)
  2. Keyword overlap     — clusters sharing >=2 common keywords (moderate signal)
  3. Institution overlap — clusters sharing the same institution_norm (original logic)

Pairs are ranked by signal strength and capped per atomic name. The LLM prompt
includes WHICH signal triggered the pair so it can weigh evidence appropriately.

Backends:
  * ollama (default) — local Llama 3, Mistral, etc.  Requires: pip install ollama
    Ollama app/daemon running; model pulled e.g. `ollama pull llama3` or `ollama pull mistral`.
    Env: OLLAMA_HOST (optional, e.g. http://localhost:11434)
         WHOISWHO_OLLAMA_MODEL (default model name)
  * openai — cloud API.  Requires: pip install openai, OPENAI_API_KEY

Usage:
  python whoiswho_llm_postmerge.py -i whoiswho_wu_cit_run.csv -o out.csv --model mistral
  python whoiswho_llm_postmerge.py -i ... --mode institution   # original narrow logic
  python whoiswho_llm_postmerge.py -i ... --backend openai --model gpt-4o-mini
  python whoiswho_llm_postmerge.py -i ... --dry-run
  python whoiswho_llm_postmerge.py -i ... --accept-all --require-dual-signal  # rule merge, no LLM
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import time
from collections import defaultdict
from typing import Any, Dict, List, Set, Tuple

CHECKPOINT_VERSION = 1


def _default_ckpt(output_csv: str) -> str:
    root, _ = os.path.splitext(output_csv)
    return root + "_postmerge.ckpt.json"


def _save_ckpt(path: str, *, input_csv: str, n_rows: int, global_next: int,
               completed: List[str], new_cluster_ids: List[int],
               total_llm: int, total_merges: int) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"version": CHECKPOINT_VERSION, "input_csv": os.path.abspath(input_csv),
                   "n_rows": n_rows, "global_next": global_next,
                   "completed": completed, "new_cluster_ids": new_cluster_ids,
                   "total_llm": total_llm, "total_merges": total_merges}, f)
    os.replace(tmp, path)


def _load_ckpt(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)

import pandas as pd
from tqdm import tqdm

try:
    import ollama
except ImportError:
    ollama = None  # type: ignore

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None  # type: ignore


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
            return False
        if self.rank[rx] < self.rank[ry]:
            rx, ry = ry, rx
        self.parent[ry] = rx
        if self.rank[rx] == self.rank[ry]:
            self.rank[rx] += 1
        return True


def parse_list_cell(val) -> List[str]:
    if isinstance(val, list):
        return val
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return []
    s = str(val).strip()
    if not s:
        return []
    try:
        out = ast.literal_eval(s)
        return list(out) if isinstance(out, list) else []
    except (ValueError, SyntaxError):
        return []


def pretty_atomic(name: str) -> str:
    return str(name).replace("_", " ").strip()


def paper_blurb(row: pd.Series) -> str:
    co = parse_list_cell(row.get("coauthors"))
    co_str = ", ".join(co[:8]) if co else "(none listed)"
    if len(co) > 8:
        co_str += ", ..."
    inst = str(row.get("institution") or row.get("institution_norm") or "").strip() or "(unknown)"
    return (
        f"Title: {str(row.get('title') or '')[:200]}\n"
        f"Year: {row.get('year', '')}  |  Venue: {str(row.get('venue') or '')[:120]}\n"
        f"Affiliation (focal author): {inst[:200]}\n"
        f"Co-authors: {co_str}"
    )


def institution_cluster_pairs(gdf: pd.DataFrame) -> List[Tuple[int, int]]:
    """Original: pairs sharing the same non-empty institution_norm."""
    norm_to_clusters: Dict[str, Set[int]] = defaultdict(set)
    for _, row in gdf.iterrows():
        ins = str(row.get("institution_norm") or "").strip()
        if not ins:
            continue
        norm_to_clusters[ins].add(int(row["cluster_id"]))

    seen: Set[Tuple[int, int]] = set()
    for _norm, clist in norm_to_clusters.items():
        cl = sorted(clist)
        for i in range(len(cl)):
            for j in range(i + 1, len(cl)):
                a, b = cl[i], cl[j]
                seen.add((a, b) if a < b else (b, a))
    return sorted(seen)


def smart_candidate_pairs(
    gdf: pd.DataFrame,
    min_shared_coauthors: int = 2,
    min_shared_keywords: int = 2,
    require_dual_signal: bool = False,
) -> List[Tuple[int, int, str]]:
    """
    Broader candidate pair selection using three signal types.

    Returns list of (cluster_id_a, cluster_id_b, signal_description) tuples,
    sorted by signal strength (coauthor > keyword > institution), deduplicated.
    The signal description is passed to the LLM so it knows why this pair was flagged.
    """
    # Build per-cluster feature sets
    cluster_coauthors: Dict[int, Set[str]] = defaultdict(set)
    cluster_keywords: Dict[int, Set[str]] = defaultdict(set)
    cluster_institutions: Dict[int, Set[str]] = defaultdict(set)

    for _, row in gdf.iterrows():
        cid = int(row["cluster_id"])
        for a in parse_list_cell(row.get("coauthors")):
            n = str(a).strip().lower()
            if n:
                cluster_coauthors[cid].add(n)
        for k in parse_list_cell(row.get("keywords")):
            n = str(k).strip().lower()
            if n:
                cluster_keywords[cid].add(n)
        ins = str(row.get("institution_norm") or "").strip().lower()
        if ins:
            cluster_institutions[cid].add(ins)

    clusters = sorted(gdf["cluster_id"].unique().astype(int).tolist())

    # Inverted index: token -> list of cluster_ids (for efficiency)
    coauth_inv: Dict[str, List[int]] = defaultdict(list)
    for cid, coauths in cluster_coauthors.items():
        for a in coauths:
            coauth_inv[a].append(cid)

    kw_inv: Dict[str, List[int]] = defaultdict(list)
    for cid, kws in cluster_keywords.items():
        for k in kws:
            kw_inv[k].append(cid)

    inst_inv: Dict[str, List[int]] = defaultdict(list)
    for cid, insts in cluster_institutions.items():
        for ins in insts:
            inst_inv[ins].append(cid)

    # Count shared signals between each pair
    coauth_shared: Dict[Tuple[int, int], Set[str]] = defaultdict(set)
    for a, cids in coauth_inv.items():
        cids_u = list(set(cids))
        for i in range(len(cids_u)):
            for j in range(i + 1, len(cids_u)):
                key = (min(cids_u[i], cids_u[j]), max(cids_u[i], cids_u[j]))
                coauth_shared[key].add(a)

    kw_shared: Dict[Tuple[int, int], Set[str]] = defaultdict(set)
    for k, cids in kw_inv.items():
        cids_u = list(set(cids))
        for i in range(len(cids_u)):
            for j in range(i + 1, len(cids_u)):
                key = (min(cids_u[i], cids_u[j]), max(cids_u[i], cids_u[j]))
                kw_shared[key].add(k)

    inst_pairs: Set[Tuple[int, int]] = set()
    for ins, cids in inst_inv.items():
        cids_u = list(set(cids))
        for i in range(len(cids_u)):
            for j in range(i + 1, len(cids_u)):
                inst_pairs.add((min(cids_u[i], cids_u[j]), max(cids_u[i], cids_u[j])))

    # Track which signal types each pair has
    pair_signals: Dict[Tuple[int, int], Dict[str, str]] = defaultdict(dict)

    for pair, shared in coauth_shared.items():
        if len(shared) >= min_shared_coauthors:
            names = ", ".join(sorted(shared)[:5])
            pair_signals[pair]["coauthor"] = f"shared co-author(s): {names}"

    for pair, shared in kw_shared.items():
        if len(shared) >= min_shared_keywords:
            kws = ", ".join(sorted(shared)[:5])
            pair_signals[pair]["keyword"] = f"shared keyword(s): {kws}"

    for pair in inst_pairs:
        shared_insts = cluster_institutions[pair[0]] & cluster_institutions[pair[1]]
        inst_str = ", ".join(sorted(shared_insts)[:3])
        pair_signals[pair]["institution"] = f"shared institution: {inst_str}"

    # Build final result: filter by dual-signal requirement, rank by signal count
    result: Dict[Tuple[int, int], Tuple[int, str]] = {}
    for pair, sigs in pair_signals.items():
        if require_dual_signal and len(sigs) < 2:
            continue
        # Combine all signal descriptions
        combined = "; ".join(sigs.values())
        # Priority: more signals = lower rank number = shown first
        priority = 3 - len(sigs)  # 3 sigs -> 0, 2 sigs -> 1, 1 sig -> 2
        result[pair] = (priority, combined)

    # Sort by priority (more signals first) then pair ids
    sorted_pairs = sorted(result.items(), key=lambda x: (x[1][0], x[0]))
    return [(a, b, sig) for (a, b), (_, sig) in sorted_pairs]


def best_representative(rows: pd.DataFrame) -> pd.Series:
    """
    Pick the most informative paper from a cluster to show the LLM.
    Prefer papers with the most coauthors + keywords + institution info.
    """
    def info_score(row):
        score = 0
        score += len(parse_list_cell(row.get("coauthors")))
        score += len(parse_list_cell(row.get("keywords")))
        if str(row.get("institution_norm") or "").strip():
            score += 5
        if str(row.get("institution") or "").strip():
            score += 3
        return score

    if len(rows) == 1:
        return rows.iloc[0]
    scores = rows.apply(info_score, axis=1)
    return rows.loc[scores.idxmax()]


def _same_person_messages(
    atomic_display: str,
    row_a: pd.Series,
    row_b: pd.Series,
    signal: str = "",
):
    sys_msg = (
        "You are a strict academic author disambiguation expert. "
        "Decide if two papers were written by the SAME real individual "
        "(not just someone with the same romanized name).\n\n"
        "RULES:\n"
        "1. Default to NO when uncertain. Only answer YES if multiple strong signals agree.\n"
        "2. A single shared co-author is weak — many researchers share collaborators.\n"
        "3. If the research areas are clearly different (e.g. biology vs. computer science), answer NO.\n"
        "4. Similar venues AND overlapping co-authors is a strong YES signal.\n"
        "5. Large year gaps (>10 years apart, no overlap) suggest different people.\n\n"
        "Reply with exactly one word: YES or NO."
    )
    signal_line = f"\nTriggering evidence: {signal}\n" if signal else "\n"
    user = (
        f'Ambiguous name: "{atomic_display}"\n'
        f"{signal_line}"
        "--- Cluster A (representative paper) ---\n"
        + paper_blurb(row_a)
        + "\n\n--- Cluster B (representative paper) ---\n"
        + paper_blurb(row_b)
        + "\n\nSame real person? Answer YES only if strongly confident, otherwise NO."
    )
    return sys_msg, user


def parse_yes_no(text: str) -> bool:
    """
    Parse YES/NO from model response.
    Strips <think>...</think> blocks (DeepSeek-R1 and similar reasoning models)
    before reading the first meaningful line.
    """
    if not text:
        return False
    import re as _re
    # Remove all <think>...</think> blocks (including multi-line)
    cleaned = _re.sub(r"<think>.*?</think>", "", text, flags=_re.DOTALL).strip()
    if not cleaned:
        # If entire response was a think block with no answer, fall back to raw text
        cleaned = text.strip()
    line = cleaned.split("\n")[0].strip().upper()
    if line.startswith("NO"):
        return False
    if line.startswith("YES"):
        return True
    tok = line.split()[0] if line.split() else ""
    return tok.startswith("YES")


def _ollama_response_text(resp: Any) -> str:
    if isinstance(resp, dict):
        return (resp.get("message") or {}).get("content") or ""
    msg = getattr(resp, "message", None)
    if msg is None:
        return ""
    if isinstance(msg, dict):
        return str(msg.get("content") or "")
    return str(getattr(msg, "content", None) or "")


def llm_same_person_openai(
    client: Any,
    model: str,
    atomic_display: str,
    row_a: pd.Series,
    row_b: pd.Series,
    signal: str = "",
) -> bool:
    sys_msg, user = _same_person_messages(atomic_display, row_a, row_b, signal)
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user},
        ],
        temperature=0,
        max_tokens=16,
    )
    text = resp.choices[0].message.content or ""
    return parse_yes_no(text)


def llm_same_person_ollama(
    model: str,
    atomic_display: str,
    row_a: pd.Series,
    row_b: pd.Series,
    host: str | None,
    signal: str = "",
) -> bool:
    if ollama is None:
        raise RuntimeError("Install ollama: pip install ollama")
    client = ollama.Client(host=host) if host else ollama.Client()
    sys_msg, user = _same_person_messages(atomic_display, row_a, row_b, signal)
    resp = client.chat(
        model=model,
        messages=[
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user},
        ],
        options={"temperature": 0},
    )
    return parse_yes_no(_ollama_response_text(resp))


def pairwise_prf(y_true: List, y_pred: List) -> Tuple[float, float, float]:
    from collections import Counter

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


def run_postmerge(
    input_csv: str,
    output_csv: str,
    backend: str,
    model: str,
    max_pairs_per_name: int,
    dry_run: bool,
    sleep_s: float,
    ollama_host: str | None,
    checkpoint_path: str | None = None,
    resume: bool = False,
    fresh: bool = False,
    mode: str = "smart",
    min_shared_coauthors: int = 2,
    min_shared_keywords: int = 2,
    require_dual_signal: bool = False,
    accept_all: bool = False,
) -> None:
    openai_client = None
    if not dry_run and not accept_all:
        if backend == "ollama":
            if ollama is None:
                raise SystemExit("Install ollama: pip install ollama")
        elif backend == "openai":
            if OpenAI is None:
                raise SystemExit("Install openai: pip install openai")
            key = os.environ.get("OPENAI_API_KEY", "").strip()
            if not key:
                raise SystemExit("Set OPENAI_API_KEY in the environment.")
            openai_client = OpenAI(api_key=key)
        else:
            raise SystemExit(f"Unknown backend: {backend}")

    ckpt = checkpoint_path or _default_ckpt(output_csv)
    abs_input = os.path.abspath(input_csv)

    if not dry_run:
        if fresh and os.path.isfile(ckpt):
            os.remove(ckpt)
            print(f"Removed checkpoint (--fresh): {ckpt}")
        elif not resume and os.path.isfile(ckpt):
            raise SystemExit(
                f"Checkpoint exists: {ckpt}\n"
                "  Continue with:  --resume\n"
                "  Or start over:  --fresh"
            )

    df = pd.read_csv(input_csv)
    for col in ("cluster_id", "author_id"):
        if col not in df.columns:
            raise SystemExit(f"Missing column {col} in {input_csv}")

    y_before = df["author_id"].astype(str).tolist()
    pred_before = df["cluster_id"].astype(int).tolist()
    p0, r0, f0 = pairwise_prf(y_before, pred_before)
    label = "rule merge" if accept_all else "LLM"
    print(f"Before {label} — P={p0:.4f}  R={r0:.4f}  F1={f0:.4f}")
    if accept_all:
        print("Mode: --accept-all (auto-merge gated pairs, no LLM)")

    df_idx = df.index.tolist()
    pos = {ix: i for i, ix in enumerate(df_idx)}
    n_rows = len(df)

    completed_set: Set[str] = set()
    completed_list: List[str] = []

    if not dry_run and resume and os.path.isfile(ckpt):
        data = _load_ckpt(ckpt)
        if data.get("n_rows") != n_rows:
            raise SystemExit("Checkpoint row count mismatch.")
        if os.path.abspath(data.get("input_csv", "")) != abs_input:
            raise SystemExit("Checkpoint input CSV mismatch.")
        new_cluster_ids = [int(x) for x in data["new_cluster_ids"]]
        global_next = int(data["global_next"])
        total_llm = int(data.get("total_llm", 0))
        total_merges = int(data.get("total_merges", 0))
        for a in data.get("completed", []):
            completed_list.append(a)
            completed_set.add(a)
        n_done = len(completed_set)
        n_total = df["atomic_name"].nunique()
        print(f"Resuming: {n_done}/{n_total} names done, {total_llm} calls so far")
    else:
        new_cluster_ids = [0] * n_rows
        global_next = 0
        total_llm = 0
        total_merges = 0

    pending = [k for k in df["atomic_name"].unique() if k not in completed_set]

    for aname in tqdm(pending, desc="atomic names", total=len(pending)):
        gdf = df[df["atomic_name"] == aname].copy()
        clusters = gdf["cluster_id"].unique().tolist()
        uf = UnionFind(clusters)

        # Build candidate pairs using selected mode
        if mode == "smart":
            raw_pairs = smart_candidate_pairs(
                gdf,
                min_shared_coauthors=min_shared_coauthors,
                min_shared_keywords=min_shared_keywords,
                require_dual_signal=require_dual_signal,
            )
            # raw_pairs: list of (c1, c2, signal_str)
        else:
            # Original institution-only mode
            inst_pairs = institution_cluster_pairs(gdf)
            raw_pairs = [(c1, c2, "shared institution") for c1, c2 in inst_pairs]

        if max_pairs_per_name >= 0 and len(raw_pairs) > max_pairs_per_name:
            raw_pairs = raw_pairs[:max_pairs_per_name]

        atomic_d = pretty_atomic(aname)
        merges_here = 0

        for c1, c2, signal in raw_pairs:
            rows1 = gdf[gdf["cluster_id"] == c1]
            rows2 = gdf[gdf["cluster_id"] == c2]
            if rows1.empty or rows2.empty:
                continue
            ra = best_representative(rows1)
            rb = best_representative(rows2)

            if dry_run:
                total_llm += 1
                continue

            if accept_all:
                same = True
            else:
                try:
                    if backend == "ollama":
                        same = llm_same_person_ollama(
                            model, atomic_d, ra, rb, ollama_host or None, signal=signal
                        )
                    else:
                        same = llm_same_person_openai(
                            openai_client, model, atomic_d, ra, rb, signal=signal
                        )
                except Exception as e:
                    print(f"\nLLM error ({aname} clusters {c1},{c2}): {e}")
                    same = False

            total_llm += 1
            if same and uf.union(c1, c2):
                merges_here += 1

            if sleep_s > 0 and not accept_all:
                time.sleep(sleep_s)

        total_merges += merges_here

        root_to_global: Dict[int, int] = {}
        for c in clusters:
            r = uf.find(c)
            if r not in root_to_global:
                root_to_global[r] = global_next
                global_next += 1

        for ix, row in gdf.iterrows():
            old = int(row["cluster_id"])
            rid = pos[ix]
            root = uf.find(old)
            new_cluster_ids[rid] = root_to_global[root]

        completed_list.append(aname)
        completed_set.add(aname)
        if not dry_run:
            _save_ckpt(ckpt, input_csv=abs_input, n_rows=n_rows,
                       global_next=global_next, completed=completed_list,
                       new_cluster_ids=new_cluster_ids,
                       total_llm=total_llm, total_merges=total_merges)

    if dry_run:
        mode_label = "smart (coauthor + keyword + institution)" if mode == "smart" else "institution-only"
        print(f"\nDry run: would call LLM up to {total_llm} times ({mode_label} pairs).")
        return

    df["cluster_id"] = new_cluster_ids
    y_after = df["author_id"].astype(str).tolist()
    pred_after = df["cluster_id"].astype(int).tolist()
    p1, r1, f1 = pairwise_prf(y_after, pred_after)

    if accept_all:
        print(f"\nRule decisions : {total_llm}")
        print(f"Rule merges    : {total_merges}")
        print(f"After rule     — P={p1:.4f}  R={r1:.4f}  F1={f1:.4f}")
    else:
        print(f"\nLLM calls   : {total_llm}")
        print(f"After LLM   — P={p1:.4f}  R={r1:.4f}  F1={f1:.4f}")
    print(f"Delta F1    : {f1 - f0:+.4f}")

    df.to_csv(output_csv, index=False)
    print(f"\nSaved: {output_csv}")
    if os.path.isfile(ckpt):
        try:
            os.remove(ckpt)
            print(f"Removed checkpoint (run complete): {ckpt}")
        except OSError:
            pass


def main():
    ap = argparse.ArgumentParser(description="LLM post-merge for WhoIsWho cluster CSV")
    ap.add_argument("--input", "-i", required=True, help="CSV from whoiswho_wu_disambiguator.py")
    ap.add_argument("--out", "-o", default="whoiswho_after_llm.csv")
    ap.add_argument(
        "--backend",
        choices=("ollama", "openai"),
        default=os.environ.get("WHOISWHO_LLM_BACKEND", "ollama"),
        help="ollama=local (default), openai=cloud",
    )
    ap.add_argument(
        "--ollama-host",
        default=os.environ.get("OLLAMA_HOST", "") or None,
        help="Ollama server URL if not default (or set OLLAMA_HOST)",
    )
    ap.add_argument(
        "--model",
        default=None,
        help="Model: Ollama tag e.g. llama3, mistral, mistral:latest (default: WHOISWHO_OLLAMA_MODEL or llama3; OpenAI: gpt-4o-mini)",
    )
    ap.add_argument(
        "--max-pairs-per-name",
        type=int,
        default=50,
        help="Cap LLM calls per atomic name (-1 = no cap)",
    )
    ap.add_argument("--sleep", type=float, default=0.2, help="Pause between API calls (seconds)")
    ap.add_argument("--dry-run", action="store_true", help="Only count candidate pairs, no API")
    ap.add_argument("--checkpoint", default=None, help="Checkpoint JSON path (default: <out>_postmerge.ckpt.json)")
    ap.add_argument("--resume", action="store_true", help="Continue from existing checkpoint")
    ap.add_argument("--fresh", action="store_true", help="Delete checkpoint and start from scratch")
    ap.add_argument(
        "--mode",
        choices=("smart", "institution"),
        default="smart",
        help="smart=coauthor+keyword+institution (default); institution=original narrow logic",
    )
    ap.add_argument(
        "--min-shared-coauthors",
        type=int,
        default=2,
        help="Minimum shared co-authors to generate a coauthor-based candidate pair (default: 2)",
    )
    ap.add_argument(
        "--min-shared-keywords",
        type=int,
        default=2,
        help="Minimum shared keywords to generate a keyword-based candidate pair (default: 2)",
    )
    ap.add_argument(
        "--require-dual-signal",
        action="store_true",
        help="Only call LLM when a pair has >=2 signal types (coauthor+keyword, coauthor+inst, etc.)",
    )
    ap.add_argument(
        "--accept-all",
        action="store_true",
        help="Rule merge: auto-accept all gated candidate pairs (no LLM)",
    )
    args = ap.parse_args()

    if args.model:
        model = args.model
    elif args.backend == "openai":
        model = os.environ.get("WHOISWHO_LLM_MODEL", "gpt-4o-mini")
    else:
        model = os.environ.get("WHOISWHO_OLLAMA_MODEL", "llama3")

    oh = args.ollama_host if args.ollama_host else None

    run_postmerge(
        args.input,
        args.out,
        args.backend,
        model,
        args.max_pairs_per_name,
        args.dry_run,
        args.sleep,
        oh,
        checkpoint_path=args.checkpoint,
        resume=args.resume,
        fresh=args.fresh,
        mode=args.mode,
        min_shared_coauthors=args.min_shared_coauthors,
        min_shared_keywords=args.min_shared_keywords,
        require_dual_signal=args.require_dual_signal,
        accept_all=args.accept_all,
    )


if __name__ == "__main__":
    main()
