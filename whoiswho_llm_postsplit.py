#!/usr/bin/env python3
"""
Pattern B — Post-split (fixes wrong merges) on WhoIsWho cluster CSV.

Complement to Pattern A (whoiswho_llm_postmerge.py): post-merge merges clusters that
shared an institution but stayed split. Post-split targets papers in the SAME predicted
cluster that have DIFFERENT non-empty institution_norm — a cheap cue that the graph may
have over-merged homonyms.

For each such cross-institution pair (one paper per institution group), ask the LLM
YES/NO: same person? If YES, union those papers (keep merged). If NO, they stay in
separate components → the cluster is split into multiple new cluster_ids.

Backends and env vars match whoiswho_llm_postmerge.py (default: ollama).

Limitation: cannot detect over-merges when both papers share the same institution_norm.

Usage:
  python whoiswho_llm_postsplit.py -i whoiswho_wu_cit_run.csv -o whoiswho_after_split.csv --model mistral
  python whoiswho_llm_postsplit.py -i ... --dry-run
  python whoiswho_llm_postsplit.py -i ... -o out.csv --resume   # continue after interrupt
  python whoiswho_llm_postsplit.py -i ... -o out.csv --fresh     # ignore existing checkpoint
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from typing import Any, Dict, List, Set, Tuple

CHECKPOINT_VERSION = 1

import pandas as pd
from tqdm import tqdm

from whoiswho_llm_postmerge import (
    UnionFind,
    llm_same_person_ollama,
    llm_same_person_openai,
    pairwise_prf,
    pretty_atomic,
)

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None  # type: ignore

try:
    import ollama as _ollama_check
except ImportError:
    _ollama_check = None


def default_checkpoint_path(output_csv: str) -> str:
    root, _ = os.path.splitext(output_csv)
    return root + "_postsplit.ckpt.json"


def save_checkpoint(
    path: str,
    *,
    input_csv: str,
    n_rows: int,
    global_next: int,
    completed_atomic_names: List[str],
    new_cluster_ids: List[int],
    total_llm: int,
    total_yes_union: int,
) -> None:
    payload = {
        "version": CHECKPOINT_VERSION,
        "input_csv": os.path.abspath(input_csv),
        "n_rows": n_rows,
        "global_next": global_next,
        "completed_atomic_names": completed_atomic_names,
        "new_cluster_ids": new_cluster_ids,
        "total_llm": total_llm,
        "total_yes_union": total_yes_union,
    }
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    os.replace(tmp, path)


def load_checkpoint(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def cross_inst_pairs_within_name(
    gdf: pd.DataFrame,
    loc: Dict[Any, int],
    max_pairs_per_cluster: int,
) -> List[Tuple[int, int]]:
    """
    For each predicted cluster_id, pair distinct non-empty institution groups
    (one representative row per group). Returns local index pairs (i, j).
    """
    out: List[Tuple[int, int]] = []
    for cid in gdf["cluster_id"].unique():
        sub = gdf[gdf["cluster_id"] == cid]
        by_inst: Dict[str, List[int]] = defaultdict(list)
        for ix, row in sub.iterrows():
            ins = str(row.get("institution_norm") or "").strip()
            if not ins:
                continue
            by_inst[ins].append(loc[ix])
        norms = sorted(by_inst.keys())
        if len(norms) < 2:
            continue
        pair_list: List[Tuple[int, int]] = []
        for a in range(len(norms)):
            for b in range(a + 1, len(norms)):
                i0 = by_inst[norms[a]][0]
                j0 = by_inst[norms[b]][0]
                pair_list.append((i0, j0) if i0 < j0 else (j0, i0))
        if max_pairs_per_cluster >= 0 and len(pair_list) > max_pairs_per_cluster:
            pair_list = pair_list[:max_pairs_per_cluster]
        out.extend(pair_list)
    return out


def run_postsplit(
    input_csv: str,
    output_csv: str,
    backend: str,
    model: str,
    max_pairs_per_name: int,
    max_pairs_per_cluster: int,
    dry_run: bool,
    sleep_s: float,
    ollama_host: str | None,
    checkpoint_path: str | None,
    resume: bool,
    fresh: bool,
    print_partial_metrics: bool,
) -> None:
    openai_client = None
    if not dry_run:
        if backend == "ollama":
            if _ollama_check is None:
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

    ckpt = checkpoint_path or default_checkpoint_path(output_csv)
    abs_input = os.path.abspath(input_csv)

    if dry_run and resume:
        raise SystemExit("--resume cannot be used with --dry-run")

    if not dry_run:
        if fresh and os.path.isfile(ckpt):
            os.remove(ckpt)
            print(f"Removed checkpoint (--fresh): {ckpt}")
        elif resume:
            pass
        elif os.path.isfile(ckpt):
            raise SystemExit(
                f"Checkpoint exists: {ckpt}\n"
                "  Continue with:  --resume\n"
                "  Or start over:  --fresh\n"
                "  Or delete the file manually."
            )

    df = pd.read_csv(input_csv)
    for col in ("cluster_id", "author_id", "atomic_name"):
        if col not in df.columns:
            raise SystemExit(f"Missing column {col} in {input_csv}")

    y_before = df["author_id"].astype(str).tolist()
    pred_before = df["cluster_id"].astype(int).tolist()
    p0, r0, f0 = pairwise_prf(y_before, pred_before)
    print(f"Before LLM  — P={p0:.4f}  R={r0:.4f}  F1={f0:.4f}")

    df_idx = df.index.tolist()
    pos = {ix: i for i, ix in enumerate(df_idx)}
    n_rows = len(df)

    completed_list: List[str] = []
    completed_set: Set[str] = set()

    if not dry_run and resume and os.path.isfile(ckpt):
        data = load_checkpoint(ckpt)
        if int(data.get("version", 0)) != CHECKPOINT_VERSION:
            raise SystemExit(f"Unsupported checkpoint version in {ckpt}")
        if data.get("n_rows") != n_rows:
            raise SystemExit(
                f"Checkpoint row count {data.get('n_rows')} != current {n_rows} ({input_csv})"
            )
        if os.path.abspath(data.get("input_csv", "")) != abs_input:
            raise SystemExit(
                f"Checkpoint input mismatch:\n  ckpt: {data.get('input_csv')}\n  now:  {abs_input}"
            )
        new_cluster_ids = [int(x) for x in data["new_cluster_ids"]]
        if len(new_cluster_ids) != n_rows:
            raise SystemExit("Checkpoint new_cluster_ids length mismatch.")
        global_next = int(data["global_next"])
        total_llm = int(data.get("total_llm", 0))
        total_yes_union = int(data.get("total_yes_union", 0))
        for a in data.get("completed_atomic_names", []):
            completed_list.append(a)
            completed_set.add(a)
        print(
            f"Resuming from checkpoint: {len(completed_set)}/{df['atomic_name'].nunique()} "
            f"atomic names done, global_next={global_next}, llm_calls_so_far={total_llm}"
        )
    else:
        new_cluster_ids = list(df["cluster_id"].astype(int))
        global_next = 0
        total_llm = 0
        total_yes_union = 0

    n_atomic = df["atomic_name"].nunique()
    pending_names = [k for k in df["atomic_name"].unique() if k not in completed_set]

    for aname in tqdm(pending_names, desc="atomic names", total=len(pending_names)):
        gdf = df[df["atomic_name"] == aname].copy()
        n = len(gdf)
        loc = {ix: i for i, ix in enumerate(gdf.index)}
        uf = UnionFind(list(range(n)))

        # Same predicted cluster + same institution → same component initially.
        for cid in gdf["cluster_id"].unique():
            sub = gdf[gdf["cluster_id"] == cid]
            by_inst: Dict[str, List[int]] = defaultdict(list)
            for ix, row in sub.iterrows():
                ins = str(row.get("institution_norm") or "").strip()
                if not ins:
                    ins = "__empty__"
                by_inst[ins].append(loc[ix])
            for _ins, lst in by_inst.items():
                if len(lst) < 2:
                    continue
                head = lst[0]
                for other in lst[1:]:
                    uf.union(head, other)

        pairs = cross_inst_pairs_within_name(gdf, loc, max_pairs_per_cluster)
        seen: Set[Tuple[int, int]] = set()
        deduped: List[Tuple[int, int]] = []
        for a, b in pairs:
            key = (a, b) if a < b else (b, a)
            if key in seen:
                continue
            seen.add(key)
            deduped.append((a, b))
        pairs = deduped
        if max_pairs_per_name >= 0 and len(pairs) > max_pairs_per_name:
            pairs = pairs[:max_pairs_per_name]

        atomic_d = pretty_atomic(aname)

        for i, j in pairs:
            ri = gdf.iloc[i]
            rj = gdf.iloc[j]

            if dry_run:
                total_llm += 1
                continue

            try:
                if backend == "ollama":
                    same = llm_same_person_ollama(
                        model, atomic_d, ri, rj, ollama_host or None
                    )
                else:
                    same = llm_same_person_openai(
                        openai_client, model, atomic_d, ri, rj
                    )
            except Exception as e:
                print(f"\nLLM error ({aname} local {i},{j}): {e}")
                same = False

            total_llm += 1
            if same and uf.union(i, j):
                total_yes_union += 1

            if sleep_s > 0:
                time.sleep(sleep_s)

        root_to_global: Dict[int, int] = {}
        for k in range(n):
            r = uf.find(k)
            if r not in root_to_global:
                root_to_global[r] = global_next
                global_next += 1

        for ix, row in gdf.iterrows():
            li = loc[ix]
            rid = pos[ix]
            root = uf.find(li)
            new_cluster_ids[rid] = root_to_global[root]

        completed_list.append(aname)
        completed_set.add(aname)
        if not dry_run:
            save_checkpoint(
                ckpt,
                input_csv=abs_input,
                n_rows=n_rows,
                global_next=global_next,
                completed_atomic_names=completed_list.copy(),
                new_cluster_ids=new_cluster_ids,
                total_llm=total_llm,
                total_yes_union=total_yes_union,
            )
            if print_partial_metrics:
                _, _, pf = pairwise_prf(y_before, new_cluster_ids)
                print(
                    f"\n  [partial] {len(completed_set)}/{n_atomic} names  "
                    f"pairwise F1={pf:.4f}  (checkpoint saved)"
                )

    if dry_run:
        print(
            f"\nDry run: would call LLM up to {total_llm} times "
            "(cross-institution pairs inside predicted clusters)."
        )
        return

    df["cluster_id"] = new_cluster_ids
    y_after = df["author_id"].astype(str).tolist()
    pred_after = df["cluster_id"].astype(int).tolist()
    p1, r1, f1 = pairwise_prf(y_after, pred_after)

    print(f"\nLLM calls        : {total_llm}")
    print(f"YES unions (merge across inst. groups): {total_yes_union}")
    print(f"After LLM (split): P={p1:.4f}  R={r1:.4f}  F1={f1:.4f}")
    print(f"Delta F1         : {f1 - f0:+.4f}")

    df.to_csv(output_csv, index=False)
    print(f"\nSaved: {output_csv}")
    if not dry_run and os.path.isfile(ckpt):
        try:
            os.remove(ckpt)
            print(f"Removed checkpoint (run complete): {ckpt}")
        except OSError:
            pass


def main():
    ap = argparse.ArgumentParser(
        description="Pattern B: LLM post-split (fix wrong merges) for WhoIsWho cluster CSV"
    )
    ap.add_argument("--input", "-i", required=True, help="CSV from whoiswho_wu_disambiguator.py")
    ap.add_argument("--out", "-o", default="whoiswho_after_llm_split.csv")
    ap.add_argument(
        "--backend",
        choices=("ollama", "openai"),
        default=os.environ.get("WHOISWHO_LLM_BACKEND", "ollama"),
        help="ollama=local (default), openai=cloud",
    )
    ap.add_argument(
        "--ollama-host",
        default=os.environ.get("OLLAMA_HOST", "") or None,
        help="Ollama server URL (or OLLAMA_HOST)",
    )
    ap.add_argument(
        "--model",
        default=None,
        help="Ollama tag or OpenAI model name",
    )
    ap.add_argument(
        "--max-pairs-per-name",
        type=int,
        default=50,
        help="Cap LLM calls per atomic name (-1 = no cap)",
    )
    ap.add_argument(
        "--max-pairs-per-cluster",
        type=int,
        default=20,
        help="Cap cross-institution pairs generated per predicted cluster",
    )
    ap.add_argument("--sleep", type=float, default=0.2, help="Pause between API calls (seconds)")
    ap.add_argument("--dry-run", action="store_true", help="Count candidate pairs only")
    ap.add_argument(
        "--checkpoint",
        default=None,
        help="Checkpoint JSON path (default: <output>_postsplit.ckpt.json)",
    )
    ap.add_argument(
        "--resume",
        action="store_true",
        help="Continue from checkpoint (same -i/-o as the interrupted run)",
    )
    ap.add_argument(
        "--fresh",
        action="store_true",
        help="Delete existing checkpoint and start from scratch",
    )
    ap.add_argument(
        "--print-partial-metrics",
        action="store_true",
        help="After each atomic name, print pairwise F1 on current predictions (slower)",
    )
    args = ap.parse_args()

    if args.model:
        model = args.model
    elif args.backend == "openai":
        model = os.environ.get("WHOISWHO_LLM_MODEL", "gpt-4o-mini")
    else:
        model = os.environ.get("WHOISWHO_OLLAMA_MODEL", "llama3")

    oh = args.ollama_host if args.ollama_host else None

    run_postsplit(
        args.input,
        args.out,
        args.backend,
        model,
        args.max_pairs_per_name,
        args.max_pairs_per_cluster,
        args.dry_run,
        args.sleep,
        oh,
        args.checkpoint,
        args.resume,
        args.fresh,
        args.print_partial_metrics,
    )


if __name__ == "__main__":
    main()
