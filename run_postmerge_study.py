#!/usr/bin/env python3
"""
Post-merge baselines + ablations study (WhoIsWho na-v3).

Matrix:
  W0  Wu metadata-only
  W1  Wu + citations (if whoiswho_citations.pkl exists)
  R1  Rule merge on W1 (same gating as LLM, auto-YES)
  P1  LLM post-merge on W1 (llama3.3, dual-signal, max 50)
  P0  LLM post-merge on W0 (same settings)
  A1  Ablation: no dual-signal
  A2  Ablation: mistral instead of llama3.3
  A3  Ablation: max-pairs 20

Usage:
  python run_postmerge_study.py --data-dir v3 --output-dir results/postmerge_study_smoke --limit-names 3
  python run_postmerge_study.py --data-dir v3 --output-dir results/postmerge_study --skip-existing
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from typing import Any, Dict, List, Optional

import pandas as pd

from whoiswho_llm_postmerge import pairwise_prf

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_THETA = 0.12
MAIN_MODEL = "llama3.3"
ABLATION_MODEL = "mistral"


def run_cmd(cmd: List[str]) -> str:
    print("\n>>", " ".join(cmd), flush=True)
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    proc = subprocess.Popen(
        cmd,
        cwd=SCRIPT_DIR,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )
    chunks: List[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
        chunks.append(line)
    rc = proc.wait()
    log = "".join(chunks)
    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd, output=log)
    return log


def parse_merge_stats(log: str) -> Dict[str, Any]:
    """Extract LLM/rule decision and merge counts from post-merge stdout."""
    out: Dict[str, Any] = {}
    for line in log.splitlines():
        s = line.strip()
        if s.startswith("LLM calls"):
            try:
                out["llm_calls"] = int(s.split(":")[-1].strip())
            except ValueError:
                pass
        elif s.startswith("Rule decisions"):
            try:
                out["rule_decisions"] = int(s.split(":")[-1].strip())
            except ValueError:
                pass
        elif s.startswith("Rule merges"):
            try:
                out["merges"] = int(s.split(":")[-1].strip())
            except ValueError:
                pass
    if "llm_calls" in out and "merges" not in out:
        # LLM path does not always print merges; decisions == calls
        out["decisions"] = out["llm_calls"]
    elif "rule_decisions" in out:
        out["decisions"] = out["rule_decisions"]
    return out


def eval_csv(path: str) -> Dict[str, Any]:
    df = pd.read_csv(path)
    y_true = df["author_id"].astype(str).tolist()
    y_pred = df["cluster_id"].astype(int).tolist()
    p, r, f1 = pairwise_prf(y_true, y_pred)
    return {
        "file": path,
        "records": len(df),
        "true_authors": int(df["author_id"].nunique()),
        "pred_clusters": int(df["cluster_id"].nunique()),
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1": round(f1, 4),
    }


def run_wu(
    data_dir: str,
    out_csv: str,
    theta: float,
    limit_names: Optional[int],
    citation_index: Optional[str],
    skip_existing: bool,
) -> str:
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    if skip_existing and os.path.isfile(out_csv):
        print(f"[skip] Wu: {out_csv}")
        return out_csv

    train_author = os.path.join(data_dir, "train_author.json")
    train_pub = os.path.join(data_dir, "train_pub.json")
    cmd = [
        sys.executable,
        os.path.join(SCRIPT_DIR, "whoiswho_wu_disambiguator.py"),
        "--train-author",
        train_author,
        "--train-pub",
        train_pub,
        "--theta",
        str(theta),
        "--out",
        out_csv,
    ]
    if limit_names:
        cmd.extend(["--limit-names", str(limit_names)])
    if citation_index and os.path.isfile(citation_index):
        cmd.extend(["--citation-index", citation_index])
    run_cmd(cmd)
    return out_csv


def run_merge(
    input_csv: str,
    out_csv: str,
    *,
    model: str,
    max_pairs: int,
    dual_signal: bool,
    accept_all: bool,
    skip_existing: bool,
    sleep: float = 0.0,
) -> tuple[str, Dict[str, Any]]:
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    if skip_existing and os.path.isfile(out_csv):
        print(f"[skip] merge: {out_csv}")
        return out_csv, {}

    cmd = [
        sys.executable,
        os.path.join(SCRIPT_DIR, "whoiswho_llm_postmerge.py"),
        "-i",
        input_csv,
        "-o",
        out_csv,
        "--mode",
        "smart",
        "--max-pairs-per-name",
        str(max_pairs),
        "--sleep",
        str(sleep),
        "--fresh",
    ]
    if dual_signal:
        cmd.append("--require-dual-signal")
    if accept_all:
        cmd.append("--accept-all")
    else:
        cmd.extend(["--backend", "ollama", "--model", model])
    log = run_cmd(cmd)
    return out_csv, parse_merge_stats(log)


def write_summary(rows: List[Dict[str, Any]], out_dir: str) -> None:
    json_path = os.path.join(out_dir, "summary.json")
    md_path = os.path.join(out_dir, "summary.md")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)

    lines = [
        "# Post-merge study summary",
        "",
        "| ID | Method | Records | P | R | F1 | Decisions / merges |",
        "|----|--------|---------|---|---|-----|--------------------|",
    ]
    for row in rows:
        dec = row.get("decisions", "")
        merges = row.get("merges", "")
        if dec != "" and merges != "":
            dm = f"{dec} / {merges}"
        elif dec != "":
            dm = str(dec)
        elif merges != "":
            dm = str(merges)
        else:
            dm = "—"
        lines.append(
            f"| {row.get('id', '')} | {row.get('method', '')} | {row.get('records', '')} | "
            f"{row.get('precision', '')} | {row.get('recall', '')} | {row.get('f1', '')} | {dm} |"
        )
    lines.append("")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"\nWrote {json_path}")
    print(f"Wrote {md_path}")
    for row in rows:
        print(
            f"  {row.get('id')}: F1={row.get('f1')}  ({row.get('method')})"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="Post-merge baselines + ablations study")
    ap.add_argument("--data-dir", default="v3")
    ap.add_argument("--output-dir", default="results/postmerge_study")
    ap.add_argument("--theta", type=float, default=DEFAULT_THETA)
    ap.add_argument("--limit-names", type=int, default=None)
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument(
        "--skip-llm",
        action="store_true",
        help="Only run Wu + rule merge (no Ollama). Useful for smoke without GPU.",
    )
    ap.add_argument("--main-model", default=MAIN_MODEL)
    ap.add_argument("--ablation-model", default=ABLATION_MODEL)
    ap.add_argument("--sleep", type=float, default=0.0)
    args = ap.parse_args()

    data_dir = os.path.abspath(args.data_dir)
    out_root = os.path.abspath(args.output_dir)
    os.makedirs(out_root, exist_ok=True)

    train_author = os.path.join(data_dir, "train_author.json")
    train_pub = os.path.join(data_dir, "train_pub.json")
    if not os.path.isfile(train_author) or not os.path.isfile(train_pub):
        raise SystemExit(f"Missing train JSON under {data_dir}")

    cit_pkl = os.path.join(data_dir, "whoiswho_citations.pkl")
    has_citations = os.path.isfile(cit_pkl)
    if not has_citations:
        print(
            f"WARNING: {cit_pkl} not found — W1/R1/P1/A* citation arms skipped; "
            "only W0 (+ optional P0) will run."
        )

    rows: List[Dict[str, Any]] = []

    # W0 — metadata-only Wu
    w0_csv = os.path.join(out_root, "wu_metadata", "wu_graph.csv")
    run_wu(data_dir, w0_csv, args.theta, args.limit_names, None, args.skip_existing)
    m = eval_csv(w0_csv)
    m.update({"id": "W0", "method": "Wu metadata-only"})
    rows.append(m)

    w1_csv: Optional[str] = None
    if has_citations:
        # W1 — Wu + citations
        w1_csv = os.path.join(out_root, "wu_citations", "wu_graph.csv")
        run_wu(
            data_dir,
            w1_csv,
            args.theta,
            args.limit_names,
            cit_pkl,
            args.skip_existing,
        )
        m = eval_csv(w1_csv)
        m.update({"id": "W1", "method": "Wu + citations"})
        rows.append(m)

        # R1 — rule merge on W1
        r1_csv = os.path.join(out_root, "rule_merge", "clusters.csv")
        _, stats = run_merge(
            w1_csv,
            r1_csv,
            model=args.main_model,
            max_pairs=50,
            dual_signal=True,
            accept_all=True,
            skip_existing=args.skip_existing,
            sleep=0.0,
        )
        m = eval_csv(r1_csv)
        m.update({"id": "R1", "method": "Rule merge on W1 (dual, max50)", **stats})
        rows.append(m)

    if args.skip_llm:
        write_summary(rows, out_root)
        print("\n[--skip-llm] Skipping LLM arms P0/P1/A1/A2/A3.")
        return

    # P0 — LLM on metadata Wu
    p0_csv = os.path.join(out_root, "llm_on_metadata", "postmerge.csv")
    _, stats = run_merge(
        w0_csv,
        p0_csv,
        model=args.main_model,
        max_pairs=50,
        dual_signal=True,
        accept_all=False,
        skip_existing=args.skip_existing,
        sleep=args.sleep,
    )
    m = eval_csv(p0_csv)
    m.update(
        {
            "id": "P0",
            "method": f"LLM on W0 ({args.main_model}, dual, max50)",
            **stats,
        }
    )
    rows.append(m)

    if w1_csv:
        # P1 — main LLM
        p1_csv = os.path.join(out_root, "llm_llama33_dual_p50", "postmerge.csv")
        _, stats = run_merge(
            w1_csv,
            p1_csv,
            model=args.main_model,
            max_pairs=50,
            dual_signal=True,
            accept_all=False,
            skip_existing=args.skip_existing,
            sleep=args.sleep,
        )
        m = eval_csv(p1_csv)
        m.update(
            {
                "id": "P1",
                "method": f"LLM on W1 ({args.main_model}, dual, max50)",
                **stats,
            }
        )
        rows.append(m)

        # A1 — no dual-signal
        a1_csv = os.path.join(out_root, "abl_no_dual", "postmerge.csv")
        _, stats = run_merge(
            w1_csv,
            a1_csv,
            model=args.main_model,
            max_pairs=50,
            dual_signal=False,
            accept_all=False,
            skip_existing=args.skip_existing,
            sleep=args.sleep,
        )
        m = eval_csv(a1_csv)
        m.update(
            {
                "id": "A1",
                "method": f"Ablation no dual ({args.main_model}, max50)",
                **stats,
            }
        )
        rows.append(m)

        # A2 — mistral
        a2_csv = os.path.join(out_root, "abl_mistral_dual_p50", "postmerge.csv")
        _, stats = run_merge(
            w1_csv,
            a2_csv,
            model=args.ablation_model,
            max_pairs=50,
            dual_signal=True,
            accept_all=False,
            skip_existing=args.skip_existing,
            sleep=args.sleep,
        )
        m = eval_csv(a2_csv)
        m.update(
            {
                "id": "A2",
                "method": f"Ablation model ({args.ablation_model}, dual, max50)",
                **stats,
            }
        )
        rows.append(m)

        # A3 — pair cap 20
        a3_csv = os.path.join(out_root, "abl_llama33_dual_p20", "postmerge.csv")
        _, stats = run_merge(
            w1_csv,
            a3_csv,
            model=args.main_model,
            max_pairs=20,
            dual_signal=True,
            accept_all=False,
            skip_existing=args.skip_existing,
            sleep=args.sleep,
        )
        m = eval_csv(a3_csv)
        m.update(
            {
                "id": "A3",
                "method": f"Ablation pair cap ({args.main_model}, dual, max20)",
                **stats,
            }
        )
        rows.append(m)

    write_summary(rows, out_root)
    print("\nPost-merge study complete.")


if __name__ == "__main__":
    main()
