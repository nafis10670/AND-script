#!/usr/bin/env python3
"""
Unified benchmark runner: Wu graph, post-merge smart v2, MuseScorer improved.

Usage:
  python run_benchmark.py --data-dir v3 --output-dir results/mistral --model mistral --method all
  python run_benchmark.py --data-dir v3 --output-dir results --models mistral,phi4 --method postmerge,musescorer
  python run_benchmark.py --data-dir v3 --output-dir results/smoke --model mistral --limit-names 3 --method all
  python run_benchmark.py --data-dir v3 --validate-only
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from typing import List, Optional

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def run_cmd(cmd: List[str], cwd: str | None = None) -> None:
    print("\n>>", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd or SCRIPT_DIR, check=True)


def validate_data(data_dir: str) -> dict:
    train_author = os.path.join(data_dir, "train_author.json")
    train_pub = os.path.join(data_dir, "train_pub.json")
    if not os.path.isfile(train_author) or not os.path.isfile(train_pub):
        raise SystemExit(f"Missing {train_author} or {train_pub}")

    with open(train_author, "r", encoding="utf-8") as f:
        train_author_data = json.load(f)
    with open(train_pub, "r", encoding="utf-8") as f:
        train_pub_data = json.load(f)

    n_names = len(train_author_data)
    n_papers = len(train_pub_data)
    stats = {"atomic_names": n_names, "papers_in_pub": n_papers, "data_dir": data_dir}
    print(f"Data OK: {n_names:,} atomic names, {n_papers:,} papers in train_pub.json")
    return stats


def parse_methods(method_arg: str) -> List[str]:
    allowed = {"wu", "postmerge", "musescorer", "all", "evaluate"}
    parts = [m.strip().lower() for m in method_arg.split(",") if m.strip()]
    if "all" in parts:
        return ["wu", "postmerge", "musescorer", "evaluate"]
    for p in parts:
        if p not in allowed:
            raise SystemExit(f"Unknown method: {p}. Use: wu, postmerge, musescorer, all, evaluate")
    if "evaluate" not in parts and any(p in parts for p in ("wu", "postmerge", "musescorer")):
        parts.append("evaluate")
    return parts


def parse_models(model: str | None, models: str | None) -> List[str]:
    if models:
        return [m.strip() for m in models.split(",") if m.strip()]
    if model:
        return [model.strip()]
    return ["mistral"]


def citation_pkl_path(data_dir: str) -> str:
    return os.path.join(data_dir, "whoiswho_citations.pkl")


def musescorer_csv_path(data_dir: str, limit_names: int | None = None) -> str:
    if limit_names:
        return os.path.join(data_dir, f"whoiswho_musescorer_limit{limit_names}.csv")
    return os.path.join(data_dir, "whoiswho_musescorer.csv")


def maybe_fetch_citations(data_dir: str, fetch: bool, limit_names: int | None) -> str:
    pkl = citation_pkl_path(data_dir)
    if os.path.isfile(pkl) and not fetch:
        print(f"Using existing citation index: {pkl}")
        return pkl

    train_author = os.path.join(data_dir, "train_author.json")
    train_pub = os.path.join(data_dir, "train_pub.json")
    cmd = [
        sys.executable,
        os.path.join(SCRIPT_DIR, "whoiswho_fetch_citations.py"),
        "--train-author",
        train_author,
        "--train-pub",
        train_pub,
        "--out",
        pkl,
    ]
    if limit_names:
        cmd.extend(["--limit-papers", str(max(500, limit_names * 200))])
    run_cmd(cmd)
    return pkl


def maybe_build_musescorer_csv(data_dir: str, limit_names: int | None, skip_existing: bool) -> str:
    out_csv = musescorer_csv_path(data_dir, limit_names)
    if skip_existing and os.path.isfile(out_csv):
        print(f"Using existing MuseScorer CSV: {out_csv}")
        return out_csv

    cmd = [
        sys.executable,
        os.path.join(SCRIPT_DIR, "whoiswho_to_musescorer_csv.py"),
        "--data-dir",
        data_dir,
        "--out",
        out_csv,
    ]
    if limit_names:
        cmd.extend(["--limit-names", str(limit_names)])
    run_cmd(cmd)
    return out_csv


def run_wu(
    data_dir: str,
    output_dir: str,
    theta: float,
    limit_names: int | None,
    citation_index: str | None,
    skip_existing: bool,
) -> str:
    os.makedirs(output_dir, exist_ok=True)
    out_csv = os.path.join(output_dir, "wu_graph.csv")
    if skip_existing and os.path.isfile(out_csv):
        print(f"[skip] Wu graph: {out_csv}")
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


def run_postmerge(
    wu_csv: str,
    output_dir: str,
    model: str,
    llm_backend: str,
    ollama_host: str | None,
    resume: bool,
    skip_existing: bool,
) -> str:
    os.makedirs(output_dir, exist_ok=True)
    out_csv = os.path.join(output_dir, "postmerge_smart_v2.csv")
    if skip_existing and os.path.isfile(out_csv) and not resume:
        print(f"[skip] Post-merge: {out_csv}")
        return out_csv

    cmd = [
        sys.executable,
        os.path.join(SCRIPT_DIR, "whoiswho_llm_postmerge.py"),
        "-i",
        wu_csv,
        "-o",
        out_csv,
        "--backend",
        llm_backend,
        "--model",
        model,
        "--mode",
        "smart",
        "--require-dual-signal",
        "--sleep",
        "0",
    ]
    if resume:
        cmd.append("--resume")
    else:
        cmd.append("--fresh")
    if ollama_host:
        cmd.extend(["--ollama-host", ollama_host])
    run_cmd(cmd)
    return out_csv


def run_musescorer(
    musescorer_csv: str,
    output_dir: str,
    model: str,
    k: int,
    resume: bool,
    skip_existing: bool,
    names_file: str | None,
    name_from: int | None,
    name_to: int | None,
    limit_names: int | None,
) -> str:
    ms_out = os.path.join(output_dir, "musescorer")
    os.makedirs(ms_out, exist_ok=True)

    cmd = [
        sys.executable,
        os.path.join(SCRIPT_DIR, "muse_scorer_improved.py"),
        "--csv",
        musescorer_csv,
        "--all",
        "--k",
        str(k),
        "--llm",
        model,
        "--output-dir",
        ms_out,
        "--log-every",
        "50",
    ]
    if resume:
        cmd.append("--resume")
    if skip_existing and not resume:
        pass  # musescorer resume handles per-name skip when --resume set
    if names_file:
        cmd.extend(["--names-file", names_file])
    if name_from is not None:
        cmd.extend(["--name-from", str(name_from)])
    if name_to is not None:
        cmd.extend(["--name-to", str(name_to)])
    elif limit_names and name_from is None and not names_file:
        cmd.extend(["--name-from", "0", "--name-to", str(limit_names - 1)])

    run_cmd(cmd)
    return ms_out


def run_evaluate(output_dir: str, model: str) -> None:
    cmd = [
        sys.executable,
        os.path.join(SCRIPT_DIR, "evaluate_benchmark.py"),
        "--output-dir",
        output_dir,
        "--model",
        model,
    ]
    run_cmd(cmd)


def main() -> None:
    ap = argparse.ArgumentParser(description="Unified author disambiguation benchmark")
    ap.add_argument("--data-dir", default="v3", help="WhoIsWho data directory")
    ap.add_argument("--output-dir", default="results", help="Results root directory")
    ap.add_argument(
        "--method",
        default="all",
        help="Comma-separated: wu, postmerge, musescorer, all, evaluate",
    )
    ap.add_argument("--model", default=None, help="Single Ollama/OpenAI model")
    ap.add_argument("--models", default=None, help="Comma-separated models (e.g. mistral,phi4)")
    ap.add_argument("--llm-backend", default="ollama", choices=("ollama", "openai"))
    ap.add_argument("--ollama-host", default=None)
    ap.add_argument("--fetch-citations", action="store_true", help="Build citation pkl if missing")
    ap.add_argument("--skip-existing", action="store_true", help="Skip steps when output exists")
    ap.add_argument("--limit-names", type=int, default=None, help="First N atomic names (debug)")
    ap.add_argument("--resume", action="store_true", help="Resume post-merge / MuseScorer checkpoints")
    ap.add_argument("--k", type=int, default=15, help="MuseScorer KNN")
    ap.add_argument("--theta", type=float, default=0.12, help="Wu graph threshold")
    ap.add_argument("--validate-only", action="store_true", help="Only validate data files and exit")
    ap.add_argument("--names-file", default=None, help="MuseScorer: one atomic_name per line")
    ap.add_argument("--name-from", type=int, default=None)
    ap.add_argument("--name-to", type=int, default=None)
    args = ap.parse_args()

    data_dir = os.path.abspath(args.data_dir)
    validate_data(data_dir)
    if args.validate_only:
        return

    methods = parse_methods(args.method)
    models = parse_models(args.model, args.models)

    citation_index: str | None = None
    if "wu" in methods or "postmerge" in methods:
        pkl = citation_pkl_path(data_dir)
        if os.path.isfile(pkl):
            citation_index = pkl
            print(f"Using citation index: {pkl}")
        elif args.fetch_citations:
            citation_index = maybe_fetch_citations(
                data_dir, fetch=True, limit_names=args.limit_names
            )
        else:
            print(
                "Warning: whoiswho_citations.pkl not found — Wu graph runs metadata-only. "
                "Use --fetch-citations or place the pkl in --data-dir."
            )
            citation_index = None

    musescorer_csv: str | None = None
    if "musescorer" in methods:
        musescorer_csv = maybe_build_musescorer_csv(
            data_dir, args.limit_names, args.skip_existing
        )

    wu_csv_shared: str | None = None
    if "wu" in methods or "postmerge" in methods:
        # Wu graph is model-independent: run once under output-dir root
        wu_out_root = os.path.join(os.path.abspath(args.output_dir), "_shared")
        wu_csv_shared = run_wu(
            data_dir,
            wu_out_root,
            args.theta,
            args.limit_names,
            citation_index,
            args.skip_existing,
        )

    for model in models:
        model_out = os.path.join(os.path.abspath(args.output_dir), model)
        os.makedirs(model_out, exist_ok=True)
        print(f"\n{'='*70}\nModel: {model} -> {model_out}\n{'='*70}")

        wu_csv = wu_csv_shared
        if wu_csv and "wu" in methods:
            # Copy/symlink reference for evaluate in model dir
            model_wu = os.path.join(model_out, "wu_graph.csv")
            if not os.path.isfile(model_wu):
                import shutil
                shutil.copy2(wu_csv, model_wu)
            wu_csv = model_wu

        if "postmerge" in methods:
            if not wu_csv:
                wu_csv = os.path.join(model_out, "wu_graph.csv")
                if not os.path.isfile(wu_csv) and wu_csv_shared:
                    import shutil
                    shutil.copy2(wu_csv_shared, wu_csv)
            if not os.path.isfile(wu_csv or ""):
                raise SystemExit("Post-merge requires wu_graph.csv; run --method wu first.")
            run_postmerge(
                wu_csv,
                model_out,
                model,
                args.llm_backend,
                args.ollama_host,
                args.resume,
                args.skip_existing,
            )

        if "musescorer" in methods and musescorer_csv:
            run_musescorer(
                musescorer_csv,
                model_out,
                model,
                args.k,
                args.resume,
                args.skip_existing,
                args.names_file,
                args.name_from,
                args.name_to,
                args.limit_names,
            )

        if "evaluate" in methods:
            run_evaluate(model_out, model)

    print("\nBenchmark complete.")


if __name__ == "__main__":
    main()
