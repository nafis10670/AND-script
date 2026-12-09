#!/usr/bin/env python3
"""Run matched LLM and rule post-merge cascades on completed AND baselines."""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd

from and_baseline_common import load_cluster_csv, save_json
from run_postmerge_study import parse_merge_stats, run_cmd


SCRIPT_DIR = Path(__file__).resolve().parent
REQUIRED_LLM_COLUMNS = {
    "atomic_name",
    "author_id",
    "paper_id",
    "cluster_id",
    "coauthors",
    "keywords",
    "institution_norm",
}
BASELINE_PATHS = {
    "R1": ("postmerge", "rule_merge/clusters.csv"),
    "T1": ("extended", "threshold_merge/clusters.csv"),
    "U2": ("extended", "specter2_hac/clusters.csv"),
    "S1": ("extended", "pairwise_logistic/clusters.csv"),
    "S2": ("extended", "pairwise_lgbm/clusters.csv"),
    "SND": ("extended", "official_snd/clusters.csv"),
}


def parse_methods(raw: str) -> list[str]:
    methods = [item.strip().upper() for item in raw.split(",") if item.strip()]
    unknown = sorted(set(methods) - set(BASELINE_PATHS))
    if unknown:
        raise ValueError(f"Unknown methods: {unknown}")
    if len(methods) != len(set(methods)):
        raise ValueError("Methods must not be repeated")
    return methods


def resolve_sources(
    postmerge_dir: Path, extended_dir: Path, methods: list[str]
) -> dict[str, Path]:
    roots = {"postmerge": postmerge_dir, "extended": extended_dir}
    sources: dict[str, Path] = {}
    for method in methods:
        root_name, relative = BASELINE_PATHS[method]
        path = (roots[root_name] / relative).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"{method} input does not exist: {path}")
        sources[method] = path
    return sources


def validate_sources(sources: dict[str, Path]) -> tuple[dict[str, pd.DataFrame], list[str]]:
    frames: dict[str, pd.DataFrame] = {}
    expected_keys: set[tuple[str, str]] | None = None
    expected_method: str | None = None
    expected_names: set[str] | None = None
    for method, path in sources.items():
        df = load_cluster_csv(path)
        missing = REQUIRED_LLM_COLUMNS - set(df.columns)
        if missing:
            raise ValueError(f"{method} input is missing LLM columns: {sorted(missing)}")
        keys = set(zip(df["atomic_name"].astype(str), df["paper_id"].astype(str)))
        names = set(df["atomic_name"].astype(str))
        if expected_keys is None:
            expected_keys = keys
            expected_names = names
            expected_method = method
        elif keys != expected_keys:
            assert expected_method is not None
            raise ValueError(
                f"Paper/name set mismatch: {method} differs from {expected_method}; "
                f"missing={len(expected_keys - keys)}, extra={len(keys - expected_keys)}"
            )
        elif names != expected_names:
            raise ValueError(f"Atomic-name set mismatch in {method}")
        frames[method] = df
    return frames, sorted(expected_names or [])


def choose_names(all_names: list[str], limit: int | None, seed: int) -> list[str]:
    ordered = sorted(all_names)
    if limit is None:
        return ordered
    if limit <= 0:
        raise ValueError("--limit-names must be positive")
    if limit > len(ordered):
        raise ValueError(
            f"--limit-names={limit} exceeds the {len(ordered)} available names"
        )
    rng = random.Random(seed)
    return sorted(rng.sample(ordered, limit))


def materialize_subsets(
    frames: dict[str, pd.DataFrame], selected_names: list[str], input_dir: Path
) -> dict[str, Path]:
    input_dir.mkdir(parents=True, exist_ok=True)
    selected = set(selected_names)
    outputs: dict[str, Path] = {}
    expected_keys: set[tuple[str, str]] | None = None
    for method, df in frames.items():
        subset = df[df["atomic_name"].astype(str).isin(selected)].copy()
        present = set(subset["atomic_name"].astype(str))
        if present != selected:
            raise ValueError(f"{method} is missing selected names: {sorted(selected-present)}")
        keys = set(zip(subset["atomic_name"].astype(str), subset["paper_id"].astype(str)))
        if expected_keys is not None and keys != expected_keys:
            raise ValueError(f"Subset row universe differs for {method}")
        expected_keys = keys
        path = input_dir / f"{method}.csv"
        subset.to_csv(path, index=False)
        outputs[method] = path
    return outputs


def count_candidates(input_csv: Path, max_pairs: int) -> int:
    cmd = [
        sys.executable,
        str(SCRIPT_DIR / "whoiswho_llm_postmerge.py"),
        "--input",
        str(input_csv),
        "--out",
        os.devnull,
        "--mode",
        "smart",
        "--require-dual-signal",
        "--max-pairs-per-name",
        str(max_pairs),
        "--dry-run",
    ]
    log = run_cmd(cmd)
    match = re.search(r"would call LLM up to (\d+) times", log)
    if not match:
        raise RuntimeError(f"Could not parse dry-run candidate count for {input_csv}")
    return int(match.group(1))


def preflight_ollama(model: str, host: str | None = None) -> None:
    try:
        proc = subprocess.run(
            ["ollama", "show", model],
            cwd=SCRIPT_DIR,
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError as exc:
        raise RuntimeError("Ollama executable was not found") from exc
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()
        raise RuntimeError(f"Ollama model {model!r} is unavailable: {detail}")
    try:
        import ollama

        client = ollama.Client(host=host) if host else ollama.Client()
        client.chat(
            model=model,
            messages=[{"role": "user", "content": "Reply with YES only."}],
            options={"temperature": 0, "num_predict": 1},
        )
    except Exception as exc:
        raise RuntimeError(
            f"Ollama model {model!r} could not complete a preflight inference: {exc}"
        ) from exc


def cluster_count(path: Path) -> int:
    return int(load_cluster_csv(path)["cluster_id"].nunique())


def run_arm(
    *,
    input_csv: Path,
    output_csv: Path,
    model: str,
    backend: str,
    ollama_host: str | None,
    max_pairs: int,
    sleep: float,
    accept_all: bool,
    skip_existing: bool,
    fresh: bool,
) -> dict[str, Any]:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    before_clusters = cluster_count(input_csv)
    if skip_existing and output_csv.is_file():
        after_clusters = cluster_count(output_csv)
        return {
            "status": "skipped_existing",
            "output": str(output_csv),
            "clusters_before": before_clusters,
            "clusters_after": after_clusters,
            "merges": before_clusters - after_clusters,
        }

    checkpoint = Path(f"{output_csv}_postmerge.ckpt.json")
    cmd = [
        sys.executable,
        str(SCRIPT_DIR / "whoiswho_llm_postmerge.py"),
        "--input",
        str(input_csv),
        "--out",
        str(output_csv),
        "--mode",
        "smart",
        "--require-dual-signal",
        "--max-pairs-per-name",
        str(max_pairs),
        "--sleep",
        str(sleep),
    ]
    if fresh:
        cmd.append("--fresh")
    elif checkpoint.is_file():
        cmd.append("--resume")
    if accept_all:
        cmd.append("--accept-all")
    else:
        cmd.extend(["--backend", backend, "--model", model])
        if ollama_host:
            cmd.extend(["--ollama-host", ollama_host])

    started = time.time()
    log = run_cmd(cmd)
    elapsed = time.time() - started
    stats = parse_merge_stats(log)
    after_clusters = cluster_count(output_csv)
    if after_clusters > before_clusters:
        raise RuntimeError(
            f"Merge-only invariant failed for {output_csv}: "
            f"{before_clusters} -> {after_clusters} clusters"
        )
    return {
        "status": "completed",
        "output": str(output_csv),
        "elapsed_seconds": elapsed,
        "clusters_before": before_clusters,
        "clusters_after": after_clusters,
        "merges": before_clusters - after_clusters,
        **stats,
    }


def evaluate(
    output_dir: Path,
    subset_inputs: dict[str, Path],
    arm_paths: dict[str, dict[str, Path]],
    bootstrap: int,
    seed: int,
) -> None:
    cmd = [
        sys.executable,
        str(SCRIPT_DIR / "evaluate_extended_study.py"),
        "--study-dir",
        str(output_dir / "_study"),
        "--out-dir",
        str(output_dir / "evaluation"),
        "--bootstrap",
        str(bootstrap),
        "--seed",
        str(seed),
    ]
    comparisons: list[tuple[str, str]] = []
    for method, base_path in subset_inputs.items():
        cmd.extend(["--method", f"{method}={base_path}"])
        llm_id, rule_id = f"{method}L", f"{method}R"
        llm_path = arm_paths[method]["llm"]
        rule_path = arm_paths[method]["rule"]
        if llm_path.is_file():
            cmd.extend(["--method", f"{llm_id}={llm_path}"])
            comparisons.append((llm_id, method))
        if rule_path.is_file():
            cmd.extend(["--method", f"{rule_id}={rule_path}"])
            comparisons.append((rule_id, method))
        if llm_path.is_file() and rule_path.is_file():
            comparisons.append((llm_id, rule_id))
    for left, right in comparisons:
        cmd.extend(["--comparison", f"{left}={right}"])
    run_cmd(cmd)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--postmerge-dir", default="results/postmerge_study")
    ap.add_argument("--extended-dir", default="results/extended_baselines")
    ap.add_argument("--output-dir", default="results/llm_on_baselines")
    ap.add_argument("--methods", default="R1,T1,U2,S1,S2,SND")
    ap.add_argument(
        "--limit-names",
        type=int,
        default=None,
        help="Optional deterministic subset. Omit to use every available name.",
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model", default="llama3.3")
    ap.add_argument("--backend", choices=("ollama", "openai"), default="ollama")
    ap.add_argument("--ollama-host")
    ap.add_argument("--max-pairs-per-name", type=int, default=50)
    ap.add_argument("--sleep", type=float, default=0.0)
    ap.add_argument("--bootstrap", type=int, default=5000)
    ap.add_argument("--dry-run-only", action="store_true")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--no-rule-controls", action="store_true")
    args = ap.parse_args()

    methods = parse_methods(args.methods)
    postmerge_dir = Path(args.postmerge_dir).resolve()
    extended_dir = Path(args.extended_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    sources = resolve_sources(postmerge_dir, extended_dir, methods)
    frames, all_names = validate_sources(sources)
    selected_names = choose_names(all_names, args.limit_names, args.seed)
    subset_inputs = materialize_subsets(
        frames, selected_names, output_dir / "inputs"
    )

    manifest_path = output_dir / "run_manifest.json"
    manifest: dict[str, Any] = {
        "status": "dry_run" if args.dry_run_only else "running",
        "created_at_epoch": time.time(),
        "methods": methods,
        "source_paths": {key: str(value) for key, value in sources.items()},
        "selected_names": selected_names,
        "limit_names": args.limit_names,
        "seed": args.seed,
        "model": args.model,
        "backend": args.backend,
        "max_pairs_per_name": args.max_pairs_per_name,
        "require_dual_signal": True,
        "arms": {},
    }
    save_json(manifest_path, manifest)

    for method, input_csv in subset_inputs.items():
        manifest["arms"][method] = {
            "input": str(input_csv),
            "records": int(len(load_cluster_csv(input_csv))),
            "candidate_pairs": count_candidates(
                input_csv, args.max_pairs_per_name
            ),
        }
        save_json(manifest_path, manifest)

    if args.dry_run_only:
        print(f"Dry-run manifest: {manifest_path}")
        return
    arm_paths: dict[str, dict[str, Path]] = {}
    try:
        if args.backend == "ollama":
            preflight_ollama(args.model, args.ollama_host)
        for method, input_csv in subset_inputs.items():
            method_dir = output_dir / method
            arm_paths[method] = {
                "rule": method_dir / "rule" / "clusters.csv",
                "llm": method_dir / "llm" / "postmerge.csv",
            }
            if not args.no_rule_controls:
                manifest["arms"][method]["rule"] = run_arm(
                    input_csv=input_csv,
                    output_csv=arm_paths[method]["rule"],
                    model=args.model,
                    backend=args.backend,
                    ollama_host=args.ollama_host,
                    max_pairs=args.max_pairs_per_name,
                    sleep=0.0,
                    accept_all=True,
                    skip_existing=args.skip_existing,
                    fresh=args.fresh,
                )
                save_json(manifest_path, manifest)
            manifest["arms"][method]["llm"] = run_arm(
                input_csv=input_csv,
                output_csv=arm_paths[method]["llm"],
                model=args.model,
                backend=args.backend,
                ollama_host=args.ollama_host,
                max_pairs=args.max_pairs_per_name,
                sleep=args.sleep,
                accept_all=False,
                skip_existing=args.skip_existing,
                fresh=args.fresh,
            )
            save_json(manifest_path, manifest)

        evaluate(
            output_dir,
            subset_inputs,
            arm_paths,
            args.bootstrap,
            args.seed,
        )
        llm_merges = sum(
            int(arm.get("llm", {}).get("merges", 0))
            for arm in manifest["arms"].values()
        )
        manifest["llm_merges_total"] = llm_merges
        if llm_merges == 0:
            manifest["warnings"] = [
                "The LLM accepted no candidate pairs. Treat this as degenerate "
                "all-NO behavior and inspect the model/prompt before scaling up."
            ]
        manifest["status"] = "completed"
        manifest["completed_at_epoch"] = time.time()
        manifest["evaluation_dir"] = str(output_dir / "evaluation")
        save_json(manifest_path, manifest)
    except BaseException as exc:
        manifest["status"] = "failed"
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        save_json(manifest_path, manifest)
        raise

    print(f"Completed LLM-on-baselines study: {output_dir}")


if __name__ == "__main__":
    main()
