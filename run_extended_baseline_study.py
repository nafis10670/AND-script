#!/usr/bin/env python3
"""Orchestrate reviewer-ready classical AND baselines."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from baseline_pairwise_lgbm import run as run_pairwise
from baseline_specter_hac import run as run_specter
from baseline_threshold_merge import run as run_threshold


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--w1-csv", required=True, help="Wu+citation paper-level CSV")
    ap.add_argument("--data-dir", default="v3")
    ap.add_argument("--output-dir", default="results/extended_baselines")
    ap.add_argument(
        "--methods",
        default="threshold,specter,lgbm",
        help="Comma-separated: threshold,specter,lgbm,snd,evaluate",
    )
    ap.add_argument("--limit-names", type=int)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--specter-device")
    ap.add_argument("--specter-batch-size", type=int, default=16)
    ap.add_argument("--snd-python", default=sys.executable)
    ap.add_argument("--prior-study-dir")
    args = ap.parse_args()

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    valid = {"threshold", "specter", "lgbm", "snd", "evaluate"}
    unknown = set(methods) - valid
    if unknown:
        raise SystemExit(f"Unknown methods: {sorted(unknown)}")

    root = Path(args.output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    cache = root / "cache"
    w1 = str(Path(args.w1_csv).resolve())

    threshold_path = root / "threshold_merge" / "clusters.csv"
    if "threshold" in methods and not (args.skip_existing and threshold_path.is_file()):
        run_threshold(
            w1,
            str(root / "threshold_merge"),
            args.folds,
            args.seed,
            args.limit_names,
        )

    specter_path = root / "specter2_hac" / "clusters.csv"
    embedding_file = cache / "specter2_embeddings.npy"
    if "specter" in methods and not (args.skip_existing and specter_path.is_file()):
        run_specter(
            w1,
            str(root / "specter2_hac"),
            str(cache),
            args.folds,
            args.seed,
            args.limit_names,
            args.specter_batch_size,
            args.specter_device,
        )

    lgbm_path = root / "pairwise_lgbm" / "clusters.csv"
    if "lgbm" in methods and not (args.skip_existing and lgbm_path.is_file()):
        if not embedding_file.is_file():
            run_specter(
                w1,
                str(root / "specter2_hac"),
                str(cache),
                args.folds,
                args.seed,
                args.limit_names,
                args.specter_batch_size,
                args.specter_device,
            )
        run_pairwise(
            w1,
            str(root / "pairwise_lgbm"),
            str(cache),
            args.folds,
            args.seed,
            args.limit_names,
        )

    snd_path = root / "official_snd" / "clusters.csv"
    if "snd" in methods and not (args.skip_existing and snd_path.is_file()):
        cmd = [
            args.snd_python,
            str(Path(__file__).with_name("run_official_snd_baseline.py")),
            "--data-dir",
            str(Path(args.data_dir).resolve()),
            "--output-dir",
            str(root / "official_snd"),
            "--template-csv",
            w1,
            "--seed",
            str(args.seed),
        ]
        subprocess.run(cmd, check=True)

    if "evaluate" in methods or len(methods) > 0:
        study_dir = (
            Path(args.prior_study_dir).resolve()
            if args.prior_study_dir
            else root
        )
        cmd = [
            sys.executable,
            str(Path(__file__).with_name("evaluate_extended_study.py")),
            "--study-dir",
            str(study_dir),
            "--out-dir",
            str(root / "evaluation"),
        ]
        for method_id, path in (
            ("T1", threshold_path),
            ("U2", specter_path),
            ("S1", root / "pairwise_logistic" / "clusters.csv"),
            ("S2", lgbm_path),
            ("SND", snd_path),
        ):
            if path.is_file():
                cmd.extend(["--method", f"{method_id}={path}"])
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
