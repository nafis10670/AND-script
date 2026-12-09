#!/usr/bin/env python3
"""Create code + data zip archives for sending the benchmark to your professor."""

from __future__ import annotations

import argparse
import os
import zipfile
from datetime import date

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

CODE_FILES = [
    "run_benchmark.py",
    "run_postmerge_study.py",
    "evaluate_benchmark.py",
    "whoiswho_wu_disambiguator.py",
    "whoiswho_llm_postmerge.py",
    "whoiswho_fetch_citations.py",
    "whoiswho_to_musescorer_csv.py",
    "muse_scorer_improved.py",
    "download_whoiswho_data.py",
    "requirements.txt",
    "PROFESSOR_README.md",
    "POSTMERGE_STUDY_README.md",
    "EXTENDED_BASELINE_README.md",
    "v3/README.md",
]

POSTMERGE_CODE_FILES = [
    "run_postmerge_study.py",
    "whoiswho_wu_disambiguator.py",
    "whoiswho_llm_postmerge.py",
    "evaluate_benchmark.py",
    "whoiswho_fetch_citations.py",
    "download_whoiswho_data.py",
    "requirements.txt",
    "PROFESSOR_README.md",
    "POSTMERGE_STUDY_README.md",
    "EXTENDED_BASELINE_README.md",
    "v3/README.md",
]

EXTENDED_BASELINE_CODE_FILES = POSTMERGE_CODE_FILES + [
    "and_baseline_common.py",
    "evaluate_extended_study.py",
    "baseline_threshold_merge.py",
    "baseline_specter_hac.py",
    "baseline_pairwise_lgbm.py",
    "run_official_snd_baseline.py",
    "run_extended_baseline_study.py",
    "test_extended_baselines.py",
]

LLM_ON_BASELINES_CODE_FILES = [
    "run_llm_on_baselines.py",
    "whoiswho_llm_postmerge.py",
    "run_postmerge_study.py",
    "and_baseline_common.py",
    "evaluate_extended_study.py",
    "LLM_ON_BASELINES_README.md",
    "requirements.txt",
]

DATA_FILES = [
    "v3/train_author.json",
    "v3/train_pub.json",
    "v3/whoiswho_citations.pkl",
]

OPTIONAL_REFERENCE = [
    "reference/whoiswho_wu_cit_run.csv",
    "reference/whoiswho_after_llm_smart_v2.csv",
    "reference/README.md",
]

POSTMERGE_REFERENCE = [
    "reference/postmerge_study_smoke/summary.md",
    "reference/postmerge_study_smoke/summary.json",
]


def add_files(zf: zipfile.ZipFile, paths: list[str], base: str) -> None:
    for rel in paths:
        full = os.path.join(base, rel)
        if not os.path.isfile(full):
            print(f"  skip (missing): {rel}")
            continue
        zf.write(full, rel.replace("\\", "/"))
        print(f"  + {rel}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--out-dir",
        default=os.path.join(SCRIPT_DIR, "handoff"),
        help="Directory for zip files (default: ./handoff/)",
    )
    ap.add_argument("--no-data", action="store_true", help="Code zip only (professor downloads data)")
    ap.add_argument(
        "--postmerge-only",
        action="store_true",
        help="Zip only post-merge study scripts (no MuseScorer / run_benchmark)",
    )
    ap.add_argument(
        "--extended-baselines",
        action="store_true",
        help="Zip post-merge plus reviewer-ready classical baseline scripts",
    )
    ap.add_argument(
        "--llm-on-baselines",
        action="store_true",
        help="Zip the Llama 3.3 post-merge cascade for completed baseline CSVs",
    )
    ap.add_argument(
        "--include-reference",
        action="store_true",
        help="Include reference CSVs and/or smoke summary for sanity checks",
    )
    args = ap.parse_args()
    selected_modes = [
        args.postmerge_only,
        args.extended_baselines,
        args.llm_on_baselines,
    ]
    if sum(bool(mode) for mode in selected_modes) > 1:
        ap.error("Choose only one handoff mode")

    os.makedirs(args.out_dir, exist_ok=True)
    stamp = date.today().isoformat()
    if args.llm_on_baselines:
        prefix = "llm_on_baselines"
    elif args.extended_baselines:
        prefix = "extended_and_baselines"
    elif args.postmerge_only:
        prefix = "postmerge_study"
    else:
        prefix = "author_disambiguation_benchmark"
    code_zip = os.path.join(args.out_dir, f"{prefix}_code_{stamp}.zip")
    data_zip = os.path.join(args.out_dir, f"{prefix}_data_{stamp}.zip")

    if args.llm_on_baselines:
        code_list = LLM_ON_BASELINES_CODE_FILES
    elif args.extended_baselines:
        code_list = EXTENDED_BASELINE_CODE_FILES
    elif args.postmerge_only:
        code_list = POSTMERGE_CODE_FILES
    else:
        code_list = CODE_FILES
    ref_list: list[str] = []
    if args.include_reference:
        ref_list = (
            POSTMERGE_REFERENCE
            if args.postmerge_only or args.extended_baselines
            else OPTIONAL_REFERENCE + POSTMERGE_REFERENCE
        )

    print(f"Writing {code_zip}")
    with zipfile.ZipFile(code_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        add_files(zf, code_list, SCRIPT_DIR)
        if ref_list:
            add_files(zf, ref_list, SCRIPT_DIR)

    if not args.no_data:
        print(f"\nWriting {data_zip}")
        with zipfile.ZipFile(data_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            add_files(zf, DATA_FILES, SCRIPT_DIR)

    print("\nHandoff zips ready in:", os.path.abspath(args.out_dir))
    if args.llm_on_baselines:
        readme = "LLM_ON_BASELINES_README.md"
    elif args.extended_baselines:
        readme = "EXTENDED_BASELINE_README.md"
    elif args.postmerge_only:
        readme = "POSTMERGE_STUDY_README.md"
    else:
        readme = "PROFESSOR_README.md"
    print(f"Send {readme} (inside code zip) to your professor with these files.")


if __name__ == "__main__":
    main()
