#!/usr/bin/env python3
"""Adapter for a strict train-only rerun of the official WhoIsWho SND pipeline.

Run this script from a dedicated environment created for WhoIsWho/requirements.txt.
It stages only the na-v3 train split and deliberately avoids valid/test text when
training Word2Vec and paper embeddings.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
TOOLKIT = ROOT / "WhoIsWho"


def check_dependencies() -> list[str]:
    required = ["gensim", "sklearn", "networkx", "numpy"]
    return [name for name in required if importlib.util.find_spec(name) is None]


def stage_train(data_dir: Path) -> Path:
    target = TOOLKIT / "whoiswho" / "dataset" / "data" / "v3" / "SND" / "train"
    target.mkdir(parents=True, exist_ok=True)
    for filename in ("train_author.json", "train_pub.json"):
        source = data_dir / filename
        if not source.is_file():
            raise FileNotFoundError(source)
        shutil.copy2(source, target / filename)
    return target.parent


def write_train_only_plain_text(train_pub: Path, processed_root: Path) -> None:
    import re

    pubs = json.loads(train_pub.read_text(encoding="utf-8"))
    out = processed_root / "extract_text" / "plain_text.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    punctuation = re.compile(r"[^\w\s]+", re.UNICODE)
    with out.open("w", encoding="utf-8") as handle:
        for pub in pubs.values():
            fields = [
                str(pub.get("title") or ""),
                " ".join(str(v) for v in (pub.get("keywords") or [])),
                str(pub.get("venue") or ""),
                str(pub.get("abstract") or ""),
                " ".join(
                    str(author.get("org") or "") for author in (pub.get("authors") or [])
                ),
            ]
            text = punctuation.sub(" ", " ".join(fields).lower())
            handle.write(" ".join(text.split()) + "\n")


def prepare_assets(data_dir: Path, force: bool = False) -> dict:
    sys.path.insert(0, str(TOOLKIT))
    from whoiswho.config import version2path
    from whoiswho.dataset.data_process import (
        dump_features_relations_to_file,
        dump_name_pubs,
    )
    from whoiswho.featureGenerator.sndFeature.semantic_features import (
        dump_paper_emb,
        train_w2v_model,
    )

    raw_root = stage_train(data_dir)
    version = {"name": "v3", "task": "SND", "type": "train"}
    paths = version2path(version)
    processed = Path(paths["processed_data_root"])
    saved = TOOLKIT / "whoiswho" / "saved" / "snd-embs"
    if force:
        shutil.rmtree(processed, ignore_errors=True)
        shutil.rmtree(saved, ignore_errors=True)

    dump_name_pubs(str(raw_root), str(processed))
    dump_features_relations_to_file(str(raw_root), str(processed))
    write_train_only_plain_text(
        raw_root / "train" / "train_pub.json", processed
    )
    model_path = processed / "out" / "model" / "tvt.model"
    if not model_path.is_file():
        train_w2v_model(str(processed))
    generated = processed / "snd-embs"
    if not generated.is_dir() or not any(generated.iterdir()):
        try:
            # The official helper loops over train/valid/test. Train is generated
            # first; missing valid data is expected and intentionally ignored.
            dump_paper_emb(str(raw_root), str(processed), model_name="tvt")
        except FileNotFoundError:
            pass
    if not generated.is_dir() or not any(generated.iterdir()):
        raise RuntimeError("Official semantic embedding generation produced no train assets")
    saved.parent.mkdir(parents=True, exist_ok=True)
    if saved.exists():
        shutil.rmtree(saved)
    shutil.copytree(generated, saved)
    return {
        "raw_root": str(raw_root),
        "processed_root": str(processed),
        "saved_embeddings": str(saved),
        "train_only": True,
    }


def run_snd(seed: int = 42) -> Path:
    random.seed(seed)
    np.random.seed(seed)
    sys.path.insert(0, str(TOOLKIT))
    from whoiswho.training.AutoTrainSND import SNDTrainer

    trainer = SNDTrainer(
        {"name": "v3", "task": "SND", "type": "train"}
    )
    trainer.fit(datatype="train")
    path = (
        TOOLKIT
        / "whoiswho"
        / "training"
        / "SND_result"
        / "result.train.json"
    )
    if not path.is_file():
        raise RuntimeError(f"SND did not create {path}")
    return path


def convert_result(
    result_json: Path,
    data_dir: Path,
    output_csv: Path,
    template_csv: Path | None = None,
) -> None:
    predictions = json.loads(result_json.read_text(encoding="utf-8"))
    if template_csv:
        df = pd.read_csv(template_csv)
    else:
        from whoiswho_wu_disambiguator import build_dataframe

        authors = json.loads((data_dir / "train_author.json").read_text(encoding="utf-8"))
        pubs = json.loads((data_dir / "train_pub.json").read_text(encoding="utf-8"))
        df = build_dataframe(authors, pubs)
    assignment: dict[tuple[str, str], int] = {}
    next_id = 0
    for name in sorted(predictions):
        for cluster in predictions[name]:
            for pid in cluster:
                assignment[(str(name), str(pid))] = next_id
            next_id += 1
    missing = [
        (str(row.atomic_name), str(row.paper_id))
        for row in df.itertuples()
        if (str(row.atomic_name), str(row.paper_id)) not in assignment
    ]
    if missing:
        raise ValueError(f"SND output misses {len(missing)} papers; first={missing[0]}")
    df["cluster_id"] = [
        assignment[(str(row.atomic_name), str(row.paper_id))]
        for row in df.itertuples()
    ]
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)


def preflight(data_dir: Path) -> dict:
    missing = check_dependencies()
    status = {
        "toolkit": str(TOOLKIT),
        "toolkit_present": TOOLKIT.is_dir(),
        "missing_dependencies": missing,
        "train_author": (data_dir / "train_author.json").is_file(),
        "train_pub": (data_dir / "train_pub.json").is_file(),
        "isolated_environment_required": True,
    }
    return status


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="v3")
    ap.add_argument("--output-dir", default="results/extended_baselines/official_snd")
    ap.add_argument("--template-csv", help="Optional W1 CSV to preserve exact row schema")
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--prepare-only", action="store_true")
    ap.add_argument("--force-assets", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    data_dir = Path(args.data_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    status = preflight(data_dir)
    (output_dir / "preflight.json").write_text(
        json.dumps(status, indent=2), encoding="utf-8"
    )
    if args.preflight:
        print(json.dumps(status, indent=2))
        if status["missing_dependencies"]:
            raise SystemExit(2)
        return
    if status["missing_dependencies"]:
        raise SystemExit(
            "Missing legacy SND dependencies: "
            + ", ".join(status["missing_dependencies"])
            + ". Use an isolated environment with WhoIsWho/requirements.txt."
        )
    metadata = prepare_assets(data_dir, args.force_assets)
    (output_dir / "asset_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    if args.prepare_only:
        return
    result = run_snd(args.seed)
    output_csv = output_dir / "clusters.csv"
    convert_result(
        result,
        data_dir,
        output_csv,
        Path(args.template_csv).resolve() if args.template_csv else None,
    )
    print(f"SND-all official-code, train-only rerun: {output_csv}")


if __name__ == "__main__":
    main()
