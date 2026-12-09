#!/usr/bin/env python3
"""
Comparison script for evaluating author disambiguation methods.

This script runs both replica.py (pairwise comparison) and muse_scorer_disambiguation.py
(MuseScorer pipeline) on the same dataset and compares their performance metrics.

Usage:
    python compare_methods.py --csv dblp_data/dblp_subset.csv --name "Y Zhang" --out comparison_results.csv
"""

import argparse
import subprocess
import json
import csv
import os
import time
from typing import Dict, Optional, List
import hashlib
from collections import Counter
from sklearn.metrics import adjusted_rand_score, adjusted_mutual_info_score, v_measure_score
import pandas as pd


def generate_pub_id(row):
    """Generate a consistent deterministic ID for a publication record."""
    def safe_str(val):
        if pd.isna(val): return ""
        s = str(val).strip()
        if s.endswith(".0"):
            return s[:-2]
        return s

    title = safe_str(row.get("title"))
    year = safe_str(row.get("year"))
    venue = safe_str(row.get("venue"))
    
    text = f'{title}||{year}||{venue}'
    return hashlib.md5(text.encode("utf-8")).hexdigest()[:16]


def parse_json_from_stdout(stdout: str) -> Optional[Dict]:
    """Attempt to extract a JSON object from arbitrary stdout text."""
    if not stdout:
        return None
    stdout = stdout.strip()
    # Try whole string first
    try:
        return json.loads(stdout)
    except json.JSONDecodeError:
        pass

    # Try substring between first '{' and last '}'
    start = stdout.find("{")
    end = stdout.rfind("}")
    if start != -1 and end != -1 and end > start:
        snippet = stdout[start : end + 1]
        try:
            return json.loads(snippet)
        except json.JSONDecodeError:
            pass

    # Fall back to line-by-line search
    for line in stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            return json.loads(line)
        except json.JSONDecodeError:
            continue
    return None


def _format_cmd_for_print(cmd_parts: list[str]) -> str:
    """
    Pretty-print a command line with quotes around args that contain spaces,
    so users can safely copy/paste it in shells like PowerShell.
    """
    def q(s: str) -> str:
        if any(ch.isspace() for ch in s):
            return f"\"{s}\""
        return s
    return " ".join(q(x) for x in cmd_parts)


def _ensure_pub_id(df: pd.DataFrame) -> pd.DataFrame:
    if "pub_id" not in df.columns:
        df = df.copy()
        df["pub_id"] = df.apply(generate_pub_id, axis=1)
    return df


def _pairwise_prf(y_true: List, y_pred: List):
    """
    Compute pairwise Precision, Recall, and F1 efficiently using cluster counts
    instead of enumerating O(N^2) pairs.
    """
    n = len(y_true)
    if n <= 1:
        return 1.0, 1.0, 1.0
    
    # Convert to cluster IDs if they aren't already integers
    # Map labels to 0..K-1
    def to_ids(labels):
        uniques = list(set(labels))
        mapping = {u: i for i, u in enumerate(uniques)}
        return [mapping[l] for l in labels]

    t_ids = to_ids(y_true)
    p_ids = to_ids(y_pred)
    
    # Count pairs in True clusters: sum(k*(k-1)/2) for each cluster size k
    def count_pairs(labels):
        counts = Counter(labels)
        return sum(c * (c - 1) // 2 for c in counts.values())
    
    n_true_pairs = count_pairs(t_ids)
    n_pred_pairs = count_pairs(p_ids)
    
    # Count True Positives (pairs that are in both same true cluster AND same pred cluster)
    # This is equivalent to counting pairs in the intersection partitions
    # Construct intersection labels: (true_label, pred_label)
    intersection_counts = Counter(zip(t_ids, p_ids))
    tp = sum(c * (c - 1) // 2 for c in intersection_counts.values())
    
    precision = tp / n_pred_pairs if n_pred_pairs > 0 else (1.0 if n_true_pairs == 0 else 0.0)
    recall = tp / n_true_pairs if n_true_pairs > 0 else (1.0 if n_pred_pairs == 0 else 0.0)
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    
    return precision, recall, f1


def evaluate_against_author(csv_path: str, atomic_name: str, output_csv: str) -> Dict:
    """
    Compare predicted cluster_id to ground-truth 'author' within an atomic_name bucket.
    Returns ARI, AMI, V-measure, pairwise P/R/F1, and counts used.
    Optimized to read CSV in chunks to avoid memory explosion.
    Evaluates ONLY on the intersection of pub_ids present in both ground truth and prediction.
    """
    # Predicted clusters
    try:
        pred = pd.read_csv(output_csv)
    except:
        # If file doesn't exist or is empty
        return {"num_records": 0}

    if "pub_id" not in pred.columns or "cluster_id" not in pred.columns:
        # If output contains entire rows, pick only needed cols
        if "pub_id" in pred.columns and "cluster_id" in pred.columns:
             pred = pred[["pub_id", "cluster_id"]]
        else:
             # Fallback or error? Assume standard output format
             pass
    pred = pred.rename(columns={"cluster_id": "y_pred"})
    
    # Deduplicate predictions by pub_id to avoid Cartesian product explosion during merge
    pred = pred.drop_duplicates(subset=["pub_id"])
    
    predicted_pub_ids = set(pred["pub_id"].unique())

    # Read only relevant columns, in chunks, filtering for atomic_name AND pub_ids in prediction
    chunks = []
    needed_cols = ["atomic_name", "author", "title", "year", "venue"]
    # Check header first to see if pub_id exists
    header = pd.read_csv(csv_path, nrows=0).columns.tolist()
    if "pub_id" in header:
        needed_cols.append("pub_id")
        
    with pd.read_csv(csv_path, usecols=lambda c: c in needed_cols, chunksize=100000) as reader:
        for chunk in reader:
            # Pre-filter by atomic_name
            filtered = chunk[chunk["atomic_name"] == atomic_name]
            if filtered.empty:
                continue
            
            # Ensure pub_id exists locally to filter by it
            filtered = _ensure_pub_id(filtered)
            
            # Filter to keep only rows that we have predictions for
            filtered = filtered[filtered["pub_id"].isin(predicted_pub_ids)]
            
            if not filtered.empty:
                chunks.append(filtered)
    
    if not chunks:
        return {"num_records": 0}
        
    df = pd.concat(chunks, ignore_index=True)
    
    if df.empty:
        return {"num_records": 0}
        
    df["y_true"] = df["author"].fillna("").astype(str)

    # Join and align (inner join implicitly via the filtering above + merge)
    ev = df.merge(pred, on="pub_id", how="inner")
    ev["y_pred"] = ev["y_pred"].fillna(-1).astype(int)

    y_true = ev["y_true"].tolist()
    y_pred = ev["y_pred"].tolist()

    if not y_true:
        return {"num_records": 0}

    # Metrics
    ari = adjusted_rand_score(y_true, y_pred)
    ami = adjusted_mutual_info_score(y_true, y_pred)
    v = v_measure_score(y_true, y_pred)
    p, r, f1 = _pairwise_prf(y_true, y_pred)

    return {
        "num_records": len(ev),
        "ARI": ari,
        "AMI": ami,
        "V_measure": v,
        "pairwise_precision": p,
        "pairwise_recall": r,
        "pairwise_F1": f1,
    }


def run_replica(csv_path: str, atomic_name: str, output_path: str, 
                model: str = None, stats_csv: str = None, max_records: int | None = None) -> Dict:
    """Run replica.py and return results."""
    cmd = [
        "python", "replica.py",
        "--csv", csv_path,
        "--name", atomic_name,
        "--out", output_path
    ]
    
    if model:
        cmd.extend(["--model", model])
    
    if stats_csv:
        cmd.extend(["--stats_csv", stats_csv])
    
    if max_records:
        cmd.extend(["--max_records", str(max_records)])
    
    print(f"Running replica.py: {_format_cmd_for_print(cmd)}")
    start_time = time.time()
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        elapsed = time.time() - start_time

        json_output = parse_json_from_stdout(result.stdout)
        if json_output:
            json_output["wall_time_sec"] = elapsed
            return json_output
        else:
            return {"error": "Could not parse replica.py output", "stdout": result.stdout}
    except subprocess.CalledProcessError as e:
        return {"error": str(e), "stderr": e.stderr}


def run_musescorer(csv_path: str, atomic_name: str, output_path: str,
                   llm_model: str = "llama3.3", prompt_method: str = "CoT",
                   comparison_k: int = 10, stats_csv: str = None, max_records: int | None = None) -> Dict:
    """Run muse_scorer_disambiguation.py and return results."""
    cmd = [
        "python", "muse_scorer_disambiguation.py",
        "--csv", csv_path,
        "--name", atomic_name,
        "--out", output_path,
        "--llm_model", llm_model,
        "--prompt_method", prompt_method,
        "--comparison_k", str(comparison_k)
    ]
    
    if stats_csv:
        cmd.extend(["--stats_csv", stats_csv])
    
    if max_records:
        cmd.extend(["--max_records", str(max_records)])
    
    print(f"Running muse_scorer_disambiguation.py: {_format_cmd_for_print(cmd)}")
    start_time = time.time()
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        elapsed = time.time() - start_time

        json_output = parse_json_from_stdout(result.stdout)
        if json_output:
            json_output["wall_time_sec"] = elapsed
            return json_output
        else:
            return {"error": "Could not parse muse_scorer_disambiguation.py output", "stdout": result.stdout}
    except subprocess.CalledProcessError as e:
        return {"error": str(e), "stderr": e.stderr}


def compare_results(replica_result: Dict, musescorer_result: Dict) -> Dict:
    """Compare results from both methods."""
    comparison = {
        "atomic_name": replica_result.get("atomic_name") or musescorer_result.get("atomic_name"),
        "replica": {
            "num_records": replica_result.get("num_records", 0),
            "num_clusters": replica_result.get("num_clusters", 0),
            "num_pairs_considered": replica_result.get("num_pairs_considered", 0),
            "num_yes_edges": replica_result.get("num_yes_edges", 0),
            "num_llm_calls": replica_result.get("num_llm_calls", 0),
            "wall_time_sec": replica_result.get("wall_time_sec", 0),
            "mode": replica_result.get("mode", "unknown"),
        },
        "musescorer": {
            "num_records": musescorer_result.get("num_records", 0),
            "num_clusters": musescorer_result.get("num_clusters", 0),
            "wall_time_sec": musescorer_result.get("wall_time_sec", 0),
            "mode": musescorer_result.get("mode", "unknown"),
            "comparison_k": musescorer_result.get("comparison_k", 0),
        },
        "comparison": {
            "cluster_difference": abs(
                replica_result.get("num_clusters", 0) - musescorer_result.get("num_clusters", 0)
            ),
            "time_difference_sec": abs(
                replica_result.get("wall_time_sec", 0) - musescorer_result.get("wall_time_sec", 0)
            ),
            "replica_faster": replica_result.get("wall_time_sec", float('inf')) < musescorer_result.get("wall_time_sec", 0),
        }
    }
    
    # Calculate efficiency metrics
    if replica_result.get("num_records", 0) > 0:
        comparison["replica"]["records_per_second"] = (
            replica_result.get("num_records", 0) / max(replica_result.get("wall_time_sec", 1), 0.001)
        )
    
    if musescorer_result.get("num_records", 0) > 0:
        comparison["musescorer"]["records_per_second"] = (
            musescorer_result.get("num_records", 0) / max(musescorer_result.get("wall_time_sec", 1), 0.001)
        )
    
    return comparison


def main():
    parser = argparse.ArgumentParser(
        description="Compare replica.py and muse_scorer_disambiguation.py methods"
    )
    parser.add_argument("--csv", required=True, help="Input DBLP subset CSV")
    parser.add_argument("--name", required=True, help='Atomic name to process, e.g., "Y Zhang"')
    parser.add_argument("--out", default="comparison_results.json", help="Output JSON with comparison results")
    parser.add_argument("--replica_model", default=None, 
                       help="Optional HF model for replica.py (e.g., HuggingFaceH4/zephyr-7b-beta)")
    parser.add_argument("--musescorer_model", default="llama3.3", 
                       help="Ollama model for muse_scorer_disambiguation.py")
    parser.add_argument("--musescorer_prompt", default="CoT", choices=["CoT", "baseline"],
                       help="Prompt method for muse_scorer_disambiguation.py")
    parser.add_argument("--musescorer_k", type=int, default=10,
                       help="Comparison k for muse_scorer_disambiguation.py")
    parser.add_argument("--max_records", type=int, default=None,
                       help="Limit the number of records processed for each method (quick runs)")
    parser.add_argument("--skip_replica", action="store_true",
                       help="Skip running replica.py (use if already run)")
    parser.add_argument("--skip_musescorer", action="store_true",
                       help="Skip running muse_scorer_disambiguation.py (use if already run)")
    parser.add_argument("--replica_output", default=None,
                       help="Path to existing replica.py output CSV (if skipping)")
    parser.add_argument("--musescorer_output", default=None,
                       help="Path to existing muse_scorer_disambiguation.py output CSV (if skipping)")
    parser.add_argument("--stats_csv", type=str, default=None,
                       help="Optional path to append comparison stats CSV")
    
    args = parser.parse_args()
    
    # Run replica.py
    replica_result = None
    if not args.skip_replica:
        replica_output = args.replica_output or f"replica_{args.name.replace(' ', '_')}_clusters.csv"
        replica_result = run_replica(
            args.csv, args.name, replica_output, 
            model=args.replica_model,
            max_records=args.max_records
        )
        if "error" in replica_result:
            print(f"ERROR: Error running replica.py: {replica_result['error']}")
            return
    else:
        print("Skipping replica.py (using existing results)")
        replica_result = {"atomic_name": args.name, "num_records": 0, "num_clusters": 0}
        replica_output = args.replica_output or f"replica_{args.name.replace(' ', '_')}_clusters.csv"
    
    # Run muse_scorer_disambiguation.py
    musescorer_result = None
    if not args.skip_musescorer:
        musescorer_output = args.musescorer_output or f"musescorer_{args.name.replace(' ', '_')}_clusters.csv"
        musescorer_result = run_musescorer(
            args.csv, args.name, musescorer_output,
            llm_model=args.musescorer_model,
            prompt_method=args.musescorer_prompt,
            comparison_k=args.musescorer_k,
            max_records=args.max_records
        )
        if "error" in musescorer_result:
            print(f"ERROR: Error running muse_scorer_disambiguation.py: {musescorer_result['error']}")
            return
    else:
        print("Skipping muse_scorer_disambiguation.py (using existing results)")
        musescorer_result = {"atomic_name": args.name, "num_records": 0, "num_clusters": 0}
        musescorer_output = args.musescorer_output or f"musescorer_{args.name.replace(' ', '_')}_clusters.csv"
    
    # Compare results
    if replica_result and musescorer_result:
        # Quality vs. ground-truth author labels (quick proxy)
        replica_quality = evaluate_against_author(args.csv, args.name, replica_output)
        musescorer_quality = evaluate_against_author(args.csv, args.name, musescorer_output)

        comparison = compare_results(replica_result, musescorer_result)
        comparison["replica"]["quality"] = replica_quality
        comparison["musescorer"]["quality"] = musescorer_quality
        
        # Print comparison
        print("\n" + "="*60)
        print("COMPARISON RESULTS")
        print("="*60)
        print(json.dumps(comparison, indent=2))
        
        # Save comparison
        with open(args.out, "w") as f:
            json.dump(comparison, f, indent=2)
        print(f"\nSaved comparison to {args.out}")
        
        # Save stats CSV if requested
        if args.stats_csv:
            is_new = not os.path.exists(args.stats_csv)
            with open(args.stats_csv, "a", newline="", encoding="utf-8") as fstats:
                w = csv.writer(fstats)
                if is_new:
                    w.writerow([
                        "atomic_name", "method", "num_records", "num_clusters",
                        "num_pairs_considered", "num_yes_edges", "num_llm_calls",
                        "wall_time_sec", "records_per_second", "mode", "model", "comparison_k",
                        "ARI", "AMI", "V_measure", "pairwise_F1"
                    ])
                
                # Write replica stats
                w.writerow([
                    comparison["atomic_name"], "replica",
                    comparison["replica"]["num_records"],
                    comparison["replica"]["num_clusters"],
                    comparison["replica"].get("num_pairs_considered", ""),
                    comparison["replica"].get("num_yes_edges", ""),
                    comparison["replica"].get("num_llm_calls", ""),
                    f"{comparison['replica']['wall_time_sec']:.6f}",
                    f"{comparison['replica'].get('records_per_second', 0):.2f}",
                    comparison["replica"]["mode"],
                    args.replica_model or "heuristic",
                    "",
                    f"{replica_quality.get('ARI', 0):.4f}",
                    f"{replica_quality.get('AMI', 0):.4f}",
                    f"{replica_quality.get('V_measure', 0):.4f}",
                    f"{replica_quality.get('pairwise_F1', 0):.4f}",
                ])
                
                # Write musescorer stats
                w.writerow([
                    comparison["atomic_name"], "musescorer",
                    comparison["musescorer"]["num_records"],
                    comparison["musescorer"]["num_clusters"],
                    "",
                    "",
                    "",
                    f"{comparison['musescorer']['wall_time_sec']:.6f}",
                    f"{comparison['musescorer'].get('records_per_second', 0):.2f}",
                    comparison["musescorer"]["mode"],
                    args.musescorer_model,
                    comparison["musescorer"]["comparison_k"],
                    f"{musescorer_quality.get('ARI', 0):.4f}",
                    f"{musescorer_quality.get('AMI', 0):.4f}",
                    f"{musescorer_quality.get('V_measure', 0):.4f}",
                    f"{musescorer_quality.get('pairwise_F1', 0):.4f}",
                ])
            
            print(f"Saved stats to {args.stats_csv}")


if __name__ == "__main__":
    main()
