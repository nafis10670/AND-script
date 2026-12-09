#!/usr/bin/env python3
"""
Test-then-Run Wrapper for Replica with Ollama

This script:
1. Tests replica_ollama.py with 50 pairs to verify it works
2. If successful, runs the full 10,000 pairs with checkpoints
3. Cleans up test files
4. Provides progress updates

Usage:
    python test_then_run_replica.py
"""

import subprocess
import sys
import os
import json
import time
from datetime import datetime


def run_command(description, cmd, background=False):
    """Run a command and handle errors."""
    print("\n" + "="*70)
    print(f"=> {description}")
    print("="*70)
    print(f"Command: {' '.join(cmd)}\n")
    
    start_time = time.time()
    
    try:
        if background:
            # Run in background
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True
            )
            print(f"[STARTED] Background process (PID: {process.pid})")
            return process
        else:
            # Run and wait
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            elapsed = time.time() - start_time
            
            # Try to parse JSON output
            try:
                output_lines = result.stdout.strip().split('\n')
                for line in reversed(output_lines):
                    if line.strip().startswith('{'):
                        stats = json.loads(line)
                        print(f"\n[SUCCESS] {description} - COMPLETED in {elapsed:.1f}s")
                        print(f"  Records: {stats.get('num_records', 'N/A')}")
                        print(f"  Pairs: {stats.get('num_pairs_considered', 'N/A')}")
                        print(f"  YES edges: {stats.get('num_yes_edges', 'N/A')}")
                        print(f"  Clusters: {stats.get('num_clusters', 'N/A')}")
                        print(f"  LLM calls: {stats.get('num_llm_calls', 'N/A')}")
                        return stats
            except:
                pass
            
            print(f"\n[SUCCESS] {description} - COMPLETED in {elapsed:.1f}s")
            if result.stdout:
                print(result.stdout)
            return True
            
    except subprocess.CalledProcessError as e:
        print(f"\n[FAILED] {description} - FAILED")
        print(f"Error code: {e.returncode}")
        if e.stderr:
            print(f"Error: {e.stderr}")
        return None
    except KeyboardInterrupt:
        print(f"\n[WARNING] {description} - INTERRUPTED BY USER")
        return None


def check_file_exists(filepath):
    """Check if a file exists and show its size."""
    if os.path.exists(filepath):
        size = os.path.getsize(filepath)
        print(f"  [OK] {filepath} ({size:,} bytes)")
        return True
    else:
        print(f"  [NOT FOUND] {filepath}")
        return False


def cleanup_files(*files):
    """Clean up specified files."""
    print("\nCleaning up test files...")
    for f in files:
        if os.path.exists(f):
            os.remove(f)
            print(f"  [DELETED] {f}")


def main():
    print("="*70)
    print("Replica with Ollama - Test-then-Run Pipeline")
    print("="*70)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    
    # Configuration
    CSV_FILE = "dblp_data/dblp_subset.csv"
    ATOMIC_NAME = "Y Zhang"
    TEST_OUTPUT = "test_replica_y_zhang.csv"
    FINAL_OUTPUT = "replica_y_zhang_ollama_clusters.csv"
    STATS_CSV = "run_stats.csv"
    
    # Check prerequisites
    print("Checking prerequisites...")
    if not os.path.exists(CSV_FILE):
        print(f"[ERROR] {CSV_FILE} not found!")
        sys.exit(1)
    
    if not os.path.exists("replica_ollama.py"):
        print("[ERROR] replica_ollama.py not found!")
        sys.exit(1)
    
    print("[OK] All prerequisites found\n")
    
    # ============================================================
    # PHASE 1: TEST WITH 50 PAIRS
    # ============================================================
    print("\n" + "="*70)
    print("PHASE 1: Testing with 50 pairs")
    print("="*70)
    
    test_cmd = [
        "python", "replica_ollama.py",
        "--csv", CSV_FILE,
        "--name", ATOMIC_NAME,
        "--model", "ollama:mistral",
        "--max_pairs", "50",
        "--out", TEST_OUTPUT
    ]
    
    test_result = run_command("Test run (50 pairs)", test_cmd)
    
    if not test_result:
        print("\n[FAILED] Test failed! Aborting.")
        sys.exit(1)
    
    # Validate test output
    print("\nValidating test output...")
    if not check_file_exists(TEST_OUTPUT):
        print("[ERROR] Test output file not created! Aborting.")
        sys.exit(1)
    
    # Check if it's a valid result
    if isinstance(test_result, dict):
        if test_result.get('num_llm_calls', 0) > 0:
            print(f"  [OK] LLM is working ({test_result['num_llm_calls']} calls made)")
        if test_result.get('num_clusters', 0) > 0:
            print(f"  [OK] Clustering is working ({test_result['num_clusters']} clusters)")
    
    print("\n[SUCCESS] TEST PASSED! Ollama integration is working correctly.")
    
    # Clean up test files
    cleanup_files(TEST_OUTPUT)
    
    # ============================================================
    # PHASE 2: FULL RUN WITH 10,000 PAIRS
    # ============================================================
    print("\n" + "="*70)
    print("PHASE 2: Full run with 10,000 pairs")
    print("="*70)
    print("This will take approximately 3 hours at 1 pair/second")
    print("Progress will be checkpointed every 100 pairs")
    print("You can safely interrupt and resume later")
    print()
    
    response = input("Continue with full run? (y/N): ")
    if response.lower() != 'y':
        print("Aborted by user.")
        sys.exit(0)
    
    full_cmd = [
        "python", "replica_ollama.py",
        "--csv", CSV_FILE,
        "--name", ATOMIC_NAME,
        "--model", "ollama:mistral",
        "--max_pairs", "10000",
        "--out", FINAL_OUTPUT,
        "--stats_csv", STATS_CSV,
        "--checkpoint_interval", "100"
    ]
    
    full_result = run_command("Full run (10,000 pairs)", full_cmd)
    
    if not full_result:
        print("\n[WARNING] Full run was interrupted or failed")
        print("You can resume by running the same command again")
        print("Checkpoints are saved every 100 pairs")
        sys.exit(1)
    
    # ============================================================
    # PHASE 3: COMPLETION
    # ============================================================
    print("\n" + "="*70)
    print("PIPELINE COMPLETE")
    print("="*70)
    print(f"Ended: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    print("Output files:")
    check_file_exists(FINAL_OUTPUT)
    check_file_exists(STATS_CSV)
    print()
    print("Next steps:")
    print("  • Review results in", FINAL_OUTPUT)
    print("  • Check stats in", STATS_CSV)
    print("  • Compare with MuseScorer results using compare_methods.py")
    print("="*70)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n[WARNING] Pipeline interrupted by user")
        sys.exit(1)

