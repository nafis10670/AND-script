#!/usr/bin/env python3
"""
Replica with Ollama LLM and Checkpoint Support

Enhanced version of replica.py with:
- Ollama integration (mistral model)
- Checkpoint/resume functionality
- Progress tracking

Usage:
  python replica_ollama.py --csv dblp_data/dblp_subset.csv --name "Y Zhang" --model ollama:mistral --max_pairs 10000 --out output.csv
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import os
import re
from collections import defaultdict
import time
from typing import Dict, List, Tuple

# Ollama integration
try:
	import ollama
	OLLAMA_OK = True
except Exception:
	OLLAMA_OK = False


def parse_yes_no(text: str) -> str:
	"""Extract a strict YES or NO from LLM output."""
	t = (text or "").strip().upper()
	if "YES" in t and "NO" not in t:
		return "YES"
	if "NO" in t and "YES" not in t:
		return "NO"
	m = re.search(r"\b(YES|NO)\b", t)
	return m.group(1) if m else "NO"


SYSTEM_PROMPT = (
	"You are an assistant for author name disambiguation.\n"
	"Given two publication records, answer strictly YES or NO:\n"
	"Do these two publications likely share the same real-world author?\n"
	"Consider topic overlap, co-author overlap, venue similarity, and close affiliations or years.\n"
	"Respond with only YES or NO.\n"
)


def build_pub_obj(row: Dict[str, str]) -> Dict[str, str]:
	"""Trim fields to keep prompts small; tolerate missing columns."""
	return {
		"title": (row.get("title") or "")[:300],
		"year": str(row.get("year") or "")[:8],
		"venue": (row.get("venue") or "")[:150],
	}


class Judge:
	"""YES/NO judge: heuristic or Ollama LLM."""

	def __init__(self, model_name: str | None = None, temperature: float = 0.0):
		"""
		Initialize the YES/NO judge.

		Args:
			model_name: Model name for LLM-based judging.
				- If None or "none": use heuristic only.
				- If starts with "ollama:": use Ollama (e.g., "ollama:mistral")
			temperature: Sampling temperature for the LLM.
		"""
		# Normalize "none" -> no model
		if model_name is not None and str(model_name).lower() == "none":
			model_name = None

		self.use_llm = False
		self.use_ollama = False
		self.temperature = float(temperature)
		self.model_name = model_name or ""
		
		# Determine which LLM to use
		if model_name:
			if model_name.startswith("ollama:"):
				if not OLLAMA_OK:
					raise RuntimeError("Ollama library not installed. Run: pip install ollama")
				self.use_ollama = True
				self.use_llm = True
				self.ollama_model = model_name.split(":", 1)[1]  # e.g., "mistral"
				self.ollama_client = ollama.Client()
			else:
				raise ValueError(f"Unknown model format: {model_name}. Use 'ollama:mistral' or 'none'")
		
		# Accounting
		self.num_llm_calls = 0
		self.total_llm_latency = 0.0

	def ollama_decide(self, A: Dict[str, str], B: Dict[str, str]) -> str:
		"""Use Ollama to decide if two publications are by the same author."""
		user_message = (
			"Publication A:\n" + json.dumps(A, ensure_ascii=False) +
			"\n\nPublication B:\n" + json.dumps(B, ensure_ascii=False) +
			"\n\nAnswer strictly YES or NO."
		)
		
		t0 = time.time()
		response = self.ollama_client.chat(
			model=self.ollama_model,
			messages=[
				{"role": "system", "content": SYSTEM_PROMPT},
				{"role": "user", "content": user_message}
			]
		)
		self.total_llm_latency += (time.time() - t0)
		self.num_llm_calls += 1
		
		answer = response['message']['content']
		return parse_yes_no(answer)

	def heuristic_decide(self, A: Dict[str, str], B: Dict[str, str]) -> str:
		"""
		Simple signals:
		  - same (or very similar) venue AND |year diff| <= 2   -> YES
		  - shared >=3 title tokens (excluding very common words)-> YES
		  - else NO
		"""
		venueA, venueB = (A.get("venue", "").lower(), B.get("venue", "").lower())
		yearA, yearB = A.get("year", ""), B.get("year", "")
		try:
			yd = abs(int(yearA) - int(yearB))
		except Exception:
			yd = 99

		def norm(s: str) -> str:
			return re.sub(r"[^a-z0-9]+", " ", s).strip()

		nvA, nvB = norm(venueA), norm(venueB)
		venue_sim = bool(nvA and nvB and (nvA == nvB or nvA in nvB or nvB in nvA))

		def tokens(t: str) -> set[str]:
			toks = re.findall(r"[a-z0-9]{3,}", (t or "").lower())
			stop = {
				"the", "and", "for", "with", "from", "into", "using", "based", "via",
				"towards", "of", "in", "on", "to", "a", "an",
			}
			return {x for x in toks if x not in stop}

		over = tokens(A.get("title", "")) & tokens(B.get("title", ""))
		if venue_sim and yd <= 2:
			return "YES"
		if len(over) >= 3:
			return "YES"
		return "NO"

	def decide(self, A: Dict[str, str], B: Dict[str, str]) -> str:
		if self.use_llm:
			try:
				if self.use_ollama:
					return self.ollama_decide(A, B)
			except Exception as e:
				print(f"Warning: LLM failed ({e}), falling back to heuristic")
				return self.heuristic_decide(A, B)
		return self.heuristic_decide(A, B)

	def stats(self) -> Dict[str, object]:
		return {
			"num_llm_calls": self.num_llm_calls,
			"llm_latency_sec": self.total_llm_latency,
			"model": self.model_name if self.use_llm else None,
		}


def connected_components(n_nodes: int, edges: List[Tuple[int, int]]) -> List[List[int]]:
	"""Union-Find for connected components from YES-edges."""
	parent = list(range(n_nodes))
	rank = [0] * n_nodes

	def find(x: int) -> int:
		while parent[x] != x:
			parent[x] = parent[parent[x]]
			x = parent[x]
		return x

	def union(a: int, b: int) -> None:
		ra, rb = find(a), find(b)
		if ra == rb:
			return
		if rank[ra] < rank[rb]:
			parent[ra] = rb
		elif rank[ra] > rank[rb]:
			parent[rb] = ra
		else:
			parent[rb] = ra
			rank[ra] += 1

	for a, b in edges:
		union(a, b)

	comps: dict[int, list[int]] = defaultdict(list)
	for i in range(n_nodes):
		comps[find(i)].append(i)
	return list(comps.values())


def load_checkpoint(checkpoint_path: str) -> Tuple[int, List[Tuple[int, int]]]:
	"""Load checkpoint if exists."""
	if not os.path.exists(checkpoint_path):
		return 0, []
	
	try:
		with open(checkpoint_path, 'r') as f:
			data = json.load(f)
		return data.get('last_pair_index', 0), data.get('yes_edges', [])
	except Exception as e:
		print(f"Warning: Failed to load checkpoint ({e}), starting fresh")
		return 0, []


def save_checkpoint(checkpoint_path: str, pair_index: int, yes_edges: List[Tuple[int, int]]):
	"""Save checkpoint."""
	os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
	data = {
		'last_pair_index': pair_index,
		'yes_edges': yes_edges,
		'timestamp': time.time()
	}
	with open(checkpoint_path, 'w') as f:
		json.dump(data, f)


def main() -> None:
	ap = argparse.ArgumentParser(
		description="Replica with Ollama LLM and checkpoint support"
	)
	ap.add_argument("--csv", required=True, help="Input DBLP subset CSV")
	ap.add_argument("--name", required=True, help='Atomic name to process, e.g., "Y Zhang"')
	ap.add_argument("--out", default="clusters.csv", help="Output CSV with cluster assignments")
	ap.add_argument(
		"--model",
		default="none",
		help='Model to use: "ollama:mistral" or "none" for heuristic',
	)
	ap.add_argument("--temperature", type=float, default=0.0, help="LLM temperature")
	ap.add_argument(
		"--max_pairs",
		type=int,
		default=50000,
		help="Cap pairwise comparisons",
	)
	ap.add_argument(
		"--max_records",
		type=int,
		default=None,
		help="Limit the number of records (for quick runs)",
	)
	ap.add_argument(
		"--stats_csv",
		type=str,
		default=None,
		help="Optional path to append stats",
	)
	ap.add_argument(
		"--checkpoint_interval",
		type=int,
		default=100,
		help="Save checkpoint every N pairs",
	)
	args = ap.parse_args()

	run_start = time.time()

	# Setup checkpoint path
	safe_name = args.name.replace(" ", "_").replace("/", "_")
	checkpoint_dir = "checkpoints"
	os.makedirs(checkpoint_dir, exist_ok=True)
	checkpoint_path = os.path.join(checkpoint_dir, f"{safe_name}_replica_checkpoint.json")

	# Load checkpoint if exists
	start_pair_idx, yes_edges = load_checkpoint(checkpoint_path)
	if start_pair_idx > 0:
		print(f"Resuming from checkpoint: {start_pair_idx} pairs already compared")
		print(f"Found {len(yes_edges)} YES edges so far")

	# Load rows for the target atomic name
	rows: List[Dict[str, str]] = []
	with open(args.csv, newline="", encoding="utf-8") as f:
		reader = csv.DictReader(f)
		for r in reader:
			if (r.get("atomic_name") or "").strip() == args.name.strip():
				rows.append(r)
	
	# Optional record cap
	if isinstance(args.max_records, int) and args.max_records and args.max_records > 0:
		rows = rows[: args.max_records]

	if not rows:
		print(f"No rows found for atomic name: {args.name}")
		return

	# Ensure pub_id exists
	for r in rows:
		if not r.get("pub_id"):
			base = f'{r.get("title","")}||{r.get("year","")}||{r.get("venue","")}'
			r["pub_id"] = hashlib.md5(base.encode("utf-8")).hexdigest()[:16]

	# Build compact pub objects for judging
	pubs = [build_pub_obj(r) for r in rows]
	judge = Judge(model_name=args.model, temperature=args.temperature)

	# Calculate total possible pairs
	n = len(pubs)
	total_possible_pairs = n * (n - 1) // 2
	max_pairs_to_compare = min(args.max_pairs, total_possible_pairs)
	
	print(f"Records: {n}")
	print(f"Total possible pairs: {total_possible_pairs:,}")
	print(f"Will compare: {max_pairs_to_compare:,} pairs")
	print(f"Model: {args.model}")
	
	# Pairwise YES/NO with checkpoint support
	# Generate pairs on-the-fly to avoid memory issues
	compared = start_pair_idx
	pair_idx = 0
	
	for i, j in itertools.combinations(range(n), 2):
		# Skip already compared pairs
		if pair_idx < start_pair_idx:
			pair_idx += 1
			continue
		
		# Stop if we've reached the limit
		if compared >= max_pairs_to_compare:
			break
		
		pred = judge.decide(pubs[i], pubs[j])
		if pred == "YES":
			yes_edges.append((i, j))
		compared += 1
		pair_idx += 1
		
		# Save checkpoint periodically
		if compared % args.checkpoint_interval == 0:
			save_checkpoint(checkpoint_path, compared, yes_edges)
			elapsed = time.time() - run_start
			rate = compared / max(elapsed, 1)
			remaining = (max_pairs_to_compare - compared) / max(rate, 0.1)
			print(f"Progress: {compared:,}/{max_pairs_to_compare:,} pairs ({100*compared/max_pairs_to_compare:.1f}%) | "
			      f"YES edges: {len(yes_edges)} | "
			      f"Rate: {rate:.1f} pairs/sec | "
			      f"Est. remaining: {remaining/60:.1f} min")

	# Final checkpoint save
	save_checkpoint(checkpoint_path, compared, yes_edges)

	# Cluster by connected components
	comps = connected_components(n, yes_edges)
	comps_sorted = sorted(comps, key=lambda c: (-len(c), min(c)))
	index_in_comp: Dict[int, int] = {}
	for cid, comp in enumerate(comps_sorted):
		for idx in comp:
			index_in_comp[idx] = cid

	# Write output
	fieldnames = list(rows[0].keys())
	if "cluster_id" not in fieldnames:
		fieldnames.append("cluster_id")

	out_path = args.out
	with open(out_path, "w", newline="", encoding="utf-8") as g:
		w = csv.DictWriter(g, fieldnames=fieldnames)
		w.writeheader()
		for k, r in enumerate(rows):
			r_out = dict(r)
			r_out["cluster_id"] = index_in_comp.get(k, -1)
			w.writerow(r_out)

	# Clean up checkpoint file on successful completion
	if os.path.exists(checkpoint_path):
		os.remove(checkpoint_path)
		print(f"Checkpoint cleaned up")

	stats = judge.stats()
	wall = time.time() - run_start
	result = {
		"atomic_name": args.name,
		"num_records": n,
		"num_pairs_considered": compared,
		"num_yes_edges": len(yes_edges),
		"num_clusters": len(comps_sorted),
		"output": out_path,
		"mode": "ollama-llm" if args.model.startswith("ollama:") else "heuristic",
		"num_llm_calls": stats["num_llm_calls"],
		"llm_latency_sec": stats["llm_latency_sec"],
		"model": stats["model"],
		"wall_time_sec": wall,
	}
	print(json.dumps(result, indent=2))

	# Optional CSV logging
	if args.stats_csv:
		# Check if file exists and has correct header
		correct_header = [
			"atomic_name","mode","model",
			"num_records","num_pairs_considered","num_yes_edges","num_clusters",
			"num_llm_calls","llm_latency_sec","wall_time_sec","output"
		]
		is_new = not os.path.exists(args.stats_csv)
		needs_header = is_new
		
		# If file exists, check if header matches
		if not is_new:
			try:
				with open(args.stats_csv, "r", newline="", encoding="utf-8") as f:
					reader = csv.reader(f)
					first_line = next(reader, None)
					if first_line != correct_header:
						# Header doesn't match - use separate file
						base_name = os.path.splitext(args.stats_csv)[0]
						args.stats_csv = f"{base_name}_replica.csv"
						is_new = True
						needs_header = True
			except Exception:
				# If we can't read it, assume it needs a header
				needs_header = True
		
		with open(args.stats_csv, "a", newline="", encoding="utf-8") as fstats:
			w = csv.writer(fstats)
			if needs_header:
				w.writerow(correct_header)
			w.writerow([
				result["atomic_name"], result["mode"], result["model"],
				result["num_records"], result["num_pairs_considered"], result["num_yes_edges"], result["num_clusters"],
				result["num_llm_calls"], f"{result['llm_latency_sec']:.6f}", f"{result['wall_time_sec']:.6f}", result["output"],
			])


if __name__ == "__main__":
	main()

