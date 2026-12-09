#!/usr/bin/env python3
"""
Replica of the core loop from:
van Lieshout, J. (2024). Author name disambiguation using large language models
(Bachelor’s thesis, Delft University of Technology).

Purpose (single-file, minimal dependencies):
- Take a DBLP subset CSV (created earlier) with columns:
  required:  atomic_name, author, title, year, venue
  optional:  pub_id (auto-created if missing)
- Filter rows for one atomic name (e.g., "Y Zhang")
- Compare all pairs within that bucket and predict YES/NO:
    * Heuristic (default) or
    * Optional local Hugging Face model (strict YES/NO output expected)
- Create clusters by treating YES pairs as edges -> connected components
- Save results (original rows + cluster_id) to a CSV

Usage examples:
  python replica.py --csv dblp_data/dblp_subset.csv --name "Y Zhang" --out y_zhang_clusters.csv
  python replica.py --csv dblp_data/dblp_subset.csv --name "J Wang" \
    --model HuggingFaceH4/zephyr-7b-beta --temperature 0.4 --out j_wang_clusters.csv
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

# Optional transformers (ignored if not available)
try:
	# Importing these is lightweight; weights are only loaded if a model id is provided
	from transformers import pipeline, AutoModelForCausalLM, AutoTokenizer  # type: ignore
	HF_OK = True
except Exception:
	HF_OK = False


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
	"""YES/NO judge: heuristic (default) or HF LLM if provided."""

	def __init__(self, model_name: str | None = None, temperature: float = 0.0):
		"""
		Initialize the YES/NO judge.

		Args:
			model_name: Hugging Face model id for LLM-based judging.
				- If None or \"none\" (case-insensitive): use heuristic only.
				- Otherwise: attempt to load the HF causal LM.
			temperature: Sampling temperature for the LLM.
		"""
		# Normalize \"none\" -> no model
		if model_name is not None and str(model_name).lower() == "none":
			model_name = None

		self.use_llm = bool(model_name and HF_OK)
		self.temperature = float(temperature)
		self.pipe = None
		self.tokenizer = None
		self.model_name = model_name or ""
		self.model_params = None  # number of parameters if LLM is used
		# accounting
		self.num_llm_calls = 0
		self.prompt_tokens = 0
		self.completion_tokens = 0
		self.total_llm_latency = 0.0
		if self.use_llm:
			# Load the Hugging Face causal LM specified by model_name
			tok = AutoTokenizer.from_pretrained(model_name)  # type: ignore[name-defined]
			mdl = AutoModelForCausalLM.from_pretrained(model_name)  # type: ignore[name-defined]
			self.tokenizer = tok
			self.pipe = pipeline(  # type: ignore[name-defined]
				"text-generation",
				model=mdl,
				tokenizer=tok,
				max_new_tokens=16,
			)
			# try to estimate parameter count
			try:
				self.model_params = sum(p.numel() for p in mdl.parameters())
			except Exception:
				self.model_params = None

	def llm_decide(self, A: Dict[str, str], B: Dict[str, str]) -> str:
		user = (
			"Publication A:\n" + json.dumps(A, ensure_ascii=False) +
			"\n\nPublication B:\n" + json.dumps(B, ensure_ascii=False) +
			"\n\nAnswer strictly YES or NO."
		)
		prompt = f"<|system|>\n{SYSTEM_PROMPT}\n</s>\n<|user|>\n{user}\n</s>\n<|assistant|>\n"
		assert self.pipe is not None
		t0 = time.time()
		out = self.pipe(
			prompt,
			temperature=self.temperature,
			do_sample=(self.temperature > 0.0),
		)[0]["generated_text"]
		self.total_llm_latency += (time.time() - t0)
		tail = out.split("<|assistant|>")[-1]
		# accounting
		self.num_llm_calls += 1
		try:
			if self.tokenizer is not None:
				self.prompt_tokens += len(self.tokenizer.encode(prompt))  # type: ignore[union-attr]
				self.completion_tokens += len(self.tokenizer.encode(tail))  # type: ignore[union-attr]
		except Exception:
			pass
		return parse_yes_no(tail)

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
				return self.llm_decide(A, B)
			except Exception:
				# Fallback safely if LLM fails
				return self.heuristic_decide(A, B)
		return self.heuristic_decide(A, B)

	def stats(self) -> Dict[str, object]:
		return {
			"num_llm_calls": self.num_llm_calls,
			"prompt_tokens": self.prompt_tokens,
			"completion_tokens": self.completion_tokens,
			"total_tokens": self.prompt_tokens + self.completion_tokens,
			"llm_latency_sec": self.total_llm_latency,
			"model": self.model_name if self.use_llm else None,
			"model_params": self.model_params if self.use_llm else None,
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


def main() -> None:
	ap = argparse.ArgumentParser(
		description="Core author name disambiguation replica (heuristic or optional HF LLM)."
	)
	ap.add_argument("--csv", required=True, help="Input DBLP subset CSV")
	ap.add_argument("--name", required=True, help='Atomic name to process, e.g., "Y Zhang"')
	ap.add_argument("--out", default="clusters.csv", help="Output CSV with cluster assignments")
	ap.add_argument(
		"--model",
		default="HuggingFaceH4/zephyr-7b-beta",
		help=(
			'HF model id for strict YES/NO (e.g., "HuggingFaceH4/zephyr-7b-beta"). '
			'Use "--model none" to disable LLM and fall back to the heuristic.'
		),
	)
	ap.add_argument("--temperature", type=float, default=0.0, help="LLM temperature (0 for deterministic)")
	ap.add_argument(
		"--max_pairs",
		type=int,
		default=50000,
		help="Cap pairwise comparisons for speed/cost (stops after this many pairs).",
	)
	ap.add_argument(
		"--max_records",
		type=int,
		default=None,
		help="Limit the number of records within the atomic name bucket (for quick runs).",
	)
	ap.add_argument(
		"--stats_csv",
		type=str,
		default=None,
		help="Optional path to append a one-line CSV with cost/perf stats.",
	)
	args = ap.parse_args()

	run_start = time.time()

	# Load rows for the target atomic name
	rows: List[Dict[str, str]] = []
	with open(args.csv, newline="", encoding="utf-8") as f:
		reader = csv.DictReader(f)
		for r in reader:
			if (r.get("atomic_name") or "").strip() == args.name.strip():
				rows.append(r)
	# Optional record cap for quick experiments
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

	# Pairwise YES/NO within the bucket (limited by --max_pairs)
	n = len(pubs)
	yes_edges: List[Tuple[int, int]] = []
	compared = 0
	for i, j in itertools.combinations(range(n), 2):
		if compared >= args.max_pairs:
			break
		pred = judge.decide(pubs[i], pubs[j])
		if pred == "YES":
			yes_edges.append((i, j))
		compared += 1

	# Cluster by connected components
	comps = connected_components(n, yes_edges)
	comps_sorted = sorted(comps, key=lambda c: (-len(c), min(c)))
	index_in_comp: Dict[int, int] = {}
	for cid, comp in enumerate(comps_sorted):
		for idx in comp:
			index_in_comp[idx] = cid

	# Write output: one row per input record + cluster_id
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

	stats = judge.stats()
	wall = time.time() - run_start
	result = {
		"atomic_name": args.name,
		"num_records": n,
		"num_pairs_considered": compared,
		"num_yes_edges": len(yes_edges),
		"num_clusters": len(comps_sorted),
		"output": out_path,
		"mode": "hf-llm" if (args.model and HF_OK) else "heuristic",
		"num_llm_calls": stats["num_llm_calls"],
		"prompt_tokens": stats["prompt_tokens"],
		"completion_tokens": stats["completion_tokens"],
		"total_tokens": stats["total_tokens"],
		"llm_latency_sec": stats["llm_latency_sec"],
		"model": stats["model"],
		"model_params": stats["model_params"],
		"wall_time_sec": wall,
	}
	print(json.dumps(result, indent=2))

	# optional CSV logging
	if args.stats_csv:
		is_new = not os.path.exists(args.stats_csv)
		with open(args.stats_csv, "a", newline="", encoding="utf-8") as fstats:
			w = csv.writer(fstats)
			if is_new:
				w.writerow([
					"atomic_name","mode","model","model_params",
					"num_records","num_pairs_considered","num_yes_edges","num_clusters",
					"num_llm_calls","prompt_tokens","completion_tokens","total_tokens",
					"llm_latency_sec","wall_time_sec","output"
				])
			w.writerow([
				result["atomic_name"], result["mode"], result["model"], result["model_params"],
				result["num_records"], result["num_pairs_considered"], result["num_yes_edges"], result["num_clusters"],
				result["num_llm_calls"], result["prompt_tokens"], result["completion_tokens"], result["total_tokens"],
				f"{result['llm_latency_sec']:.6f}", f"{result['wall_time_sec']:.6f}", result["output"],
			])


if __name__ == "__main__":
	main()


