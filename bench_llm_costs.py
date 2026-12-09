#!/usr/bin/env python3
# (full script content inlined to avoid truncation)
import argparse
import csv
import os
import time
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple

JUDGE_INSTRUCTION = """You are an author-disambiguation assistant. Decide if the NEW RECORD and the CANDIDATE CLUSTER refer to the same real-world author.
Respond ONLY with YES or NO.
"""

PROMPT_TEMPLATE = """NEW RECORD
Name: {new_name}
Title: {new_title}
Venue(Year): {new_venue} ({new_year})
Coauthors: {new_coauthors}
Affiliation: {new_affiliation}

CANDIDATE CLUSTER (prototype)
Title: {proto_title}
Venue(Year): {proto_venue} ({proto_year})
Coauthors: {proto_coauthors}
Affiliation: {proto_affiliation}

Support:
- Shared coauthors: {shared_coauthors}
- Shared affiliation tokens: {shared_aff_tokens}
- Venue similarity: {venue_sim}
- Year distance: {year_distance}
"""

PROMPT_VARIANTS = [
    dict(
        new_name="Y. Zhang",
        new_title="Convolutional Models for Object Detection",
        new_venue="CVPR",
        new_year="2016",
        new_coauthors="J. Li; M. Chen",
        new_affiliation="Tsinghua University; Dept. of CS",
        proto_title="Deep Learning for Image Recognition",
        proto_venue="IEEE TPAMI",
        proto_year="2015",
        proto_coauthors="J. Li; M. Chen",
        proto_affiliation="Tsinghua University; Dept. of CS",
        shared_coauthors="[J. Li, M. Chen]",
        shared_aff_tokens="[Tsinghua, CS]",
        venue_sim="0.83",
        year_distance="1"
    ),
]

try:
    import tiktoken
    _HAS_TIKTOKEN = True
except Exception:
    _HAS_TIKTOKEN = False

try:
    from transformers import AutoTokenizer, AutoModelForCausalLM
    import torch
    _HAS_TRANSFORMERS = True
except Exception:
    _HAS_TRANSFORMERS = False

try:
    from openai import OpenAI
    _HAS_OPENAI = True
except Exception:
    _HAS_OPENAI = False

@dataclass
class Result:
    provider: str
    model: str
    trial: int
    prompt_chars: int
    input_tokens: int
    output_tokens: int
    total_tokens: int
    latency_sec: float
    response_chars: int
    response_text: str

def tokenize_estimate(text: str, model: str, provider: str) -> int:
    if provider == "openai" and _HAS_TIKTOKEN:
        try:
            enc = tiktoken.encoding_for_model(model)
        except Exception:
            enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text))
    if provider == "hf" and _HAS_TRANSFORMERS:
        tok = AutoTokenizer.from_pretrained(model)
        return len(tok.encode(text))
    return max(1, int(len(text) / 4))

def run_openai(models: List[str], trials: int, temperature: float, seed: int) -> List[Result]:
    if not _HAS_OPENAI:
        raise RuntimeError("openai not installed")
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY not set")

    client = OpenAI()
    rng = random.Random(seed)
    results: List[Result] = []

    for model in models:
        for trial in range(1, trials + 1):
            variant = rng.choice(PROMPT_VARIANTS)
            user_prompt = PROMPT_TEMPLATE.format(**variant)
            prompt_chars = len(user_prompt) + len(JUDGE_INSTRUCTION)

            t0 = time.time()
            try:
                resp = client.chat.completions.create(
                    model=model,
                    temperature=temperature,
                    messages=[
                        {"role": "system", "content": JUDGE_INSTRUCTION},
                        {"role": "user", "content": user_prompt}
                    ],
                    max_tokens=2,
                )
                latency = time.time() - t0
                out_text = resp.choices[0].message.content.strip()
                usage = getattr(resp, "usage", None)
                if usage:
                    in_toks = usage.prompt_tokens or 0
                    out_toks = usage.completion_tokens or 0
                    tot_toks = usage.total_tokens or (in_toks + out_toks)
                else:
                    in_toks = tokenize_estimate(user_prompt, model, "openai")
                    out_toks = tokenize_estimate(out_text, model, "openai")
                    tot_toks = in_toks + out_toks
                results.append(Result("openai", model, trial, prompt_chars, in_toks, out_toks, tot_toks, latency, len(out_text), out_text))
            except Exception as e:
                latency = time.time() - t0
                results.append(Result("openai", model, trial, prompt_chars, tokenize_estimate(user_prompt, model, "openai"), 0, 0, latency, 0, f"ERROR: {e}"))
    return results

def run_hf(models: List[str], trials: int, temperature: float, seed: int) -> List[Result]:
    if not _HAS_TRANSFORMERS:
        raise RuntimeError("transformers not installed")
    import torch
    rng = random.Random(seed)
    results: List[Result] = []
    for model in models:
        tok = AutoTokenizer.from_pretrained(model)
        lm = AutoModelForCausalLM.from_pretrained(model, torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32)
        lm.eval()
        if torch.cuda.is_available():
            lm.to("cuda")
        for trial in range(1, trials + 1):
            variant = rng.choice(PROMPT_VARIANTS)
            user_prompt = JUDGE_INSTRUCTION + "\\n\\n" + PROMPT_TEMPLATE.format(**variant)
            prompt_chars = len(user_prompt)
            inputs = tok(user_prompt, return_tensors="pt")
            if torch.cuda.is_available():
                inputs = {k: v.to("cuda") for k, v in inputs.items()}
            t0 = time.time()
            with torch.no_grad():
                out = lm.generate(**inputs, max_new_tokens=3, do_sample=(temperature>0), temperature=max(1e-6, temperature), pad_token_id=tok.eos_token_id)
            latency = time.time() - t0
            out_text = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            in_toks = int(inputs["input_ids"].shape[1])
            out_toks = int(out.shape[1] - inputs["input_ids"].shape[1])
            tot_toks = in_toks + out_toks
            results.append(Result("hf", model, trial, prompt_chars, in_toks, out_toks, tot_toks, latency, len(out_text), out_text))
    return results

def run_dry(models: List[str], trials: int, temperature: float, seed: int) -> List[Result]:
    rng = random.Random(seed)
    results: List[Result] = []
    for model in models:
        for trial in range(1, trials + 1):
            variant = rng.choice(PROMPT_VARIANTS)
            user_prompt = JUDGE_INSTRUCTION + "\\n\\n" + PROMPT_TEMPLATE.format(**variant)
            prompt_chars = len(user_prompt)
            in_toks = tokenize_estimate(user_prompt, model, "openai")
            results.append(Result("dry", model, trial, prompt_chars, in_toks, 1, in_toks+1, 0.0, 3, "YES"))
    return results

def write_csv(results: List[Result], out_path: str):
    import csv
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["provider","model","trial","prompt_chars","input_tokens","output_tokens","total_tokens","latency_sec","response_chars","response_text"])
        for r in results:
            w.writerow([r.provider, r.model, r.trial, r.prompt_chars, r.input_tokens, r.output_tokens, r.total_tokens, f"{r.latency_sec:.6f}", r.response_chars, r.response_text])

def summarize(results: List[Result]) -> str:
    import statistics as stats
    from collections import defaultdict
    lines = []
    by = defaultdict(list)
    for r in results:
        by[(r.provider, r.model)].append(r)
    for (prov, model), rs in by.items():
        lat = [r.latency_sec for r in rs if r.latency_sec is not None]
        itok = [r.input_tokens for r in rs]
        otok = [r.output_tokens for r in rs]
        ttok = [r.total_tokens for r in rs]
        lines.append(f"{prov}/{model}: trials={len(rs)} | in_tok avg={sum(itok)/len(itok):.1f} | out_tok avg={sum(otok)/len(otok):.1f} | total_tok avg={sum(ttok)/len(ttok):.1f} | latency avg={sum(lat)/len(lat):.3f}s (min={min(lat):.3f}, max={max(lat):.3f})")
    return "\\n".join(lines)

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", choices=["openai","hf","dry"], default="dry")
    ap.add_argument("--models", nargs="+", default=["gpt-4o-mini"])
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--csv", type=str, default="bench_results.csv")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.provider == "openai":
        results = run_openai(args.models, args.trials, args.temperature, args.seed)
    elif args.provider == "hf":
        results = run_hf(args.models, args.trials, args.temperature, args.seed)
    else:
        results = run_dry(args.models, args.trials, args.temperature, args.seed)

    write_csv(results, args.csv)
    print(f"Saved: {args.csv}\\n")
    print(summarize(results))

if __name__ == "__main__":
    main()
