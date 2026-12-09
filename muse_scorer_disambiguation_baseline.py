#!/usr/bin/env python3
"""
MuseScorer-based Author Disambiguation Pipeline (Baseline Prompt Only)

This script is a baseline-only variant of muse_scorer_disambiguation.py.
It adapts the MuseScorer originality scoring pipeline for author name
disambiguation, but fixes the prompt method to 'baseline' (no chain-of-thought).

Usage:
    python muse_scorer_disambiguation_baseline.py --csv dblp_data/dblp_subset.csv --name "Y Zhang" --out y_zhang_musescorer_baseline_clusters.csv
"""

import os
import pickle
import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors
from sentence_transformers import SentenceTransformer
import ollama
import pandas as pd
from tqdm import tqdm
import re
import argparse
import csv
import json
import time
import hashlib
from typing import Dict


class OllamaAgent:
    def __init__(self, model_name, atomic_name, comparison_k):
        """
        Initialize the Ollama agent with a model and a fixed baseline system prompt
        for author disambiguation.
        """
        self.model_name = model_name
        self.system_prompt = self.system_prompt_generator(atomic_name, comparison_k)
        self.client = ollama.Client()  # create a persistent client connection

    def system_prompt_generator(self, atomic_name, comparison_k):
        # Baseline prompt: only return an integer ID, no reasons
        sys_prompt = f"""You are an author disambiguation agent for the atomic name "{atomic_name}". You will be given an input_author_record (a publication record with author name, title, venue, year) to annotate against up to {comparison_k+1} comparison_author_records, given to you in a dictionary format with key-value pairs of comparison_author_ID:comparison_author_record_description. The keys are integers, and the values are strings describing publication records. Your goal is to determine if the input_author_record belongs to the same real-world author as one of those comparison_author_records, or if it is a different individual.

                if input_author_record belongs to the same real-world author as a certain comparison_author_record_description:
                    your_annotation_ID = comparison_author_ID key of that comparison_author_record_description value
                elif input_author_record belongs to a different individual:
                    your_annotation_ID = -1

                Your response must be a text string containing exactly: <your_annotation_ID>

                For example, if your_annotation_ID is 6 since the input author record belongs to the same real-world author as comparison_author_ID 6, your response string should be "6". 

                Another example: if your_annotation_ID is -1 because the input author record belongs to a different individual, your response string should be "-1". 

                Absolutely do not provide any extra text."""
        return sys_prompt

    def query(self, user_input):
        """
        Query the Ollama model with the fixed system prompt and fresh user input.
        Stateless: no past conversation memory is kept.
        """
        response = self.client.chat(
            model=self.model_name,
            messages=[
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": user_input},
            ],
        )
        return response["message"]["content"]


def export_annotations(experiment_name):
    """
    Loads metadata from an experiment and exports it to CSV files.
    """
    database_folder = os.path.join("databases", experiment_name)
    codebook_ids_descriptions_path = os.path.join(
        database_folder, f"{experiment_name}_codebook_ids_descriptions.pkl"
    )
    annotated_records_path = os.path.join(
        database_folder, f"{experiment_name}_annotated_records.pkl"
    )

    # Check if metadata exists
    if not os.path.exists(codebook_ids_descriptions_path):
        raise FileNotFoundError(f"No codebook file found at {codebook_ids_descriptions_path}")
    if not os.path.exists(annotated_records_path):
        raise FileNotFoundError(f"No annotated_records file found at {annotated_records_path}")

    # Load metadata
    with open(codebook_ids_descriptions_path, "rb") as f:
        codebook_ids, codebook_descriptions = pickle.load(f)
    with open(annotated_records_path, "rb") as f:
        record_ids, record_texts, record_annotation_ids, record_reasons = pickle.load(f)

    # Create output folder if needed
    os.makedirs("exports", exist_ok=True)
    output_folder = f"exports/{experiment_name}/"
    os.makedirs(output_folder, exist_ok=True)

    # Convert metadata to DataFrame
    df_codebook = pd.DataFrame(
        {"codebook_ids": codebook_ids, "codebook_descriptions": codebook_descriptions}
    )
    df_annotated_records = pd.DataFrame(
        {
            "record_ids": record_ids,
            "record_texts": record_texts,
            "record_annotation_ids": record_annotation_ids,
            "record_reasons": record_reasons,
        }
    )

    # Define output CSV path
    csv_path_codebook = os.path.join(output_folder, f"{experiment_name}_codebook.csv")
    csv_path_annotated_records = os.path.join(
        output_folder, f"{experiment_name}_annotated_records.csv"
    )

    # Save DataFrame to CSV
    df_codebook.to_csv(csv_path_codebook, index=False)
    df_annotated_records.to_csv(csv_path_annotated_records, index=False)

    print(
        f"📦 Exported annotations and codebook for '{experiment_name}' to 'exports/' folder.\n\n==================\n\n"
    )


def load_checkpoint(experiment_name):
    checkpoint_file = f"checkpoints/{experiment_name}/checkpoint.txt"
    if not os.path.exists(checkpoint_file):
        return []
    with open(checkpoint_file, "r") as f:
        return [line.strip() for line in f if line.strip()]


def save_checkpoint(experiment_name, record_id):
    os.makedirs("checkpoints", exist_ok=True)
    checkpoint_dir = f"checkpoints/{experiment_name}/"
    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint_file = os.path.join(checkpoint_dir, "checkpoint.txt")
    # Append mode ("a") instead of overwrite mode ("w")
    with open(checkpoint_file, "a") as f:
        f.write(str(record_id) + "\n")


def load_experiment_csv(filepath, atomic_name, successful_ids, seed=None):
    """
    Load CSV and filter out rows that have not been successfully processed yet.
    Shuffle the filtered rows randomly but reproducibly using the given seed.
    """
    df = pd.read_csv(filepath)

    # Filter by atomic_name
    df = df[df["atomic_name"] == atomic_name]

    # Ensure 'pub_id' column exists or create it
    if "pub_id" not in df.columns:
        df["pub_id"] = df.apply(
            lambda row: hashlib.md5(
                f'{row.get("title","")}||{row.get("year","")}||{row.get("venue","")}'.encode(
                    "utf-8"
                )
            ).hexdigest()[:16],
            axis=1,
        )

    # Filter out successful IDs
    df_filtered = df[~df["pub_id"].isin(successful_ids)]

    # Shuffle rows if seed is provided
    if seed is not None:
        df_filtered = df_filtered.sample(frac=1, random_state=seed).reset_index(drop=True)

    return df_filtered.to_dict(orient="records")


def create_author_record_description(row: Dict[str, str]) -> str:
    """Create a text description of an author record for embedding and LLM comparison."""

    parts = []

    def safe_text(value):
        if value is None:
            return ""
        if isinstance(value, float):
            if value != value:  # NaN
                return ""
            return str(value)
        return str(value)

    author = safe_text(row.get("author"))
    title = safe_text(row.get("title"))
    venue = safe_text(row.get("venue"))
    year = safe_text(row.get("year"))

    if author:
        parts.append(f"Author: {author}")
    if title:
        parts.append(f"Title: {title[:200]}")  # Limit title length
    if venue:
        parts.append(f"Venue: {venue}")
    if year:
        parts.append(f"Year: {year}")
    return " | ".join(parts)


def create_user_query(record_text, comparison_records):
    # Baseline-style user query: expects only an integer ID back
    user_query = f"""input_author_record: {record_text}

        comparison_author_records = {repr(comparison_records)}

        if input_author_record belongs to the same real-world author as a certain comparison_author_record_description:
            your_annotation_ID = comparison_author_ID key of that comparison_author_record_description value
        elif input_author_record belongs to a different individual:
            your_annotation_ID = -1

        Your response must be a text string containing exactly: <your_annotation_ID>

        For example, if your_annotation_ID is 6 since the input author record belongs to the same real-world author as comparison_author_ID 6, your response string should be "6". 

        Another example: if your_annotation_ID is -1 because the input author record belongs to a different individual, your response string should be "-1". 

        Absolutely do not provide any extra text."""
    return user_query


def extract_annotation_from_noisy_text(text):
    """
    Clean LLM output and extract annotation_ID as int (baseline: integer only).
    """
    text = text.strip()

    # Step 1: Remove <think>...</think> block if it exists
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

    # Step 2: Extract integer
    match = re.search(r"(-?\d+)", text)

    if not match:
        raise ValueError("No valid <integer> pattern found in text.")

    raw_id = match.group(1)

    try:
        annotation_id = int(raw_id)
    except ValueError:
        raise ValueError(f"First matched token '{raw_id}' is not a valid integer.")

    # Baseline: no reason string
    return annotation_id, ""


def embed_texts(texts, embedder):
    embeddings = embedder.encode(texts, convert_to_numpy=True)
    return embeddings.astype("float32")


def load_experiment_database(exp_arg, embedder):
    experiment_name = exp_arg["experiment_name"]
    database_folder = os.path.join("databases", experiment_name)
    os.makedirs(database_folder, exist_ok=True)  # Make sure folder exists

    codebook_embeddings_path = os.path.join(
        database_folder, f"{experiment_name}_codebook_embeddings.npy"
    )
    codebook_ids_descriptions_path = os.path.join(
        database_folder, f"{experiment_name}_codebook_ids_descriptions.pkl"
    )
    annotated_records_path = os.path.join(
        database_folder, f"{experiment_name}_annotated_records.pkl"
    )

    # Load existing embeddings and metadata if available
    if (
        os.path.exists(codebook_embeddings_path)
        and os.path.exists(codebook_ids_descriptions_path)
        and os.path.exists(annotated_records_path)
    ):
        codebook_embeddings = np.load(codebook_embeddings_path)
        with open(codebook_ids_descriptions_path, "rb") as f:
            codebook_ids, codebook_descriptions = pickle.load(f)
        with open(annotated_records_path, "rb") as f:
            record_ids, record_texts, record_annotation_ids, record_reasons = pickle.load(
                f
            )
        # Fit NearestNeighbors only if we actually have some clusters
        if codebook_embeddings.shape[0] > 0:
            knn = NearestNeighbors(n_neighbors=exp_arg["comparison_k"], metric="cosine")
            knn.fit(codebook_embeddings)
        else:
            knn = None
    else:
        embedding_dim = embedder.get_sentence_embedding_dimension()

        # Create empty structures
        codebook_embeddings = np.empty((0, embedding_dim), dtype="float32")
        codebook_ids = []
        codebook_descriptions = []
        record_ids = []
        record_texts = []
        record_annotation_ids = []
        record_reasons = []

        # Save empty files immediately
        np.save(codebook_embeddings_path, codebook_embeddings)
        with open(codebook_ids_descriptions_path, "wb") as f:
            pickle.dump((codebook_ids, codebook_descriptions), f)
        with open(annotated_records_path, "wb") as f:
            pickle.dump((record_ids, record_texts, record_annotation_ids, record_reasons), f)

        knn = None  # No index until enough data

    database_dict = {
        "codebook_embeddings": codebook_embeddings,
        "codebook_ids": codebook_ids,
        "codebook_descriptions": codebook_descriptions,
        "record_ids": record_ids,
        "record_texts": record_texts,
        "record_annotation_ids": record_annotation_ids,
        "record_reasons": record_reasons,
        "knn": knn,
    }
    return database_dict


def annotate_record(agent, embedder, record_arg, exp_arg):
    database_dict = load_experiment_database(exp_arg, embedder)

    # Create text description for embedding
    record_text = create_author_record_description(record_arg)

    # Generate embedding of the new record
    new_embedding = embed_texts([record_text], embedder)

    # Search for similar records
    if len(database_dict["codebook_embeddings"]) > 0:
        if len(database_dict["codebook_embeddings"]) <= exp_arg["comparison_k"]:
            # Too few examples, return all
            similar_records_dict = {
                database_dict["codebook_ids"][idx]: database_dict["codebook_descriptions"][idx]
                for idx in range(len(database_dict["codebook_ids"]))
            }
        else:
            # Enough examples, run KNN
            D, I = database_dict["knn"].kneighbors(
                new_embedding, n_neighbors=exp_arg["comparison_k"]
            )
            similar_records_dict = {
                database_dict["codebook_ids"][idx]: database_dict["codebook_descriptions"][idx]
                for idx in I[0]
            }
    else:
        similar_records_dict = {}

    # Create query for LLM annotator (baseline)
    user_query = create_user_query(record_text, similar_records_dict)

    # Generate LLM annotation
    response = agent.query(user_query)
    try:
        current_annotation_id, current_reason = extract_annotation_from_noisy_text(response)
    except Exception as e:
        print(f"Failed response: {response}")
        print(f"Error: {str(e)}")
        return False

    database_folder = os.path.join("databases", exp_arg["experiment_name"])

    # Paths for codebook persistence
    codebook_embeddings_path = os.path.join(
        database_folder, f"{exp_arg['experiment_name']}_codebook_embeddings.npy"
    )
    codebook_ids_descriptions_path = os.path.join(
        database_folder, f"{exp_arg['experiment_name']}_codebook_ids_descriptions.pkl"
    )

    # Make local, mutable copies
    updated_codebook_embeddings = database_dict["codebook_embeddings"]
    updated_codebook_ids = database_dict["codebook_ids"].copy()
    updated_codebook_descriptions = database_dict["codebook_descriptions"].copy()

    if current_annotation_id == -1:
        # New author cluster: initialize profile with this publication only
        new_cluster_id = (max(updated_codebook_ids) + 1) if updated_codebook_ids else 1
        current_annotation_id = new_cluster_id

        updated_codebook_ids.append(new_cluster_id)
        updated_codebook_descriptions.append(record_text)

        if updated_codebook_embeddings.size == 0:
            # First cluster
            updated_codebook_embeddings = new_embedding
        else:
            updated_codebook_embeddings = np.vstack(
                [updated_codebook_embeddings, new_embedding]
            )

        # Save updated codebook (embeddings + aggregated descriptions)
        np.save(codebook_embeddings_path, updated_codebook_embeddings)
        with open(codebook_ids_descriptions_path, "wb") as f:
            pickle.dump((updated_codebook_ids, updated_codebook_descriptions), f)
    else:
        # Existing author cluster: aggregate this publication into the author profile
        if current_annotation_id in updated_codebook_ids:
            cluster_idx = updated_codebook_ids.index(current_annotation_id)

            base_profile = updated_codebook_descriptions[cluster_idx]
            # Avoid trivial duplication if this record_text is already present
            if record_text and record_text not in base_profile:
                aggregated_profile = base_profile + " || " + record_text
            else:
                aggregated_profile = base_profile

            # Re-embed the aggregated author profile
            aggregated_embedding = embed_texts([aggregated_profile], embedder)[0]

            # Update in-place
            updated_codebook_descriptions[cluster_idx] = aggregated_profile
            updated_codebook_embeddings = updated_codebook_embeddings.copy()
            updated_codebook_embeddings[cluster_idx] = aggregated_embedding

            # Persist updated profiles and embeddings
            np.save(codebook_embeddings_path, updated_codebook_embeddings)
            with open(codebook_ids_descriptions_path, "wb") as f:
                pickle.dump((updated_codebook_ids, updated_codebook_descriptions), f)
        else:
            # Fallback: if the model returned an unknown cluster ID, treat as a new cluster
            new_cluster_id = (max(updated_codebook_ids) + 1) if updated_codebook_ids else 1
            current_annotation_id = new_cluster_id

            updated_codebook_ids.append(new_cluster_id)
            updated_codebook_descriptions.append(record_text)

            if updated_codebook_embeddings.size == 0:
                updated_codebook_embeddings = new_embedding
            else:
                updated_codebook_embeddings = np.vstack(
                    [updated_codebook_embeddings, new_embedding]
                )

            np.save(codebook_embeddings_path, updated_codebook_embeddings)
            with open(codebook_ids_descriptions_path, "wb") as f:
                pickle.dump((updated_codebook_ids, updated_codebook_descriptions), f)

    # Save annotated data point
    updated_record_ids = database_dict["record_ids"].copy()
    updated_record_ids.append(record_arg["pub_id"])

    updated_record_texts = database_dict["record_texts"].copy()
    updated_record_texts.append(record_text)

    updated_annotation_ids = database_dict["record_annotation_ids"].copy()
    updated_annotation_ids.append(current_annotation_id)

    updated_reasons = database_dict["record_reasons"].copy()
    updated_reasons.append(current_reason)

    annotated_records_path = os.path.join(
        database_folder, f"{exp_arg['experiment_name']}_annotated_records.pkl"
    )
    with open(annotated_records_path, "wb") as f:
        pickle.dump(
            (updated_record_ids, updated_record_texts, updated_annotation_ids, updated_reasons),
            f,
        )

    return True


def run_experiment(exp_arg):
    failed_records = []
    for itr_ in range(exp_arg["max_attempts"]):
        successful_ids = load_checkpoint(exp_arg["experiment_name"])
        records = load_experiment_csv(
            exp_arg["input_csv_path"],
            exp_arg["atomic_name"],
            successful_ids,
            exp_arg["replication_id"],
        )
        total_records = len(records)

        if total_records == 0:
            print(
                f"All records have been annotated for the experiment {exp_arg['experiment_name']}; Exiting."
            )
            break
        else:
            print(
                f"{total_records} records remaining for the experiment {exp_arg['experiment_name']}."
            )
            print(f"Attempt {itr_+1}.")

        # Initialize LLM Agent and Embedder Models
        agent = OllamaAgent(
            model_name=exp_arg["llm_model"],
            atomic_name=exp_arg["atomic_name"],
            comparison_k=exp_arg["comparison_k"],
        )
        failed_records = []
        device = "cuda" if torch.cuda.is_available() else "cpu"
        embedder = SentenceTransformer(exp_arg["embedding_model"], device=device)

        # Loop through records
        for idx, record in enumerate(
            tqdm(records, desc="Annotating Records", dynamic_ncols=True)
        ):
            try:
                success = annotate_record(
                    agent=agent,
                    embedder=embedder,
                    record_arg=record,
                    exp_arg=exp_arg,
                )
                if success:
                    save_checkpoint(exp_arg["experiment_name"], record["pub_id"])
                else:
                    failed_records.append(record["pub_id"])
            except Exception as e:
                print(f"FAILED to annotate record {idx + 1}: {str(e)}")
                failed_records.append(record.get("pub_id", f"unknown_{idx}"))

        if failed_records:
            failed_dir = f"checkpoints/{exp_arg['experiment_name']}/"
            os.makedirs(failed_dir, exist_ok=True)
            failed_path = os.path.join(failed_dir, "failed_ids.txt")
            with open(failed_path, "w") as f:
                for record_id in failed_records:
                    f.write(f"{record_id}\n")
            print(f"Saved {len(failed_records)} failed records to {failed_path}")

    if exp_arg["save_csvs"]:
        if failed_records:
            print("You have unfinished annotations.")
        else:
            export_annotations(exp_arg["experiment_name"])


def create_cluster_output(exp_arg, output_path):
    """
    Create output CSV similar to replica.py format with cluster_id assignments.
    """
    # Load annotated records
    database_folder = os.path.join("databases", exp_arg["experiment_name"])
    annotated_records_path = os.path.join(
        database_folder, f"{exp_arg['experiment_name']}_annotated_records.pkl"
    )

    if not os.path.exists(annotated_records_path):
        print(f"No annotated records found for {exp_arg['experiment_name']}")
        return

    with open(annotated_records_path, "rb") as f:
        record_ids, record_texts, record_annotation_ids, record_reasons = pickle.load(f)

    # Load original CSV to get full records
    df = pd.read_csv(exp_arg["input_csv_path"])
    df = df[df["atomic_name"] == exp_arg["atomic_name"]]

    # Ensure pub_id exists
    if "pub_id" not in df.columns:
        df["pub_id"] = df.apply(
            lambda row: hashlib.md5(
                f'{row.get("title","")}||{row.get("year","")}||{row.get("venue","")}'.encode(
                    "utf-8"
                )
            ).hexdigest()[:16],
            axis=1,
        )

    # Create mapping from pub_id to annotation_id (cluster_id)
    id_to_cluster = dict(zip(record_ids, record_annotation_ids))

    # Add cluster_id to dataframe
    df["cluster_id"] = df["pub_id"].map(id_to_cluster).fillna(-1).astype(int)

    # Save output
    df.to_csv(output_path, index=False)
    print(f"Saved cluster assignments to {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="MuseScorer-based author disambiguation using semantic embeddings and LLM (baseline prompt only)"
    )
    parser.add_argument("--csv", required=True, help="Input DBLP subset CSV")
    parser.add_argument(
        "--name", required=True, help='Atomic name to process, e.g., "Y Zhang"'
    )
    parser.add_argument(
        "--out",
        default="musescorer_baseline_clusters.csv",
        help="Output CSV with cluster assignments",
    )
    parser.add_argument(
        "--llm_model",
        default="llama3.3",
        help="Ollama model name (e.g., llama3.3, mistral)",
    )
    parser.add_argument(
        "--comparison_k",
        type=int,
        default=10,
        help="Number of similar records to retrieve for comparison",
    )
    parser.add_argument(
        "--embedding_model",
        default="all-mpnet-base-v2",
        help="Sentence transformer model for embeddings",
    )
    parser.add_argument(
        "--replication_id",
        type=int,
        default=1,
        help="Seed for reproducible shuffling",
    )
    parser.add_argument(
        "--max_attempts",
        type=int,
        default=3,
        help="Maximum number of attempts to process failed records",
    )
    parser.add_argument(
        "--stats_csv",
        type=str,
        default=None,
        help="Optional path to append performance stats CSV",
    )

    args = parser.parse_args()

    run_start = time.time()

    # Create experiment arguments; mode is implicitly "baseline"
    experiment_name = (
        f"{args.name.replace(' ', '_')}_{args.llm_model.replace('.', '_')}_baseline"
        f"_k{args.comparison_k}_r{args.replication_id}"
    )

    exp_arg = {
        "experiment_name": experiment_name,
        "atomic_name": args.name,
        "input_csv_path": args.csv,
        "llm_model": args.llm_model,
        "replication_id": args.replication_id,
        "comparison_k": args.comparison_k,
        "save_csvs": True,
        "max_attempts": args.max_attempts,
        "embedding_model": args.embedding_model,
    }

    # Run experiment
    run_experiment(exp_arg)

    # Create cluster output
    create_cluster_output(exp_arg, args.out)

    # Calculate stats
    database_folder = os.path.join("databases", experiment_name)
    annotated_records_path = os.path.join(
        database_folder, f"{experiment_name}_annotated_records.pkl"
    )

    if os.path.exists(annotated_records_path):
        with open(annotated_records_path, "rb") as f:
            record_ids, record_texts, record_annotation_ids, record_reasons = pickle.load(
                f
            )

        num_clusters = len(set(record_annotation_ids))
        num_records = len(record_ids)

        wall_time = time.time() - run_start

        result = {
            "atomic_name": args.name,
            "num_records": num_records,
            "num_clusters": num_clusters,
            "output": args.out,
            "mode": "musescorer-baseline",
            "llm_model": args.llm_model,
            "comparison_k": args.comparison_k,
            "embedding_model": args.embedding_model,
            "wall_time_sec": wall_time,
        }

        print(json.dumps(result, indent=2))

        # Optional CSV logging
        if args.stats_csv:
            is_new = not os.path.exists(args.stats_csv)
            with open(args.stats_csv, "a", newline="", encoding="utf-8") as fstats:
                w = csv.writer(fstats)
                if is_new:
                    w.writerow(
                        [
                            "atomic_name",
                            "mode",
                            "llm_model",
                            "comparison_k",
                            "embedding_model",
                            "num_records",
                            "num_clusters",
                            "wall_time_sec",
                            "output",
                        ]
                    )
                w.writerow(
                    [
                        result["atomic_name"],
                        result["mode"],
                        result["llm_model"],
                        result["comparison_k"],
                        result["embedding_model"],
                        result["num_records"],
                        result["num_clusters"],
                        f"{result['wall_time_sec']:.6f}",
                        result["output"],
                    ]
                )


if __name__ == "__main__":
    main()


