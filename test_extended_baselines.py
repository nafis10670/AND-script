import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from and_baseline_common import (
    apply_pair_decisions,
    candidate_pairs_for_name,
    evaluate_dataframe,
    make_name_folds,
    official_pairwise_metrics,
    validate_name_folds,
)
from evaluate_extended_study import parse_comparison
from run_llm_on_baselines import (
    choose_names,
    materialize_subsets,
    parse_methods,
    run_arm,
    validate_sources,
)


class ExtendedBaselineTests(unittest.TestCase):
    def synthetic(self):
        rows = []
        for name in ("a_name", "b_name"):
            for i, (author, cluster) in enumerate(
                (("x", 0), ("x", 0), ("y", 1), ("y", 2))
            ):
                rows.append(
                    {
                        "atomic_name": name,
                        "author_id": f"{name}:{author}",
                        "paper_id": f"{name}:{i}",
                        "cluster_id": cluster,
                        "coauthors": ["shared1", "shared2"] if cluster in (1, 2) else [],
                        "keywords": ["key1", "key2"] if cluster in (1, 2) else [],
                        "institution_norm": "same" if cluster in (1, 2) else "",
                        "title": "a useful title",
                        "venue": "v",
                        "year": 2020,
                        "references": [],
                    }
                )
        return pd.DataFrame(rows)

    def test_macro_and_micro(self):
        result = evaluate_dataframe(self.synthetic())
        self.assertIn("micro", result)
        self.assertIn("macro", result)
        self.assertEqual(result["names"], 2)
        self.assertGreater(result["macro"]["f1"], 0)

    def test_name_folds_are_deterministic_and_complete(self):
        names = [f"name_{i}" for i in range(10)]
        one = make_name_folds(names, 5, 7)
        two = make_name_folds(names, 5, 7)
        self.assertEqual(one, two)
        validate_name_folds(one, names)

    def test_official_zero_true_positive_edge_case(self):
        metrics = official_pairwise_metrics(["a", "b"], [0, 1])
        self.assertEqual(metrics, {"precision": 0.0, "recall": 0.0, "f1": 0.0})

    def test_candidate_and_merge(self):
        df = self.synthetic()
        gdf = df[df["atomic_name"] == "a_name"]
        pairs = candidate_pairs_for_name(gdf)
        self.assertEqual([(p[0], p[1]) for p in pairs], [(1, 2)])
        accepted = {("a_name", 1, 2): True, ("b_name", 1, 2): True}
        merged, count = apply_pair_decisions(df, accepted)
        self.assertEqual(count, 2)
        self.assertEqual(merged.groupby("atomic_name")["cluster_id"].nunique().tolist(), [2, 2])

    def test_cascade_method_and_comparison_parsing(self):
        self.assertEqual(parse_methods("t1, U2,snd"), ["T1", "U2", "SND"])
        self.assertEqual(parse_comparison("U2L=U2"), ("U2L", "U2"))
        with self.assertRaises(ValueError):
            parse_methods("missing")
        with self.assertRaises(ValueError):
            parse_comparison("U2L")

    def test_cascade_names_are_deterministic(self):
        names = [f"name_{i:02d}" for i in range(30)]
        selected = choose_names(names, 20, 42)
        self.assertEqual(selected, choose_names(list(reversed(names)), 20, 42))
        self.assertEqual(len(selected), 20)
        with self.assertRaises(ValueError):
            choose_names(names, 31, 42)

    def test_cascade_subset_validation_and_materialization(self):
        df = self.synthetic()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            one = root / "one.csv"
            two = root / "two.csv"
            df.to_csv(one, index=False)
            changed = df.copy()
            changed["cluster_id"] = changed["cluster_id"] + 100
            changed.to_csv(two, index=False)
            frames, names = validate_sources({"T1": one, "U2": two})
            self.assertEqual(names, ["a_name", "b_name"])
            outputs = materialize_subsets(frames, ["b_name"], root / "inputs")
            for path in outputs.values():
                subset = pd.read_csv(path)
                self.assertEqual(set(subset["atomic_name"]), {"b_name"})
                self.assertEqual(len(subset), 4)

    def test_cascade_rejects_row_mismatch(self):
        df = self.synthetic()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            one = root / "one.csv"
            two = root / "two.csv"
            df.to_csv(one, index=False)
            df.iloc[:-1].to_csv(two, index=False)
            with self.assertRaises(ValueError):
                validate_sources({"T1": one, "U2": two})

    def test_cascade_skip_existing_records_merge_invariant(self):
        df = self.synthetic()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            input_csv = root / "input.csv"
            output_csv = root / "output.csv"
            df.to_csv(input_csv, index=False)
            merged = df.copy()
            merged.loc[merged["cluster_id"] == 2, "cluster_id"] = 1
            merged.to_csv(output_csv, index=False)
            result = run_arm(
                input_csv=input_csv,
                output_csv=output_csv,
                model="unused",
                backend="ollama",
                ollama_host=None,
                max_pairs=50,
                sleep=0.0,
                accept_all=False,
                skip_existing=True,
                fresh=False,
            )
            self.assertEqual(result["status"], "skipped_existing")
            self.assertEqual(result["merges"], 1)


if __name__ == "__main__":
    unittest.main()
