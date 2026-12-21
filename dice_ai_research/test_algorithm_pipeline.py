import tempfile
import unittest
from pathlib import Path

from algorithm_pipeline import run_algorithm_experiments
from algorithm_lab import THEORETICAL
from research_store import ResearchStore


class AlgorithmPipelineTests(unittest.TestCase):
    def test_without_ai_proposals_pipeline_runs_only_reference_baselines(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            store = ResearchStore(str(Path(temp_dir) / "research.db"))
            store.initialize()
            records = [
                {"round_no": index, "total": 8 if index % 2 else 11}
                for index in range(40)
            ]

            result = run_algorithm_experiments(
                records,
                store,
                max_experiments=4,
                min_train=30,
            )
            repeated_result = run_algorithm_experiments(
                records,
                store,
                max_experiments=4,
                min_train=30,
            )

            self.assertEqual(result["evaluated"], 2)
            self.assertIn("theoretical_dice_total", result["baselines"])
            self.assertIn("uniform_total", result["baselines"])
            self.assertIsNone(result["best_candidate"])
            self.assertEqual(len(store.list_experiments()), 2)
            self.assertEqual(len(store.list_algorithms()), 2)
            self.assertTrue(all(candidate["reused"] for candidate in repeated_result["results"]))
            self.assertTrue(
                all(candidate["queue"]["status"] == "REUSED"
                    for candidate in repeated_result["results"])
            )
            self.assertTrue(
                all(0 <= value <= 1 for value in result["multiple_testing"]["p_values"])
            )
            self.assertEqual(len(store.list_experiments()), 2)

    def test_ai_formula_proposals_are_bounded_and_experimentally_evaluated(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            store = ResearchStore(str(Path(temp_dir) / "research.db"))
            store.initialize()
            records = [
                {"round_no": index, "total": 8 if index % 2 else 11}
                for index in range(50)
            ]

            result = run_algorithm_experiments(
                records,
                store,
                max_experiments=20,
                min_train=30,
                model_proposals=[{
                    "name": "ai_finding_formula",
                    "definition": {
                        "family": "python_formula",
                        "expression": "max(1e-9, historical * exp(beta * (recent - historical)))",
                        "parameters": {"beta": 4.0},
                    },
                    "hypothesis": "Recent history may be more informative.",
                }],
            )

            proposal = next(
                item for item in result["results"]
                if item["name"] == "ai_finding_formula"
            )
            self.assertEqual(proposal["discovery_type"], "AI_PROPOSED_NOVEL")
            self.assertEqual(proposal["metrics"]["status"], "ok")

    def test_ai_generated_python_formula_is_evaluated_by_walk_forward(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            store = ResearchStore(str(Path(temp_dir) / "research.db"))
            store.initialize()
            records = [
                {"round_no": index, "total": 8 if index % 2 else 11}
                for index in range(50)
            ]

            result = run_algorithm_experiments(
                records,
                store,
                max_experiments=2,
                min_train=30,
                model_proposals=[{
                    "name": "finding_based_formula",
                    "definition": {
                        "family": "python_formula",
                        "expression": "max(1e-9, historical * exp(beta * (recent - historical)))",
                        "parameters": {"beta": 4.0},
                    },
                    "hypothesis": "Recent evidence may shift smoothed historical probabilities.",
                    "basis": "The recent and full-history empirical distributions differ.",
                }],
            )

            self.assertEqual(result["candidates_generated"], 3)
            candidate = next(
                item for item in result["results"]
                if item["name"] == "finding_based_formula"
            )
            self.assertEqual(candidate["metrics"]["status"], "ok")
            self.assertEqual(candidate["discovery_type"], "AI_PROPOSED_NOVEL")
            self.assertEqual(
                store.list_algorithm_learning_feedback(limit=1)[0]["basis"],
                "The recent and full-history empirical distributions differ.",
            )
            prediction = next(
                item for item in result["online_predictions"]
                if item["algorithm_id"] == candidate["id"]
            )
            self.assertAlmostEqual(
                sum(prediction["probabilities"]),
                1.0,
            )

    def test_formula_is_preflighted_against_latest_history_before_ledger_prediction(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            store = ResearchStore(str(Path(temp_dir) / "research.db"))
            store.initialize()
            records = [
                {"round_no": index, "session": "test", "total": 8}
                for index in range(40)
            ]

            result = run_algorithm_experiments(
                records,
                store,
                max_experiments=3,
                min_train=30,
                model_proposals=[{
                    "name": "latest_window_failure",
                    "definition": {
                        "family": "python_formula",
                        "expression": "theoretical / ((sample_size - 40) ** 2)",
                    },
                }],
            )

            candidate = next(
                item for item in result["results"]
                if item["name"] == "latest_window_failure"
            )
            self.assertEqual(candidate["metrics"]["status"], "invalid_formula")
            self.assertEqual(candidate["metrics"]["validation"], "full_history_preflight")
            self.assertFalse(any(
                item["algorithm_id"] == candidate["id"]
                for item in result["online_predictions"]
            ))

    def test_pipeline_ignores_prebuilt_family_proposals(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            store = ResearchStore(str(Path(temp_dir) / "research.db"))
            store.initialize()
            records = [
                {"round_no": index, "total": 8 if index % 2 else 11}
                for index in range(40)
            ]

            result = run_algorithm_experiments(
                records,
                store,
                max_experiments=4,
                min_train=30,
                model_proposals=[{
                    "name": "prebuilt_family",
                    "definition": {
                        "family": "window_empirical",
                        "alpha": 1.0,
                        "window": 20,
                    },
                }],
            )

            self.assertEqual(result["evaluated"], 2)
            self.assertNotIn(
                "prebuilt_family",
                {item["name"] for item in result["results"]},
            )

    def test_eliminated_algorithm_is_not_repredicted(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            store = ResearchStore(str(Path(temp_dir) / "research.db"))
            store.initialize()
            eliminated_id = store.register_algorithm(
                "eliminated_empirical",
                {"family": "empirical", "alpha": 1.0},
                status="ELIMINATED",
            )
            records = [
                {"round_no": index, "session": "test", "total": 8 if index % 2 else 11}
                for index in range(40)
            ]

            result = run_algorithm_experiments(
                records,
                store,
                max_experiments=4,
                min_train=30,
            )

            predicted_ids = {
                prediction["algorithm_id"]
                for prediction in result["online_predictions"]
            }
            self.assertNotIn(eliminated_id, predicted_ids)

    def test_online_elimination_uses_scored_ledger_and_skips_new_prediction(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            store = ResearchStore(str(Path(temp_dir) / "research.db"))
            store.initialize()
            theoretical_id = store.register_algorithm(
                "theoretical_dice_total",
                {"family": "theoretical"},
            )
            uniform_id = store.register_algorithm(
                "uniform_total",
                {"family": "uniform"},
            )
            candidate_id = store.register_algorithm(
                "ai_formula_ledger",
                {"family": "python_formula", "expression": "theoretical"},
            )
            candidate_bad_distribution = [0.0] * 16
            candidate_bad_distribution[0] = 1.0
            for round_no in range(1, 21):
                store.save_prediction(theoretical_id, list(THEORETICAL), "session", round_no)
                store.save_prediction(uniform_id, [1 / 16] * 16, "session", round_no)
                store.save_prediction(
                    candidate_id,
                    candidate_bad_distribution,
                    "session",
                    round_no,
                )
            records = [
                {"round_no": round_no, "session": "session", "total": 10}
                for round_no in range(1, 41)
            ]

            result = run_algorithm_experiments(
                records,
                store,
                max_experiments=3,
                min_train=30,
                model_proposals=[{
                    "name": "ai_formula_ledger",
                    "definition": {
                        "family": "python_formula",
                        "expression": "theoretical",
                    },
                    "hypothesis": "test learned online elimination",
                }],
            )

            candidate_result = next(
                item for item in result["results"] if item.get("id") == candidate_id
            )
            self.assertEqual(candidate_result["online_metrics"]["samples"], 20)
            self.assertEqual(
                store.list_algorithms(limit=100, status="ELIMINATED")[0]["id"],
                candidate_id,
            )
            self.assertNotIn(
                candidate_id,
                {item["algorithm_id"] for item in result["online_predictions"]},
            )


if __name__ == "__main__":
    unittest.main()
