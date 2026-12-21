import math
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from research_store import ResearchStore


class ResearchStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database_path = str(Path(self.temp_dir.name) / "research.db")
        self.store = ResearchStore(self.database_path)
        self.store.initialize()

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_algorithm_registry_deduplicates_definitions(self):
        definition = {"family": "empirical", "alpha": 1.0}

        first_id = self.store.register_algorithm("empirical", definition)
        second_id = self.store.register_algorithm("renamed", definition)

        self.assertEqual(first_id, second_id)
        self.assertEqual(len(self.store.list_algorithms()), 1)

    def test_experiments_events_and_state_persist(self):
        algorithm_id = self.store.register_algorithm(
            "uniform",
            {"family": "uniform"},
        )
        self.store.save_experiment(
            algorithm_id,
            "dataset-hash",
            {"accuracy": 0.25},
            "BASELINE",
        )
        self.store.save_event("RESEARCH", "cycle", {"sample_size": 30})
        self.store.save_state("cycle_count", 4)

        self.assertEqual(
            self.store.list_experiments()[0]["metrics"],
            {"accuracy": 0.25},
        )
        self.assertEqual(
            self.store.list_recent_events()[0]["payload"],
            {"sample_size": 30},
        )
        self.assertEqual(self.store.get_state("cycle_count"), 4)

    def test_algorithm_learning_feedback_includes_previous_definition_and_results(self):
        algorithm_id = self.store.register_algorithm(
            "window_candidate",
            {"family": "window_empirical", "alpha": 1.0, "window": 20},
        )
        self.store.update_algorithm_status(algorithm_id, "ELIMINATED")
        self.store.save_experiment(
            algorithm_id,
            "history-hash",
            {
                "metrics": {
                    "status": "ok",
                    "samples": 50,
                    "log_loss": 2.4,
                    "brier_score": 0.9,
                    "accuracy": 0.1,
                    "log_loss_samples": [1.0, 2.0],
                },
                "comparison": {"status": "WEAK", "verified": False},
                "hypothesis": "Recent results may contain a temporary shift.",
                "basis": "The last 20 outcomes differ from the full-history counts.",
            },
            "ELIMINATED",
        )

        feedback = self.store.list_algorithm_learning_feedback(limit=1)

        self.assertEqual(len(feedback), 1)
        self.assertEqual(feedback[0]["algorithm_name"], "window_candidate")
        self.assertEqual(
            feedback[0]["definition"],
            {"family": "window_empirical", "alpha": 1.0, "window": 20},
        )
        self.assertEqual(feedback[0]["algorithm_status"], "ELIMINATED")
        self.assertEqual(feedback[0]["metrics"]["log_loss"], 2.4)
        self.assertEqual(
            feedback[0]["hypothesis"],
            "Recent results may contain a temporary shift.",
        )
        self.assertEqual(
            feedback[0]["basis"],
            "The last 20 outcomes differ from the full-history counts.",
        )
        self.assertNotIn("log_loss_samples", feedback[0]["metrics"])

    def test_prediction_ledger_locks_and_reconciles(self):
        algorithm_id = self.store.register_algorithm(
            "empirical",
            {"family": "empirical", "alpha": 1.0},
        )
        probabilities = [1 / 16] * 16
        prediction_id = self.store.save_prediction(
            algorithm_id,
            probabilities,
            session="session-a",
            round_no=42,
        )

        pending = self.store.list_predictions(pending_only=True)
        reconciled = self.store.reconcile_predictions([
            {"session": "session-a", "round_no": 42, "total": 10},
        ])

        self.assertEqual(len(pending), 1)
        self.assertTrue(pending[0]["locked"])
        self.assertEqual(reconciled, 1)
        prediction = self.store.list_predictions()[0]
        self.assertEqual(prediction["id"], prediction_id)
        self.assertEqual(prediction["outcome_total"], 10)
        self.assertAlmostEqual(prediction["outcome_log_loss"], -math.log(1 / 16))
        self.assertIsNotNone(prediction["outcome_brier_score"])
        self.assertEqual(prediction["outcome_correct"], 0)
        self.assertAlmostEqual(prediction["outcome_accuracy"], 1 / 16)
        self.assertEqual(len(self.store.list_predictions(pending_only=True)), 0)

    def test_prediction_requires_a_round_and_normalized_probabilities(self):
        algorithm_id = self.store.register_algorithm(
            "uniform",
            {"family": "uniform"},
        )
        with self.assertRaisesRegex(ValueError, "round_no is required"):
            self.store.save_prediction(algorithm_id, [1 / 16] * 16)
        with self.assertRaisesRegex(ValueError, "normalized distribution"):
            self.store.save_prediction(algorithm_id, [0.5] * 16, round_no=42)

    def test_existing_scored_ledger_rows_are_migrated_with_metrics(self):
        legacy_path = str(Path(self.temp_dir.name) / "legacy.db")
        probabilities = [1 / 16] * 16
        with sqlite3.connect(legacy_path) as connection:
            connection.executescript(
                """
                CREATE TABLE algorithms (id TEXT PRIMARY KEY);
                CREATE TABLE prediction_ledger (
                    id TEXT PRIMARY KEY,
                    algorithm_id TEXT NOT NULL,
                    session TEXT,
                    round_no TEXT,
                    predicted_probabilities_json TEXT NOT NULL,
                    predicted_top_total INTEGER,
                    predicted_at TEXT NOT NULL,
                    outcome_total INTEGER,
                    scored_at TEXT,
                    locked INTEGER NOT NULL DEFAULT 1
                );
                INSERT INTO algorithms (id) VALUES ('legacy-algorithm');
                """
            )
            connection.execute(
                """
                INSERT INTO prediction_ledger
                    (id, algorithm_id, session, round_no, predicted_probabilities_json,
                     predicted_top_total, predicted_at, outcome_total, scored_at, locked)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
                """,
                (
                    "legacy-prediction",
                    "legacy-algorithm",
                    "session",
                    "1",
                    json.dumps(probabilities),
                    3,
                    "2026-01-01T00:00:00+00:00",
                    10,
                    "2026-01-01T00:01:00+00:00",
                ),
            )

        migrated_store = ResearchStore(legacy_path)
        migrated_store.initialize()
        prediction = migrated_store.list_predictions()[0]

        self.assertAlmostEqual(prediction["outcome_log_loss"], -math.log(1 / 16))
        self.assertAlmostEqual(prediction["outcome_accuracy"], 1 / 16)
        self.assertEqual(migrated_store.get_online_metrics("legacy-algorithm")["samples"], 1)

    def test_missing_result_retries_then_matches_without_overwriting_prediction(self):
        algorithm_id = self.store.register_algorithm(
            "uniform",
            {"family": "uniform"},
        )
        probabilities = [1 / 16] * 16
        prediction_id = self.store.save_prediction(
            algorithm_id,
            probabilities,
            session="session-a",
            round_no=42,
        )

        self.assertEqual(
            self.store.reconcile_predictions([
                {"session": "session-b", "round_no": 42, "total": 10},
            ]),
            0,
        )
        pending = self.store.list_predictions(pending_only=True)[0]
        self.assertEqual(pending["retry_count"], 1)

        self.assertEqual(
            self.store.reconcile_predictions([
                {"session": "session-a", "round_no": "42", "total": 10},
            ]),
            1,
        )
        reconciled = self.store.list_predictions()[0]
        self.assertEqual(reconciled["id"], prediction_id)
        self.assertEqual(reconciled["probabilities"], probabilities)
        self.assertEqual(reconciled["outcome_total"], 10)
        self.assertEqual(
            self.store.reconcile_predictions([
                {"session": "session-a", "round_no": 42, "total": 12},
            ]),
            0,
        )
        self.assertEqual(self.store.list_predictions()[0]["outcome_total"], 10)

    def test_experiment_queue_deduplicates_and_resumes(self):
        definition = {"family": "window_empirical", "window": 30}
        first = self.store.enqueue_experiment(definition, priority=2)
        duplicate = self.store.enqueue_experiment(definition, priority=100)
        claimed = self.store.claim_experiment()
        self.store.complete_experiment(claimed["id"], {"metrics": {"accuracy": 0.3}})

        self.assertTrue(duplicate["duplicate"])
        self.assertEqual(first["id"], duplicate["id"])
        self.assertEqual(claimed["definition"], definition)
        self.assertEqual(self.store.list_experiment_queue()[0]["status"], "COMPLETED")

    def test_online_metrics_are_computed_after_real_outcomes(self):
        algorithm_id = self.store.register_algorithm(
            "empirical",
            {"family": "empirical", "alpha": 1.0},
        )
        probabilities = [1 / 16] * 16
        for round_no in range(100, 125):
            self.store.save_prediction(
                algorithm_id,
                probabilities,
                round_no=round_no,
            )
        reconciled = self.store.reconcile_predictions([
            {"round_no": round_no, "total": 9}
            for round_no in range(100, 125)
        ])
        metrics = self.store.get_online_metrics(algorithm_id)

        self.assertEqual(reconciled, 25)
        self.assertEqual(metrics["status"], "OK")
        self.assertEqual(metrics["samples"], 25)
        self.assertGreater(metrics["log_loss"], 0)
        self.assertGreater(metrics["brier_score"], 0)
        self.assertEqual(metrics["accuracy"], 1 / 16)

    def test_unwritable_database_uses_explicit_fallback(self):
        fallback_path = str(Path(self.temp_dir.name) / "fallback" / "research.db")
        store = ResearchStore("/proc/research-scientist/research.db", fallback_path)

        with self.assertLogs(level="WARNING"):
            resolved_path = store.initialize()

        self.assertEqual(resolved_path, fallback_path)
        self.assertTrue(Path(fallback_path).exists())


if __name__ == "__main__":
    unittest.main()
