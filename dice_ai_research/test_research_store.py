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
        self.assertEqual(len(self.store.list_predictions(pending_only=True)), 0)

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

    def test_unwritable_database_uses_explicit_fallback(self):
        fallback_path = str(Path(self.temp_dir.name) / "fallback" / "research.db")
        store = ResearchStore("/proc/research-scientist/research.db", fallback_path)

        with self.assertLogs(level="WARNING"):
            resolved_path = store.initialize()

        self.assertEqual(resolved_path, fallback_path)
        self.assertTrue(Path(fallback_path).exists())


if __name__ == "__main__":
    unittest.main()
