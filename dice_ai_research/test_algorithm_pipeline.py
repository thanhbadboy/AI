import tempfile
import unittest
from pathlib import Path

from algorithm_pipeline import run_algorithm_experiments
from research_store import ResearchStore


class AlgorithmPipelineTests(unittest.TestCase):
    def test_cycle_registers_and_tests_candidates_against_both_baselines(self):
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

            self.assertEqual(result["evaluated"], 4)
            self.assertIn("theoretical_dice_total", result["baselines"])
            self.assertIn("uniform_total", result["baselines"])
            self.assertIsNotNone(result["best_candidate"])
            self.assertEqual(len(store.list_experiments()), 4)
            self.assertEqual(len(store.list_algorithms()), 4)
            self.assertTrue(all(candidate["reused"] for candidate in repeated_result["results"]))
            self.assertEqual(len(store.list_experiments()), 4)


if __name__ == "__main__":
    unittest.main()
