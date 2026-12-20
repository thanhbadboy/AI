import unittest

from algorithm_lab import (
    THEORETICAL,
    analyze_prediction_failures,
    benjamini_hochberg,
    dataset_fingerprint,
    detect_distribution_drift,
    evaluate_algorithm,
    generate_candidates,
    independent_verification,
    predict_total,
    validate_algorithm_definition,
    verify_against_baselines,
    verify_against_theoretical,
)


class AlgorithmLabTests(unittest.TestCase):
    def test_theoretical_distribution_and_predictions_are_normalized(self):
        self.assertAlmostEqual(sum(THEORETICAL), 1.0)
        self.assertAlmostEqual(predict_total([], {"family": "theoretical"})[7], 27 / 216)
        self.assertAlmostEqual(
            sum(
                predict_total(
                    [{"total": 9}, {"total": 10}],
                    {
                        "family": "weighted_ensemble",
                        "components": [
                            {"family": "empirical", "alpha": 1.0},
                            {"family": "recency_weighted", "alpha": 1.0, "decay": 0.9},
                        ],
                        "weights": [0.4, 0.6],
                    },
                )
            ),
            1.0,
        )
        self.assertAlmostEqual(
            sum(
                predict_total(
                    [{"total": 9}, {"total": 10}],
                    {
                        "family": "power",
                        "component": {"family": "empirical", "alpha": 1.0},
                        "exponent": 1.5,
                    },
                )
            ),
            1.0,
        )

    def test_walk_forward_metrics_use_only_test_suffix(self):
        records = [{"total": 8 if index % 2 else 11} for index in range(40)]

        result = evaluate_algorithm(records, {"family": "theoretical"}, min_train=30)

        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["samples"], 10)
        self.assertEqual(result["validation"], "chronological_walk_forward")
        self.assertEqual(len(result["accuracy_wilson_95"]), 2)

    def test_promising_parent_generates_bounded_mutations(self):
        parent = {
            "id": "parent-id",
            "name": "recency",
            "generation": 2,
            "definition": {
                "family": "recency_weighted",
                "alpha": 1.0,
                "decay": 0.95,
            },
        }

        candidates = generate_candidates([parent], max_candidates=20)
        mutations = [candidate for candidate in candidates if candidate["parents"]]

        self.assertTrue(mutations)
        self.assertLessEqual(len(candidates), 20)
        self.assertTrue(all(candidate["parents"] == ["parent-id"] for candidate in mutations))

    def test_promising_algorithms_can_be_combined(self):
        parents = [
            {
                "id": "first",
                "name": "empirical-a",
                "generation": 1,
                "definition": {"family": "empirical", "alpha": 0.5},
            },
            {
                "id": "second",
                "name": "empirical-b",
                "generation": 1,
                "definition": {"family": "recency_weighted", "alpha": 1.0, "decay": 0.9},
            },
        ]

        candidates = generate_candidates(parents, max_candidates=20)

        self.assertTrue(
            any(
                candidate["definition"]["family"] == "weighted_ensemble"
                and candidate["parents"] == ["first", "second"]
                for candidate in candidates
            )
        )

    def test_fingerprint_changes_with_record_order(self):
        records = [{"round_no": 1, "total": 8}, {"round_no": 2, "total": 9}]

        self.assertNotEqual(
            dataset_fingerprint(records),
            dataset_fingerprint(list(reversed(records))),
        )

    def test_verifier_does_not_claim_discovery(self):
        comparison = verify_against_theoretical(
            {"status": "ok", "log_loss": 1.0, "brier_score": 0.1},
            {"status": "ok", "log_loss": 1.2, "brier_score": 0.2},
        )

        self.assertEqual(comparison["status"], "PROMISING")
        self.assertFalse(comparison["verified"])

    def test_candidate_must_improve_all_baselines(self):
        comparison = verify_against_baselines(
            {"status": "ok", "log_loss": 1.0, "brier_score": 0.1},
            {
                "theoretical": {"status": "ok", "log_loss": 1.2, "brier_score": 0.2},
                "uniform": {"status": "ok", "log_loss": 0.9, "brier_score": 0.09},
            },
        )

        self.assertEqual(comparison["status"], "NOT_IMPROVED")
        self.assertFalse(comparison["verified"])

    def test_novel_definitions_are_validated_and_discoverable(self):
        definition = {"family": "window_empirical", "alpha": 1.0, "window": 30}
        self.assertTrue(validate_algorithm_definition(definition)["valid"])
        candidates = generate_candidates(max_candidates=20)
        self.assertTrue(
            any(
                candidate["definition"].get("family") == "window_empirical"
                for candidate in candidates
            )
        )
        self.assertTrue(
            any(
                candidate["definition"].get("family") == "window_transition"
                for candidate in candidates
            )
        )
        self.assertFalse(
            validate_algorithm_definition(
                {"family": "window_empirical", "window": 0}
            )["valid"]
        )

    def test_failure_drift_independent_and_multiple_testing_helpers(self):
        records = [{"round_no": index, "total": 8 if index < 40 else 11} for index in range(80)]
        analysis = analyze_prediction_failures(
            records,
            {"family": "theoretical"},
            min_train=30,
        )
        drift = detect_distribution_drift(records)
        independent = independent_verification(
            records,
            {"family": "theoretical"},
            {},
            min_train=30,
        )
        corrected = benjamini_hochberg([0.01, 0.04, 0.2])

        self.assertEqual(analysis["status"], "ok")
        self.assertIn(drift["status"], {"CHANGE_DETECTED", "NO_SIGNIFICANT_CHANGE"})
        self.assertIn("holdout_used", independent)
        self.assertEqual(len(corrected["adjusted"]), 3)


if __name__ == "__main__":
    unittest.main()
