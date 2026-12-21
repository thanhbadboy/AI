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
    paired_log_loss_p_value,
    predict_total,
    skeptical_review,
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
        uniform_result = evaluate_algorithm(
            records,
            {"family": "uniform"},
            min_train=30,
        )
        self.assertEqual(uniform_result["accuracy"], 1 / 16)

    def test_paired_log_loss_significance_uses_observed_differences(self):
        self.assertEqual(paired_log_loss_p_value([0.5, 0.5, 0.5], [1.0, 1.0, 1.0]), 0.0)
        self.assertEqual(paired_log_loss_p_value([1.0, 1.0], [1.0]), None)
        p_value = paired_log_loss_p_value([0.8, 1.1, 0.9], [1.0, 1.0, 1.0])
        self.assertGreater(p_value, 0)
        self.assertLess(p_value, 1)

    def test_skeptical_review_can_pass_initial_review_but_requires_replication(self):
        review = skeptical_review(
            {"status": "ok", "log_loss": 1.0, "brier_score": 0.1},
            {"baseline": {"status": "ok", "log_loss": 1.2, "brier_score": 0.2}},
            multiple_testing={
                "method": "benjamini_hochberg",
                "alpha": 0.05,
                "adjusted": [0.01],
            },
            candidate_index=0,
        )

        self.assertEqual(review["status"], "PASSED_INITIAL_REVIEW")
        self.assertTrue(review["passed_initial_review"])
        self.assertFalse(review["can_claim_discovery"])
        self.assertTrue(review["independent_replication_required"])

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

    def test_ai_python_formula_supports_new_expressions_without_running_code(self):
        definition = {
            "family": "python_formula",
            "expression": "max(1e-9, historical * exp(beta * (recent - historical)))",
            "parameters": {"beta": 20.0},
        }
        history_a = [{"total": 3, "dice": (1, 1, 1)}] * 10
        history_b = [{"total": 18, "dice": (6, 6, 6)}] * 10

        self.assertTrue(validate_algorithm_definition(definition)["valid"])
        prediction_a = predict_total(history_a, definition)
        prediction_b = predict_total(history_b, definition)
        self.assertAlmostEqual(sum(prediction_a), 1.0)
        self.assertAlmostEqual(sum(prediction_b), 1.0)
        self.assertNotEqual(prediction_a, prediction_b)

        for expression in (
            "__import__('os').system('echo unsafe')",
            "total.__class__",
            "x for x in [1, 2]",
        ):
            result = validate_algorithm_definition({
                "family": "python_formula",
                "expression": expression,
            })
            self.assertFalse(result["valid"], expression)

    def test_formula_can_explore_double_and_position_transition_features(self):
        definition = {
            "family": "python_formula",
            "expression": (
                "max(1e-9, theoretical * exp(beta * ("
                "count_total(total, 30) / 10 + face_frequency(1, 1, 30) "
                "+ double_frequency(30) + triple_frequency(30) "
                "+ double_total_frequency(total, 30) "
                "+ triple_total_frequency(total, 30) "
                "+ transition_frequency(8, total, 30) "
                "+ face_transition_frequency(1, 1, 2, 30) "
                "+ streak_length(total) / 10 + outcome_streak_length(0) / 10)))"
            ),
            "parameters": {"beta": 0.1},
        }
        doubles = [{"total": 8, "dice": (1, 1, 6)}] * 10
        distinct_faces = [{"total": 8, "dice": (1, 2, 5)}] * 10

        self.assertTrue(validate_algorithm_definition(definition)["valid"])
        double_prediction = predict_total(doubles, definition)
        distinct_prediction = predict_total(distinct_faces, definition)

        self.assertAlmostEqual(sum(double_prediction), 1.0)
        self.assertNotEqual(double_prediction, distinct_prediction)

        self.assertFalse(validate_algorithm_definition({
            "family": "python_formula",
            "expression": "1 / 0",
        })["valid"])

    def test_formula_that_fails_on_observed_history_is_rejected_during_walk_forward(self):
        definition = {
            "family": "python_formula",
            "expression": (
                "theoretical * ((historical_count - 1) / (historical_count - 1))"
            ),
        }
        records = [
            {"total": 9 if index == 31 else 8}
            for index in range(40)
        ]

        self.assertTrue(validate_algorithm_definition(definition)["valid"])
        metrics = evaluate_algorithm(records, definition, min_train=30)

        self.assertEqual(metrics["status"], "invalid_formula")
        self.assertIn("division by zero", metrics["reason"])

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
