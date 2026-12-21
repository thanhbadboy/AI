import json
import unittest

from research_lab import analyze_sequence_history


class SequenceAnalysisTests(unittest.TestCase):
    def test_analysis_returns_json_ready_total_face_and_ordered_triple_predictions(self):
        records = [
            {
                "session": "s1",
                "round_no": index,
                "dice": dice,
                "total": sum(dice),
                "outcome": "TAI" if sum(dice) >= 11 else "XIU",
            }
            for index, dice in enumerate(
                [
                    (1, 2, 3),
                    (2, 2, 4),
                    (1, 2, 3),
                    (4, 5, 6),
                    (1, 2, 3),
                    (3, 3, 4),
                ],
                start=1,
            )
        ]

        result = analyze_sequence_history(records)
        json.dumps(result, ensure_ascii=False)

        self.assertEqual(result["sample_size"], 6)
        self.assertEqual(result["latest_observation"]["dice_by_position"], [3, 3, 4])
        total_probabilities = result["next_total_given_latest_total"]["probabilities"]
        self.assertAlmostEqual(sum(total_probabilities.values()), 1.0)
        self.assertEqual(len(result["dice_positions"]), 3)
        for position in result["dice_positions"]:
            self.assertAlmostEqual(
                sum(position["next_face_given_latest_face"]["probabilities"].values()),
                1.0,
            )
        triple_analysis = result["next_ordered_triple_given_latest_triple"]
        self.assertEqual(triple_analysis["observations"], 0)
        self.assertEqual(len(triple_analysis["distribution"]), 216)
        self.assertAlmostEqual(
            sum(item["probability"] for item in triple_analysis["distribution"]),
            1.0,
        )
        self.assertEqual(len(triple_analysis["top_candidates"]), 10)
        self.assertEqual(result["latest_observation"]["next_round"], 7)
        self.assertFalse(result["interpretation"]["prediction_is_guaranteed"])

    def test_conditional_patterns_use_only_prior_observations(self):
        records = []
        for round_no, dice in enumerate(
            [(2, 3, 4), (5, 1, 1), (2, 3, 4), (6, 6, 6), (2, 3, 4)],
            start=1,
        ):
            total = sum(dice)
            records.append({
                "round_no": round_no,
                "dice": dice,
                "total": total,
                "outcome": "TAI" if total >= 11 else "XIU",
            })

        result = analyze_sequence_history(records)

        self.assertEqual(
            result["next_ordered_triple_given_latest_triple"]["observations"],
            2,
        )
        self.assertEqual(
            result["next_ordered_triple_given_latest_triple"]["condition"][
                "previous_dice_by_position"
            ],
            [2, 3, 4],
        )

    def test_empty_history_returns_explicit_status(self):
        self.assertEqual(
            analyze_sequence_history([]),
            {
                "status": "INSUFFICIENT_DATA",
                "sample_size": 0,
                "reason": "No validated dice observations are available.",
            },
        )


if __name__ == "__main__":
    unittest.main()
