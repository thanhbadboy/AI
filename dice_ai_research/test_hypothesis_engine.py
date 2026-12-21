import unittest

from hypothesis_engine import _binomial_exact_two_sided, _regularized_gamma_q, propose_hypotheses
from research_lab import run_research


class HypothesisEngineTests(unittest.TestCase):
    def test_chi_square_survival_matches_reference_value(self):
        self.assertAlmostEqual(_regularized_gamma_q(0.5, 3.841459 / 2), 0.05, places=5)

    def test_exact_binomial_test_is_two_sided_and_bounded(self):
        p_value = _binomial_exact_two_sided(0, 36, 1 / 36)
        self.assertGreater(p_value, 0)
        self.assertLessEqual(p_value, 1)
        self.assertEqual(_binomial_exact_two_sided(0, 0, 1 / 36), None)

    def test_hypotheses_include_distribution_and_storm_tests(self):
        records = []
        dice_rows = [(1, 1, 1)] * 4 + [(1, 2, 3)] * 96
        for index, dice in enumerate(dice_rows):
            total = sum(dice)
            records.append({
                "round_no": index + 1,
                "dice": dice,
                "total": total,
                "outcome": "TAI" if total >= 11 else "XIU",
            })

        hypotheses = propose_hypotheses(run_research(records))
        by_name = {item["name"]: item for item in hypotheses}

        self.assertEqual(by_name["Phân phối tổng"]["test"], "chi_square_goodness_of_fit")
        self.assertEqual(by_name["Phân phối mặt xúc xắc"]["test"], "chi_square_goodness_of_fit")
        self.assertEqual(by_name["Tỷ lệ Bão (ba mặt giống nhau)"]["test"], "exact_binomial_two_sided")
        self.assertIn("p_value", by_name["Tỷ lệ Bão (ba mặt giống nhau)"]["results"])


if __name__ == "__main__":
    unittest.main()
