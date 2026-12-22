import json
import unittest
from unittest.mock import Mock, patch

import model_ai


class ModelAiTests(unittest.TestCase):
    def setUp(self):
        self.config_patcher = patch.multiple(
            model_ai,
            MEOAI_API_KEY="test-secret",
            MEOAI_AUTH_MODE="bearer",
            MEOAI_BASE_URL="https://api.meoai.top/v1",
            MEOAI_MODEL="z-ai/glm-5.3-flash-jb",
            MEOAI_REQUEST_TIMEOUT=12,
        )
        self.config_patcher.start()
        self.addCleanup(self.config_patcher.stop)

    def test_analysis_parser_accepts_json_with_preamble_or_python_dict_literals(self):
        parsed_json = model_ai._parse_analysis_object(
            'Kết quả nghiên cứu:\n{"summary":"ok","findings":[]}'
        )
        parsed_literal = model_ai._parse_analysis_object(
            "Kết quả nghiên cứu:\n{'summary': 'ok', 'findings': []}"
        )

        self.assertEqual(parsed_json, {"summary": "ok", "findings": []})
        self.assertEqual(parsed_literal, {"summary": "ok", "findings": []})

    def test_analysis_parser_does_not_evaluate_python_code(self):
        with self.assertRaises((ValueError, json.JSONDecodeError)):
            model_ai._parse_analysis_object(
                "{'summary': __import__('os').system('false')}"
            )

    @patch("model_ai.requests.post")
    def test_messages_request_uses_configured_anthropic_compatible_api(self, post):
        response = Mock()
        response.ok = True
        response.json.return_value = {"content": [{"type": "text", "text": "analysis"}]}
        post.return_value = response

        text = model_ai._generate_text("prompt")

        self.assertEqual(text, "analysis")
        args, kwargs = post.call_args
        self.assertEqual(args[0], "https://api.meoai.top/v1/messages")
        self.assertEqual(kwargs["headers"]["Authorization"], "Bearer test-secret")
        self.assertEqual(kwargs["headers"]["anthropic-version"], "2023-06-01")
        self.assertEqual(kwargs["json"]["model"], "z-ai/glm-5.3-flash-jb")
        self.assertEqual(kwargs["timeout"], 12)

    @patch("model_ai._generate_text")
    def test_full_history_is_sent_and_only_ai_formulas_are_returned(self, generate):
        generate.return_value = json.dumps({
            "summary": "History analyzed.",
            "findings": [{"finding": "example", "sample_size": 2}],
            "hypotheses": [{"question": "test transitions"}],
            "scenarios": [],
            "algorithm_proposals": [
                {
                    "name": "window test",
                    "family": "window_empirical",
                    "definition": {"alpha": 1.0, "window": 20},
                    "hypothesis": "recent samples may matter",
                    "basis": "recency",
                },
                {
                    "name": "finding formula",
                    "family": "python_formula",
                    "definition": {
                        "expression": "max(1e-9, historical * exp(beta * (recent - historical)))",
                        "parameters": {"beta": 4.0},
                    },
                    "hypothesis": "recent results may shift the distribution",
                    "basis": "The last 20 results differ from the full-history estimate.",
                },
                {
                    "name": "arbitrary code",
                    "family": "python",
                    "definition": {"family": "python", "code": "import os"},
                },
            ],
            "limitations": [],
        })
        history = [
            {"session": "s1", "round_no": 1, "dice": [1, 2, 3], "total": 6},
            {"session": "s1", "round_no": 2, "dice": [4, 5, 6], "total": 15},
        ]
        feedback = [{
            "algorithm_name": "weak-window",
            "definition": {"family": "window_empirical", "window": 20},
            "metrics": {"log_loss": 2.4},
            "algorithm_status": "ELIMINATED",
        }]

        analysis = model_ai.analyze_full_history_with_model(
            history,
            {"sample_size": 2},
            {"latest_observation": {"dice_by_position": [4, 5, 6]}},
            {"baseline": "reference"},
            feedback,
        )

        self.assertEqual(analysis["status"], "ok")
        self.assertEqual(analysis["history_records_sent"], 2)
        self.assertEqual(analysis["learning_feedback_used"], 1)
        self.assertEqual(analysis["summary"], "History analyzed.")
        self.assertEqual(len(analysis["algorithm_proposals"]), 1)
        self.assertEqual(
            analysis["algorithm_proposals"][0]["definition"]["family"],
            "python_formula",
        )
        self.assertEqual(
            analysis["algorithm_proposals"][0]["definition"]["expression"],
            "max(1e-9, historical * exp(beta * (recent - historical)))",
        )
        self.assertIn("The last 20 results", analysis["algorithm_proposals"][0]["basis"])
        prompt = generate.call_args.args[0]
        self.assertIn('"round_no":1', prompt)
        self.assertIn('"dice":[4,5,6]', prompt)
        self.assertIn('"algorithm_name":"weak-window"', prompt)
        self.assertIn('"algorithm_status":"ELIMINATED"', prompt)
        self.assertIn("nhà nghiên cứu khoa học về dữ liệu Tài Xỉu", prompt)
        self.assertIn("bộ đôi/kép", prompt)
        self.assertIn("không phải danh sách chủ đề được phép duy nhất", prompt)
        self.assertIn("face_transition_frequency", prompt)

    @patch("model_ai._generate_text")
    def test_missing_research_instruction_file_disables_model_proposals(self, generate):
        missing_path = model_ai.RESEARCH_INSTRUCTIONS_PATH.with_name(
            "missing_ai_research_instructions.md"
        )
        with patch.object(model_ai, "RESEARCH_INSTRUCTIONS_PATH", missing_path):
            analysis = model_ai.analyze_full_history_with_model(
                [],
                {},
                {},
                {},
            )

        self.assertEqual(analysis["status"], "unavailable")
        self.assertEqual(analysis["algorithm_proposals"], [])
        self.assertIn("instruction file", analysis["limitations"][0])
        generate.assert_not_called()

    @patch("model_ai.requests.post")
    def test_provider_error_includes_response_body_without_exposing_secret(self, post):
        response = Mock()
        response.ok = False
        response.status_code = 402
        response.text = '{"error":{"message":"insufficient credits"}}'
        post.return_value = response

        with self.assertRaises(model_ai.ModelProviderError) as raised:
            model_ai._generate_text("prompt")

        self.assertIn("HTTP 402", str(raised.exception))
        self.assertIn("insufficient credits", str(raised.exception))
        self.assertNotIn("test-secret", str(raised.exception))


if __name__ == "__main__":
    unittest.main()
