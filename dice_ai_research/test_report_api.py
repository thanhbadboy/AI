import json
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from report_api import make_report_handler
from research_store import ResearchStore


class ReportApiTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.report_path = Path(self.temp_dir.name) / "latest_report.json"
        self.store = ResearchStore(str(Path(self.temp_dir.name) / "research.db"))
        self.store.initialize()
        self.server = ThreadingHTTPServer(
            ("127.0.0.1", 0),
            make_report_handler(str(self.report_path), self.store),
        )
        self.server_thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.server_thread.start()
        self.base_url = f"http://127.0.0.1:{self.server.server_port}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.server_thread.join()
        self.temp_dir.cleanup()

    def request(self, path, method="GET"):
        try:
            response = urlopen(Request(self.base_url + path, method=method))
        except HTTPError as error:
            response = error
        with response:
            return response.status, response.headers, response.read()

    def test_report_returns_only_algorithm_research_json(self):
        report = {
            "research": {"summary": "findings"},
            "hypotheses": [{"name": "example"}],
            "evaluation": {"baseline": 0.5},
            "ai_report": "full report",
            "received_records": 10,
            "valid_records": 9,
            "rejected_records": 1,
            "collection": {"fetched_at": "2026-12-21T16:00:00+00:00"},
            "algorithm_evolution": {
                "dataset_fingerprint": "dataset-hash",
                "results": [{"name": "candidate", "metrics": {"log_loss": 1.2}}],
                "experiment_queue": [{"id": "queue-entry"}],
                "best_candidate": {"name": "candidate"},
            },
            "ai_research": {
                "status": "ok",
                "learning_feedback_used": 3,
                "algorithm_proposals": [{"name": "new-formula"}],
                "findings": [{"finding": "not part of endpoint output"}],
            },
        }
        self.report_path.write_text(json.dumps(report), encoding="utf-8")

        status, headers, body = self.request("/report")
        payload = json.loads(body)

        self.assertEqual(status, 200)
        self.assertEqual(headers.get_content_type(), "application/json")
        self.assertEqual(
            set(payload),
            {"report_type", "generated_at", "dataset", "algorithm_research"},
        )
        self.assertEqual(payload["report_type"], "algorithm_research")
        self.assertEqual(payload["dataset"]["fingerprint"], "dataset-hash")
        self.assertEqual(payload["dataset"]["valid_records"], 9)
        self.assertEqual(
            payload["algorithm_research"]["ai_proposals"],
            [{"name": "new-formula"}],
        )
        self.assertEqual(payload["algorithm_research"]["learning_feedback_used"], 3)
        self.assertNotIn("research", payload)
        self.assertNotIn("findings", payload["algorithm_research"])

    def test_algorithm_research_summary_omits_large_details(self):
        report = {
            "report_type": "algorithm_research",
            "generated_at": "2026-12-21T16:00:00+00:00",
            "dataset": {"fingerprint": "dataset-hash", "valid_records": 10},
            "algorithm_research": {
                "findings": [{"finding": "internal only"}],
                "experiment_queue": [{"id": "large"}],
                "results": [{
                    "metrics": {
                        "log_loss": 0.5,
                        "log_loss_samples": [0.4, 0.6],
                        "window_log_losses": [0.5],
                    },
                }],
                "baselines": {
                    "theoretical": {"log_loss_samples": [0.5]},
                },
                "best_candidate": {"name": "candidate"},
            },
        }
        self.report_path.write_text(json.dumps(report), encoding="utf-8")

        status, _, body = self.request("/report?summary=true")

        summary = json.loads(body)
        self.assertEqual(status, 200)
        self.assertEqual(
            set(summary),
            {"report_type", "generated_at", "dataset", "algorithm_research"},
        )
        algorithm_research = summary["algorithm_research"]
        self.assertNotIn("findings", algorithm_research)
        self.assertNotIn("experiment_queue", algorithm_research)
        self.assertNotIn(
            "log_loss_samples",
            algorithm_research["results"][0]["metrics"],
        )
        self.assertNotIn(
            "window_log_losses",
            algorithm_research["results"][0]["metrics"],
        )
        self.assertNotIn(
            "log_loss_samples",
            algorithm_research["baselines"]["theoretical"],
        )
        self.assertIn("best_candidate", algorithm_research)

    def test_report_is_unavailable_until_first_cycle_completes(self):
        status, _, body = self.request("/report")

        self.assertEqual(status, 503)
        self.assertEqual(json.loads(body), {"error": "report_not_ready"})

    def test_report_rejects_json_without_algorithm_results(self):
        self.report_path.write_text(json.dumps({"research": {"summary": "not enough"}}))

        status, _, body = self.request("/report")

        self.assertEqual(status, 500)
        self.assertEqual(
            json.loads(body),
            {"error": "algorithm_research_unavailable"},
        )

    def test_health_endpoint_and_unknown_route(self):
        health_status, _, health_body = self.request("/health")
        root_status, _, root_body = self.request("/")
        missing_status, _, missing_body = self.request("/unknown")

        self.assertEqual(health_status, 200)
        self.assertEqual(json.loads(health_body), {"status": "ok"})
        self.assertEqual(root_status, 200)
        self.assertEqual(json.loads(root_body)["status"], "online")
        self.assertEqual(missing_status, 404)
        self.assertEqual(json.loads(missing_body), {"error": "not_found"})

    def test_head_root_is_supported_for_service_probes(self):
        status, headers, body = self.request("/", method="HEAD")

        self.assertEqual(status, 200)
        self.assertEqual(headers.get_content_type(), "application/json")
        self.assertEqual(body, b"")

    def test_research_endpoints_return_saved_data(self):
        algorithm_id = self.store.register_algorithm(
            "empirical",
            {"family": "empirical", "alpha": 1.0},
            status="PROMISING",
        )
        self.store.save_experiment(
            algorithm_id,
            "dataset-hash",
            {"accuracy": 0.4},
            "PROMISING",
        )
        self.store.save_event("RESEARCH", "cycle", {"sample_size": 40})
        self.store.save_state("cycle_count", 1)

        algorithms_status, _, algorithms_body = self.request("/api/algorithms?status=PROMISING")
        experiments_status, _, experiments_body = self.request("/api/experiments")
        knowledge_status, _, knowledge_body = self.request("/api/knowledge")
        scientist_status, _, scientist_body = self.request("/api/scientist/status")

        self.assertEqual(algorithms_status, 200)
        self.assertEqual(json.loads(algorithms_body)[0]["id"], algorithm_id)
        self.assertEqual(experiments_status, 200)
        self.assertEqual(json.loads(experiments_body)[0]["metrics"]["accuracy"], 0.4)
        self.assertEqual(knowledge_status, 200)
        self.assertEqual(json.loads(knowledge_body)[0]["payload"]["sample_size"], 40)
        self.assertEqual(scientist_status, 200)
        self.assertEqual(json.loads(scientist_body)["cycle_count"], 1)


if __name__ == "__main__":
    unittest.main()
