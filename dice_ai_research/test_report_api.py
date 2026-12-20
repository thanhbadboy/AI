import json
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen

from report_api import make_report_handler


class ReportApiTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.report_path = Path(self.temp_dir.name) / "latest_report.json"
        self.server = ThreadingHTTPServer(
            ("127.0.0.1", 0),
            make_report_handler(str(self.report_path)),
        )
        self.server_thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.server_thread.start()
        self.base_url = f"http://127.0.0.1:{self.server.server_port}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.server_thread.join()
        self.temp_dir.cleanup()

    def request(self, path):
        try:
            response = urlopen(self.base_url + path)
        except HTTPError as error:
            response = error
        with response:
            return response.status, response.headers, response.read()

    def test_report_returns_full_latest_json(self):
        report = {
            "research": {"summary": "findings"},
            "hypotheses": [{"name": "example"}],
            "evaluation": {"baseline": 0.5},
            "gemini_report": "full report",
            "received_records": 10,
            "valid_records": 9,
            "rejected_records": 1,
        }
        self.report_path.write_text(json.dumps(report), encoding="utf-8")

        status, headers, body = self.request("/report")

        self.assertEqual(status, 200)
        self.assertEqual(headers.get_content_type(), "application/json")
        self.assertEqual(json.loads(body), report)

    def test_report_is_unavailable_until_first_cycle_completes(self):
        status, _, body = self.request("/report")

        self.assertEqual(status, 503)
        self.assertEqual(json.loads(body), {"error": "report_not_ready"})

    def test_health_endpoint_and_unknown_route(self):
        health_status, _, health_body = self.request("/health")
        missing_status, _, missing_body = self.request("/unknown")

        self.assertEqual(health_status, 200)
        self.assertEqual(json.loads(health_body), {"status": "ok"})
        self.assertEqual(missing_status, 404)
        self.assertEqual(json.loads(missing_body), {"error": "not_found"})


if __name__ == "__main__":
    unittest.main()
