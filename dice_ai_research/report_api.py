import json
import logging
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlsplit


def make_report_handler(report_path):
    class ReportHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            route = urlsplit(self.path).path
            if route == "/health":
                self._send_json(200, {"status": "ok"})
                return
            if route != "/report":
                self._send_json(404, {"error": "not_found"})
                return

            try:
                report = Path(report_path).read_bytes()
            except FileNotFoundError:
                self._send_json(503, {"error": "report_not_ready"})
                return
            except OSError:
                logging.exception("Could not read the latest report")
                self._send_json(500, {"error": "report_unavailable"})
                return

            try:
                json.loads(report)
            except (json.JSONDecodeError, UnicodeDecodeError):
                logging.exception("The latest report is not valid JSON")
                self._send_json(500, {"error": "report_invalid_json"})
                return

            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(report)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(report)

        def _send_json(self, status, payload):
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format_string, *args):
            logging.info("HTTP %s - %s", self.address_string(), format_string % args)

    return ReportHandler
