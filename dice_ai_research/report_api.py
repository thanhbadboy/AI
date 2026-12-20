import json
import logging
import sqlite3
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import parse_qs, urlsplit


def make_report_handler(report_path, research_store=None):
    class ReportHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            self._dispatch(include_body=True)

        def do_HEAD(self):
            self._dispatch(include_body=False)

        def _dispatch(self, include_body):
            request = urlsplit(self.path)
            route = request.path
            if route == "/health":
                self._send_json(200, {"status": "ok"}, include_body)
                return
            if route == "/":
                self._send_json(
                    200,
                    {
                        "name": "Dice AI Research API",
                        "status": "online",
                        "endpoints": ["/report", "/health", "/api/algorithms",
                                      "/api/experiments", "/api/knowledge",
                                      "/api/scientist/status", "/api/predictions",
                                      "/api/experiment-queue"],
                    },
                    include_body,
                )
                return
            if route == "/report":
                self._serve_report(include_body)
                return
            if route in {
                "/api/algorithms",
                "/api/experiments",
                "/api/knowledge",
                "/api/scientist/status",
                "/api/predictions",
                "/api/experiment-queue",
            }:
                self._serve_research_data(route, request.query, include_body)
                return
            self._send_json(404, {"error": "not_found"}, include_body)

        def _serve_report(self, include_body):
            try:
                report = Path(report_path).read_bytes()
            except FileNotFoundError:
                self._send_json(503, {"error": "report_not_ready"}, include_body)
                return
            except OSError:
                logging.exception("Could not read the latest report")
                self._send_json(500, {"error": "report_unavailable"}, include_body)
                return

            try:
                json.loads(report)
            except (json.JSONDecodeError, UnicodeDecodeError):
                logging.exception("The latest report is not valid JSON")
                self._send_json(500, {"error": "report_invalid_json"}, include_body)
                return
            self._send_bytes(200, report, include_body)

        def _serve_research_data(self, route, query, include_body):
            if research_store is None:
                self._send_json(503, {"error": "research_store_not_ready"}, include_body)
                return

            parameters = parse_qs(query)
            if route == "/api/scientist/status":
                try:
                    payload = {
                        "status": "ONLINE",
                        "research_mode": "AUTONOMOUS",
                        "algorithm_scope": "SAFE_DECLARATIVE",
                        "cycle_count": research_store.get_state("cycle_count", 0),
                        "next_research_topic": research_store.get_state(
                            "next_research_topic"
                        ),
                    }
                except (OSError, sqlite3.Error):
                    logging.exception("Could not read scientist state")
                    self._send_json(
                        500,
                        {"error": "research_state_unavailable"},
                        include_body,
                    )
                    return
                self._send_json(200, payload, include_body)
                return

            try:
                limit = int(parameters.get("limit", ["50"])[0])
            except ValueError:
                self._send_json(400, {"error": "invalid_limit"}, include_body)
                return
            if not 1 <= limit <= 1000:
                self._send_json(400, {"error": "invalid_limit"}, include_body)
                return

            try:
                if route == "/api/algorithms":
                    status = parameters.get("status", [None])[0]
                    payload = research_store.list_algorithms(limit=limit, status=status)
                elif route == "/api/experiments":
                    payload = research_store.list_experiments(limit=limit)
                elif route == "/api/predictions":
                    pending_only = parameters.get("pending", ["false"])[0].lower() == "true"
                    payload = research_store.list_predictions(
                        limit=limit,
                        pending_only=pending_only,
                    )
                elif route == "/api/experiment-queue":
                    payload = research_store.list_experiment_queue(limit=limit)
                else:
                    payload = research_store.list_recent_events(limit=limit)
            except (OSError, sqlite3.Error):
                logging.exception("Could not read research history")
                self._send_json(500, {"error": "research_history_unavailable"}, include_body)
                return
            self._send_json(200, payload, include_body)

        def _send_json(self, status, payload, include_body=True):
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self._send_bytes(status, body, include_body)

        def _send_bytes(self, status, body, include_body):
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            if include_body:
                self.wfile.write(body)

        def log_message(self, format_string, *args):
            logging.info("HTTP %s - %s", self.address_string(), format_string % args)

    return ReportHandler
