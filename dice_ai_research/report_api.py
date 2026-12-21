import json
import logging
import sqlite3
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import parse_qs, urlsplit


_ALGORITHM_RESULT_FIELDS = {
    "dataset_fingerprint",
    "candidates_generated",
    "evaluated",
    "results",
    "online_predictions",
    "online_verification",
    "independent_verification_lab",
    "failure_analysis",
    "data_drift",
    "confidence_assessment",
    "skeptical_review",
    "multiple_testing",
    "experiment_queue",
    "best_candidate",
    "verification",
    "baselines",
    "warning",
}


def _algorithm_only_report(report_payload):
    if report_payload.get("report_type") == "algorithm_research":
        source = report_payload.get("algorithm_research")
        dataset = report_payload.get("dataset")
        if not isinstance(source, dict) or not isinstance(dataset, dict):
            raise ValueError("algorithm research section is missing")
        generated_at = report_payload.get("generated_at")
        dataset = {
            key: dataset[key]
            for key in ("fingerprint", "valid_records")
            if key in dataset
        }
    else:
        source = report_payload.get("algorithm_evolution")
        if not isinstance(source, dict):
            raise ValueError("algorithm evolution results are missing")
        ai_research = report_payload.get("ai_research")
        ai_research = ai_research if isinstance(ai_research, dict) else {}
        collection = report_payload.get("collection")
        collection = collection if isinstance(collection, dict) else {}
        dataset = {
            "fingerprint": source.get("dataset_fingerprint"),
            "valid_records": report_payload.get("valid_records"),
        }
        source = {
            **source,
            "ai_proposals": ai_research.get("algorithm_proposals", []),
            "ai_status": ai_research.get("status", "unknown"),
            "learning_feedback_used": ai_research.get("learning_feedback_used", 0),
            "limitations": ai_research.get("limitations", []),
        }
        generated_at = collection.get("fetched_at")
    algorithm_research = {
        key: value
        for key, value in source.items()
        if key in _ALGORITHM_RESULT_FIELDS
    }
    for key in ("ai_proposals", "ai_status", "learning_feedback_used", "limitations"):
        if key in source:
            algorithm_research[key] = source[key]
    return {
        "report_type": "algorithm_research",
        "generated_at": generated_at,
        "dataset": dataset,
        "algorithm_research": algorithm_research,
    }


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
                summary = parse_qs(request.query).get("summary", ["false"])[0].lower() == "true"
                self._serve_report(include_body, summary=summary)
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

        def _serve_report(self, include_body, summary=False):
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
                report_payload = _algorithm_only_report(json.loads(report))
            except (json.JSONDecodeError, UnicodeDecodeError):
                logging.exception("The latest report is not valid JSON")
                self._send_json(500, {"error": "report_invalid_json"}, include_body)
                return
            except (AttributeError, TypeError, ValueError):
                logging.warning("The latest report has no algorithm research results")
                self._send_json(
                    500,
                    {"error": "algorithm_research_unavailable"},
                    include_body,
                )
                return
            if summary:
                algorithm_research = report_payload["algorithm_research"]
                algorithm_research.pop("experiment_queue", None)
                results = algorithm_research.get("results")
                for candidate in results if isinstance(results, list) else []:
                    if not isinstance(candidate, dict):
                        continue
                    metrics = candidate.get("metrics")
                    if isinstance(metrics, dict):
                        metrics.pop("log_loss_samples", None)
                        metrics.pop("window_log_losses", None)
                baselines = algorithm_research.get("baselines")
                if isinstance(baselines, dict):
                    for metrics in baselines.values():
                        if isinstance(metrics, dict):
                            metrics.pop("log_loss_samples", None)
                            metrics.pop("window_log_losses", None)
                report_payload["algorithm_research"] = algorithm_research
            report = json.dumps(report_payload, ensure_ascii=False).encode("utf-8")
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
