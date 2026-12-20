import json
import logging
import os
import tempfile
import threading
import time
from http.server import ThreadingHTTPServer

from config import INTERVAL_SECONDS, KNOWLEDGE_FILE, REPORT_FILE
from collector import fetch_records
from validator import validate_records
from research_lab import run_research
from hypothesis_engine import propose_hypotheses
from experiment_lab import evaluate_baselines
from gemini_ai import research_with_gemini
from knowledge_base import save_knowledge
from report_api import make_report_handler

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

_output_paths = None


def _ensure_writable(path):
    folder = os.path.dirname(path) or "."
    os.makedirs(folder, exist_ok=True)
    with tempfile.TemporaryFile(dir=folder):
        pass


def _resolve_output_path(path, fallback):
    try:
        _ensure_writable(path)
    except OSError as error:
        if os.path.abspath(path) == os.path.abspath(fallback):
            raise
        _ensure_writable(fallback)
        logging.warning(
            "Cannot write to %s: %s. Using %s instead; fallback storage may be "
            "lost on redeploy. Mount a Persistent Disk to retain data.",
            path,
            error,
            fallback,
        )
        return fallback
    return path


def _get_output_paths():
    global _output_paths
    if _output_paths is None:
        _output_paths = (
            _resolve_output_path(KNOWLEDGE_FILE, "data/knowledge.json"),
            _resolve_output_path(REPORT_FILE, "data/latest_report.json"),
        )
    return _output_paths


def write_json(path, data):
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    temp = path + ".tmp"
    with open(temp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(temp, path)


def run_once():
    knowledge_file, report_file = _get_output_paths()
    logging.info("Fetching API records...")
    raw = fetch_records()
    records, rejected = validate_records(raw)
    if not records:
        raise ValueError("API trả về 0 bản ghi hợp lệ; kiểm tra schema và Logs.")
    research = run_research(records)
    hypotheses = propose_hypotheses(research)
    evaluation = evaluate_baselines(records)
    gemini_report = research_with_gemini(research, hypotheses, evaluation)
    report = {
        "research": research,
        "hypotheses": hypotheses,
        "evaluation": evaluation,
        "gemini_report": gemini_report,
        "received_records": len(raw),
        "valid_records": len(records),
        "rejected_records": rejected,
    }
    save_knowledge(knowledge_file, research, hypotheses, evaluation, gemini_report)
    write_json(report_file, report)
    logging.info("Research cycle complete: received=%d valid=%d rejected=%d", len(raw), len(records), rejected)
    logging.info("Distinct ordered triples observed: %d", research["ordered_triple_count_seen"])
    logging.info("Gemini report: %s", gemini_report[:1000].replace("\n", " "))


def run_research_loop():
    logging.info("DICE AI RESEARCH SCIENTIST STARTED")
    while True:
        try:
            run_once()
        except Exception:
            logging.exception("Research cycle failed")
        time.sleep(INTERVAL_SECONDS)


def run_server():
    _, report_file = _get_output_paths()
    port = int(os.getenv("PORT", "10000"))
    server = ThreadingHTTPServer(
        ("0.0.0.0", port),
        make_report_handler(report_file),
    )
    logging.info("Report API listening on port %d", port)
    threading.Thread(target=run_research_loop, name="research-loop", daemon=True).start()
    server.serve_forever()


if __name__ == "__main__":
    run_server()
