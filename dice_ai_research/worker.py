import json
import logging
import os
import tempfile
import threading
import time
from http.server import ThreadingHTTPServer

from config import (
    ALGORITHM_MIN_TRAIN,
    DATABASE_PATH,
    INTERVAL_SECONDS,
    KNOWLEDGE_FILE,
    MAX_EXPERIMENTS_PER_CYCLE,
    REPORT_FILE,
)
from collector import fetch_records
from validator import validate_records
from research_lab import run_research
from hypothesis_engine import propose_hypotheses
from experiment_lab import evaluate_baselines
from algorithm_pipeline import run_algorithm_experiments
from gemini_ai import (
    propose_algorithms_with_gemini,
    research_with_gemini,
)
from knowledge_base import save_knowledge
from report_api import make_report_handler
from research_store import ResearchStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

_output_paths = None
research_store = ResearchStore(DATABASE_PATH)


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
    logging.info("Stage 1/10: collecting and validating data")
    logging.info("Fetching API records...")
    raw = fetch_records()
    records, rejected = validate_records(raw)
    if not records:
        raise ValueError("API trả về 0 bản ghi hợp lệ; kiểm tra schema và Logs.")

    logging.info("Stage 2/10: analyzing data and generating hypotheses")
    research = run_research(records)
    hypotheses = propose_hypotheses(research)
    evaluation = evaluate_baselines(records)

    logging.info("Stage 3-5/10: generating, combining, and testing algorithms")
    gemini_proposals = propose_algorithms_with_gemini(
        research,
        hypotheses,
        evaluation,
    )
    algorithm_experiments = run_algorithm_experiments(
        records,
        research_store,
        max_experiments=MAX_EXPERIMENTS_PER_CYCLE,
        min_train=ALGORITHM_MIN_TRAIN,
        gemini_proposals=gemini_proposals,
    )
    logging.info(
        "Stage 6-8/10: critical review, verification, and improvement proposals"
    )
    cycle_count = research_store.get_state("cycle_count", 0) + 1
    best_candidate = algorithm_experiments["best_candidate"]
    if algorithm_experiments["verification"]["status"] == "PROMISING" and best_candidate:
        next_topic = (
            f"Independently replicate candidate {best_candidate['name']} "
            "on a later dataset window."
        )
    else:
        next_topic = hypotheses[(cycle_count - 1) % len(hypotheses)]["question"]
    research_store.save_state("cycle_count", cycle_count)
    research_store.save_state("next_research_topic", next_topic)
    review_context = {
        "outcome_baseline": evaluation,
        "algorithm_experiments": algorithm_experiments,
        "next_research_topic": next_topic,
    }
    gemini_report = research_with_gemini(research, hypotheses, review_context)

    report = {
        "research": research,
        "hypotheses": hypotheses,
        "evaluation": evaluation,
        "algorithm_evolution": algorithm_experiments,
        "next_research_topic": next_topic,
        "gemini_report": gemini_report,
        "received_records": len(raw),
        "valid_records": len(records),
        "rejected_records": rejected,
    }
    research_store.save_event(
        "ALGORITHM_EXPERIMENTS",
        "Algorithm generation and evaluation completed",
        {
            "dataset_fingerprint": algorithm_experiments["dataset_fingerprint"],
            "candidates_generated": algorithm_experiments["candidates_generated"],
            "best_candidate": algorithm_experiments["best_candidate"],
            "verification": algorithm_experiments["verification"],
        },
    )
    research_store.save_event(
        "RESEARCH_CYCLE",
        "Research cycle completed",
        {
            "cycle_count": cycle_count,
            "sample_size": research["sample_size"],
            "hypotheses": hypotheses,
            "next_research_topic": next_topic,
        },
    )
    save_knowledge(knowledge_file, research, hypotheses, evaluation, gemini_report)
    write_json(report_file, report)
    logging.info(
        "Stage 9-10/10: knowledge saved; next research topic: %s",
        next_topic,
    )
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
    research_store.initialize()
    _, report_file = _get_output_paths()
    port = int(os.getenv("PORT", "10000"))
    server = ThreadingHTTPServer(
        ("0.0.0.0", port),
        make_report_handler(report_file, research_store),
    )
    logging.info("Report API listening on port %d", port)
    threading.Thread(target=run_research_loop, name="research-loop", daemon=True).start()
    server.serve_forever()


if __name__ == "__main__":
    run_server()
