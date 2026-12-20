import json
import logging
import os
import time

from config import INTERVAL_SECONDS, KNOWLEDGE_FILE, REPORT_FILE
from collector import fetch_records
from validator import validate_records
from research_lab import run_research
from hypothesis_engine import propose_hypotheses
from experiment_lab import evaluate_baselines
from gemini_ai import research_with_gemini
from knowledge_base import save_knowledge

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def write_json(path, data):
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    temp = path + ".tmp"
    with open(temp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(temp, path)


def run_once():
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
    save_knowledge(KNOWLEDGE_FILE, research, hypotheses, evaluation, gemini_report)
    write_json(REPORT_FILE, report)
    logging.info("Research cycle complete: received=%d valid=%d rejected=%d", len(raw), len(records), rejected)
    logging.info("Distinct ordered triples observed: %d", research["ordered_triple_count_seen"])
    logging.info("Gemini report: %s", gemini_report[:1000].replace("\n", " "))


if __name__ == "__main__":
    logging.info("DICE AI RESEARCH SCIENTIST STARTED")
    while True:
        try:
            run_once()
        except Exception:
            logging.exception("Research cycle failed")
        time.sleep(INTERVAL_SECONDS)
