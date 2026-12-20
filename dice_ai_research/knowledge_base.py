import json
import os
from datetime import datetime, timezone
from config import MAX_HISTORY


def save_knowledge(path, research, hypotheses, evaluation, gemini_report):
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    try:
        with open(path, "r", encoding="utf-8") as f:
            knowledge = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        knowledge = {"history": []}
    knowledge.setdefault("history", []).append({
        "time_utc": datetime.now(timezone.utc).isoformat(),
        "research": research,
        "hypotheses": hypotheses,
        "evaluation": evaluation,
        "gemini_report": gemini_report,
    })
    knowledge["history"] = knowledge["history"][-MAX_HISTORY:]
    os.makedirs(folder or ".", exist_ok=True)
    temp = path + ".tmp"
    with open(temp, "w", encoding="utf-8") as f:
        json.dump(knowledge, f, ensure_ascii=False, indent=2)
    os.replace(temp, path)
