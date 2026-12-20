import hashlib
import json
import logging
import math
import os
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone


class ResearchStore:
    def __init__(self, database_path, fallback_path="data/research_scientist.db"):
        self.database_path = database_path
        self.fallback_path = fallback_path
        self._resolved_path = None

    def _initialize_path(self, path):
        folder = os.path.dirname(path)
        if folder:
            os.makedirs(folder, exist_ok=True)

        connection = sqlite3.connect(path, timeout=30)
        try:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS research_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_type TEXT NOT NULL,
                    title TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS algorithms (
                    id TEXT PRIMARY KEY,
                    fingerprint TEXT NOT NULL UNIQUE,
                    name TEXT NOT NULL,
                    generation INTEGER NOT NULL,
                    parents_json TEXT NOT NULL,
                    definition_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS experiments (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    algorithm_id TEXT NOT NULL,
                    dataset_fingerprint TEXT NOT NULL,
                    metrics_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (algorithm_id) REFERENCES algorithms(id)
                );
                CREATE INDEX IF NOT EXISTS experiments_recent
                    ON experiments(created_at DESC);
                CREATE TABLE IF NOT EXISTS system_state (
                    key TEXT PRIMARY KEY,
                    value_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS prediction_ledger (
                    id TEXT PRIMARY KEY,
                    algorithm_id TEXT NOT NULL,
                    session TEXT,
                    round_no TEXT,
                    predicted_probabilities_json TEXT NOT NULL,
                    predicted_top_total INTEGER,
                    predicted_at TEXT NOT NULL,
                    outcome_total INTEGER,
                    scored_at TEXT,
                    locked INTEGER NOT NULL DEFAULT 1,
                    FOREIGN KEY (algorithm_id) REFERENCES algorithms(id),
                    UNIQUE(algorithm_id, session, round_no)
                );
                CREATE INDEX IF NOT EXISTS prediction_pending
                    ON prediction_ledger(outcome_total, round_no);
                CREATE TABLE IF NOT EXISTS experiment_queue (
                    id TEXT PRIMARY KEY,
                    algorithm_id TEXT,
                    definition_json TEXT NOT NULL,
                    priority REAL NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'QUEUED',
                    result_json TEXT,
                    fingerprint TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    started_at TEXT,
                    completed_at TEXT,
                    UNIQUE(fingerprint)
                );
                CREATE INDEX IF NOT EXISTS experiment_queue_status
                    ON experiment_queue(status, priority DESC, created_at);
                """
            )
            connection.commit()
        finally:
            connection.close()

    def initialize(self):
        if self._resolved_path is not None:
            return self._resolved_path

        candidates = [self.database_path]
        if os.path.abspath(self.fallback_path) != os.path.abspath(self.database_path):
            candidates.append(self.fallback_path)

        for index, path in enumerate(candidates):
            try:
                self._initialize_path(path)
            except (OSError, sqlite3.Error) as error:
                if index == len(candidates) - 1:
                    raise
                logging.warning(
                    "Cannot initialize research database at %s: %s. "
                    "Trying fallback path %s; fallback storage may be lost on redeploy.",
                    path,
                    error,
                    self.fallback_path,
                )
                continue
            self._resolved_path = path
            return path

        raise RuntimeError("Could not initialize a research database")

    @contextmanager
    def connection(self):
        path = self.initialize()
        connection = sqlite3.connect(path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    @staticmethod
    def _json(value):
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))

    @staticmethod
    def _now():
        return datetime.now(timezone.utc).isoformat()

    def save_event(self, event_type, title, payload):
        with self.connection() as connection:
            cursor = connection.execute(
                """
                INSERT INTO research_events (event_type, title, payload_json, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (event_type, title, self._json(payload), self._now()),
            )
            return cursor.lastrowid

    def register_algorithm(self, name, definition, parents=None, generation=1, status="PROPOSED"):
        definition_json = self._json(definition)
        fingerprint = hashlib.sha256(definition_json.encode("utf-8")).hexdigest()
        now = self._now()
        with self.connection() as connection:
            existing = connection.execute(
                "SELECT id FROM algorithms WHERE fingerprint = ?",
                (fingerprint,),
            ).fetchone()
            if existing:
                return existing["id"]

            algorithm_id = str(uuid.uuid4())
            connection.execute(
                """
                INSERT INTO algorithms
                    (id, fingerprint, name, generation, parents_json, definition_json,
                     status, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    algorithm_id,
                    fingerprint,
                    name,
                    generation,
                    self._json(parents or []),
                    definition_json,
                    status,
                    now,
                    now,
                ),
            )
            return algorithm_id

    def update_algorithm_status(self, algorithm_id, status):
        with self.connection() as connection:
            connection.execute(
                "UPDATE algorithms SET status = ?, updated_at = ? WHERE id = ?",
                (status, self._now(), algorithm_id),
            )

    def save_experiment(self, algorithm_id, dataset_fingerprint, metrics, status):
        with self.connection() as connection:
            cursor = connection.execute(
                """
                INSERT INTO experiments
                    (algorithm_id, dataset_fingerprint, metrics_json, status, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (algorithm_id, dataset_fingerprint, self._json(metrics), status, self._now()),
            )
            return cursor.lastrowid

    def get_experiment(self, algorithm_id, dataset_fingerprint):
        with self.connection() as connection:
            row = connection.execute(
                """
                SELECT metrics_json, status
                FROM experiments
                WHERE algorithm_id = ? AND dataset_fingerprint = ?
                ORDER BY id DESC
                LIMIT 1
                """,
                (algorithm_id, dataset_fingerprint),
            ).fetchone()
        if not row:
            return None
        return {
            "metrics": json.loads(row["metrics_json"]),
            "status": row["status"],
        }

    def save_state(self, key, value):
        with self.connection() as connection:
            connection.execute(
                """
                INSERT INTO system_state (key, value_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value_json = excluded.value_json,
                    updated_at = excluded.updated_at
                """,
                (key, self._json(value), self._now()),
            )

    def get_state(self, key, default=None):
        with self.connection() as connection:
            row = connection.execute(
                "SELECT value_json FROM system_state WHERE key = ?",
                (key,),
            ).fetchone()
        return json.loads(row["value_json"]) if row else default

    def save_prediction(self, algorithm_id, probabilities, session=None, round_no=None):
        if not isinstance(probabilities, list) or not probabilities:
            raise ValueError("probabilities must be a non-empty list")
        top_total = 3 + max(range(len(probabilities)), key=probabilities.__getitem__)
        now = self._now()
        session_key = str(session) if session is not None else None
        round_key = str(round_no) if round_no is not None else None
        fingerprint = hashlib.sha256(
            self._json({
                "algorithm_id": algorithm_id,
                "session": session_key,
                "round_no": round_key,
            }).encode("utf-8")
        ).hexdigest()
        with self.connection() as connection:
            existing = connection.execute(
                """
                SELECT id FROM prediction_ledger
                WHERE algorithm_id = ? AND session IS ? AND round_no IS ?
                """,
                (algorithm_id, session_key, round_key),
            ).fetchone()
            if existing:
                return existing["id"]
            prediction_id = str(uuid.uuid4())
            connection.execute(
                """
                INSERT INTO prediction_ledger
                    (id, algorithm_id, session, round_no, predicted_probabilities_json,
                     predicted_top_total, predicted_at, locked)
                VALUES (?, ?, ?, ?, ?, ?, ?, 1)
                """,
                (
                    prediction_id,
                    algorithm_id,
                    session_key,
                    round_key,
                    self._json(probabilities),
                    top_total,
                    now,
                ),
            )
            return prediction_id

    def reconcile_predictions(self, records):
        reconciled = 0
        now = self._now()
        with self.connection() as connection:
            for row in records:
                round_no = row.get("round_no")
                session = row.get("session")
                if round_no is None:
                    continue
                candidates = connection.execute(
                    """
                    SELECT id, predicted_probabilities_json
                    FROM prediction_ledger
                    WHERE round_no = ? AND outcome_total IS NULL
                      AND (session IS NULL OR session = ?)
                    """,
                    (str(round_no), str(session) if session is not None else None),
                ).fetchall()
                for prediction in candidates:
                    probabilities = json.loads(prediction["predicted_probabilities_json"])
                    total = int(row["total"])
                    position = total - 3
                    predicted_probability = (
                        probabilities[position] if 0 <= position < len(probabilities) else None
                    )
                    connection.execute(
                        """
                        UPDATE prediction_ledger
                        SET outcome_total = ?, scored_at = ?
                        WHERE id = ? AND locked = 1
                        """,
                        (total, now, prediction["id"]),
                    )
                    reconciled += 1
        return reconciled

    def list_predictions(self, limit=100, pending_only=False):
        limit = min(1000, max(1, int(limit)))
        query = "SELECT * FROM prediction_ledger"
        parameters = []
        if pending_only:
            query += " WHERE outcome_total IS NULL"
        query += " ORDER BY predicted_at DESC LIMIT ?"
        parameters.append(limit)
        with self.connection() as connection:
            rows = connection.execute(query, parameters).fetchall()
        return [
            {
                "id": row["id"],
                "algorithm_id": row["algorithm_id"],
                "session": row["session"],
                "round_no": row["round_no"],
                "probabilities": json.loads(row["predicted_probabilities_json"]),
                "predicted_top_total": row["predicted_top_total"],
                "predicted_at": row["predicted_at"],
                "outcome_total": row["outcome_total"],
                "scored_at": row["scored_at"],
                "locked": bool(row["locked"]),
            }
            for row in rows
        ]

    def get_online_metrics(self, algorithm_id):
        predictions = self.list_predictions(limit=1000)
        scored = [
            prediction
            for prediction in predictions
            if prediction["algorithm_id"] == algorithm_id
            and prediction["outcome_total"] is not None
        ]
        if not scored:
            return {
                "status": "INSUFFICIENT_ONLINE_DATA",
                "samples": 0,
                "log_loss": None,
                "brier_score": None,
                "accuracy": None,
            }
        log_losses = []
        brier_scores = []
        correct = 0
        for prediction in scored:
            probabilities = prediction["probabilities"]
            actual = int(prediction["outcome_total"])
            position = actual - 3
            actual_probability = (
                probabilities[position]
                if 0 <= position < len(probabilities)
                else 1e-15
            )
            log_losses.append(-math.log(max(actual_probability, 1e-15)))
            brier_scores.append(
                sum(
                    (probability - (1.0 if 3 + index == actual else 0.0)) ** 2
                    for index, probability in enumerate(probabilities)
                )
                / len(probabilities)
            )
            predicted_top = int(max(range(len(probabilities)), key=probabilities.__getitem__)) + 3
            correct += int(predicted_top == actual)
        samples = len(scored)
        return {
            "status": "OK",
            "samples": samples,
            "log_loss": round(sum(log_losses) / samples, 6),
            "brier_score": round(sum(brier_scores) / samples, 6),
            "accuracy": round(correct / samples, 6),
        }

    def enqueue_experiment(self, definition, priority=0.0, algorithm_id=None):
        definition_json = self._json(definition)
        fingerprint = hashlib.sha256(definition_json.encode("utf-8")).hexdigest()
        now = self._now()
        with self.connection() as connection:
            existing = connection.execute(
                "SELECT id, status, result_json FROM experiment_queue WHERE fingerprint = ?",
                (fingerprint,),
            ).fetchone()
            if existing:
                return {"id": existing["id"], "status": existing["status"], "duplicate": True}
            experiment_id = str(uuid.uuid4())
            connection.execute(
                """
                INSERT INTO experiment_queue
                    (id, algorithm_id, definition_json, priority, status, fingerprint, created_at)
                VALUES (?, ?, ?, ?, 'QUEUED', ?, ?)
                """,
                (experiment_id, algorithm_id, definition_json, float(priority), fingerprint, now),
            )
            return {"id": experiment_id, "status": "QUEUED", "duplicate": False}

    def claim_experiment(self):
        now = self._now()
        with self.connection() as connection:
            row = connection.execute(
                """
                SELECT * FROM experiment_queue
                WHERE status IN ('QUEUED', 'RUNNING')
                ORDER BY CASE WHEN status = 'QUEUED' THEN 0 ELSE 1 END,
                         priority DESC, created_at ASC
                LIMIT 1
                """
            ).fetchone()
            if not row:
                return None
            connection.execute(
                """
                UPDATE experiment_queue
                SET status = 'RUNNING', started_at = COALESCE(started_at, ?)
                WHERE id = ?
                """,
                (now, row["id"]),
            )
            return {
                "id": row["id"],
                "algorithm_id": row["algorithm_id"],
                "definition": json.loads(row["definition_json"]),
                "priority": row["priority"],
                "status": "RUNNING",
            }

    def complete_experiment(self, experiment_id, result, status="COMPLETED"):
        now = self._now()
        with self.connection() as connection:
            connection.execute(
                """
                UPDATE experiment_queue
                SET status = ?, result_json = ?, completed_at = ?
                WHERE id = ?
                """,
                (status, self._json(result), now, experiment_id),
            )

    def list_experiment_queue(self, limit=100):
        limit = min(1000, max(1, int(limit)))
        with self.connection() as connection:
            rows = connection.execute(
                """
                SELECT * FROM experiment_queue
                ORDER BY priority DESC, created_at DESC LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [
            {
                "id": row["id"],
                "algorithm_id": row["algorithm_id"],
                "definition": json.loads(row["definition_json"]),
                "priority": row["priority"],
                "status": row["status"],
                "result": json.loads(row["result_json"]) if row["result_json"] else None,
                "created_at": row["created_at"],
                "started_at": row["started_at"],
                "completed_at": row["completed_at"],
            }
            for row in rows
        ]

    def list_algorithms(self, limit=100, status=None):
        limit = min(1000, max(1, int(limit)))
        query = "SELECT * FROM algorithms"
        parameters = []
        if status:
            query += " WHERE status = ?"
            parameters.append(status)
        query += " ORDER BY created_at DESC LIMIT ?"
        parameters.append(limit)
        with self.connection() as connection:
            rows = connection.execute(query, parameters).fetchall()
        return [
            {
                "id": row["id"],
                "name": row["name"],
                "generation": row["generation"],
                "parents": json.loads(row["parents_json"]),
                "definition": json.loads(row["definition_json"]),
                "status": row["status"],
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
            }
            for row in rows
        ]

    def list_experiments(self, limit=100):
        limit = min(1000, max(1, int(limit)))
        with self.connection() as connection:
            rows = connection.execute(
                """
                SELECT id, algorithm_id, dataset_fingerprint, metrics_json, status, created_at
                FROM experiments
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [
            {
                "id": row["id"],
                "algorithm_id": row["algorithm_id"],
                "dataset_fingerprint": row["dataset_fingerprint"],
                "metrics": json.loads(row["metrics_json"]),
                "status": row["status"],
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    def list_recent_events(self, limit=50):
        limit = min(1000, max(1, int(limit)))
        with self.connection() as connection:
            rows = connection.execute(
                """
                SELECT id, event_type, title, payload_json, created_at
                FROM research_events
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [
            {
                "id": row["id"],
                "event_type": row["event_type"],
                "title": row["title"],
                "payload": json.loads(row["payload_json"]),
                "created_at": row["created_at"],
            }
            for row in rows
        ]
