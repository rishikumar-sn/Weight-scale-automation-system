from __future__ import annotations

import json
import sqlite3
from copy import deepcopy
from datetime import datetime
from pathlib import Path, PurePosixPath
from threading import RLock
from typing import Any
from uuid import uuid4


class CaptureRepository:
    def __init__(self, database_path: Path, sessions_dir: Path) -> None:
        self.database_path = database_path
        self.sessions_dir = sessions_dir
        self._lock = RLock()
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        self._initialize()
        self.start_run()

    def start_run(self) -> None:
        """Keep saved history separate from this backend run's live workflow."""
        with self._lock, self._connect() as connection:
            self.run_id = uuid4().hex
            self._previous_capture_ids = {
                str(row["id"]) for row in connection.execute("SELECT id FROM captures")
            }
            self._run_captures: dict[str, str] = {}
            interrupted = connection.execute(
                "SELECT id FROM captures WHERE loan_id IS NOT NULL AND status = 'processing'"
            ).fetchall()
            for row in interrupted:
                state = self.get(row["id"])
                if state and state.get("status") == "processing":
                    state.update(
                        status="failed",
                        updated_at=datetime.now().astimezone().isoformat(timespec="milliseconds"),
                        job={"status": "failed", "message": "Analysis was interrupted. Recapture this jewel."},
                    )
                    self.save(state)

    def has_pending_analysis(self) -> bool:
        with self._connect() as connection:
            return connection.execute("SELECT 1 FROM captures WHERE status = 'processing' LIMIT 1").fetchone() is not None

    def latest_in_run(self) -> dict[str, Any] | None:
        with self._lock:
            if not self._run_captures:
                return None
            capture_id = max(self._run_captures, key=self._run_captures.get)
            return self.get(capture_id)

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=10)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS captures (
                    id TEXT PRIMARY KEY,
                    captured_at TEXT NOT NULL,
                    weight_g REAL,
                    label TEXT,
                    status TEXT NOT NULL,
                    session_path TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            connection.execute("""
                CREATE TABLE IF NOT EXISTS loans (
                    id INTEGER PRIMARY KEY,
                    loan_id TEXT NOT NULL COLLATE NOCASE,
                    initiated_at TEXT NOT NULL,
                    jewellery_completed_at TEXT,
                    declared_piece_count INTEGER,
                    los_job_id TEXT,
                    los_revoked_at TEXT
                )
            """)
            if "declared_piece_count" not in {row["name"] for row in connection.execute("PRAGMA table_info(loans)")}:
                connection.execute("ALTER TABLE loans ADD COLUMN declared_piece_count INTEGER")
            if "los_job_id" not in {row["name"] for row in connection.execute("PRAGMA table_info(loans)")}:
                connection.execute("ALTER TABLE loans ADD COLUMN los_job_id TEXT")
            if "los_revoked_at" not in {row["name"] for row in connection.execute("PRAGMA table_info(loans)")}:
                # Keep existing session references. Only active attempts must have unique loan IDs.
                connection.execute("""
                    CREATE TABLE loans_by_attempt (
                        id INTEGER PRIMARY KEY,
                        loan_id TEXT NOT NULL COLLATE NOCASE,
                        initiated_at TEXT NOT NULL,
                        jewellery_completed_at TEXT,
                        declared_piece_count INTEGER,
                        los_job_id TEXT,
                        los_revoked_at TEXT
                    )
                """)
                connection.execute("""
                    INSERT INTO loans_by_attempt (id, loan_id, initiated_at, jewellery_completed_at,
                                                  declared_piece_count, los_job_id)
                    SELECT id, loan_id, initiated_at, jewellery_completed_at, declared_piece_count, los_job_id
                    FROM loans
                """)
                connection.execute("DROP TABLE loans")
                connection.execute("ALTER TABLE loans_by_attempt RENAME TO loans")
            connection.execute("""
                CREATE UNIQUE INDEX IF NOT EXISTS loans_active_loan_id
                ON loans (loan_id) WHERE los_revoked_at IS NULL
            """)
            columns = {row["name"] for row in connection.execute("PRAGMA table_info(captures)")}
            for name, definition in (
                ("loan_id", "INTEGER REFERENCES loans(id)"),
                ("loan_kind", "TEXT"),
                ("loan_packet", "TEXT"),
                ("loan_removed_at", "TEXT"),
            ):
                if name not in columns:
                    connection.execute(f"ALTER TABLE captures ADD COLUMN {name} {definition}")
            connection.execute("""
                CREATE INDEX IF NOT EXISTS captures_loan ON captures (loan_id, captured_at)
            """)

    def session_dir(self, capture_id: str) -> Path:
        return self.sessions_dir / capture_id

    def manifest_path(self, capture_id: str) -> Path:
        return self.session_dir(capture_id) / "manifest.json"

    def save(self, state: dict[str, Any]) -> dict[str, Any]:
        capture_id = str(state["id"])
        session_dir = self.session_dir(capture_id)
        session_dir.mkdir(parents=True, exist_ok=True)
        manifest = self.manifest_path(capture_id)
        temporary = manifest.with_suffix(".tmp")
        with self._lock:
            temporary.write_text(json.dumps(state, indent=2), encoding="utf-8")
            temporary.replace(manifest)
            classification = state.get("classification") or {}
            label = classification.get("confirmed_label") or classification.get("predicted_label")
            with self._connect() as connection:
                connection.execute(
                    """
                    INSERT INTO captures (id, captured_at, weight_g, label, status, session_path, updated_at,
                                          loan_id, loan_kind, loan_packet)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(id) DO UPDATE SET
                        weight_g=excluded.weight_g,
                        label=excluded.label,
                        status=excluded.status,
                        updated_at=excluded.updated_at,
                        loan_packet=excluded.loan_packet
                    """,
                    (
                        capture_id,
                        state["captured_at"],
                        state.get("weight_g"),
                        label,
                        state.get("status", "captured"),
                        str(session_dir),
                        state.get("updated_at", state["captured_at"]),
                        state.get("loan_id"),
                        state.get("loan_kind"),
                        state.get("loan_packet"),
                    ),
                )
                if state.get("loan_replaces"):
                    connection.execute("""
                        UPDATE captures SET loan_removed_at = ?
                        WHERE loan_id = ? AND id = ? AND loan_removed_at IS NULL
                    """, (state["captured_at"], state["loan_id"], state["loan_replaces"]))
            if capture_id not in self._previous_capture_ids:
                self._run_captures[capture_id] = state["captured_at"]
        return deepcopy(state)

    def get(self, capture_id: str) -> dict[str, Any] | None:
        path = self.manifest_path(capture_id)
        if not path.is_file():
            return None
        with self._lock:
            state = json.loads(path.read_text(encoding="utf-8"))
        return self._local_artifact_paths(state, path.parent)

    @staticmethod
    def _local_artifact_paths(state: dict[str, Any], directory: Path) -> dict[str, Any]:
        original = str((state.get("paths") or {}).get("original") or "").replace("\\", "/")
        source_dir = PurePosixPath(original).parent.parent
        if source_dir.name != directory.name or source_dir == PurePosixPath(directory.as_posix()):
            return state

        def relocate(value):
            if isinstance(value, dict):
                return {key: relocate(child) for key, child in value.items()}
            if isinstance(value, list):
                return [relocate(child) for child in value]
            if isinstance(value, str):
                source = PurePosixPath(value.replace("\\", "/"))
                if source.is_relative_to(source_dir):
                    relative = source.relative_to(source_dir)
                    if ".." not in relative.parts:
                        return str(directory / relative)
            return value

        return relocate(state)

    def update_storage(self, capture_id: str, version: str, storage: dict[str, Any]) -> None:
        """Merge optional packing metadata without overwriting newer results."""
        with self._lock:
            state = self.get(capture_id)
            if not state or state.get("status") != "complete" or state.get("updated_at") != version:
                return
            state["storage"] = storage
            self.save(state)

    def latest(self) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT id FROM captures ORDER BY captured_at DESC LIMIT 1"
            ).fetchone()
        return self.get(str(row["id"])) if row else None

    def open_loan(self, loan_id: str, initiated_at: str, declared_piece_count: int | None = None) -> dict[str, Any]:
        with self._lock, self._connect() as connection:
            connection.execute(
                """
                INSERT INTO loans (loan_id, initiated_at, declared_piece_count) VALUES (?, ?, ?)
                ON CONFLICT(loan_id) WHERE los_revoked_at IS NULL
                DO UPDATE SET declared_piece_count = excluded.declared_piece_count
                WHERE loans.los_job_id IS NULL AND loans.declared_piece_count IS NULL
                    AND loans.jewellery_completed_at IS NULL
                    AND excluded.declared_piece_count IS NOT NULL
                """,
                (loan_id, initiated_at, declared_piece_count),
            )
            return dict(connection.execute(
                "SELECT * FROM loans WHERE loan_id = ? AND los_revoked_at IS NULL", (loan_id,),
            ).fetchone())

    def open_los_loan(self, loan_id: str, initiated_at: str, piece_count: int, job_id: str) -> dict[str, Any]:
        with self._lock, self._connect() as connection:
            connection.execute("""
                INSERT INTO loans (loan_id, initiated_at, declared_piece_count, los_job_id)
                VALUES (?, ?, ?, ?) ON CONFLICT(loan_id) WHERE los_revoked_at IS NULL DO NOTHING
            """, (loan_id, initiated_at, piece_count, job_id))
            session = connection.execute(
                "SELECT * FROM loans WHERE loan_id = ? AND los_revoked_at IS NULL", (loan_id,),
            ).fetchone()
            if (session["loan_id"] != loan_id or session["los_job_id"] != job_id
                    or session["declared_piece_count"] != piece_count):
                raise ValueError(f"Loan {loan_id} conflicts with an existing station session. Check the LOS assignment.")
            return dict(session)

    def get_loan(self, id: int) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute("SELECT * FROM loans WHERE id = ? AND los_revoked_at IS NULL", (id,)).fetchone()
            return dict(row) if row else None

    def find_loan(self, loan_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM loans WHERE loan_id = ? AND los_revoked_at IS NULL", (loan_id,),
            ).fetchone()
            return dict(row) if row else None

    def loan_captures(self, id: int) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute("""
                SELECT id, loan_kind, loan_packet, loan_removed_at, status, captured_at, updated_at
                FROM captures WHERE loan_id = ? ORDER BY julianday(captured_at), rowid
            """, (id,))
            return [dict(row) for row in rows]

    def list_loans(self, search: str, eligible: str | None, limit: int, offset: int) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute("""
                WITH summaries AS (
                    SELECT loans.*,
                        MAX(CASE WHEN c.loan_kind = 'pledge' THEN c.loan_packet END) AS packet_number,
                        MAX(CASE WHEN c.loan_kind = 'pledge' AND c.loan_packet IS NOT NULL
                            THEN c.captured_at END) AS pledge_at,
                        MAX(CASE WHEN c.loan_kind = 'release' AND c.loan_packet IS NOT NULL
                            THEN c.captured_at END) AS release_at,
                        (SELECT captured_at FROM captures WHERE loan_id = loans.id
                            ORDER BY julianday(captured_at) DESC, rowid DESC LIMIT 1) AS last_capture_at
                    FROM loans LEFT JOIN captures c ON c.loan_id = loans.id
                    WHERE loans.los_revoked_at IS NULL
                    GROUP BY loans.id
                )
                SELECT * FROM summaries
                WHERE (instr(lower(loan_id), lower(?)) > 0 OR instr(lower(packet_number), lower(?)) > 0)
                    AND (? IS NULL OR (release_at IS NULL AND
                         ((? = 'pledge' AND pledge_at IS NULL) OR (? = 'release' AND pledge_at IS NOT NULL))))
                ORDER BY max(coalesce(julianday(last_capture_at), 0), julianday(initiated_at),
                             coalesce(julianday(jewellery_completed_at), 0)) DESC, id DESC
                LIMIT ? OFFSET ?
            """, (search, search, eligible, eligible, eligible, limit, offset))
            return [dict(row) for row in rows]

    def finish_loan(self, id: int, completed_at: str) -> None:
        with self._lock, self._connect() as connection:
            connection.execute("""
                UPDATE loans SET jewellery_completed_at = ?
                WHERE id = ? AND jewellery_completed_at IS NULL
            """, (completed_at, id))

    def revoke_los_jewellery(self, job_id: str, revoked_at: str) -> None:
        with self._lock, self._connect() as connection:
            connection.execute("""
                UPDATE loans SET los_revoked_at = ? WHERE los_job_id = ? AND los_revoked_at IS NULL
            """, (revoked_at, job_id))

    def cancel_los_tare(self, job_id: str, cancelled_at: str) -> None:
        with self._lock, self._connect() as connection:
            rows = connection.execute("""
                SELECT id FROM captures
                WHERE loan_kind IN ('pledge', 'release') AND loan_removed_at IS NULL
            """).fetchall()
            cancelled_ids = []
            for row in rows:
                state = self.get(row["id"])
                # Read the legacy pledge key for captures created before release support.
                if not state or state.get("los_tare_job_id", state.get("los_pledge_job_id")) != job_id:
                    continue
                state.update(status="cancelled", loan_packet=None, los_verified_packet=None, updated_at=cancelled_at)
                state["job"] = {"status": "cancelled", "message": "LOS cancelled this tare capture."}
                self.save(state)
                self._run_captures.pop(row["id"], None)
                cancelled_ids.append(row["id"])
            connection.executemany("""
                UPDATE captures SET loan_removed_at = ? WHERE id = ?
            """, ((cancelled_at, capture_id) for capture_id in cancelled_ids))

    def remove_loan_capture(self, id: int, capture_id: str, removed_at: str) -> bool:
        with self._lock, self._connect() as connection:
            result = connection.execute("""
                UPDATE captures SET loan_removed_at = ?
                WHERE loan_id = ? AND id = ? AND loan_kind IN ('single', 'group')
                    AND status != 'processing' AND loan_removed_at IS NULL
            """, (removed_at, id, capture_id))
            return result.rowcount == 1

    def legacy_reports(self, search: str, limit: int, offset: int) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute("""
                SELECT id, captured_at, weight_g, label FROM captures
                WHERE loan_id IS NULL AND status = 'complete'
                    AND (instr(lower(id), lower(?)) > 0 OR instr(lower(label), lower(?)) > 0)
                ORDER BY captured_at DESC, id DESC LIMIT ? OFFSET ?
            """, (search, search, limit, offset))
            return [dict(row) for row in rows]

    def list_recent(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                """SELECT id, captured_at, weight_g, label, status, session_path, updated_at
                   FROM captures ORDER BY captured_at DESC LIMIT ?""",
                (max(1, min(100, limit)),),
            ).fetchall()
        return [dict(row) for row in rows]

