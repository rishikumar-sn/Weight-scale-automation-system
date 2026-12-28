"""Private, bounded journal for machine audit claims and evidence."""
from __future__ import annotations

import json
import os
import sqlite3
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from hashlib import sha256
from uuid import uuid4

MAX_IMAGE = 12 * 1024 * 1024


class AuditOutbox:
    def __init__(self, directory, max_bytes, retention_seconds):
        self.directory = directory
        self.path = directory / "outbox.sqlite3"
        self.max_bytes = max_bytes
        self.retention_seconds = retention_seconds

    @contextmanager
    def database(self):
        with closing(sqlite3.connect(self.path, timeout=3)) as db, db:
            db.row_factory = sqlite3.Row
            yield db

    def initialize(self):
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        if os.name != "nt":
            self.directory.chmod(0o700)
        fd = os.open(self.path, os.O_CREAT | os.O_RDWR, 0o600)
        os.close(fd)
        if os.name != "nt":
            self.path.chmod(0o600)
        with self.database() as db:
            db.execute("PRAGMA secure_delete=ON")
            db.execute("""
                CREATE TABLE IF NOT EXISTS commands (
                    id TEXT PRIMARY KEY, call_id TEXT NOT NULL, generation TEXT NOT NULL,
                    expires REAL NOT NULL, evidence_id TEXT NOT NULL, metadata TEXT,
                    image BLOB, sha256 TEXT, failure TEXT, settled INTEGER NOT NULL DEFAULT 0,
                    retry_at REAL NOT NULL DEFAULT 0, attempts INTEGER NOT NULL DEFAULT 0
                )
            """)

    def get(self, action_id):
        with self.database() as db:
            return db.execute("SELECT * FROM commands WHERE id=?", (action_id,)).fetchone()

    def claim(self, action, *, image_expected):
        with self.database() as db:
            db.execute("BEGIN IMMEDIATE")
            exists = db.execute("SELECT 1 FROM commands WHERE id=?", (action["action_id"],)).fetchone()
            if exists:
                return False
            count, used = db.execute("SELECT COUNT(*), COALESCE(SUM(length(image)), 0) FROM commands").fetchone()
            if count >= 4096 or (image_expected and used + MAX_IMAGE > self.max_bytes):
                raise RuntimeError("The station audit evidence store is full.")
            db.execute("""
                INSERT INTO commands (id,call_id,generation,expires,evidence_id) VALUES (?,?,?,?,?)
            """, (action["action_id"], action["call_id"], action["reservation_generation"],
                  datetime.fromisoformat(action["expires_at"].replace("Z", "+00:00")).timestamp(), str(uuid4())))
            return True

    def save(self, action_id, metadata, image, failure=None):
        with self.database() as db:
            db.execute("UPDATE commands SET metadata=?, image=?, sha256=?, failure=? WHERE id=?",
                       (json.dumps(metadata) if metadata is not None else None, image,
                        sha256(image).hexdigest() if image else None, failure, action_id))

    def retry_ready(self, key, now):
        with self.database() as db:
            return db.execute("""
                SELECT * FROM commands WHERE call_id=? AND generation=? AND expires>?
                AND settled=0 AND (metadata IS NOT NULL OR failure IS NOT NULL) AND retry_at<=?
                ORDER BY retry_at, expires LIMIT 1
            """, (*key, now, now)).fetchone()

    def defer(self, row, now):
        delay = min(30, 2 ** min(row["attempts"], 5))
        with self.database() as db:
            db.execute("UPDATE commands SET retry_at=?, attempts=attempts+1 WHERE id=?", (now + delay, row["id"]))

    def settle(self, action_id, *, retain_image=False):
        with self.database() as db:
            db.execute("PRAGMA secure_delete=ON")
            db.execute("UPDATE commands SET settled=1, image=CASE WHEN ? THEN image ELSE NULL END WHERE id=?",
                       (retain_image, action_id))

    def prune(self):
        now = datetime.now(timezone.utc).timestamp()
        with self.database() as db:
            db.execute("PRAGMA secure_delete=ON")
            db.execute("DELETE FROM commands WHERE expires < ?", (now - self.retention_seconds,))
