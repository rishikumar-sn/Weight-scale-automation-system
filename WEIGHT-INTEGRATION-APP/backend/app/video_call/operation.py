"""Share local testbed ownership with the existing loan workflows."""
from __future__ import annotations

import json
from uuid import UUID


class OperationGuard:
    def __init__(self, lock, capture_busy, journal):
        self.lock = lock
        self.capture_busy = capture_busy
        self.journal = journal
        self.capture_job = None
        self.call_key = None
        try:
            saved = json.loads(journal.read_text())
            self.call_key = (
                ("pending", None) if saved == {"pending": True}
                else (str(UUID(saved["call_id"])), str(UUID(saved["generation"])))
            )
        except FileNotFoundError:
            pass
        except (ValueError, KeyError, TypeError):
            # Require authoritative reconciliation even if the local record is damaged.
            self.call_key = ("recovery", None)
        self.recovered = self.call_key is not None

    def reserve_capture(self, job_id):
        with self.lock:
            if self.call_key is not None:
                return False
            self.capture_job = job_id
            return True

    def clear_capture(self):
        with self.lock:
            self.capture_job = None

    def capture_idle(self):
        with self.lock:
            return self.capture_job is None and not self.capture_busy()

    def idle(self):
        with self.lock:
            return self.call_key is None and self.capture_idle()

    def reserve_call(self, key):
        with self.lock:
            if self.call_key not in (None, key, ("pending", None)):
                return False
            if not self.capture_idle():
                return False
            if self.call_key != key:
                self.journal.parent.mkdir(parents=True, exist_ok=True)
                temporary = self.journal.with_suffix(".tmp")
                saved = {"call_id": key[0], "generation": key[1]} if key[1] else {"pending": True}
                temporary.write_text(json.dumps(saved))
                temporary.replace(self.journal)
            self.call_key = key
            return True

    def release_call(self):
        with self.lock:
            self.journal.unlink(missing_ok=True)
            self.call_key = None
            self.recovered = False

    def require_capture(self):
        from fastapi import HTTPException

        if self.call_key is not None:
            raise HTTPException(409, "Live video calling has reserved the testbed.")
