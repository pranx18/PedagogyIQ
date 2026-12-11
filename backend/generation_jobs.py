"""Small restart-recoverable in-process FIFO for low-priority generation jobs."""

from __future__ import annotations

import queue
import threading
from typing import Callable


class BackgroundGenerationQueue:
    def __init__(self, handler: Callable[[str, str], None]):
        self._handler = handler
        self._items: queue.Queue[tuple[str, str]] = queue.Queue()
        self._guard = threading.Lock()
        self._queued: set[tuple[str, str]] = set()
        self._cancelled: set[tuple[str, str]] = set()
        self._started = False

    def start(self):
        with self._guard:
            if self._started:
                return
            self._started = True
            threading.Thread(target=self._work, name="pedagogyiq-background-generation", daemon=True).start()

    def enqueue(self, kind: str, job_id: str) -> bool:
        item = (kind, job_id)
        self.start()
        with self._guard:
            if item in self._queued:
                return False
            self._cancelled.discard(item)
            self._queued.add(item)
            self._items.put(item)
            return True

    def cancel(self, kind: str, job_id: str):
        with self._guard:
            item = (kind, job_id)
            if item in self._queued:
                self._cancelled.add(item)

    def _work(self):
        while True:
            item = self._items.get()
            with self._guard:
                cancelled = item in self._cancelled
                self._cancelled.discard(item)
            try:
                if not cancelled:
                    self._handler(*item)
            finally:
                with self._guard:
                    self._queued.discard(item)
                self._items.task_done()


def job_fingerprint_key(user_id, topic: str, material_fingerprint: str) -> tuple[str, str, str]:
    return (str(user_id or "anonymous"), topic.strip().casefold(), material_fingerprint)
