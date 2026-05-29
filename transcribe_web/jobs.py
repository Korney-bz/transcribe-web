from __future__ import annotations

import logging
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class Job:
    id: str
    status: str = "queued"  # queued | running | done | error
    progress: float = 0.0  # 0..100
    stage: str = "В очереди"
    messages: list[dict] = field(default_factory=list)  # [{cat, text}]
    result: dict | None = None
    error: str | None = None
    created_at: float = 0.0

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "status": self.status,
            "progress": round(self.progress, 1),
            "stage": self.stage,
            "messages": self.messages,
            "result": self.result,
            "error": self.error,
        }


class JobProgress:
    """Хендл, который рабочая функция использует для обновления статуса."""

    def __init__(self, job: Job, lock: threading.Lock) -> None:
        self._job = job
        self._lock = lock

    def set(self, *, progress: float | None = None, stage: str | None = None) -> None:
        with self._lock:
            if progress is not None:
                self._job.progress = max(0.0, min(100.0, progress))
            if stage is not None:
                self._job.stage = stage

    def flash(self, text: str, cat: str = "ok") -> None:
        with self._lock:
            self._job.messages.append({"cat": cat, "text": text})


class JobManager:
    """Простой in-memory менеджер фоновых задач (для локального инструмента)."""

    def __init__(self, max_jobs: int = 200, max_concurrency: int = 2) -> None:
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._max_jobs = max_jobs
        # Ограничиваем число одновременно выполняемых задач (модель/ffmpeg ресурсоёмки).
        self._slots = threading.Semaphore(max(1, max_concurrency))

    def submit(self, target: Callable[[JobProgress], dict], *, now: float | None = None) -> str:
        job_id = uuid.uuid4().hex
        job = Job(id=job_id, created_at=now if now is not None else time.time())
        with self._lock:
            self._jobs[job_id] = job
            self._evict_locked()
        progress = JobProgress(job, self._lock)

        def runner() -> None:
            # Ждём свободный слот (остальные задачи остаются в статусе queued).
            self._slots.acquire()
            try:
                with self._lock:
                    job.status = "running"
                    job.stage = "Старт"
                result = target(progress)
                with self._lock:
                    job.result = result
                    job.status = "done"
                    job.progress = 100.0
                    job.stage = "Готово"
            except Exception as exc:  # noqa: BLE001
                logging.exception("Ошибка фоновой задачи %s", job_id)
                with self._lock:
                    job.error = str(exc)
                    job.status = "error"
                    job.stage = "Ошибка"
            finally:
                self._slots.release()

        threading.Thread(target=runner, name=f"job-{job_id[:8]}", daemon=True).start()
        return job_id

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def _evict_locked(self) -> None:
        if len(self._jobs) <= self._max_jobs:
            return
        # Удаляем самые старые завершённые задачи.
        finished = sorted(
            (j for j in self._jobs.values() if j.status in ("done", "error")),
            key=lambda j: j.created_at,
        )
        while len(self._jobs) > self._max_jobs and finished:
            old = finished.pop(0)
            self._jobs.pop(old.id, None)
