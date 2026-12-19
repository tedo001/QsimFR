"""Asynchronous shot-based job queue.

Jobs are OpenQASM 3 programs with a shot count.  The queue submits them to a
backend concurrently (bounded by ``max_concurrency``), polls their status,
retries failures and returns the counts in submission order.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import enum
import itertools
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

__all__ = ["JobStatus", "QPUJob", "JobQueue", "JobError", "run_coroutine"]


class JobError(RuntimeError):
    pass


class JobStatus(str, enum.Enum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"

    @property
    def done(self) -> bool:
        return self in (JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED)


_ids = itertools.count()


@dataclass
class QPUJob:
    program: str
    shots: int
    tag: Any = None
    id: str = field(default_factory=lambda: f"local-{next(_ids)}")
    remote_id: str | None = None
    status: JobStatus = JobStatus.QUEUED
    counts: dict[str, int] | None = None
    error: str | None = None
    attempts: int = 0
    submitted_at: float | None = None
    finished_at: float | None = None

    @property
    def latency(self) -> float | None:
        if self.submitted_at is None or self.finished_at is None:
            return None
        return self.finished_at - self.submitted_at


def run_coroutine(coro):
    """Run a coroutine to completion from sync code, even inside a running loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


class JobQueue:
    def __init__(self, backend, *, max_concurrency: int = 8, retries: int = 2, poll_interval: float = 0.005,
                 timeout: float | None = 600.0):
        self.backend = backend
        self.max_concurrency = max_concurrency
        self.retries = retries
        self.poll_interval = poll_interval
        self.timeout = timeout
        self.jobs: list[QPUJob] = []
        self._lock = threading.Lock()
        self.stats = {"submitted": 0, "completed": 0, "failed": 0, "retried": 0}

    async def _run_one(self, job: QPUJob, sem: asyncio.Semaphore) -> QPUJob:
        async with sem:
            while True:
                job.attempts += 1
                job.submitted_at = time.perf_counter()
                job.status = JobStatus.RUNNING
                try:
                    job.remote_id = await asyncio.to_thread(self.backend.submit, job.program, job.shots)
                    self.stats["submitted"] += 1
                    start = time.perf_counter()
                    while True:
                        st = JobStatus(await asyncio.to_thread(self.backend.status, job.remote_id))
                        if st.done:
                            break
                        if self.timeout is not None and time.perf_counter() - start > self.timeout:
                            raise JobError(f"job {job.remote_id} timed out")
                        await asyncio.sleep(self.poll_interval)
                    if st is not JobStatus.COMPLETED:
                        raise JobError(f"job {job.remote_id} ended as {st.value}")
                    job.counts = await asyncio.to_thread(self.backend.result, job.remote_id)
                    job.status = JobStatus.COMPLETED
                    job.finished_at = time.perf_counter()
                    self.stats["completed"] += 1
                    return job
                except Exception as exc:  # noqa: BLE001 - surfaced after retries
                    job.error = f"{type(exc).__name__}: {exc}"
                    if job.attempts > self.retries:
                        job.status = JobStatus.FAILED
                        job.finished_at = time.perf_counter()
                        self.stats["failed"] += 1
                        return job
                    self.stats["retried"] += 1
                    await asyncio.sleep(self.poll_interval * 2**job.attempts)

    async def run_async(self, items: Sequence[tuple[str, int]] | Sequence[QPUJob]) -> list[QPUJob]:
        jobs = [it if isinstance(it, QPUJob) else QPUJob(it[0], int(it[1])) for it in items]
        with self._lock:
            self.jobs.extend(jobs)
        sem = asyncio.Semaphore(self.max_concurrency)
        return list(await asyncio.gather(*(self._run_one(j, sem) for j in jobs)))

    def run(self, items: Sequence[tuple[str, int]] | Sequence[QPUJob], *, raise_on_error: bool = True
            ) -> list[QPUJob]:
        jobs = run_coroutine(self.run_async(items))
        if raise_on_error:
            bad = [j for j in jobs if j.status is not JobStatus.COMPLETED]
            if bad:
                raise JobError(f"{len(bad)} job(s) failed; first error: {bad[0].error}")
        return jobs

    def counts(self, items: Sequence[tuple[str, int]]) -> list[dict[str, int]]:
        return [j.counts for j in self.run(items)]
