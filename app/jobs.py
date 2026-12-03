from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Callable


@dataclass
class Job:
    id: str
    status: str = "queued"
    stage: str = "Đang chờ"
    progress: int = 2
    message: str = ""
    output_path: str | None = None
    audio_path: str | None = None
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    logs: list[str] = field(default_factory=list)

    def public(self) -> dict:
        data = asdict(self)
        data.pop("output_path", None)
        data.pop("audio_path", None)
        data["has_video"] = bool(self.output_path)
        data["has_audio"] = bool(self.audio_path)
        return data


class JobManager:
    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}
        self._lock = threading.RLock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="video-pipeline")

    def create(self, job_id: str, work: Callable[[Job], None]) -> Job:
        with self._lock:
            active = next((j for j in self._jobs.values() if j.status in {"queued", "running"}), None)
            if active:
                raise RuntimeError("Đang có một video được xử lý. Hãy chờ hoàn tất trước khi tạo video mới.")
            job = Job(id=job_id)
            self._jobs[job_id] = job
            self._executor.submit(self._run, job_id, work)
            return job

    def _run(self, job_id: str, work: Callable[[Job], None]) -> None:
        job = self.get(job_id)
        if not job:
            return
        self.update(job_id, status="running", stage="Khởi tạo", progress=3)
        try:
            work(job)
            self.update(job_id, status="complete", stage="Hoàn tất", progress=100, message="Video đã sẵn sàng.")
        except Exception as exc:
            self.update(job_id, status="error", stage="Có lỗi", message=str(exc))
            self.log(job_id, f"LỖI: {exc}")

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def update(self, job_id: str, **values: object) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job:
                for key, value in values.items():
                    setattr(job, key, value)

    def log(self, job_id: str, line: str) -> None:
        clean = line.strip()
        if not clean:
            return
        stamp = datetime.now().strftime("%H:%M:%S")
        with self._lock:
            job = self._jobs.get(job_id)
            if job:
                job.logs.append(f"{stamp}  {clean[:500]}")
                job.logs[:] = job.logs[-120:]


jobs = JobManager()
