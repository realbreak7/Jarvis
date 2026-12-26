"""In-process agent task ledger (metadata only; no subprocess agents)."""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

TaskStatus = Literal["pending", "cancelled"]

MAX_GOAL_LEN = 4000
_TASK_ID_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$",
    re.IGNORECASE,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


@dataclass
class TaskRecord:
    id: str
    goal: str
    status: TaskStatus
    created_at: str
    updated_at: str
    subtasks: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class AgentManager:
    """JSON-backed task store under ``data_dir/agent_tasks/``."""

    def __init__(self, data_dir: Path | str) -> None:
        root = Path(data_dir).expanduser().resolve()
        self.tasks_dir = root / "agent_tasks"
        self.tasks_dir.mkdir(parents=True, exist_ok=True)

    def _path_for(self, task_id: str) -> Path:
        if not _TASK_ID_RE.match(task_id):
            raise ValueError("Invalid task id.")
        return self.tasks_dir / f"{task_id}.json"

    def _write(self, record: TaskRecord) -> None:
        path = self._path_for(record.id)
        tmp = path.with_suffix(".json.tmp")
        payload = json.dumps(record.to_dict(), ensure_ascii=False, indent=2)
        tmp.write_text(payload + "\n", encoding="utf-8")
        tmp.replace(path)

    def _read(self, task_id: str) -> TaskRecord:
        path = self._path_for(task_id)
        if not path.is_file():
            raise FileNotFoundError(f"Unknown task: {task_id}")
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("Corrupt task record.")
        return TaskRecord(
            id=str(raw["id"]),
            goal=str(raw["goal"]),
            status=raw["status"],
            created_at=str(raw["created_at"]),
            updated_at=str(raw["updated_at"]),
            subtasks=list(raw.get("subtasks") or []),
        )

    def create_task(self, goal: str, *, subtasks: list[dict[str, Any]] | None = None) -> TaskRecord:
        text = (goal or "").strip()
        if not text:
            raise ValueError("goal is required.")
        if len(text) > MAX_GOAL_LEN:
            raise ValueError(f"goal exceeds {MAX_GOAL_LEN} characters.")
        now = _utc_now()
        task_id = str(uuid.uuid4())
        meta_subtasks: list[dict[str, Any]] = []
        if subtasks:
            for item in subtasks:
                if isinstance(item, dict):
                    meta_subtasks.append(dict(item))
        record = TaskRecord(
            id=task_id,
            goal=text,
            status="pending",
            created_at=now,
            updated_at=now,
            subtasks=meta_subtasks,
        )
        self._write(record)
        return record

    def get_task(self, task_id: str) -> TaskRecord:
        return self._read(task_id.strip())

    def cancel_task(self, task_id: str) -> TaskRecord:
        record = self._read(task_id.strip())
        if record.status == "cancelled":
            return record
        record.status = "cancelled"
        record.updated_at = _utc_now()
        self._write(record)
        return record