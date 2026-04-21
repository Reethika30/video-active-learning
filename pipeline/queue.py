"""Review queue — JSON-backed, with the same public API as a
Redis/Celery-backed implementation would expose."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable


@dataclass
class ReviewItem:
    frame_id: str
    iteration: int
    uncertainty: float
    reason: str
    assigned_to: str | None = None
    status: str = "pending"   # pending · reviewing · corrected · auto_accepted
    history: list[dict] = field(default_factory=list)


class ReviewQueue:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.items: dict[str, ReviewItem] = {}
        if self.path.exists():
            self._load()

    def _load(self) -> None:
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        for d in raw:
            self.items[d["frame_id"]] = ReviewItem(**d)

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps([asdict(v) for v in self.items.values()], indent=2),
            encoding="utf-8",
        )

    def enqueue(self, item: ReviewItem) -> None:
        item.history.append({"event": "enqueued", "iteration": item.iteration,
                              "reason": item.reason})
        self.items[item.frame_id] = item

    def mark_corrected(self, frame_id: str, iteration: int) -> None:
        it = self.items.get(frame_id)
        if it is None:
            return
        it.status = "corrected"
        it.history.append({"event": "corrected", "iteration": iteration})

    def mark_auto_accepted(self, frame_id: str, iteration: int) -> None:
        it = self.items.get(frame_id)
        if it is None:
            return
        it.status = "auto_accepted"
        it.history.append({"event": "auto_accepted", "iteration": iteration})

    @property
    def pending(self) -> list[ReviewItem]:
        return [i for i in self.items.values() if i.status == "pending"]

    def depth(self) -> int:
        return len(self.pending)

    def all(self) -> Iterable[ReviewItem]:
        return self.items.values()
