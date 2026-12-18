"""Lightweight in-memory GUI user behavior & habit tracker for AILemGend."""

from __future__ import annotations

import threading
import time
from collections import Counter, deque
from dataclasses import dataclass, field


@dataclass
class UserEvent:
    """Single observed GUI navigation or action event."""

    event_type: str
    view: str = ""
    target: str = ""
    detail: str = ""
    ts: float = field(default_factory=time.time)


class BehaviorTracker:
    """Tracks recent GUI movements, habits, and potential struggle patterns."""

    def __init__(self, max_events: int = 50) -> None:
        self._lock = threading.Lock()
        self._events: deque[UserEvent] = deque(maxlen=max_events)
        self._view_counts: Counter[str] = Counter()

    def record(self, event_type: str, view: str = "", target: str = "", detail: str = "") -> None:
        """Record a user interaction event from the desktop GUI."""
        ev = UserEvent(
            event_type=event_type.strip()[:40],
            view=view.strip()[:60],
            target=target.strip()[:80],
            detail=detail.strip()[:160],
        )
        with self._lock:
            self._events.append(ev)
            if ev.view:
                self._view_counts[ev.view] += 1

    def get_proactive_hint(self) -> str | None:
        """Return a proactive help suggestion if repeated errors or retries are detected."""
        with self._lock:
            recent = list(self._events)[-6:]
        errors = [e for e in recent if e.event_type in {"error", "failed", "retry"}]
        if len(errors) >= 2:
            last = errors[-1]
            ctx = last.detail or last.target or last.view or "recent action"
            return f"Noticed repeated issues around {ctx}. Click AI Helper for diagnostics."
        return None

    def format_context(self) -> str:
        """Return a compact [USER_ACTIVITY_STATE] block for prompt grounding."""
        with self._lock:
            if not self._events:
                return ""
            recent = list(self._events)[-5:]
            top_views = [v for v, _ in self._view_counts.most_common(3)]
        current_view = recent[-1].view or "unknown"
        trail = " -> ".join(
            f"{e.event_type}:{e.target or e.view}" for e in recent if (e.target or e.view)
        )
        lines = [
            "[USER_ACTIVITY_STATE]",
            f"Current View: {current_view}",
            f"Frequent Views: {', '.join(top_views)}" if top_views else "",
            f"Recent Actions: {trail}" if trail else "",
        ]
        return "\n".join(ln for ln in lines if ln)
