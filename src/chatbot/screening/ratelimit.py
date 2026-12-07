"""Sliding-window rate limiter (in memory, per process).

Fine for local dev and a single instance. On Cloud Run with several instances, use Cloud
Armor rate-limit rules on the load balancer (Phase E) - this then acts as a second layer.
"""

import threading
import time
from collections import defaultdict, deque


class RateLimiter:
    def __init__(self, per_session: int, per_ip: int, window_s: float = 60.0) -> None:
        self.limits = {"session": per_session, "ip": per_ip}
        self.window = window_s
        self._hits: dict[tuple[str, str], deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, session_id: str, ip: str | None, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        keys = [("session", session_id)] + ([("ip", ip)] if ip else [])
        with self._lock:
            for kind, key in keys:
                q = self._hits[(kind, key)]
                while q and now - q[0] >= self.window:
                    q.popleft()
                if self.limits[kind] > 0 and len(q) >= self.limits[kind]:
                    return False
            for kind, key in keys:
                self._hits[(kind, key)].append(now)
            return True
