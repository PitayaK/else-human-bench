"""Adaptive concurrency controller (AIMD) for coding-plan CLI & HTTP LLM workloads.

Starts at `initial_workers` (up to `max_workers`), halves concurrency and applies a short
shared cooldown whenever a rate-limit / overload / timeout error is observed, and smoothly
recovers concurrency after consecutive clean completions.
"""
from __future__ import annotations

import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable, TypeVar

T = TypeVar("T")
R = TypeVar("R")

_RATE_LIMIT_RE = re.compile(
    r"(rate.?limit|too many requests|429\b|overloaded|529\b|503\b|capacity|"
    r"temporarily unavailable|timed out|timeout|try again later|quota exceeded|cf-ray|403 forbidden)",
    re.I,
)


def is_rate_limit_error(exc: BaseException | str) -> bool:
    return bool(_RATE_LIMIT_RE.search(str(exc)))


class AdaptiveConcurrencyGate:
    """Thread-safe AIMD concurrency limiter with shared backoff cooldown."""

    def __init__(
        self,
        max_workers: int,
        *,
        initial_workers: int | None = None,
        min_workers: int = 1,
        max_cooldown_seconds: float = 12.0,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.monotonic,
    ):
        self.max_workers = max(1, int(max_workers))
        self.min_workers = max(1, min(int(min_workers), self.max_workers))
        init = self.max_workers if initial_workers is None else int(initial_workers)
        self.current_limit = max(self.min_workers, min(init, self.max_workers))
        self.max_cooldown_seconds = float(max_cooldown_seconds)
        self._sleep = sleep_fn
        self._clock = clock_fn

        self._cond = threading.Condition()
        self._in_flight = 0
        self._cooldown_until = 0.0
        self._success_streak = 0
        self._throttle_streak = 0
        self.throttle_events = 0
        self.min_limit_seen = self.current_limit

    def acquire(self) -> None:
        while True:
            wait_sec = 0.0
            with self._cond:
                now = self._clock()
                if self._cooldown_until > now:
                    wait_sec = self._cooldown_until - now
                elif self._in_flight < self.current_limit:
                    self._in_flight += 1
                    return
                else:
                    self._cond.wait(timeout=0.5)
                    continue
            if wait_sec > 0:
                self._sleep(min(wait_sec, 1.0))

    def release(self, *, rate_limited: bool = False) -> None:
        with self._cond:
            self._in_flight = max(0, self._in_flight - 1)
            if rate_limited:
                self.throttle_events += 1
                self._throttle_streak += 1
                self._success_streak = 0
                self.current_limit = max(self.min_workers, self.current_limit // 2)
                self.min_limit_seen = min(self.min_limit_seen, self.current_limit)
                cooldown = min(self.max_cooldown_seconds, 1.5 * (2 ** min(self._throttle_streak - 1, 3)))
                self._cooldown_until = max(self._cooldown_until, self._clock() + cooldown)
            else:
                self._throttle_streak = 0
                self._success_streak += 1
                recovery_threshold = max(4, self.current_limit * 2)
                if self.current_limit < self.max_workers and self._success_streak >= recovery_threshold:
                    self.current_limit += 1
                    self._success_streak = 0
            self._cond.notify_all()

    def stats(self) -> dict:
        with self._cond:
            return {
                "max_workers": self.max_workers,
                "final_limit": self.current_limit,
                "min_limit_seen": self.min_limit_seen,
                "throttle_events": self.throttle_events,
            }


def run_adaptive(
    items: list[T],
    worker_fn: Callable[[T], R],
    *,
    max_workers: int = 6,
    gate: AdaptiveConcurrencyGate | None = None,
    on_result: Callable[[int, T, R], None] | None = None,
) -> list[R]:
    """Execute `worker_fn` across `items` using an AIMD adaptive concurrency gate."""
    if not items:
        return []
    eff_workers = max(1, int(max_workers))
    if eff_workers == 1 or len(items) == 1:
        out: list[R] = []
        for idx, item in enumerate(items):
            res = worker_fn(item)
            out.append(res)
            if on_result:
                on_result(idx, item, res)
        return out

    ctrl = gate or AdaptiveConcurrencyGate(eff_workers)

    def _wrapped(idx: int, item: T) -> tuple[int, R]:
        ctrl.acquire()
        rate_limited = False
        try:
            res = worker_fn(item)
            return idx, res
        except Exception as exc:
            rate_limited = is_rate_limit_error(exc)
            raise
        finally:
            ctrl.release(rate_limited=rate_limited)

    results: list[R | None] = [None] * len(items)
    with ThreadPoolExecutor(max_workers=eff_workers) as pool:
        futs = [pool.submit(_wrapped, idx, item) for idx, item in enumerate(items)]
        for fut in as_completed(futs):
            idx, res = fut.result()
            results[idx] = res
            if on_result:
                on_result(idx, items[idx], res)
    return results  # type: ignore[return-value]
