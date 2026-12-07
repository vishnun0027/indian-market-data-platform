"""In-container scheduler for the daily sync pipeline.

Replaces the old systemd timer so the platform runs as a single long-lived
Docker Compose service. It:

* runs ``market-data sync`` as a subprocess at ``SYNC_TIME`` on ``SYNC_DAYS``
  in ``SYNC_TIMEZONE`` (an explicit zone — never the host's local time);
* catches up on start if the most recent scheduled run was missed;
* retries a failed run, and kills one that exceeds ``SYNC_TIMEOUT_HOURS``;
* persists run state to ``DATA_DIR/scheduler_state.json``;
* serves ``GET /health`` on ``HEALTH_PORT`` (compose-internal, never published).
"""

from __future__ import annotations

import json
import logging
import os
import signal
import subprocess
import sys
import threading
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, time, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from zoneinfo import ZoneInfo

logger = logging.getLogger("market_data.scheduler")


def ping_healthchecks(status: int) -> None:
    """Report a finished sync (0 = success) to Healthchecks.io if HC_PING_KEY is set."""
    key = os.getenv("HC_PING_KEY")
    if not key:
        return
    base = os.getenv("HC_PING_URL", "https://hc-ping.com")
    for _ in range(3):
        try:
            urllib.request.urlopen(f"{base}/{key}/market-data-sync/{status}", timeout=10).close()
            return
        except Exception as exc:  # noqa: BLE001 — a failed ping must never affect the sync
            # Only the error type: the URL contains the ping key
            logger.warning("Healthchecks ping failed: %s", type(exc).__name__)


_DAY_NAMES = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]


def parse_days(spec: str) -> set[int]:
    """Parse a comma-separated day list (e.g. ``"tue,wed,thu,fri,sat"``) to weekday ints."""
    days: set[int] = set()
    for raw in spec.split(","):
        name = raw.strip().lower()[:3]
        if not name:
            continue
        if name not in _DAY_NAMES:
            msg = f"Invalid day '{raw}' in SYNC_DAYS. Use names like mon,tue,...,sun."
            raise ValueError(msg)
        days.add(_DAY_NAMES.index(name))
    if not days:
        raise ValueError("SYNC_DAYS must list at least one day.")
    return days


def parse_time(spec: str) -> time:
    """Parse ``HH:MM`` to a time."""
    try:
        hh, mm = spec.strip().split(":")
        return time(int(hh), int(mm))
    except ValueError as exc:
        msg = f"Invalid SYNC_TIME '{spec}'. Use 24h HH:MM, e.g. 06:30."
        raise ValueError(msg) from exc


def next_slot(after: datetime, at: time, days: set[int]) -> datetime:
    """Return the first scheduled datetime strictly after ``after`` (tz-aware)."""
    candidate = after.replace(hour=at.hour, minute=at.minute, second=0, microsecond=0)
    if candidate <= after:
        candidate += timedelta(days=1)
    while candidate.weekday() not in days:
        candidate += timedelta(days=1)
    return candidate


def previous_slot(before: datetime, at: time, days: set[int]) -> datetime:
    """Return the most recent scheduled datetime at or before ``before`` (tz-aware)."""
    candidate = before.replace(hour=at.hour, minute=at.minute, second=0, microsecond=0)
    if candidate > before:
        candidate -= timedelta(days=1)
    while candidate.weekday() not in days:
        candidate -= timedelta(days=1)
    return candidate


@dataclass
class SchedulerState:
    """Persisted run state, also returned by /health."""

    last_attempt: str | None = None
    last_success: str | None = None
    last_result: str | None = None  # "success" | "failed"
    last_error: str | None = None
    running: bool = False
    next_run: str | None = None

    @classmethod
    def load(cls, path: Path) -> SchedulerState:
        try:
            data = json.loads(path.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            return cls()
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        state = cls(**known)
        state.running = False  # a run can't survive a restart
        return state

    def save(self, path: Path) -> None:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(self), indent=2))
        tmp.replace(path)


class Scheduler:
    """Runs the sync on a schedule and exposes health."""

    def __init__(
        self,
        *,
        state_path: Path,
        tz: str,
        at: str,
        days: str,
        catch_up: bool,
        timeout_hours: float,
        retries: int,
        retry_wait_secs: float,
        command: list[str] | None = None,
    ) -> None:
        self.tz = ZoneInfo(tz)
        self.at = parse_time(at)
        self.days = parse_days(days)
        self.catch_up = catch_up
        self.timeout_secs = timeout_hours * 3600
        self.retries = retries
        self.retry_wait_secs = retry_wait_secs
        self.command = command or [sys.executable, "-m", "market_data.cli", "sync"]
        self.state_path = state_path
        self.state = SchedulerState.load(state_path)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._proc: subprocess.Popen[bytes] | None = None

    # ── state ────────────────────────────────────────────────────────────
    def _now(self) -> datetime:
        return datetime.now(self.tz)

    def _update(self, **changes: object) -> None:
        with self._lock:
            for key, value in changes.items():
                setattr(self.state, key, value)
            self.state.save(self.state_path)

    def health(self) -> tuple[int, dict]:
        """Return (HTTP status, body). Unhealthy only if the last run failed every retry."""
        with self._lock:
            body = asdict(self.state)
        healthy = body["last_result"] != "failed"
        body["status"] = "ok" if healthy else "failing"
        return (200 if healthy else 503), body

    # ── run ──────────────────────────────────────────────────────────────
    def _run_once(self) -> tuple[bool, str | None]:
        logger.info("Starting sync: %s", " ".join(self.command))
        self._proc = subprocess.Popen(self.command)  # output goes to container logs
        try:
            code = self._proc.wait(timeout=self.timeout_secs)
        except subprocess.TimeoutExpired:
            self._proc.kill()
            self._proc.wait()
            return False, f"timed out after {self.timeout_secs / 3600:g}h"
        finally:
            self._proc = None
        if self._stop.is_set():
            return False, "interrupted by shutdown"
        return code == 0, None if code == 0 else f"exit code {code}"

    def run_sync(self) -> None:
        """Run the sync with retries and record the outcome."""
        self._update(running=True, last_attempt=self._now().isoformat())
        ok, error = False, None
        for attempt in range(1, self.retries + 2):
            ok, error = self._run_once()
            if ok or self._stop.is_set():
                break
            if attempt <= self.retries:
                logger.warning(
                    "Sync failed (%s); retry %d/%d in %.0fs",
                    error, attempt, self.retries, self.retry_wait_secs,
                )
                if self._stop.wait(self.retry_wait_secs):
                    break
        if ok:
            self._update(
                running=False, last_result="success", last_error=None,
                last_success=self._now().isoformat(),
            )
            logger.info("Sync succeeded")
            ping_healthchecks(0)
        elif self._stop.is_set():
            self._update(running=False)  # shutdown: don't mark as failed
        else:
            self._update(running=False, last_result="failed", last_error=error)
            logger.error("Sync failed after %d attempt(s): %s", self.retries + 1, error)
            ping_healthchecks(1)

    def _missed_last_slot(self) -> bool:
        if not self.state.last_success:
            return True
        last_ok = datetime.fromisoformat(self.state.last_success)
        return last_ok < previous_slot(self._now(), self.at, self.days)

    def loop(self) -> None:
        """Main loop: optional catch-up, then sleep until each scheduled slot."""
        if self.catch_up and self._missed_last_slot():
            logger.info("Most recent scheduled sync was missed — running catch-up now")
            self.run_sync()
        while not self._stop.is_set():
            nxt = next_slot(self._now(), self.at, self.days)
            self._update(next_run=nxt.isoformat())
            logger.info("Next sync at %s", nxt.isoformat())
            # Sleep in chunks so clock changes / long sleeps stay accurate.
            while not self._stop.is_set():
                remaining = (nxt - self._now()).total_seconds()
                if remaining <= 0:
                    break
                self._stop.wait(min(remaining, 300))
            if not self._stop.is_set():
                self.run_sync()

    def stop(self, *_: object) -> None:
        logger.info("Shutdown requested")
        self._stop.set()
        proc = self._proc
        if proc is not None and proc.poll() is None:
            proc.terminate()


def _make_handler(scheduler: Scheduler) -> type[BaseHTTPRequestHandler]:
    class HealthHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            if self.path.rstrip("/") != "/health":
                self.send_error(404)
                return
            status, body = scheduler.health()
            payload = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *_: object) -> None:  # silence per-request logs
            pass

    return HealthHandler


def serve(scheduler: Scheduler, port: int) -> None:
    """Run the health server in a thread and the scheduler loop in the foreground."""
    server = ThreadingHTTPServer(("0.0.0.0", port), _make_handler(scheduler))  # noqa: S104
    threading.Thread(target=server.serve_forever, daemon=True).start()
    logger.info("Health endpoint listening on :%d/health", port)

    signal.signal(signal.SIGTERM, scheduler.stop)
    signal.signal(signal.SIGINT, scheduler.stop)
    try:
        scheduler.loop()
    finally:
        server.shutdown()
