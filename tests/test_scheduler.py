"""Tests for the in-container scheduler."""

from __future__ import annotations

import io
import json
import sys
import urllib.error
import urllib.request
from datetime import datetime, time
from http.server import ThreadingHTTPServer
from threading import Thread
from zoneinfo import ZoneInfo

import pytest

from market_data.scheduler import (
    Scheduler,
    SchedulerState,
    _make_handler,
    next_slot,
    parse_days,
    parse_time,
    previous_slot,
)

IST = ZoneInfo("Asia/Kolkata")
TUE_SAT = {1, 2, 3, 4, 5}


def _sched(tmp_path, command, **kw):
    defaults = dict(
        state_path=tmp_path / "state.json", tz="Asia/Kolkata", at="06:30",
        days="tue,wed,thu,fri,sat", catch_up=True, timeout_hours=1,
        retries=0, retry_wait_secs=0, command=command,
    )
    defaults.update(kw)
    return Scheduler(**defaults)


OK = [sys.executable, "-c", "pass"]
FAIL = [sys.executable, "-c", "raise SystemExit(3)"]


class TestParsing:
    def test_days(self):
        assert parse_days("tue, Wed,thursday,fri,SAT") == TUE_SAT

    def test_days_invalid(self):
        with pytest.raises(ValueError):
            parse_days("tue,funday")
        with pytest.raises(ValueError):
            parse_days(" , ")

    def test_time(self):
        assert parse_time("06:30") == time(6, 30)
        with pytest.raises(ValueError):
            parse_time("6.30")


class TestSlots:
    def test_next_same_day_before_time(self):
        now = datetime(2026, 12, 8, 5, 0, tzinfo=IST)  # Tue 05:00
        assert next_slot(now, time(6, 30), TUE_SAT) == datetime(2026, 12, 8, 6, 30, tzinfo=IST)

    def test_next_skips_sun_mon(self):
        now = datetime(2026, 12, 5, 7, 0, tzinfo=IST)  # Sat after the run
        assert next_slot(now, time(6, 30), TUE_SAT) == datetime(2026, 12, 8, 6, 30, tzinfo=IST)

    def test_next_strictly_after(self):
        now = datetime(2026, 12, 8, 6, 30, tzinfo=IST)
        assert next_slot(now, time(6, 30), TUE_SAT).day == 9

    def test_previous_over_weekend(self):
        now = datetime(2026, 12, 7, 12, 0, tzinfo=IST)  # Mon
        assert previous_slot(now, time(6, 30), TUE_SAT) == datetime(2026, 12, 5, 6, 30, tzinfo=IST)


class TestRuns:
    @pytest.mark.parametrize(("command", "status"), [(OK, 0), (FAIL, 1)])
    def test_result_is_reported(self, tmp_path, monkeypatch, command, status):
        urls = []
        monkeypatch.setenv("HC_PING_KEY", "key")
        monkeypatch.setattr(
            "market_data.scheduler.urllib.request.urlopen",
            lambda url, timeout: urls.append(url) or io.BytesIO(),
        )
        _sched(tmp_path, command, retries=1).run_sync()
        assert urls == [f"https://hc-ping.com/key/market-data-sync/{status}"]

    def test_success_persists_state(self, tmp_path):
        s = _sched(tmp_path, OK)
        s.run_sync()
        saved = json.loads((tmp_path / "state.json").read_text())
        assert saved["last_result"] == "success"
        assert saved["last_success"] is not None
        assert s.health()[0] == 200

    def test_failure_after_retries_is_unhealthy(self, tmp_path):
        s = _sched(tmp_path, FAIL, retries=1)
        s.run_sync()
        code, body = s.health()
        assert code == 503
        assert body["last_error"] == "exit code 3"

    def test_timeout(self, tmp_path):
        s = _sched(tmp_path, [sys.executable, "-c", "import time; time.sleep(30)"],
                   timeout_hours=0.5 / 3600)
        s.run_sync()
        assert "timed out" in s.state.last_error

    def test_catch_up_when_never_run(self, tmp_path):
        assert _sched(tmp_path, OK)._missed_last_slot()

    def test_no_catch_up_after_recent_success(self, tmp_path):
        SchedulerState(last_success=datetime.now(IST).isoformat()).save(tmp_path / "state.json")
        assert not _sched(tmp_path, OK)._missed_last_slot()

    def test_state_load_resets_running(self, tmp_path):
        SchedulerState(running=True).save(tmp_path / "state.json")
        assert SchedulerState.load(tmp_path / "state.json").running is False


def test_health_endpoint(tmp_path):
    s = _sched(tmp_path, OK)
    server = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(s))
    Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health") as resp:
            assert resp.status == 200
            assert json.loads(resp.read())["status"] == "ok"
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(f"http://127.0.0.1:{port}/nope")
    finally:
        server.shutdown()
