"""Tests for sync-pipeline helpers in the CLI."""

from __future__ import annotations

import os
import time

from market_data.cli import _universe_age_days


def test_universe_age_missing(tmp_path):
    assert _universe_age_days(tmp_path / "asset_universe.parquet") is None


def test_universe_age(tmp_path):
    p = tmp_path / "asset_universe.parquet"
    p.write_bytes(b"x")
    three_days_ago = time.time() - 3 * 86400
    os.utime(p, (three_days_ago, three_days_ago))
    assert 2.9 < _universe_age_days(p) < 3.1
