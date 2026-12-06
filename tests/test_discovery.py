"""Tests for the curated asset universe (no network)."""

from __future__ import annotations

import pytest

from market_data.assets.discovery import AssetDiscovery
from market_data.assets.models import AssetInfo, AssetType, Exchange


@pytest.fixture
def universe(monkeypatch) -> list[AssetInfo]:
    """discover_all() with the NSE CSV replaced by the offline seed list."""
    discovery = AssetDiscovery()
    monkeypatch.setattr(discovery, "discover_nse_equities", discovery._nse_seed_list)
    return discovery.discover_all()


def test_no_two_assets_share_a_storage_file(universe):
    keys = [(a.asset_type.value, a.safe_filename) for a in universe]
    assert len(keys) == len(set(keys))


def test_no_bse_equities(universe):
    """BSE stocks shared files with their NSE listings and mixed the data."""
    assert AssetDiscovery().discover_bse_equities() == []
    assert not [a for a in universe if a.asset_type == AssetType.EQUITY
                and a.exchange == Exchange.BSE]


def test_index_tickers_are_unique():
    tickers = [a.yfinance_ticker for a in AssetDiscovery().discover_indices()]
    assert len(tickers) == len(set(tickers))


def test_fixed_tickers():
    idx = {a.symbol: a.yfinance_ticker for a in AssetDiscovery().discover_indices()}
    assert idx["NIFTY NEXT 50"] == "^NSMIDCP"
    assert idx["NIFTY MIDCAP 50"] == "^NSEMDCP50"
    assert idx["NIFTY FIN SERVICE"] == "NIFTY_FIN_SERVICE.NS"
    for dropped in ("NIFTY MIDCAP 100", "NIFTY CPSE", "NIFTY PVT BANK", "NIFTY GROWSECT 15",
                    "NIFTY SMLCAP 50", "NIFTY SMLCAP 100"):
        assert dropped not in idx

    etfs = {a.symbol for a in AssetDiscovery().discover_etfs()}
    assert {"INFRABEES", "GROWWEV", "COMMOIETF"} <= etfs
    assert not {"INFRAETF", "HABORETF", "COMMOETF"} & etfs


def test_dedupe_keeps_first_listing():
    nse = AssetInfo(symbol="RVNL", exchange=Exchange.NSE)
    bse = AssetInfo(symbol="RVNL", exchange=Exchange.BSE)
    other = AssetInfo(symbol="RVNL", asset_type=AssetType.ETF)  # different folder: allowed

    kept = AssetDiscovery._dedupe_storage_keys([nse, bse, other])

    assert kept == [nse, other]
