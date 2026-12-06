"""Tests for the DuckDB catalog (real database, no mocks)."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pytest

from market_data.storage.catalog import DuckDBCatalog


@pytest.fixture
def catalog(tmp_path: Path):
    cat = DuckDBCatalog(db_path=tmp_path / "catalog.duckdb")
    yield cat
    cat.close()


class TestEnsureAssets:
    """A fresh catalog must be able to log downloads once assets are ensured.

    Regression: on a new server, discovery was skipped (universe pulled from
    Hugging Face), the assets table stayed empty, and logging the first
    download violated download_log's foreign key, failing the whole sync.
    """

    def test_fresh_catalog_rejects_unknown_symbol(self, catalog, sample_equity):
        with pytest.raises(duckdb.ConstraintException):
            catalog.log_download(symbol=sample_equity.symbol, rows_downloaded=1)

    def test_ensure_assets_allows_logging(self, catalog, sample_equity, sample_index):
        added = catalog.ensure_assets([sample_equity, sample_index])

        assert added == 2
        catalog.log_download(symbol=sample_equity.symbol, rows_downloaded=1)
        catalog.log_validation(
            symbol=sample_index.symbol, check_name="duplicates", status="PASSED"
        )
        assert len(catalog.get_download_history(sample_equity.symbol)) == 1

    def test_ensure_assets_only_adds_missing(self, catalog, sample_equity, sample_index):
        catalog.ensure_assets([sample_equity])

        assert catalog.ensure_assets([sample_equity, sample_index]) == 1
        assert catalog.ensure_assets([sample_equity, sample_index]) == 0
        assert catalog.count_assets() == 2
