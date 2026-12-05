"""HuggingFace Hub integration for dataset sync.

Handles pulling existing datasets from HuggingFace, pushing updated
Parquet files, and generating dataset cards with schema documentation.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download
from huggingface_hub.utils import RepositoryNotFoundError

logger = logging.getLogger("market_data.huggingface")

# Subdirectories that contain Parquet data files
_DATA_SUBDIRS = ("stocks", "indices", "etfs", "commodities", "forex")

# Files/dirs within data/ that should be synced to HuggingFace
_SYNC_SUBDIRS = _DATA_SUBDIRS + ("metadata",)

# Local-only file recording which remote commit the local copy matches
_STATE_FILE = ".hf_sync_state.json"

# Server-local files that must never be published (and are removed from the
# repo if an older version pushed them)
_LOCAL_ONLY_FILES = (_STATE_FILE, "scheduler_state.json")


class HuggingFaceSync:
    """Sync local Parquet data with a HuggingFace dataset repository.

    Args:
        repo_id: HuggingFace dataset repository (e.g. "username/indian-market-data").
        token: HuggingFace write-access token.
        private: Whether the repo should be private.
    """

    def __init__(self, repo_id: str, token: str, private: bool = False) -> None:
        if not repo_id:
            msg = "HuggingFace repo_id is required. Set HF_REPO_ID in your .env or pass --repo-id."
            raise ValueError(msg)
        if not token:
            msg = "HuggingFace token is required. Set HF_TOKEN in your .env or as a GitHub secret."
            raise ValueError(msg)

        self._repo_id = repo_id
        self._token = token
        self._private = private
        self._api = HfApi(token=token)

    @property
    def repo_id(self) -> str:
        return self._repo_id

    # ------------------------------------------------------------------
    # Repository management
    # ------------------------------------------------------------------
    def ensure_repo(self) -> str:
        """Create the HuggingFace dataset repo if it doesn't exist.

        Returns:
            The repo URL.
        """
        try:
            info = self._api.repo_info(repo_id=self._repo_id, repo_type="dataset")
            logger.info("HuggingFace repo exists: %s", info.id)
            return f"https://huggingface.co/datasets/{self._repo_id}"
        except RepositoryNotFoundError:
            logger.info(
                "Creating HuggingFace dataset repo: %s (private=%s)",
                self._repo_id, self._private,
            )
            url = self._api.create_repo(
                repo_id=self._repo_id,
                repo_type="dataset",
                private=self._private,
                exist_ok=True,
            )
            logger.info("Created repo: %s", url)
            return str(url)

    # ------------------------------------------------------------------
    # Pull
    # ------------------------------------------------------------------
    def pull_dataset(
        self,
        local_dir: Path,
        subdirs: list[str] | None = None,
        force: bool = False,
    ) -> Path:
        """Download the dataset from HuggingFace to a local directory.

        Only downloads Parquet files and metadata. If the repo doesn't
        exist yet, creates it and returns the empty local_dir.

        Args:
            local_dir: Local directory to download into.
            subdirs: Optional list of asset subdirectories to pull
                (e.g. ["forex", "indices"]). When None, pulls all data.
                Use this to limit the download to only the asset types
                you need, avoiding a full ~280 MB pull for partial syncs.
            force: Pull even if the local copy is already at the remote revision.

        Returns:
            Path to the local directory with downloaded data.
        """
        self.ensure_repo()

        # Skip the (slow, ~2,700-file) pull when the persistent local copy is
        # already at the remote head commit — the normal case on a server
        # that pushed the previous run itself.
        remote_sha = self._remote_sha()
        scope = sorted(subdirs) if subdirs else ["*"]
        if not force and self._is_up_to_date(local_dir, remote_sha, scope):
            logger.info(
                "Local data already at %s@%s — skipping pull",
                self._repo_id, remote_sha[:8],  # type: ignore[index]
            )
            return local_dir

        try:
            # Check if repo has any files
            files = self._api.list_repo_files(repo_id=self._repo_id, repo_type="dataset")
            if not files:
                logger.info("HuggingFace repo is empty — nothing to pull")
                return local_dir
        except RepositoryNotFoundError:
            logger.info("Repo not found during pull — will be created on push")
            return local_dir

        logger.info("Pulling dataset from %s → %s", self._repo_id, local_dir)

        # Build allow_patterns scoped to requested subdirs (or all if not specified)
        if subdirs:
            parquet_patterns = [f"{s}/*.parquet" for s in subdirs]
            logger.info("Pulling scoped subdirs: %s", subdirs)
        else:
            parquet_patterns = ["**/*.parquet"]

        allow_patterns = parquet_patterns + [
            "metadata/**",
            "README.md",
            "sync_status.json",
        ]

        snapshot_path = snapshot_download(
            repo_id=self._repo_id,
            repo_type="dataset",
            local_dir=str(local_dir),
            allow_patterns=allow_patterns,
            token=self._token,
            # Pin to the commit we checked, so the recorded state is exact
            **({"revision": remote_sha} if remote_sha else {}),
        )

        if remote_sha:
            self._write_state(local_dir, sha=remote_sha, scope=scope)
        logger.info("Pulled dataset to %s", snapshot_path)
        return Path(snapshot_path)

    # ------------------------------------------------------------------
    # Local sync state (which remote commit the local copy matches)
    # ------------------------------------------------------------------
    def _remote_sha(self) -> str | None:
        """Head commit of the remote dataset, or None if unknown."""
        try:
            sha = self._api.repo_info(repo_id=self._repo_id, repo_type="dataset").sha
        except RepositoryNotFoundError:
            return None
        return sha if isinstance(sha, str) and sha else None

    @staticmethod
    def _read_state(local_dir: Path) -> dict | None:
        try:
            return json.loads((local_dir / _STATE_FILE).read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            return None

    def _write_state(self, local_dir: Path, sha: str, scope: list[str]) -> None:
        state = {
            "repo_id": self._repo_id,
            "sha": sha,
            "scope": scope,
            "parquet_files": self._count_parquet(local_dir, scope),
            "updated_utc": datetime.now(UTC).isoformat(),
        }
        (local_dir / _STATE_FILE).write_text(json.dumps(state, indent=2))

    @staticmethod
    def _count_parquet(local_dir: Path, scope: list[str]) -> int:
        subdirs = _DATA_SUBDIRS if "*" in scope else scope
        return sum(len(list((local_dir / s).glob("*.parquet"))) for s in subdirs)

    def _is_up_to_date(self, local_dir: Path, remote_sha: str | None, scope: list[str]) -> bool:
        """True if the local copy matches remote_sha for every subdir in scope."""
        state = self._read_state(local_dir)
        if not remote_sha or not state:
            return False
        if state.get("repo_id") != self._repo_id or state.get("sha") != remote_sha:
            return False
        have = state.get("scope") or []
        if "*" not in have and ("*" in scope or not set(scope) <= set(have)):
            return False
        # Guard against files deleted locally since the state was written
        return self._count_parquet(local_dir, have) >= state.get("parquet_files", 0)

    # ------------------------------------------------------------------
    # Push
    # ------------------------------------------------------------------
    def push_dataset(
        self,
        local_dir: Path,
        commit_message: str | None = None,
    ) -> str:
        """Push local data directory to HuggingFace.

        Uploads all Parquet files, metadata, and the dataset card.

        Args:
            local_dir: Local data directory to upload.
            commit_message: Git commit message for the upload.

        Returns:
            The commit URL.
        """
        self.ensure_repo()

        if commit_message is None:
            now = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
            commit_message = f"Update market data — {now}"

        # Write sync status
        self._write_sync_status(local_dir)

        # Generate dataset card
        self._generate_dataset_card(local_dir)  # written into local_dir, uploaded below

        logger.info("Pushing dataset to %s ...", self._repo_id)

        # If we know which remote commit our local copy is based on, make the
        # push conditional on it: if anyone else pushed in between, the commit
        # is rejected instead of silently overwriting their data. The next run
        # then pulls their changes first.
        state = self._read_state(local_dir)
        parent = state.get("sha") if state and state.get("repo_id") == self._repo_id else None

        # Upload the data directory
        # We upload specific subdirectories to keep the repo clean
        commit_info = self._api.upload_folder(
            repo_id=self._repo_id,
            repo_type="dataset",
            folder_path=str(local_dir),
            commit_message=commit_message,
            ignore_patterns=[
                "logs/**",
                "**/*.duckdb",
                "**/*.duckdb.wal",
                "metadata/validation_report.parquet",
                ".huggingface/**",
                ".cache/**",
                *_LOCAL_ONLY_FILES,
            ],
            delete_patterns=list(_LOCAL_ONLY_FILES),
            **({"parent_commit": parent} if parent else {}),
        )

        # Our local copy now matches the new head commit
        new_sha = getattr(commit_info, "oid", None)
        if state and isinstance(new_sha, str) and new_sha:
            self._write_state(local_dir, sha=new_sha, scope=state.get("scope") or ["*"])

        logger.info("Pushed dataset: %s", commit_info)
        return str(commit_info)

    # ------------------------------------------------------------------
    # Sync status tracking
    # ------------------------------------------------------------------
    def _write_sync_status(self, local_dir: Path) -> Path:
        """Write a sync status JSON file with current statistics."""
        status = {
            "last_sync_utc": datetime.now(UTC).isoformat(),
            "repo_id": self._repo_id,
            "stats": self._collect_stats(local_dir),
        }

        status_path = local_dir / "sync_status.json"
        status_path.write_text(json.dumps(status, indent=2, default=str))
        logger.debug("Wrote sync status to %s", status_path)
        return status_path

    @staticmethod
    def _collect_stats(local_dir: Path) -> dict:
        """Collect statistics about the local data."""
        stats: dict = {
            "total_files": 0,
            "total_size_bytes": 0,
            "asset_types": {},
        }

        for subdir_name in _DATA_SUBDIRS:
            subdir = local_dir / subdir_name
            if not subdir.exists():
                continue
            files = list(subdir.glob("*.parquet"))
            size = sum(f.stat().st_size for f in files)
            stats["asset_types"][subdir_name] = {
                "files": len(files),
                "size_bytes": size,
            }
            stats["total_files"] += len(files)
            stats["total_size_bytes"] += size

        return stats

    # ------------------------------------------------------------------
    # Dataset card generation
    # ------------------------------------------------------------------
    def _generate_dataset_card(self, local_dir: Path) -> Path:
        """Generate a HuggingFace dataset card (README.md) from template."""
        stats = self._collect_stats(local_dir)
        now = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")

        # Build the asset types table
        asset_rows = ""
        for atype, info in stats.get("asset_types", {}).items():
            size_mb = info["size_bytes"] / (1024 * 1024)
            asset_rows += f"| {atype.title()} | {info['files']} | {size_mb:.1f} MB |\n"

        total_mb = stats["total_size_bytes"] / (1024 * 1024)

        card_content = f"""---
language:
- en
license: mit
tags:
- finance
- stock-market
- india
- nse
- bse
- time-series
- ohlcv
task_categories:
- time-series-forecasting
pretty_name: Indian Market Data (NSE/BSE)
size_categories:
- 1M<n<10M
configs:
- config_name: stocks
  data_files:
  - split: train
    path: stocks/*.parquet
- config_name: indices
  data_files:
  - split: train
    path: indices/*.parquet
- config_name: etfs
  data_files:
  - split: train
    path: etfs/*.parquet
- config_name: commodities
  data_files:
  - split: train
    path: commodities/*.parquet
- config_name: forex
  data_files:
  - split: train
    path: forex/*.parquet
---

# Indian Market Data (NSE/BSE)

Production-grade historical OHLCV dataset for Indian financial markets.
Auto-updated after each Indian trading day.

## Dataset Summary

| Metric | Value |
|--------|-------|
| Total Files | {stats['total_files']} |
| Total Size | {total_mb:.1f} MB |
| Last Updated | {now} |
| Update Frequency | Daily (weekdays) |
| Source | Yahoo Finance via yfinance |

### Asset Coverage

| Asset Type | Symbols | Size |
|-----------|---------|------|
{asset_rows}
## Schema

Each Parquet file contains daily OHLCV data with the following columns:

| Column | Type | Description |
|--------|------|-------------|
| `date` | `date32` | Trading date |
| `open` | `float64` | Opening price |
| `high` | `float64` | Day high |
| `low` | `float64` | Day low |
| `close` | `float64` | Closing price |
| `adj_close` | `float64` | Adjusted close (splits & dividends) |
| `volume` | `int64` | Trading volume |
| `dividends` | `float64` | Dividend amount |
| `stock_splits` | `float64` | Stock split ratio |
| `symbol` | `string` | Ticker symbol |

## Usage

```python
import pandas as pd

# Load a single stock
df = pd.read_parquet("hf://datasets/{self._repo_id}/stocks/RELIANCE.parquet")

# Load all stocks
from datasets import load_dataset
ds = load_dataset("{self._repo_id}", data_dir="stocks")
```

## File Structure

```
├── stocks/          # NSE/BSE equities (*.parquet)
├── indices/         # Market indices (*.parquet)
├── etfs/            # Exchange-traded funds (*.parquet)
├── commodities/     # Commodity futures (*.parquet)
├── forex/           # Currency pairs (*.parquet)
├── metadata/        # Asset universe & catalog
└── sync_status.json # Last sync timestamp & stats
```

## Data Quality

Each sync run validates data for:
- Duplicate dates
- OHLC consistency (High ≥ Low, bounds checks)
- Missing values
- Volume anomalies
- Trading day gaps

## License

MIT
"""
        card_path = local_dir / "README.md"
        card_path.write_text(card_content)
        logger.debug("Generated dataset card at %s", card_path)
        return card_path
