# Indian Market Data Platform

Market data ingestion platform for Indian financial markets, built for backtesting, quantitative research and AI/ML work. It collects daily OHLCV history from Yahoo Finance and publishes it as Parquet files to the Hugging Face dataset [`vishnun0027/indian-market-historical-ohlcv`](https://huggingface.co/datasets/vishnun0027/indian-market-historical-ohlcv).

## Features

- **Asset discovery**: NSE equities, NSE and BSE indices, ETFs, commodities and forex pairs
- **Incremental download**: resumes from each asset's last date, with parallel workers, rate limiting and automatic slow-down when Yahoo throttles
- **Parquet storage** with a DuckDB metadata catalog
- **Validation**: duplicates, OHLC consistency, missing values, volume anomalies, trading-day gaps
- **Hugging Face sync**: each run pulls the dataset, updates it and pushes it back
- **Scheduler**: a long-running Docker service that runs the sync on a fixed schedule and serves `/health`

## How it works

Hugging Face is where the data lives. The server keeps only a working copy.

```
market-data schedule            (Docker service, restart: unless-stopped)
 ├─ GET /health                 (internal port 8080, never published)
 └─ at SYNC_TIME on SYNC_DAYS → market-data sync
      1. pull   dataset from Hugging Face → /app/data
                (skipped when the local copy is already at the latest commit)
      2. discover asset universe (only when older than DISCOVER_MAX_AGE_DAYS, default 7)
      3. download new bars since each asset's last date (yfinance)
      4. validate
      5. push   /app/data → Hugging Face (logs and *.duckdb excluded)
```

The server records which Hugging Face commit its local copy matches (`.hf_sync_state.json`). The next run compares that with the latest commit: if they match, which is normal when this server made the last push, the pull is skipped. Otherwise it pulls that exact commit. Every push is **conditional** on that commit: if anything else pushed in between, the push is rejected instead of overwriting the other data, and the scheduler's retry pulls first. Use `--force-pull` to re-download anyway.

A server can be rebuilt with no data and lose nothing that matters: with no local copy, the first run pulls everything. The only things kept only on the server are the DuckDB catalog (download and validation history), `scheduler_state.json` and `.hf_sync_state.json`.

### Schedule

| Setting | Default | Why |
|---|---|---|
| `SYNC_TIMEZONE` | `Asia/Kolkata` | The schedule is set in an explicit time zone, so it doesn't depend on the server's clock zone |
| `SYNC_TIME` | `06:30` | Before NSE opens (09:15 IST), so the previous day's bar is final and the run never overlaps market hours |
| `SYNC_DAYS` | `tue,wed,thu,fri,sat` | The morning after each trading day (Mon–Fri) |
| `SYNC_CATCH_UP` | `true` | On start, run immediately if the most recent scheduled run was missed |
| `SYNC_RETRIES` / `SYNC_RETRY_WAIT_SECS` | `2` / `300` | Retry failed runs without hammering yfinance |
| `SYNC_TIMEOUT_HOURS` | `2` | A daily run takes about 25 min; a first run on an empty server about 1.5 h. A stuck run is stopped and retried |

The container sets `TZ=Asia/Kolkata`, so "today" in the downloader is the Indian date. The download end date is exclusive, so each run fetches bars up to and including the previous day.

`/health` returns `200` while the scheduler is healthy. It returns `503` if the last run failed on every attempt, and the response includes `last_success`, `last_error` and `next_run`.

## Production deployment

Target: Oracle Cloud VM.Standard.A1.Flex (ARM64), Ubuntu 24.04. Docker, Compose, git and Docker log rotation are already set up on the server, and the deploy user runs `docker` without sudo. The image builds natively for `linux/arm64`.

This is a background worker. It only makes outbound connections (Yahoo Finance, Hugging Face), so it **publishes no ports and needs no Cloudflare Tunnel route**. `/health` is reachable only inside the container and is used by the Docker healthcheck.

### First deploy

```bash
git clone <repo-url> ~/apps/market-data && cd ~/apps/market-data

cp .env.example .env && chmod 600 .env
nano .env                         # set HF_TOKEN (see "Secrets and .env management")

docker compose config --quiet     # checks the compose file and that .env exists
docker compose up -d --build
docker compose logs -f
```

The volume starts empty, so with `SYNC_CATCH_UP=true` the first start **runs a sync immediately**. It pulls about 280 MB from Hugging Face and then updates. That's a good end-to-end test, but **stop any other server that syncs to the same dataset first**, or two servers will push at once.

### Day-to-day commands

```bash
docker compose ps                                        # status, including health
docker inspect --format '{{json .State.Health}}' market-data | jq
docker compose logs -f --tail 200                        # live logs
docker compose exec market-data market-data status      # catalog summary
docker compose exec market-data market-data sync        # run a sync now (don't overlap a scheduled run)

git pull && docker compose up -d --build                 # deploy a new version
```

### Moving to a new server

1. Old server: `docker compose down`, or for the legacy systemd install `systemctl --user disable --now market-data-sync.timer`.
2. New server: follow **First deploy**. Hugging Face holds all the data.
3. Optional, to keep the download and validation history: copy the old `data/metadata/catalog.duckdb` into the volume before the first start:
   ```bash
   # runs as the container's app user, so the file gets the right owner
   docker compose run --rm -T --no-deps market-data \
     sh -c 'mkdir -p /app/data/metadata && cat > /app/data/metadata/catalog.duckdb' \
     < catalog.duckdb
   docker compose up -d
   ```

## Secrets and .env management

Only one value is secret, `HF_TOKEN`. Everything else in `.env` is configuration with safe defaults. `.env` is git-ignored and `.env.example` is the committed template.

**Recommended practice:**

1. **Use a scoped token per server.** Create a *fine-grained* Hugging Face token with write access to this dataset repo only, and name it after where it lives (e.g. `oci-market-data-prod`). Use a separate token on your laptop. If one leaks, you revoke that one without breaking the others.
2. **Keep the master copy in a vault.** Store the token in a password manager (Bitwarden or 1Password) or OCI Vault. The server's `.env` is a copy and can be regenerated from the vault at any time. Don't keep it only on the server.
3. **Lock down the file on the server.** `chmod 600 .env`, owned by the deploy user, in `~/apps/market-data/`. Only that user and root (or members of the `docker` group, which is root-equivalent) can read it.
4. **Never put the token** in git, in the image (`.dockerignore` excludes `.env`), in compose `environment:` entries, or in chat messages or tickets.
5. **Rotate it** when someone with access leaves, after any suspected leak, or about once a year:
   ```bash
   nano .env                 # paste the new HF_TOKEN
   docker compose up -d      # recreates the container; `restart` does NOT reload .env
   # check the next sync pushes, then revoke the old token on huggingface.co
   ```

## Local development

```bash
uv sync --extra dev
cp .env.example .env                 # HF_TOKEN only needed for pull/push

uv run market-data discover
uv run market-data download -s RELIANCE,TCS
uv run market-data validate
uv run market-data status
uv run market-data sync --skip-push  # full pipeline without publishing
uv run pytest
```

## CI

[`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs on every push to `main` and every pull request, on GitHub's ARM runners (the same architecture as production):

1. **Lint & test**: `uv sync --locked` (fails if `uv.lock` is out of date), `ruff check .`, `pytest`.
2. **Image**: builds the `linux/arm64` image, checks the native dependencies load, and starts the scheduler with fake credentials to confirm it reports healthy.

CI uses no secrets and deploys nothing. Deploys stay manual: `git pull && docker compose up -d --build` on the server, after CI is green.

## CLI commands

| Command | Description |
|---|---|
| `market-data discover` | Discover all supported assets |
| `market-data download` | Download historical OHLCV data (`--symbols`, `--type`, `--start`, `--end`, `--workers`) |
| `market-data validate` | Run data quality checks |
| `market-data clean` | Repair OHLC anomalies |
| `market-data status` | Show catalog summary |
| `market-data sync` | Full pipeline: pull → discover → download → validate → push (`--type`, `--skip-discover`, `--force-discover`, `--force-pull`, `--skip-validate`, `--skip-push`) |
| `market-data push-hf` | One-off push to Hugging Face |
| `market-data schedule` | Run `sync` on the schedule and serve `/health` (the container entrypoint) |

## Configuration reference

See [`.env.example`](.env.example) for every setting. The most important ones:

| Variable | Default | Description |
|---|---|---|
| `HF_TOKEN` | — | **Secret.** Fine-grained Hugging Face write token |
| `HF_REPO_ID` | `vishnun0027/indian-market-historical-ohlcv` | Dataset repo |
| `HF_PRIVATE` | `false` | Create the repo as private if it doesn't exist yet |
| `SYNC_*` | see [Schedule](#schedule) | Scheduler settings |
| `DISCOVER_MAX_AGE_DAYS` | `7` | Re-run asset discovery only when the universe is older than this (`0` = every run) |
| `MAX_WORKERS` | `4` | Parallel download threads |
| `RATE_LIMIT_PER_SECOND` | `2.0` | yfinance request rate |
| `BATCH_COOLDOWN_SIZE` / `_SECS` | `0` (off) / `30` | Optional: pause all workers after every N downloads |
| `DATA_DIR` | `./data` | Local runs only; always `/app/data` in Docker |

## Technology stack

Python 3.12, uv, yfinance, pandas, pyarrow, DuckDB, Pydantic, Typer, Rich, huggingface-hub, Docker Compose.
