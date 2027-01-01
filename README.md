# Options Bot Prototype

Collects daily stock and option data for the optionable US universe, scores it, and writes the
day's signals. It is a research and paper bot: it places no orders and holds no broker trading keys.
The evening Discord readout was retired on Nov 2, 2026 (the Watchlist bot in Tazmanian-Trader-Bot
replaced it), so today it only collects and scores.

## What runs, and when

| Job | Workflow | When | What it does |
|---|---|---|---|
| Data collection | `daily-collect.yml` | 4:45 PM ET weekdays (external timer, see `SCHEDULER_SETUP.md`), GitHub cron 21:30 UTC as a backup | `daily_collect.py` pulls daily bars, IV snapshots, earnings and VIX term data, then `signal_engine.py` writes `data/daily_signals.csv`, `data/regime_state.csv` and `data/signals.csv`. The job commits `data/`. |
| Health check | `health-check.yml` | 02:30 UTC Tue to Sat (evening ET) | `health_check.py` fails the run when the committed data is behind the last finished session, so GitHub emails you. Reads files only. |
| Tests | `tests.yml` | Every pull request | `python -m pytest tests -q`. No keys needed. |
| Replay | `replay.yml` | Manual | `replay_signals.py N` replays the five sleeves over the last N sessions with no lookahead and reports what each underlying did over its hold. |
| Backtests and research | `backtest-*.yml`, `feature-lab.yml` and others | Manual | One-off studies. |

`premarket.yml` and `readout-now.yml` are kept but disabled in practice.

## Secrets (repo Settings, Secrets and variables, Actions)

- `APCA_API_KEY_ID`, `APCA_API_SECRET_KEY`: Alpaca market data. The free plan is enough; daily
  SIP bars arrive about 15 minutes after the close, which is why runs treat a session as finished
  only 20 minutes after 4:00 PM ET.
- `FINNHUB_API_KEY`: earnings calendar.

Never commit keys. The bot has no trading keys and should not get any.

## Run it on your computer

```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt pytest
export APCA_API_KEY_ID=... APCA_API_SECRET_KEY=... FINNHUB_API_KEY=...
python daily_collect.py      # pulls data into data/
python signal_engine.py      # scores it
python health_check.py       # is data/ up to date?
python -m pytest tests -q    # tests, no keys or network needed
```

`BOT_NOW="2026-12-10 21:15"` makes the clock-aware scripts act as if it were that New York time.

## Notes on the data

- A run's data belongs to the last finished session (`last_finished_session` in `daily_collect.py`).
  A midday run drops today's still-forming candle, and since Dec 11, 2026 it also skips IV snapshots.
- Before Dec 11, 2026, IV snapshots were dated by the UTC calendar day. Late evening runs were saved
  under the next day (some Saturdays and Thanksgiving appear in `data/iv_snapshots.csv`), and days
  with a morning run hold two sets of quotes. The IV rank in `daily_signals.csv` counts those extra
  days, which only matters while it stays a logged diagnostic.
- `data/collector_run_log.csv` has one row per run, with row counts and a sample of errors.
  Most errors are option contracts with no usable bid or ask, which is normal.
