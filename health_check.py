"""Health check: notices when the nightly data collection silently stopped.

The live job (daily-collect.yml) runs daily_collect.py and signal_engine.py and commits data/.
If GitHub skips the run, the external timer stops, a key expires or the collector writes nothing,
nothing tells you. This script reads the committed files and fails (exit 1) when any of them is
behind the last finished market session, so GitHub emails the repo owner about the failed run.

    python health_check.py            # check now
    BOT_NOW="2026-12-10 21:15" python health_check.py   # check as of a given New York time

It reads only files in the repo: no keys, no network, nothing posted anywhere.
"""
import os
import sys
from datetime import datetime, timedelta, timezone

import pandas as pd

import config
from lib.market_clock import ET, latest_closed_session, now_et

# The evening run is triggered at 4:45 PM ET and takes about an hour, so a session counts as
# "due" four hours after its close.
GRACE_AFTER_CLOSE = timedelta(hours=4)

DATED_FILES = [
    # (label, path, date column)
    ("Stock bars", config.BARS_FILE, "date"),
    ("Daily signals", config.DAILY_SIGNALS_FILE, "date"),
    ("Regime state", config.REGIME_STATE_FILE, "date"),
    ("IV snapshots", config.IV_SNAPSHOTS_FILE, "snapshot_date"),
]


def expected_session(now: datetime | None = None) -> str:
    """The latest session whose data should be committed by now."""
    now = now or now_et()
    return latest_closed_session(now - GRACE_AFTER_CLOSE).isoformat()


def latest_date(path: str, column: str) -> str | None:
    if not os.path.exists(path):
        return None
    try:
        dates = pd.read_csv(path, usecols=[column])[column].dropna().astype(str)
    except (ValueError, pd.errors.EmptyDataError):
        return None
    return dates.max() if len(dates) else None


def check_dated_files(session: str, files=DATED_FILES) -> list[str]:
    problems = []
    for label, path, column in files:
        last = latest_date(path, column)
        if last is None:
            problems.append(f"{label}: no dates found in {path}")
        elif last[:10] < session:
            problems.append(f"{label}: newest date is {last[:10]}, expected {session}")
    return problems


def check_run_log(session: str, path: str = config.RUN_LOG_FILE) -> list[str]:
    """The last collector run must have started after the session's close and written bars."""
    if not os.path.exists(path):
        return [f"Run log: {path} is missing"]
    log = pd.read_csv(path, usecols=lambda c: c in {"run_started_utc", "bar_rows_this_run", "error_count"})
    if log.empty:
        return ["Run log: no runs recorded"]
    last = log.iloc[-1]
    started = pd.to_datetime(last["run_started_utc"], utc=True)
    close = datetime.fromisoformat(f"{session}T16:00").replace(tzinfo=ET).astimezone(timezone.utc)
    problems = []
    if started < close:
        problems.append(f"Run log: last run started {started:%Y-%m-%d %H:%M} UTC, before the {session} close")
    if int(last.get("bar_rows_this_run", 0) or 0) == 0:
        problems.append("Run log: the last run wrote no stock bars")
    return problems


def run(now: datetime | None = None) -> list[str]:
    session = expected_session(now)
    return check_dated_files(session) + check_run_log(session)


def main() -> int:
    now = now_et()
    session = expected_session(now)
    problems = run(now)
    lines = [f"Options bot health check, {now:%a %b %d %I:%M %p} ET, expecting data for {session}", ""]
    lines += [f"- {p}" for p in problems] or ["- All good"]
    report = "\n".join(lines)
    print(report)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a") as fh:
            fh.write(report + "\n")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
