"""Run from the repo root: python -m pytest tests -q   (no network, no keys)."""
import os
import sys
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import health_check as H  # noqa: E402
from lib.market_clock import ET  # noqa: E402


def test_expected_session_waits_for_the_evening_run():
    assert H.expected_session(datetime(2026, 12, 10, 19, 0, tzinfo=ET)) == "2026-12-09"   # run not due yet
    assert H.expected_session(datetime(2026, 12, 10, 21, 15, tzinfo=ET)) == "2026-12-10"
    assert H.expected_session(datetime(2026, 12, 12, 9, 0, tzinfo=ET)) == "2026-12-11"    # Saturday
    assert H.expected_session(datetime(2026, 11, 26, 21, 0, tzinfo=ET)) == "2026-11-25"   # Thanksgiving


def test_stale_and_missing_files_are_reported(tmp_path):
    fresh = tmp_path / "fresh.csv"
    fresh.write_text("date,x\n2026-12-09,1\n2026-12-10,2\n")
    stale = tmp_path / "stale.csv"
    stale.write_text("snapshot_date,x\n2026-12-08,1\n")
    files = [("Fresh", str(fresh), "date"), ("Stale", str(stale), "snapshot_date"),
             ("Gone", str(tmp_path / "nope.csv"), "date")]
    problems = H.check_dated_files("2026-12-10", files)
    assert len(problems) == 2
    assert "Stale: newest date is 2026-12-08" in problems[0]
    assert problems[1].startswith("Gone: no dates found")


def test_run_log_must_be_after_the_close_and_write_bars(tmp_path):
    log = tmp_path / "log.csv"
    log.write_text("run_started_utc,bar_rows_this_run,error_count\n"
                   "2026-12-10T09:51:57+00:00,797474,889\n")          # morning run: before the Dec 10 close
    assert "before the 2026-12-10 close" in H.check_run_log("2026-12-10", str(log))[0]
    log.write_text("run_started_utc,bar_rows_this_run,error_count\n"
                   "2026-12-10T21:46:36+00:00,0,5\n")
    assert H.check_run_log("2026-12-10", str(log)) == ["Run log: the last run wrote no stock bars"]
    log.write_text("run_started_utc,bar_rows_this_run,error_count\n"
                   "2026-12-10T21:46:36+00:00,800509,770\n")
    assert H.check_run_log("2026-12-10", str(log)) == []
