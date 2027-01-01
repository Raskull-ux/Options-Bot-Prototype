"""Run from the repo root: python -m pytest tests -q   (no network, no keys)."""
import os
import sys
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import daily_collect as D  # noqa: E402
from lib.market_clock import ET  # noqa: E402


def bars(*days):
    return [{"t": f"{d}T05:00:00Z", "o": 1, "h": 1, "l": 1, "c": 1, "v": 1} for d in days]


def test_midday_run_ignores_todays_candle():
    # Dec 2 2026, 11:55 AM ET: the late backup run that actually happened
    last = D.last_finished_session(None, datetime(2026, 12, 2, 11, 55, tzinfo=ET))
    assert last == "2026-12-01"
    out, n = D.drop_unfinished_bars({"AAPL": bars("2026-11-30", "2026-12-01", "2026-12-02")}, last)
    assert n == 1 and out["AAPL"][-1]["t"].startswith("2026-12-01")


def test_evening_run_keeps_todays_candle():
    assert D.last_finished_session(None, datetime(2026, 12, 2, 16, 46, tzinfo=ET)) == "2026-12-02"


def test_just_after_the_bell_waits_for_the_delayed_close():
    assert D.last_finished_session(None, datetime(2026, 12, 2, 16, 10, tzinfo=ET)) == "2026-12-01"


def test_holiday_and_weekend_fall_back_to_last_session():
    assert D.last_finished_session(None, datetime(2026, 11, 26, 18, 0, tzinfo=ET)) == "2026-11-25"   # Thanksgiving
    assert D.last_finished_session(None, datetime(2026, 12, 6, 12, 0, tzinfo=ET)) == "2026-12-04"    # Sunday


def test_symbol_with_only_todays_bar_is_dropped():
    out, n = D.drop_unfinished_bars({"NEW": bars("2026-12-02")}, "2026-12-01")
    assert out == {} and n == 1
