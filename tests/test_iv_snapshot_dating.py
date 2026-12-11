"""IV snapshots are dated by the last finished session, and are skipped while the market is open.

Run from the repo root: python -m pytest tests -q   (no network, no keys).
"""
import os
import sys
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import daily_collect as D  # noqa: E402
from lib.market_clock import ET  # noqa: E402


class FakeAlpaca:
    """Just enough of AlpacaClient for collect_iv_snapshots. No calendar, so the built-in holiday list is used."""

    def get_latest_trade_price(self, symbol, feed=None):
        return 100.0

    def get_option_contracts(self, symbol, min_dte=None, max_dte=None):
        return [
            {"symbol": f"SPY260116{t[0].upper()}{k:08d}", "expiration_date": "2026-01-16",
             "strike_price": str(k / 1000), "type": t}
            for k in (99000, 100000, 101000) for t in ("call", "put")
        ]

    def get_option_snapshots(self, symbol, feed=None, expiration_date=None, strike_gte=None, strike_lte=None):
        return {c["symbol"]: {"latestQuote": {"bp": 2.0, "ap": 2.2}} for c in self.get_option_contracts(symbol)}

    def _get(self, *a, **k):  # calendar lookup: pretend it is unavailable
        raise RuntimeError("offline")


def test_friday_night_run_is_dated_friday_not_saturday():
    # The Dec 4 evening run ran after 9 PM ET, which is already Saturday in UTC.
    last = D.last_finished_session(None, datetime(2026, 12, 4, 21, 58, tzinfo=ET))
    rows, errors = D.collect_iv_snapshots(FakeAlpaca(), ["SPY"], session_date=last)
    assert errors == []
    assert rows and {r["snapshot_date"] for r in rows} == {"2026-12-04"}
    assert {r["dte"] for r in rows} == {(datetime(2026, 1, 16) - datetime(2026, 12, 4)).days}


def test_thanksgiving_run_is_dated_the_day_before():
    last = D.last_finished_session(None, datetime(2026, 11, 26, 17, 0, tzinfo=ET))
    rows, _ = D.collect_iv_snapshots(FakeAlpaca(), ["SPY"], session_date=last)
    assert {r["snapshot_date"] for r in rows} == {"2026-11-25"}


def test_market_open_now():
    assert D.market_open_now(None, datetime(2026, 12, 2, 11, 55, tzinfo=ET)) is True      # midday backup run
    assert D.market_open_now(None, datetime(2026, 12, 2, 16, 10, tzinfo=ET)) is True      # close not settled yet
    assert D.market_open_now(None, datetime(2026, 12, 2, 16, 46, tzinfo=ET)) is False     # evening run
    assert D.market_open_now(None, datetime(2026, 12, 3, 4, 50, tzinfo=ET)) is False      # pre-dawn run
    assert D.market_open_now(None, datetime(2026, 12, 5, 12, 0, tzinfo=ET)) is False      # Saturday
    assert D.market_open_now(None, datetime(2026, 11, 26, 12, 0, tzinfo=ET)) is False     # Thanksgiving
