# Nightly walkthrough: what this bot does and how to read its output

Plain-language guide. Times are New York time. It describes the bot as it
runs once branch `fix/overnight-review-2026-12-11` (PR #2) is merged. This
bot is research only. It places no orders.

## What runs each trading day

The bot posts nothing to Discord. Its evening readout was retired on Nov 2,
when the Watchlist bot in the Trader Bot repo replaced it. It now only
collects data and scores it, once a night.

| When | Job | What it does |
|---|---|---|
| 4:45 PM (outside timer), 4:30 PM GitHub backup | Daily data collection | Pulls daily bars for about 2,800 stocks, option quotes for the top 150, earnings dates and VIX data, then writes the day's scores and any fired signals. Saves everything to the repo. |
| About 9:30 PM | Health check | Fails if tonight's bars, scores, market conditions or option quotes are missing. GitHub then emails a failure notice. |
| When started by hand | Replay | Replays the five signal types over the last N trading days with no peeking ahead, and shows what each stock did over its hold. |

Dates follow the trading day, not the calendar day. Bars from a session
that has not finished are dropped, and option quotes are saved under the
last finished session. IV snapshots are skipped while the market is open.

About 800 errors a night in the run log is normal. Almost all are option
contracts with no bid or ask.

## How to read the health check

| What you see | What it means | What to do |
|---|---|---|
| Health check run is green, no email | Tonight's data is all there | Nothing |
| GitHub email "Health check failed" | Tonight's data is behind | Open the Daily data collection run. Most often the timer did not fire or a key expired. |

Run it by hand any time: Actions tab, "Health check", Run workflow. Locally:
`python health_check.py`. It checks the newest dates in stock bars, daily
signals, market conditions and IV snapshots, and that the last run started
after the close and wrote bars. It allows 4 hours after the close before
calling tonight's data late.

## After merging PR #2

1. Right after: Actions tab, "Health check", Run workflow. It should finish green.
2. The next evening: the Daily data collection run finishes green, and the newest IV snapshot date matches that trading day.
3. If no failure email ever arrives when one is expected, check that GitHub notifications for Actions are on.

Nothing in the merge needs a new secret or key.

## Known limits

- Old IV snapshot rows stay as they are, because a morning and an evening run on the same day cannot be told apart.
