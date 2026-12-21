"""
Always-on paper-trading worker — runs the autonomous desk independently of Streamlit.
=====================================================================================

Why this exists
---------------
Streamlit Community Cloud puts apps to sleep when nobody is connected, so a pure
Streamlit app can only execute stop-loss / take-profit while someone has the page open.
This worker runs 24/7 in a terminal (or on any always-on machine / free worker host)
and keeps managing the portfolio even when the Streamlit UI is asleep.

What it does every tick (default: 20 seconds)
---------------------------------------------
1. Fetches live prices for open positions (1-minute intraday bars, daily-close fallback)
2. Executes STOP LOSS / TAKE PROFIT automatically and appends to closed_trades.csv
3. Updates positions.csv, records throttled equity snapshots and worker_heartbeat.json
4. When an Auto-Pilot cycle is due (per data/auto_state.json): runs the full
   Scanner -> Analyst -> Risk Manager -> Trader cycle to open new paper trades

Usage
-----
    python worker.py                 # loop forever (Ctrl+C to stop)
    python worker.py --once          # one live monitor tick only, then exit
    python worker.py --cycle         # one full agent cycle now, then exit
    python worker.py --tick 15       # price check every 15 seconds
    python worker.py --no-scan       # only manage exits, never open new positions

Run it on the SAME machine as the Streamlit app (`streamlit run app.py`) so both
share the same data/ folder. All money and trades are fictional.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import datetime, timedelta

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import app as core  # noqa: E402  (shared engine: pricing, SL/TP, auto cycle)

LOG_FILE = os.path.join(core.DATA_DIR, "worker.log")


def log(msg: str):
    line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    try:
        print(line, flush=True)
    except Exception:
        pass
    try:
        core.ensure_dir()
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass


def _capital(settings: dict) -> float:
    try:
        return float(settings.get("capital", 10000.0) or 10000.0)
    except Exception:
        return 10000.0


def _cycle_due(settings: dict) -> bool:
    if not settings.get("enabled", True):
        return False
    last_run = settings.get("last_run")
    if not last_run:
        return True
    try:
        last_dt = datetime.fromisoformat(str(last_run))
    except Exception:
        return True
    try:
        interval = int(settings.get("interval_min", 60))
    except Exception:
        interval = 60
    return (datetime.now() - last_dt) >= timedelta(minutes=interval)


def monitor_tick(tick_seconds: int) -> dict:
    """One live price check + SL/TP pass over open positions."""
    settings = core.load_auto_state()
    result = core.monitor_positions(capital=_capital(settings), live=True)
    if not result.get("busy"):
        for line in result.get("logs", []):
            log(line)
    core.save_worker_heartbeat(tick_seconds, extra={
        "open_positions": result.get("remaining", 0),
        "equity": (result.get("equity") or {}).get("equity"),
        "last_mode": "monitor",
    })
    return result


def run_cycle(tick_seconds: int = 20) -> dict:
    """Run one full autonomous cycle (scan -> analyze -> validate -> trade -> manage exits)."""
    settings = core.load_auto_state()
    report = core.auto_cycle(settings, capital=_capital(settings))
    if report.get("busy"):
        log("⏳ Cycle skipped — engine busy (Streamlit is running a cycle)")
        return report
    log(f"🤖 Full cycle done — scanned {report.get('scanned', 0)}/{report.get('universe', 0)}, "
        f"opened {len(report.get('opened', []))}, closed {len(report.get('closed', []))}, "
        f"equity ${(report.get('equity') or {}).get('equity', 0):,.2f}")
    for line in report.get("logs", []):
        log("   " + line)
    core.save_worker_heartbeat(tick_seconds, extra={
        "open_positions": report.get("positions", 0),
        "equity": (report.get("equity") or {}).get("equity"),
        "last_mode": "cycle",
    })
    return report


def main():
    parser = argparse.ArgumentParser(description="Always-on paper-trading worker (fictional money only)")
    parser.add_argument("--tick", type=int, default=20, help="Seconds between live price checks (default 20)")
    parser.add_argument("--once", action="store_true", help="Run one live monitor tick and exit")
    parser.add_argument("--cycle", action="store_true", help="Run one full agent cycle now and exit")
    parser.add_argument("--no-scan", action="store_true", help="Only manage exits — never open new positions")
    args = parser.parse_args()
    tick_seconds = max(5, int(args.tick))

    core.ensure_dir()
    try:
        core.refresh_universe()
    except Exception:
        pass

    if args.cycle:
        rep = run_cycle(tick_seconds)
        print(f"scanned={rep.get('scanned', 0)} opened={len(rep.get('opened', []))} "
              f"closed={len(rep.get('closed', []))}")
        return
    if args.once:
        res = monitor_tick(tick_seconds)
        print(f"at={res.get('at')} open={res.get('remaining', 0)} closed={len(res.get('closed', []))}")
        return

    log(f"🚀 Worker started — live SL/TP check every {tick_seconds}s"
        + (" · auto-scanning new trades ON" if not args.no_scan else " · auto-scanning OFF"))
    last_universe_refresh = time.time()
    while True:
        try:
            res = monitor_tick(tick_seconds)

            if not args.no_scan:
                settings = core.load_auto_state()
                if _cycle_due(settings):
                    log("⏰ Auto-Pilot cycle due — running full scan ...")
                    run_cycle(tick_seconds)

            if time.time() - last_universe_refresh > 86400:
                core.refresh_universe(force=True)
                last_universe_refresh = time.time()

        except KeyboardInterrupt:
            log("🛑 Worker stopped by user")
            break
        except Exception as exc:
            log(f"⚠️ Worker error: {type(exc).__name__}: {exc}")

        try:
            time.sleep(tick_seconds)
        except KeyboardInterrupt:
            log("🛑 Worker stopped by user")
            break


if __name__ == "__main__":
    main()
