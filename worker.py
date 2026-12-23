"""
Always-on paper-trading worker — runs the autonomous desk independently of Streamlit.
=====================================================================================

Two ways to run it
------------------
1. **Cloud (recommended, PC can be off):** GitHub Actions runs
       python worker.py --cloud-loop
   in ~5.5-hour shifts (see `.github/workflows/worker.yml`). Each 5-minute tick pulls the shared
   state from the GitHub `data` branch, executes stop-loss / take-profit, runs a due Auto-Pilot
   cycle, then pushes the updated state back to the `data` branch. When a shift starts, the next
   shift is queued automatically, so the worker stays on 24/7 without depending on GitHub's
   heavily delayed cron scheduler. The Streamlit Cloud app reads the same branch, so history is
   always there without downloading anything. Nothing to keep switched on.

2. **Local (real-time, PC on):** `python worker.py` loops every 20 seconds, managing exits and
   running due Auto-Pilot cycles while the Streamlit app (`streamlit run app.py`) is open —
   or even when it is closed. Both share the same local `data/` folder. If a `GITHUB_TOKEN`
   env var is set, local changes are synced to the data branch too.

Why this exists
---------------
Streamlit Community Cloud puts apps to sleep when nobody is connected, so a pure Streamlit app
can only execute stop-loss / take-profit while someone has the page open. The worker runs the
same engine from a process that never sleeps.

What a tick does
----------------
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
    python worker.py --cloud-once    # one cloud tick: pull state -> SL/TP -> due cycle -> push
    python worker.py --cloud-loop    # cloud shift: one cloud tick every 5 min for --loop-minutes
    python worker.py --tick 15       # price check every 15 seconds
    python worker.py --no-scan       # only manage exits, never open new positions

All money and trades are fictional.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import datetime, timedelta, timezone

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import app as core  # noqa: E402  (shared engine: pricing, SL/TP, auto cycle)
import cloud_sync  # noqa: E402  (shared state sync with the GitHub data branch)

LOG_FILE = os.path.join(core.DATA_DIR, "worker.log")
HEARTBEAT_PUSH_INTERVAL_SEC = 900  # heartbeat-only commits throttled to ~15 min
_LAST_HEARTBEAT_PUSH = 0.0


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
    last_dt = core.parse_ts(last_run)
    if last_dt is None:
        return True
    try:
        interval = int(settings.get("interval_min", 60))
    except Exception:
        interval = 60
    elapsed = datetime.now(timezone.utc) - last_dt.astimezone(timezone.utc)
    return elapsed >= timedelta(minutes=interval)


def monitor_tick(tick_seconds: int, source: str = "local") -> dict:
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
        "source": source,
    }, sync=(source == "cloud"))
    return result


def run_cycle(tick_seconds: int = 20, source: str = "local") -> dict:
    """Run one full autonomous cycle (scan -> analyze -> validate -> trade -> manage exits)."""
    settings = core.load_auto_state()
    report = core.auto_cycle(settings, capital=_capital(settings))
    if report.get("busy"):
        log("⏳ Cycle skipped — engine busy (another cycle/tick is running)")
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
        "source": source,
    }, sync=(source == "cloud"))
    return report


def cloud_once(tick_seconds: int = 300, no_scan: bool = False) -> dict:
    """One cloud worker run: pull shared state -> SL/TP tick -> due Auto-Pilot cycle -> push."""
    cloud_sync.configure(source="cloud-worker")
    try:
        pulled = cloud_sync.pull(force=True)
        log(f"☁️ Cloud tick: pulled shared state (changed: {', '.join(pulled.get('changed', [])) or 'nothing new'})")
    except Exception as e:
        log(f"⚠️ Pull failed: {type(e).__name__}: {e}")

    tick = monitor_tick(tick_seconds, source="cloud")
    log(f"☁️ Price check: open={tick.get('remaining', 0)} closed={len(tick.get('closed', []))} "
        f"busy={tick.get('busy', False)}")

    cycle_done = False
    if not no_scan and core.strategy_upgrade_needed():
        log("Strategy upgrade pending - running Auto-Pilot cycle to migrate to v2 ...")
        try:
            run_cycle(tick_seconds, source="cloud")
            cycle_done = True
        except Exception as e:
            log(f"Cycle error: {type(e).__name__}: {e}")
    elif not no_scan:
        settings = core.load_auto_state()
        if _cycle_due(settings):
            log("⏰ Auto-Pilot cycle due — running full scan ...")
            try:
                run_cycle(tick_seconds, source="cloud")
                cycle_done = True
            except Exception as e:
                log(f"⚠️ Cycle error: {type(e).__name__}: {e}")
        else:
            log("✅ Auto-Pilot cycle not due yet — only managing exits this run")

    # Make sure the heartbeat is included in this run's commit. Push immediately whenever real
    # state changed (fills/exits/cycle/snapshot); otherwise throttle heartbeat-only commits.
    global _LAST_HEARTBEAT_PUSH
    cloud_sync.mark_dirty(core.WORKER_HEARTBEAT)
    dirty = cloud_sync.dirty_files()
    material = bool(dirty - {"worker_heartbeat.json"})
    now_ts = time.time()
    if material or (now_ts - _LAST_HEARTBEAT_PUSH) >= HEARTBEAT_PUSH_INTERVAL_SEC:
        pushed = cloud_sync.flush()
        if pushed.get("ok") and pushed.get("pushed"):
            _LAST_HEARTBEAT_PUSH = now_ts
    else:
        pushed = {"ok": True, "pushed": [], "throttled": True, "deferred": sorted(dirty)}
    if pushed.get("ok"):
        log(f"☁️ Pushed to shared state: {', '.join(pushed.get('pushed', [])) or 'nothing'}"
            + (" (heartbeat commit deferred)" if pushed.get("throttled") else ""))
    else:
        log(f"⚠️ Push skipped/failed: {pushed.get('reason') or pushed.get('error')}")
    return {"tick": tick, "cycle_done": cycle_done, "push": pushed}


def cloud_loop(total_minutes: int = 340, tick_seconds: int = 300, no_scan: bool = False) -> dict:
    """Run cloud_once every tick_seconds for total_minutes inside one GitHub Actions job."""
    cloud_sync.configure(source="cloud-worker")
    total_minutes = max(1, min(int(total_minutes), 355))
    deadline = time.time() + total_minutes * 60
    next_tick = time.time()
    ticks = 0
    log(f"☁️ Cloud shift started — {total_minutes} min, tick every {tick_seconds}s")
    while time.time() < deadline:
        try:
            cloud_once(tick_seconds=tick_seconds, no_scan=no_scan)
            ticks += 1
        except Exception as exc:
            log(f"⚠️ Cloud loop tick error: {type(exc).__name__}: {exc}")
        next_tick += tick_seconds
        sleep_for = min(next_tick - time.time(), deadline - time.time())
        if sleep_for > 0:
            time.sleep(sleep_for)
    log(f"☁️ Cloud shift finished — {ticks} ticks")
    return {"ticks": ticks}


def main():
    parser = argparse.ArgumentParser(description="Always-on paper-trading worker (fictional money only)")
    parser.add_argument("--tick", type=int, default=20, help="Seconds between live price checks (default 20)")
    parser.add_argument("--once", action="store_true", help="Run one live monitor tick and exit")
    parser.add_argument("--cycle", action="store_true", help="Run one full agent cycle now and exit")
    parser.add_argument("--cloud-once", action="store_true",
                        help="Cloud worker run: pull shared state, SL/TP tick, due Auto-Pilot cycle, push state")
    parser.add_argument("--cloud-loop", action="store_true",
                        help="Cloud worker shift: repeat the cloud tick every 5 min for --loop-minutes")
    parser.add_argument("--loop-minutes", type=int, default=340,
                        help="Length of one --cloud-loop shift in minutes (default 340, max 355)")
    parser.add_argument("--no-scan", action="store_true", help="Only manage exits — never open new positions")
    args = parser.parse_args()
    tick_seconds = max(5, int(args.tick))

    core.ensure_dir()
    try:
        core.refresh_universe()
    except Exception:
        pass

    if args.cloud_loop:
        res = cloud_loop(total_minutes=args.loop_minutes, tick_seconds=300, no_scan=bool(args.no_scan))
        print(f"cloud_loop ticks={res.get('ticks', 0)}")
        return

    if args.cloud_once:
        res = cloud_once(tick_seconds=300, no_scan=bool(args.no_scan))
        tick = res.get("tick", {})
        print(f"cloud_once open_now={len(core.load_positions())} tick_closed={len(tick.get('closed', []))} "
              f"cycle={res.get('cycle_done', False)} pushed={res.get('push', {}).get('ok', False)}")
        return

    if args.cycle:
        rep = run_cycle(tick_seconds)
        try:
            cloud_sync.flush()
        except Exception:
            pass
        print(f"scanned={rep.get('scanned', 0)} opened={len(rep.get('opened', []))} "
              f"closed={len(rep.get('closed', []))}")
        return
    if args.once:
        res = monitor_tick(tick_seconds)
        try:
            cloud_sync.flush()
        except Exception:
            pass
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

            # Push any changed state to the shared branch (no-op without a token or dirty files)
            try:
                cloud_sync.flush()
            except Exception:
                pass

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
