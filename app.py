"""
Paper Trader - Multi-Agent Trading Desk (Fictional / Paper Trading)
=====================================================================
Agent Factory: MarketScanner -> Analysts -> RiskManager -> TraderAgent
Deploy to Streamlit Cloud or run locally with: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import yfinance as yf
import json
import os
import re
import time
from datetime import datetime, timedelta, timezone
from dataclasses import dataclass, field, asdict
from typing import Optional
from collections import defaultdict
from contextlib import contextmanager
import io
import cloud_sync
import strategy_v2 as strat_v2

# ─── File helpers ───────────────────────────────────────────────────────

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
PORTFOLIO_CSV = os.path.join(DATA_DIR, "portfolio.csv")
POSITIONS_CSV = os.path.join(DATA_DIR, "positions.csv")
TRADES_CSV = os.path.join(DATA_DIR, "trades.csv")
ANALYSIS_LOG = os.path.join(DATA_DIR, "analysis_log.json")
CLOSED_CSV = os.path.join(DATA_DIR, "closed_trades.csv")
EQUITY_CSV = os.path.join(DATA_DIR, "equity_history.csv")
AUTO_STATE_JSON = os.path.join(DATA_DIR, "auto_state.json")
ENGINE_LOCK = os.path.join(DATA_DIR, "engine.lock")
WORKER_HEARTBEAT = os.path.join(DATA_DIR, "worker_heartbeat.json")
SNAPSHOT_MIN_INTERVAL_MIN = 15.0  # throttle equity snapshots written by live ticks

STRATEGY_VERSION = strat_v2.STRATEGY_VERSION
STRATEGY_KEY = strat_v2.STRATEGY_KEY

DEFAULT_AUTO_SETTINGS = {
    "enabled": True,
    "capital": 10000.0,
    "scope": "All asset classes",
    "scan_limit": 60,
    "strategy_version": STRATEGY_VERSION,
    "strategy": STRATEGY_KEY,
    "min_score": 0.50,
    "risk_per_trade_pct": 1.0,
    "max_positions": 5,
    "max_position_pct": 20.0,
    "allow_shorts": False,
    "max_hold_bars": 20,
    "max_crypto_positions": 1,
    "regime_filter": True,
    "require_agreement": True,
    "trail_atr": 0.0,
    "interval_min": 60,
    "live_refresh_sec": 15,
    "last_run": None,
    "last_report": None,
}

# Settings that belong to the strategy engine (reset to v2 defaults when upgrading from v1)
_V2_STRATEGY_KEYS = (
    "strategy_version", "strategy", "min_score", "allow_shorts", "max_hold_bars",
    "max_crypto_positions", "regime_filter", "require_agreement", "trail_atr",
)


# ─── Time helpers (timezone-safe across Streamlit Cloud / GitHub Actions / local PC) ──

def now_iso_utc() -> str:
    """UTC ISO timestamp with explicit offset, e.g. 2026-12-21T22:10:05+00:00."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S+00:00")


def utc_now_str() -> str:
    """UTC timestamp for equity snapshots."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def parse_ts(value) -> Optional[datetime]:
    """Parse ISO/legacy timestamp into an aware datetime (naive legacy values treated as local time)."""
    try:
        s = str(value or "").strip()
        if not s:
            return None
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.astimezone()
        return dt
    except Exception:
        return None


def ts_age_seconds(value) -> Optional[float]:
    dt = parse_ts(value)
    if dt is None:
        return None
    return (datetime.now(timezone.utc) - dt.astimezone(timezone.utc)).total_seconds()


def fmt_ts(value) -> str:
    """Format a stored UTC/legacy timestamp in the viewer's local time."""
    dt = parse_ts(value)
    if dt is None:
        return str(value or "")
    return dt.astimezone().strftime("%Y-%m-%d %H:%M")


# ─── Cloud sync helpers (GitHub data branch shared with the Actions worker) ──

_SYNC_BOOTED = False


def sync_boot(force_pull: bool = False) -> dict:
    """Configure cloud sync (env / st.secrets) and pull shared state when due."""
    global _SYNC_BOOTED
    token, repo, branch, disabled = "", "", "", None
    if os.environ.get("SYNC_DISABLED", "").strip().lower() in ("1", "true", "yes", "on"):
        disabled = True
    try:
        sec = st.secrets
        token = str(sec.get("GITHUB_TOKEN", "") or "")
        repo = str(sec.get("GITHUB_REPO", "") or "")
        branch = str(sec.get("GITHUB_DATA_BRANCH", "") or "")
        if "SYNC_DISABLED" in sec:
            disabled = str(sec.get("SYNC_DISABLED", "")).strip().lower() in ("1", "true", "yes", "on")
    except Exception:
        pass
    cloud_sync.configure(token=token or None, repo=repo or None, branch=branch or None,
                         source="streamlit", disabled=disabled)
    try:
        if not _SYNC_BOOTED:
            _SYNC_BOOTED = True
            return cloud_sync.pull(force=True)
        if force_pull:
            return cloud_sync.pull(force=True)
        return cloud_sync.pull_if_due()
    except Exception as e:
        return {"ok": False, "changed": [], "error": str(e)}


def sync_flush() -> dict:
    try:
        return cloud_sync.flush()
    except Exception as e:
        return {"ok": False, "error": str(e)}


def sync_read_only() -> bool:
    try:
        return cloud_sync.is_read_only()
    except Exception:
        return False


@contextmanager
def engine_lock(wait_seconds: float = 5.0, stale_seconds: float = 600.0):
    """Cross-process lock so the Streamlit app and the always-on worker never double-close trades.

    Yields True if the lock was acquired (or locking is unsupported), False if it timed out.
    """
    acquired = False
    try:
        ensure_dir()
        start = time.time()
        while True:
            try:
                fd = os.open(ENGINE_LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                try:
                    os.write(fd, f"{os.getpid()} {datetime.now().isoformat()}".encode())
                finally:
                    os.close(fd)
                acquired = True
                break
            except FileExistsError:
                try:
                    if time.time() - os.path.getmtime(ENGINE_LOCK) > stale_seconds:
                        os.remove(ENGINE_LOCK)
                        continue
                except FileNotFoundError:
                    continue
                except Exception:
                    pass
                if time.time() - start >= wait_seconds:
                    break
                time.sleep(0.15)
            except Exception:
                # Filesystem without atomic lock support — proceed unlocked
                acquired = True
                break
    except Exception:
        acquired = True
    try:
        yield acquired
    finally:
        if acquired:
            try:
                os.remove(ENGINE_LOCK)
            except Exception:
                pass


def save_worker_heartbeat(tick_seconds: int, extra: Optional[dict] = None, sync: bool = True):
    try:
        ensure_dir()
        hb = {
            "at": now_iso_utc(),
            "pid": os.getpid(),
            "tick": int(tick_seconds),
        }
        if extra:
            hb.update(extra)
        with open(WORKER_HEARTBEAT, "w", encoding="utf-8") as f:
            json.dump(hb, f, indent=2, default=str)
        if sync:
            cloud_sync.mark_dirty(WORKER_HEARTBEAT)
    except Exception:
        pass


def load_worker_heartbeat() -> dict:
    try:
        if os.path.exists(WORKER_HEARTBEAT):
            with open(WORKER_HEARTBEAT, "r", encoding="utf-8") as f:
                hb = json.load(f)
            if isinstance(hb, dict):
                return hb
    except Exception:
        pass
    return {}


def cloud_worker_info() -> dict:
    """Info about the GitHub Actions cloud worker from the shared heartbeat."""
    hb = load_worker_heartbeat()
    age = ts_age_seconds(hb.get("at"))
    is_cloud = hb.get("source") == "cloud"
    return {"is_cloud": is_cloud, "age": age, "hb": hb,
            "recent": bool(is_cloud and age is not None and age <= 6 * 3600)}


def worker_status() -> tuple:
    """Return (online: bool, message: str) from the worker heartbeat file."""
    hb = load_worker_heartbeat()
    if not hb.get("at"):
        return False, "No worker detected yet — the cloud worker runs automatically once the data branch is populated"
    age = ts_age_seconds(hb.get("at"))
    if hb.get("source") == "cloud":
        if age is not None and age <= 1500:
            mins = max(1, int(age // 60))
            return True, f"☁️ Cloud worker (GitHub Actions) ran {mins} min ago · SL/TP + Auto-Pilot run automatically in the cloud"
        mins = int((age or 0) // 60)
        return False, f"☁️ Cloud worker last ran {mins} min ago — GitHub may delay scheduled runs by a few minutes"
    if age is not None and age <= max(45.0, int(hb.get("tick", 20)) * 2.5):
        return True, f"Always-on worker ONLINE · last heartbeat {int(max(age, 0))}s ago · PID {hb.get('pid', '?')}"
    return False, "Local worker OFFLINE — run `python worker.py` for real-time local execution, or rely on the GitHub Actions cloud worker"


def _raw_auto_state() -> dict:
    try:
        if os.path.exists(AUTO_STATE_JSON):
            with open(AUTO_STATE_JSON, "r", encoding="utf-8") as f:
                saved = json.load(f)
            if isinstance(saved, dict):
                return saved
    except Exception:
        pass
    return {}


def load_auto_state() -> dict:
    state = dict(DEFAULT_AUTO_SETTINGS)
    saved = _raw_auto_state()
    if saved:
        state.update(saved)
        try:
            ver = int(saved.get("strategy_version", 1) or 1)
        except Exception:
            ver = 1
        if ver < STRATEGY_VERSION:
            # Upgrade strategy parameters to the v2 defaults, but keep the user's
            # schedule / capital / scan scope / last-run info.
            for k in _V2_STRATEGY_KEYS:
                state[k] = DEFAULT_AUTO_SETTINGS[k]
    return state


def strategy_upgrade_needed() -> bool:
    """True when persisted auto_state is from the old v1 pattern strategy."""
    saved = _raw_auto_state()
    if not saved:
        return False
    try:
        return int(saved.get("strategy_version", 1) or 1) < STRATEGY_VERSION
    except Exception:
        return True


def save_auto_state(state: dict, force: bool = False):
    ensure_dir()
    try:
        if not force and sync_read_only():
            return
        with open(AUTO_STATE_JSON, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2, default=str)
        cloud_sync.mark_dirty(AUTO_STATE_JSON)
    except Exception:
        pass


def load_closed_trades() -> pd.DataFrame:
    df = load_csv(CLOSED_CSV)
    if df.empty:
        return pd.DataFrame(columns=[
            "symbol", "side", "asset_class", "entry_date", "exit_date", "entry_price",
            "exit_price", "quantity", "stop_loss", "take_profit", "exit_reason",
            "pnl_usd", "pnl_pct", "score",
        ])
    return df


EQUITY_HISTORY_COLS = [
    "timestamp", "date", "cash", "equity", "realized_pnl", "unrealized_pnl", "num_positions",
]


def _normalize_equity_history(df: pd.DataFrame) -> pd.DataFrame:
    """Return a clean equity history frame: UTC timestamps, YYYY-MM-DD dates, numeric columns.

    Handles legacy rows with mixed timezone offsets / naive timestamps (pandas 3 parses those
    strictly to NaT, so timestamps are parsed one row at a time) and drops rows with no usable
    timestamp at all.
    """
    try:
        if df is None or len(df) == 0:
            return pd.DataFrame(columns=EQUITY_HISTORY_COLS)
        out = df.copy()
        for col in EQUITY_HISTORY_COLS:
            if col not in out.columns:
                out[col] = None
        out = out[EQUITY_HISTORY_COLS]
        ts_vals = []
        for v in out["timestamp"]:
            t = pd.NaT
            try:
                if pd.isna(v):
                    t = pd.NaT
                elif isinstance(v, pd.Timestamp):
                    t = v.tz_localize("UTC") if v.tzinfo is None else v.tz_convert("UTC")
                else:
                    s = str(v).strip()
                    if s:
                        t = pd.Timestamp(s)
                        t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
            except Exception:
                t = pd.NaT
            ts_vals.append(t)
        out["timestamp"] = pd.to_datetime(pd.Series(ts_vals, index=out.index), utc=True, errors="coerce")
        # Legacy rows that only have a date can still be placed at midnight UTC.
        missing_ts = out["timestamp"].isna()
        if missing_ts.any():
            for idx in out.index[missing_ts]:
                d = out.at[idx, "date"]
                if pd.isna(d) or not str(d).strip():
                    continue
                try:
                    t = pd.Timestamp(str(d).strip())
                    out.at[idx, "timestamp"] = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
                except Exception:
                    pass
        out = out.dropna(subset=["timestamp"])
        if out.empty:
            return pd.DataFrame(columns=EQUITY_HISTORY_COLS)
        out["equity"] = pd.to_numeric(out["equity"], errors="coerce")
        out = out.dropna(subset=["equity"])
        if out.empty:
            return pd.DataFrame(columns=EQUITY_HISTORY_COLS)
        for col in ("cash", "realized_pnl", "unrealized_pnl", "num_positions"):
            out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0)
        out["num_positions"] = out["num_positions"].astype(int)
        out["date"] = out["timestamp"].dt.strftime("%Y-%m-%d")
        out = out.sort_values("timestamp", kind="stable").drop_duplicates(
            subset=["timestamp"], keep="last"
        ).reset_index(drop=True)
        return out[EQUITY_HISTORY_COLS]
    except Exception:
        return pd.DataFrame(columns=EQUITY_HISTORY_COLS)


def load_equity_history() -> pd.DataFrame:
    try:
        if not os.path.exists(EQUITY_CSV) or os.path.getsize(EQUITY_CSV) == 0:
            return pd.DataFrame(columns=EQUITY_HISTORY_COLS)
        df = pd.read_csv(EQUITY_CSV)
    except Exception:
        return pd.DataFrame(columns=EQUITY_HISTORY_COLS)
    return _normalize_equity_history(df)


def save_equity_history(df: pd.DataFrame, sync: bool = True, force: bool = False):
    """Write equity_history.csv with consistent UTC ISO timestamps and date strings."""
    out = _normalize_equity_history(df)
    write = out.copy()
    if not write.empty:
        write["timestamp"] = out["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S+00:00")
        write["date"] = out["timestamp"].dt.strftime("%Y-%m-%d")
    else:
        write = pd.DataFrame(columns=EQUITY_HISTORY_COLS)
    save_csv(write, EQUITY_CSV, sync=sync, force=force)


def ensure_dir():
    os.makedirs(DATA_DIR, exist_ok=True)


def load_csv(filepath: str) -> pd.DataFrame:
    if not os.path.exists(filepath):
        return pd.DataFrame()
    try:
        df = pd.read_csv(filepath)
    except Exception:
        return pd.DataFrame()
    if "date" in df.columns:
        try:
            df["date"] = pd.to_datetime(df["date"], errors="coerce")
        except Exception:
            pass
    return df


def save_csv(df: pd.DataFrame, filepath: str, sync: bool = True, force: bool = False):
    ensure_dir()
    if not force and sync_read_only():
        return
    df.to_csv(filepath, index=False)
    if sync:
        cloud_sync.mark_dirty(filepath)


# ─── Data models ────────────────────────────────────────────────────────

@dataclass
class Position:
    symbol: str
    side: str  # "LONG" or "SHORT"
    entry_price: float
    quantity: float
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    current_price: float = 0.0
    date_entered: str = ""
    entry_reason: str = ""

    @property
    def pnl(self) -> float:
        if self.side == "LONG":
            return (self.current_price - self.entry_price) * self.quantity
        else:
            return (self.entry_price - self.current_price) * self.quantity

    @property
    def pnl_pct(self) -> float:
        if self.entry_price == 0:
            return 0.0
        if self.side == "LONG":
            return ((self.current_price - self.entry_price) / self.entry_price) * 100
        else:
            return ((self.entry_price - self.current_price) / self.entry_price) * 100

    @property
    def value(self) -> float:
        return self.current_price * self.quantity


def _class_of_symbol(symbol: str, fallback: str = "") -> str:
    for cls, syms in ASSET_CLASSES.items():
        for sym, _nm in syms:
            if sym == symbol:
                return cls
    if fallback:
        return fallback
    return "Crypto" if str(symbol).upper().endswith("-USD") else "Custom"


def _position_class(p: Position) -> str:
    return (p.entry_reason or "").split("|")[0].strip()


def _closed_record_from_position(p: Position, price: float, reason: str) -> dict:
    p.current_price = float(price)
    return {
        "symbol": p.symbol, "side": p.side, "asset_class": _position_class(p),
        "entry_date": p.date_entered, "exit_date": now_iso_utc(),
        "entry_price": p.entry_price, "exit_price": float(price),
        "quantity": p.quantity, "stop_loss": p.stop_loss, "take_profit": p.take_profit,
        "exit_reason": reason, "pnl_usd": round(p.pnl, 2), "pnl_pct": round(p.pnl_pct, 2),
        "score": None,
    }


def _entry_datetime(date_entered: str) -> Optional[datetime]:
    s = str(date_entered or "").strip()
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
        try:
            return datetime.strptime(s[:19], fmt)
        except Exception:
            pass
    dt = parse_ts(s)
    if dt is not None:
        return dt.replace(tzinfo=None)
    return None


def _bars_held_live(p: Position, now: datetime) -> int:
    """Approximate number of daily bars held since entry (weekdays for stocks, days for crypto)."""
    d = _entry_datetime(p.date_entered)
    if d is None:
        return 0
    days = (now.date() - d.date()).days
    if days <= 0:
        return 0
    if _position_class(p) == "Crypto":
        return int(days)
    try:
        return int(np.busday_count(d.date(), now.date()))
    except Exception:
        return int(days * 5 / 7)


def _strategy_settings(settings: dict) -> dict:
    """Extract Strategy v3 parameters from the Auto-Pilot settings dict."""
    keys = (
        "min_score", "allow_shorts", "max_positions", "risk_per_trade_pct", "max_position_pct",
        "max_hold_bars", "max_crypto_positions", "regime_filter", "require_agreement",
        "trail_atr", "exit_on_flip", "sl_atr", "tp_atr", "slippage_bps", "fee_bps",
        "crypto_fee_bps", "min_atr_pct", "max_atr_pct",
    )
    return {k: settings[k] for k in keys if k in settings and settings[k] is not None}


def load_positions() -> list[Position]:
    df = load_csv(POSITIONS_CSV)
    if df.empty or "symbol" not in df.columns:
        return []
    positions = []
    for _, row in df.iterrows():
        try:
            def _num(v):
                try:
                    f = float(v)
                    return None if pd.isna(f) else f
                except Exception:
                    return None
            sl = _num(row.get("stop_loss"))
            tp = _num(row.get("take_profit"))
            positions.append(Position(
                symbol=str(row["symbol"]),
                side=str(row.get("side", "LONG")),
                entry_price=float(row.get("entry_price", 0) or 0),
                quantity=float(row.get("quantity", 0) or 0),
                stop_loss=sl,
                take_profit=tp,
                current_price=float(row.get("current_price", 0) or 0),
                date_entered=str(row.get("date_entered", "") or ""),
                entry_reason=str(row.get("entry_reason", "") or ""),
            ))
        except Exception:
            continue
    return positions


def save_positions(positions: list[Position], sync: bool = True):
    if not positions:
        save_csv(pd.DataFrame(), POSITIONS_CSV, sync=sync)
        return
    records = []
    for p in positions:
        d = asdict(p)
        # handle Optional fields serialization
        records.append(d)
    save_csv(pd.DataFrame(records), POSITIONS_CSV, sync=sync)


def load_trades() -> pd.DataFrame:
    return load_csv(TRADES_CSV)


def load_portfolio_history() -> pd.DataFrame:
    return load_csv(PORTFOLIO_CSV)


# ─── Market scanner (Agent 1) ──────────────────────────────────────────

def _pairs(csv_text: str) -> list[tuple[str, str]]:
    """Parse 'SYM:Name, SYM2:Name2' compact lists into (symbol, name) pairs."""
    out = []
    for item in csv_text.split(";"):
        item = item.strip()
        if not item:
            continue
        if ":" in item:
            sym, name = item.split(":", 1)
        else:
            sym, name = item, item
        out.append((sym.strip(), name.strip()))
    return out


_US_STOCKS = _pairs(
    "AAPL:Apple; MSFT:Microsoft; GOOGL:Alphabet; AMZN:Amazon; TSLA:Tesla; NVDA:NVIDIA; "
    "META:Meta Platforms; JPM:JPMorgan; V:Visa; WMT:Walmart; DIS:Disney; NFLX:Netflix; "
    "BA:Boeing; AMD:AMD; INTC:Intel; ORCL:Oracle; CRM:Salesforce; ADBE:Adobe; CSCO:Cisco; "
    "PEP:PepsiCo; KO:Coca-Cola; PFE:Pfizer; JNJ:Johnson & Johnson; MRK:Merck; ABBV:AbbVie; "
    "LLY:Eli Lilly; UNH:UnitedHealth; HD:Home Depot; MCD:McDonald's; NKE:Nike; SBUX:Starbucks; "
    "CAT:Caterpillar; DE:Deere; GE:General Electric; F:Ford; GM:General Motors; T:AT&T; VZ:Verizon; "
    "XOM:ExxonMobil; CVX:Chevron; COP:ConocoPhillips; SLB:Schlumberger; BAC:Bank of America; "
    "WFC:Wells Fargo; GS:Goldman Sachs; MS:Morgan Stanley; C:Citigroup; BLK:BlackRock; "
    "AXP:American Express; PYPL:PayPal; SQ:Block; SHOP:Shopify; UBER:Uber; ABNB:Airbnb; "
    "COIN:Coinbase; PLTR:Palantir; SNOW:Snowflake; CRWD:CrowdStrike; PANW:Palo Alto Networks; "
    "NOW:ServiceNow; INTU:Intuit; QCOM:Qualcomm; TXN:Texas Instruments; AVGO:Broadcom; "
    "MU:Micron; AMAT:Applied Materials; LRCX:Lam Research; TSM:TSMC; ARM:Arm Holdings; "
    "SMCI:Super Micro; DELL:Dell; HPQ:HP; IBM:IBM; TMUS:T-Mobile; CMCSA:Comcast; "
    "PM:Philip Morris; MO:Altria; MDLZ:Mondelez; COST:Costco; TGT:Target; LOW:Lowe's; "
    "BKNG:Booking; MAR:Marriott; HLT:Hilton; RCL:Royal Caribbean; CCL:Carnival; DAL:Delta; "
    "UAL:United Airlines; LUV:Southwest; UPS:UPS; FDX:FedEx; UNP:Union Pacific; CSX:CSX; "
    "LIN:Linde; DOW:Dow; DD:DuPont; NEE:NextEra; DUK:Duke Energy; SO:Southern; AEP:American Electric; "
    "O:Realty Income; AMT:American Tower; PLD:Prologis; SPG:Simon Property; EQIX:Equinix; "
    "DLR:Digital Realty; PSA:Public Storage; VICI:Vici Properties; MMM:3M; HON:Honeywell; "
    "LMT:Lockheed Martin; RTX:RTX; NOC:Northrop Grumman; GD:General Dynamics; EBAY:eBay; "
    "ETSY:Etsy; ZM:Zoom; DOCU:DocuSign; ROKU:Roku; SPOT:Spotify; RIVN:Rivian; LCID:Lucid; "
    "MRNA:Moderna; GILD:Gilead; AMGN:Amgen; BIIB:Biogen; REGN:Regeneron; VRTX:Vertex; "
    "ISRG:Intuitive Surgical; MDT:Medtronic; ABT:Abbott; TMO:Thermo Fisher; DHR:Danaher; "
    "BMY:Bristol-Myers Squibb; CVS:CVS Health; CI:Cigna; ELV:Elevance; HUM:Humana; "
    "KHC:Kraft Heinz; GIS:General Mills; K:Kellogg; HSY:Hershey; STZ:Constellation Brands; "
    "TAP:Molson Coors; YUM:Yum Brands; CMG:Chipotle; DRI:Darden; WEN:Wendy's; DPZ:Domino's; "
    "LULU:Lululemon; TJX:TJX; ROST:Ross Stores; GPS:Gap; M: Macy's; KSS:Kohl's; "
    "BBY:Best Buy; DG:Dollar General; DLTR:Dollar Tree; KR:Kroger; SYY:Sysco; "
    "CL:Colgate-Palmolive; KMB:Kimberly-Clark; PG:Procter & Gamble; EL:Estee Lauder; "
    "NEE:NextEra; PEG:Public Service Enterprise; ED:Consolidated Edison; XEL:Xcel Energy; "
    "WEC:WEC Energy; ES: Eversource; EXC:Exelon; PCG:PG&E; AEE:Ameren; "
    "FCX:Freeport-McMoRan; NEM:Newmont; NUE:Nucor; STLD:Steel Dynamics; CLF:Cleveland-Cliffs; "
    "AA:Alcoa; ALB:Albemarle; CF:CF Industries; MOS:Mosaic; IP:International Paper; "
    "VMC:Vulcan Materials; MLM:Martin Marietta; ECL:Ecolab; SHW:Sherwin-Williams; PPG:PPG; "
    "APD:Air Products; EMN:Eastman; CE:Celanese; LYV:Live Nation; WBD:Warner Bros Discovery; "
    "PARA:Paramount; FOXA:Fox; NWSA:News Corp; NYT:New York Times; "
    "DASH:DoorDash; LYFT:Lyft; DDOG:Datadog; MDB:MongoDB; NET:Cloudflare; ZS:Zscaler; "
    "OKTA:Okta; TEAM:Atlassian; WDAY:Workday; VEEV:Veeva; HUBS:HubSpot; TWLO:Twilio; "
    "RBLX:Roblox; U:Unity; EA:Electronic Arts; TTWO:Take-Two; ATVI:Activision; "
    "K:Kel; TSM:TSMC; ASML:ASML; SAP:SAP; NVO:Novo Nordisk; SHEL:Shell; BP:BP; HSBC:HSBC; "
    "RY:Royal Bank; TD:TD Bank; ENB:Enbridge; BABA:Alibaba; JD:JD.com; PDD:PDD Holdings; "
    "NIO:NIO; TCEHY:Tencent; SONY:Sony; TM:Toyota; HMC:Honda; MUFG:Mitsubishi UFJ; "
    "INFY:Infosys; WIT:Wipro; RELIANCE.NS:Reliance Industries; TCS.NS:TCS; "
    "HDFCBANK.NS:HDFC Bank; ICICIBANK.NS:ICICI Bank; SBIN.NS:State Bank of India; "
    "BHARTIARTL.NS:Bharti Airtel; ITC.NS:ITC; LT.NS:Larsen & Toubro; "
    "MC.PA:LVMH; TTE.PA:TotalEnergies; SAN.PA:Sanofi; OR.PA:L'Oreal; RMS.PA:Hermes; "
    "AIR.PA:Airbus; SAF.PA:Safran; BNP.PA:BNP Paribas; CS.PA:AXA; "
    "SIE.DE:Siemens; ALV.DE:Allianz; BAS.DE:BASF; BAYN.DE:Bayer; BMW.DE:BMW; "
    "MBG.DE:Mercedes-Benz; VOW3.DE:Volkswagen; DTE.DE:Deutsche Telekom; "
    "ENEL.MI:Enel; ENI.MI:Eni; ISP.MI:Intesa Sanpaolo; UCG.MI:UniCredit; RACE.MI:Ferrari; "
    "STLAM.MI:Stellantis; NESN.SW:Nestle; ROG.SW:Roche; NOVN.SW:Novartis; UBSG.SW:UBS; "
    "ZURN.SW:Zurich Insurance; ABBN.SW:ABB; HOLN.SW:Holcim; CFR.SW:Richemont; "
    "LLOY.L:Lloyds; BARC.L:Barclays; HSBA.L:HSBC UK; SHEL.L:Shell UK; AZN.L:AstraZeneca; "
    "GSK.L:GSK; ULVR.L:Unilever; BP.L:BP UK; RIO.L:Rio Tinto; BHP.L:BHP; DGE.L:Diageo; "
    "BATS.L:British American Tobacco; VOD.L:Vodafone; TSCO.L:Tesco; IHG.L:IHG; RR.L:Rolls-Royce; "
    "BA.L:BAE Systems; SAN.MC:Santander; BBVA.MC:BBVA; IBE.MC:Iberdrola; ITX.MC:Inditex; "
    "SAN.PA:Sanofi"
)

_CRYPTO = _pairs(
    "BTC-USD:Bitcoin; ETH-USD:Ethereum; SOL-USD:Solana; XRP-USD:Ripple; ADA-USD:Cardano; "
    "DOGE-USD:Dogecoin; AVAX-USD:Avalanche; DOT-USD:Polkadot; LINK-USD:Chainlink; "
    "MATIC-USD:Polygon; LTC-USD:Litecoin; BCH-USD:Bitcoin Cash; XLM-USD:Stellar; "
    "ATOM-USD:Cosmos; UNI-USD:Uniswap; AAVE-USD:Aave; FIL-USD:Filecoin; NEAR-USD:NEAR; "
    "ICP-USD:Internet Computer; APT-USD:Aptos; ARB-USD:Arbitrum; OP-USD:Optimism; "
    "SUI-USD:Sui; INJ-USD:Injective; TIA-USD:Celestia; SEI-USD:Sei; PEPE-USD:Pepe; "
    "SHIB-USD:Shiba Inu; TRX-USD:Tron; TON-USD:Toncoin; ETC-USD:Ethereum Classic; "
    "XMR-USD:Monero; ALGO-USD:Algorand; VET-USD:VeChain; HBAR-USD:Hedera; "
    "IMX-USD:Immutable; GRT-USD:The Graph; SAND-USD:The Sandbox; MANA-USD:Decentraland; "
    "AXS-USD:Axie Infinity; CRV-USD:Curve DAO; MKR-USD:Maker; SNX-USD:Synthetix; "
    "COMP-USD:Compound; LDO-USD:Lido DAO; WIF-USD:dogwifhat; FLOKI-USD:Floki; "
    "JUP-USD:Jupiter; PYTH-USD:Pyth; STX-USD:Stacks; EGLD-USD:MultiversX; "
    "THETA-USD:Theta; RUNE-USD:THORChain; KAS-USD:Kaspa; GALA-USD:Gala; ENS-USD:ENS; "
    "QNT-USD:Quant; WLD-USD:Worldcoin; FTM-USD:Fantom; RNDR-USD:Render"
)
_CRYPTO += _pairs(
    "FET-USD:Fetch.ai; AR-USD:Arweave; FLOW-USD:Flow; CHZ-USD:Chiliz; ENJ-USD:Enjin; "
    "BAT-USD:Basic Attention; 1INCH-USD:1inch; YFI-USD:yearn.finance; ZEC-USD:Zcash; "
    "DASH-USD:Dash; IOTA-USD:IOTA; NEO-USD:NEO; QTUM-USD:Qtum; KSM-USD:Kusama; ZIL-USD:Zilliqa; "
    "ONE-USD:Harmony; CELO-USD:Celo; ROSE-USD:Oasis; MINA-USD:Mina; BLUR-USD:Blur; GMX-USD:GMX; "
    "DYDX-USD:dYdX; ONDO-USD:Ondo; ENA-USD:Ethena; ETHFI-USD:ether.fi; JTO-USD:Jito; "
    "PENDLE-USD:Pendle; ORDI-USD:ORDI; BOME-USD:Book of Meme; POPCAT-USD:Popcat; TURBO-USD:Turbo; "
    "GOAT-USD:Goatseus Maximus; PNUT-USD:Peanut; VIRTUAL-USD:Virtuals; TRUMP-USD:Official Trump; "
    "FARTCOIN-USD:Fartcoin; HYPE-USD:Hyperliquid; BERA-USD:Berachain; IP-USD:Story; KAITO-USD:Kaito; "
    "MOVE-USD:Movement; EIGEN-USD:EigenLayer; ZRO-USD:LayerZero; ZK-USD:zkSync; STRK-USD:Starknet; "
    "MANTA-USD:Manta; DYM-USD:Dymension; OM-USD:MANTRA; AERO-USD:Aerodrome; MORPHO-USD:Morpho; "
    "SPX-USD:SPX6900; STORJ-USD:Storj; ANKR-USD:Ankr; SKL-USD:SKALE; AUDIO-USD:Audius; "
    "RSR-USD:Reserve Rights; SUSHI-USD:SushiSwap; LRC-USD:Loopring; BAL-USD:Balancer; KAVA-USD:Kava; "
    "BAND-USD:Band; OCEAN-USD:Ocean; API3-USD:API3; MAGIC-USD:Magic; ID-USD:SPACE ID; "
    "ARKM-USD:Arkham; WOO-USD:WOO; CFX-USD:Conflux; KLAY-USD:Klaytn; XEC-USD:eCash; "
    "KCS-USD:KuCoin; OKB-USD:OKB; CRO-USD:Cronos; LEO-USD:UNUS SED LEO; GT-USD:GateToken; "
    "BGB-USD:Bitget; TAO-USD:Bittensor; RENDER-USD:Render; JASMY-USD:Jasmy; IOTX-USD:IoTeX; "
    "RVN-USD:Ravencoin; SC-USD:Siacoin; DCR-USD:Decred; HNT-USD:Helium; LPT-USD:Livepeer; "
    "MASK-USD:Mask; CELR-USD:Celer; CTSI-USD:Cartesi; GLMR-USD:Moonbeam; ASTR-USD:Astar; "
    "UMA-USD:UMA; RLC-USD:iExec; OMG-USD:OMG; ZRX-USD:0x; WAVES-USD:Waves; XEM-USD:NEM; "
    "KNC-USD:Kyber; ZEN-USD:Horizen; ICX-USD:ICON; ONT-USD:Ontology; IOST-USD:IOST; "
    "DGB-USD:DigiByte; ARDR-USD:Ardor; STEEM-USD:Steem; HIVE-USD:Hive; CKB-USD:Nervos; "
    "FLUX-USD:Flux; ERG-USD:Ergo; XRD-USD:Radix; WAN-USD:Wanchain; DENT-USD:Dent; "
    "MOVR-USD:Moonriver; ACA-USD:Acala; KAR-USD:Karura; KILT-USD:KILT; XTZ-USD:Tezos; "
    "EOS-USD:EOS; NEO-USD:NEO; IOTA-USD:IOTA; GLM-USD:Golem; ROSE-USD:Oasis; "
    "ZIL-USD:Zilliqa; ONE-USD:Harmony; CELO-USD:Celo; MINA-USD:Mina; KAVA-USD:Kava"
)

_GLOBAL_STOCKS = _pairs(
    # UK (.L)
    "SHEL.L:Shell; AZN.L:AstraZeneca; HSBA.L:HSBC; ULVR.L:Unilever; BP.L:BP; GSK.L:GSK; "
    "RIO.L:Rio Tinto; BHP.L:BHP; LSEG.L:LSEG; REL.L:RELX; DGE.L:Diageo; BATS.L:BAT; "
    "VOD.L:Vodafone; BT-A.L:BT; TSCO.L:Tesco; SBRY.L:Sainsbury's; MKS.L:Marks & Spencer; "
    "JD.L:JD Sports; IHG.L:IHG; RR.L:Rolls-Royce; BA.L:BAE Systems; LLOY.L:Lloyds; BARC.L:Barclays; "
    "NWG.L:NatWest; PRU.L:Prudential; AV.L:Aviva; LGEN.L:Legal & General; NGG.L:National Grid; "
    "SSE.L:SSE; IMB.L:Imperial Brands; AAL.L:Anglo American; ANTO.L:Antofagasta; GLEN.L:Glencore; "
    "CRH.L:CRH; EXPN.L:Experian; ITRK.L:Intertek; WPP.L:WPP; SGE.L:Sage; HLMA.L:Halma; "
    "RTO.L:Rentokil; SMIN.L:Smiths Group; DCC.L:DCC; ABF.L:Associated British Foods; FERG.L:Ferguson; "
    "NXT.L:Next; KGF.L:Kingfisher; BNZL.L:Bunzl; TW.L:Taylor Wimpey; MRO.L:Melrose; CNA.L:Centrica; HLN.L:Haleon; "
    # Germany (.DE)
    "SAP.DE:SAP; SIE.DE:Siemens; ALV.DE:Allianz; DTE.DE:Deutsche Telekom; MUV2.DE:Munich Re; "
    "BMW.DE:BMW; MBG.DE:Mercedes-Benz; VOW3.DE:Volkswagen; BAS.DE:BASF; BAYN.DE:Bayer; AIR.DE:Airbus; "
    "RHM.DE:Rheinmetall; IFX.DE:Infineon; ADS.DE:Adidas; DBK.DE:Deutsche Bank; CBK.DE:Commerzbank; "
    "HEN3.DE:Henkel; FRE.DE:Fresenius; EON.DE:E.ON; RWE.DE:RWE; MRK.DE:Merck KGaA; BEI.DE:Beiersdorf; "
    "QIA.DE:Qiagen; DHL.DE:DHL Group; ENR.DE:Siemens Energy; SHL.DE:Siemens Healthineers; "
    "SY1.DE:Symrise; VNA.DE:Vonovia; HEI.DE:Heidelberg Materials; MTX.DE:MTU Aero Engines; "
    # France (.PA)
    "MC.PA:LVMH; TTE.PA:TotalEnergies; SAN.PA:Sanofi; OR.PA:L'Oreal; RMS.PA:Hermes; AIR.PA:Airbus; "
    "SAF.PA:Safran; BNP.PA:BNP Paribas; CS.PA:AXA; SU.PA:Schneider Electric; AI.PA:Air Liquide; "
    "EL.PA:EssilorLuxottica; BN.PA:Danone; DG.PA:Vinci; RI.PA:Pernod Ricard; CAP.PA:Capgemini; "
    "KER.PA:Kering; ORA.PA:Orange; ENGI.PA:Engie; VIE.PA:Veolia; ACA.PA:Credit Agricole; "
    "GLE.PA:Societe Generale; EN.PA:Bouygues; SGO.PA:Saint-Gobain; ML.PA:Michelin; HO.PA:Thales; "
    "ERF.PA:Eurofins; STLAP.PA:Stellantis; "
    # Netherlands / Belgium / Iberia / Italy
    "ASML.AS:ASML; ADYEN.AS:Adyen; INGA.AS:ING; HEIA.AS:Heineken; AD.AS:Ahold Delhaize; PHIA.AS:Philips; "
    "WKL.AS:Wolters Kluwer; KPN.AS:KPN; RAND.AS:Randstad; ASM.AS:ASM International; BESI.AS:BESI; "
    "ABI.BR:AB InBev; KBC.BR:KBC; UCB.BR:UCB; ARGX.BR:Argenx; SOLB.BR:Solvay; PROX.BR:Proximus; "
    "SAN.MC:Santander; BBVA.MC:BBVA; IBE.MC:Iberdrola; ITX.MC:Inditex; TEF.MC:Telefonica; REP.MC:Repsol; "
    "AENA.MC:Aena; FER.MC:Ferrovial; ACS.MC:ACS; CABK.MC:CaixaBank; AMS.MC:Amadeus; GRF.MC:Grifols; "
    "IND.MC:Indra; IAG.MC:IAG; ENG.MC:Enagas; NTGY.MC:Naturgy; EDP.LS:EDP; GALP.LS:Galp; JMT.LS:Jeronimo Martins; "
    "ENEL.MI:Enel; ENI.MI:Eni; ISP.MI:Intesa Sanpaolo; UCG.MI:UniCredit; RACE.MI:Ferrari; STLAM.MI:Stellantis; "
    "G.MI:Assicurazioni Generali; MONC.MI:Moncler; SRG.MI:Snam; TRN.MI:Terna; PRY.MI:Prysmian; MB.MI:Mediobanca; "
    # Switzerland / Nordics / Austria / Poland / Greece
    "NESN.SW:Nestle; ROG.SW:Roche; NOVN.SW:Novartis; UBSG.SW:UBS; ZURN.SW:Zurich Insurance; ABBN.SW:ABB; "
    "HOLN.SW:Holcim; CFR.SW:Richemont; SIKA.SW:Sika; GIVN.SW:Givaudan; LONN.SW:Lonza; SCMN.SW:Swisscom; "
    "SREN.SW:Swiss Re; SLHN.SW:Swiss Life; GEBN.SW:Geberit; LOGN.SW:Logitech; BUCN.SW:BCV; "
    "VOLV-B.ST:Volvo; ATCO-A.ST:Atlas Copco; INVE-B.ST:Investor AB; ERIC-B.ST:Ericsson; SAND.ST:Sandvik; "
    "HM-B.ST:H&M; ESSITY-B.ST:Essity; EVO.ST:Evolution AB; HEXA-B.ST:Hexagon; SKF-B.ST:SKF; ASSA-B.ST:ASSA ABLOY; "
    "TELIA.ST:Telia; SCA-B.ST:SCA; ALFA.ST:Alfa Laval; ATLAC.ST:Atlas Copco; SWED-A.ST:Swedbank; SEB-A.ST:SEB; "
    "EQNR.OL:Equinor; DNB.OL:DNB; AKRBP.OL:Aker BP; NHY.OL:Norsk Hydro; YAR.OL:Yara; ORK.OL:Orkla; MOWI.OL:Mowi; "
    "TEL.OL:Telenor; SALM.OL:SalMar; SUBC.OL:Subsea 7; NOVO-B.CO:Novo Nordisk; MAERSK-B.CO:Maersk; ORSTED.CO:Orsted; "
    "DSV.CO:DSV; DANSKE.CO:Danske Bank; VWS.CO:Vestas; GEN.CO:Genmab; TRYG.CO:Tryg; CARL-B.CO:Carlsberg; "
    "NOKIA.HE:Nokia; SAMPO.HE:Sampo; KONE.HE:Kone; UPM.HE:UPM; STERV.HE:Stora Enso; FORTUM.HE:Fortum; WRT1V.HE:Wartsila; "
    "OMV.VI:OMV; VOE.VI:Voestalpine; EBS.VI:Erste Group; RBI.VI:Raiffeisen; ANDR.VI:Andritz; VER.VI:Verbund; "
    "PKO.WA:PKO Bank Polski; PZU.WA:PZU; PEKAO.WA:Pekao; KGH.WA:KGHM; LPP.WA:LPP; CDR.WA:CD Projekt; "
    "OTE.AT:OTE; ALPHA.AT:Alpha Bank; EUROB.AT:Eurobank; PPC.AT:PPC; OPAP.AT:OPAP; MOH.AT:Motor Oil"
)
_GLOBAL_STOCKS += _pairs(
    # Japan (.T)
    "7203.T:Toyota; 6758.T:Sony; 9984.T:SoftBank; 8306.T:Mitsubishi UFJ; 8316.T:Sumitomo Mitsui; "
    "8411.T:Mizuho; 6861.T:Keyence; 8035.T:Tokyo Electron; 7974.T:Nintendo; 6098.T:Recruit; "
    "9432.T:NTT; 9433.T:KDDI; 6501.T:Hitachi; 6503.T:Mitsubishi Electric; 7011.T:Mitsubishi Heavy; "
    "7267.T:Honda; 7201.T:Nissan; 6902.T:Denso; 6954.T:Fanuc; 7741.T:Hoya; 4063.T:Shin-Etsu; "
    "4519.T:Chugai; 4568.T:Daiichi Sankyo; 4502.T:Takeda; 4503.T:Astellas; 4661.T:OLC; "
    "9020.T:JR East; 9022.T:JR Central; 9101.T:NYK; 9104.T:Mitsui OSK; 9201.T:JAL; 9202.T:ANA; "
    "6273.T:SMC; 6367.T:Daikin; 6594.T:Nidec; 6981.T:Murata; 6752.T:Panasonic; 6702.T:Fujitsu; "
    "7751.T:Canon; 4901.T:Fujifilm; 3407.T:Asahi Kasei; 3402.T:Toray; 5401.T:Nippon Steel; "
    "5411.T:JFE; 5713.T:Sumitomo Metal Mining; 8058.T:Mitsubishi Corp; 8001.T:Itochu; 8002.T:Marubeni; "
    "8031.T:Mitsui; 8053.T:Sumitomo Corp; 8766.T:Tokio Marine; 8750.T:Dai-ichi Life; 8630.T:Sompo; "
    "8604.T:Nomura; 8601.T:Daiwa; 8308.T:Resona; 9434.T:SoftBank Corp; 4689.T:LY Corp; 4755.T:Rakuten; "
    "3659.T:Nexon; 9766.T:Konami; 7832.T:Bandai Namco; 2914.T:Japan Tobacco; 2802.T:Ajinomoto; "
    "2801.T:Kikkoman; 2503.T:Kirin; 2502.T:Asahi; 3382.T:Seven & i; 8267.T:Aeon; 9983.T:Fast Retailing; "
    "9843.T:Nitori; 4307.T:Nomura Research; 4684.T:Obic; 4704.T:Trend Micro; 6141.T:DMG Mori; "
    "6326.T:Kubota; 6301.T:Komatsu; 6305.T:Hitachi Construction; 7013.T:IHI; 6857.T:Advantest; "
    "6920.T:Lasertec; 7735.T:Screen; 6146.T:Disco; 6723.T:Renesas; 6526.T:Socionext; "
    # Hong Kong (.HK)
    "0700.HK:Tencent; 9988.HK:Alibaba; 3690.HK:Meituan; 0941.HK:China Mobile; 0939.HK:CCB; "
    "1398.HK:ICBC; 3988.HK:BOC; 1288.HK:ABC; 2318.HK:Ping An; 1299.HK:AIA; 0388.HK:HKEX; "
    "0005.HK:HSBC; 0011.HK:Hang Seng Bank; 0016.HK:Sun Hung Kai; 0001.HK:CK Hutchison; 0002.HK:CLP; "
    "0003.HK:HK & China Gas; 0006.HK:Power Assets; 0012.HK:Henderson Land; 0017.HK:New World Dev; "
    "0083.HK:Sino Land; 0101.HK:Hang Lung; 0688.HK:China Overseas; 1109.HK:China Resources Land; "
    "0960.HK:Longfor; 0883.HK:CNOOC; 0857.HK:PetroChina; 0386.HK:Sinopec; 1088.HK:China Shenhua; "
    "1810.HK:Xiaomi; 9618.HK:JD.com; 9888.HK:Baidu; 9999.HK:NetEase; 1024.HK:Kuaishou; 2015.HK:Li Auto; "
    "9866.HK:NIO; 9868.HK:XPeng; 1211.HK:BYD; 2333.HK:Great Wall Motor; 0175.HK:Geely; "
    "0291.HK:China Resources Beer; 0322.HK:Tingyi; 2319.HK:Mengniu; 1929.HK:Chow Tai Fook; "
    "6862.HK:Haidilao; 2020.HK:Anta; 2331.HK:Li Ning; 1876.HK:Budweiser APAC; 6690.HK:Haier Smart Home; "
    "2382.HK:Sunny Optical; 1347.HK:Hua Hong Semi; 0981.HK:SMIC; 0992.HK:Lenovo; 0268.HK:Kingdee; "
    "6618.HK:JD Health; 0241.HK:Alibaba Health; 1093.HK:CSPC Pharma; 1177.HK:Sino Biopharm; "
    "2269.HK:WuXi Bio; 2359.HK:WuXi AppTec; 6160.HK:BeiGene; 1801.HK:Innovent; 3328.HK:BoCom; "
    "3968.HK:CMB; 2328.HK:PICC; 2601.HK:CPIC; 2628.HK:China Life; "
    # China A-shares (.SS / .SZ)
    "600519.SS:Kweichow Moutai; 601318.SS:Ping An; 600036.SS:CMB; 601398.SS:ICBC; 601288.SS:ABC; "
    "601939.SS:CCB; 601988.SS:BOC; 600030.SS:CITIC Securities; 601166.SS:Industrial Bank; "
    "600000.SS:SPDB; 601328.SS:BoCom; 600887.SS:Yili; 600276.SS:Hengrui; 603259.SS:WuXi AppTec; "
    "300760.SZ:Mindray; 300750.SZ:CATL; 002594.SZ:BYD; 000333.SZ:Midea; 000651.SZ:Gree; "
    "000858.SZ:Wuliangye; 600809.SS:Shanxi Fenjiu; 601888.SS:China Tourism; 600900.SS:Yangtze Power; "
    "600028.SS:Sinopec; 601857.SS:PetroChina; 601088.SS:China Shenhua; 600019.SS:Baosteel; "
    "601899.SS:Zijin Mining; 603993.SS:CMOC; 600309.SS:Wanhua Chemical; 600690.SS:Haier; "
    "601668.SS:CSCEC; 601390.SS:CREC; 601186.SS:CRCC; 601800.SS:CCCC; 000001.SZ:Ping An Bank; "
    "000002.SZ:Vanke; 002415.SZ:Hikvision; 002475.SZ:Luxshare; 300059.SZ:East Money; "
    "600104.SS:SAIC; 601633.SS:Great Wall Motor; 600031.SS:Sany Heavy; 601766.SS:CRRC; "
    "600050.SS:China Unicom; 600941.SS:China Mobile; 601728.SS:China Telecom; 688981.SS:SMIC; "
    "688111.SS:Kingsoft Office; 688036.SS:Transsion; 603288.SS:Foshan Haitian; 600406.SS:NARI Tech; "
    "601012.SS:LONGi; 600438.SS:Tongwei; 002460.SZ:Ganfeng Lithium; 002466.SZ:Tianqi Lithium; "
    "300124.SZ:Inovance; 300015.SZ:Aier Eye; 300274.SZ:Sungrow; 002714.SZ:Muyuan Foods; "
    "000568.SZ:Luzhou Laojiao; 600585.SS:Conch Cement; 601601.SS:CPIC; 601628.SS:China Life; "
    "601319.SS:PICC; 600016.SS:Minsheng Bank; 601169.SS:Bank of Beijing; 600346.SS:Hengli Petrochemical; "
    "600188.SS:Yankuang; 601225.SS:Shaanxi Coal; 000725.SZ:BOE; 002371.SZ:NAURA; 688012.SS:AMEC; "
    "603501.SS:Will Semi; 688008.SS:Montage; 688256.SS:Cambricon; 002230.SZ:iFlytek; "
    "300308.SZ:Zhongji Innolight; 300502.SZ:Eoptolink; 000063.SZ:ZTE; 603986.SS:GigaDevice; "
    "688041.SS:Hygon; 688271.SS:United Imaging"
)
_GLOBAL_STOCKS += _pairs(
    # Taiwan (.TW) / Korea (.KS)
    "2330.TW:TSMC; 2317.TW:Hon Hai; 2454.TW:MediaTek; 2308.TW:Delta Electronics; 2382.TW:Quanta; "
    "2303.TW:UMC; 3711.TW:ASE; 2412.TW:Chunghwa Telecom; 2881.TW:Fubon; 2882.TW:Cathay; 2891.TW:CTBC; "
    "2886.TW:Mega; 2884.TW:E.Sun; 2885.TW:Yuanta; 1301.TW:Formosa Plastics; 1303.TW:Nan Ya Plastics; "
    "2002.TW:China Steel; 1216.TW:Uni-President; 2603.TW:Evergreen Marine; 2609.TW:Yang Ming; "
    "3008.TW:LARGAN; 2379.TW:Realtek; 3034.TW:Novatek; 3231.TW:Wistron; 2357.TW:Asus; 2353.TW:Acer; "
    "2377.TW:Micro-Star; 2395.TW:Advantech; 6669.TW:Wiwynn; 2383.TW:Elite Material; 2409.TW:AUO; "
    "005930.KS:Samsung Electronics; 000660.KS:SK Hynix; 373220.KS:LG Energy Solution; "
    "207940.KS:Samsung Biologics; 005380.KS:Hyundai Motor; 000270.KS:Kia; 068270.KS:Celltrion; "
    "035420.KS:NAVER; 035720.KS:Kakao; 051910.KS:LG Chem; 006400.KS:Samsung SDI; 005490.KS:POSCO Holdings; "
    "105560.KS:KB Financial; 055550.KS:Shinhan; 086790.KS:Hana; 316140.KS:Woori; 032830.KS:Samsung Life; "
    "015760.KS:KEPCO; 033780.KS:KT&G; 017670.KS:SK Telecom; 030200.KS:KT; 032640.KS:LG Uplus; "
    "009150.KS:Samsung Electro-Mechanics; 018260.KS:Samsung SDS; 010130.KS:Korea Zinc; 011200.KS:HMM; "
    "034730.KS:SK Inc; 096770.KS:SK Innovation; 010950.KS:S-Oil; 051900.KS:LG H&H; 090430.KS:Amorepacific; "
    "097950.KS:CJ CheilJedang; 271560.KS:Orion; 004370.KS:Nongshim; 302440.KS:SK Bioscience; "
    "028260.KS:Samsung C&T; 012330.KS:Hyundai Mobis; 011070.KS:LG Innotek; 066570.KS:LG Electronics; "
    "003550.KS:LG Corp; 003670.KS:POSCO Future M; 247540.KS:Ecopro BM; 086520.KS:Ecopro; "
    "402340.KS:SK Square; 352820.KS:HYBE; 259960.KS:Krafton; 036570.KS:NCSoft; 251270.KS:Netmarble; "
    "263750.KS:Pearl Abyss; 240810.KS:Wonik IPS; 403870.KS:HPSP; 042700.KS:Hanmi Semiconductor; "
    "000990.KS:DB HiTek; "
    # India (.NS / .BO)
    "RELIANCE.NS:Reliance Industries; TCS.NS:TCS; HDFCBANK.NS:HDFC Bank; ICICIBANK.NS:ICICI Bank; "
    "INFY.NS:Infosys; BHARTIARTL.NS:Bharti Airtel; SBIN.NS:State Bank of India; ITC.NS:ITC; "
    "LT.NS:Larsen & Toubro; HINDUNILVR.NS:Hindustan Unilever; AXISBANK.NS:Axis Bank; "
    "KOTAKBANK.NS:Kotak Mahindra; BAJFINANCE.NS:Bajaj Finance; MARUTI.NS:Maruti Suzuki; "
    "SUNPHARMA.NS:Sun Pharma; HCLTECH.NS:HCL Technologies; TITAN.NS:Titan; ULTRACEMCO.NS:UltraTech; "
    "ASIANPAINT.NS:Asian Paints; NESTLEIND.NS:Nestle India; WIPRO.NS:Wipro; TECHM.NS:Tech Mahindra; "
    "POWERGRID.NS:Power Grid; NTPC.NS:NTPC; ONGC.NS:ONGC; COALINDIA.NS:Coal India; ADANIENT.NS:Adani Ent; "
    "ADANIPORTS.NS:Adani Ports; TATAMOTORS.NS:Tata Motors; TATASTEEL.NS:Tata Steel; JSWSTEEL.NS:JSW Steel; "
    "HINDALCO.NS:Hindalco; M&M.NS:Mahindra & Mahindra; BAJAJ-AUTO.NS:Bajaj Auto; EICHERMOT.NS:Eicher; "
    "HEROMOTOCO.NS:Hero MotoCorp; DRREDDY.NS:Dr Reddy's; CIPLA.NS:Cipla; DIVISLAB.NS:Divis Labs; "
    "APOLLOHOSP.NS:Apollo Hospitals; MAXHEALTH.NS:Max Healthcare; BAJAJFINSV.NS:Bajaj Finserv; "
    "SBILIFE.NS:SBI Life; HDFCLIFE.NS:HDFC Life; GRASIM.NS:Grasim; BRITANNIA.NS:Britannia; "
    "DMART.NS:Avenue Supermarts; TRENT.NS:Trent; DLF.NS:DLF; GODREJCP.NS:Godrej Consumer; DABUR.NS:Dabur; "
    "MARICO.NS:Marico; COLPAL.NS:Colgate-Palmolive India; PIDILITIND.NS:Pidilite; HAVELLS.NS:Havells; "
    "SIEMENS.NS:Siemens India; ABB.NS:ABB India; BEL.NS:Bharat Electronics; HAL.NS:Hindustan Aeronautics; "
    "BHEL.NS:BHEL; IOC.NS:IOC; BPCL.NS:BPCL; HPCL.NS:HPCL; GAIL.NS:GAIL; VEDL.NS:Vedanta; SAIL.NS:SAIL; "
    "NMDC.NS:NMDC; TATAPOWER.NS:Tata Power; ADANIGREEN.NS:Adani Green; ADANIPOWER.NS:Adani Power; "
    "TATACONSUM.NS:Tata Consumer; INDUSINDBK.NS:IndusInd Bank; PNB.NS:PNB; CANBK.NS:Canara Bank; "
    "BANKBARODA.NS:Bank of Baroda; IDFCFIRSTB.NS:IDFC First Bank; FEDERALBNK.NS:Federal Bank; "
    "AUBANK.NS:AU Small Finance; CHOLAFIN.NS:Cholamandalam; SHRIRAMFIN.NS:Shriram Finance; "
    "LICHSGFIN.NS:LIC Housing Finance; RECLTD.NS:REC; PFC.NS:PFC; IRFC.NS:IRFC; RVNL.NS:RVNL; "
    "IRCTC.NS:IRCTC; CONCOR.NS:CONCOR; INDIGO.NS:IndiGo; JUBLFOOD.NS:Jubilant FoodWorks; NAUKRI.NS:Info Edge; "
    "ZYDUSLIFE.NS:Zydus Lifesciences; LUPIN.NS:Lupin; AUROPHARMA.NS:Aurobindo Pharma; ALKEM.NS:Alkem; "
    "TORNTPHARM.NS:Torrent Pharma; GLENMARK.NS:Glenmark; BIOCON.NS:Biocon; MANKIND.NS:Mankind Pharma; "
    "MOTHERSON.NS:Samvardhana Motherson; BOSCHLTD.NS:Bosch; BALKRISIND.NS:Balkrishna Industries; MRF.NS:MRF; "
    "APOLLOTYRE.NS:Apollo Tyres; EXIDEIND.NS:Exide; POLYCAB.NS:Polycab; KEI.NS:KEI Industries; "
    "CUMMINSIND.NS:Cummins India; THERMAX.NS:Thermax; SUZLON.NS:Suzlon; INOXWIND.NS:Inox Wind; "
    "ETERNAL.NS:Eternal (Zomato); PAYTM.NS:One97 Communications; SWIGGY.NS:Swiggy"
)
_GLOBAL_STOCKS += _pairs(
    # Canada (.TO)
    "RY.TO:Royal Bank; TD.TO:TD Bank; BNS.TO:Scotiabank; BMO.TO:BMO; CM.TO:CIBC; ENB.TO:Enbridge; "
    "TRP.TO:TC Energy; CNQ.TO:Canadian Natural; SU.TO:Suncor; IMO.TO:Imperial Oil; CVE.TO:Cenovus; "
    "PPL.TO:Pembina; TOU.TO:Tourmaline; FTS.TO:Fortis; EMA.TO:Emera; H.TO:Hydro One; BIP-UN.TO:BIP; "
    "BEP-UN.TO:BEP; BCE.TO:BCE; T.TO:TELUS; RCI-B.TO:Rogers; QSR.TO:Restaurant Brands; CNR.TO:CN Rail; "
    "CP.TO:CPKC; WCN.TO:Waste Connections; GIB-A.TO:CGI; CSU.TO:Constellation Software; OTEX.TO:OpenText; "
    "SHOP.TO:Shopify; DOL.TO:Dollarama; L.TO:Loblaw; MRU.TO:Metro; EMP-A.TO:Empire; SAP.TO:Saputo; "
    "WN.TO:George Weston; ATD.TO:Alimentation Couche-Tard; TRI.TO:Thomson Reuters; MFC.TO:Manulife; "
    "SLF.TO:Sun Life; IFC.TO:Intact Financial; FFH.TO:Fairfax; GWO.TO:Great-West Lifeco; POW.TO:Power Corp; "
    "NA.TO:National Bank; BAM.TO:Brookfield AM; BN.TO:Brookfield Corp; ABX.TO:Barrick Gold; AEM.TO:Agnico Eagle; "
    "K.TO:Kinross; WPM.TO:Wheaton Precious; FNV.TO:Franco-Nevada; NTR.TO:Nutrien; CCO.TO:Cameco; "
    "U-UN.TO:Sprott Uranium; ERO.TO:Ero Copper; IVN.TO:Ivanhoe Mines; TECK-B.TO:Teck Resources; "
    "FM.TO:First Quantum; LUN.TO:Lundin Mining; HBM.TO:Hudbay; AC.TO:Air Canada; CAR-UN.TO:Canadian Apartments; "
    "REI-UN.TO:RioCan REIT; IIP-UN.TO:InterRent REIT; DIR-UN.TO:Dream Industrial; CHP-UN.TO:Choice Properties; "
    "GRT-UN.TO:Granite REIT; SRU-UN.TO:SmartCentres; "
    # Australia (.AX) / NZ (.NZ)
    "BHP.AX:BHP; RIO.AX:Rio Tinto; FMG.AX:Fortescue; CBA.AX:Commonwealth Bank; WBC.AX:Westpac; "
    "ANZ.AX:ANZ; NAB.AX:NAB; MQG.AX:Macquarie; WES.AX:Wesfarmers; WOW.AX:Woolworths; COL.AX:Coles; "
    "TLS.AX:Telstra; TPG.AX:TPG Telecom; ORG.AX:Origin Energy; STO.AX:Santos; WDS.AX:Woodside; "
    "AMC.AX:Amcor; QBE.AX:QBE; IAG.AX:IAG; SUN.AX:Suncorp; CSL.AX:CSL; COH.AX:Cochlear; RMD.AX:ResMed; "
    "SHL.AX:Sonic Healthcare; RHC.AX:Ramsay Health; MPL.AX:Medibank; ALL.AX:Aristocrat; TCL.AX:Transurban; "
    "SCG.AX:SCA Property; GMG.AX:Goodman Group; DXS.AX:Dexus; GPT.AX:GPT Group; VCX.AX:Vicinity Centres; "
    "SGP.AX:Stockland; MGR.AX:Mirvac; BXB.AX:Brambles; JHX.AX:James Hardie; BLD.AX:Boral; ABC.AX:Adbri; "
    "MIN.AX:Mineral Resources; S32.AX:South32; IGO.AX:IGO; PLS.AX:Pilbara Minerals; AKE.AX:Arcadium Lithium; "
    "WTC.AX:WiseTech; XRO.AX:Xero; REA.AX:REA Group; CAR.AX:Carsales; SEK.AX:SEEK; CPU.AX:Computershare; "
    "NXT.AX:NextDC; AMP.AX:AMP; BEN.AX:Bendigo Bank; BOQ.AX:Bank of Queensland; "
    "PME.AX:Pro Medicus; ALU.AX:Altium; ZIP.AX:Zip Co; TLX.AX:Telix Pharma; DRO.AX:DroneShield; "
    "EOS.AX:Electro Optic Systems; CAT.AX:Catapult; FPH.NZ:Fisher & Paykel; AIR.NZ:Air New Zealand; "
    "FBU.NZ:Fletcher Building; MEL.NZ:Meridian Energy; CEN.NZ:Contact Energy; GNE.NZ:Genesis Energy; "
    "SPK.NZ:Spark NZ; VCT.NZ:Vector; SKC.NZ:SkyCity; RYM.NZ:Ryman Healthcare; SUM.NZ:Summerset; "
    "ARG.NZ:Argosy Property; PCT.NZ:Precinct Properties; GMT.NZ:Goodman Property; KPG.NZ:Kiwi Property; "
    "IFT.NZ:Infratil; MFT.NZ:Mainfreight; WHS.NZ:The Warehouse; NZX.NZ:NZX; "
    # Brazil (.SA) / Mexico (.MX) / South Africa (.JO)
    "PETR4.SA:Petrobras; PETR3.SA:Petrobras Ord; VALE3.SA:Vale; ITUB4.SA:Itau Unibanco; BBDC4.SA:Bradesco; "
    "BBAS3.SA:Banco do Brasil; B3SA3.SA:B3; ABEV3.SA:Ambev; WEGE3.SA:WEG; SUZB3.SA:Suzano; RENT3.SA:Localiza; "
    "LREN3.SA:Lojas Renner; MGLU3.SA:Magazine Luiza; VIVT3.SA:Telefonica Brasil; RADL3.SA:Raia Drogasil; "
    "RDOR3.SA:Rede D'Or; HAPV3.SA:Hapvida; BPAC11.SA:BTG Pactual; SANB11.SA:Santander Brasil; "
    "ITSA4.SA:Itausa; EQTL3.SA:Equatorial; ELET3.SA:Eletrobras; CMIG4.SA:Cemig; CPLE6.SA:Copel; "
    "EGIE3.SA:Engie Brasil; SBSP3.SA:Sabesp; CSAN3.SA:Cosan; UGPA3.SA:Ultrapar; PRIO3.SA:PRIO; "
    "CPFE3.SA:CPFL Energia; TAEE11.SA:Taesa; TOTS3.SA:Totvs; NTCO3.SA:Natura; EMBR3.SA:Embraer; "
    "BRFS3.SA:BRF; JBSS3.SA:JBS; MRFG3.SA:Marfrig; CRFB3.SA:Carrefour Brasil; ASAI3.SA:Assai; "
    "KLBN11.SA:Klabin; BRKM5.SA:Braskem; GOAU4.SA:Gerdau Metalurgica; GGBR4.SA:Gerdau; CSNA3.SA:CSN; "
    "USIM5.SA:Usiminas; "
    "AMXB.MX:America Movil; BIMBOA.MX:Grupo Bimbo; CEMEXCPO.MX:Cemex; FEMSAUBD.MX:FEMSA; WALMEX.MX:Walmart Mexico; "
    "GFNORTEO.MX:Banorte; GMEXICOB.MX:Grupo Mexico; KOFUBL.MX:Coca-Cola FEMSA; TLEVICPO.MX:Televisa; "
    "ASURB.MX:ASUR; OMAB.MX:OMA; GAPB.MX:GAP; ORBIA.MX:Orbia; ALFAA.MX:Alfa; ALSEA.MX:Alsea; "
    "GRUMAB.MX:Gruma; CUERVO.MX:Becle; KIMBERA.MX:Kimberly-Clark Mexico; PEOLES.MX:Penoles; "
    "NPN.JO:Naspers; PRX.JO:Prosus; AGL.JO:Anglo American; ANG.JO:AngloGold Ashanti; GLD.JO:Gold Fields; "
    "HAR.JO:Harmony Gold; SSW.JO:Sibanye-Stillwater; IMP.JO:Impala Platinum; AMS.JO:Anglo Platinum; "
    "SOL.JO:Sasol; FSR.JO:FirstRand; SBK.JO:Standard Bank; ABSA.JO:Absa; NED.JO:Nedbank; CPI.JO:Capitec; "
    "MTN.JO:MTN; VOD.JO:Vodacom; TKG.JO:Telkom SA; DSY.JO:Discovery; SLM.JO:Sanlam; OMU.JO:Old Mutual; "
    "BID.JO:Bid Corp; SHP.JO:Shoprite; WHL.JO:Woolworths SA; CLS.JO:Clicks; PIK.JO:Pick n Pay; "
    "APN.JO:Aspen; ARI.JO:African Rainbow; S32.JO:South32; KIO.JO:Kumba; EXX.JO:Exxaro; GRT.JO:Growthpoint; "
    "TFG.JO:Foschini; TRU.JO:Truworths; PPC.JO:PPC"
)
_GLOBAL_STOCKS += _pairs(
    # Singapore (.SI) / Indonesia (.JK) / Malaysia (.KL) / Thailand (.BK) / Philippines (.PS)
    "D05.SI:DBS; O39.SI:OCBC; U11.SI:UOB; Z74.SI:Singtel; C38U.SI:CapitaLand Integrated; "
    "A17U.SI:CapitaLand Ascendas; C09.SI:City Developments; S63.SI:ST Engineering; S68.SI:SGX; "
    "Y92.SI:Thai Beverage; G13.SI:Genting Singapore; V03.SI:Venture; F34.SI:Wilmar; C6L.SI:SIA; "
    "S58.SI:SATS; BN4.SI:Keppel; U96.SI:Sembcorp; BS6.SI:Yangzijiang; C31.SI:CapitaLand Investment; "
    "AJBU.SI:Keppel DC REIT; N2IU.SI:Mapletree Pan Asia; M44U.SI:Mapletree Logistics; ME8U.SI:Mapletree Industrial; "
    "T82U.SI:Suntec REIT; C61U.SI:CapitaLand Ascott; K71U.SI:Keppel REIT; "
    "BBCA.JK:Bank Central Asia; BBRI.JK:Bank Rakyat; BMRI.JK:Bank Mandiri; BBNI.JK:Bank Negara Indonesia; "
    "TLKM.JK:Telkom Indonesia; ASII.JK:Astra International; UNVR.JK:Unilever Indonesia; ICBP.JK:Indofood CBP; "
    "INDF.JK:Indofood; HMSP.JK:HM Sampoerna; GGRM.JK:Gudang Garam; KLBF.JK:Kalbe Farma; BYAN.JK:Bayan Resources; "
    "ADRO.JK:Alamtri Resources; PTBA.JK:Bukit Asam; ITMG.JK:Indo Tambangraya; "
    "UNTR.JK:United Tractors; AMRT.JK:Alfamart; CPIN.JK:Charoen Pokphand; SMGR.JK:Semen Indonesia; "
    "INTP.JK:Indocement; BRPT.JK:Barito Pacific; TPIA.JK:Chandra Asri; BREN.JK:Barito Renewables; "
    "PGAS.JK:Perusahaan Gas; MEDC.JK:Medco Energi; ANTM.JK:Aneka Tambang; INCO.JK:Vale Indonesia; "
    "MDKA.JK:Merdeka Copper; TOWR.JK:Sarana Menara; MTEL.JK:Dayamitra; EXCL.JK:XL Axiata; ISAT.JK:Indosat; "
    "SCMA.JK:Surya Citra Media; MNCN.JK:Media Nusantara; "
    "MAYBANK.KL:Maybank; CIMB.KL:CIMB; PBBANK.KL:Public Bank; RHBANK.KL:RHB; HLBANK.KL:Hong Leong; "
    "AMBANK.KL:AmBank; TENAGA.KL:Tenaga Nasional; PETDAG.KL:Petronas Dagangan; PETGAS.KL:Petronas Gas; "
    "PCHEM.KL:Petronas Chemicals; AXIATA.KL:Axiata; MAXIS.KL:Maxis; CDB.KL:CelcomDigi; IOICORP.KL:IOI Corp; "
    "SIME.KL:Sime Darby; KLK.KL:KL Kepong; GENM.KL:Genting Malaysia; GENTING.KL:Genting; MISC.KL:MISC; "
    "IHH.KL:IHH Healthcare; TOPGLOV.KL:Top Glove; HARTA.KL:Hartalega; NESTLE.KL:Nestle Malaysia; "
    "QL.KL:QL Resources; AIRPORT.KL:Malaysia Airports; CAPITALA.KL:Capital A; MRDIY.KL:MR DIY; PPB.KL:PPB; "
    "YTL.KL:YTL Corp; YTLPOWR.KL:YTL Power; TM.KL:Telekom Malaysia; SUNWAY.KL:Sunway; GAMUDA.KL:Gamuda; IJM.KL:IJM; "
    "PTT.BK:PTT; PTTEP.BK:PTTEP; PTTOR.BK:PTT Oil & Retail; DELTA.BK:Delta Electronics Thailand; AOT.BK:Airports of Thailand; "
    "CPALL.BK:CP All; CPF.BK:Charoen Pokphand Foods; SCC.BK:Siam Cement; SCB.BK:SCB X; KBANK.BK:Kasikornbank; "
    "KTB.BK:Krungthai; BBL.BK:Bangkok Bank; TTB.BK:TMBThanachart; ADVANC.BK:Advanced Info; TRUE.BK:True Corp; "
    "GULF.BK:Gulf Energy; BGRIM.BK:B.Grimm; GPSC.BK:Global Power Synergy; PTTGC.BK:PTT Global Chemical; "
    "IVL.BK:Indorama Ventures; TOP.BK:Thai Oil; CRC.BK:Central Retail; HMPRO.BK:HomePro; GLOBAL.BK:Siam Global House; "
    "CPN.BK:Central Pattana; MINT.BK:Minor International; AWC.BK:Asset World; ERW.BK:ERW; BH.BK:Bumrungrad; "
    "BDMS.BK:Bangkok Dusit; RATCH.BK:RATCH; EGCO.BK:EGCO; BANPU.BK:Banpu; TU.BK:Thai Union; CBG.BK:Carabao; "
    "MTC.BK:Muangthai Capital; SAWAD.BK:Srisawad; KTC.BK:KTC; LH.BK:Land & Houses; AP.BK:AP Thailand; QH.BK:Quality Houses; "
    "SCGP.BK:SCG Packaging; AMATA.BK:Amata; WHA.BK:WHA Corp; BTS.BK:BTS Group; "
    "BDO.PS:BDO Unibank; BPI.PS:Bank of the Philippine Islands; MBT.PS:Metrobank; SECB.PS:Security Bank; "
    "SM.PS:SM Investments; SMPH.PS:SM Prime; SMIC.PS:SMIC; ALI.PS:Ayala Land; AYALA.PS:Ayala Corp; "
    "GTCAP.PS:GT Capital; JFC.PS:Jollibee; URC.PS:Universal Robina; MER.PS:Manila Electric; AP.PS:Aboitiz Power; "
    "ACEN.PS:ACEN; GLO.PS:Globe Telecom; TEL.PS:PLDT; ICT.PS:ICTSI; DMC.PS:DMCI; SMC.PS:San Miguel; "
    "MPI.PS:Metro Pacific; FGEN.PS:First Gen; FPH.PS:First Philippine Holdings"
)
_GLOBAL_STOCKS += _pairs(
    # Israel (.TA) / Saudi (.SR) / UAE (.AE) / Qatar (.QA) / Turkey (.IS) / Argentina (.BA)
    "TEVA.TA:Teva; NICE.TA:NICE; CHKP.TA:Check Point; ESLT.TA:Elbit Systems; ICL.TA:ICL Group; "
    "LUMI.TA:Bank Leumi; POLI.TA:Bank Hapoalim; MZTF.TA:Mizrahi-Tefahot; DSCT.TA:Israel Discount Bank; "
    "FIBI.TA:First International; BEZQ.TA:Bezeq; NVMI.TA:Nova; CAMT.TA:Camtek; TSEM.TA:Tower Semiconductor; "
    "WIX.TA:Wix; "
    "2222.SR:Saudi Aramco; 1120.SR:Al Rajhi Bank; 2010.SR:SABIC; 1180.SR:SNB; 1211.SR:Maaden; "
    "1150.SR:Alinma Bank; 1140.SR:Bank Albilad; 1010.SR:Riyad Bank; 1050.SR:SABB; 1080.SR:Arab National Bank; "
    "1060.SR:Saudi Awwal Bank; 4013.SR:Dr Sulaiman Al Habib; 7010.SR:STC; 7020.SR:Mobily; 7030.SR:Zain KSA; "
    "4300.SR:Dar Al Arkan; 4220.SR:Emaar Economic City; 4250.SR:Jabal Omar; 2280.SR:Almarai; 8210.SR:Bupa Arabia; "
    "8010.SR:Tawuniya; 2350.SR:Saudi Kayan; 2380.SR:Petro Rabigh; 2310.SR:Sipchem; 2020.SR:SABIC Agri; "
    "FAB.AE:First Abu Dhabi Bank; EMIRATESNBD.AE:Emirates NBD; ADCB.AE:ADCB; DIB.AE:Dubai Islamic Bank; "
    "EAND.AE:e&; ALDAR.AE:Aldar Properties; EMAAR.AE:Emaar Properties; DEWA.AE:DEWA; TAQA.AE:TAQA; "
    "ADNOCGAS.AE:ADNOC Gas; ADNOCDRILL.AE:ADNOC Drilling; ADNOCDIST.AE:ADNOC Distribution; ADNOCLOG.AE:ADNOC L&S; "
    "IHC.AE:IHC; ALPHADHABI.AE:Alpha Dhabi; ADIB.AE:ADIB; SALIK.AE:Salik; PARKIN.AE:Parkin; TABREED.AE:Tabreed; "
    "AIRARABIA.AE:Air Arabia; DU.AE:du; "
    "QNBK.QA:QNB; CBQK.QA:Commercial Bank; MARK.QA:Masraf Al Rayan; QIBK.QA:Qatar Islamic Bank; "
    "DHBK.QA:Doha Bank; QIIK.QA:Qatar International Islamic; ORDS.QA:Ooredoo; IQCD.QA:Industries Qatar; "
    "QEWS.QA:Qatar Electricity; QGTS.QA:Nakilat; QFLS.QA:Qatar Fuel; MERS.QA:Al Meera; MCCS.QA:Mannai; "
    "AHCS.QA:Aamal; ERES.QA:Ezdan; BRES.QA:Barwa; UDCD.QA:United Development; QNCD.QA:Qatar National Cement; "
    "MPHC.QA:Mesaieed Petrochemical; QAMC.QA:Qatar Aluminium; BLDN.QA:Baladna; "
    "THYAO.IS:Turkish Airlines; ASELS.IS:Aselsan; BIMAS.IS:BIM; EREGL.IS:Eregli; GARAN.IS:Garanti BBVA; "
    "AKBNK.IS:Akbank; ISCTR.IS:Is Bankasi; KCHOL.IS:Koc Holding; SISE.IS:Sisecam; TUPRS.IS:Tupras; "
    "FROTO.IS:Ford Otosan; TOASO.IS:Tofas; SAHOL.IS:Sabanci; YKBNK.IS:Yapi Kredi; TCELL.IS:Turkcell; "
    "TTKOM.IS:Turk Telekom; PETKM.IS:Petkim; SASA.IS:Sasa; HEKTS.IS:Hektas; "
    "GGAL.BA:Grupo Galicia; BMA.BA:Banco Macro; BBAR.BA:BBVA Argentina; SUPV.BA:Grupo Supervielle; "
    "PAMP.BA:Pampa Energia; TGSU2.BA:Transportadora Gas del Sur; YPFD.BA:YPF; CEPU.BA:Central Puerto; "
    "EDN.BA:Edenor; TRAN.BA:Transener; ALUA.BA:Aluar; TXAR.BA:Ternium Argentina; MIRG.BA:Mirgor; "
    "LOMA.BA:Loma Negra; BYMA.BA:BYMA; "
    # Chile (.SN)
    "SQM-B.SN:SQM; CHILE.SN:Banco de Chile; CENCOSUD.SN:Cencosud; FALABELLA.SN:Falabella; COPEC.SN:Copec; "
    "ENELAM.SN:Enel Americas; COLBUN.SN:Colbun; AESANDES.SN:AES Andes; AGUAS-A.SN:Aguas Andinas; "
    "ANDINA-B.SN:Embotelladora Andina; CCU.SN:CCU; CONCHATORO.SN:Concha y Toro; VAPORES.SN:CSAV; "
    "CAP.SN:CAP; IAM.SN:IAM; ENTEL.SN:Entel; RIPLEY.SN:Ripley; PARAUCO.SN:Parque Arauco; "
    "MALLPLAZA.SN:Plaza; SECURITY.SN:Banco Security; BCI.SN:Banco BCI; ITAUCL.SN:Itau Chile; "
    "BSANTANDER.SN:Santander Chile; CMPC.SN:CMPC; SONDA.SN:Sonda; SMU.SN:SMU; FORUS.SN:Forus"
)

_COMMODITIES = _pairs(
    "GC=F:Gold; SI=F:Silver; CL=F:WTI Crude Oil; BZ=F:Brent Crude; HG=F:Copper; "
    "PL=F:Platinum; PA=F:Palladium; NG=F:Natural Gas; ZC=F:Corn; ZW=F:Wheat; "
    "ZS=F:Soybeans; KC=F:Coffee; SB=F:Sugar; CC=F:Cocoa; CT=F:Cotton; "
    "ZL=F:Soybean Oil; ZM=F:Soybean Meal; LE=F:Live Cattle; HE=F:Lean Hogs; "
    "OJ=F:Orange Juice; RB=F:RBOB Gasoline; HO=F:Heating Oil"
)

_ETFS = _pairs(
    "SPY:S&P 500; QQQ:Nasdaq 100; IWM:Russell 2000; DIA:Dow Jones; VTI:Total Market; "
    "VOO:S&P 500 Vanguard; GLD:Gold ETF; SLV:Silver ETF; USO:Oil ETF; UNG:Natural Gas ETF; "
    "TLT:20+ Yr Treasury; IEF:7-10 Yr Treasury; HYG:High Yield Corp; LQD:Inv Grade Corp; "
    "XLF:Financials; XLK:Technology; XLE:Energy; XLV:Health Care; XLI:Industrials; "
    "XLP:Consumer Staples; XLY:Consumer Disc; XLU:Utilities; XLB:Materials; XLRE:Real Estate; "
    "XLC:Communication; EEM:Emerging Markets; EFA:EAFE; VGK:Europe; VWO:Emerging; "
    "EWJ:Japan; FXI:China Large Cap; MCHI:China; INDA:India; EWZ:Brazil; EWW:Mexico; "
    "EWG:Germany; EWU:UK; EWQ:France; EWY:South Korea; EWT:Taiwan; VNQ:Real Estate; "
    "ARKK:ARK Innovation; SMH:Semiconductors; SOXX:Semis; IBB:Biotech; XBI:Biotech Equal; "
    "KRE:Regional Banks; KBE:Banks; ITA:Defense; JETS:Airlines; XOP:Oil & Gas E&P; "
    "OIH:Oil Services; GDX:Gold Miners; GDXJ:Junior Gold Miners; XME:Metals & Mining; "
    "PAVE:Infrastructure; ICLN:Clean Energy; TAN:Solar; LIT:Lithium; REMX:Rare Earth; "
    "COPX:Copper Miners; URA:Uranium; IBIT:iShares Bitcoin; FBTC:Fidelity Bitcoin"
)

def _dedupe_pairs(pairs) -> list:
    seen, out = set(), []
    for item in pairs:
        sym, nm = item[0], item[1]
        if not sym or sym in seen:
            continue
        seen.add(sym)
        out.append((sym, nm))
    return out


STATIC_UNIVERSE = {
    "Stocks": _dedupe_pairs(_US_STOCKS),
    "Global Stocks": _dedupe_pairs(_GLOBAL_STOCKS),
    "Crypto": _dedupe_pairs(_CRYPTO),
    "Commodities": _dedupe_pairs(_COMMODITIES),
    "ETFs": _dedupe_pairs(_ETFS),
}

# Globals refreshed at runtime by refresh_universe()
ASSET_CLASSES = {k: list(v) for k, v in STATIC_UNIVERSE.items()}
ALL_SYMBOLS = _dedupe_pairs([(sym, cls) for cls, syms in ASSET_CLASSES.items() for sym, _nm in syms])
UNIVERSE_META = {"updated": "built-in", "us_source": "built-in fallback", "crypto_source": "built-in fallback"}

_WIKI_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; PaperTraderUniverse/1.0)"}
_WIKI_SP_TITLES = [
    "List_of_S%26P_500_companies",
    "List_of_S%26P_400_companies",
    "List_of_S%26P_600_companies",
]
_CRYPTO_SKIP = {
    "USDT", "USDC", "DAI", "FDUSD", "USDE", "USDS", "BUSD", "TUSD", "USDP", "PYUSD",
    "USDD", "FRAX", "LUSD", "RLUSD", "USD1", "USDT0", "USD0", "USDF", "USR", "XUSD",
    "USDX", "EURC", "EURT", "GUSD", "USTC", "BFUSD", "STETH", "WSTETH", "WBTC", "WETH",
    "WEETH", "CBBTC", "USDS", "SUSDE", "USDC.E", "FDUSD", "USDG", "XAUT", "PAXG",
}


def _fetch_sp_universe() -> list:
    """Fetch S&P 500/400/600 constituents from Wikipedia (~1500 US stocks)."""
    pairs = []
    try:
        import requests
    except Exception:
        return pairs
    for title in _WIKI_SP_TITLES:
        try:
            r = requests.get("https://en.wikipedia.org/wiki/" + title, headers=_WIKI_HEADERS, timeout=15)
            if r.status_code != 200:
                continue
            tables = pd.read_html(io.StringIO(r.text))
            if not tables:
                continue
            df = tables[0]
            sym_col = next((c for c in df.columns if str(c).strip().lower() == "symbol"), None)
            name_col = next((c for c in df.columns if str(c).strip().lower() in ("security", "company")), None)
            if sym_col is None:
                continue
            for _, row in df.iterrows():
                sym = str(row[sym_col]).strip()
                nm = str(row[name_col]).strip() if name_col is not None else sym
                if not sym or sym.lower() == "nan":
                    continue
                pairs.append((sym.replace(".", "-"), nm))
        except Exception:
            continue
    return pairs


def _fetch_crypto_universe(limit: int = 250) -> list:
    """Fetch top crypto by market cap from CoinGecko (free, no key)."""
    out = []
    try:
        import requests
        r = requests.get(
            "https://api.coingecko.com/api/v3/coins/markets",
            params={"vs_currency": "usd", "order": "market_cap_desc", "per_page": 250,
                    "page": 1, "sparkline": "false"},
            headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"},
            timeout=15,
        )
        if r.status_code != 200:
            return out
        seen = set()
        for c in r.json():
            sym = str(c.get("symbol", "")).upper().strip()
            if not sym or not sym.isalnum() or len(sym) > 10 or sym in _CRYPTO_SKIP or sym in seen:
                continue
            seen.add(sym)
            out.append((f"{sym}-USD", str(c.get("name") or sym)))
            if len(out) >= limit:
                break
    except Exception:
        pass
    return out


def _universe_cache_path() -> str:
    return os.path.join(DATA_DIR, "universe_cache.json")


def load_extended_universe(force: bool = False) -> dict:
    """Full universe: static lists + live S&P 1500 + CoinGecko top-250 crypto (24h cache)."""
    cache_file = _universe_cache_path()
    cached = None
    if not force:
        try:
            if os.path.exists(cache_file):
                age = datetime.now().timestamp() - os.path.getmtime(cache_file)
                if age < 86400:
                    with open(cache_file, "r", encoding="utf-8") as f:
                        cached = json.load(f)
        except Exception:
            cached = None
    if isinstance(cached, dict) and cached.get("Stocks"):
        return cached

    us = _dedupe_pairs(_fetch_sp_universe())
    crypto_live = _dedupe_pairs(_fetch_crypto_universe(250))
    stocks = us if len(us) >= 100 else list(STATIC_UNIVERSE["Stocks"])
    crypto = _dedupe_pairs(list(STATIC_UNIVERSE["Crypto"]) + crypto_live) if crypto_live else list(STATIC_UNIVERSE["Crypto"])
    universe = {
        "Stocks": [list(p) for p in stocks],
        "Global Stocks": [list(p) for p in STATIC_UNIVERSE["Global Stocks"]],
        "Crypto": [list(p) for p in crypto],
        "Commodities": [list(p) for p in STATIC_UNIVERSE["Commodities"]],
        "ETFs": [list(p) for p in STATIC_UNIVERSE["ETFs"]],
        "_meta": {
            "updated": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "us_source": "S&P 500+400+600 (Wikipedia)" if len(us) >= 100 else "built-in fallback",
            "crypto_source": "CoinGecko top 250 + built-in" if crypto_live else "built-in fallback",
        },
    }
    try:
        ensure_dir()
        with open(cache_file, "w", encoding="utf-8") as f:
            json.dump(universe, f)
    except Exception:
        pass
    return universe


def apply_universe(universe: dict):
    """Update global ASSET_CLASSES / ALL_SYMBOLS from a universe dict."""
    global ASSET_CLASSES, ALL_SYMBOLS, UNIVERSE_META
    ASSET_CLASSES = {k: [tuple(p) for p in v] for k, v in universe.items() if not str(k).startswith("_")}
    ALL_SYMBOLS = _dedupe_pairs([(sym, cls) for cls, syms in ASSET_CLASSES.items() for sym, _nm in syms])
    UNIVERSE_META = universe.get("_meta", {})


def refresh_universe(force: bool = False):
    """Load extended universe (24h cached) and update globals. Never raises."""
    try:
        apply_universe(load_extended_universe(force=force))
    except Exception:
        try:
            apply_universe({k: [list(p) for p in v] for k, v in STATIC_UNIVERSE.items()})
        except Exception:
            pass


def _stride_sample(items: list, limit: int) -> list:
    """Pick `limit` items evenly spread across a list (alphabetical tickers → broad coverage)."""
    if limit <= 0 or limit >= len(items):
        return list(items)
    step = len(items) / float(limit)
    return [items[min(int(i * step), len(items) - 1)] for i in range(limit)]


# Curated liquid auto-trading universe. Matches the universe the strategy was researched on:
# US mega/large caps, major ETFs, top-10 crypto majors, liquid commodity futures.
# The previous behaviour stride-sampled ~3,000 tickers (microcaps, illiquid foreign lines and
# obscure wrapped tokens), which produced entries with far worse spreads/liquidity than the
# 5 bps cost assumption used in the backtest. Auto-Pilot now starts from this core.
LIQUID_CORE = {
    "Stocks": [
        "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "AVGO", "AMD", "NFLX",
        "JPM", "V", "MA", "XOM", "CVX", "JNJ", "PFE", "UNH", "HD", "COST",
        "WMT", "PG", "KO", "PEP", "MCD", "DIS", "BA", "CAT", "GE", "MMM",
        "CRM", "ORCL", "ADBE", "INTC", "QCOM", "TXN", "MCHP", "AZO", "PM", "LLY",
        "TMO", "ABBV",
    ],
    "ETFs": ["SPY", "QQQ", "IWM", "DIA", "GLD", "SLV", "USO", "TLT"],
    "Crypto": ["BTC-USD", "ETH-USD", "SOL-USD", "BNB-USD", "XRP-USD",
               "ADA-USD", "DOGE-USD", "AVAX-USD", "LINK-USD", "LTC-USD"],
    "Commodities": ["GC=F", "SI=F", "CL=F", "BZ=F", "NG=F", "HG=F"],
}


def _quota_sample(pools: dict, limit: int) -> list:
    """Distribute `limit` picks across class pools proportionally, then stride-sample each."""
    classes = list(pools.keys())
    total = sum(len(v) for v in pools.values())
    if limit <= 0 or limit >= total:
        return [t for c in classes for t in pools[c]]
    quotas = {c: min(len(pools[c]), max(1, int(limit * len(pools[c]) / total))) for c in classes}
    while sum(quotas.values()) > limit:
        c = max((c for c in classes if quotas[c] > 1), key=lambda c: quotas[c])
        quotas[c] -= 1
    while sum(quotas.values()) < limit:
        c = max((c for c in classes if quotas[c] < len(pools[c])),
                key=lambda c: len(pools[c]) / (quotas[c] + 1))
        quotas[c] += 1
    out = []
    for c in classes:
        out.extend(_stride_sample(pools[c], quotas[c]))
    return out


def build_scan_targets(scope: str, limit: int) -> list:
    """Build the list of (symbol, asset_class) to scan for a scope and a symbol limit.

    The first `limit` picks come from LIQUID_CORE (liquid, backtest-consistent names).
    If the requested limit is larger than the core, the remainder is stride-sampled from
    the full universe so broad scans still work.
    """
    try:
        limit = int(limit)
    except Exception:
        limit = 0
    if scope != "All asset classes":
        core = [(sym, scope) for sym in LIQUID_CORE.get(scope, [])]
        if limit <= 0 or limit <= len(core):
            return _stride_sample(core, limit) if core else _stride_sample(
                [(sym, scope) for sym, _nm in ASSET_CLASSES.get(scope, [])], limit)
        core_set = {s for s, _ in core}
        rest = [(sym, scope) for sym, _nm in ASSET_CLASSES.get(scope, []) if sym not in core_set]
        return core + _stride_sample(rest, limit - len(core))

    core_pools = {c: [(sym, c) for sym in syms if sym] for c, syms in LIQUID_CORE.items()}
    core_total = sum(len(v) for v in core_pools.values())
    if limit <= 0:
        core_pools = {c: [(sym, c) for sym, _nm in ASSET_CLASSES.get(c, [])] for c in ASSET_CLASSES}
        return [t for c in core_pools for t in core_pools[c]]
    if limit <= core_total:
        return _quota_sample(core_pools, limit)

    out = [t for c in core_pools for t in core_pools[c]]
    core_syms = {s for s, _ in out}
    classes = list(ASSET_CLASSES.keys())
    rest_pools = {c: [(sym, c) for sym, _nm in ASSET_CLASSES.get(c, []) if sym not in core_syms]
                  for c in classes}
    out.extend(_quota_sample(rest_pools, limit - len(out)))
    return out


def fetch_ticker(symbol: str, period: str = "3mo") -> Optional[yf.Ticker]:
    """Wrapper around yfinance to prevent crashes."""
    try:
        return yf.Ticker(symbol)
    except Exception:
        return None


# ─── Technical Analyst Agent (Agent 2) ─────────────────────────────────

def compute_indicators(df: pd.DataFrame):
    """Compute common technical indicators."""
    data = df.copy()
    # Moving averages
    for window in [5, 10, 20, 50, 200]:
        col = f"MA{window}"
        data[col] = data["Close"].rolling(window=window).mean()

    # RSI
    delta = data["Close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(window=14, min_periods=1).mean()
    avg_loss = loss.rolling(window=14, min_periods=1).mean()
    rs = avg_gain / avg_loss
    data["RSI"] = 100 - (100 / (1 + rs))

    # MACD
    ema12 = data["Close"].ewm(span=12, adjust=False).mean()
    ema26 = data["Close"].ewm(span=26, adjust=False).mean()
    data["MACD"] = ema12 - ema26
    data["MACD_Signal"] = data["MACD"].ewm(span=9, adjust=False).mean()

    # Bollinger Bands
    bb_mid = data["Close"].rolling(20).mean()
    bb_std = data["Close"].rolling(20).std()
    data["BB_upper"] = bb_mid + 2 * bb_std
    data["BB_lower"] = bb_mid - 2 * bb_std

    # ATR (average true range)
    high_low = data["High"] - data["Low"]
    high_close = (data["High"] - data["Close"].shift()).abs()
    low_close = (data["Low"] - data["Close"].shift()).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    data["ATR"] = tr.rolling(14).mean()

    return data


def detect_patterns(df: pd.DataFrame) -> list[dict]:
    """Detect common chart patterns from price action."""
    if len(df) < 30:
        return []

    signals = []
    closes = df["Close"].values
    highs = df["High"].values
    lows = df["Low"].values
    last = closes[-1]
    prev_close = closes[-2] if len(closes) > 1 else last

    # --- RSI readings ---
    rsi = df["RSI"].iloc[-1] if "RSI" in df.columns else 50
    if pd.notna(rsi):
        if rsi < 30:
            signals.append({"pattern": "RSI Oversold", "signal": "Bullish", "strength": 0.7,
                            "description": f"RSI at {rsi:.1f} — historically oversold region"})
        elif rsi > 70:
            signals.append({"pattern": "RSI Overbought", "signal": "Bearish", "strength": 0.7,
                            "description": f"RSI at {rsi:.1f} — overbought territory"})

    # --- MACD crossover ---
    if "MACD" in df.columns and "MACD_Signal" in df.columns:
        macd = df["MACD"].iloc[-1]
        signal = df["MACD_Signal"].iloc[-1]
        prev_macd = df["MACD"].iloc[-2] if len(df) > 1 else macd
        prev_signal = df["MACD_Signal"].iloc[-2] if len(df) > 1 else signal

        if pd.notna(macd) and pd.notna(signal):
            if prev_macd <= prev_signal and macd > signal:
                signals.append({"pattern": "MACD Bullish Cross", "signal": "Bullish", "strength": 0.8,
                                "description": "MACD crossed above signal line"})
            elif prev_macd >= prev_signal and macd < signal:
                signals.append({"pattern": "MACD Bearish Cross", "signal": "Bearish", "strength": 0.8,
                                "description": "MACD crossed below signal line"})

    # --- Moving average crossovers ---
    if all(col in df.columns for col in ["MA10", "MA20", "MA50"]):
        ma10 = df["MA10"].iloc[-1]
        ma20 = df["MA20"].iloc[-1]
        ma50 = df["MA50"].iloc[-1]

        if pd.notna(ma10) and pd.notna(ma20):
            prev_ma10 = df["MA10"].iloc[-2] if len(df) > 1 else ma10
            prev_ma20 = df["MA20"].iloc[-2] if len(df) > 1 else ma20
            if prev_ma10 <= prev_ma20 and ma10 > ma20:
                signals.append({"pattern": "Golden Cross (short)", "signal": "Bullish", "strength": 0.75,
                                "description": f"MA10 crossed above MA20"})
            elif prev_ma10 >= prev_ma20 and ma10 < ma20:
                signals.append({"pattern": "Death Cross (short)", "signal": "Bearish", "strength": 0.75,
                                "description": f"MA10 crossed below MA20"})

        if pd.notna(ma20) and pd.notna(ma50):
            prev_ma20 = df["MA20"].iloc[-2] if len(df) > 1 else ma20
            prev_ma50 = df["MA50"].iloc[-2] if len(df) > 1 else ma50
            if pd.notna(prev_ma20) and pd.notna(prev_ma50):
                if prev_ma20 <= prev_ma50 and ma20 > ma50:
                    signals.append({"pattern": "Golden Cross (medium)", "signal": "Bullish", "strength": 0.85,
                                    "description": f"MA20 crossed above MA50"})
                elif prev_ma20 >= prev_ma50 and ma20 < ma50:
                    signals.append({"pattern": "Death Cross (medium)", "signal": "Bearish", "strength": 0.85,
                                    "description": f"MA20 crossed below MA50"})

    # --- Price above/below MAs ---
    if pd.notna(ma50):
        if last > ma50:
            signals.append({"pattern": "Price Above MA50", "signal": "Bullish", "strength": 0.6,
                            "description": f"Price ${last:.2f} is above MA50 ${ma50:.2f}"})
        else:
            signals.append({"pattern": "Price Below MA50", "signal": "Bearish", "strength": 0.6,
                            "description": f"Price ${last:.2f} is below MA50 ${ma50:.2f}"})

    # --- Candlestick: Engulfing (simplified) ---
    if len(df) >= 2:
        prev_c = df.iloc[-2]
        curr = df.iloc[-1]
        prev_body = abs(prev_c["Close"] - prev_c["Open"])
        curr_body = abs(curr["Close"] - curr["Open"])
        if prev_c["Close"] < prev_c["Open"] and curr["Close"] > curr["Open"]:
            if curr_body > prev_body and curr["Close"] > prev_c["Open"]:
                signals.append({"pattern": "Bullish Engulfing", "signal": "Bullish", "strength": 0.8,
                                "description": "Large bullish candle engulfs prior bearish candle"})
        elif prev_c["Close"] > prev_c["Open"] and curr["Close"] < curr["Open"]:
            if curr_body > prev_body and curr["Close"] < prev_c["Open"]:
                signals.append({"pattern": "Bearish Engulfing", "signal": "Bearish", "strength": 0.8,
                                "description": "Large bearish candle engulfs prior bullish candle"})

    # --- Candlestick: Doji-like (very small body) ---
    if len(df) >= 2:
        curr = df.iloc[-1]
        body = abs(curr["Close"] - curr["Open"])
        total_range = curr["High"] - curr["Low"]
        if total_range > 0 and body / total_range < 0.05:
            signals.append({"pattern": "Doji", "signal": "Neutral", "strength": 0.5,
                            "description": "Very small body — indecision in the market"})

    # --- Bollinger Band squeeze / touch ---
    if all(col in df.columns for col in ["BB_upper", "BB_lower"]):
        bb_upper = df["BB_upper"].iloc[-1]
        bb_lower = df["BB_lower"].iloc[-1]
        bb_width = bb_upper - bb_lower
        prev_bb_width = df["BB_upper"].iloc[-2] - df["BB_lower"].iloc[-2] if len(df) > 1 else bb_width

        if pd.notna(bb_lower) and last < bb_lower:
            signals.append({"pattern": "Price Below Lower BB", "signal": "Oversold bounce potential",
                            "strength": 0.65, "description": f"Price ${last:.2f} below lower band ${bb_lower:.2f}"})
        if pd.notna(bb_upper) and last > bb_upper:
            signals.append({"pattern": "Price Above Upper BB", "signal": "Overbought pullback potential",
                            "strength": 0.65, "description": f"Price ${last:.2f} above upper band ${bb_upper:.2f}"})

        if pd.notna(bb_width) and prev_bb_width > 0:
            squeeze_ratio = bb_width / prev_bb_width
            if squeeze_ratio < 0.8:
                signals.append({"pattern": "Bollinger Squeeze", "signal": "Neutral", "strength": 0.5,
                                "description": f"Band width shrinking ({squeeze_ratio:.2f}x) — breakout coming"})

    # --- Volume spike (simple) ---
    if "Volume" in df.columns:
        vol_avg = df["Volume"].rolling(20).mean().iloc[-1] if len(df) > 20 else None
        if pd.notna(vol_avg) and pd.notna(df["Volume"].iloc[-1]):
            vol_ratio = df["Volume"].iloc[-1] / vol_avg
            if vol_ratio > 2.0:
                signals.append({"pattern": "Volume Spike", "signal": "Neutral", "strength": min(vol_ratio / 5, 1.0),
                                "description": f"Volume {vol_ratio:.1f}x average — unusual activity"})

    return signals


def sentiment_from_trend(df: pd.DataFrame) -> str:
    """Quick fundamental-ish check on trend direction."""
    closes = df["Close"].values
    if len(closes) < 10:
        return "Insufficient data"
    last_5 = np.mean(closes[-5:])
    last_20 = np.mean(closes[-20:]) if len(closes) >= 20 else last_5
    if last_5 > last_20 * 1.1:
        return "Strong Uptrend"
    elif last_5 < last_20 * 0.9:
        return "Downtrend"
    elif abs(last_5 - last_20) / last_20 < 0.03:
        return "Consolidation / Sideways"
    else:
        return "Moderate Trend"


def _fetch_benchmark_histories(period: str = "2y") -> dict:
    """Fetch benchmark histories for the market-regime module (SPY + BTC-USD)."""
    out = {}
    try:
        raw = yf.download(
            tickers=["SPY", "BTC-USD"], period=period, interval="1d",
            group_by="ticker", threads=True, progress=False, auto_adjust=True,
        )
    except Exception:
        raw = None
    for sym in ("SPY", "BTC-USD"):
        try:
            if raw is None or raw.empty:
                break
            if isinstance(raw.columns, pd.MultiIndex):
                if sym in raw.columns.get_level_values(0):
                    h = raw[sym].dropna(how="all")
                    if not h.empty:
                        out[sym] = h
            else:
                out[sym] = raw.dropna(how="all")
        except Exception:
            continue
    return out


def analyze_history(hist: pd.DataFrame, symbol: str, asset_class: str, name: Optional[str] = None,
                    bench_hist: Optional[pd.DataFrame] = None,
                    strategy_params: Optional[dict] = None) -> Optional[dict]:
    """Run Strategy v3 multi-signal analysis over a price history DataFrame."""
    try:
        if hist is None or hist.empty:
            return None
        h = hist.copy()
        if isinstance(h.columns, pd.MultiIndex):
            h.columns = h.columns.get_level_values(-1)
        h = h.dropna(subset=["Close"])
        if len(h) < 30:
            return None
        for col in ("Open", "High", "Low", "Close"):
            if col not in h.columns:
                return None
        if "Volume" not in h.columns:
            h["Volume"] = 0

        params = strat_v2.params_with_defaults(strategy_params)
        if bench_hist is None:
            bench_hist = _fetch_benchmark_histories("2y").get(strat_v2.benchmark_symbol(asset_class))
        indicators = strat_v2.build_features(h, bench_hist, params)
        if indicators is None or indicators.empty:
            return None
        patterns = detect_patterns(indicators)
        last = indicators.iloc[-1]

        price = float(last["Close"])
        prev_price = float(indicators["Close"].iloc[-2]) if len(indicators) > 1 else price
        daily_change = ((price - prev_price) / prev_price) * 100 if prev_price else 0.0
        rsi = last.get("RSI")
        macd = last.get("MACD")
        atr = last.get("ATR")
        try:
            score = float(last.get("score"))
            if pd.isna(score):
                score = 0.0
        except Exception:
            score = 0.0
        score = max(-1.0, min(1.0, round(score, 2)))

        modules = strat_v2.modules_of(last)
        entry_ok, block_reason = {}, {}
        class_params = strat_v2.class_entry_params(params, asset_class)
        for side in ("LONG", "SHORT"):
            ok, why = strat_v2.entry_filter_ok(last, side, price, class_params)
            entry_ok[side] = bool(ok)
            block_reason[side] = why

        bull_signals = ("Bullish", "Oversold bounce potential")
        bear_signals = ("Bearish", "Overbought pullback potential")
        bullish_count = sum(1 for p in patterns if p["signal"] in bull_signals)
        bearish_count = sum(1 for p in patterns if p["signal"] in bear_signals)
        neutral_count = sum(1 for p in patterns if p["signal"] not in bull_signals + bear_signals)
        overall_trend = sentiment_from_trend(h)

        if score >= 0.50:
            suggested_action = "STRONG BUY"
        elif score >= 0.30:
            suggested_action = "BUY"
        elif score <= -0.50:
            suggested_action = "STRONG SELL"
        elif score <= -0.30:
            suggested_action = "SELL"
        else:
            suggested_action = "HOLD"

        return {
            "symbol": symbol,
            "name": name or symbol,
            "asset_class": asset_class,
            "price": round(price, 4),
            "daily_change_pct": round(daily_change, 2),
            "rsi": round(float(rsi), 1) if pd.notna(rsi) else None,
            "macd": round(float(macd), 4) if pd.notna(macd) else None,
            "atr": round(float(atr), 4) if pd.notna(atr) else None,
            "trend": overall_trend,
            "patterns_detected": patterns,
            "bullish_count": bullish_count,
            "bearish_count": bearish_count,
            "neutral_count": neutral_count,
            "total_signals": len(patterns),
            "score": score,
            "suggested_action": suggested_action,
            "modules": modules,
            "entry_ok": entry_ok,
            "block_reason": block_reason,
            "strategy": strat_v2.STRATEGY_KEY,
            "history": indicators,
        }
    except Exception:
        return None


def analyst_agent(symbol: str, asset_class: str, name: Optional[str] = None) -> dict:
    """Main analyst agent: pulls 2y daily history, computes Strategy v3 signals."""
    ticker = fetch_ticker(symbol)
    if not ticker:
        return {"symbol": symbol, "error": f"Could not load {symbol}"}

    try:
        hist = ticker.history(period="2y", interval="1d")
    except Exception:
        return {"symbol": symbol, "error": f"History fetch failed for {symbol}"}

    if hist.empty:
        return {"symbol": symbol, "error": "Empty history data"}

    if not name:
        try:
            info = ticker.info or {}
            name = info.get("shortName") or info.get("longName") or symbol
        except Exception:
            name = symbol

    bench = _fetch_benchmark_histories("2y").get(strat_v2.benchmark_symbol(asset_class))
    res = analyze_history(hist, symbol, asset_class, name=name, bench_hist=bench)
    if res is None:
        return {"symbol": symbol, "error": "Not enough history data"}
    return res


def batch_scan(symbols_with_class: list[tuple[str, str]], chunk_size: int = 40, progress_cb=None) -> list[dict]:
    """Fast batch scanner: download 1y daily candles in chunks + benchmark data once."""
    name_map = {}
    for cls, syms in ASSET_CLASSES.items():
        for sym, nm in syms:
            name_map.setdefault(sym, nm)

    benchmarks = _fetch_benchmark_histories("2y")
    results = []
    total = len(symbols_with_class)
    for start in range(0, total, chunk_size):
        chunk = symbols_with_class[start:start + chunk_size]
        syms = [s for s, _ in chunk]
        data = None
        try:
            data = yf.download(
                tickers=syms, period="2y", interval="1d",
                group_by="ticker", threads=True, progress=False, auto_adjust=True,
            )
            if data is not None and data.empty:
                data = None
        except Exception:
            data = None

        for sym, cls in chunk:
            hist = None
            try:
                if data is not None:
                    if isinstance(data.columns, pd.MultiIndex):
                        lvl0 = data.columns.get_level_values(0)
                        if sym in lvl0:
                            hist = data[sym].dropna(how="all")
                    else:
                        hist = data
            except Exception:
                hist = None

            bench = benchmarks.get(strat_v2.benchmark_symbol(cls))
            if hist is not None and not hist.empty:
                res = analyze_history(hist, sym, cls, name=name_map.get(sym, sym), bench_hist=bench)
                if res is not None:
                    results.append(res)
            else:
                single = analyst_agent(sym, cls, name=name_map.get(sym))
                if not single.get("error"):
                    results.append(single)

        if progress_cb:
            try:
                progress_cb(min(start + chunk_size, total), total)
            except Exception:
                pass
    return results


# ═══ Risk Manager Agent (Agent 3) ═════════════════════════════════════════


def risk_manager(position: dict) -> dict:
    """Validate trade proposal against risk rules."""
    issues = []
    recommendations = {}

    symbol = position.get("symbol", "")
    action = position.get("action", "BUY")
    entry_price = position.get("entry_price", 0)
    score = position.get("score", 0)
    atr_val = position.get("atr") or 0
    price = position.get("price", 1)

    # --- Stop loss rule ───
    # Strategy v3 computes stops with atr_stops() (clamped 1%..12%); respect them when supplied
    # so Risk Manager and the backtest use identical stop distances.
    provided_sl = position.get("stop_loss")
    provided_tp = position.get("take_profit")
    if action == "BUY":
        if provided_sl and provided_tp and float(provided_sl) < entry_price < float(provided_tp):
            recommended_sl = float(provided_sl)
            recommended_tp = float(provided_tp)
            stop_pct = abs(recommended_sl - entry_price) / entry_price * 100
        elif atr_val and atr_val > 0:
            recommended_sl = entry_price - (2 * atr_val)
            recommended_tp = entry_price + (4 * atr_val)  # 2R reward
            stop_pct = abs(recommended_sl - entry_price) / entry_price * 100
        else:
            recommended_sl = entry_price * 0.97
            recommended_tp = entry_price * 1.06
            stop_pct = 3.0

        if recommended_sl > entry_price:
            issues.append("Stop loss must be below entry for LONG")
        if stop_pct < 1:
            issues.append(f"Stop loss too tight ({stop_pct:.1f}%) — use at least 2-5%")
        if stop_pct > 12:
            issues.append(f"Stop loss too wide ({stop_pct:.1f}%) — tighten for better risk management")

        recommendations["stop_loss"] = round(recommended_sl, 4)
        recommendations["take_profit"] = round(recommended_tp, 4)
        recommendations["risk_reward_ratio"] = round((recommended_tp - entry_price) / max(abs(recommended_sl - entry_price), 0.001), 2)

    elif action == "SELL":
        if provided_sl and provided_tp and float(provided_tp) < entry_price < float(provided_sl):
            recommended_sl = float(provided_sl)
            recommended_tp = float(provided_tp)
            stop_pct = abs(recommended_sl - entry_price) / entry_price * 100
        elif atr_val and atr_val > 0:
            recommended_sl = entry_price + (2 * atr_val)
            recommended_tp = entry_price - (4 * atr_val)
            stop_pct = abs(recommended_sl - entry_price) / entry_price * 100
        else:
            recommended_sl = entry_price * 1.03
            recommended_tp = entry_price * 0.94
            stop_pct = 3.0

        if recommended_sl < entry_price:
            issues.append("Stop loss must be above entry for SHORT")
        if stop_pct < 1:
            issues.append(f"Stop loss too tight ({stop_pct:.1f}%) — use at least 2-5%")
        if stop_pct > 12:
            issues.append(f"Stop loss too wide ({stop_pct:.1f}%) — tighten for better risk management")
        recommendations["stop_loss"] = round(recommended_sl, 4)
        recommendations["take_profit"] = round(recommended_tp, 4)
        recommendations["risk_reward_ratio"] = round((entry_price - recommended_tp) / max(abs(entry_price - recommended_sl), 0.001), 2)

    # --- Score validation ───
    abs_score = abs(score)
    if action == "BUY" and score < 0.3:
        issues.append(f"Weak buy signal (score {score:.2f}). Consider waiting for stronger setup.")
    if action == "SELL" and score > -0.3:
        issues.append(f"Weak sell signal (score {score:.2f}). Consider waiting for stronger setup.")

    # --- Max position size based on confidence ───
    base_size = 10000  # fictional $10k account
    max_allocation = min(50, abs_score * 30)  # cap at 50% of portfolio per single trade
    recommended_position = round(base_size * (max_allocation / 100), 2)

    if max_allocation > 30:
        recommendations["confidence_level"] = "High"
    elif max_allocation > 15:
        recommendations["confidence_level"] = "Medium"
    else:
        issues.append(f"Low confidence ({abs_score:.2f}) — reduce position size")
        recommendations["confidence_level"] = "Low"

    approved = len(issues) == 0 or all("weak signal" in i.lower() for i in issues)

    return {
        "approved": approved,
        "issues": issues,
        "recommendations": recommendations,
        "recommended_position_size_usd": recommended_position,
    }


# ─── Trader Agent (Agent 4) ─────────────────────────────────────────────

def trader_agent(position: dict, risk_info: dict):
    """Execute / record a paper trade."""
    entry = {
        "symbol": position["symbol"],
        "side": position["action"] if position["action"] in ("LONG", "SHORT") else (
            "LONG" if position["action"].startswith("BUY") else "SHORT"),
        "entry_price": position.get("price", position.get("entry_price")),
        "quantity_usd": risk_info.get("recommendations", {}).get("take_profit", 0) - 999,  # placeholder
        "stop_loss": risk_info.get("recommendations", {}).get("stop_loss"),
        "take_profit": risk_info.get("recommendations", {}).get("take_profit"),
        "date_entered": datetime.now().strftime("%Y-%m-%d"),
        "entry_reason": f"{position.get('asset_class', 'N/A')} | Score: {position.get('score', 0):.2f} | "
                        f"Trend: {position.get('trend', 'N/A')}",
    }

    return entry


# ─── Portfolio Manager Agent (Agent 5) ──────────────────────────────────

def update_portfolio_metrics(positions: list[Position]) -> dict:
    """Compute portfolio-level metrics."""
    total_pnl = sum(p.pnl for p in positions)
    total_value = sum(p.value for p in positions) + abs(total_pnl)  # rough equity

    wins = [p for p in positions if p.pnl > 0]
    losses = [p for p in positions if p.pnl <= 0]

    win_rate = len(wins) / max(len(positions), 1) * 100
    avg_win = np.mean([p.pnl for p in wins]) if wins else 0
    avg_loss = abs(np.mean([p.pnl for p in losses])) if losses else 0

    profit_factor = (abs(sum(p.pnl for p in wins)) / max(abs(sum(p.pnl for p in losses)), 0.001)) if losses else float("inf")
    max_drawdown = 0
    running = 0
    peak = 0
    for p in positions:
        running += p.pnl
        if running > peak:
            peak = running
        dd = peak - running
        if dd > max_drawdown:
            max_drawdown = dd

    return {
        "total_pnl": round(total_pnl, 2),
        "total_value_usd": round(total_value, 2),
        "num_positions": len(positions),
        "win_rate_pct": round(win_rate, 1),
        "avg_win_usd": round(avg_win, 2),
        "avg_loss_usd": round(abs(avg_loss), 2),
        "profit_factor": round(profit_factor, 2) if profit_factor != float("inf") else "∞",
        "max_drawdown_usd": round(max_drawdown, 2),
    }


# ─── Autonomous Trading Engine ──────────────────────────────────────────

def fetch_latest_prices(symbols: list) -> dict:
    """Fetch latest close prices for a list of symbols in batches."""
    prices = {}
    syms = [s for s in dict.fromkeys(symbols) if isinstance(s, str) and s]
    for i in range(0, len(syms), 40):
        chunk = syms[i:i + 40]
        try:
            data = yf.download(
                tickers=chunk, period="5d", interval="1d", group_by="ticker",
                threads=True, progress=False, auto_adjust=True,
            )
        except Exception:
            data = None
        if data is None or data.empty:
            continue
        for sym in chunk:
            try:
                if isinstance(data.columns, pd.MultiIndex):
                    if sym in data.columns.get_level_values(0):
                        closes = pd.to_numeric(data[sym]["Close"], errors="coerce").dropna()
                        if len(closes):
                            prices[sym] = float(closes.iloc[-1])
                else:
                    closes = pd.to_numeric(data["Close"], errors="coerce").dropna()
                    if len(closes):
                        prices[sym] = float(closes.iloc[-1])
            except Exception:
                continue
    return prices


def fetch_live_prices(symbols: list) -> dict:
    """Fetch latest intraday price (1-minute bars, last 5 days) for a list of symbols.

    Near real-time for crypto (24/7) and 15-min delayed for many stocks (Yahoo free feed).
    Falls back to nothing for symbols without intraday data — caller should fall back to daily close.
    """
    prices = {}
    syms = [s for s in dict.fromkeys(symbols) if isinstance(s, str) and s]
    for i in range(0, len(syms), 40):
        chunk = syms[i:i + 40]
        data = None
        try:
            data = yf.download(
                tickers=chunk, period="5d", interval="1m", group_by="ticker",
                threads=True, progress=False, auto_adjust=True, prepost=False,
            )
        except Exception:
            data = None
        if data is None or data.empty:
            continue
        for sym in chunk:
            try:
                if isinstance(data.columns, pd.MultiIndex):
                    if sym in data.columns.get_level_values(0):
                        closes = pd.to_numeric(data[sym]["Close"], errors="coerce").dropna()
                        if len(closes):
                            prices[sym] = float(closes.iloc[-1])
                else:
                    closes = pd.to_numeric(data["Close"], errors="coerce").dropna()
                    if len(closes):
                        prices[sym] = float(closes.iloc[-1])
            except Exception:
                continue
    return prices


def compute_equity(positions: list, capital: float, closed_df: Optional[pd.DataFrame] = None) -> dict:
    """Compute realized / unrealized P&L, equity and free cash."""
    if closed_df is None:
        closed_df = load_closed_trades()
    realized = 0.0
    if closed_df is not None and not closed_df.empty and "pnl_usd" in closed_df.columns:
        realized = float(pd.to_numeric(closed_df["pnl_usd"], errors="coerce").fillna(0).sum())
    unrealized = sum(p.pnl for p in positions)
    locked = sum(p.entry_price * p.quantity for p in positions)
    return {
        "capital": float(capital),
        "realized": round(realized, 2),
        "unrealized": round(unrealized, 2),
        "equity": round(float(capital) + realized + unrealized, 2),
        "cash": round(float(capital) + realized - locked, 2),
    }


def compute_position_size(equity: float, cash: float, entry_price: float, stop_price: float,
                          risk_pct: float, max_position_pct: float) -> tuple:
    """Risk-based position sizing. Returns (quantity, cost_usd)."""
    if entry_price <= 0 or equity <= 0 or cash <= 0:
        return 0.0, 0.0
    stop_distance = abs(entry_price - stop_price)
    if stop_distance <= 0:
        stop_distance = entry_price * 0.03
    risk_amount = equity * (float(risk_pct) / 100.0)
    qty = risk_amount / stop_distance
    cost = qty * entry_price
    max_cost = equity * (float(max_position_pct) / 100.0)
    cost = min(cost, max_cost, cash)
    qty = cost / entry_price if entry_price > 0 else 0.0
    return qty, cost


def manage_open_positions(positions: list, price_map: dict) -> tuple:
    """Check every open position against SL/TP. Returns (remaining, closed_records, logs)."""
    remaining, closed, logs = [], [], []
    for p in positions:
        price = price_map.get(p.symbol)
        if price is not None and price > 0:
            p.current_price = float(price)
        exit_reason = None
        if p.side == "LONG":
            if p.stop_loss is not None and p.stop_loss > 0 and p.current_price <= p.stop_loss:
                exit_reason = "STOP LOSS"
            elif p.take_profit is not None and p.take_profit > 0 and p.current_price >= p.take_profit:
                exit_reason = "TAKE PROFIT"
        else:
            if p.stop_loss is not None and p.stop_loss > 0 and p.current_price >= p.stop_loss:
                exit_reason = "STOP LOSS"
            elif p.take_profit is not None and p.take_profit > 0 and p.current_price <= p.take_profit:
                exit_reason = "TAKE PROFIT"

        if exit_reason:
            rec = {
                "symbol": p.symbol,
                "side": p.side,
                "asset_class": (p.entry_reason.split("|")[0].strip() if p.entry_reason else ""),
                "entry_date": p.date_entered,
                "exit_date": datetime.now().strftime("%Y-%m-%d %H:%M"),
                "entry_price": p.entry_price,
                "exit_price": p.current_price,
                "quantity": p.quantity,
                "stop_loss": p.stop_loss,
                "take_profit": p.take_profit,
                "exit_reason": exit_reason,
                "pnl_usd": round(p.pnl, 2),
                "pnl_pct": round(p.pnl_pct, 2),
                "score": None,
            }
            closed.append(rec)
            icon = "🟢" if p.pnl >= 0 else "🔴"
            logs.append(
                f"{icon} CLOSED {p.symbol} ({p.side}) — {exit_reason} @ ${p.current_price:,.4f} | "
                f"P&L ${p.pnl:+,.2f} ({p.pnl_pct:+.2f}%)"
            )
        else:
            remaining.append(p)
    return remaining, closed, logs


def equity_snapshot_due(min_interval_min: float = SNAPSHOT_MIN_INTERVAL_MIN) -> bool:
    """True if the last equity snapshot is older than min_interval_min (or none exists)."""
    try:
        df = load_equity_history()
        if df.empty or "timestamp" not in df.columns:
            return True
        ts = pd.to_datetime(df["timestamp"], errors="coerce", utc=True).dropna()
        if ts.empty:
            return True
        now = pd.Timestamp.now(tz="UTC")
        return (now - ts.max()) >= pd.Timedelta(minutes=min_interval_min)
    except Exception:
        return True


def append_equity_snapshot(now: datetime, positions: list, eq: dict):
    """Append one equity snapshot row to equity_history.csv (timestamp stored in UTC)."""
    try:
        eq_rows = load_equity_history()
        snap_ts = pd.Timestamp(datetime.now(timezone.utc)).floor("s")
        snapshot = {
            "timestamp": snap_ts,
            "date": snap_ts.strftime("%Y-%m-%d"),
            "cash": eq["cash"],
            "equity": eq["equity"],
            "realized_pnl": eq["realized"],
            "unrealized_pnl": eq["unrealized"],
            "num_positions": len(positions),
        }
        eq_rows = pd.concat([eq_rows, pd.DataFrame([snapshot])], ignore_index=True)
        save_equity_history(eq_rows)
    except Exception:
        pass


def monitor_positions(capital: float, live: bool = True, record_snapshot: bool = True,
                      dry_run: bool = False) -> dict:
    """Lightweight real-time tick: refresh live prices for open positions and execute SL/TP.

    Safe to call from the Streamlit live monitor and from the always-on worker — a cross-process
    file lock makes sure both never act on the same positions at the same time.
    dry_run=True only refreshes prices in memory for display (no closes, nothing saved).
    """
    now = datetime.now()
    with engine_lock(wait_seconds=3.0) as acquired:
        if not acquired:
            positions = load_positions()
            eq = compute_equity(positions, capital)
            return {
                "at": now.strftime("%H:%M:%S"), "busy": True, "prices": {},
                "positions": positions, "remaining": len(positions),
                "closed": [], "logs": ["Engine busy (another cycle/tick is running) — tick skipped"],
                "equity": eq, "snapshot_saved": False, "dry_run": dry_run,
            }

        positions = load_positions()
        closed_df = load_closed_trades()
        price_map = {}
        closed_records, logs = [], []

        if positions:
            symbols = [p.symbol for p in positions]
            if dry_run:
                price_map = fetch_live_prices(symbols)
                if not price_map:
                    price_map = fetch_latest_prices(symbols)
                for p in positions:
                    px = price_map.get(p.symbol)
                    if px:
                        p.current_price = float(px)
                eq = compute_equity(positions, capital, closed_df)
                return {
                    "at": now.strftime("%H:%M:%S"), "busy": False, "prices": price_map,
                    "positions": positions, "remaining": len(positions),
                    "closed": [], "logs": [], "equity": eq, "snapshot_saved": False,
                    "dry_run": True,
                }
            if live:
                price_map = fetch_live_prices(symbols)
                missing = [s for s in symbols if s not in price_map]
                if missing:
                    price_map.update(fetch_latest_prices(missing))
            else:
                price_map = fetch_latest_prices(symbols)
            positions, closed_records, logs = manage_open_positions(positions, price_map)
            if closed_records:
                closed_df = pd.concat([closed_df, pd.DataFrame(closed_records)], ignore_index=True)
                save_csv(closed_df, CLOSED_CSV)
            # persist updated current prices (and remove closed positions).
            # Cosmetic price-only updates are local-only (not pushed) to avoid commit spam;
            # real changes (closures) are marked dirty for cloud sync.
            save_positions(positions, sync=bool(closed_records))

        eq = compute_equity(positions, capital, closed_df)
        snapshot_saved = False
        if record_snapshot and (closed_records or (positions and equity_snapshot_due())):
            append_equity_snapshot(now, positions, eq)
            snapshot_saved = True

        return {
            "at": now.strftime("%H:%M:%S"), "busy": False, "prices": price_map,
            "positions": positions, "remaining": len(positions),
            "closed": closed_records, "logs": logs,
            "equity": eq, "snapshot_saved": snapshot_saved, "dry_run": False,
        }


def auto_cycle(settings: dict, capital: float, progress_cb=None) -> dict:
    """One full autonomous cycle: scan -> analyze -> validate -> trade -> manage exits.

    Persists last_run / last_report to auto_state.json so the Streamlit UI and the
    always-on worker stay in sync and never run the same cycle twice.
    """
    with engine_lock(wait_seconds=8.0) as acquired:
        if not acquired:
            positions = load_positions()
            eq = compute_equity(positions, capital)
            return {
                "run_at": now_iso_utc(),
                "scanned": 0, "universe": 0, "opened": [], "closed": [],
                "skipped": ["Engine busy — another cycle or live tick is running"],
                "logs": ["⏭️ Cycle skipped — engine busy (worker or another session is running)"],
                "equity": eq, "positions": len(positions), "busy": True,
            }
        report = _auto_cycle_locked(settings, capital, progress_cb)

    try:
        persisted = load_auto_state()
        effective = report.get("effective_settings") or settings
        for k in DEFAULT_AUTO_SETTINGS:
            if k not in ("last_run", "last_report") and k in effective:
                persisted[k] = effective[k]
        persisted["capital"] = float(capital)
        persisted["last_run"] = report["run_at"]
        persisted["last_report"] = report
        save_auto_state(persisted)
    except Exception:
        pass
    return report


def _auto_cycle_locked(settings: dict, capital: float, progress_cb=None) -> dict:
    """Full cycle body — must only be called while holding engine_lock."""
    now = datetime.now()
    settings = dict(settings)
    capital = float(capital)
    params = strat_v2.params_with_defaults(_strategy_settings(settings))
    logs = []
    positions = load_positions()
    closed_df = load_closed_trades()
    closed_records = []
    migrated = False

    # 0) One-time upgrade from v1 pattern strategy: close legacy positions at live prices
    try:
        ver = int(settings.get("strategy_version", STRATEGY_VERSION) or STRATEGY_VERSION)
    except Exception:
        ver = STRATEGY_VERSION
    if strategy_upgrade_needed() or ver < STRATEGY_VERSION:
        migrated = True
        if positions:
            syms = [p.symbol for p in positions]
            pxs = fetch_live_prices(syms)
            miss = [s for s in syms if s not in pxs]
            if miss:
                pxs.update(fetch_latest_prices(miss))
            recs = []
            for p in positions:
                px = pxs.get(p.symbol) or p.current_price or p.entry_price
                rec = _closed_record_from_position(p, px, "STRATEGY UPGRADE")
                recs.append(rec)
                logs.append(
                    f"CLOSED {p.symbol} ({p.side}) — STRATEGY UPGRADE @ ${float(px):,.4f} | "
                    f"P&L ${rec['pnl_usd']:+,.2f}"
                )
            closed_df = pd.concat([closed_df, pd.DataFrame(recs)], ignore_index=True) if not closed_df.empty \
                else pd.DataFrame(recs)
            save_csv(closed_df, CLOSED_CSV)
            closed_records = list(recs)
            positions = []
            save_positions(positions)
        logs.append("Strategy engine upgraded to v3: rebalanced module weights (order-flow + flow), "
                    "min score 0.50, $20M liquidity filter, liquid scan universe, ATR stops, 20-bar time exit")
        settings.update({k: DEFAULT_AUTO_SETTINGS[k] for k in _V2_STRATEGY_KEYS if k in DEFAULT_AUTO_SETTINGS})
        params = strat_v2.params_with_defaults(_strategy_settings(settings))

    # 1) Choose scan universe (spread across asset classes; always include open positions)
    scope = settings.get("scope", "All asset classes")
    try:
        limit = int(settings.get("scan_limit", 60))
    except Exception:
        limit = 60
    targets = build_scan_targets(scope, limit)
    seen = {s for s, _ in targets}
    for p in positions:
        if p.symbol not in seen:
            targets.append((p.symbol, _class_of_symbol(p.symbol, _position_class(p) or "Custom")))
            seen.add(p.symbol)

    # 2) Scan markets (Scanner + Strategy v3 Analyst)
    scan_results = batch_scan(targets, chunk_size=40, progress_cb=progress_cb)
    price_map = {r["symbol"]: r["price"] for r in scan_results if not r.get("error") and r.get("price")}
    analysis_map = {r["symbol"]: r for r in scan_results if not r.get("error")}

    # 3) Refresh open positions with LIVE prices (fall back to daily close) so equity and exits are
    #    never computed from stale stored prices (previously caused alternating equity snapshots).
    if positions:
        syms = [p.symbol for p in positions]
        live_px = fetch_live_prices(syms)
        miss = [s for s in syms if s not in live_px]
        if miss:
            live_px.update(fetch_latest_prices(miss))
        price_map.update({s: px for s, px in live_px.items() if px})

    # 4) Trader / Risk: manage open positions (stop-loss, take-profit)
    positions, sl_records, mgmt_logs = manage_open_positions(positions, price_map)
    logs.extend(mgmt_logs)
    if sl_records:
        closed_records = list(closed_records) + list(sl_records)
        closed_df = pd.concat([closed_df, pd.DataFrame(sl_records)], ignore_index=True)
        save_csv(closed_df, CLOSED_CSV)

    # 4b) Exit-on-flip + max holding period (same rules as the backtest)
    try:
        max_hold = max(0, int(settings.get("max_hold_bars", 20) or 0))
    except Exception:
        max_hold = 20
    exit_on_flip = bool(settings.get("exit_on_flip", True))
    flip_thr = float(settings.get("flip_threshold", 0.0) or 0.0)
    remaining, extra_closed = [], []
    for p in positions:
        px = price_map.get(p.symbol) or p.current_price
        if px and px > 0:
            p.current_price = float(px)
        reason = None
        held = _bars_held_live(p, now)
        r = analysis_map.get(p.symbol)
        if exit_on_flip and held >= 2 and r and r.get("score") is not None:
            try:
                sc = float(r.get("score"))
                if p.side == "LONG" and sc < -flip_thr:
                    reason = "SIGNAL EXIT"
                elif p.side == "SHORT" and sc > flip_thr:
                    reason = "SIGNAL EXIT"
            except Exception:
                pass
        if reason is None and max_hold > 0 and held >= max_hold:
            reason = "TIME EXIT"
        if reason:
            rec = _closed_record_from_position(p, p.current_price, reason)
            extra_closed.append(rec)
            logs.append(
                f"CLOSED {p.symbol} ({p.side}) — {reason} @ ${p.current_price:,.4f} | "
                f"P&L ${rec['pnl_usd']:+,.2f}"
            )
        else:
            remaining.append(p)
    if extra_closed:
        closed_records = list(closed_records) + extra_closed
        positions = remaining
        closed_df = pd.concat([closed_df, pd.DataFrame(extra_closed)], ignore_index=True)
        save_csv(closed_df, CLOSED_CSV)

    # 5) Analyst: pick new opportunities
    eq = compute_equity(positions, capital, closed_df)
    equity = eq["equity"]
    cash = eq["cash"]
    open_symbols = {p.symbol for p in positions}
    try:
        min_score = abs(float(settings.get("min_score", 0.50)))
    except Exception:
        min_score = 0.50
    allow_shorts = bool(settings.get("allow_shorts", False))
    try:
        max_positions = int(settings.get("max_positions", 5))
    except Exception:
        max_positions = 5
    risk_pct = float(settings.get("risk_per_trade_pct", 1.0))
    max_pos_pct = float(settings.get("max_position_pct", 20.0))
    try:
        max_crypto = int(settings.get("max_crypto_positions", 1) or 0)
    except Exception:
        max_crypto = 1

    candidates, skipped = [], []
    for r in scan_results:
        if r.get("error") or r["symbol"] in open_symbols:
            continue
        score = float(r.get("score", 0) or 0)
        action = r.get("suggested_action", "HOLD")
        entry_ok = r.get("entry_ok") or {}
        block = r.get("block_reason") or {}
        if score >= min_score and action in ("BUY", "STRONG BUY"):
            if entry_ok and not entry_ok.get("LONG", True):
                skipped.append(f"{r['symbol']}: LONG blocked ({block.get('LONG', 'filter')})")
                continue
            candidates.append(("BUY", score, r))
        elif allow_shorts and score <= -min_score and action in ("SELL", "STRONG SELL"):
            if entry_ok and not entry_ok.get("SHORT", True):
                skipped.append(f"{r['symbol']}: SHORT blocked ({block.get('SHORT', 'filter')})")
                continue
            candidates.append(("SELL", score, r))
    candidates.sort(key=lambda c: abs(c[1]), reverse=True)

    opened = []
    for action, score, r in candidates:
        if len(positions) >= max_positions:
            break
        sym = r["symbol"]
        if any(p.symbol == sym for p in positions):
            continue
        cls = r.get("asset_class", "")
        if cls == "Crypto" and sum(1 for p in positions if _position_class(p) == "Crypto") >= max_crypto:
            skipped.append(f"{sym}: max crypto positions ({max_crypto}) reached")
            continue
        entry = float(r["price"])
        if entry <= 0:
            continue
        atr_val = float(r.get("atr") or 0)
        side = "LONG" if action == "BUY" else "SHORT"
        if atr_val > 0:
            sl, tp = strat_v2.atr_stops(entry, atr_val, side, params)
            rr = abs(tp - entry) / max(abs(entry - sl), 1e-9)
        else:
            sl, tp, rr = None, None, 0
        proposal = {
            "symbol": sym, "action": action, "entry_price": entry, "price": entry,
            "score": score, "atr": atr_val,
        }
        if sl and tp:
            proposal["stop_loss"], proposal["take_profit"] = float(sl), float(tp)
        risk_info = risk_manager(proposal)
        if not risk_info.get("approved"):
            skipped.append(f"{sym}: risk manager rejected ({'; '.join(risk_info.get('issues', []))})")
            continue
        recs = risk_info.get("recommendations", {})
        if not sl or not tp:
            sl, tp = recs.get("stop_loss"), recs.get("take_profit")
            rr = recs.get("risk_reward_ratio", 0)
        if not sl or not tp:
            skipped.append(f"{sym}: no stop/target")
            continue
        try:
            if float(rr) < 1.2:
                skipped.append(f"{sym}: risk/reward {rr:.2f}R too low")
                continue
        except Exception:
            pass

        qty, cost = compute_position_size(equity, cash, entry, float(sl), risk_pct, max_pos_pct)
        if qty <= 0 or cost < 10:
            skipped.append(f"{sym}: position size too small / no cash")
            continue

        modules = r.get("modules") or {}
        setup = (f"Mom {modules.get('momentum', 0):+.2f} · Flow {modules.get('orderflow', 0):+.2f} · "
                 f"Regime {modules.get('regime', 0):+.2f}")
        new_pos = Position(
            symbol=sym, side=side, entry_price=round(entry, 6), quantity=round(qty, 8),
            stop_loss=float(sl), take_profit=float(tp), current_price=entry,
            date_entered=now.strftime("%Y-%m-%d %H:%M"),
            entry_reason=f"{r.get('asset_class', 'N/A')} | Score: {score:.2f} | {setup}",
        )
        positions.append(new_pos)
        cash -= cost
        equity = capital + eq["realized"] + sum(p.pnl for p in positions)
        opened.append({
            "symbol": sym, "side": side, "entry": entry, "quantity": qty,
            "cost_usd": round(cost, 2), "stop_loss": float(sl), "take_profit": float(tp),
            "score": score, "rr": round(float(rr), 2), "setup": setup,
            "asset_class": r.get("asset_class", ""),
        })
        logs.append(
            f"OPENED {side} {sym} @ ${entry:,.4f} | size ${cost:,.2f} | "
            f"SL ${float(sl):,.4f} | TP ${float(tp):,.4f} | score {score:+.2f}"
        )

    # 6) Persist
    save_positions(positions)
    eq = compute_equity(positions, capital, closed_df)
    if closed_records or opened or migrated or equity_snapshot_due(SNAPSHOT_MIN_INTERVAL_MIN / 2.0):
        append_equity_snapshot(now, positions, eq)

    report = {
        "run_at": now_iso_utc(),
        "strategy": strat_v2.STRATEGY_KEY,
        "strategy_version": STRATEGY_VERSION,
        "migrated": migrated,
        "scanned": len(scan_results),
        "universe": len(targets),
        "opened": opened,
        "closed": closed_records,
        "skipped": skipped[:25],
        "logs": logs,
        "equity": eq,
        "positions": len(positions),
        "effective_settings": {k: settings[k] for k in DEFAULT_AUTO_SETTINGS
                               if k in settings and k not in ("last_run", "last_report")},
    }
    return report


# ─── Historical Backtest Engine (Strategy Lab) ─────────────────────────

def compute_score_series(ind: pd.DataFrame) -> pd.Series:
    """Vectorized strategy score for every bar — same formula as detect_patterns + analyze_history.

    Uses the exact signal set of the live Analyst (RSI extremes, MACD cross, MA10/MA20 cross,
    MA20/MA50 cross, price vs MA50, engulfing candles, Bollinger band touches). Each bar only
    uses information available at that bar's close. Returns a Series of rounded scores (NaN
    for the first 29 bars where the live analyst would not have enough history).
    """
    n = len(ind)
    close = ind["Close"]
    open_ = ind["Open"]
    bull = np.zeros(n)
    bear = np.zeros(n)

    def add(mask, strength, arr):
        try:
            m = mask.fillna(False).to_numpy(dtype=bool)
        except Exception:
            m = np.asarray(mask, dtype=bool)
        arr[m] += strength

    if "RSI" in ind.columns:
        rsi = ind["RSI"]
        add(rsi < 30, 0.7, bull)
        add(rsi > 70, 0.7, bear)

    if "MACD" in ind.columns and "MACD_Signal" in ind.columns:
        macd, sig = ind["MACD"], ind["MACD_Signal"]
        pm, ps = macd.shift(1), sig.shift(1)
        add((pm <= ps) & (macd > sig), 0.8, bull)
        add((pm >= ps) & (macd < sig), 0.8, bear)

    if all(c in ind.columns for c in ("MA10", "MA20", "MA50")):
        ma10, ma20, ma50 = ind["MA10"], ind["MA20"], ind["MA50"]
        p10, p20, p50 = ma10.shift(1), ma20.shift(1), ma50.shift(1)
        add((p10 <= p20) & (ma10 > ma20), 0.75, bull)
        add((p10 >= p20) & (ma10 < ma20), 0.75, bear)
        add((p20 <= p50) & (ma20 > ma50), 0.85, bull)
        add((p20 >= p50) & (ma20 < ma50), 0.85, bear)
        add(ma50.notna() & (close > ma50), 0.6, bull)
        add(ma50.notna() & (close <= ma50), 0.6, bear)

    po, pc = open_.shift(1), close.shift(1)
    pbody = (pc - po).abs()
    cbody = (close - open_).abs()
    add((pc < po) & (close > open_) & (cbody > pbody) & (close > po), 0.8, bull)
    add((pc > po) & (close < open_) & (cbody > pbody) & (close < po), 0.8, bear)

    if "BB_upper" in ind.columns and "BB_lower" in ind.columns:
        add(close < ind["BB_lower"], 0.65, bull)
        add(close > ind["BB_upper"], 0.65, bear)

    denom = np.maximum(bull + bear, 0.5)
    raw = np.clip((bull - bear) / denom, -1.0, 1.0)
    valid = np.zeros(n, dtype=bool)
    if n >= 30:
        valid[29:] = True
    valid &= close.notna().to_numpy()
    score = np.where(valid, np.round(raw, 2), np.nan)
    return pd.Series(score, index=ind.index, name="score")


def compute_backtest_stats(trades_df: pd.DataFrame, equity_df: pd.DataFrame, capital: float) -> dict:
    """Aggregate trade and equity statistics for a backtest result."""
    capital = float(capital or 0.0)
    empty_side = {"trades": 0, "win_rate": 0.0, "total_pnl": 0.0, "avg_pnl": 0.0, "best": 0.0, "worst": 0.0}
    stats = {
        "final_equity": capital, "total_return_pct": 0.0, "realized_pnl": 0.0,
        "n_trades": 0, "win_rate": 0.0, "profit_factor": 0.0, "avg_win": 0.0, "avg_loss": 0.0,
        "best": 0.0, "worst": 0.0, "expectancy": 0.0, "max_dd_pct": 0.0, "max_dd_usd": 0.0,
        "long": dict(empty_side), "short": dict(empty_side), "exit_reasons": {},
        "equity_days": int(len(equity_df)) if equity_df is not None else 0,
    }
    if equity_df is not None and not equity_df.empty and "equity" in equity_df.columns:
        eq = pd.to_numeric(equity_df["equity"], errors="coerce").dropna()
        if len(eq):
            final = float(eq.iloc[-1])
            stats["final_equity"] = round(final, 2)
            stats["total_return_pct"] = round((final / capital - 1.0) * 100.0, 2) if capital else 0.0
            peak = eq.cummax()
            dd_usd = eq - peak
            dd_pct = (eq / peak - 1.0) * 100.0
            stats["max_dd_usd"] = round(float(dd_usd.min()), 2)
            stats["max_dd_pct"] = round(float(dd_pct.min()), 2)
    if trades_df is None or trades_df.empty or "pnl_usd" not in trades_df.columns:
        return stats

    pnl = pd.to_numeric(trades_df["pnl_usd"], errors="coerce").fillna(0.0)
    n = int(len(pnl))
    wins = pnl[pnl > 0]
    losses = pnl[pnl <= 0]
    gross_win = float(wins.sum())
    gross_loss = float(abs(losses.sum()))
    stats.update({
        "n_trades": n,
        "realized_pnl": round(float(pnl.sum()), 2),
        "win_rate": round((len(wins) / n) * 100.0, 1) if n else 0.0,
        "profit_factor": round(gross_win / gross_loss, 2) if gross_loss > 0 else (float("inf") if gross_win > 0 else 0.0),
        "avg_win": round(float(wins.mean()), 2) if len(wins) else 0.0,
        "avg_loss": round(float(abs(losses.mean())), 2) if len(losses) else 0.0,
        "best": round(float(pnl.max()), 2),
        "worst": round(float(pnl.min()), 2),
        "expectancy": round(float(pnl.mean()), 2),
    })
    if "side" in trades_df.columns:
        for side, key in (("LONG", "long"), ("SHORT", "short")):
            sub = trades_df[trades_df["side"] == side]
            sp = pd.to_numeric(sub["pnl_usd"], errors="coerce").fillna(0.0) if len(sub) else pd.Series(dtype=float)
            stats[key] = {
                "trades": int(len(sub)),
                "win_rate": round(float((sp > 0).mean() * 100.0), 1) if len(sp) else 0.0,
                "total_pnl": round(float(sp.sum()), 2) if len(sp) else 0.0,
                "avg_pnl": round(float(sp.mean()), 2) if len(sp) else 0.0,
                "best": round(float(sp.max()), 2) if len(sp) else 0.0,
                "worst": round(float(sp.min()), 2) if len(sp) else 0.0,
            }
    if "exit_reason" in trades_df.columns:
        stats["exit_reasons"] = {str(k): int(v) for k, v in trades_df["exit_reason"].value_counts().items()}
    return stats


def run_backtest(data: dict, settings: dict, capital: float) -> dict:
    """Event-driven daily backtest of the Auto-Pilot strategy (fictional paper trading).

    Mirrors the live agents: same score formula, risk_manager SL/TP rules, R:R >= 1.2 filter,
    risk-based sizing, max positions / max % per position, optional shorts.
    Execution: signal at bar close -> entry at NEXT bar open (no lookahead); exits checked
    with the bar's High/Low; if SL and TP are both touched in one bar, SL is assumed first.
    """
    capital = float(capital)
    if str(settings.get("strategy", STRATEGY_KEY)) == STRATEGY_KEY:
        class_map = {}
        for _cls, _syms in ASSET_CLASSES.items():
            for _sym, _nm in _syms:
                class_map.setdefault(_sym, _cls)
        return strat_v2.run_backtest_v2(data, dict(settings), capital, class_map=class_map)
    min_score = abs(float(settings.get("min_score", 0.35)))
    allow_shorts = bool(settings.get("allow_shorts", True))
    try:
        max_positions = max(1, int(settings.get("max_positions", 5)))
    except Exception:
        max_positions = 5
    risk_pct = float(settings.get("risk_per_trade_pct", 1.0))
    max_position_pct = float(settings.get("max_position_pct", 20.0))
    slippage = max(0.0, float(settings.get("slippage_bps", 5.0))) / 10000.0
    try:
        max_hold = max(0, int(settings.get("max_hold_bars", 0) or 0))
    except Exception:
        max_hold = 0

    class_map = {}
    for cls, syms in ASSET_CLASSES.items():
        for sym, _nm in syms:
            class_map.setdefault(sym, cls)

    prepared, missing, bh_returns = {}, [], []
    all_dates = set()
    for sym, hist in (data or {}).items():
        try:
            if hist is None or hist.empty or len(hist) < 60:
                missing.append(sym)
                continue
            h = hist.copy()
            for c in ("Open", "High", "Low", "Close"):
                if c not in h.columns:
                    raise KeyError(c)
                h[c] = pd.to_numeric(h[c], errors="coerce")
            if "Volume" not in h.columns:
                h["Volume"] = 0
            h = h.dropna(subset=["Open", "High", "Low", "Close"])
            if len(h) < 60:
                missing.append(sym)
                continue
            ind = compute_indicators(h)
            ind["score"] = compute_score_series(ind)
            first_close, last_close = float(ind["Close"].iloc[0]), float(ind["Close"].iloc[-1])
            if first_close > 0:
                bh_returns.append((last_close / first_close - 1.0) * 100.0)
            prepared[sym] = (ind, class_map.get(sym, "Custom"))
            all_dates.update(ind.index.tolist())
        except Exception:
            missing.append(sym)
            continue

    buy_hold_pct = float(np.mean(bh_returns)) if bh_returns else 0.0
    if not prepared:
        return {
            "trades": pd.DataFrame(), "equity": pd.DataFrame(),
            "stats": compute_backtest_stats(pd.DataFrame(), pd.DataFrame(), capital),
            "buy_hold_pct": 0.0, "symbols": [], "missing": missing,
            "period": settings.get("period", ""), "capital": capital, "settings": dict(settings),
        }

    dates = sorted(all_dates)
    cash = capital
    positions, pending, trades, equity_rows = [], [], [], []
    last_close = {}
    equity_prev = capital

    for dt in dates:
        bars = {}
        for sym, (ind, _cls) in prepared.items():
            if dt in ind.index:
                row = ind.loc[dt]
                if isinstance(row, pd.DataFrame):
                    row = row.iloc[-1]
                bars[sym] = row
        if not bars:
            continue
        for sym, row in bars.items():
            if pd.notna(row["Close"]):
                last_close[sym] = float(row["Close"])

        # 1) Execute yesterday's signals at today's open
        pending.sort(key=lambda o: abs(o["score"]), reverse=True)
        for order in pending:
            sym = order["symbol"]
            if sym not in bars or any(p["symbol"] == sym for p in positions):
                continue
            if len(positions) >= max_positions:
                continue
            row = bars[sym]
            op = float(row["Open"]) if pd.notna(row["Open"]) else 0.0
            if op <= 0:
                continue
            side = order["side"]
            fill = op * (1.0 + slippage) if side == "LONG" else op * (1.0 - slippage)
            sl, tp = order["stop_loss"], order["take_profit"]
            if side == "LONG" and (fill <= sl or fill >= tp):
                continue  # gapped past an exit level before entry
            if side == "SHORT" and (fill >= sl or fill <= tp):
                continue
            qty, cost = compute_position_size(equity_prev, cash, fill, sl, risk_pct, max_position_pct)
            if qty <= 0 or cost < 10 or cost > cash + 1e-6:
                continue
            cash -= cost
            positions.append({
                "symbol": sym, "side": side, "asset_class": order["asset_class"],
                "entry_date": str(dt)[:10], "signal_date": order["signal_date"],
                "entry_price": fill, "quantity": qty, "cost": cost, "stop_loss": sl,
                "take_profit": tp, "score": order["score"], "bars_held": 0,
            })

        # 2) Manage open positions with today's OHLC (including same-day entries)
        still_open = []
        for p in positions:
            sym = p["symbol"]
            row = bars.get(sym)
            if row is None:
                still_open.append(p)
                continue
            o, hi, lo, cl = (float(row["Open"]), float(row["High"]),
                             float(row["Low"]), float(row["Close"]))
            sl, tp = p["stop_loss"], p["take_profit"]
            exit_price, reason = None, None
            if p["side"] == "LONG":
                if o <= sl:
                    exit_price, reason = o, "STOP LOSS"
                elif o >= tp:
                    exit_price, reason = o, "TAKE PROFIT"
                elif lo <= sl and hi >= tp:
                    exit_price, reason = sl, "STOP LOSS"  # conservative when both touched
                elif lo <= sl:
                    exit_price, reason = sl, "STOP LOSS"
                elif hi >= tp:
                    exit_price, reason = tp, "TAKE PROFIT"
            else:
                if o >= sl:
                    exit_price, reason = o, "STOP LOSS"
                elif o <= tp:
                    exit_price, reason = o, "TAKE PROFIT"
                elif hi >= sl and lo <= tp:
                    exit_price, reason = sl, "STOP LOSS"
                elif hi >= sl:
                    exit_price, reason = sl, "STOP LOSS"
                elif lo <= tp:
                    exit_price, reason = tp, "TAKE PROFIT"
            p["bars_held"] += 1
            if exit_price is None and max_hold > 0 and p["bars_held"] >= max_hold:
                exit_price, reason = cl, "TIME EXIT"
            if exit_price is not None:
                xfill = exit_price * (1.0 - slippage) if p["side"] == "LONG" else exit_price * (1.0 + slippage)
                if p["side"] == "LONG":
                    pnl = (xfill - p["entry_price"]) * p["quantity"]
                else:
                    pnl = (p["entry_price"] - xfill) * p["quantity"]
                cash += p["cost"] + pnl
                trades.append({
                    "symbol": sym, "side": p["side"], "asset_class": p["asset_class"],
                    "signal_date": p.get("signal_date", ""), "entry_date": p["entry_date"],
                    "exit_date": str(dt)[:10],
                    "entry_price": round(p["entry_price"], 6), "exit_price": round(xfill, 6),
                    "quantity": round(p["quantity"], 8), "stop_loss": sl, "take_profit": tp,
                    "exit_reason": reason, "pnl_usd": round(pnl, 2),
                    "pnl_pct": round((pnl / p["cost"] * 100.0) if p["cost"] else 0.0, 2),
                    "bars_held": p["bars_held"], "score": p["score"],
                })
            else:
                still_open.append(p)
        positions = still_open

        # 3) Signals at today's close -> pending orders for next bar's open
        pending = []
        open_syms = {p["symbol"] for p in positions}
        for sym, row in bars.items():
            if sym in open_syms:
                continue
            sc = row.get("score")
            if sc is None or pd.isna(sc):
                continue
            sc = float(sc)
            if sc >= min_score:
                action, side = "BUY", "LONG"
            elif allow_shorts and sc <= -min_score:
                action, side = "SELL", "SHORT"
            else:
                continue
            atr = row.get("ATR")
            price = float(row["Close"])
            if pd.isna(atr) or price <= 0:
                continue
            risk_info = risk_manager({"symbol": sym, "action": action, "entry_price": price,
                                      "price": price, "score": sc, "atr": float(atr)})
            if not risk_info.get("approved"):
                continue
            recs = risk_info.get("recommendations", {})
            sl, tp = recs.get("stop_loss"), recs.get("take_profit")
            if not sl or not tp:
                continue
            try:
                if float(recs.get("risk_reward_ratio", 0)) < 1.2:
                    continue
            except Exception:
                continue
            pending.append({
                "symbol": sym, "side": side, "score": sc, "stop_loss": float(sl),
                "take_profit": float(tp), "asset_class": prepared[sym][1], "signal_date": str(dt)[:10],
            })

        # 4) Mark-to-market equity at close
        pos_value = 0.0
        for p in positions:
            px = last_close.get(p["symbol"], p["entry_price"])
            if p["side"] == "LONG":
                pos_value += p["cost"] + (px - p["entry_price"]) * p["quantity"]
            else:
                pos_value += p["cost"] + (p["entry_price"] - px) * p["quantity"]
        equity_prev = cash + pos_value
        equity_rows.append({"date": dt, "equity": round(equity_prev, 2),
                            "cash": round(cash, 2), "open_positions": len(positions)})

    # Close anything still open at the final close ("OPEN @ END")
    for p in positions:
        px = last_close.get(p["symbol"], p["entry_price"])
        if p["side"] == "LONG":
            pnl = (px - p["entry_price"]) * p["quantity"]
        else:
            pnl = (p["entry_price"] - px) * p["quantity"]
        cash += p["cost"] + pnl
        trades.append({
            "symbol": p["symbol"], "side": p["side"], "asset_class": p["asset_class"],
            "signal_date": p.get("signal_date", ""), "entry_date": p["entry_date"],
            "exit_date": str(dates[-1])[:10],
            "entry_price": round(p["entry_price"], 6), "exit_price": round(px, 6),
            "quantity": round(p["quantity"], 8), "stop_loss": p["stop_loss"],
            "take_profit": p["take_profit"], "exit_reason": "OPEN @ END",
            "pnl_usd": round(pnl, 2),
            "pnl_pct": round((pnl / p["cost"] * 100.0) if p["cost"] else 0.0, 2),
            "bars_held": p["bars_held"], "score": p["score"],
        })

    trades_df = pd.DataFrame(trades)
    equity_df = pd.DataFrame(equity_rows)
    if equity_df.empty:
        equity_df = pd.DataFrame([{"date": dates[-1], "equity": round(capital, 2),
                                   "cash": round(capital, 2), "open_positions": 0}])
    stats = compute_backtest_stats(trades_df, equity_df, capital)
    if trades_df.empty:
        stats["realized_pnl"] = round(float(cash) - capital, 2)
    return {
        "trades": trades_df, "equity": equity_df, "stats": stats,
        "buy_hold_pct": round(buy_hold_pct, 2), "symbols": list(prepared.keys()),
        "missing": missing, "period": settings.get("period", ""),
        "capital": capital, "settings": dict(settings),
    }


@st.cache_data(ttl=3600, show_spinner=False)
def download_backtest_history(symbols: tuple, period: str) -> dict:
    """Download daily OHLCV history for backtesting (cached 1 hour). Returns {symbol: DataFrame}."""
    out = {}
    syms = [s for s in dict.fromkeys(symbols) if s]
    if not syms:
        return out
    data = None
    try:
        data = yf.download(
            tickers=syms, period=period, interval="1d", group_by="ticker",
            threads=True, progress=False, auto_adjust=True,
        )
    except Exception:
        data = None
    if data is None or data.empty:
        return out
    for sym in syms:
        try:
            if isinstance(data.columns, pd.MultiIndex):
                if sym not in data.columns.get_level_values(0):
                    continue
                h = data[sym].dropna(how="all").copy()
            else:
                h = data.dropna(how="all").copy()
            if h.empty or "Close" not in h.columns:
                continue
            keep = [c for c in ("Open", "High", "Low", "Close", "Volume") if c in h.columns]
            h = h[keep].dropna(subset=["Close"])
            if isinstance(h.index, pd.DatetimeIndex):
                try:
                    if h.index.tz is not None:
                        h.index = h.index.tz_localize(None)
                except Exception:
                    pass
                # Exclude today's partial/forming daily candle
                h = h[h.index.normalize() < pd.Timestamp.today().normalize()]
            if not h.empty:
                out[sym] = h
        except Exception:
            continue
    return out


# ─── Backup / restore helpers ──────────────────────────────────────────

def build_state_snapshot() -> dict:
    """Full app state as a JSON-serializable dict (for backup/restore on Streamlit Cloud)."""
    def _records(df: pd.DataFrame) -> list:
        if df is None or df.empty:
            return []
        try:
            return json.loads(df.to_json(orient="records", date_format="iso"))
        except Exception:
            return []

    return {
        "exported_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "positions": [asdict(p) for p in load_positions()],
        "closed_trades": _records(load_closed_trades()),
        "equity_history": _records(load_equity_history()),
        "trades": _records(load_trades()),
        "portfolio": _records(load_portfolio_history()),
        "auto_state": load_auto_state(),
    }


def restore_state_snapshot(payload: dict) -> bool:
    """Restore state from a backup dict created by build_state_snapshot()."""
    try:
        if not isinstance(payload, dict):
            return False
        if not any(k in payload for k in ("positions", "closed_trades", "equity_history", "auto_state")):
            return False
        ensure_dir()
        pos = payload.get("positions") or []
        save_csv(pd.DataFrame(pos) if pos else pd.DataFrame(), POSITIONS_CSV)
        for key, path in (
            ("closed_trades", CLOSED_CSV),
            ("trades", TRADES_CSV),
            ("portfolio", PORTFOLIO_CSV),
        ):
            rows = payload.get(key) or []
            save_csv(pd.DataFrame(rows) if rows else pd.DataFrame(), path)
        eq_rows = payload.get("equity_history") or []
        save_equity_history(pd.DataFrame(eq_rows) if eq_rows else pd.DataFrame())
        if isinstance(payload.get("auto_state"), dict):
            merged = load_auto_state()
            merged.update(payload["auto_state"])
            save_auto_state(merged)
        return True
    except Exception:
        return False


# ─── Plot helpers ───────────────────────────────────────────────────────

def plot_chart(analysis: dict):
    """Create an interactive candlestick chart with indicators."""
    if not analysis or "history" not in analysis or analysis.get("error"):
        return None

    hist = analysis["history"]
    symbol = analysis.get("symbol", "")

    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.55, 0.25, 0.20],
        subplot_titles=(f"{symbol} Price & Moving Averages", "RSI", "Volume"),
    )

    # Candlestick
    fig.add_trace(go.Candlestick(
        x=hist.index, open=hist["Open"], high=hist["High"],
        low=hist["Low"], close=hist["Close"], name="Price",
    ), row=1, col=1)

    # Moving averages (only MA10/20/50/200 — not MACD or slope columns)
    cols = [col for col in hist.columns if re.fullmatch(r"MA\d+", str(col))]
    colors_ma = ["#2196F3", "#FF9800", "#9C27B0", "#4CAF50", "#E91E63"]
    for i, col in enumerate(cols):
        if all(hist[col].notna()):
            fig.add_trace(go.Scatter(x=hist.index, y=hist[col], mode="lines", name=col,
                                     line=dict(color=colors_ma[i % len(colors_ma)], width=1.2)), row=1, col=1)

    # Bollinger Bands
    if all(c in hist.columns for c in ["BB_upper", "BB_lower"]):
        if any(hist["BB_upper"].notna()):
            fig.add_trace(go.Scatter(x=hist.index, y=hist["BB_upper"], mode="lines", name="BB Upper",
                                     line=dict(color="#607D8B", width=0.8, dash="dash")), row=1, col=1)
            fig.add_trace(go.Scatter(x=hist.index, y=hist["BB_lower"], mode="lines", name="BB Lower",
                                     fill="tonexty", fillcolor="rgba(96,125,139,0.1)",
                                     line=dict(color="#607D8B", width=0.8, dash="dash")), row=1, col=1)

    # Volume
    colors_vol = ["#26a69a" if hist["Close"].iloc[i] >= hist["Open"].iloc[i] else "#ef5350"
                  for i in range(len(hist))]
    fig.add_trace(go.Bar(x=hist.index, y=hist.get("Volume", [0]*len(hist)), name="Volume",
                         marker_color=colors_vol), row=2, col=1)

    # RSI
    if "RSI" in hist.columns:
        rsi_data = hist["RSI"].dropna()
        if len(rsi_data):
            fig.add_trace(go.Scatter(x=rsi_data.index, y=rsi_data.values, mode="lines", name="RSI",
                                     line=dict(color="#FFD700", width=1.5)), row=3, col=1)
            # Overbought/Oversold zones
            fig.add_hline(y=70, line_dash="dash", line_color="red", opacity=0.4, row=3, col=1)
            fig.add_hline(y=30, line_dash="dash", line_color="green", opacity=0.4, row=3, col=1)

    # Stop-loss & take-profit lines if we have current position data
    last_price = analysis.get("price", 0)
    if last_price and analysis.get("action"):
        pass  # Will be overlaid on dashboard

    fig.update_layout(
        height=850, title=f"{analysis.get('name', symbol)} — Technical Analysis",
        template="plotly_dark", margin=dict(l=60, r=20, t=40, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_yaxes(title_text="Price ($)", row=1, col=1)
    fig.update_yaxes(title_text="RSI (14)", row=3, col=1)

    return fig


# ─── Performance metrics helpers ────────────────────────────────────────

def compute_performance_history(positions: list[Position], trades_df: pd.DataFrame) -> pd.DataFrame:
    """Build daily equity curve from trade history."""
    if trades_df.empty and not positions:
        return pd.DataFrame()

    records = []
    # Aggregate all P&L by date
    all_pnl = defaultdict(float)

    for _, row in trades_df.iterrows():
        d = str(row.get("date_entered", row.get("date", "")))[:10]
        if d:
            all_pnl[d] += row.get("pnl_usd", 0)

    for p in positions:
        key = p.date_entered[:10] if hasattr(p, 'date_entered') and p.date_entered else datetime.now().strftime("%Y-%m-%d")
        all_pnl[key] += p.pnl

    if not all_pnl:
        return pd.DataFrame()

    # Cumulative equity curve (start at $10,000)
    initial_capital = 10000
    dates = sorted(all_pnl.keys())
    equity = [initial_capital]
    cum_pnl = [0.0]

    for i, date in enumerate(dates):
        running = sum(all_pnl[d] for d in dates[:i+1])
        cum_pnl.append(running)
        equity.append(initial_capital + running)

    df = pd.DataFrame({"date": dates, "cumulative_pnl_usd": cum_pnl[1:], "equity_usd": equity[1:]})
    df["daily_return_pct"] = df["equity_usd"].pct_change() * 100
    return df


# ═══════════════════  STREAMLIT UI  ═══════════════════

def _render_app():
    st.set_page_config(page_title="Paper Trader — Agent Factory", page_icon="📈", layout="wide")

    # Shared cloud state: pull the latest state written by the GitHub Actions worker / other sessions
    boot = sync_boot() or {}
    changed_remote = boot.get("changed") or []

    # Load the extended universe (S&P 1500 + global stocks + top-250 crypto + commodities + ETFs), 24h cached
    refresh_universe()

    if "auto_state" not in st.session_state or "auto_state.json" in changed_remote:
        st.session_state.auto_state = load_auto_state()
        if "auto_state.json" in changed_remote:
            try:
                st.session_state.capital = float(st.session_state.auto_state.get("capital", 10000.0) or 10000.0)
            except Exception:
                pass
    if "capital" not in st.session_state:
        try:
            st.session_state.capital = float(st.session_state.auto_state.get("capital", 10000.0) or 10000.0)
        except Exception:
            st.session_state.capital = 10000.0
    # Always reload positions from disk so trades closed by the always-on worker show up
    st.session_state.positions = load_positions()
    if "scan_results" not in st.session_state:
        st.session_state.scan_results = []
    if "selected_symbol" not in st.session_state:
        st.session_state.selected_symbol = None
    if "current_analysis" not in st.session_state:
        st.session_state.current_analysis = None
    if "autopilot" not in st.session_state:
        st.session_state.autopilot = True

    st.title("🏭 Paper Trader — Agent Factory")
    st.caption(
        "**Fictional paper trading** • Autonomous multi-agent desk: Scanner → Analyst → Risk Manager → Trader → Portfolio Manager • "
        "Monitor performance daily & monthly"
    )

    # ─── Cloud sync status banner ───────────────────────────────────
    try:
        _s_info = cloud_sync.status()
    except Exception:
        _s_info = {}
    if _s_info.get("read_only"):
        st.warning(
            "☁️ **Cloud sync is read-only on this page** — history, positions and settings are loaded from the "
            "cloud worker (GitHub `" + str(_s_info.get("branch", "data")) + "` branch) so they survive when your PC is off. "
            "To also save trades/settings made from this page, add a `GITHUB_TOKEN` secret in Streamlit Cloud "
            "(see README → *Cloud persistence*)."
        )
    elif _s_info.get("has_token") and _s_info.get("remote_exists") and not _s_info.get("disabled"):
        st.caption("☁️ **Cloud sync ON** — shared with the GitHub Actions worker; changes made here are saved automatically.")

    # ─── Sidebar: capital & settings ────────────────────────────────
    with st.sidebar:
        st.header("⚙️ Settings")
        old_val = float(st.session_state.capital) if "capital" in st.session_state else 10000.0
        new_capital = st.number_input("Fictional Capital ($)", min_value=100.0, value=old_val, step=100.0)
        st.session_state.capital = new_capital
        try:
            if abs(float(st.session_state.auto_state.get("capital", new_capital)) - float(new_capital)) > 1e-9:
                st.session_state.auto_state["capital"] = float(new_capital)
                save_auto_state(st.session_state.auto_state)
        except Exception:
            pass

        st.divider()
        st.subheader("📊 Portfolio")
        closed_now = load_closed_trades()
        eq_now = compute_equity(st.session_state.positions, st.session_state.capital, closed_now)
        st.metric("Equity", f"${eq_now['equity']:,.2f}",
                  delta=f"{eq_now['equity'] - st.session_state.capital:+,.2f}")
        st.metric("Realized P&L", f"${eq_now['realized']:,.2f}")
        st.metric("Unrealized P&L", f"${eq_now['unrealized']:,.2f}")
        st.metric("Open Positions", len(st.session_state.positions))
        st.metric("Free Cash", f"${eq_now['cash']:,.2f}")

        st.divider()
        st.subheader("🏗️ Agents")
        st.write("✅ **MarketScanner** — Scans across asset classes")
        st.write("✅ **TechnicalAnalyst** — Charts, patterns, RSI, MACD")
        st.write("✅ **Fundamental Analyst** — Trend & sentiment check")
        st.write("✅ **RiskManager** — Validates every trade proposal")
        st.write("✅ **TraderAgent** — Executes paper trades + SL/TP exits")
        st.write("✅ **PortfolioManager** — Tracks daily/monthly metrics")

    # ─── Tabs ──────────────────────────────────────────────────────
    tab_auto, tab1, tab2, tab_bt, tab3, tab4 = st.tabs([
        "🤖 Auto-Pilot", "🔍 Scanner", "📊 Analysis & Trade", "🧪 Backtest", "📈 Performance", "📋 History"
    ])

    # ═══ TAB 0: AUTO-PILOT ═════════════════════════════════════════
    with tab_auto:
        st.header("🤖 Auto-Pilot — Autonomous Agent Desk")
        st.markdown(
            "The agents do the work themselves: **Scanner** finds setups → **Analyst** runs the Strategy v3 multi-signal engine (momentum + flow proxies + volatility + market regime) → "
            "**Risk Manager** validates SL/TP & position size → **Trader** opens paper trades → "
            "**Portfolio Manager** auto-closes on stop-loss / take-profit and logs every result. "
            "All money and trades are **fictional**."
        )

        # ── ⚡ Real-time live monitor (auto-refreshes while the page is open) ──
        st.divider()
        lc1, lc2 = st.columns([1, 3])
        with lc1:
            live_opts = [0, 10, 15, 30, 60]
            cur_live = int(st.session_state.auto_state.get("live_refresh_sec", 15) or 0)
            if cur_live not in live_opts:
                cur_live = min(live_opts, key=lambda x: abs(x - cur_live))
            live_sec = st.selectbox(
                "⚡ Live price refresh",
                options=live_opts,
                index=live_opts.index(cur_live),
                format_func=lambda s: "Off" if s == 0 else f"every {s}s",
                key="live_refresh_select",
                help="While this page is open, the app re-fetches live prices and executes stop-loss / "
                     "take-profit automatically. No manual refresh needed.",
            )
        with lc2:
            st.write("")
            if live_sec > 0:
                st.caption("🟢 **Real-time monitor ON** — live prices refresh automatically and **SL/TP execute on every tick** "
                           "while this page is open. With cloud sync enabled, the **GitHub Actions cloud worker** keeps running "
                           "SL/TP + Auto-Pilot while this page is closed and your computer is off (it also refreshes the shared "
                           "history every few minutes). For second-by-second local execution, run `python worker.py`.")
            else:
                st.caption("⚪ Live monitor paused — pick a refresh interval to auto-update prices and execute SL/TP.")

        if int(st.session_state.auto_state.get("live_refresh_sec", 15) or 0) != int(live_sec):
            st.session_state.auto_state["live_refresh_sec"] = int(live_sec)
            save_auto_state(st.session_state.auto_state)

        # Notices from a live tick that closed positions (set right before the full rerun)
        for _msg in st.session_state.pop("live_closed_notices", []) or []:
            st.warning(f"🔔 {_msg}")

        def _live_panel(auto_tick: bool):
            capital_now = float(st.session_state.capital)
            tick = None
            read_only = sync_read_only()
            if auto_tick:
                # Pick up anything the cloud worker / another session changed (throttled, cheap via ETag)
                try:
                    pull_res = cloud_sync.pull_if_due(cloud_sync.DEFAULT_PULL_INTERVAL)
                except Exception:
                    pull_res = {}
                if pull_res.get("changed"):
                    # Shared state moved ahead — full rerun so every tab shows the fresh state
                    st.session_state.auto_state = load_auto_state()
                    st.rerun()
                # In read-only cloud mode the page only displays live prices; the cloud worker executes SL/TP
                tick = monitor_positions(capital=capital_now, live=True, dry_run=read_only)
                positions_now = tick.get("positions", [])
                closed_now = tick.get("closed", [])
                eq_now = tick.get("equity") or compute_equity(positions_now, capital_now)
            else:
                positions_now = load_positions()
                closed_now = []
                eq_now = compute_equity(positions_now, capital_now)

            if closed_now:
                st.session_state["live_closed_notices"] = [
                    f"**AUTO-CLOSED {c['symbol']} ({c['side']}) — {c['exit_reason']}** @ ${c['exit_price']:,.4f} · "
                    f"P&L **${c['pnl_usd']:+,.2f}** ({c['pnl_pct']:+.2f}%)"
                    for c in closed_now
                ]
                st.session_state.positions = positions_now
                st.rerun()  # full rerun so sidebar, performance & history tabs refresh immediately

            st.session_state.positions = positions_now
            if auto_tick and not read_only:
                # Make sure exits / snapshots from this tick reach the shared branch (throttled push)
                try:
                    cloud_sync.flush_throttled(cloud_sync.DEFAULT_FLUSH_INTERVAL)
                except Exception:
                    pass
            online, worker_msg = worker_status()
            check_txt = tick["at"] if tick else "static"
            if online:
                st.success(f"🤖 {worker_msg}")
            else:
                st.caption(f"💤 {worker_msg}")
            if read_only and auto_tick:
                st.caption("☁️ **Cloud execution mode** — the GitHub Actions cloud worker executes stop-loss / take-profit "
                           "automatically (even while this page is closed or your computer is off). Live prices shown here "
                           "are display-only.")
            elif tick and not read_only:
                st.caption("⚡ Live monitor is active on this page — SL/TP execute on every tick and are saved to the shared cloud state.")

            h1, h2, h3, h4, h5, h6 = st.columns(6)
            with h1:
                st.metric("Equity", f"${eq_now['equity']:,.2f}", delta=f"{eq_now['equity'] - capital_now:+,.2f}")
            with h2:
                st.metric("Unrealized P&L", f"${eq_now['unrealized']:,.2f}")
            with h3:
                st.metric("Realized P&L", f"${eq_now['realized']:,.2f}")
            with h4:
                st.metric("Free Cash", f"${eq_now['cash']:,.2f}")
            with h5:
                st.metric("Open Positions", len(positions_now))
            with h6:
                st.metric("Last Price Check", check_txt)

            if not positions_now:
                st.info("No open positions under management. Run an agent cycle to let the desk open paper trades.")
                return

            def _dist(price, target):
                if not target or price <= 0:
                    return "—"
                return f"{abs(target - price) / price * 100:.2f}%"

            rows = []
            for p in positions_now:
                near_sl = bool(p.stop_loss and p.current_price > 0 and
                               abs(p.stop_loss - p.current_price) / p.current_price * 100 <= 1.0)
                rows.append({
                    "Symbol": p.symbol, "Side": p.side,
                    "Entry": f"${p.entry_price:,.4f}",
                    "Live Price": f"${p.current_price:,.4f}",
                    "P&L ($)": f"${p.pnl:+,.2f}",
                    "P&L (%)": f"{p.pnl_pct:+.2f}%",
                    "Stop Loss": f"${p.stop_loss:,.4f}" if p.stop_loss else "—",
                    "↔ SL": _dist(p.current_price, p.stop_loss),
                    "Take Profit": f"${p.take_profit:,.4f}" if p.take_profit else "—",
                    "↔ TP": _dist(p.current_price, p.take_profit),
                    "Status": "⚠️ NEAR SL" if near_sl else "🟢 OPEN",
                    "Entered": p.date_entered,
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
            st.caption("↔ SL / ↔ TP = distance from the live price. Stop-loss & take-profit execute automatically on every "
                       "live tick. Yahoo Finance stock quotes can be delayed ~15 min; crypto is near real-time.")

        if live_sec > 0:
            @st.fragment(run_every=int(live_sec))
            def _live_panel_auto():
                _live_panel(True)

            _live_panel_auto()
        else:
            _live_panel(False)
        st.divider()

        auto_state = st.session_state.auto_state
        with st.expander("⚙️ Auto-Pilot Settings", expanded=False):
            c1, c2, c3 = st.columns(3)
            scope_opts = ["All asset classes"] + list(ASSET_CLASSES.keys())
            cur_scope = auto_state.get("scope", "All asset classes")
            with c1:
                scope = st.selectbox("Scan scope", scope_opts,
                                     index=scope_opts.index(cur_scope) if cur_scope in scope_opts else 0)
                limit_opts = [25, 50, 100, 200, 400, 1000]
                cur_limit = int(auto_state.get("scan_limit", 60))
                cur_limit = min(limit_opts, key=lambda x: abs(x - cur_limit))
                scan_limit = st.select_slider("Max symbols per cycle", options=limit_opts, value=cur_limit)
                min_score = st.slider("Min |score| to trade", 0.10, 0.90,
                                      float(auto_state.get("min_score", 0.50)), 0.05)
            with c2:
                risk_pct = st.number_input("Risk per trade (% of equity)", min_value=0.1, max_value=10.0,
                                           value=float(auto_state.get("risk_per_trade_pct", 1.0)), step=0.1)
                max_positions = st.number_input("Max open positions", min_value=1, max_value=25,
                                                value=int(auto_state.get("max_positions", 5)), step=1)
                max_pos_pct = st.number_input("Max % equity per position", min_value=1.0, max_value=100.0,
                                              value=float(auto_state.get("max_position_pct", 20.0)), step=1.0)
                max_hold_bars = st.number_input("Max holding bars (0 = off, 20 = ~4 weeks)",
                                                min_value=0, max_value=250,
                                                value=int(auto_state.get("max_hold_bars", 20)), step=1)
            with c3:
                allow_shorts = st.checkbox("Allow short selling (SELL signals)",
                                           value=bool(auto_state.get("allow_shorts", False)))
                max_crypto = st.number_input("Max crypto positions", min_value=0, max_value=10,
                                             value=int(auto_state.get("max_crypto_positions", 1)), step=1)
                enabled = st.checkbox("Auto-run when due", value=bool(auto_state.get("enabled", True)))
                interval_opts = [15, 30, 60, 120, 240, 720, 1440]
                cur_int = int(auto_state.get("interval_min", 60))
                cur_int = min(interval_opts, key=lambda x: abs(x - cur_int))
                interval_min = st.selectbox("Auto-run interval", interval_opts,
                                            index=interval_opts.index(cur_int),
                                            format_func=lambda m: f"{m} min" if m < 1440 else "24 h")

        new_settings = dict(auto_state)
        new_settings.update({
            "capital": float(st.session_state.capital),
            "scope": scope, "scan_limit": int(scan_limit), "min_score": float(min_score),
            "risk_per_trade_pct": float(risk_pct), "max_positions": int(max_positions),
            "max_position_pct": float(max_pos_pct), "allow_shorts": bool(allow_shorts),
            "max_hold_bars": int(max_hold_bars), "max_crypto_positions": int(max_crypto),
            "strategy": STRATEGY_KEY, "strategy_version": STRATEGY_VERSION,
            "enabled": bool(enabled), "interval_min": int(interval_min),
            "live_refresh_sec": int(live_sec),
        })
        # Merge last_run / last_report written by the worker (cloud or local) if it is newer
        disk_state = load_auto_state()
        disk_last = str(disk_state.get("last_run") or "")
        sess_last = str(new_settings.get("last_run") or "")
        if disk_last and disk_last != sess_last:
            disk_dt, sess_dt = parse_ts(disk_last), parse_ts(sess_last)
            newer = (sess_dt is None) or (disk_dt is not None and disk_dt > sess_dt)
            if newer:
                new_settings["last_run"] = disk_state.get("last_run")
                new_settings["last_report"] = disk_state.get("last_report")
        st.session_state.auto_state = new_settings
        settings_changed = {k: new_settings.get(k) for k in DEFAULT_AUTO_SETTINGS if k not in ("last_run", "last_report")} != \
                           {k: auto_state.get(k) for k in DEFAULT_AUTO_SETTINGS if k not in ("last_run", "last_report")}
        if settings_changed:
            save_auto_state(new_settings)

        # Is a run due?
        read_only = sync_read_only()
        cw = cloud_worker_info()
        cloud_worker_recent = bool(cw.get("recent"))
        last_run = new_settings.get("last_run")
        due = (not read_only) and strategy_upgrade_needed()
        if not due and new_settings.get("enabled") and not read_only and not cloud_worker_recent:
            last_dt = parse_ts(last_run)
            if last_dt is None:
                due = True
            else:
                due = (datetime.now(timezone.utc) - last_dt.astimezone(timezone.utc)) >= timedelta(
                    minutes=int(new_settings["interval_min"]))

        b1, b2 = st.columns([1, 2])
        with b1:
            run_now = st.button("▶️ Run Agent Cycle Now", type="primary")
        with b2:
            if read_only:
                st.caption(f"☁️ Last cycle: **{fmt_ts(last_run) if last_run else '—'}** · cycles are executed by the GitHub Actions "
                           "cloud worker (read-only page: add `GITHUB_TOKEN` to run/trade from here).")
            elif cloud_worker_recent:
                st.caption(f"Last cycle: **{fmt_ts(last_run) if last_run else '—'}** · ☁️ Auto-Pilot schedule is handled by the "
                           "GitHub Actions cloud worker (you can still run one manually here).")
            elif last_run:
                if new_settings.get("enabled"):
                    last_dt = parse_ts(last_run)
                    if last_dt is not None:
                        elapsed_min = (datetime.now(timezone.utc) - last_dt.astimezone(timezone.utc)).total_seconds() / 60
                        mins_left = max(0, int(new_settings["interval_min"] - elapsed_min))
                        st.caption(f"Last cycle: **{fmt_ts(last_run)}** · next auto-run in ~{mins_left} min")
                    else:
                        st.caption(f"Last cycle: **{fmt_ts(last_run)}**")
                else:
                    st.caption(f"Last cycle: **{fmt_ts(last_run)}** · auto-run off")

        if run_now and read_only:
            st.error("🔒 Read-only cloud sync: a cycle run on this page would not be saved. Add a `GITHUB_TOKEN` secret in "
                     "Streamlit Cloud (README → Cloud persistence) to trade from the page. The cloud worker keeps running "
                     "Auto-Pilot on its own schedule.")
            run_now = False

        if run_now or due:
            progress = st.progress(0, text="🤖 Agents are working...")

            def _auto_cb(done, total):
                progress.progress(min(done / max(total, 1), 1.0),
                                  text=f"📡 Scanner: {done}/{total} symbols analyzed...")

            with st.spinner("🤖 Auto-Pilot cycle running: scan → analyze → validate → trade → manage exits..."):
                try:
                    report = auto_cycle(new_settings, capital=float(st.session_state.capital), progress_cb=_auto_cb)
                except Exception as e:
                    report = None
                    st.error(f"Cycle error: {e}")
            progress.empty()
            if report:
                st.session_state.positions = load_positions()
                if report.get("busy"):
                    st.info("⏳ Engine busy — the always-on worker (or another session) is running a cycle right now. "
                            "The live monitor keeps managing exits; try again in a moment.")
                else:
                    new_settings["last_run"] = report["run_at"]
                    new_settings["last_report"] = report
                    save_auto_state(new_settings)
                    st.session_state.auto_state = new_settings
                    st.success(f"✅ Cycle finished — {report['scanned']} symbols scanned, "
                               f"{len(report['opened'])} opened, {len(report['closed'])} closed")
                    if report["opened"] or report["closed"]:
                        st.balloons()

        # ── Last report ──
        rep = st.session_state.auto_state.get("last_report")
        if rep:
            st.divider()
            st.subheader(f"📋 Last Cycle Report — {fmt_ts(rep.get('run_at', ''))} (your local time)")
            eq = rep.get("equity", {})
            r1, r2, r3, r4, r5 = st.columns(5)
            with r1:
                st.metric("Equity", f"${eq.get('equity', 0):,.2f}")
            with r2:
                st.metric("Realized", f"${eq.get('realized', 0):,.2f}")
            with r3:
                st.metric("Unrealized", f"${eq.get('unrealized', 0):,.2f}")
            with r4:
                st.metric("Cash", f"${eq.get('cash', 0):,.2f}")
            with r5:
                st.metric("Scanned", f"{rep.get('scanned', 0)} / {rep.get('universe', 0)}")

            if rep.get("logs"):
                st.markdown("**Agent activity log**")
                for line in rep["logs"]:
                    st.markdown(f"- {line}")
            else:
                st.info("No trades triggered this cycle — agents found no setups meeting the thresholds.")

            if rep.get("opened"):
                st.markdown("**🟢 Opened this cycle**")
                op_df = pd.DataFrame(rep["opened"]).rename(columns={
                    "symbol": "Symbol", "side": "Side", "entry": "Entry", "quantity": "Qty",
                    "cost_usd": "Size ($)", "stop_loss": "Stop Loss", "take_profit": "Take Profit",
                    "score": "Score", "rr": "R:R", "setup": "Setup", "asset_class": "Class",
                })
                st.dataframe(op_df, use_container_width=True, hide_index=True)

            if rep.get("closed"):
                st.markdown("**🔴 Closed this cycle**")
                cl_df = pd.DataFrame(rep["closed"]).rename(columns={
                    "symbol": "Symbol", "side": "Side", "entry_date": "Entered", "exit_date": "Exited",
                    "entry_price": "Entry", "exit_price": "Exit", "quantity": "Qty",
                    "exit_reason": "Reason", "pnl_usd": "P&L ($)", "pnl_pct": "P&L (%)",
                })
                st.dataframe(cl_df, use_container_width=True, hide_index=True)

            if rep.get("skipped"):
                with st.expander(f"⏭️ Skipped candidates ({len(rep['skipped'])})"):
                    for s in rep["skipped"]:
                        st.write(f"- {s}")
        else:
            st.info("No cycle has run yet. Click **▶️ Run Agent Cycle Now** — or wait, auto-run is on by default.")

    # ═══ TAB 1: SCANNER ════════════════════════════════════════════
    with tab1:
        st.header("🔍 Market Scanner")
        st.markdown(
            "The **MarketScanner Agent** scans across stocks, crypto, commodities, and ETFs. "
            "Click *Scan All* to let the Technical Analyst evaluate every asset."
        )

        # Asset class selector
        selected_class = st.selectbox("Asset Class", list(ASSET_CLASSES.keys()))
        selected_symbols = st.multiselect(
            "Symbols to Analyze",
            options=[s[0] for s in ASSET_CLASSES[selected_class]],
            default=[],
            help="Select one or more symbols, or leave empty to scan all.",
        )

        counts = " · ".join(f"{cls} **{len(ASSET_CLASSES.get(cls, []))}**" for cls in ASSET_CLASSES)
        st.caption(f"🌍 Universe: **{len(ALL_SYMBOLS):,} symbols** — {counts}")
        meta = UNIVERSE_META or {}
        if meta:
            st.caption(f"Lists: US {meta.get('us_source', '—')} · Crypto {meta.get('crypto_source', '—')} · "
                       f"updated {meta.get('updated', '—')} (auto-refreshed every 24h)")
        if st.button("🔄 Refresh symbol lists now", help="Re-fetch S&P 1500 constituents and top-250 crypto from the web"):
            with st.spinner("Fetching fresh symbol lists..."):
                refresh_universe(force=True)
            st.rerun()

        custom_txt = st.text_input(
            "➕ Custom tickers (comma-separated, any Yahoo Finance symbol, e.g. `AAPL, BTC-USD, GC=F, SAP.DE`)",
            value="",
            help="Paste hundreds/thousands of symbols here to add them to the scan.",
        )

        col_a, col_b = st.columns([1, 2])
        with col_a:
            scan_mode = st.radio("Scan scope", ["Selected class", "All asset classes"], horizontal=True)
        with col_b:
            limit = st.select_slider(
                "Max symbols to scan (higher = slower)",
                options=[25, 50, 100, 200, 400, 1000, 2000],
                value=100,
            )

        if st.button("🚀 Run Market Scan", type="primary"):
            if selected_symbols:
                targets = [(s, selected_class) for s in selected_symbols]
            elif custom_txt.strip():
                extras = [x.strip().upper() for x in re.split(r"[,\s;]+", custom_txt) if x.strip()]
                targets = [(s, "Custom") for s in extras]
            else:
                scope_for_scan = "All asset classes" if scan_mode == "All asset classes" else selected_class
                targets = build_scan_targets(scope_for_scan, int(limit))

            # add custom tickers even if selections exist
            if custom_txt.strip() and selected_symbols:
                extras = [x.strip().upper() for x in re.split(r"[,\s;]+", custom_txt) if x.strip()]
                seen = {t[0] for t in targets}
                targets += [(s, "Custom") for s in extras if s not in seen]

            progress = st.progress(0, text="Starting scan...")

            def _cb(done, total):
                progress.progress(min(done / max(total, 1), 1.0), text=f"Scanning... {done}/{total}")

            with st.spinner(f"MarketScanner is analyzing {len(targets)} symbols..."):
                results = batch_scan(targets, chunk_size=40, progress_cb=_cb)
            progress.empty()
            st.session_state.scan_results = results
            st.success(f"✅ Scanned {len(results)} symbols — {sum(1 for r in results if r['score'] > 0.1)} bullish, "
                       f"{sum(1 for r in results if r['score'] < -0.1)} bearish")
            st.rerun()

        if st.session_state.scan_results:
            # Sort by absolute score for best setups first
            sorted_results = sorted(
                st.session_state.scan_results,
                key=lambda r: abs(r.get("score", 0)),
                reverse=True,
            )
            rows = []
            for r in sorted_results:
                if r.get("error"):
                    continue
                rows.append({
                    "Symbol": r["symbol"],
                    "Name": r.get("name", ""),
                    "Price": f"${r['price']:.2f}",
                    "Change": f"{r['daily_change_pct']:+.2f}%",
                    "RSI": f"{r['rsi']}" if r.get('rsi') else "—",
                    "Trend": r["trend"],
                    "Score": r["score"],
                    "Mom": (r.get("modules") or {}).get("momentum"),
                    "Order-flow": (r.get("modules") or {}).get("orderflow"),
                    "Regime": (r.get("modules") or {}).get("regime"),
                    "Action": r["suggested_action"],
                    "Setup": r.get("patterns_detected", [{}])[0].get("pattern", "—") if r.get("patterns_detected") else "—",
                    "Class": r["asset_class"],
                })

            if rows:
                df_scan = pd.DataFrame(rows)
                st.dataframe(df_scan, use_container_width=True, hide_index=True)

                # Click to analyze
                sel = st.selectbox(
                    "Select symbol for detailed analysis",
                    [r["symbol"] for r in sorted_results if not r.get("error")],
                )
                if sel and sel != st.session_state.selected_symbol:
                    st.session_state.selected_symbol = sel
                    for _k in ("last_risk", "last_risk_input"):
                        if _k in st.session_state:
                            del st.session_state[_k]
                    st.rerun()

    # ═══ TAB 2: ANALYSIS & TRADE ═════════════════════════════════
    with tab2:
        if st.session_state.selected_symbol:
            analysis = next((r for r in st.session_state.scan_results if r["symbol"] == st.session_state.selected_symbol), None)
            if not analysis or analysis.get("error"):
                st.error(f"Analysis not available for {st.session_state.selected_symbol}")
                st.rerun()

            else:
                st.session_state.current_analysis = analysis
                st.header(f"📊 Analysis — {analysis.get('name', analysis['symbol'])} ({analysis['symbol']})")

                # Top metrics
                m1, m2, m3, m4, m5 = st.columns(5)
                rsi_val = analysis.get("rsi")
                rsi_display = f"{rsi_val:.1f}" if isinstance(rsi_val, (int, float)) else "—"
                with m1:
                    st.metric("Price", f"${analysis['price']:,.4f}")
                with m2:
                    st.metric("Daily Change", f"{analysis['daily_change_pct']:+.2f}%")
                with m3:
                    st.metric("RSI", rsi_display)
                with m4:
                    st.metric("Score", f"{analysis['score']:.2f}")
                with m5:
                    st.metric("Suggested Action", analysis["suggested_action"])

                # Trend badge
                color = "green" if "Uptrend" in analysis["trend"] else ("red" if "Downtrend" in analysis["trend"] else "blue")
                st.info(f"**Current Trend:** {analysis['trend']}")

                # Chart
                fig = plot_chart(analysis)
                if fig:
                    st.plotly_chart(fig, use_container_width=True)

                # Detected patterns
                st.subheader("🔎 Detected Patterns")
                for pat in analysis.get("patterns_detected", []):
                    icon = {"Bullish": "🟢", "Bearish": "🔴", "Neutral": "⚪",
                            "Oversold bounce potential": "🟡", "Overbought pullback potential": "🟠"}.get(
                        pat["signal"], "⚫")
                # Strategy v3 module scores
                if analysis.get("modules"):
                    st.subheader("Strategy v3 Module Scores")
                    _mods = analysis.get("modules") or {}
                    st.dataframe(pd.DataFrame([{
                        "Momentum": _mods.get("momentum"),
                        "Order-flow proxy": _mods.get("orderflow"),
                        "Volume flow": _mods.get("flow"),
                        "Volatility": _mods.get("volatility"),
                        "Reversal": _mods.get("reversal"),
                        "Market regime": _mods.get("regime"),
                        "Composite score": analysis.get("score"),
                    }]), use_container_width=True, hide_index=True)
                    _ok = analysis.get("entry_ok") or {}
                    _why = analysis.get("block_reason") or {}
                    if _ok:
                        st.caption(
                            "Entry filter — LONG: " + ("PASS" if _ok.get("LONG") else "BLOCKED (" + str(_why.get("LONG", "")) + ")")
                            + " | SHORT: " + ("PASS" if _ok.get("SHORT") else "BLOCKED (" + str(_why.get("SHORT", "")) + ")")
                            + " | router requires momentum + order-flow agreement, ATR% 0.8–12%, regime filter."
                        )

                    st.markdown(f"- {icon} **{pat['pattern']}** — *{pat['signal']}* (strength: {pat['strength']:.0%}) — {pat['description']}")

                # ── Trade Proposal Panel ───
                st.divider()
                st.subheader("🤖 Risk Manager Evaluation & Trade Execution")

                col_x, col_y = st.columns([1, 2])
                with col_x:
                    action_choice = st.radio(
                        "Trade Direction",
                        [analysis["suggested_action"] if not analysis.get("error") else "BUY"],
                        horizontal=True,
                        label_visibility="collapsed",
                    )

                    amount_usd = st.number_input(
                        "Position Size ($)", min_value=10.0, value=500.0, step=50.0
                    )

                    sl_override = st.text_input("Stop Loss Override ($, leave blank for auto)")
                    tp_override = st.text_input("Take Profit Override ($, leave blank for auto)")

                with col_y:
                    if st.button("⚖️ Run Risk Manager", type="primary"):
                        risk_input = {
                            "symbol": analysis["symbol"],
                            "action": action_choice,
                            "entry_price": analysis["price"],
                            "price": analysis["price"],
                            "score": analysis["score"],
                            "atr": analysis.get("atr") or 0,
                        }
                        risk_info = risk_manager(risk_input)

                        st.session_state.last_risk = risk_info

                        st.subheader(f"Risk Assessment — {analysis['symbol']}")
                        if risk_info["approved"]:
                            st.success("✅ **APPROVED** by Risk Manager")
                        else:
                            st.warning("⚠️ **CONDITIONAL** — Review issues below")

                        for issue in risk_info["issues"]:
                            st.warning(f"- {issue}")

                        recs = risk_info.get("recommendations", {})
                        c1, c2, c3, c4 = st.columns(4)
                        with c1:
                            st.metric("Recommended Stop Loss", f"${recs.get('stop_loss', '—'):.2f}" if recs.get("stop_loss") else "—")
                        with c2:
                            st.metric("Recommended Take Profit", f"${recs.get('take_profit', '—'):.2f}" if recs.get("take_profit") else "—")
                        with c3:
                            rr = recs.get("risk_reward_ratio", 0)
                            st.metric("Risk/Reward Ratio", f"{rr}R" if rr and isinstance(rr, (int, float)) else str(rr))
                        with c4:
                            st.metric("Confidence", recs.get("confidence_level", "—"))

                        st.session_state.last_risk_input = risk_input

                    if st.button("🤖 Execute Paper Trade"):
                        if sync_read_only():
                            st.error("🔒 Read-only cloud sync — manual trades from this page are disabled. Add a `GITHUB_TOKEN` "
                                     "secret in Streamlit Cloud to trade from here (README → Cloud persistence).")
                        elif "last_risk" not in st.session_state:
                            st.error("Run Risk Manager first!")
                        else:
                            risk_info = st.session_state.last_risk
                            position = st.session_state.last_risk_input

                            # Determine SL/TP
                            sl = analysis.get("_sl_override") or (risk_info["recommendations"].get("stop_loss"))
                            tp = analysis.get("_tp_override") or (risk_info["recommendations"].get("take_profit"))

                            new_pos = Position(
                                symbol=position["symbol"],
                                side="LONG" if position["action"].startswith("BUY") else "SHORT",
                                entry_price=position["entry_price"],
                                quantity=amount_usd / max(position["entry_price"], 0.001),
                                stop_loss=sl,
                                take_profit=tp,
                                current_price=position.get("price", position["entry_price"]),
                                date_entered=datetime.now().strftime("%Y-%m-%d"),
                                entry_reason=f"{analysis.get('asset_class', 'N/A')} | Score: {position['score']:.2f} | "
                                             f"Trend: {analysis.get('trend', 'N/A')}",
                            )

                            # Update live price from analysis
                            new_pos.current_price = analysis["price"]

                            st.session_state.positions.append(new_pos)
                            save_positions(st.session_state.positions)

                            # Record trade
                            trades_df = load_trades()
                            trade_row = {
                                "symbol": position["symbol"],
                                "date": datetime.now().strftime("%Y-%m-%d"),
                                "side": new_pos.side,
                                "entry_price": new_pos.entry_price,
                                "quantity_usd": amount_usd,
                                "current_price": new_pos.current_price,
                                "stop_loss": sl,
                                "take_profit": tp,
                                "pnl_usd": new_pos.pnl,
                                "pnl_pct": new_pos.pnl_pct,
                            }
                            trades_df = pd.concat([trades_df, pd.DataFrame([trade_row])], ignore_index=True)
                            save_csv(trades_df, TRADES_CSV)

                            # Save portfolio snapshot
                            pf_df = load_portfolio_history()
                            snapshot = {
                                "date": datetime.now().strftime("%Y-%m-%d"),
                                "capital": st.session_state.capital,
                                "total_pnl": new_pos.pnl,
                                "num_positions": len(st.session_state.positions),
                                "equity": st.session_state.capital + new_pos.pnl,
                            }
                            pf_df = pd.concat([pf_df, pd.DataFrame([snapshot])], ignore_index=True)
                            save_csv(pf_df, PORTFOLIO_CSV)

                            st.balloons()
                            st.success(f"✅ Paper trade executed! {new_pos.side} {new_pos.symbol} @ ${new_pos.entry_price:.4f}")
                            st.rerun()

        else:
            st.info("👈 Select a symbol from the **Scanner** tab to see detailed analysis.")

    # ═══ TAB 3: BACKTEST (STRATEGY LAB) ═════════════════════════════
    with tab_bt:
        st.header("🧪 Strategy Backtest — does the agent actually work?")
        st.markdown(
            "Replays the **same Strategy v3 signals, router filters, ATR stops and exit rules as Auto-Pilot** on historical daily candles "
            "(free Yahoo Finance data). Signals are evaluated at the close and entered at the **next open** "
            "(no lookahead). Fees + slippage are charged on every fill in v2. If stop-loss and take-profit are both touched in the same bar, **stop-loss is assumed first** "
            "(conservative). Trades still open at the end are marked at the last close."
        )

        bt_presets = {
            "Diversified preset": ["SPY", "QQQ", "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META",
                                   "BTC-USD", "ETH-USD", "SOL-USD", "GC=F", "CL=F"],
        }
        bc1, bc2 = st.columns([1, 2])
        with bc1:
            bt_choice = st.selectbox("Universe", ["Diversified preset"] + list(ASSET_CLASSES.keys()),
                                     key="bt_universe")
        with bc2:
            if bt_choice == "Diversified preset":
                bt_options = bt_presets["Diversified preset"]
                bt_default = list(bt_options[:12])
            else:
                bt_options = [s for s, _n in ASSET_CLASSES.get(bt_choice, [])]
                bt_default = bt_options[:min(8, len(bt_options))]
            bt_symbols = st.multiselect(
                "Symbols to test (max 30 — more symbols = wider coverage, slower download)",
                options=bt_options, default=bt_default,
                key=f"bt_syms_{bt_choice}", max_selections=30,
            )

        with st.expander("⚙️ Backtest settings", expanded=True):
            s1, s2, s3, s4, s5, s6 = st.columns(6)
            with s1:
                bt_period = st.selectbox("History period", ["6mo", "1y", "2y", "5y"], index=2, key="bt_period")
            with s2:
                bt_min_score = st.slider("Min |score| to trade", 0.10, 0.90,
                                         float(st.session_state.auto_state.get("min_score", 0.50)), 0.05,
                                         key="bt_min_score")
            with s3:
                bt_shorts = st.checkbox("Allow shorts",
                                        value=bool(st.session_state.auto_state.get("allow_shorts", False)),
                                        key="bt_shorts")
            with s4:
                bt_risk = st.number_input("Risk % / trade", min_value=0.1, max_value=10.0,
                                          value=float(st.session_state.auto_state.get("risk_per_trade_pct", 1.0)),
                                          step=0.1, key="bt_risk")
            with s5:
                bt_maxpos = st.number_input("Max open positions", min_value=1, max_value=25,
                                            value=int(st.session_state.auto_state.get("max_positions", 5)),
                                            step=1, key="bt_maxpos")
            with s6:
                bt_maxpct = st.number_input("Max % equity / position", min_value=1.0, max_value=100.0,
                                            value=float(st.session_state.auto_state.get("max_position_pct", 20.0)),
                                            step=1.0, key="bt_maxpct")
            s7, s8, s9, s10 = st.columns(4)
            with s7:
                bt_slip = st.number_input("Slippage (bps per side)", min_value=0.0, max_value=100.0,
                                          value=5.0, step=1.0, key="bt_slip",
                                          help="5 bps = 0.05% adverse price on entry and exit (covers spread/fees).")
            with s8:
                bt_hold = st.number_input("Max holding days (0 = until SL/TP)", min_value=0, max_value=250,
                                          value=int(st.session_state.auto_state.get("max_hold_bars", 20)),
                                          step=1, key="bt_hold")
            with s9:
                st.write("")
                st.caption(f"Starting capital: **${float(st.session_state.capital):,.0f}** (from sidebar) · "
                           f"no leverage, one position per symbol at a time.")
            with s10:
                bt_strategy = st.selectbox(
                    "Strategy engine",
                    ["v3 Multi-Signal (live)", "v1 Classic Patterns (legacy)"],
                    index=0, key="bt_strategy",
                )
            s11, s12, s13, s14, s15 = st.columns(5)
            with s11:
                bt_sl = st.number_input("Stop loss (x ATR)", min_value=0.5, max_value=10.0,
                                        value=2.0, step=0.25, key="bt_sl")
            with s12:
                bt_tp = st.number_input("Take profit (x ATR)", min_value=0.5, max_value=20.0,
                                        value=4.0, step=0.25, key="bt_tp")
            with s13:
                bt_trail = st.number_input("Trailing stop (x ATR, 0 = off)", min_value=0.0, max_value=10.0,
                                           value=0.0, step=0.25, key="bt_trail")
            with s14:
                bt_fee = st.number_input("Fee bps/side (stocks)", min_value=0.0, max_value=100.0,
                                         value=5.0, step=1.0, key="bt_fee")
            with s15:
                bt_crypto_fee = st.number_input("Fee bps/side (crypto)", min_value=0.0, max_value=100.0,
                                                value=10.0, step=1.0, key="bt_cfee")

        if st.button("▶️ Run Backtest", type="primary", key="bt_run"):
            if not bt_symbols:
                st.error("Pick at least one symbol to backtest.")
            else:
                with st.spinner(f"Downloading {bt_period} daily candles for {len(bt_symbols)} symbols and simulating..."):
                    try:
                        _bench = [b for b in ("SPY", "BTC-USD") if b not in bt_symbols]
                        bt_data = download_backtest_history(tuple(list(bt_symbols) + _bench), bt_period)
                        _is_v3 = str(bt_strategy).startswith("v3")
                        bt_settings = {
                            "period": bt_period, "min_score": float(bt_min_score),
                            "allow_shorts": bool(bt_shorts), "max_positions": int(bt_maxpos),
                            "risk_per_trade_pct": float(bt_risk), "max_position_pct": float(bt_maxpct),
                            "slippage_bps": float(bt_slip), "max_hold_bars": int(bt_hold),
                            "strategy": STRATEGY_KEY if _is_v3 else "classic_v1",
                            "_trade_symbols": list(bt_symbols),
                            "sl_atr": float(bt_sl), "tp_atr": float(bt_tp),
                            "trail_atr": float(bt_trail), "fee_bps": float(bt_fee),
                            "crypto_fee_bps": float(bt_crypto_fee),
                            "max_crypto_positions": int(st.session_state.auto_state.get("max_crypto_positions", 1)),
                            "regime_filter": True, "require_agreement": True, "exit_on_flip": True,
                        }
                        bt_res = run_backtest(bt_data, bt_settings, float(st.session_state.capital))
                        bt_res["requested"] = list(bt_symbols)
                        st.session_state["bt_result"] = bt_res
                    except Exception as e:
                        st.error(f"Backtest error: {e}")

        bt_res = st.session_state.get("bt_result")
        if bt_res:
            stats = bt_res.get("stats", {})
            tr_df = bt_res.get("trades", pd.DataFrame())
            eq_df = bt_res.get("equity", pd.DataFrame())
            st.divider()
            st.subheader(f"📊 Backtest Results — {bt_res.get('period', '')} · {len(bt_res.get('symbols', []))} symbols · "
                         f"${bt_res.get('capital', 0):,.0f} start")
            if bt_res.get("missing"):
                st.caption(f"⚠️ Skipped (no usable history): {', '.join(bt_res['missing'])}")
            bt_sym_names = ", ".join(bt_res.get("symbols", [])[:30])
            st.caption(f"Tested: {bt_sym_names}")
            if not bt_res.get("symbols"):
                st.warning("No usable data for the selected symbols. Try a longer period or different tickers.")
            else:
                k1, k2, k3, k4, k5, k6 = st.columns(6)
                with k1:
                    st.metric("Final Equity", f"${stats.get('final_equity', 0):,.2f}",
                              delta=f"{stats.get('total_return_pct', 0):+.2f}%")
                with k2:
                    st.metric("Buy & Hold (avg)", f"{bt_res.get('buy_hold_pct', 0):+.2f}%")
                with k3:
                    st.metric("Closed Trades", stats.get("n_trades", 0))
                with k4:
                    st.metric("Win Rate", f"{stats.get('win_rate', 0):.1f}%" if stats.get("n_trades") else "—")
                with k5:
                    pf = stats.get("profit_factor", 0.0)
                    pf_txt = "∞" if pf == float("inf") else f"{pf:.2f}"
                    st.metric("Profit Factor", pf_txt if stats.get("n_trades") else "—")
                with k6:
                    st.metric("Max Drawdown", f"{stats.get('max_dd_pct', 0):.2f}%")

                p1, p2, p3, p4 = st.columns(4)
                with p1:
                    st.metric("CAGR", f"{stats.get('cagr_pct', 0):.1f}%" if "cagr_pct" in stats else "n/a")
                with p2:
                    st.metric("Sharpe", f"{stats.get('sharpe', 0):.2f}" if "sharpe" in stats else "n/a")
                with p3:
                    st.metric("SPY Buy & Hold", f"{stats.get('spy_buy_hold_pct', 0):+.2f}%"
                              if "spy_buy_hold_pct" in stats else "n/a")
                with p4:
                    st.metric("BTC Buy & Hold", f"{stats.get('btc_buy_hold_pct', 0):+.2f}%"
                              if "btc_buy_hold_pct" in stats else "n/a")
                if stats.get("yearly_returns"):
                    st.caption("Yearly returns: " + " | ".join(
                        f"{y}: {v:+.1f}%" for y, v in stats["yearly_returns"].items()))

                l1, l2, l3, l4, l5, l6 = st.columns(6)
                with l1:
                    st.metric("Net P&L (all trades)", f"${stats.get('realized_pnl', 0):,.2f}")
                with l2:
                    st.metric("Avg Win", f"${stats.get('avg_win', 0):,.2f}")
                with l3:
                    st.metric("Avg Loss", f"${stats.get('avg_loss', 0):,.2f}")
                with l4:
                    st.metric("Expectancy / trade", f"${stats.get('expectancy', 0):,.2f}")
                with l5:
                    st.metric("Best / Worst", f"${stats.get('best', 0):,.2f} / ${stats.get('worst', 0):,.2f}")
                with l6:
                    er = stats.get("exit_reasons", {})
                    st.metric("SL / TP exits", f"{er.get('STOP LOSS', 0)} / {er.get('TAKE PROFIT', 0)}")

                st.markdown("**📈 Long vs Short breakdown**")
                ls_rows = []
                for side_label, key in (("LONG", "long"), ("SHORT", "short")):
                    sd = stats.get(key, {})
                    ls_rows.append({
                        "Side": side_label, "Trades": sd.get("trades", 0),
                        "Win Rate (%)": sd.get("win_rate", 0.0),
                        "Total P&L ($)": sd.get("total_pnl", 0.0),
                        "Avg P&L ($)": sd.get("avg_pnl", 0.0),
                        "Best ($)": sd.get("best", 0.0),
                        "Worst ($)": sd.get("worst", 0.0),
                    })
                st.dataframe(pd.DataFrame(ls_rows), use_container_width=True, hide_index=True)

                if not eq_df.empty:
                    fig_bt = make_subplots(
                        rows=2, cols=1, shared_xaxes=True, row_heights=[0.7, 0.3],
                        vertical_spacing=0.06, subplot_titles=("Strategy equity", "Drawdown (%)"),
                    )
                    fig_bt.add_trace(go.Scatter(
                        x=eq_df["date"], y=eq_df["equity"], mode="lines", name="Strategy equity",
                        line=dict(color="#4CAF50", width=2), fill="tozeroy", fillcolor="rgba(76,175,80,0.08)",
                    ), row=1, col=1)
                    fig_bt.add_hline(y=float(bt_res.get("capital", 0)), line_dash="dash",
                                     line_color="gray", opacity=0.5, row=1, col=1)
                    eq_vals = pd.to_numeric(eq_df["equity"], errors="coerce")
                    dd_vals = (eq_vals / eq_vals.cummax() - 1.0) * 100.0
                    fig_bt.add_trace(go.Scatter(
                        x=eq_df["date"], y=dd_vals, mode="lines", name="Drawdown",
                        line=dict(color="#ef5350", width=1.5), fill="tozeroy", fillcolor="rgba(239,83,80,0.15)",
                    ), row=2, col=1)
                    fig_bt.update_layout(
                        template="plotly_dark", height=520, margin=dict(l=40, r=20, t=40, b=30),
                        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                    )
                    st.plotly_chart(fig_bt, use_container_width=True)

                if not tr_df.empty:
                    st.markdown(f"**📋 Simulated Trades ({len(tr_df)})**")
                    show = tr_df.copy()
                    for col in ("entry_price", "exit_price", "pnl_usd", "pnl_pct", "score"):
                        if col in show.columns:
                            show[col] = pd.to_numeric(show[col], errors="coerce")
                    show["Entry"] = show["entry_price"].map(lambda x: f"${x:,.4f}" if pd.notna(x) else "—")
                    show["Exit"] = show["exit_price"].map(lambda x: f"${x:,.4f}" if pd.notna(x) else "—")
                    show["P&L ($)"] = show["pnl_usd"].map(lambda x: f"${x:+,.2f}" if pd.notna(x) else "—")
                    show["P&L (%)"] = show["pnl_pct"].map(lambda x: f"{x:+.2f}%" if pd.notna(x) else "—")
                    show["Score"] = show["score"].map(lambda x: f"{x:+.2f}" if pd.notna(x) else "—")
                    disp_cols = ["symbol", "side", "asset_class", "signal_date", "entry_date", "exit_date",
                                 "Entry", "Exit", "exit_reason", "P&L ($)", "P&L (%)", "bars_held", "Score"]
                    disp_cols = [c for c in disp_cols if c in show.columns]
                    st.dataframe(
                        show[disp_cols].rename(columns={
                            "symbol": "Symbol", "side": "Side", "asset_class": "Class",
                            "signal_date": "Signal Date", "entry_date": "Entry Date", "exit_date": "Exit Date",
                            "exit_reason": "Exit Reason", "bars_held": "Bars Held",
                        }).sort_values("Entry Date", ascending=False),
                        use_container_width=True, hide_index=True, height=420,
                    )
                    st.download_button(
                        "⬇️ Download backtest trades (CSV)",
                        data=tr_df.to_csv(index=False),
                        file_name=f"backtest_trades_{bt_res.get('period', '')}.csv",
                        mime="text/csv", key="bt_dl_trades",
                    )
                    with st.expander("📊 Breakdown by symbol"):
                        by_sym = tr_df.copy()
                        by_sym["pnl_usd"] = pd.to_numeric(by_sym["pnl_usd"], errors="coerce").fillna(0.0)
                        grp = by_sym.groupby("symbol").agg(
                            trades=("pnl_usd", "count"),
                            total_pnl=("pnl_usd", "sum"),
                            win_rate=("pnl_usd", lambda s: (s > 0).mean() * 100.0),
                        ).reset_index()
                        grp["total_pnl"] = grp["total_pnl"].round(2)
                        grp["win_rate"] = grp["win_rate"].round(1)
                        st.dataframe(
                            grp.rename(columns={"symbol": "Symbol", "trades": "Trades",
                                                "total_pnl": "Total P&L ($)", "win_rate": "Win Rate (%)"})
                            .sort_values("Total P&L ($)", ascending=False),
                            use_container_width=True, hide_index=True,
                        )
                else:
                    st.info("No trades were generated for these symbols/settings in this period. "
                            "Try lowering Min |score|, enabling shorts, or a longer period.")

                st.caption("⚠️ Backtest assumptions: daily candles, next-open fills (no lookahead), slippage + fees per side in v2, no leverage, "
                           "SL assumed first when SL & TP are touched in the same bar, no dividends/funding/borrow costs. "
                           "Past simulated performance does not guarantee future paper results.")

    # ═══ TAB 4: PERFORMANCE ══════════════════════════════════════════
    with tab3:
        st.header("📈 Performance Dashboard")

        capital = float(st.session_state.capital)
        closed_df = load_closed_trades()
        eq = compute_equity(st.session_state.positions, capital, closed_df)
        eq_hist = load_equity_history()

        # Closed-trade statistics
        n_closed = len(closed_df)
        if n_closed:
            pnl_series = pd.to_numeric(closed_df["pnl_usd"], errors="coerce").fillna(0)
            wins = pnl_series[pnl_series > 0]
            losses = pnl_series[pnl_series <= 0]
            win_rate = (len(wins) / n_closed) * 100
            avg_win = float(wins.mean()) if len(wins) else 0.0
            avg_loss = float(abs(losses.mean())) if len(losses) else 0.0
            gross_win = float(wins.sum())
            gross_loss = float(abs(losses.sum()))
            profit_factor = (gross_win / gross_loss) if gross_loss > 0 else (float("inf") if gross_win > 0 else 0.0)
            best_trade = float(pnl_series.max())
            worst_trade = float(pnl_series.min())
        else:
            win_rate = avg_win = avg_loss = gross_win = gross_loss = best_trade = worst_trade = 0.0
            profit_factor = 0.0

        m1, m2, m3, m4, m5, m6 = st.columns(6)
        with m1:
            st.metric("Equity", f"${eq['equity']:,.2f}", delta=round(eq["equity"] - capital, 2))
        with m2:
            st.metric("Realized P&L", f"${eq['realized']:,.2f}")
        with m3:
            st.metric("Unrealized P&L", f"${eq['unrealized']:,.2f}")
        with m4:
            st.metric("Win Rate", f"{win_rate:.1f}%" if n_closed else "—")
        with m5:
            pf_txt = "∞" if profit_factor == float("inf") else f"{profit_factor:.2f}"
            st.metric("Profit Factor", pf_txt if n_closed else "—")
        with m6:
            st.metric("Free Cash", f"${eq['cash']:,.2f}")

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.metric("Closed Trades", n_closed)
        with c2:
            st.metric("Avg Win", f"${avg_win:,.2f}")
        with c3:
            st.metric("Avg Loss", f"${avg_loss:,.2f}")
        with c4:
            st.metric("Best / Worst", f"${best_trade:,.2f} / ${worst_trade:,.2f}")

        st.divider()

        # ── Equity curve from snapshots ──
        if not eq_hist.empty and "equity" in eq_hist.columns:
            eh = eq_hist.copy()
            eh["equity"] = pd.to_numeric(eh["equity"], errors="coerce")
            eh["timestamp"] = pd.to_datetime(eh["timestamp"], errors="coerce", utc=True)
            eh = eh.dropna(subset=["equity"])
            if not eh.empty:
                st.subheader("Equity Curve")
                fig_eq = go.Figure()
                fig_eq.add_trace(go.Scatter(
                    x=eh["timestamp"], y=eh["equity"], mode="lines+markers",
                    name="Equity", line=dict(color="#4CAF50", width=2),
                    fill="tozeroy", fillcolor="rgba(76,175,80,0.08)",
                ))
                fig_eq.add_hline(y=capital, line_dash="dash", line_color="gray", opacity=0.5,
                                 annotation_text="Starting capital")
                fig_eq.update_layout(template="plotly_dark", height=380,
                                     xaxis_title="Time", yaxis_title="Equity ($)",
                                     margin=dict(l=40, r=20, t=20, b=40))
                st.plotly_chart(fig_eq, use_container_width=True)

                # Daily performance (last snapshot per day)
                eh["date_only"] = eh["timestamp"].dt.strftime("%Y-%m-%d")
                daily = eh.sort_values("timestamp").groupby("date_only").agg(
                    equity=("equity", "last"),
                    cash=("cash", "last"),
                    realized_pnl=("realized_pnl", "last"),
                    num_positions=("num_positions", "last"),
                    cycles=("equity", "count"),
                ).reset_index().rename(columns={"date_only": "Date"})
                daily["Daily P&L ($)"] = daily["equity"].diff().fillna(daily["equity"].iloc[0] - capital)
                daily["Daily Return (%)"] = (daily["equity"].pct_change() * 100).fillna(
                    (daily["equity"].iloc[0] - capital) / capital * 100 if capital else 0.0
                ).round(2)
                daily["Equity"] = daily["equity"].round(2)
                daily["Realized P&L"] = daily["realized_pnl"].round(2)
                d1, d2 = st.columns(2)
                with d1:
                    st.subheader("📅 Daily Performance")
                    st.dataframe(
                        daily[["Date", "Equity", "Daily P&L ($)", "Daily Return (%)", "Realized P&L", "num_positions"]]
                        .rename(columns={"num_positions": "Positions"}),
                        use_container_width=True, hide_index=True,
                    )
                with d2:
                    st.subheader("🗓️ Monthly Performance")
                    daily["Month"] = daily["Date"].str[:7]
                    monthly = daily.groupby("Month").agg(
                        start_equity=("equity", "first"),
                        end_equity=("equity", "last"),
                        peak_equity=("equity", "max"),
                    ).reset_index()
                    # subtract the day's own P&L to get the month start baseline
                    first_pnl = daily.groupby("Month")["Daily P&L ($)"].first().reset_index()
                    monthly = monthly.merge(first_pnl, on="Month")
                    monthly["Month Return ($)"] = (monthly["end_equity"] - (monthly["start_equity"] - monthly["Daily P&L ($)"])).round(2)
                    monthly["Month Return (%)"] = ((monthly["Month Return ($)"] /
                                                   (monthly["start_equity"] - monthly["Daily P&L ($)"]).replace(0, float("nan"))) * 100).round(2)
                    monthly["Peak Equity"] = monthly["peak_equity"].round(2)
                    monthly["End Equity"] = monthly["end_equity"].round(2)
                    st.dataframe(
                        monthly[["Month", "End Equity", "Month Return ($)", "Month Return (%)", "Peak Equity"]],
                        use_container_width=True, hide_index=True,
                    )
        else:
            st.info("No equity snapshots yet. Run an Auto-Pilot cycle to start tracking performance.")

        # ── Closed trades breakdown by asset class ──
        if n_closed and "asset_class" in closed_df.columns:
            st.subheader("📊 Performance by Asset Class")
            by_class = closed_df.copy()
            by_class["pnl_usd"] = pd.to_numeric(by_class["pnl_usd"], errors="coerce").fillna(0)
            grp = by_class.groupby("asset_class").agg(
                trades=("pnl_usd", "count"),
                total_pnl=("pnl_usd", "sum"),
                win_rate=("pnl_usd", lambda s: (s > 0).mean() * 100),
            ).reset_index()
            grp["total_pnl"] = grp["total_pnl"].round(2)
            grp["win_rate"] = grp["win_rate"].round(1)
            st.dataframe(
                grp.rename(columns={"asset_class": "Asset Class", "trades": "Trades",
                                    "total_pnl": "Total P&L ($)", "win_rate": "Win Rate (%)"}),
                use_container_width=True, hide_index=True,
            )

        # ── Close a position manually ──
        if st.session_state.positions:
            st.divider()
            st.subheader("✋ Manual Close")
            mc1, mc2 = st.columns([2, 1])
            with mc1:
                close_sym = st.selectbox("Position to close at current price",
                                         [f"{p.symbol} ({p.side})" for p in st.session_state.positions])
            with mc2:
                st.write("")
                close_clicked = st.button("Close position now")
                if close_clicked and sync_read_only():
                    st.error("🔒 Read-only cloud sync — add a `GITHUB_TOKEN` secret in Streamlit Cloud to close positions from "
                             "this page. The cloud worker still executes stop-loss / take-profit automatically.")
                elif close_clicked:
                    idx = [f"{p.symbol} ({p.side})" for p in st.session_state.positions].index(close_sym)
                    p = st.session_state.positions[idx]
                    rec = {
                        "symbol": p.symbol, "side": p.side,
                        "asset_class": (p.entry_reason.split("|")[0].strip() if p.entry_reason else ""),
                        "entry_date": p.date_entered, "exit_date": datetime.now().strftime("%Y-%m-%d %H:%M"),
                        "entry_price": p.entry_price, "exit_price": p.current_price, "quantity": p.quantity,
                        "stop_loss": p.stop_loss, "take_profit": p.take_profit,
                        "exit_reason": "MANUAL CLOSE", "pnl_usd": round(p.pnl, 2),
                        "pnl_pct": round(p.pnl_pct, 2), "score": None,
                    }
                    cd = load_closed_trades()
                    cd = pd.concat([cd, pd.DataFrame([rec])], ignore_index=True)
                    save_csv(cd, CLOSED_CSV)
                    st.session_state.positions.pop(idx)
                    save_positions(st.session_state.positions)
                    st.success(f"Closed {p.symbol} — P&L ${p.pnl:+,.2f}")
                    st.rerun()

    # ═══ TAB 4: TRADE HISTORY ═════════════════════════════════════
    with tab4:
        st.header("📋 Trade History")

        closed_df = load_closed_trades()
        if closed_df.empty and not st.session_state.positions:
            st.info("No trades yet. Run an **Auto-Pilot** cycle or execute a trade from the Analysis tab.")
        else:
            if not closed_df.empty:
                st.subheader(f"✅ Closed Trades ({len(closed_df)})")
                hist = closed_df.copy()
                for col in ("pnl_usd", "pnl_pct", "entry_price", "exit_price", "quantity",
                            "stop_loss", "take_profit"):
                    if col in hist.columns:
                        hist[col] = pd.to_numeric(hist[col], errors="coerce")
                def _col(name, default=""):
                    return hist[name] if name in hist.columns else pd.Series([default] * len(hist))

                def _money(series, fmt):
                    s = pd.to_numeric(series, errors="coerce")
                    return s.map(lambda x: fmt.format(x) if pd.notna(x) else "—")

                disp = pd.DataFrame({
                    "Symbol": _col("symbol"),
                    "Side": _col("side"),
                    "Class": _col("asset_class"),
                    "Entered": _col("entry_date").astype(str),
                    "Exited": _col("exit_date").astype(str),
                    "Entry": _money(_col("entry_price", 0), "${:,.4f}"),
                    "Exit": _money(_col("exit_price", 0), "${:,.4f}"),
                    "Qty": _money(_col("quantity", 0), "{:,.6f}"),
                    "Reason": _col("exit_reason"),
                    "P&L ($)": _money(_col("pnl_usd", 0), "${:+,.2f}"),
                    "P&L (%)": _money(_col("pnl_pct", 0), "{:+.2f}%"),
                })
                disp = disp.sort_values("Exited", ascending=False)
                st.dataframe(disp, use_container_width=True, hide_index=True)

            if st.session_state.positions:
                st.subheader(f"📌 Open Positions ({len(st.session_state.positions)})")
                open_disp = pd.DataFrame([
                    {
                        "Symbol": p.symbol, "Side": p.side, "Entered": p.date_entered,
                        "Entry": f"${p.entry_price:,.4f}", "Current": f"${p.current_price:,.4f}",
                        "Qty": f"{p.quantity:,.6f}", "P&L ($)": f"${p.pnl:+,.2f}",
                        "P&L (%)": f"{p.pnl_pct:+.2f}%",
                        "Stop Loss": f"${p.stop_loss:,.4f}" if p.stop_loss else "—",
                        "Take Profit": f"${p.take_profit:,.4f}" if p.take_profit else "—",
                        "Reason / Setup": p.entry_reason,
                        "Status": "OPEN",
                    }
                    for p in st.session_state.positions
                ])
                st.dataframe(open_disp, use_container_width=True, hide_index=True)

        # ── Backup / Export / Restore ──
        st.divider()
        st.subheader("💾 Backup & Export")
        st.caption("Streamlit Cloud wipes local files when the app sleeps or redeploys. Download a backup "
                   "to keep your history, and restore it later on any machine.")
        backup_payload = json.dumps(build_state_snapshot(), default=str, indent=2)
        bcol1, bcol2, bcol3 = st.columns(3)
        with bcol1:
            st.download_button(
                "⬇️ Closed trades (CSV)",
                data=load_closed_trades().to_csv(index=False),
                file_name=f"closed_trades_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
                mime="text/csv", key="dl_closed_csv",
            )
        with bcol2:
            st.download_button(
                "⬇️ Equity history (CSV)",
                data=load_equity_history().to_csv(index=False),
                file_name=f"equity_history_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
                mime="text/csv", key="dl_equity_csv",
            )
        with bcol3:
            st.download_button(
                "💾 Full backup (JSON)",
                data=backup_payload,
                file_name=f"paper_trader_backup_{datetime.now().strftime('%Y%m%d_%H%M')}.json",
                mime="application/json", key="dl_backup_json",
            )
        with st.expander("♻️ Restore from backup"):
            up = st.file_uploader("Upload a paper_trader_backup_*.json file", type=["json"], key="restore_backup")
            if up is not None and st.button("Restore this backup", key="restore_btn"):
                if sync_read_only():
                    st.error("🔒 Read-only cloud sync — add a `GITHUB_TOKEN` secret in Streamlit Cloud to restore data from this page.")
                else:
                    try:
                        payload = json.loads(up.getvalue().decode("utf-8"))
                        if restore_state_snapshot(payload):
                            for _k in ("auto_state", "last_risk", "last_risk_input", "live_closed_notices"):
                                st.session_state.pop(_k, None)
                            st.success("Backup restored — reloading...")
                            st.rerun()
                        else:
                            st.error("Invalid backup file — nothing was changed.")
                    except Exception as e:
                        st.error(f"Could not read backup: {e}")

        # Clear button
        st.divider()
        if st.button("🗑️ Clear All Data"):
            if sync_read_only():
                st.error("🔒 Read-only cloud sync — add a `GITHUB_TOKEN` secret in Streamlit Cloud to clear shared data from this page.")
            else:
                st.session_state.positions = []
                save_positions([])
                save_csv(pd.DataFrame(), TRADES_CSV)
                save_csv(pd.DataFrame(), PORTFOLIO_CSV)
                save_csv(pd.DataFrame(), POSITIONS_CSV)
                save_csv(pd.DataFrame(), CLOSED_CSV)
                save_equity_history(pd.DataFrame())
                # Keep an explicit default auto_state (dirty → pushed) so the old remote state is cleared too
                st.session_state.auto_state = dict(DEFAULT_AUTO_SETTINGS)
                save_auto_state(dict(DEFAULT_AUTO_SETTINGS))
                for _k in ("last_risk", "last_risk_input", "bt_result"):
                    if _k in st.session_state:
                        del st.session_state[_k]
                try:
                    cloud_sync.flush()
                except Exception:
                    pass
                st.success("All data cleared!")
                st.rerun()


def main():
    """Entry point: render the app, then push any changed state to the shared cloud branch."""
    try:
        _render_app()
    finally:
        # Runs on normal completion AND on st.rerun() (RerunException) so manual actions are never lost
        try:
            cloud_sync.flush()
        except Exception:
            pass


if __name__ == "__main__":
    main()
