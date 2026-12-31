"""
Strategy v2 — Multi-Signal Engine (fictional paper trading only)
================================================================
Built from free Yahoo Finance daily OHLCV data only. The five signal modules are honest
proxies, NOT institutional order flow / on-chain whale data / cross-exchange arbitrage:

  1. Momentum / trend   — MA structure, medium-term returns, 20/55-day breakouts
  2. Order-flow proxy   — Chaikin Money Flow, up/down volume, OBV slope (daily bars)
  3. Volume flow proxy  — MFI, VWAP deviation/trend, accumulation/distribution slope
  4. Volatility         — Bollinger squeeze breakout direction + ATR regime filters
  5. Market regime      — benchmark (SPY for stocks/ETFs/commodities, BTC-USD for crypto)
                          distance from its 200-day MA and MA200 slope

The "router" (composite score) requires momentum and flow agreement and can be filtered
by the market regime. The same functions are used by the live Analyst and the Backtest
so there is no mismatch between what we simulate and what runs.

Results of this strategy are not guaranteed. On a 6-year in-sample test (2020-2026) it
roughly matched SPY with about half the drawdown; that is in-sample and could decay.
"""

import numpy as np
import pandas as pd

STRATEGY_VERSION = 3
STRATEGY_KEY = "multi_signal_v3"

BENCHMARK_BY_CLASS = {
    "Crypto": "BTC-USD",
    "Stocks": "SPY",
    "ETF": "SPY",
    "Commodities": "SPY",
}

DEFAULT_V2_PARAMS = {
    # router / entries
    "min_score": 0.50,
    # minimum 20-day average dollar volume (USD); blocks illiquid microcaps / obscure tokens
    "min_dollar_vol": 20_000_000.0,
    # futures volume on Yahoo is contract counts (not notional), so use a lower notional floor
    "commodity_min_dollar_vol": 1_000_000.0,
    "allow_shorts": False,
    "allow_long": True,
    "require_agreement": True,
    "min_momentum_agree": 0.15,
    "min_orderflow_agree": -0.20,
    "max_orderflow_agree": 0.20,
    "regime_filter": True,
    "regime_long_block": -0.20,
    "regime_short_block": 0.20,
    "min_atr_pct": 0.008,
    "max_atr_pct": 0.12,
    # exits / sizing
    "sl_atr": 2.0,
    "tp_atr": 4.0,
    "trail_atr": 0.0,
    "max_hold_bars": 20,
    "exit_on_flip": True,
    "flip_threshold": 0.0,
    "min_stop_pct": 0.01,
    "max_stop_pct": 0.12,
    "risk_per_trade_pct": 1.0,
    "max_position_pct": 20.0,
    "max_positions": 5,
    "max_crypto_positions": 1,
    # costs (included in backtest)
    "slippage_bps": 5.0,
    "fee_bps": 5.0,
    "crypto_fee_bps": 10.0,
    # module weights — rebalanced 2026-12 after IC audit:
    # order-flow (+0.025 10d IC) and flow (+0.008) carry signal; momentum adds trend structure;
    # reversal had ~zero IC and is disabled. Regime remains as filter, smaller weight.
    "weights": {
        "momentum": 0.35,
        "orderflow": 0.25,
        "flow": 0.25,
        "reversal": 0.0,
        "regime": 0.15,
    },
}


def params_with_defaults(params=None):
    """Merge overrides into the v2 defaults (deep-copying the weights dict)."""
    out = dict(DEFAULT_V2_PARAMS)
    out["weights"] = dict(DEFAULT_V2_PARAMS["weights"])
    if isinstance(params, dict):
        w = params.get("weights")
        if isinstance(w, dict):
            out["weights"].update(w)
        for k, v in params.items():
            if k != "weights":
                out[k] = v
    return out


def benchmark_symbol(asset_class: str) -> str:
    return BENCHMARK_BY_CLASS.get(asset_class, "SPY")


def _clean_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize OHLCV frame: numeric columns, tz-naive sorted index, Volume present."""
    if df is None or df.empty:
        return pd.DataFrame()
    h = df.copy()
    if isinstance(h.columns, pd.MultiIndex):
        h.columns = h.columns.get_level_values(-1)
    keep = [c for c in ("Open", "High", "Low", "Close", "Volume") if c in h.columns]
    if "Close" not in keep:
        return pd.DataFrame()
    h = h[keep]
    for c in keep:
        h[c] = pd.to_numeric(h[c], errors="coerce")
    if "Volume" not in h.columns:
        h["Volume"] = 0.0
    else:
        h["Volume"] = h["Volume"].fillna(0.0).astype(float)
    h = h.dropna(subset=["Close"])
    if isinstance(h.index, pd.DatetimeIndex):
        try:
            if h.index.tz is not None:
                h.index = h.index.tz_localize(None)
        except Exception:
            pass
        h.index = pd.to_datetime(h.index).normalize()
        h = h[~h.index.duplicated(keep="last")].sort_index()
    return h


def _rsi(series: pd.Series, n: int = 14) -> pd.Series:
    d = series.diff()
    up = d.clip(lower=0).ewm(alpha=1.0 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1.0 / n, adjust=False).mean()
    rs = up / dn.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def _atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    h, l, c = df["High"], df["Low"], df["Close"]
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / n, adjust=False).mean()


def _mfi(df: pd.DataFrame, n: int = 14) -> pd.Series:
    tp = (df["High"] + df["Low"] + df["Close"]) / 3.0
    mf = tp * df["Volume"]
    pos = mf.where(tp > tp.shift(), 0.0)
    neg = mf.where(tp < tp.shift(), 0.0)
    ps = pos.rolling(n).sum()
    ns = neg.rolling(n).sum()
    ratio = ps / ns.replace(0, np.nan)
    return 100 - 100 / (1 + ratio)


def _benchmark_regime(bench_df, index, params):
    """Market-regime score aligned to the symbol's dates; 0 when no benchmark."""
    if bench_df is None or len(bench_df) < 60:
        return pd.Series(0.0, index=index), 0.5
    b = _clean_frame(bench_df)
    if b.empty or "Close" not in b.columns:
        return pd.Series(0.0, index=index), 0.5
    bm = b["Close"]
    bma = bm.rolling(200).mean()
    reg = np.tanh((bm / bma - 1.0) / float(params.get("regime_scale", 0.08)))
    reg_slope = np.tanh((bma / bma.shift(20) - 1.0) / 0.04)
    score = (0.6 * reg + 0.4 * reg_slope).clip(-1.0, 1.0)
    aligned = score.reindex(index.union(score.index)).ffill().reindex(index).fillna(0.0)
    above = (bm > bma).astype(float).reindex(index.union(bm.index)).ffill().reindex(index).fillna(0.5)
    return aligned, above


def build_features(df: pd.DataFrame, bench_df: pd.DataFrame = None, params: dict = None) -> pd.DataFrame:
    """Compute all v2 indicators/modules/scores for every bar (no lookahead)."""
    p = params_with_defaults(params)
    h = _clean_frame(df)
    if h.empty or len(h) < 30:
        return pd.DataFrame()
    df = h.copy()
    c, o, hi, lo = df["Close"], df["Open"], df["High"], df["Low"]
    v = df["Volume"].astype(float)
    if "Open" not in df.columns:
        o = c
        df["Open"] = o
    if "High" not in df.columns:
        hi = c
        df["High"] = hi
    if "Low" not in df.columns:
        lo = c
        df["Low"] = lo

    for n in (10, 20, 50, 200):
        df[f"MA{n}"] = c.rolling(n).mean()
    df["EMA12"] = c.ewm(span=12, adjust=False).mean()
    df["EMA26"] = c.ewm(span=26, adjust=False).mean()
    df["MACD"] = df["EMA12"] - df["EMA26"]
    df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["RSI"] = _rsi(c, int(p.get("rsi_n", 14)))
    df["ATR"] = _atr(df, int(p.get("atr_n", 14)))
    df["ATR_pct"] = df["ATR"] / c

    mid = c.rolling(20).mean()
    sd = c.rolling(20).std()
    df["BB_upper"] = mid + 2 * sd
    df["BB_lower"] = mid - 2 * sd
    df["BB_z"] = (c - mid) / sd.replace(0, np.nan)
    df["BB_width"] = (df["BB_upper"] - df["BB_lower"]) / mid

    df["Vol_ma20"] = v.rolling(20).mean()
    df["Vol_ratio"] = v / df["Vol_ma20"].replace(0, np.nan)
    df["DollarVol20"] = (c * v).rolling(20).mean()
    df["ROC20"] = c.pct_change(20)
    df["ROC60"] = c.pct_change(60)
    df["ROC120"] = c.pct_change(120)
    df["MA200_slope"] = df["MA200"] / df["MA200"].shift(20) - 1
    df["PriorHigh20"] = hi.rolling(20).max().shift(1)
    df["PriorLow20"] = lo.rolling(20).min().shift(1)
    df["PriorHigh55"] = hi.rolling(55).max().shift(1)
    df["PriorLow55"] = lo.rolling(55).min().shift(1)

    # ── Order-flow proxy (daily bars only) ──
    rng = (hi - lo).replace(0, np.nan)
    clv = (((c - lo) - (hi - c)) / rng).fillna(0.0)
    mfv = clv * v
    df["CMF"] = mfv.rolling(20).sum() / v.rolling(20).sum().replace(0, np.nan)
    upv = (v * (c > o)).rolling(20).sum()
    dnv = (v * (c < o)).rolling(20).sum()
    df["UpDownVol"] = (upv - dnv) / (upv + dnv).replace(0, np.nan)
    signed_v = np.sign(c.diff().fillna(0)) * v
    df["OBV"] = signed_v.cumsum()
    df["OBV_slope"] = (df["OBV"] - df["OBV"].shift(20)) / (
        v.rolling(20).mean().replace(0, np.nan) * 20
    )

    # ── Volume / flow proxy ──
    df["MFI"] = _mfi(df, 14)
    tp = (hi + lo + c) / 3.0
    df["VWAP20"] = (tp * v).rolling(20).sum() / v.rolling(20).sum().replace(0, np.nan)
    df["VWAP_dev"] = c / df["VWAP20"] - 1
    df["VWAP_trend"] = df["VWAP20"] / df["VWAP20"].shift(5) - 1
    ad = clv * v
    df["AD_slope"] = (ad.cumsum() - ad.cumsum().shift(20)) / (
        v.rolling(20).mean().replace(0, np.nan) * 20
    )
    df["Range_pct"] = (hi - lo) / c

    # ── Market regime ──
    regime, bench_above = _benchmark_regime(bench_df, df.index, p)
    df["Regime"] = regime
    df["Bench_above"] = bench_above

    # ── Module 1: momentum / trend ──
    ma20, ma50, ma200 = df["MA20"], df["MA50"], df["MA200"]
    trend = (
        0.28 * np.tanh((c / ma50 - 1.0) / 0.05)
        + 0.18 * np.tanh((ma20 / ma50 - 1.0) / 0.03)
        + 0.22 * np.tanh((ma50 / ma200 - 1.0) / 0.06)
        + 0.16 * np.tanh((c / ma200 - 1.0) / 0.15)
        + 0.16 * np.tanh(df["MA200_slope"] / 0.04)
    )
    roc = 0.5 * np.tanh(df["ROC20"] / 0.12) + 0.5 * np.tanh(df["ROC60"] / 0.25)
    breakout = np.where(c > df["PriorHigh20"], 0.55, np.where(c < df["PriorLow20"], -0.55, 0.0))
    breakout = np.where(c > df["PriorHigh55"], 1.0, np.where(c < df["PriorLow55"], -1.0, breakout))
    momentum = (0.50 * trend + 0.30 * roc + 0.20 * pd.Series(breakout, index=df.index)).clip(-1, 1)

    # ── Module 2: order-flow proxy ──
    orderflow = (
        0.45 * (df["CMF"] * 4).clip(-1, 1)
        + 0.30 * df["UpDownVol"].fillna(0) * 1.5
        + 0.25 * np.tanh(df["OBV_slope"] / 2.0)
    ).clip(-1, 1)

    # ── Module 3: volume flow proxy ──
    mfi_dir = ((df["MFI"] - 50) / 25).clip(-1, 1).fillna(0)
    flow = (
        0.40 * mfi_dir
        + 0.30 * np.tanh(df["VWAP_dev"] / 0.03)
        + 0.20 * np.tanh(df["VWAP_trend"] / 0.03)
        + 0.10 * np.tanh(df["AD_slope"] / 2.0)
    ).clip(-1, 1)

    # ── Module 4: volatility / mean reversion + squeeze direction ──
    rsi_rev = np.where(df["RSI"] < 30, (30 - df["RSI"]) / 30,
                       np.where(df["RSI"] > 70, -(df["RSI"] - 70) / 30, 0.0))
    bb_rev = (-df["BB_z"] / 2.2).clip(-1, 1).fillna(0)
    width_rank = df["BB_width"].rolling(120).rank(pct=True)
    squeeze = np.where((width_rank < 0.25) & (c > df["BB_upper"]), 0.5,
                       np.where((width_rank < 0.25) & (c < df["BB_lower"]), -0.5, 0.0))
    vol_dir = pd.Series(squeeze, index=df.index).fillna(0.0)
    reversal = (0.45 * rsi_rev + 0.35 * bb_rev).clip(-1, 1)
    reversal = ((reversal + 0.25 * vol_dir).clip(-1, 1)) / 1.25

    # ── Router: weighted composite ──
    w = p["weights"]
    wsum = sum(float(v) for v in w.values()) or 1.0
    composite = (
        float(w["momentum"]) * momentum
        + float(w["orderflow"]) * orderflow
        + float(w["flow"]) * flow
        + float(w["reversal"]) * reversal
        + float(w["regime"]) * regime
    ) / wsum

    df["m_momentum"] = momentum.round(4)
    df["m_orderflow"] = orderflow.round(4)
    df["m_flow"] = flow.round(4)
    df["m_reversal"] = reversal.round(4)
    df["m_volatility"] = vol_dir.round(4)
    df["m_regime"] = regime.round(4)
    df["score"] = composite.clip(-1, 1).round(4)
    return df


def modules_of(row) -> dict:
    """Return the five module scores from a features row / analysis dict."""
    def _g(k):
        try:
            v = row.get(k, 0.0)
            return 0.0 if v is None or pd.isna(v) else round(float(v), 2)
        except Exception:
            return 0.0
    return {
        "momentum": _g("m_momentum"),
        "orderflow": _g("m_orderflow"),
        "flow": _g("m_flow"),
        "volatility": _g("m_volatility"),
        "reversal": _g("m_reversal"),
        "regime": _g("m_regime"),
    }


def agreement_ok(row, side: str, params: dict = None) -> bool:
    """Router gate: momentum and order-flow proxy should not disagree with the trade side."""
    p = params_with_defaults(params)
    try:
        mom = float(row.get("m_momentum", 0) or 0)
        of = float(row.get("m_orderflow", 0) or 0)
    except Exception:
        return False
    if side == "LONG":
        return mom >= float(p["min_momentum_agree"]) and of >= float(p["min_orderflow_agree"])
    return mom <= -float(p["min_momentum_agree"]) and of <= float(p["max_orderflow_agree"])


def regime_ok(row, side: str, params: dict = None) -> bool:
    p = params_with_defaults(params)
    try:
        reg = float(row.get("m_regime", 0) or 0)
    except Exception:
        reg = 0.0
    if side == "LONG":
        return reg >= float(p["regime_long_block"])
    return reg <= float(p["regime_short_block"])


def entry_filter_ok(row, side: str, price: float, params: dict = None) -> tuple:
    """Check the shared entry filters. Returns (ok, reason)."""
    p = params_with_defaults(params)
    try:
        atr = float(row.get("ATR"))
        atr_pct = float(row.get("ATR_pct"))
    except Exception:
        return False, "no ATR"
    if pd.isna(atr) or pd.isna(atr_pct) or atr <= 0 or price <= 0:
        return False, "no ATR"
    if atr_pct < float(p["min_atr_pct"]):
        return False, f"ATR% {atr_pct:.2%} too low"
    if atr_pct > float(p["max_atr_pct"]):
        return False, f"ATR% {atr_pct:.2%} too high"
    try:
        if pd.isna(row.get("MA200")):
            return False, "no MA200"
    except Exception:
        return False, "no MA200"
    mdv = float(p.get("min_dollar_vol", 0.0) or 0.0)
    if mdv > 0:
        try:
            dv = float(row.get("DollarVol20"))
        except Exception:
            dv = 0.0
        if pd.isna(dv) or dv < mdv:
            return False, f"liquidity ${dv/1e6:.1f}M < ${mdv/1e6:.0f}M"
    if bool(p["require_agreement"]) and not agreement_ok(row, side, p):
        return False, "modules disagree"
    if bool(p["regime_filter"]) and not regime_ok(row, side, p):
        return False, "regime filter"
    return True, ""


def class_entry_params(params: dict, asset_class: str) -> dict:
    """Return entry-filter params adjusted for Yahoo's futures volume units."""
    p = params_with_defaults(params)
    if str(asset_class or "") == "Commodities":
        try:
            p = dict(p)
            p["min_dollar_vol"] = min(float(p.get("min_dollar_vol", 0) or 0.0),
                                      float(p.get("commodity_min_dollar_vol", 1_000_000.0)))
        except Exception:
            pass
    return p


def atr_stops(price: float, atr: float, side: str, params: dict = None) -> tuple:
    """ATR stop/target with the same 1%..12% stop-distance clamp used in backtests."""
    p = params_with_defaults(params)
    sl_mult = float(p["sl_atr"])
    tp_mult = float(p["tp_atr"])
    dist = sl_mult * max(float(atr or 0.0), 0.0)
    if dist <= 0:
        dist = price * 0.03
    stop_pct = dist / price if price > 0 else 0.0
    lo_pct = float(p["min_stop_pct"])
    hi_pct = float(p["max_stop_pct"])
    if stop_pct < lo_pct:
        scale = lo_pct / max(stop_pct, 1e-9)
        dist *= scale
    elif stop_pct > hi_pct:
        scale = hi_pct / max(stop_pct, 1e-9)
        dist *= scale
    if side == "LONG":
        return price - dist, price + (tp_mult * dist / max(sl_mult, 1e-9))
    return price + dist, price - (tp_mult * dist / max(sl_mult, 1e-9))


# ═══════════════════════════════════════════════════════════════════════════
# Backtest engine for Strategy v2 (same signals/filters as the live Analyst)
# ═══════════════════════════════════════════════════════════════════════════

def _position_size(equity: float, cash: float, entry: float, stop: float,
                   risk_pct: float, max_pct: float) -> tuple:
    if entry <= 0 or equity <= 0 or cash <= 0:
        return 0.0, 0.0
    dist = abs(entry - stop)
    if dist <= 0:
        dist = entry * 0.03
    qty = (equity * risk_pct / 100.0) / dist
    cost = min(qty * entry, equity * max_pct / 100.0, cash)
    qty = cost / entry if entry > 0 else 0.0
    return qty, cost


def _empty_side():
    return {"trades": 0, "win_rate": 0.0, "total_pnl": 0.0, "avg_pnl": 0.0, "best": 0.0, "worst": 0.0}


def backtest_stats(trades_df: pd.DataFrame, equity_df: pd.DataFrame, capital: float) -> dict:
    """Aggregate stats; same field names as app.compute_backtest_stats plus risk metrics."""
    capital = float(capital or 0.0)
    stats = {
        "final_equity": capital, "total_return_pct": 0.0, "realized_pnl": 0.0,
        "n_trades": 0, "win_rate": 0.0, "profit_factor": 0.0, "avg_win": 0.0, "avg_loss": 0.0,
        "best": 0.0, "worst": 0.0, "expectancy": 0.0, "max_dd_pct": 0.0, "max_dd_usd": 0.0,
        "long": _empty_side(), "short": _empty_side(), "exit_reasons": {},
        "equity_days": int(len(equity_df)) if equity_df is not None else 0,
        "cagr_pct": 0.0, "sharpe": 0.0, "volatility_pct": 0.0, "yearly_returns": {},
    }
    if equity_df is not None and not equity_df.empty and "equity" in equity_df.columns:
        eq_series = pd.to_numeric(equity_df["equity"], errors="coerce").dropna()
        if len(eq_series):
            final = float(eq_series.iloc[-1])
            stats["final_equity"] = round(final, 2)
            stats["total_return_pct"] = round((final / capital - 1.0) * 100.0, 2) if capital else 0.0
            peak = eq_series.cummax()
            stats["max_dd_usd"] = round(float((eq_series - peak).min()), 2)
            stats["max_dd_pct"] = round(float((eq_series / peak - 1.0).min() * 100.0), 2)
            try:
                eq = equity_df.copy()
                eq["_d"] = pd.to_datetime(eq["date"], errors="coerce")
                eq = eq.dropna(subset=["_d"]).set_index("_d")
                eq["_e"] = pd.to_numeric(eq["equity"], errors="coerce")
                rets = eq["_e"].pct_change().fillna(0.0)
                days = max((eq.index[-1] - eq.index[0]).days, 1)
                cagr = (final / capital) ** (365.25 / days) - 1.0 if capital > 0 and final > 0 else 0.0
                vol = float(rets.std() * np.sqrt(252))
                sharpe = (float(rets.mean()) * 252) / vol if vol > 1e-12 else 0.0
                stats["cagr_pct"] = round(float(cagr) * 100.0, 1)
                stats["sharpe"] = round(float(sharpe), 2)
                stats["volatility_pct"] = round(vol * 100.0, 1)
                y = eq["_e"].resample("YE").last()
                yearly = y.pct_change()
                if len(yearly):
                    yearly.iloc[0] = (y.iloc[0] / capital - 1.0) if capital else 0.0
                stats["yearly_returns"] = {str(k.year): round(float(v) * 100.0, 1)
                                           for k, v in yearly.items() if pd.notna(v)}
            except Exception:
                pass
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


def run_backtest_v2(data: dict, settings: dict, capital: float, class_map: dict = None) -> dict:
    """Event-driven daily backtest for Strategy v2. Next-open fills, fees + slippage, SL-first."""
    p = params_with_defaults(settings)
    capital = float(capital)
    min_score = abs(float(p["min_score"]))
    allow_shorts = bool(p["allow_shorts"])
    allow_long = bool(p.get("allow_long", True))
    try:
        max_positions = max(1, int(p["max_positions"]))
    except Exception:
        max_positions = 5
    risk_pct = float(p["risk_per_trade_pct"])
    max_pos_pct = float(p["max_position_pct"])
    max_crypto = int(p.get("max_crypto_positions", 1) or 0)
    slip = max(0.0, float(p["slippage_bps"])) / 10000.0
    fee_stock = max(0.0, float(p["fee_bps"])) / 10000.0
    fee_crypto = max(0.0, float(p["crypto_fee_bps"])) / 10000.0
    sl_atr = float(p["sl_atr"])
    tp_atr = float(p["tp_atr"])
    trail_atr = float(p["trail_atr"])
    max_hold = int(p.get("max_hold_bars", 0) or 0)
    exit_on_flip = bool(p.get("exit_on_flip", True))
    flip_thr = float(p.get("flip_threshold", 0.0))

    if class_map is None:
        class_map = {}
    trade_syms = settings.get("_trade_symbols")
    if not trade_syms:
        trade_syms = [s for s in data.keys()]
    trade_syms = [s for s in trade_syms if s in data]

    prepared, missing, bh_returns = {}, [], []
    bench_cache = {}
    for sym in trade_syms:
        try:
            h = _clean_frame(data.get(sym))
            if h.empty or len(h) < 60:
                missing.append(sym)
                continue
            cls = class_map.get(sym)
            if not cls:
                cls = "Crypto" if str(sym).upper().endswith("-USD") else "Stocks"
            bname = benchmark_symbol(cls)
            bench = data.get(bname)
            if bench is None and cls == "Crypto":
                bench = data.get("SPY")
            if bench is None:
                bench = data.get("SPY")
            if bench is not None and bname not in bench_cache:
                bench_cache[bname] = _clean_frame(bench)
            feat = build_features(h, bench_cache.get(bname) if bname in bench_cache else None, p)
            if feat.empty or len(feat) < 60:
                missing.append(sym)
                continue
            first_close, last_close = float(feat["Close"].iloc[0]), float(feat["Close"].iloc[-1])
            if first_close > 0:
                bh_returns.append((last_close / first_close - 1.0) * 100.0)
            prepared[sym] = (feat, cls)
        except Exception:
            missing.append(sym)
            continue

    buy_hold_pct = float(np.mean(bh_returns)) if bh_returns else 0.0
    if not prepared:
        return {
            "trades": pd.DataFrame(), "equity": pd.DataFrame(),
            "stats": backtest_stats(pd.DataFrame(), pd.DataFrame(), capital),
            "buy_hold_pct": 0.0, "symbols": [], "missing": missing,
            "period": settings.get("period", ""), "capital": capital,
            "settings": dict(settings), "strategy": STRATEGY_KEY,
        }

    all_dates = sorted(set().union(*[set(f.index) for f, _ in prepared.values()]))
    try:
        sim_start = pd.Timestamp(settings["start_date"]) if settings.get("start_date") else None
        sim_end = pd.Timestamp(settings["end_date"]) if settings.get("end_date") else None
    except Exception:
        sim_start, sim_end = None, None
    if sim_start is not None or sim_end is not None:
        all_dates = [d for d in all_dates if (sim_start is None or d >= sim_start)
                     and (sim_end is None or d <= sim_end)]
        if not all_dates:
            return {
                "trades": pd.DataFrame(), "equity": pd.DataFrame(),
                "stats": backtest_stats(pd.DataFrame(), pd.DataFrame(), capital),
                "buy_hold_pct": 0.0, "symbols": list(prepared.keys()), "missing": missing,
                "period": settings.get("period", ""), "capital": capital,
                "settings": dict(settings), "strategy": STRATEGY_KEY,
            }
        bh_recalc = []
        for sym, (f, _cls) in prepared.items():
            try:
                s = f["Close"]
                s = s[(s.index >= all_dates[0]) & (s.index <= all_dates[-1])]
                if len(s) > 1 and float(s.iloc[0]) > 0:
                    bh_recalc.append((float(s.iloc[-1]) / float(s.iloc[0]) - 1.0) * 100.0)
            except Exception:
                pass
        if bh_recalc:
            buy_hold_pct = float(np.mean(bh_recalc))
    cash = capital
    positions, pending, trades, equity_rows = [], [], [], []
    last_close = {}
    equity_prev = capital
    index_sets = {s: set(f.index) for s, (f, _) in prepared.items()}

    for dt in all_dates:
        bars = {}
        for sym, (f, _cls) in prepared.items():
            if dt in index_sets[sym]:
                row = f.loc[dt]
                if isinstance(row, pd.DataFrame):
                    row = row.iloc[-1]
                bars[sym] = row
        if not bars:
            continue
        for sym, row in bars.items():
            if pd.notna(row.get("Close")):
                last_close[sym] = float(row["Close"])

        # 1) pending entries at today's open
        pending.sort(key=lambda o: abs(o["score"]), reverse=True)
        for order in pending:
            sym = order["symbol"]
            cls = order["asset_class"]
            if sym not in bars or any(pos["symbol"] == sym for pos in positions):
                continue
            if len(positions) >= max_positions:
                continue
            if cls == "Crypto" and sum(1 for pos in positions if pos["asset_class"] == "Crypto") >= max_crypto:
                continue
            row = bars[sym]
            op = float(row["Open"]) if pd.notna(row.get("Open")) else 0.0
            if op <= 0:
                continue
            side = order["side"]
            fill = op * (1.0 + slip) if side == "LONG" else op * (1.0 - slip)
            sl, tp = order["stop_loss"], order["take_profit"]
            if side == "LONG" and (fill <= sl or fill >= tp):
                continue
            if side == "SHORT" and (fill >= sl or fill <= tp):
                continue
            qty, cost = _position_size(equity_prev, cash, fill, sl, risk_pct, max_pos_pct)
            if qty <= 0 or cost < 10 or cost > cash + 1e-6:
                continue
            fee_rate = fee_crypto if cls == "Crypto" else fee_stock
            entry_fee = cost * fee_rate
            cash -= (cost + entry_fee)
            positions.append({
                "symbol": sym, "side": side, "asset_class": cls,
                "entry_date": str(dt)[:10], "signal_date": order.get("signal_date", ""),
                "entry_price": fill, "quantity": qty, "cost": cost,
                "stop_loss": sl, "take_profit": tp, "atr": order.get("atr", 0.0),
                "score": order["score"], "bars_held": 0, "entry_fee": entry_fee,
            })

        # 2) manage open positions with today's OHLC
        still_open = []
        for pos in positions:
            sym = pos["symbol"]
            row = bars.get(sym)
            if row is None:
                still_open.append(pos)
                continue
            o, hi, lo, cl = (float(row["Open"]), float(row["High"]),
                             float(row["Low"]), float(row["Close"]))
            sl, tp = pos["stop_loss"], pos["take_profit"]
            exit_price, reason = None, None
            if pos["side"] == "LONG":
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
            pos["bars_held"] += 1
            sc = row.get("score")
            if (exit_price is None and exit_on_flip and pos["bars_held"] >= 2
                    and sc is not None and pd.notna(sc)):
                scf = float(sc)
                if pos["side"] == "LONG" and scf < -flip_thr:
                    exit_price, reason = cl, "SIGNAL EXIT"
                elif pos["side"] == "SHORT" and scf > flip_thr:
                    exit_price, reason = cl, "SIGNAL EXIT"
            if exit_price is None and max_hold > 0 and pos["bars_held"] >= max_hold:
                exit_price, reason = cl, "TIME EXIT"
            if exit_price is not None:
                xfill = exit_price * (1.0 - slip) if pos["side"] == "LONG" else exit_price * (1.0 + slip)
                fee_rate = fee_crypto if pos["asset_class"] == "Crypto" else fee_stock
                gross = ((xfill - pos["entry_price"]) if pos["side"] == "LONG"
                         else (pos["entry_price"] - xfill)) * pos["quantity"]
                exit_fee = xfill * pos["quantity"] * fee_rate
                fees = pos["entry_fee"] + exit_fee
                pnl = gross - fees
                cash += pos["cost"] + gross - exit_fee
                trades.append({
                    "symbol": sym, "side": pos["side"], "asset_class": pos["asset_class"],
                    "signal_date": pos.get("signal_date", ""), "entry_date": pos["entry_date"],
                    "exit_date": str(dt)[:10],
                    "entry_price": round(pos["entry_price"], 6), "exit_price": round(xfill, 6),
                    "quantity": round(pos["quantity"], 8), "stop_loss": sl, "take_profit": tp,
                    "exit_reason": reason, "pnl_usd": round(pnl, 2),
                    "pnl_pct": round((pnl / pos["cost"] * 100.0) if pos["cost"] else 0.0, 2),
                    "bars_held": pos["bars_held"], "score": pos["score"], "fees": round(fees, 2),
                })
            else:
                if trail_atr > 0:
                    atr_val = pos.get("atr", 0.0) or 0.0
                    if atr_val > 0:
                        if pos["side"] == "LONG":
                            new_sl = cl - trail_atr * atr_val
                            if new_sl > pos["stop_loss"] and new_sl < cl:
                                pos["stop_loss"] = new_sl
                        else:
                            new_sl = cl + trail_atr * atr_val
                            if new_sl < pos["stop_loss"] and new_sl > cl:
                                pos["stop_loss"] = new_sl
                still_open.append(pos)
        positions = still_open

        # 3) signals at today's close -> pending for tomorrow's open
        pending = []
        open_syms = {pos["symbol"] for pos in positions}
        for sym, row in bars.items():
            if sym in open_syms:
                continue
            sc = row.get("score")
            if sc is None or pd.isna(sc):
                continue
            sc = float(sc)
            if sc >= min_score and allow_long:
                side = "LONG"
            elif allow_shorts and sc <= -min_score:
                side = "SHORT"
            else:
                continue
            price = float(row["Close"])
            atr_val = row.get("ATR")
            if pd.isna(atr_val) or price <= 0:
                continue
            ok, _why = entry_filter_ok(row, side, price, class_entry_params(p, prepared[sym][1]))
            if not ok:
                continue
            sl, tp = atr_stops(price, float(atr_val), side, p)
            pending.append({
                "symbol": sym, "side": side, "asset_class": prepared[sym][1], "score": sc,
                "stop_loss": float(sl), "take_profit": float(tp), "atr": float(atr_val),
                "signal_date": str(dt)[:10],
            })

        # 4) mark-to-market at close
        pos_value = 0.0
        for pos in positions:
            px = last_close.get(pos["symbol"], pos["entry_price"])
            if pos["side"] == "LONG":
                pos_value += pos["cost"] + (px - pos["entry_price"]) * pos["quantity"]
            else:
                pos_value += pos["cost"] + (pos["entry_price"] - px) * pos["quantity"]
        equity_prev = cash + pos_value
        equity_rows.append({"date": dt, "equity": round(equity_prev, 2),
                            "cash": round(cash, 2), "open_positions": len(positions)})

    # close anything still open at final close
    for pos in positions:
        px = last_close.get(pos["symbol"], pos["entry_price"])
        xfill = px * (1.0 - slip) if pos["side"] == "LONG" else px * (1.0 + slip)
        fee_rate = fee_crypto if pos["asset_class"] == "Crypto" else fee_stock
        gross = ((xfill - pos["entry_price"]) if pos["side"] == "LONG"
                 else (pos["entry_price"] - xfill)) * pos["quantity"]
        exit_fee = xfill * pos["quantity"] * fee_rate
        fees = pos["entry_fee"] + exit_fee
        pnl = gross - fees
        cash += pos["cost"] + gross - exit_fee
        trades.append({
            "symbol": pos["symbol"], "side": pos["side"], "asset_class": pos["asset_class"],
            "signal_date": pos.get("signal_date", ""), "entry_date": pos["entry_date"],
            "exit_date": str(all_dates[-1])[:10],
            "entry_price": round(pos["entry_price"], 6), "exit_price": round(xfill, 6),
            "quantity": round(pos["quantity"], 8), "stop_loss": pos["stop_loss"],
            "take_profit": pos["take_profit"], "exit_reason": "OPEN @ END",
            "pnl_usd": round(pnl, 2),
            "pnl_pct": round((pnl / pos["cost"] * 100.0) if pos["cost"] else 0.0, 2),
            "bars_held": pos["bars_held"], "score": pos["score"], "fees": round(fees, 2),
        })

    trades_df = pd.DataFrame(trades)
    equity_df = pd.DataFrame(equity_rows)
    stats = backtest_stats(trades_df, equity_df, capital)
    if trades_df.empty:
        stats["realized_pnl"] = round(float(cash) - capital, 2)

    # benchmarks over the same period
    for key, bsym in (("spy_buy_hold_pct", "SPY"), ("btc_buy_hold_pct", "BTC-USD")):
        try:
            b = _clean_frame(data.get(bsym))
            if not b.empty:
                s = b["Close"]
                s = s[(s.index >= all_dates[0]) & (s.index <= all_dates[-1])]
                if len(s) > 1:
                    stats[key] = round(float((s.iloc[-1] / s.iloc[0] - 1.0) * 100.0), 2)
        except Exception:
            pass

    return {
        "trades": trades_df, "equity": equity_df, "stats": stats,
        "buy_hold_pct": round(buy_hold_pct, 2), "symbols": list(prepared.keys()),
        "missing": missing, "period": settings.get("period", ""),
        "capital": capital, "settings": dict(settings), "strategy": STRATEGY_KEY,
    }
