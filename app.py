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
from datetime import datetime, timedelta
from dataclasses import dataclass, field, asdict
from typing import Optional
from collections import defaultdict
import io

# ─── File helpers ───────────────────────────────────────────────────────

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
PORTFOLIO_CSV = os.path.join(DATA_DIR, "portfolio.csv")
POSITIONS_CSV = os.path.join(DATA_DIR, "positions.csv")
TRADES_CSV = os.path.join(DATA_DIR, "trades.csv")
ANALYSIS_LOG = os.path.join(DATA_DIR, "analysis_log.json")


def ensure_dir():
    os.makedirs(DATA_DIR, exist_ok=True)


def load_csv(filepath: str) -> pd.DataFrame:
    if not os.path.exists(filepath):
        return pd.DataFrame()
    return pd.read_csv(filepath, parse_dates=["date"])


def save_csv(df: pd.DataFrame, filepath: str):
    ensure_dir()
    df.to_csv(filepath, index=False)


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


def load_positions() -> list[Position]:
    df = load_csv(POSITIONS_CSV)
    if df.empty:
        return []
    return [Position(**row.to_dict()) for _, row in df.iterrows()]


def save_positions(positions: list[Position]):
    if not positions:
        save_csv(pd.DataFrame(), POSITIONS_CSV)
        return
    records = []
    for p in positions:
        d = asdict(p)
        # handle Optional fields serialization
        records.append(d)
    save_csv(pd.DataFrame(records), POSITIONS_CSV)


def load_trades() -> pd.DataFrame:
    return load_csv(TRADES_CSV)


def load_portfolio_history() -> pd.DataFrame:
    return load_csv(PORTFOLIO_CSV)


# ─── Market scanner (Agent 1) ──────────────────────────────────────────

ASSET_CLASSES = {
    "Stocks": [
        ("AAPL", "Apple Inc."), ("MSFT", "Microsoft"), ("GOOGL", "Alphabet"),
        ("AMZN", "Amazon"), ("TSLA", "Tesla"), ("NVDA", "NVIDIA"),
        ("META", "Meta Platforms"), ("JPM", "JPMorgan"), ("V", "Visa"),
        ("WMT", "Walmart"), ("DIS", "Disney"), ("NFLX", "Netflix"),
        ("BA", "Boeing"), ("AMD", "AMD"), ("INTC", "Intel"),
    ],
    "Crypto": [
        ("BTC-USD", "Bitcoin"), ("ETH-USD", "Ethereum"),
        ("SOL-USD", "Solana"), ("XRP-USD", "Ripple"), ("ADA-USD", "Cardano"),
        ("DOGE-USD", "Dogecoin"), ("AVAX-USD", "Avalanche"), ("DOT-USD", "Polkadot"),
    ],
    "Commodities": [
        ("GC=F", "Gold"), ("SI=F", "Silver"), ("CL=F", "Crude Oil"),
        ("HG=F", "Copper"), ("PL=F", "Platinum"),
    ],
    "ETFs": [
        ("SPY", "S&P 500"), ("QQQ", "Nasdaq 100"), ("IWM", "Russell 2000"),
        ("DIA", "Dow Jones"), ("GLD", "Gold ETF"), ("TLT", "Bond ETF"),
        ("XLF", "Financials"), ("XLK", "Tech"), ("XLE", "Energy"),
    ],
}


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


def analyst_agent(symbol: str, asset_class: str) -> dict:
    """Main analyst agent: pulls data, computes indicators, detects patterns."""
    ticker = fetch_ticker(symbol)
    if not ticker:
        return {"symbol": symbol, "error": f"Could not load {symbol}"}

    try:
        hist = ticker.history(period="3mo", interval="1d")
    except Exception:
        return {"symbol": symbol, "error": f"History fetch failed for {symbol}"}

    if hist.empty:
        return {"symbol": symbol, "error": "Empty history data"}

    indicators = compute_indicators(hist)
    patterns = detect_patterns(indicators)

    price = indicators["Close"].iloc[-1]
    prev_price = indicators["Close"].iloc[-2] if len(indicators) > 1 else price
    daily_change = ((price - prev_price) / prev_price) * 100 if price != prev_price else 0
    rsi = indicators["RSI"].iloc[-1] if "RSI" in indicators.columns else None
    macd = indicators["MACD"].iloc[-1] if "MACD" in indicators.columns else None
    atr = indicators["ATR"].iloc[-1] if "ATR" in indicators.columns else None

    # Aggregate signals
    bullish_count = sum(1 for p in patterns if p["signal"] in ("Bullish", "Oversold bounce potential"))
    bearish_count = sum(1 for p in patterns if p["signal"] in ("Bearish", "Overbought pullback potential"))
    neutral_count = sum(1 for p in patterns if p["signal"] not in ("Bullish", "Bearish"))

    overall_trend = sentiment_from_trend(hist)

    # Score: -1 to 1
    raw_score = (bullish_count - bearish_count) / max(len(patterns), 1)
    score = max(-1.0, min(1.0, raw_score))

    # Suggested action
    if score >= 0.5:
        suggested_action = "STRONG BUY"
    elif score > 0.1:
        suggested_action = "BUY"
    elif score < -0.5:
        suggested_action = "STRONG SELL"
    elif score < -0.1:
        suggested_action = "SELL"
    else:
        suggested_action = "HOLD"

    return {
        "symbol": symbol,
        "name": ticker.info.get("shortName", ticker.info.get("longName", symbol)),
        "asset_class": asset_class,
        "price": round(price, 4),
        "daily_change_pct": round(daily_change, 2),
        "rsi": round(rsi, 1) if pd.notna(rsi) else None,
        "macd": round(macd, 4) if pd.notna(macd) else None,
        "atr": round(atr, 4) if pd.notna(atr) else None,
        "trend": overall_trend,
        "patterns_detected": patterns,
        "bullish_count": bullish_count,
        "bearish_count": bearish_count,
        "neutral_count": neutral_count,
        "total_signals": len(patterns),
        "score": round(score, 2),
        "suggested_action": suggested_action,
        "history": hist,
    }


# ─── Risk Manager Agent (Agent 3) ──────────────────────────────────────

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
    if action == "BUY":
        if atr_val and atr_val > 0:
            recommended_sl = entry_price - (2 * atr_val)
            recommended_tp = entry_price + (3 * atr_val)  # 1.5R reward
            stop_pct = abs(recommended_sl - entry_price) / entry_price * 100
        else:
            recommended_sl = entry_price * 0.97
            recommended_tp = entry_price * 1.045
            stop_pct = 3.0

        if recommended_sl > entry_price:
            issues.append("Stop loss must be below entry for LONG")
        if stop_pct < 1:
            issues.append(f"Stop loss too tight ({stop_pct:.1f}%) — use at least 2-5%")
        if stop_pct > 10:
            issues.append(f"Stop loss too wide ({stop_pct:.1f}%) — tighten for better risk management")

        recommendations["stop_loss"] = round(recommended_sl, 4)
        recommendations["take_profit"] = round(recommended_tp, 4)
        recommendations["risk_reward_ratio"] = round((recommended_tp - entry_price) / max(abs(recommended_sl - entry_price), 0.001), 2)

    elif action == "SELL":
        if atr_val and atr_val > 0:
            recommended_sl = entry_price + (2 * atr_val)
            recommended_tp = entry_price - (3 * atr_val)
            stop_pct = abs(recommended_sl - entry_price) / entry_price * 100
        else:
            recommended_sl = entry_price * 1.03
            recommended_tp = entry_price * 0.955
            stop_pct = 3.0

        if recommended_sl < entry_price:
            issues.append("Stop loss must be above entry for SHORT")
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

    # Moving averages
    cols = [col for col in hist.columns if col.startswith("MA")]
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

def main():
    st.set_page_config(page_title="Paper Trader — Agent Factory", page_icon="📈", layout="wide")

    if "capital" not in st.session_state:
        st.session_state.capital = 10000.0  # $10k fictional starting capital
    if "positions" not in st.session_state:
        st.session_state.positions = load_positions()
    if "scan_results" not in st.session_state:
        st.session_state.scan_results = []
    if "selected_symbol" not in st.session_state:
        st.session_state.selected_symbol = None
    if "current_analysis" not in st.session_state:
        st.session_state.current_analysis = None

    st.title("🏭 Paper Trader — Agent Factory")
    st.caption(
        "**Fictional paper trading** • Multi-agent system: Scanner → Analysts → Risk Manager → Trader • "
        "Monitor performance daily & monthly"
    )

    # ─── Sidebar: capital & settings ────────────────────────────────
    with st.sidebar:
        st.header("⚙️ Settings")
        old_val = float(st.session_state.get("capital", 10000.0))
        new_capital = st.number_input("Fictional Capital ($)", min_value=100.0, value=old_val, step=100.0)
        st.session_state.capital = new_capital

        st.divider()
        st.subheader("📊 Portfolio")
        perf = update_portfolio_metrics(st.session_state.positions)
        st.metric("Total P&L", f"${perf['total_pnl']:,.2f}")
        st.metric("Open Positions", perf["num_positions"])
        st.metric("Win Rate", f"{perf['win_rate_pct']:.1f}%")

        st.divider()
        st.subheader("🏗️ Agents")
        st.write("✅ **MarketScanner** — Scans across asset classes")
        st.write("✅ **TechnicalAnalyst** — Charts, patterns, RSI, MACD")
        st.write("✅ **Fundamental Analyst** — Trend & sentiment check")
        st.write("✅ **RiskManager** — Validates every trade proposal")
        st.write("✅ **TraderAgent** — Executes paper trades")
        st.write("✅ **PortfolioManager** — Tracks daily/monthly metrics")

    # ─── Tabs ──────────────────────────────────────────────────────
    tab1, tab2, tab3, tab4 = st.tabs([
        "🔍 Scanner", "📊 Analysis & Trade", "📈 Performance", "📋 History"
    ])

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

        col_a, col_b = st.columns([1, 3])
        with col_a:
            if st.button("🚀 Scan Selected", type="primary"):
                targets = selected_symbols or [s[0] for s in ASSET_CLASSES[selected_class]]
                results = []
                for sym in targets:
                    with st.spinner(f"Analyst scanning {sym}..."):
                        analysis = analyst_agent(sym, selected_class)
                        results.append(analysis)
                st.session_state.scan_results = results
                st.rerun()

            if st.button("📡 Scan All Asset Classes"):
                all_syms = [(s[0], cls) for cls, syms in ASSET_CLASSES.items() for s in syms]
                results = []
                for sym, cls in all_syms:
                    analysis = analyst_agent(sym, cls)
                    results.append(analysis)
                st.session_state.scan_results = results
                st.success(f"Scanned {len(results)} assets across all classes!")
                st.rerun()

        if st.session_state.scan_results:
            # Score table
            rows = []
            for r in st.session_state.scan_results:
                if r.get("error"):
                    continue
                rows.append({
                    "Symbol": r["symbol"],
                    "Name": r.get("name", ""),
                    "Price": f"${r['price']:.2f}",
                    "Change": f"{r['daily_change_pct']:+.2f}%",
                    "RSI": f"{r['rsi']}" if r.get('rsi') else "—",
                    "Trend": r["trend"],
                    "Score": f"{r['score']:.2f}",
                    "Action": r["suggested_action"],
                    "Class": r["asset_class"],
                })

            df_scan = pd.DataFrame(rows)
            st.dataframe(df_scan, use_container_width=True, hide_index=True)

            # Click to analyze
            sel = st.selectbox("Select symbol for detailed analysis", [r["symbol"] for r in st.session_state.scan_results if not r.get("error")])
            if sel:
                st.session_state.selected_symbol = sel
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
                with m1: st.metric("Price", f"${analysis['price']:,.4f}")
                with m2: st.metric("Daily Change", f"{analysis['daily_change_pct']:+.2f}%")
                with m3: st.metric("RSI", f"{analysis['rsi']}") if analysis.get('rsi') else st.metric("RSI", "—")
                with m4: st.metric("Score", f"{analysis['score']:.2f}")
                with m5: st.metric("Suggested Action", analysis["suggested_action"])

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
                        if not st.session_state.get("last_risk"):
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

    # ═══ TAB 3: PERFORMANCE ══════════════════════════════════════
    with tab3:
        st.header("📈 Performance Dashboard")

        perf = update_portfolio_metrics(st.session_state.positions)

        m1, m2, m3, m4, m5, m6 = st.columns(6)
        with m1: st.metric("Capital", f"${st.session_state.capital:,.0f}")
        with m2: st.metric("Total P&L", f"${perf['total_pnl']:,.2f}", delta=perf["total_pnl"])
        with m3: st.metric("Positions", perf["num_positions"])
        with m4: st.metric("Win Rate", f"{perf['win_rate_pct']:.1f}%")
        with m5: st.metric("Avg Win", f"${perf['avg_win_usd']:,.2f}")
        with m6: st.metric("Max DD", f"-${perf['max_drawdown_usd']:,.2f}")

        # Open positions table
        if st.session_state.positions:
            st.subheader("Open Positions")
            pos_rows = []
            for i, p in enumerate(st.session_state.positions):
                color = "green" if p.pnl >= 0 else "red"
                delta_val = p.pnl
                st.metric(
                    f"{p.symbol} ({p.side})",
                    f"${p.current_price:.4f}",
                    delta=f"${p.pnl:+,.2f} ({p.pnl_pct:+.1f}%)" if p.pnl != 0 else "Entry",
                    delta_color="normal"
                )

                # Show SL/TP
                sl_info = []
                if p.stop_loss:
                    sl_info.append(f"SL: ${p.stop_loss:.2f}")
                if p.take_profit:
                    sl_info.append(f"TP: ${p.take_profit:.2f}")
                if sl_info:
                    st.caption(" | ".join(sl_info))

            # Open positions table
            pos_df = pd.DataFrame([
                {
                    "Symbol": p.symbol, "Side": p.side, "Entry": f"${p.entry_price:.4f}",
                    "Current": f"${p.current_price:.4f}", "P&L ($)": f"${p.pnl:+,.2f}",
                    "P&L (%)": f"{p.pnl_pct:+.1f}%", "SL": f"${p.stop_loss:.2f}" if p.stop_loss else "—",
                    "TP": f"${p.take_profit:.2f}" if p.take_profit else "—",
                }
                for p in st.session_state.positions
            ])
            st.dataframe(pos_df, use_container_width=True, hide_index=True)

            # Performance chart
            eq_df = compute_performance_history(st.session_state.positions, load_trades())
            if not eq_df.empty:
                st.subheader("Equity Curve")
                fig_eq = go.Figure()
                fig_eq.add_trace(go.Scatter(x=eq_df["date"], y=eq_df["equity_usd"], mode="lines+markers",
                                            name="Equity", line=dict(color="#4CAF50", width=2)))
                if not eq_df["cumulative_pnl_usd"].empty:
                    fig_eq.add_hline(y=st.session_state.capital, line_dash="dash", line_color="gray", opacity=0.5)
                fig_eq.update_layout(template="plotly_dark", height=400, xaxis_title="Date", yaxis_title="Equity ($)")
                st.plotly_chart(fig_eq, use_container_width=True)

            # Monthly summary
            if not eq_df.empty:
                eq_df["year_month"] = pd.to_datetime(eq_df["date"]).dt.to_period("M")
                monthly = eq_df.groupby("year_month").agg(
                    start_pnl=("cumulative_pnl_usd", "first"),
                    end_pnl=("cumulative_pnl_usd", "last"),
                    peak_equity=("equity_usd", "max"),
                ).reset_index()
                monthly["monthly_return"] = monthly["end_pnl"] - monthly["start_pnl"]

                st.subheader("Monthly Performance")
                if not monthly.empty:
                    mo_df = pd.DataFrame(monthly).rename(columns={
                        "year_month": "Month", "monthly_return": "Return ($)",
                        "peak_equity": "Peak Equity ($)"
                    })
                    st.dataframe(mo_df, use_container_width=True, hide_index=True)

        else:
            st.info("No open positions yet. Execute trades from the **Analysis & Trade** tab.")

    # ═══ TAB 4: TRADE HISTORY ═════════════════════════════════════
    with tab4:
        st.header("📋 Trade History")

        trades_df = load_trades()
        if trades_df.empty and not st.session_state.positions:
            st.info("No trades yet. Start scanning from the Scanner tab.")
        else:
            all_trades = []

            for p in st.session_state.positions:
                all_trades.append({
                    "Symbol": p.symbol,
                    "Side": p.side,
                    "Date Entered": p.date_entered,
                    "Entry Price": f"${p.entry_price:.4f}",
                    "Current Price": f"${p.current_price:.4f}",
                    "P&L ($)": f"${p.pnl:+,.2f}",
                    "P&L (%)": f"{p.pnl_pct:+.1f}%",
                    "Status": "OPEN",
                })

            for _, row in trades_df.iterrows():
                all_trades.append({
                    "Symbol": row.get("symbol", ""),
                    "Side": row.get("side", ""),
                    "Date Entered": str(row.get("date_entered", row.get("date", ""))),
                    "Entry Price": f"${row.get('entry_price', 0):.4f}",
                    "Current Price": f"${row.get('current_price', 0):.4f}",
                    "P&L ($)": f"${row.get('pnl_usd', 0):,.2f}",
                    "P&L (%)": f"{row.get('pnl_pct', 0):+.1f}%",
                    "Status": "CLOSED",
                })

            if all_trades:
                hist_df = pd.DataFrame(all_trades)
                st.dataframe(hist_df, use_container_width=True, hide_index=True)

        # Clear button
        st.divider()
        if st.button("🗑️ Clear All Data"):
            st.session_state.positions = []
            save_positions([])
            save_csv(pd.DataFrame(), TRADES_CSV)
            save_csv(pd.DataFrame(), PORTFOLIO_CSV)
            save_csv(pd.DataFrame(), POSITIONS_CSV)
            st.success("All data cleared!")
            st.rerun()


if __name__ == "__main__":
    main()
