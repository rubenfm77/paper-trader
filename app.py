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
CLOSED_CSV = os.path.join(DATA_DIR, "closed_trades.csv")
EQUITY_CSV = os.path.join(DATA_DIR, "equity_history.csv")
AUTO_STATE_JSON = os.path.join(DATA_DIR, "auto_state.json")

DEFAULT_AUTO_SETTINGS = {
    "enabled": True,
    "scope": "All asset classes",
    "scan_limit": 60,
    "min_score": 0.35,
    "risk_per_trade_pct": 1.0,
    "max_positions": 5,
    "max_position_pct": 20.0,
    "allow_shorts": True,
    "interval_min": 60,
    "last_run": None,
    "last_report": None,
}


def load_auto_state() -> dict:
    state = dict(DEFAULT_AUTO_SETTINGS)
    try:
        if os.path.exists(AUTO_STATE_JSON):
            with open(AUTO_STATE_JSON, "r", encoding="utf-8") as f:
                saved = json.load(f)
            if isinstance(saved, dict):
                state.update(saved)
    except Exception:
        pass
    return state


def save_auto_state(state: dict):
    ensure_dir()
    try:
        with open(AUTO_STATE_JSON, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2, default=str)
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


def load_equity_history() -> pd.DataFrame:
    df = load_csv(EQUITY_CSV)
    if df.empty:
        return pd.DataFrame(columns=[
            "timestamp", "date", "cash", "equity", "realized_pnl",
            "unrealized_pnl", "num_positions",
        ])
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    return df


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

ASSET_CLASSES = {
    "Stocks": _US_STOCKS,
    "Crypto": _CRYPTO,
    "Commodities": _COMMODITIES,
    "ETFs": _ETFS,
}

ALL_SYMBOLS = [(sym, cls) for cls, syms in ASSET_CLASSES.items() for sym, _name in syms]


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


def analyze_history(hist: pd.DataFrame, symbol: str, asset_class: str, name: Optional[str] = None) -> Optional[dict]:
    """Run full technical analysis over a price history DataFrame."""
    try:
        if hist is None or hist.empty:
            return None
        hist = hist.copy()
        if isinstance(hist.columns, pd.MultiIndex):
            hist.columns = hist.columns.get_level_values(-1)
        hist = hist.dropna(subset=["Close"])
        if len(hist) < 30:
            return None
        for col in ("Open", "High", "Low", "Close"):
            if col not in hist.columns:
                return None
        if "Volume" not in hist.columns:
            hist["Volume"] = 0

        indicators = compute_indicators(hist)
        patterns = detect_patterns(indicators)

        price = float(indicators["Close"].iloc[-1])
        prev_price = float(indicators["Close"].iloc[-2]) if len(indicators) > 1 else price
        daily_change = ((price - prev_price) / prev_price) * 100 if prev_price else 0.0
        rsi = indicators["RSI"].iloc[-1] if "RSI" in indicators.columns else None
        macd = indicators["MACD"].iloc[-1] if "MACD" in indicators.columns else None
        atr = indicators["ATR"].iloc[-1] if "ATR" in indicators.columns else None

        bull_signals = ("Bullish", "Oversold bounce potential")
        bear_signals = ("Bearish", "Overbought pullback potential")
        bullish_count = sum(1 for p in patterns if p["signal"] in bull_signals)
        bearish_count = sum(1 for p in patterns if p["signal"] in bear_signals)
        neutral_count = sum(1 for p in patterns if p["signal"] not in bull_signals + bear_signals)

        overall_trend = sentiment_from_trend(hist)

        bull_strength = sum(float(p.get("strength", 0.5)) for p in patterns if p["signal"] in bull_signals)
        bear_strength = sum(float(p.get("strength", 0.5)) for p in patterns if p["signal"] in bear_signals)
        denom = max(bull_strength + bear_strength, 0.5)
        raw_score = (bull_strength - bear_strength) / denom
        score = max(-1.0, min(1.0, raw_score))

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
            "score": round(score, 2),
            "suggested_action": suggested_action,
            "history": indicators,
        }
    except Exception:
        return None


def analyst_agent(symbol: str, asset_class: str, name: Optional[str] = None) -> dict:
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

    if not name:
        try:
            info = ticker.info or {}
            name = info.get("shortName") or info.get("longName") or symbol
        except Exception:
            name = symbol

    res = analyze_history(hist, symbol, asset_class, name=name)
    if res is None:
        return {"symbol": symbol, "error": "Not enough history data"}
    return res


def batch_scan(symbols_with_class: list[tuple[str, str]], chunk_size: int = 40, progress_cb=None) -> list[dict]:
    """Fast batch scanner: download chunks of tickers at once via yfinance."""
    # map symbol -> friendly name from our universe
    name_map = {}
    for cls, syms in ASSET_CLASSES.items():
        for sym, nm in syms:
            name_map.setdefault(sym, nm)

    results = []
    total = len(symbols_with_class)
    for start in range(0, total, chunk_size):
        chunk = symbols_with_class[start:start + chunk_size]
        syms = [s for s, _ in chunk]
        data = None
        try:
            data = yf.download(
                tickers=syms, period="3mo", interval="1d",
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

            if hist is not None and not hist.empty:
                res = analyze_history(hist, sym, cls, name=name_map.get(sym, sym))
                if res is not None:
                    results.append(res)
            else:
                # fallback to single ticker fetch
                single = analyst_agent(sym, cls, name=name_map.get(sym))
                if not single.get("error"):
                    results.append(single)

        if progress_cb:
            try:
                progress_cb(min(start + chunk_size, total), total)
            except Exception:
                pass
    return results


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


def auto_cycle(settings: dict, capital: float, progress_cb=None) -> dict:
    """One full autonomous cycle: scan -> analyze -> validate -> trade -> manage exits."""
    now = datetime.now()
    settings = dict(settings)
    capital = float(capital)

    # 1) Choose scan universe
    scope = settings.get("scope", "All asset classes")
    if scope == "All asset classes":
        targets = list(ALL_SYMBOLS)
    else:
        targets = [(sym, scope) for sym, _n in ASSET_CLASSES.get(scope, [])]
    try:
        limit = int(settings.get("scan_limit", 60))
    except Exception:
        limit = 60
    if limit > 0:
        targets = targets[:limit]

    # 2) Scan markets (Scanner + Technical Analyst agents)
    scan_results = batch_scan(targets, chunk_size=40, progress_cb=progress_cb)
    price_map = {r["symbol"]: r["price"] for r in scan_results if not r.get("error") and r.get("price")}
    analysis_map = {r["symbol"]: r for r in scan_results if not r.get("error")}

    positions = load_positions()
    closed_df = load_closed_trades()

    # 3) Refresh prices for open positions not covered by the scan
    missing = [p.symbol for p in positions if p.symbol not in price_map]
    if missing:
        price_map.update(fetch_latest_prices(missing))

    # 4) Trader / Risk: manage open positions (stop-loss, take-profit)
    positions, closed_records, logs = manage_open_positions(positions, price_map)
    if closed_records:
        closed_df = pd.concat([closed_df, pd.DataFrame(closed_records)], ignore_index=True)
        save_csv(closed_df, CLOSED_CSV)

    # 5) Analyst: pick new opportunities
    eq = compute_equity(positions, capital, closed_df)
    equity = eq["equity"]
    cash = eq["cash"]
    open_symbols = {p.symbol for p in positions}
    try:
        min_score = abs(float(settings.get("min_score", 0.35)))
    except Exception:
        min_score = 0.35
    allow_shorts = bool(settings.get("allow_shorts", True))
    try:
        max_positions = int(settings.get("max_positions", 5))
    except Exception:
        max_positions = 5
    risk_pct = float(settings.get("risk_per_trade_pct", 1.0))
    max_pos_pct = float(settings.get("max_position_pct", 20.0))

    candidates = []
    for r in scan_results:
        if r.get("error") or r["symbol"] in open_symbols:
            continue
        score = float(r.get("score", 0) or 0)
        action = r.get("suggested_action", "HOLD")
        if score >= min_score and action in ("BUY", "STRONG BUY"):
            candidates.append(("BUY", score, r))
        elif allow_shorts and score <= -min_score and action in ("SELL", "STRONG SELL"):
            candidates.append(("SELL", score, r))
    candidates.sort(key=lambda c: abs(c[1]), reverse=True)

    opened, skipped = [], []
    for action, score, r in candidates:
        if len(positions) >= max_positions:
            break
        sym = r["symbol"]
        if any(p.symbol == sym for p in positions):
            continue
        entry = float(r["price"])
        if entry <= 0:
            continue
        proposal = {
            "symbol": sym,
            "action": action,
            "entry_price": entry,
            "price": entry,
            "score": score,
            "atr": r.get("atr") or 0,
        }
        risk_info = risk_manager(proposal)
        if not risk_info.get("approved"):
            skipped.append(f"{sym}: risk manager rejected ({'; '.join(risk_info.get('issues', []))})")
            continue
        recs = risk_info.get("recommendations", {})
        sl = recs.get("stop_loss")
        tp = recs.get("take_profit")
        if not sl or not tp:
            skipped.append(f"{sym}: no stop/target")
            continue
        rr = recs.get("risk_reward_ratio", 0)
        try:
            if float(rr) < 1.2:
                skipped.append(f"{sym}: risk/reward {rr}R too low")
                continue
        except Exception:
            pass

        qty, cost = compute_position_size(equity, cash, entry, float(sl), risk_pct, max_pos_pct)
        if qty <= 0 or cost < 10:
            skipped.append(f"{sym}: position size too small / no cash")
            continue

        side = "LONG" if action == "BUY" else "SHORT"
        patterns = r.get("patterns_detected") or []
        setup = ", ".join(pt.get("pattern", "") for pt in patterns[:2]) if patterns else "Multi-signal"
        new_pos = Position(
            symbol=sym,
            side=side,
            entry_price=round(entry, 6),
            quantity=round(qty, 8),
            stop_loss=float(sl),
            take_profit=float(tp),
            current_price=entry,
            date_entered=now.strftime("%Y-%m-%d %H:%M"),
            entry_reason=f"{r.get('asset_class', 'N/A')} | Score: {score:.2f} | {setup}",
        )
        positions.append(new_pos)
        cash -= cost
        equity = capital + eq["realized"] + sum(p.pnl for p in positions)
        opened.append({
            "symbol": sym, "side": side, "entry": entry, "quantity": qty,
            "cost_usd": round(cost, 2), "stop_loss": float(sl), "take_profit": float(tp),
            "score": score, "rr": rr, "setup": setup, "asset_class": r.get("asset_class", ""),
        })
        logs.append(
            f"🟢 OPENED {side} {sym} @ ${entry:,.4f} | size ${cost:,.2f} | "
            f"SL ${float(sl):,.4f} | TP ${float(tp):,.4f} | score {score:+.2f}"
        )

    # 6) Persist
    save_positions(positions)
    eq = compute_equity(positions, capital, closed_df)
    eq_rows = load_equity_history()
    snapshot = {
        "timestamp": now.strftime("%Y-%m-%d %H:%M:%S"),
        "date": now.strftime("%Y-%m-%d"),
        "cash": eq["cash"],
        "equity": eq["equity"],
        "realized_pnl": eq["realized"],
        "unrealized_pnl": eq["unrealized"],
        "num_positions": len(positions),
    }
    eq_rows = pd.concat([eq_rows, pd.DataFrame([snapshot])], ignore_index=True)
    save_csv(eq_rows, EQUITY_CSV)

    report = {
        "run_at": now.strftime("%Y-%m-%d %H:%M:%S"),
        "scanned": len(scan_results),
        "universe": len(targets),
        "opened": opened,
        "closed": closed_records,
        "skipped": skipped[:25],
        "logs": logs,
        "equity": eq,
        "positions": len(positions),
    }
    return report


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
    if "auto_state" not in st.session_state:
        st.session_state.auto_state = load_auto_state()
    if "autopilot" not in st.session_state:
        st.session_state.autopilot = True

    st.title("🏭 Paper Trader — Agent Factory")
    st.caption(
        "**Fictional paper trading** • Autonomous multi-agent desk: Scanner → Analyst → Risk Manager → Trader → Portfolio Manager • "
        "Monitor performance daily & monthly"
    )

    # ─── Sidebar: capital & settings ────────────────────────────────
    with st.sidebar:
        st.header("⚙️ Settings")
        old_val = float(st.session_state.capital) if "capital" in st.session_state else 10000.0
        new_capital = st.number_input("Fictional Capital ($)", min_value=100.0, value=old_val, step=100.0)
        st.session_state.capital = new_capital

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
    tab_auto, tab1, tab2, tab3, tab4 = st.tabs([
        "🤖 Auto-Pilot", "🔍 Scanner", "📊 Analysis & Trade", "📈 Performance", "📋 History"
    ])

    # ═══ TAB 0: AUTO-PILOT ═════════════════════════════════════════
    with tab_auto:
        st.header("🤖 Auto-Pilot — Autonomous Agent Desk")
        st.markdown(
            "The agents do the work themselves: **Scanner** finds setups → **Analyst** scores charts & patterns → "
            "**Risk Manager** validates SL/TP & position size → **Trader** opens paper trades → "
            "**Portfolio Manager** auto-closes on stop-loss / take-profit and logs every result. "
            "All money and trades are **fictional**."
        )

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
                                      float(auto_state.get("min_score", 0.35)), 0.05)
            with c2:
                risk_pct = st.number_input("Risk per trade (% of equity)", min_value=0.1, max_value=10.0,
                                           value=float(auto_state.get("risk_per_trade_pct", 1.0)), step=0.1)
                max_positions = st.number_input("Max open positions", min_value=1, max_value=25,
                                                value=int(auto_state.get("max_positions", 5)), step=1)
                max_pos_pct = st.number_input("Max % equity per position", min_value=1.0, max_value=100.0,
                                              value=float(auto_state.get("max_position_pct", 20.0)), step=1.0)
            with c3:
                allow_shorts = st.checkbox("Allow short selling (SELL signals)",
                                           value=bool(auto_state.get("allow_shorts", True)))
                enabled = st.checkbox("Auto-run when due", value=bool(auto_state.get("enabled", True)))
                interval_opts = [15, 30, 60, 120, 240, 720, 1440]
                cur_int = int(auto_state.get("interval_min", 60))
                cur_int = min(interval_opts, key=lambda x: abs(x - cur_int))
                interval_min = st.selectbox("Auto-run interval", interval_opts,
                                            index=interval_opts.index(cur_int),
                                            format_func=lambda m: f"{m} min" if m < 1440 else "24 h")

        new_settings = dict(auto_state)
        new_settings.update({
            "scope": scope, "scan_limit": int(scan_limit), "min_score": float(min_score),
            "risk_per_trade_pct": float(risk_pct), "max_positions": int(max_positions),
            "max_position_pct": float(max_pos_pct), "allow_shorts": bool(allow_shorts),
            "enabled": bool(enabled), "interval_min": int(interval_min),
        })
        st.session_state.auto_state = new_settings
        settings_changed = {k: new_settings.get(k) for k in DEFAULT_AUTO_SETTINGS if k not in ("last_run", "last_report")} != \
                           {k: auto_state.get(k) for k in DEFAULT_AUTO_SETTINGS if k not in ("last_run", "last_report")}
        if settings_changed:
            save_auto_state(new_settings)

        # Is a run due?
        last_run = new_settings.get("last_run")
        due = False
        if new_settings.get("enabled"):
            if not last_run:
                due = True
            else:
                try:
                    last_dt = datetime.fromisoformat(str(last_run))
                    due = (datetime.now() - last_dt) >= timedelta(minutes=int(new_settings["interval_min"]))
                except Exception:
                    due = True

        b1, b2 = st.columns([1, 2])
        with b1:
            run_now = st.button("▶️ Run Agent Cycle Now", type="primary")
        with b2:
            if last_run:
                if new_settings.get("enabled"):
                    try:
                        mins_left = max(0, int(new_settings["interval_min"] -
                                               (datetime.now() - datetime.fromisoformat(str(last_run))).total_seconds() / 60))
                        st.caption(f"Last cycle: **{last_run}** · next auto-run in ~{mins_left} min")
                    except Exception:
                        st.caption(f"Last cycle: **{last_run}**")
                else:
                    st.caption(f"Last cycle: **{last_run}** · auto-run off")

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
            st.subheader(f"📋 Last Cycle Report — {rep.get('run_at', '')}")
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

        # ── Live open positions managed by the desk ──
        if st.session_state.positions:
            st.divider()
            st.subheader("📌 Positions under management")
            live_df = pd.DataFrame([
                {
                    "Symbol": p.symbol, "Side": p.side, "Entry": f"${p.entry_price:,.4f}",
                    "Now": f"${p.current_price:,.4f}", "P&L ($)": f"${p.pnl:+,.2f}",
                    "P&L (%)": f"{p.pnl_pct:+.2f}%",
                    "Stop Loss": f"${p.stop_loss:,.4f}" if p.stop_loss else "—",
                    "Take Profit": f"${p.take_profit:,.4f}" if p.take_profit else "—",
                    "Entered": p.date_entered,
                }
                for p in st.session_state.positions
            ])
            st.dataframe(live_df, use_container_width=True, hide_index=True)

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

        st.caption(f"Universe size: **{len(ALL_SYMBOLS)} symbols** — "
                   f"Stocks {len(ASSET_CLASSES['Stocks'])} · Crypto {len(ASSET_CLASSES['Crypto'])} · "
                   f"Commodities {len(ASSET_CLASSES['Commodities'])} · ETFs {len(ASSET_CLASSES['ETFs'])}")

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
                options=[25, 50, 100, 200, 400, 1000],
                value=100,
            )

        if st.button("🚀 Run Market Scan", type="primary"):
            if selected_symbols:
                targets = [(s, selected_class) for s in selected_symbols]
            elif custom_txt.strip():
                extras = [x.strip().upper() for x in re.split(r"[,\s;]+", custom_txt) if x.strip()]
                targets = [(s, "Custom") for s in extras]
            elif scan_mode == "All asset classes":
                targets = ALL_SYMBOLS
            else:
                targets = [(s[0], selected_class) for s in ASSET_CLASSES[selected_class]]

            # add custom tickers even if selections exist
            if custom_txt.strip() and selected_symbols:
                extras = [x.strip().upper() for x in re.split(r"[,\s;]+", custom_txt) if x.strip()]
                seen = {t[0] for t in targets}
                targets += [(s, "Custom") for s in extras if s not in seen]

            targets = targets[:int(limit)] if limit < len(targets) else targets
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
                        if "last_risk" not in st.session_state:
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
            eh["timestamp"] = pd.to_datetime(eh["timestamp"], errors="coerce")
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
                if st.button("Close position now"):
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

        # Clear button
        st.divider()
        if st.button("🗑️ Clear All Data"):
            st.session_state.positions = []
            save_positions([])
            save_csv(pd.DataFrame(), TRADES_CSV)
            save_csv(pd.DataFrame(), PORTFOLIO_CSV)
            save_csv(pd.DataFrame(), POSITIONS_CSV)
            save_csv(pd.DataFrame(), CLOSED_CSV)
            save_csv(pd.DataFrame(), EQUITY_CSV)
            if os.path.exists(AUTO_STATE_JSON):
                try:
                    os.remove(AUTO_STATE_JSON)
                except Exception:
                    pass
            for _k in ("auto_state", "last_risk", "last_risk_input"):
                if _k in st.session_state:
                    del st.session_state[_k]
            st.success("All data cleared!")
            st.rerun()


if __name__ == "__main__":
    main()
