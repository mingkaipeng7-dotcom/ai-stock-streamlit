import pandas as pd
import streamlit as st
import yfinance as yf


def _safe_pct(val):
    if val is None or pd.isna(val):
        return None
    val = float(val)
    return round(val * 100, 2) if abs(val) <= 2.5 else round(val, 2)


@st.cache_data(ttl=3600, show_spinner=False)
def get_fundamentals(stock: str) -> dict:
    ticker = stock.strip().upper()
    info = {}
    try:
        info = yf.Ticker(ticker).info or {}
    except Exception:
        info = {}

    pe = info.get("trailingPE")
    fwd_pe = info.get("forwardPE")
    pb = info.get("priceToBook")
    roe = _safe_pct(info.get("returnOnEquity"))
    op_margin = _safe_pct(info.get("operatingMargins"))
    rev_growth = _safe_pct(info.get("revenueGrowth"))
    debt_eq = info.get("debtToEquity")
    mcap = info.get("marketCap")

    flags = []
    score = 0
    checks = 0

    if roe is not None:
        checks += 1
        if roe >= 12:
            score += 1
        else:
            flags.append("ROE<12%")

    if rev_growth is not None:
        checks += 1
        if rev_growth >= 5:
            score += 1
        else:
            flags.append("營收成長偏弱")

    if pe is not None and 0 < pe <= 35:
        checks += 1
        score += 1
    elif pe is not None and pe > 35:
        checks += 1
        flags.append("本益比偏高")

    if debt_eq is not None:
        checks += 1
        # yfinance debtToEquity 多為百分比表示（如 80 代表 0.8x）
        if float(debt_eq) <= 150:
            score += 1
        else:
            flags.append("負債比偏高")

    status = "體質穩健" if checks >= 2 and score >= checks * 0.6 else ("資料不足" if checks == 0 else "留意觀察")

    return {
        "股票": ticker,
        "公司名稱": info.get("shortName") or info.get("longName") or ticker,
        "產業": info.get("sector") or "-",
        "市值(億)": round(float(mcap) / 1e8, 1) if mcap else None,
        "本益比PE": round(float(pe), 2) if pe else None,
        "預估PE": round(float(fwd_pe), 2) if fwd_pe else None,
        "股價淨值比PB": round(float(pb), 2) if pb else None,
        "ROE%": roe,
        "營益率%": op_margin,
        "營收年增%": rev_growth,
        "負債權益比": round(float(debt_eq), 1) if debt_eq is not None else None,
        "基本面燈號": status,
        "提醒": "、".join(flags) if flags else "無明顯警訊",
    }


def screen_fundamentals(stocks: list[str], min_roe: float = 0.0, max_pe: float = 80.0) -> pd.DataFrame:
    rows = [get_fundamentals(s) for s in stocks]
    df = pd.DataFrame(rows)
    if df.empty:
        return df

    mask = pd.Series(True, index=df.index)
    if "ROE%" in df.columns:
        roe_ok = df["ROE%"].isna() | (df["ROE%"] >= min_roe)
        mask &= roe_ok
    if "本益比PE" in df.columns:
        pe_ok = df["本益比PE"].isna() | ((df["本益比PE"] > 0) & (df["本益比PE"] <= max_pe))
        mask &= pe_ok
    return df[mask].reset_index(drop=True)