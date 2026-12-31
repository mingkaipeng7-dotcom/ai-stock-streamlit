import os
import certifi
os.environ["CURL_CA_BUNDLE"] = certifi.where()
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf


@st.cache_data(ttl=3600, show_spinner=False)
def get_data(stock: str, period: str = "5y") -> pd.DataFrame:
    df = yf.download(stock, period=period, auto_adjust=True, progress=False)
    if df.empty:
        raise ValueError(f"無法取得股票資料：{stock}")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df.dropna().sort_index().copy()


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    close, high, low, volume = df["Close"], df["High"], df["Low"], df["Volume"]

    for n in [5, 10, 20, 60]:
        ma = close.rolling(n).mean()
        df[f"MA{n}"] = ma
        df[f"MA_Ratio{n}"] = close / ma - 1

    delta = close.diff()
    avg_gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    avg_loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["RSI"] = 100 - 100 / (1 + rs)

    mid = close.rolling(20).mean()
    std = close.rolling(20).std()
    upper, lower = mid + 2 * std, mid - 2 * std
    df["BB_Position"] = (close - lower) / (upper - lower).replace(0, np.nan)
    df["Volume_Ratio"] = volume / volume.rolling(20).mean().replace(0, np.nan)

    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    df["ATR"] = tr.rolling(14).mean()
    return df


def analyze_position_and_similarity(
    stock: str, df: pd.DataFrame, horizon: int = 10, stop_atr: float = 1.5, rr_ratio: float = 2.0, k: int = 25
) -> dict:
    last = df.iloc[-1]
    close, ma20, atr = float(last["Close"]), float(last["MA20"]), float(last["ATR"])

    pct_rank = float((df["Close"].tail(120) <= close).mean() * 100)
    zone = "相對高檔" if pct_rank >= 75 else ("相對低檔" if pct_rank <= 25 else "整理區間")

    buy_low = min(close - 0.5 * atr, ma20 * 0.99)
    buy_high = max(close, ma20)
    if buy_low > buy_high:
        buy_low, buy_high = buy_high, buy_low

    sim_cols = ["RSI", "BB_Position", "MA_Ratio20", "Volume_Ratio"]
    hist = df.copy()
    hist["Future_Ret"] = hist["Close"].shift(-horizon) / hist["Close"] - 1
    hist = hist.iloc[:-horizon].replace([np.inf, -np.inf], np.nan).dropna(subset=sim_cols + ["Future_Ret"])

    ref = hist[sim_cols]
    std = ref.std().replace(0, 1)
    target_vec = (df[sim_cols].iloc[-1] - ref.mean()) / std
    dist = np.sqrt((((ref - ref.mean()) / std) - target_vec) ** 2).sum(axis=1)
    nearest = hist.assign(dist=dist).nsmallest(k, "dist")

    stop = close - stop_atr * atr
    risk = max(close - stop, 1e-6)
    target = close + rr_ratio * risk

    return {
        "股票": stock,
        "現價": round(close, 2),
        "120日分位%": round(pct_rank, 1),
        "位置判斷": zone,
        "建議買進區間": f"{buy_low:.2f} ~ {buy_high:.2f}",
        "ATR停損": round(stop, 2),
        "停利參考": round(target, 2),
        "風報比": f"1:{rr_ratio:.1f}",
        f"相似{k}筆勝率%": round(float((nearest["Future_Ret"] > 0).mean() * 100), 1),
        f"相似{k}筆均酬%": round(float(nearest["Future_Ret"].mean() * 100), 2),
    }

from sklearn.metrics import accuracy_score, roc_auc_score
from xgboost import XGBClassifier

FEATURES = [
    "Return1", "Return5", "Return10", "Return20",
    "MA_Ratio5", "MA_Ratio10", "MA_Ratio20", "MA_Ratio60",
    "RSI", "MACD", "Signal", "MACD_Hist",
    "BB_Position", "BB_Width", "Volume_Ratio",
    "ATR_Pct", "K", "D", "Volatility",
]


def _make_xgb() -> XGBClassifier:
    return XGBClassifier(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=2.0,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        n_jobs=2,
    )


def walk_forward_eval(
    df: pd.DataFrame,
    days: int = 10,
    train_window: int = 500,
    step: int = 60,
    embargo: int = 10,
) -> dict:
    data = df.copy()
    future = data["Close"].shift(-days)
    data["Target"] = (future > data["Close"]).astype(float).where(future.notna())
    data = data.replace([np.inf, -np.inf], np.nan).dropna(subset=FEATURES + ["Target"])

    oof_probs, oof_true = [], []
    n = len(data)
    for test_start in range(train_window + embargo, n - days, step):
        test_end = min(test_start + step, n - days)
        train_end = test_start - embargo - days
        if train_end < 250:
            continue
        tr, te = data.iloc[:train_end], data.iloc[test_start:test_end]
        if tr["Target"].nunique() < 2 or te["Target"].nunique() < 2:
            continue
        model = _make_xgb()
        model.fit(tr[FEATURES], tr["Target"].astype(int))
        oof_probs.extend(model.predict_proba(te[FEATURES])[:, 1])
        oof_true.extend(te["Target"].astype(int).values)

    if len(oof_true) < 50:
        return {"wf_auc": np.nan, "wf_win_rate": np.nan, "wf_samples": len(oof_true)}
    return {
        "wf_auc": round(float(roc_auc_score(oof_true, oof_probs)), 3),
        "wf_win_rate": round(float(np.mean(oof_true)) * 100, 2),
        "wf_samples": len(oof_true),
    }


@st.cache_data(ttl=3600, show_spinner=False)
def evaluate_stock(stock: str, days: int = 10, period: str = "5y") -> dict:
    df = add_indicators(get_data(stock, period=period))
    data = df.copy()
    future = data["Close"].shift(-days)
    data["Target"] = (future > data["Close"]).astype(float).where(future.notna())
    data = data.replace([np.inf, -np.inf], np.nan).dropna(subset=FEATURES + ["Target"])
    if len(data) < 250:
        raise ValueError("歷史資料不足")

    X, y = data[FEATURES], data["Target"].astype(int)
    split = int(len(data) * 0.8)
    end = split - days
    model = _make_xgb()
    model.fit(X.iloc[:end], y.iloc[:end])

    test_y = y.iloc[split:]
    prob = model.predict_proba(X.iloc[split:])[:, 1]
    acc = accuracy_score(test_y, prob >= 0.5)
    baseline = float((test_y == 1).mean())
    auc = roc_auc_score(test_y, prob) if test_y.nunique() > 1 else np.nan
    high = prob >= 0.65
    hit = float(test_y.iloc[np.flatnonzero(high)].mean()) if high.any() else np.nan

    latest_row = df[FEATURES].replace([np.inf, -np.inf], np.nan).dropna().tail(1)
    latest_score = float(model.predict_proba(latest_row)[0, 1])
    wf = walk_forward_eval(df, days=days)

    return {
        "股票": stock,
        "天數": days,
        "資料日期": str(df.index[-1].date()),
        "最新模型分數": round(latest_score * 100, 2),
        "測試準確率%": round(acc * 100, 2),
        "全猜上漲%": round(baseline * 100, 2),
        "AUC": round(auc, 3),
        "高分樣本數": int(high.sum()),
        "高分實際上漲%": round(hit * 100, 2) if pd.notna(hit) else np.nan,
        "測試筆數": len(test_y),
        "滾動樣本數": wf["wf_samples"],
        "歷史基準勝率%": wf["wf_win_rate"],
        "滾動AUC": wf["wf_auc"],
    }

try:
    from lightgbm import LGBMClassifier
    HAS_LGBM = True
except Exception:
    LGBMClassifier = None
    HAS_LGBM = False


def _make_lgbm() -> "LGBMClassifier":
    return LGBMClassifier(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=2.0,
        random_state=42,
        n_jobs=2,
        verbose=-1,
    )
def _prepare_wf_dataset(df: pd.DataFrame, days: int) -> tuple[pd.DataFrame, list[str]]:
    data = df.copy()

    # 若尚未算技術指標或缺特徵欄，先補算一次
    missing_before = [c for c in FEATURES if c not in data.columns]
    if missing_before and "Close" in data.columns:
        data = add_indicators(data)

    future_ret = data["Close"].shift(-days) / data["Close"] - 1
    data["Target"] = (future_ret > 0).astype(float).where(future_ret.notna())
    data["FutureRet"] = future_ret

    usable_features = [c for c in FEATURES if c in data.columns]
    if not usable_features:
        return pd.DataFrame(), []

    data = data.replace([np.inf, -np.inf], np.nan).dropna(
        subset=usable_features + ["Target", "FutureRet"]
    )
    return data, usable_features


def _run_wf_model(
    df: pd.DataFrame,
    cost: float,
    model_factory,
    days: int = 10,
    prob_th: float = 0.58,
    train_window: int = 500,
    step: int = 60,
    embargo: int = 10,
) -> dict:
    data, usable_features = _prepare_wf_dataset(df, days=days)
    if data.empty or not usable_features:
        return {"交易次數": 0, "扣成本勝率%": np.nan, "平均單筆%": np.nan, "累計近似%": np.nan}

    trades = []
    n = len(data)
    for test_start in range(train_window + embargo, n - days, step):
        test_end = min(test_start + step, n - days)
        train_end = test_start - embargo - days
        if train_end < 250:
            continue
        tr, te = data.iloc[:train_end], data.iloc[test_start:test_end]
        if tr["Target"].nunique() < 2:
            continue
        model = model_factory()
        model.fit(tr[usable_features], tr["Target"].astype(int))
        probs = model.predict_proba(te[usable_features])[:, 1]
        hit = te.loc[probs >= prob_th, "FutureRet"] - cost
        trades.extend(hit.tolist())

    if not trades:
        return {"交易次數": 0, "扣成本勝率%": np.nan, "平均單筆%": np.nan, "累計近似%": np.nan}

    s = pd.Series(trades)
    return {
        "交易次數": int(len(s)),
        "扣成本勝率%": round(float((s > 0).mean() * 100), 1),
        "平均單筆%": round(float(s.mean() * 100), 2),
        "累計近似%": round(float(s.sum() * 100), 2),
    }


@st.cache_data(ttl=3600, show_spinner=False)
def compare_models_backtest(
    stock: str,
    days: int = 10,
    prob_th: float = 0.58,
    period: str = "5y",
) -> pd.DataFrame:
    df = add_indicators(get_data(stock, period=period))
    cost = 0.0045 if stock.endswith(".TW") else 0.0015
    cost_pct = round(cost * 100, 2)

    rows = []

    xgb_res = _run_wf_model(df, cost=cost, model_factory=_make_xgb, days=days, prob_th=prob_th)
    rows.append({
        "股票": stock,
        "模型": "XGBoost",
        "持有天數": days,
        "門檻": prob_th,
        "單邊/來回成本%": cost_pct,
        **xgb_res,
    })

    if HAS_LGBM:
        lgb_res = _run_wf_model(df, cost=cost, model_factory=_make_lgbm, days=days, prob_th=prob_th)
        rows.append({
            "股票": stock,
            "模型": "LightGBM",
            "持有天數": days,
            "門檻": prob_th,
            "單邊/來回成本%": cost_pct,
            **lgb_res,
        })

    return pd.DataFrame(rows)

import json
from pathlib import Path

WATCHLIST_FILE = Path(__file__).resolve().parent / "watchlist.json"
DEFAULT_WATCHLIST = ["2330.TW", "2454.TW", "2317.TW", "NVDA", "AAPL"]


def load_watchlist() -> list[str]:
    if WATCHLIST_FILE.exists():
        try:
            data = json.loads(WATCHLIST_FILE.read_text(encoding="utf-8"))
            if isinstance(data, list) and data:
                return [str(x).strip().upper() for x in data if str(x).strip()]
        except Exception:
            pass
    return DEFAULT_WATCHLIST.copy()


def save_watchlist(tickers: list[str]) -> None:
    cleaned = []
    seen = set()
    for t in tickers:
        s = str(t).strip().upper()
        if s and s not in seen:
            seen.add(s)
            cleaned.append(s)
    WATCHLIST_FILE.write_text(
        json.dumps(cleaned, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


@st.cache_data(ttl=300, show_spinner=False)
def get_intraday_data(stock: str, interval: str = "15m") -> pd.DataFrame:
    # Yahoo Finance 盤中資料限制：15m 最多約 60 天，60m 最多約 730 天
    period = "1mo" if interval == "15m" else "3mo"
    df = yf.download(
        stock,
        period=period,
        interval=interval,
        auto_adjust=True,
        progress=False,
        threads=False,
    )
    if df is None or df.empty:
        df = yf.Ticker(stock).history(period=period, interval=interval, auto_adjust=True)
    if df is None or df.empty:
        raise ValueError(f"無法取得 {stock} 的 {interval} 盤中資料")

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.rename(columns=lambda c: str(c).strip())
    keep = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
    df = df[keep].dropna().sort_index().copy()

    # 加上均線方便盤中看撐壓
    df["MA20"] = df["Close"].rolling(20).mean()
    df["MA60"] = df["Close"].rolling(60).mean()
    return df

import math


def calculate_position_size(
    stock: str,
    capital: float,
    risk_pct: float,
    entry_price: float,
    stop_price: float,
    target_price: float | None = None,
    max_pos_pct: float = 30.0,
    allow_odd_lot: bool = False,
) -> dict:
    ticker = stock.strip().upper()
    is_tw = ticker.endswith(".TW") or ticker.endswith(".TWO")

    if capital <= 0 or entry_price <= 0:
        raise ValueError("總資金與進場價必須大於 0")
    if stop_price >= entry_price:
        raise ValueError("停損價必須低於進場價（目前僅支援做多計算）")

    risk_per_share = entry_price - stop_price
    risk_budget = capital * (risk_pct / 100.0)
    max_budget = capital * (max_pos_pct / 100.0)

    shares_by_risk = risk_budget / risk_per_share
    shares_by_cap = max_budget / entry_price
    raw_shares = min(shares_by_risk, shares_by_cap)

    if is_tw and not allow_odd_lot:
        lots = math.floor(raw_shares / 1000)
        shares = lots * 1000
    else:
        lots = None
        shares = math.floor(raw_shares)

    est_cost = shares * entry_price
    est_max_loss = shares * risk_per_share
    pos_pct = (est_cost / capital) * 100 if capital else 0.0
    loss_pct = (est_max_loss / capital) * 100 if capital else 0.0

    limiting_factor = "單筆資金上限" if shares_by_cap < shares_by_risk else "單筆停損額度"

    result = {
        "股票": ticker,
        "市場": "台股" if is_tw else "美股",
        "建議股數": int(shares),
        "建議張數(台股)": int(lots) if lots is not None else "-",
        "預估投入金額": round(est_cost, 2),
        "資金占比%": round(pos_pct, 2),
        "預估最大虧損": round(est_max_loss, 2),
        "虧損占總資金%": round(loss_pct, 2),
        "限制條件": limiting_factor,
    }

    if target_price is not None and target_price > entry_price:
        reward_per_share = target_price - entry_price
        est_profit = shares * reward_per_share
        rr = reward_per_share / risk_per_share
        result["預估停利金額"] = round(est_profit, 2)
        result["實際風報比"] = round(rr, 2)

    return result

def _run_wf_equity_curve(
    df: pd.DataFrame,
    cost: float,
    model_factory,
    model_name: str,
    days: int = 10,
    prob_th: float = 0.58,
    initial_capital: float = 100.0,
    train_window: int = 500,
    step: int = 60,
    embargo: int = 10,
) -> tuple[pd.DataFrame, dict]:
    data, usable_features = _prepare_wf_dataset(df, days=days)
    if data.empty or not usable_features:
        summary = {
            "模型": model_name,
            "交易次數": 0,
            "最終資金指數": initial_capital,
            "總報酬%": 0.0,
            "最大回撤MDD%": 0.0,
            "扣成本勝率%": np.nan,
        }
        return pd.DataFrame(), summary





    equity = float(initial_capital)
    peak = equity
    records = []
    trade_returns = []
    trade_idx = 0

    n = len(data)
    for test_start in range(train_window + embargo, n - days, step):
        test_end = min(test_start + step, n - days)
        train_end = test_start - embargo - days
        if train_end < 250:
            continue
        tr, te = data.iloc[:train_end], data.iloc[test_start:test_end]
        if tr["Target"].nunique() < 2:
            continue

        model = model_factory()
        model.fit(tr[usable_features], tr["Target"].astype(int))
        probs = model.predict_proba(te[usable_features])[:, 1]
        hit_rets = te.loc[probs >= prob_th, "FutureRet"] - cost

        for dt, r in hit_rets.items():
            trade_idx += 1
            r = float(r)
            trade_returns.append(r)
            equity *= max(0.01, 1.0 + r)
            peak = max(peak, equity)
            dd_pct = (equity / peak - 1.0) * 100.0
            records.append({
                "序號": trade_idx,
                "日期": pd.Timestamp(dt),
                "模型": model_name,
                "資金指數": round(equity, 2),
                "回撤%": round(dd_pct, 2),
                "單筆報酬%": round(r * 100, 2),
            })

    curve_df = pd.DataFrame(records)
    if curve_df.empty:
        summary = {
            "模型": model_name,
            "交易次數": 0,
            "最終資金指數": initial_capital,
            "總報酬%": 0.0,
            "最大回撤MDD%": 0.0,
            "扣成本勝率%": np.nan,
        }
        return curve_df, summary

    s = pd.Series(trade_returns)
    summary = {
        "模型": model_name,
        "交易次數": int(len(s)),
        "最終資金指數": round(float(equity), 2),
        "總報酬%": round(float((equity / initial_capital - 1.0) * 100), 2),
        "最大回撤MDD%": round(float(curve_df["回撤%"].min()), 2),
        "扣成本勝率%": round(float((s > 0).mean() * 100), 1),
    }
    return curve_df, summary


@st.cache_data(ttl=3600, show_spinner=False)
def get_equity_curves_comparison(
    stock: str,
    days: int = 10,
    prob_th: float = 0.58,
    period: str = "5y",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df = add_indicators(get_data(stock, period=period))
    cost = 0.0045 if stock.endswith(".TW") else 0.0015

    curves = []
    summaries = []

    xgb_curve, xgb_sum = _run_wf_equity_curve(
        df, cost=cost, model_factory=_make_xgb, model_name="XGBoost", days=days, prob_th=prob_th
    )
    if not xgb_curve.empty:
        curves.append(xgb_curve)
    summaries.append(xgb_sum)

    if HAS_LGBM:
        lgb_curve, lgb_sum = _run_wf_equity_curve(
            df, cost=cost, model_factory=_make_lgbm, model_name="LightGBM", days=days, prob_th=prob_th
        )
        if not lgb_curve.empty:
            curves.append(lgb_curve)
        summaries.append(lgb_sum)

    # 基準線：同區間買進持有（以起算日收盤正規化為 100）
    base_sub = df.tail(500).copy()
    bench_df = pd.DataFrame({
        "日期": base_sub.index,
        "模型": "買進持有(基準)",
        "資金指數": (base_sub["Close"] / float(base_sub["Close"].iloc[0]) * 100.0).round(2),
    })

    all_curves = pd.concat(curves, ignore_index=True) if curves else pd.DataFrame()
    return all_curves, bench_df, pd.DataFrame(summaries)

@st.cache_data(ttl=1800, show_spinner=False)
def get_normalized_comparison(stocks: list[str], period: str = "6mo") -> pd.DataFrame:
    """
    下載多檔股票收盤價，對齊共同起始日並歸零為累計漲跌幅(%)
    """
    series_dict = {}
    for s in stocks:
        ticker = s.strip().upper()
        if not ticker:
            continue
        try:
            df = get_data(ticker, period=period)
            if df is not None and not df.empty and "Close" in df.columns:
                ser = df["Close"].copy()
                # 移除時區資訊，避免台股(.TW)與美股索引無法對齊
                ser.index = pd.to_datetime(ser.index).tz_localize(None).normalize()
                ser = ser[~ser.index.duplicated(keep="last")]
                series_dict[ticker] = ser
        except Exception:
            continue

    if not series_dict:
        return pd.DataFrame()

    # 合併並用前值填補假日差異（例如台美股休市日不同）
    close_df = pd.DataFrame(series_dict).sort_index().ffill().dropna(how="any")
    if close_df.empty:
        return pd.DataFrame()

    # 歸零公式：(當日價 / 起始日價 - 1) * 100
    norm_df = (close_df / close_df.iloc[0] - 1.0) * 100.0
    return norm_df.round(2)

@st.cache_data(ttl=1800, show_spinner=False)
def get_market_regime(ticker: str, label: str) -> dict:
    try:
        df = get_data(ticker, period="6mo")
        if df is None or df.empty or "Close" not in df.columns:
            return {"label": label, "ticker": ticker, "status": "unknown", "text": "無資料", "note": ""}

        close = df["Close"].dropna()
        if len(close) < 60:
            return {"label": label, "ticker": ticker, "status": "unknown", "text": "資料不足", "note": ""}

        ma20 = float(close.rolling(20).mean().iloc[-1])
        ma60 = float(close.rolling(60).mean().iloc[-1])
        last = float(close.iloc[-1])

        above_20 = last >= ma20
        above_60 = last >= ma60

        if above_20 and above_60:
            status, text, note = "bull", "🟢 多頭環境", "站上 MA20 & MA60，可正常依風控下單"
        elif (not above_20) and (not above_60):
            status, text, note = "bear", "🔴 空頭環境", "跌破雙均線，建議縮減部位或提高門檻"
        else:
            status, text, note = "sideways", "🟡 盤整／轉弱", "均線糾結或破其一，建議部位減半"

        return {
            "label": label,
            "ticker": ticker,
            "status": status,
            "text": text,
            "note": f"{note}（現價 {last:.2f} / MA20 {ma20:.2f} / MA60 {ma60:.2f}）",
        }
    except Exception:
        return {"label": label, "ticker": ticker, "status": "unknown", "text": "讀取失敗", "note": ""}
