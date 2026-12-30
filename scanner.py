from datetime import datetime
from pathlib import Path
import re
from typing import Callable
import pandas as pd
from core import add_indicators, analyze_position_and_similarity, evaluate_stock, get_data

BASE_DIR = Path(__file__).resolve().parent

TW_WATCHLIST = ["2330.TW", "2317.TW", "2454.TW", "2308.TW", "2412.TW", "2603.TW"]
US_WATCHLIST = ["NVDA", "AAPL", "TSLA", "MSFT", "AMD", "AMZN"]


def parse_tickers(raw_text: str) -> list[str]:
    parts = re.split(r"[,;\s]+", raw_text.strip().upper())
    seen, out = set(), []
    for p in parts:
        if p and p not in seen:
            seen.add(p)
            out.append(p)
    return out


def find_latest_tag(default: str = "20261230") -> str:
    tags = []
    for path in BASE_DIR.glob("scan_v2_*.csv"):
        m = re.search(r"scan_v2_(\d{8})\.csv$", path.name)
        if m:
            tags.append(m.group(1))
    return sorted(tags)[-1] if tags else default


def load_cached_csvs(tag: str | None = None) -> tuple[str, dict[str, pd.DataFrame]]:
    use_tag = tag or find_latest_tag()
    files = {
        "scan": BASE_DIR / f"scan_v2_{use_tag}.csv",
        "pos": BASE_DIR / f"position_risk_{use_tag}.csv",
        "bt": BASE_DIR / f"ai_backtest_{use_tag}.csv",
    }
    loaded = {k: pd.read_csv(v) for k, v in files.items() if v.exists()}
    return use_tag, loaded


def fast_prescreen(stocks: list[str], top_n: int = 6) -> pd.DataFrame:
    rows = []
    for stock in stocks:
        try:
            df = add_indicators(get_data(stock, period="2y"))
            last = df.iloc[-1]
            rows.append({
                "股票": stock,
                "現價": round(float(last["Close"]), 2),
                "MA20偏離%": round(float(last["MA_Ratio20"]) * 100, 2),
                "RSI": round(float(last["RSI"]), 1),
                "量比": round(float(last["Volume_Ratio"]), 2),
                "預篩分數": round(float(last["MA_Ratio20"]) * 100 + float(last["Volume_Ratio"]) * 5, 2),
            })
        except Exception as exc:
            rows.append({"股票": stock, "錯誤": str(exc), "預篩分數": -999})
    out = pd.DataFrame(rows).sort_values("預篩分數", ascending=False).reset_index(drop=True)
    return out.head(top_n) if top_n > 0 else out


def run_batch_scan(
    stocks: list[str],
    days_list: list[int] = (5, 10),
    stop_atr: float = 1.5,
    rr_ratio: float = 2.0,
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    scan_rows, pos_rows = [], []
    total = max(len(stocks), 1)

    for idx, stock in enumerate(stocks, start=1):
        if progress_cb:
            progress_cb(idx - 1, total, f"掃描 {stock} ({idx}/{total})")
        try:
            df = add_indicators(get_data(stock, period="5y"))
            pos_rows.append(
                analyze_position_and_similarity(
                    stock, df, horizon=days_list[-1], stop_atr=stop_atr, rr_ratio=rr_ratio
                )
            )
            for d in days_list:
                row = evaluate_stock(stock, days=d, period="5y")
                row["狀態"] = "OK"
                scan_rows.append(row)
        except Exception as exc:
            for d in days_list:
                scan_rows.append({"股票": stock, "天數": d, "狀態": f"失敗：{exc}"})

    if progress_cb:
        progress_cb(total, total, "掃描完成")
    return pd.DataFrame(scan_rows), pd.DataFrame(pos_rows)


def save_scan_results(scan_df: pd.DataFrame, pos_df: pd.DataFrame, tag: str | None = None) -> str:
    stamp = tag or datetime.now().strftime("%Y%m%d")
    if not scan_df.empty:
        scan_df.to_csv(BASE_DIR / f"scan_v2_{stamp}.csv", index=False, encoding="utf-8-sig")
    if not pos_df.empty:
        pos_df.to_csv(BASE_DIR / f"position_risk_{stamp}.csv", index=False, encoding="utf-8-sig")
    return stamp