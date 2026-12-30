import pandas as pd
import streamlit as st
from charts import plot_normalized_comparison,plot_equity_curves,plot_kline_with_volume, plot_stock_analysis
from core import (
    HAS_LGBM,
    add_indicators,
    analyze_position_and_similarity,
    compare_models_backtest,
    get_data,
    get_intraday_data,
    load_watchlist,
    save_watchlist,
    calculate_position_size,
    get_equity_curves_comparison,
    get_normalized_comparison,
    get_market_regime
)
from scanner import (
    TW_WATCHLIST,
    US_WATCHLIST,
    fast_prescreen,
    load_cached_csvs,
    parse_tickers,
    run_batch_scan,
    save_scan_results,
)
from fundamentals import get_fundamentals, screen_fundamentals
from news_feed import get_latest_news

st.set_page_config(page_title="AI 台美股分析系統", layout="wide")
st.title("AI 台美股智慧分析與回測系統")

active_tag, cached = load_cached_csvs()

if "watchlist" not in st.session_state:
    st.session_state["watchlist"] = load_watchlist()

st.session_state.setdefault("sync_scan_requested", False)
st.session_state.setdefault("sync_scan_mode", "two_stage")  # "pre" | "two_stage" | "full"
tw_regime = get_market_regime("0050.TW", "台股基準")
us_regime = get_market_regime("SPY", "美股基準")
with st.sidebar:
    st.header("自選股管理（自動記憶）")
    new_ticker = st.text_input("新增代號（例：2308.TW、AMD）", value="").strip().upper()
    c_add, c_del = st.columns(2)
    if c_add.button("加入自選"):
        if new_ticker and new_ticker not in st.session_state["watchlist"]:
            st.session_state["watchlist"].append(new_ticker)
            save_watchlist(st.session_state["watchlist"])
            st.success(f"已加入 {new_ticker}")

    selected_ticker = st.selectbox("選擇自選股", st.session_state["watchlist"])
    if c_del.button("刪除目前"):
        if len(st.session_state["watchlist"]) > 1:
            st.session_state["watchlist"].remove(selected_ticker)
            save_watchlist(st.session_state["watchlist"])
            st.rerun()
        else:
            st.warning("至少保留 1 檔自選股")

    # 一鍵連動多股自動掃描
    if st.button("一鍵連動掃描（兩段式）", use_container_width=True, type="primary"):
        st.session_state["sync_scan_requested"] = True
        st.session_state["sync_scan_mode"] = "two_stage"
        st.toast("已帶入自選股，請切到「多股掃描榜」或等待自動執行")

    ticker = selected_ticker
    st.divider()
    st.header("單股分析設定")
    k_interval = st.radio("K 線週期", ["日線", "60分K", "15分K"], horizontal=True)
    horizon = st.selectbox("相似歷史天數", [5, 10, 20], index=1)
    stop_atr = st.slider("ATR 停損倍數", 1.0, 3.0, 1.5, 0.5)
    rr_ratio = st.slider("風險報酬比 (1:R)", 1.0, 3.5, 2.0, 0.5)
st.caption(f"目前快取版本：{active_tag}")
st.divider()
st.caption("大盤環境濾網")
c_tw, c_us = st.columns(2)
c_tw.metric("0050.TW", tw_regime["text"].split()[0], tw_regime["text"].split()[-1])
c_us.metric("SPY", us_regime["text"].split()[0], us_regime["text"].split()[-1])      
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(["單股診斷", "多股掃描榜", "位置與停損停利", "AI 回測明細", "資金控管計算機","基本面與新聞"])

with tab1:
    if st.button("開始分析單股", type="primary"):
        try:
            with st.spinner(f"下載並分析 {ticker}（{k_interval}）中..."):
                df_daily = add_indicators(get_data(ticker))
                pos = analyze_position_and_similarity(
                    ticker, df_daily, horizon=horizon, stop_atr=stop_atr, rr_ratio=rr_ratio
                )
                st.session_state["last_pos"] = pos

                if k_interval == "日線":
                    plot_df = df_daily
                    fig = plot_kline_with_volume(ticker, plot_df, title_suffix="日線", bars=120, pos_info=pos)
                elif k_interval == "60分K":
                    plot_df = get_intraday_data(ticker, interval="60m")
                    fig = plot_kline_with_volume(ticker, plot_df, title_suffix="60分K", bars=120)
                else:
                    plot_df = get_intraday_data(ticker, interval="15m")
                    fig = plot_kline_with_volume(ticker, plot_df, title_suffix="15分K", bars=120)

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("現價", pos["現價"])
            c2.metric("位置判斷", pos["位置判斷"], f"120日分位 {pos['120日分位%']}%")
            c3.metric(f"相似{horizon}日勝率", f"{pos['相似25筆勝率%']}%")
            c4.metric("ATR 停損", pos["ATR停損"])
            st.info(
                f"建議買進區間：**{pos['建議買進區間']}**｜"
                f"停利參考：**{pos['停利參考']}**（{pos['風報比']}）"
            )
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(pd.DataFrame([pos]), use_container_width=True)
        except Exception as e:
            st.error(f"分析失敗：{e}")

st.divider()
st.subheader("多股歸零疊加比較（強弱勢對比）")

wl = list(st.session_state.get("watchlist", [ticker]))
default_compare = [ticker] + [s for s in wl if s != ticker][:3]

c1, c2 = st.columns([2.2, 1.0])
compare_stocks = c1.multiselect(
    "選擇要疊加比較的股票（可跨台／美股）",
    options=wl,
    default=default_compare,
    key="norm_compare_stocks",
)
compare_period = c2.selectbox(
    "比較區間",
    ["1mo", "3mo", "6mo", "1y", "2y"],
    index=2,
    key="norm_compare_period",
)

if st.button("產生歸零疊加比較圖"):
    if len(compare_stocks) < 1:
        st.warning("請至少選擇 1 檔股票")
    else:
        with st.spinner("對齊日期並計算歸零報酬中..."):
            norm_df = get_normalized_comparison(compare_stocks, period=compare_period)
        if norm_df.empty:
            st.error("無法取得共同區間資料，請確認代號是否正確。")
        else:
            fig_norm = plot_normalized_comparison(
                norm_df,
                title=f"歸零疊加比較圖（{compare_period}｜起點 {norm_df.index[0].strftime('%Y-%m-%d')} = 0%）",
            )
            st.plotly_chart(fig_norm, use_container_width=True)

            # 順便列出區間績效排行表
            summary = pd.DataFrame({
                "股票": norm_df.columns,
                "區間累計報酬%": norm_df.iloc[-1].values,
                "期間最高%": norm_df.max().values,
                "期間最低%": norm_df.min().values,
            }).sort_values("區間累計報酬%", ascending=False).reset_index(drop=True)
            st.dataframe(summary, use_container_width=True)
with tab2:
    st.subheader(f"多股自動掃描（預設快取：{active_tag}）")

    watchlist_pool = list(st.session_state.get("watchlist", []))
    default_custom_text = st.session_state.get(
        "scan_custom_raw",
        ", ".join(watchlist_pool or (TW_WATCHLIST + US_WATCHLIST)),
    )

    col_a, col_b, col_c = st.columns([1.2, 1.2, 1.6])
    pool_options = ["自選股（同步側邊欄）", "全部（台+美）", "台股清單", "美股清單", "自訂清單"]
    default_pool_idx = 0 if st.session_state.get("sync_scan_requested") else 1

    pool_mode = col_a.selectbox("股票池", pool_options, index=default_pool_idx)
    scan_days = col_b.multiselect("掃描持有天數", [5, 10, 20], default=[5, 10])
    custom_raw = col_c.text_input(
        "自訂代號（逗號或空白分隔）",
        value=default_custom_text,
        key="scan_custom_raw",
    )

    if pool_mode == "自選股（同步側邊欄）":
        pool = watchlist_pool or (TW_WATCHLIST + US_WATCHLIST)
    elif pool_mode == "台股清單":
        pool = TW_WATCHLIST
    elif pool_mode == "美股清單":
        pool = US_WATCHLIST
    elif pool_mode == "自訂清單":
        pool = parse_tickers(custom_raw)
    else:
        pool = TW_WATCHLIST + US_WATCHLIST

    st.caption(f"目前掃描清單（{len(pool)} 檔）：{', '.join(pool)}")

    top_pre = st.slider(
        "快速預篩保留檔數（兩段式掃描用）",
        1,
        max(len(pool), 1),
        min(6, max(len(pool), 1)),
    )
    only_pass_wf = st.checkbox("只顯示滾動 AUC > 0.5 的穩健訊號", value=False)

    btn1, btn2, btn3 = st.columns(3)
    run_pre = btn1.button("1. 快速技術預篩")
    run_full = btn2.button("2. 完整 AI 批次掃描", type="primary")
    run_two_stage = btn3.button("3. 兩段式（先預篩再 AI）")

    # 處理側邊欄一鍵連動
    auto_mode = None
    if st.session_state.get("sync_scan_requested"):
        auto_mode = st.session_state.get("sync_scan_mode", "two_stage")
        st.session_state["sync_scan_requested"] = False
        st.info(f"已從左側自選股連動 {len(pool)} 檔，開始執行兩段式掃描...")

    if run_pre or auto_mode == "pre":
        with st.spinner("快速預篩中..."):
            st.session_state["pre_df"] = fast_prescreen(pool, top_n=0)

    if "pre_df" in st.session_state:
        st.markdown("**快速預篩結果**")
        st.dataframe(st.session_state["pre_df"], use_container_width=True)

    target_pool = None
    if run_full or auto_mode == "full":
        target_pool = pool
    elif run_two_stage or auto_mode == "two_stage":
        pre = fast_prescreen(pool, top_n=top_pre)
        st.session_state["pre_df"] = pre
        if "錯誤" in pre.columns:
            target_pool = pre.loc[pre["錯誤"].isna(), "股票"].tolist()
        else:
            target_pool = pre["股票"].tolist()

    if target_pool is not None:
        days_to_run = scan_days or [10]
        bar = st.progress(0)
        status = st.empty()

        def _cb(done, total, msg):
            bar.progress(min(done / max(total, 1), 1.0))
            status.text(msg)

        new_scan, new_pos = run_batch_scan(
            target_pool,
            days_list=days_to_run,
            stop_atr=stop_atr,
            rr_ratio=rr_ratio,
            progress_cb=_cb,
        )
        saved_tag = save_scan_results(new_scan, new_pos)
        st.session_state["scan_df"] = new_scan
        st.session_state["pos_df"] = new_pos
        st.success(f"掃描完成並已存檔為 {saved_tag}（共 {len(target_pool)} 檔）")
with tab3:
    pos_view = st.session_state.get("pos_df", cached.get("pos"))
    if pos_view is not None and not pos_view.empty:
        st.dataframe(pos_view, use_container_width=True)
    else:
        st.warning("找不到位置與停損停利資料")

with tab4:
    st.subheader("AI 回測明細與雙模型對照")

    col1, col2, col3 = st.columns([1.4, 1.4, 1.2])
    bt_ticker = col1.text_input("回測股票代號", value=ticker, key="bt_ticker").strip().upper()
    bt_days = col2.selectbox("回測持有天數", [5, 10, 20], index=1, key="bt_days")
    prob_th = col3.slider("機率門檻", min_value=0.50, max_value=0.70, value=0.58, step=0.01, key="bt_th")

    if not HAS_LGBM:
        st.caption("目前未偵測到 `lightgbm`，按重算時會先跑 XGBoost；裝好後會自動並排 LightGBM。")

    if st.button("重算目前股票 AI 滾動回測＋資金曲線", type="primary"):
        with st.spinner(f"計算 {bt_ticker} 滾動回測與資金曲線中..."):
            res_df = compare_models_backtest(bt_ticker, days=bt_days, prob_th=prob_th)
            curves_df, bench_df, sum_df = get_equity_curves_comparison(
                bt_ticker, days=bt_days, prob_th=prob_th
            )
            st.session_state["bt_compare_df"] = res_df
            st.session_state["eq_curves_df"] = curves_df
            st.session_state["eq_bench_df"] = bench_df
            st.session_state["eq_sum_df"] = sum_df

    show_bench = st.checkbox("疊加買進持有基準線（近 500 日正規化）", value=True, key="eq_bench_chk")

    if "eq_curves_df" in st.session_state:
        sum_df = st.session_state.get("eq_sum_df")
        if sum_df is not None and not sum_df.empty:
            st.markdown("**資金曲線摘要（含最大回撤 MDD）**")
            st.dataframe(sum_df, use_container_width=True)

        eq_fig = plot_equity_curves(
            bt_ticker,
            st.session_state["eq_curves_df"],
            st.session_state.get("eq_bench_df"),
            show_benchmark=show_bench,
        )
        st.plotly_chart(eq_fig, use_container_width=True)

    st.divider()
    st.markdown(f"**歷史快取回測表（{active_tag}）**")
    bt_view = cached.get("bt")
    if bt_view is not None and not bt_view.empty:
        st.dataframe(bt_view, use_container_width=True)
    else:
        st.warning("找不到 AI 回測明細快取資料")

with tab5:
    st.subheader("資金控管與建議買進股數計算機")
    last_pos = st.session_state.get("last_pos", {})

    default_stock = last_pos.get("股票", ticker)
    default_entry = float(last_pos.get("現價", 100.0))
    default_stop = float(last_pos.get("ATR停損", round(default_entry * 0.95, 2)))
    default_target = float(last_pos.get("停利參考", round(default_entry * 1.10, 2)))

    c1, c2, c3 = st.columns(3)
    calc_stock = c1.text_input("股票代號", value=default_stock, key="calc_stock").strip().upper()
    capital = c2.number_input("帳戶總資金", min_value=1000.0, value=1000000.0, step=50000.0)
    risk_pct = c3.slider("單筆最大風險（占總資金 %）", 0.5, 5.0, 1.5, 0.5)

    c4, c5, c6, c7 = st.columns(4)
    entry_price = c4.number_input("預計進場價", min_value=0.01, value=default_entry, step=1.0)
    stop_price = c5.number_input("停損價", min_value=0.01, value=default_stop, step=1.0)
    target_price = c6.number_input("停利參考價", min_value=0.01, value=default_target, step=1.0)
    max_pos_pct = c7.slider("單檔資金上限 %", 5.0, 100.0, 30.0, 5.0)

    allow_odd_lot = st.checkbox("台股允許零股計算（未勾選則以 1 張 = 1,000 股無條件捨去）", value=False)

    try:
        plan = calculate_position_size(
            stock=calc_stock,
            capital=capital,
            risk_pct=risk_pct,
            entry_price=entry_price,
            stop_price=stop_price,
            target_price=target_price,
            max_pos_pct=max_pos_pct,
            allow_odd_lot=allow_odd_lot,
        )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("建議股數", f"{plan['建議股數']:,} 股", f"張數：{plan['建議張數(台股)']}")
        m2.metric("預估投入金額", f"{plan['預估投入金額']:,.2f}", f"占比 {plan['資金占比%']}%")
        m3.metric("預估最大虧損", f"{plan['預估最大虧損']:,.2f}", f"占資金 {plan['虧損占總資金%']}%")
        m4.metric("預估停利金額", f"{plan.get('預估停利金額', 0):,.2f}", f"風報比 {plan.get('實際風報比', '-')}")

        st.caption(f"本次倉位主要由「{plan['限制條件']}」決定（尚未計入手續費與證交稅）。")
        st.dataframe(pd.DataFrame([plan]), use_container_width=True)
    except Exception as e:
        st.warning(str(e))
with tab6:
    st.subheader("基本面快篩 ＋ 最新即時新聞")

    c1, c2, c3 = st.columns(3)
    min_roe = c1.number_input("最低 ROE %（空白不擋）", value=0.0, step=2.0)
    max_pe = c2.number_input("最高本益比 PE", value=80.0, step=5.0)
    news_limit = c3.slider("新聞顯示則數", 5, 20, 10)

    pool = list(st.session_state.get("watchlist", [])) or (TW_WATCHLIST + US_WATCHLIST)
    if st.button("批次執行基本面快篩", type="primary"):
        with st.spinner("抓取基本面指標中..."):
            st.session_state["fund_df"] = screen_fundamentals(pool, min_roe=min_roe, max_pe=max_pe)

    fund_df = st.session_state.get("fund_df")
    if fund_df is not None and not fund_df.empty:
        st.dataframe(fund_df, use_container_width=True)

    st.divider()
    st.markdown(f"**{ticker} 最新即時新聞**")
    fund_single = get_fundamentals(ticker)
    news_items = get_latest_news(ticker, company_name=fund_single.get("公司名稱", ""), limit=news_limit)

    if not news_items:
        st.info("目前抓不到最新新聞，可稍後再試或改查其他代號。")
    else:
        for item in news_items:
            st.markdown(
                f"- **[{item['標籤']}]** [{item['標題']}]({item['連結']})  \n"
                f"  <small>{item['來源']}｜{item['時間']}</small>",
                unsafe_allow_html=True,
            )