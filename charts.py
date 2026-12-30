from plotly.subplots import make_subplots
import plotly.graph_objects as go


def plot_stock_analysis(stock: str, df, pos_info: dict, days: int = 120):
    sub = df.tail(days)
    close = float(sub["Close"].iloc[-1])
    stop = float(pos_info["ATR停損"])
    target = float(pos_info["停利參考"])
    buy_low, buy_high = map(float, str(pos_info["建議買進區間"]).split(" ~ "))

    fig = go.Figure()
    fig.add_trace(
        go.Candlestick(
            x=sub.index,
            open=sub["Open"],
            high=sub["High"],
            low=sub["Low"],
            close=sub["Close"],
            name="K線",
        )
    )
    fig.add_trace(go.Scatter(x=sub.index, y=sub["MA20"], mode="lines", name="MA20", line=dict(color="orange", width=1.5)))
    fig.add_trace(go.Scatter(x=sub.index, y=sub["MA60"], mode="lines", name="MA60", line=dict(color="deepskyblue", width=1.5)))

    fig.add_hrect(
        y0=buy_low,
        y1=buy_high,
        fillcolor="green",
        opacity=0.14,
        line_width=0,
        annotation_text="建議買進區間",
        annotation_position="top left",
    )
    fig.add_hline(y=stop, line_dash="dash", line_color="red", annotation_text=f"ATR停損 {stop}")
    fig.add_hline(y=target, line_dash="dash", line_color="limegreen", annotation_text=f"停利參考 {target}")

    fig.update_layout(
        title=f"{stock}｜{pos_info['位置判斷']}（120日分位 {pos_info['120日分位%']}%）｜現價 {close:.2f}",
        xaxis_rangeslider_visible=False,
        height=520,
        template="plotly_dark",
    )
    return fig




def plot_kline_with_volume(
    stock: str,
    df,
    title_suffix: str = "15分K",
    bars: int = 120,
    pos_info: dict | None = None,
):
    sub = df.tail(bars).copy()
    # 轉成文字索引，避免台股/美股盤後或週末出現大段空白缺口
    x_labels = [
        idx.strftime("%m-%d %H:%M") if title_suffix != "日線" else idx.strftime("%Y-%m-%d")
        for idx in sub.index
    ]

    # 台股習慣：漲紅跌綠（若想改美股習慣，把顏色對調即可）
    vol_colors = [
        "#ef5350" if c >= o else "#26a69a"
        for o, c in zip(sub["Open"], sub["Close"])
    ]

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        row_heights=[0.72, 0.28],
    )

    # 上圖：K 線 + 均線
    fig.add_trace(
        go.Candlestick(
            x=x_labels,
            open=sub["Open"],
            high=sub["High"],
            low=sub["Low"],
            close=sub["Close"],
            increasing_line_color="#ef5350",
            decreasing_line_color="#26a69a",
            name="K線",
        ),
        row=1,
        col=1,
    )
    if "MA20" in sub.columns:
        fig.add_trace(
            go.Scatter(x=x_labels, y=sub["MA20"], mode="lines", name="MA20", line=dict(color="orange", width=1.4)),
            row=1,
            col=1,
        )
    if "MA60" in sub.columns:
        fig.add_trace(
            go.Scatter(x=x_labels, y=sub["MA60"], mode="lines", name="MA60", line=dict(color="deepskyblue", width=1.4)),
            row=1,
            col=1,
        )

    # 若有傳入日線的停損停利資訊，一併畫上參考線
    if pos_info:
        stop = float(pos_info["ATR停損"])
        target = float(pos_info["停利參考"])
        fig.add_hline(y=stop, line_dash="dash", line_color="red", annotation_text=f"ATR停損 {stop}", row=1, col=1)
        fig.add_hline(y=target, line_dash="dash", line_color="limegreen", annotation_text=f"停利參考 {target}", row=1, col=1)

    # 下圖：成交量副圖
    fig.add_trace(
        go.Bar(x=x_labels, y=sub["Volume"], marker_color=vol_colors, name="成交量"),
        row=2,
        col=1,
    )

    fig.update_layout(
        title=f"{stock}｜{title_suffix}（含成交量副圖）",
        xaxis_rangeslider_visible=False,
        xaxis2_type="category",
        height=640,
        template="plotly_dark",
        margin=dict(l=40, r=40, t=50, b=30),
    )
    fig.update_xaxes(nticks=10, row=2, col=1)
    fig.update_yaxes(title_text="價格", row=1, col=1)
    fig.update_yaxes(title_text="成交量", row=2, col=1)
    return fig

def plot_equity_curves(stock: str, curves_df, bench_df=None, show_benchmark: bool = True):
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.70, 0.30],
        subplot_titles=(f"{stock} 策略資金曲線（起點 = 100）", "回撤幅度 Drawdown (%)"),
    )

    palette = {
        "XGBoost": "#f59e0b",
        "LightGBM": "#38bdf8",
    }

    if curves_df is not None and not curves_df.empty:
        for model_name, grp in curves_df.groupby("模型"):
            grp = grp.sort_values("日期")
            color = palette.get(model_name, "#a78bfa")
            fig.add_trace(
                go.Scatter(
                    x=grp["日期"],
                    y=grp["資金指數"],
                    mode="lines+markers",
                    name=model_name,
                    line=dict(color=color, width=2.2),
                    marker=dict(size=4),
                ),
                row=1,
                col=1,
            )
            fig.add_trace(
                go.Scatter(
                    x=grp["日期"],
                    y=grp["回撤%"],
                    mode="lines",
                    name=f"{model_name} 回撤",
                    line=dict(color=color, width=1.4),
                    fill="tozeroy",
                    opacity=0.25,
                ),
                row=2,
                col=1,
            )

    if show_benchmark and bench_df is not None and not bench_df.empty:
        fig.add_trace(
            go.Scatter(
                x=bench_df["日期"],
                y=bench_df["資金指數"],
                mode="lines",
                name="買進持有(基準)",
                line=dict(color="#94a3b8", width=1.5, dash="dash"),
            ),
            row=1,
            col=1,
        )

    fig.update_layout(
        height=620,
        template="plotly_dark",
        hovermode="x unified",
        margin=dict(l=40, r=30, t=55, b=30),
    )
    fig.update_yaxes(title_text="資金指數", row=1, col=1)
    fig.update_yaxes(title_text="回撤 %", row=2, col=1)
    return fig

def plot_normalized_comparison(norm_df, title: str = "多股歸零疊加比較圖（起點 = 0%）"):
    fig = go.Figure()

    # 畫 0% 基準虛線
    fig.add_hline(
        y=0,
        line_dash="dash",
        line_color="#94a3b8",
        annotation_text="基準 0%",
        annotation_position="bottom right",
    )

    for col in norm_df.columns:
        last_val = norm_df[col].iloc[-1]
        fig.add_trace(
            go.Scatter(
                x=norm_df.index,
                y=norm_df[col],
                mode="lines",
                name=f"{col} ({last_val:+.2f}%)",
                line=dict(width=2.2),
                hovertemplate="%{x|%Y-%m-%d}<br><b>%{fullData.name}</b><br>累計報酬: %{y:+.2f}%<extra></extra>",
            )
        )

    fig.update_layout(
        title=title,
        xaxis_title="日期",
        yaxis_title="累計漲跌幅 (%)",
        height=520,
        template="plotly_dark",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=40, r=30, t=65, b=35),
    )
    return fig