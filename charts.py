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