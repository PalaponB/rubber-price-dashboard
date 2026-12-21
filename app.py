from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="ราคายางพารา จ.สงขลา", page_icon="🌿", layout="wide")

# === ปุ่มสลับธีม สว่าง / มืด ===
dark_mode = st.sidebar.toggle("🌙 โหมดมืด (Dark Mode)", value=False)

if dark_mode:
    bg_color = "#0E1117"
    sidebar_bg = "#161B22"
    text_color = "#F0F6FC"
    heading_color = "#FFFFFF"
    card_bg = "#1E2530"
    border_color = "#30363D"
    input_bg = "#21262D"
    accent_color = "#4CAF50"
    plotly_template = "plotly_dark"
    chart_bg = "#0E1117"
    COLORS = {"cup_lump": "#66BB6A", "latex": "#26A69A", "scrap": "#D4E157"}
    forecast_color = "#FFB300"
else:
    bg_color = "#FFFFFF"
    sidebar_bg = "#EDF6EE"
    text_color = "#17351F"
    heading_color = "#17451F"
    card_bg = "#F4FAF4"
    border_color = "#C8E6C9"
    input_bg = "#FFFFFF"
    accent_color = "#2E7D32"
    plotly_template = "plotly_white"
    chart_bg = "#FFFFFF"
    COLORS = {"cup_lump": "#1B5E20", "latex": "#43A047", "scrap": "#8D9B2E"}
    forecast_color = "#E68A00"

NAMES = {"cup_lump": "ยางก้อนถ้วย", "latex": "น้ำยางสด", "scrap": "เศษยาง"}
PRICE = "price_thb_per_kg"

st.markdown(f"""
<style>
/* พื้นหลังหลักและตัวอักษรทั่วไป */
.stApp {{
    background-color: {bg_color} !important;
    color: {text_color} !important;
}}
h1, h2, h3, h4, h5, h6 {{
    color: {heading_color} !important;
}}
p, label, span, div {{
    color: {text_color};
}}

/* แถบด้านข้าง (Sidebar) */
[data-testid="stSidebar"] {{
    background-color: {sidebar_bg} !important;
    border-right: 1px solid {border_color};
}}
[data-testid="stSidebar"] * {{
    color: {text_color} !important;
}}

/* KPI Cards */
[data-testid="stMetric"] {{
    background-color: {card_bg} !important;
    border-left: 4px solid {accent_color};
    border-top: 1px solid {border_color};
    border-right: 1px solid {border_color};
    border-bottom: 1px solid {border_color};
    border-radius: 6px;
    padding: 10px 14px;
}}
[data-testid="stMetric"] * {{
    color: {text_color} !important;
}}

/* ช่องเลือกวันที่, Dropdown และ Input */
[data-baseweb="input"],
[data-baseweb="select"] > div,
.stDateInput input {{
    background-color: {input_bg} !important;
    color: {text_color} !important;
    border-color: {border_color} !important;
}}
[data-baseweb="select"] span,
.stDateInput input {{
    color: {text_color} !important;
}}

/* ป้าย Tag ชนิดยางที่เลือก */
[data-baseweb="tag"] {{
    background-color: {accent_color} !important;
}}
[data-baseweb="tag"] span {{
    color: #FFFFFF !important;
}}

/* Radio button และ Slider */
.stRadio label, .stRadio span, .stSlider label {{
    color: {text_color} !important;
}}

/* ปุ่มดาวน์โหลด CSV */
.stDownloadButton button {{
    background-color: {accent_color} !important;
    color: #FFFFFF !important;
    border: none !important;
}}
.stDownloadButton button * {{
    color: #FFFFFF !important;
}}
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_data():
    path = Path(__file__).parent / "rubber_price_processed.csv"
    df = pd.read_csv(path, encoding="utf-8-sig", parse_dates=["date"])
    return df.sort_values(["rubber_type", "date"]).reset_index(drop=True)


def style(fig):
    fig.update_layout(
        template=plotly_template,
        paper_bgcolor=chart_bg,
        plot_bgcolor=chart_bg,
        font_color=text_color,
        legend_title_text="",
        legend=dict(orientation="h", y=-0.2),
        margin=dict(l=10, r=10, t=30, b=10),
        yaxis_title="บาท/กก.",
        xaxis_title=None,
    )
    return fig


def show(fig):
    st.plotly_chart(style(fig), use_container_width=True, theme=None)


def fit_predict(y, x_new, method):
    """y = ราคาเรียงตามวันทำการ, x_new = ลำดับวันที่ต้องการพยากรณ์"""
    if method == "Naive":
        return np.full(len(x_new), y[-1])
    slope, intercept = np.polyfit(np.arange(len(y)), y, 1)
    return intercept + slope * np.asarray(x_new)


def backtest_mae(y, method):
    """ทดสอบทีละ 1 วันกับ 5 จุดสุดท้าย โดยใช้เฉพาะข้อมูลก่อนหน้า"""
    start = max(3, len(y) - 5)
    errors = [abs(fit_predict(y[:i], [i], method)[0] - y[i]) for i in range(start, len(y))]
    return float(np.mean(errors))


data = load_data()

st.sidebar.header("ตัวกรองข้อมูล")
first, last = data["date"].min().date(), data["date"].max().date()
dates = st.sidebar.date_input("ช่วงวันที่", (first, last), min_value=first, max_value=last)
types = st.sidebar.multiselect(
    "ชนิดยาง", list(NAMES), default=list(NAMES),
    format_func=lambda t: f"{NAMES[t]} ({t})"
)

st.title("การวิเคราะห์และพยากรณ์ราคายางพารา จ.สงขลา")

if len(dates) != 2:
    st.info("กรุณาเลือกทั้งวันเริ่มต้นและวันสิ้นสุด")
    st.stop()

mask = data["date"].between(pd.Timestamp(dates[0]), pd.Timestamp(dates[1]))
df = data[mask & data["rubber_type"].isin(types)]
if df.empty:
    st.warning("ไม่มีข้อมูลตามตัวกรอง ลองเลือกชนิดยางหรือขยายช่วงวันที่")
    st.stop()

st.caption(
    f"ข้อมูล {df['date'].min():%d/%m/%Y} ถึง {df['date'].max():%d/%m/%Y} "
    f"จำนวน {df['date'].nunique()} วันทำการ ที่มา: {', '.join(df['source'].unique())}"
)

# ---------- KPI ----------
for t, g in df.groupby("rubber_type"):
    st.subheader(NAMES[t])
    latest = g.iloc[-1]
    history = data[(data["rubber_type"] == t) & (data["date"] < latest["date"])]
    change = None
    if not history.empty:
        change = (latest[PRICE] / history.iloc[-1][PRICE] - 1) * 100
    cols = st.columns(5)
    cols[0].metric("ราคาล่าสุด (บาท/กก.)", f"{latest[PRICE]:.2f}")
    cols[1].metric("ราคาสูงสุด", f"{g[PRICE].max():.2f}")
    cols[2].metric("ราคาต่ำสุด", f"{g[PRICE].min():.2f}")
    cols[3].metric("ราคาเฉลี่ย", f"{g[PRICE].mean():.2f}")
    cols[4].metric("เปลี่ยนจากวันทำการก่อน", "-" if change is None else f"{change:+.2f}%")
st.caption("สูงสุด ต่ำสุด และเฉลี่ย คำนวณจากราคาเฉลี่ยรายวันในช่วงที่เลือก")

# ---------- กราฟแนวโน้ม ----------
st.header("ราคาจริงเทียบค่าเฉลี่ยเคลื่อนที่ 3 วัน")
fig = go.Figure()
for t, g in df.groupby("rubber_type"):
    fig.add_scatter(
        x=g["date"], y=g[PRICE], name=f"{NAMES[t]} ราคาจริง",
        mode="lines+markers", line=dict(color=COLORS[t])
    )
    fig.add_scatter(
        x=g["date"], y=g["moving_avg_3d"], name=f"{NAMES[t]} MA 3 วัน",
        mode="lines", line=dict(color=COLORS[t], dash="dot")
    )
fig.update_layout(hovermode="x unified")
show(fig)

# ---------- กราฟแท่ง ----------
st.header("ราคาเฉลี่ยของยางแต่ละชนิด")
avg = df.groupby("rubber_type", as_index=False)[PRICE].mean()
avg["ชนิดยาง"] = avg["rubber_type"].map(NAMES)
fig = px.bar(
    avg, x="ชนิดยาง", y=PRICE, color="rubber_type",
    color_discrete_map=COLORS, text_auto=".2f"
)
fig.update_layout(showlegend=False)
show(fig)

# ---------- พยากรณ์ ----------
st.header("พยากรณ์ราคาล่วงหน้าอย่างง่าย")
c1, c2, c3 = st.columns(3)
f_type = c1.selectbox("ชนิดยางที่พยากรณ์", types, format_func=NAMES.get)
method = c2.radio("วิธี", ["Naive", "Linear Regression"], horizontal=True)
horizon = c3.slider("จำนวนวันทำการล่วงหน้า", 1, 5, 3)

g = df[df["rubber_type"] == f_type]
if len(g) < 5:
    st.info("ต้องมีข้อมูลอย่างน้อย 5 วันทำการจึงจะพยากรณ์ได้ ลองขยายช่วงวันที่")
else:
    y = g[PRICE].to_numpy()
    pred = fit_predict(y, np.arange(len(y), len(y) + horizon), method)
    future = pd.bdate_range(g["date"].iloc[-1] + pd.Timedelta(days=1), periods=horizon)
    fig = go.Figure()
    fig.add_scatter(
        x=g["date"], y=y, name="ราคาจริง", mode="lines+markers",
        line=dict(color=COLORS[f_type])
    )
    fig.add_scatter(
        x=[g["date"].iloc[-1], *future], y=[y[-1], *pred],
        name=f"พยากรณ์ ({method})", mode="lines+markers",
        line=dict(color=forecast_color, dash="dash")
    )
    show(fig)
    st.dataframe(
        pd.DataFrame({
            "วันที่": future.strftime("%d/%m/%Y"),
            "ราคาพยากรณ์ (บาท/กก.)": pred.round(2),
        }),
        hide_index=True,
    )
    m1, m2 = st.columns(2)
    m1.metric("MAE ของ Naive (บาท/กก.)", f"{backtest_mae(y, 'Naive'):.2f}")
    m2.metric("MAE ของ Linear Regression", f"{backtest_mae(y, 'Linear Regression'):.2f}")

st.warning(
    "ข้อจำกัด: ชุดข้อมูลเต็มมีเพียง 17 วันทำการ (23 พ.ย. ถึง 18 ธ.ค. 2569) "
    "จึงใช้สาธิตวิธีการเท่านั้น ไม่ควรใช้ตัดสินใจซื้อขาย ไม่ครอบคลุมฤดูกาลหรือข่าวตลาด "
    "และวันที่พยากรณ์นับเฉพาะจันทร์ถึงศุกร์โดยไม่ได้หักวันหยุดราชการ"
)

# ---------- ตาราง ----------
st.header("ข้อมูลที่กรองแล้ว")
table = df.sort_values(["date", "rubber_type"], ascending=[False, True]).copy()
table["date"] = table["date"].dt.strftime("%Y-%m-%d")
st.dataframe(table, hide_index=True, use_container_width=True)
st.download_button(
    "ดาวน์โหลด CSV",
    table.to_csv(index=False).encode("utf-8-sig"),
    "rubber_price_filtered.csv",
    "text/csv",
)
