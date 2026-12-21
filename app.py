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
