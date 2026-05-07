# DASHBOARD SCRIPT: Smart Retail Visitor Prediction System
# ===========================================================================

import streamlit as st
from pyspark.sql import SparkSession
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
from sklearn.linear_model import LinearRegression
import os
from datetime import datetime

# ==========================================
# 1. PAGE CONFIGURATION & PREMIUM STYLING
# ==========================================
st.set_page_config(page_title="Retail Analytics Executive", page_icon="📊", layout="wide", initial_sidebar_state="expanded")


st.markdown("""
    <style>
    /* Mengurangi margin atas agar layar lebih penuh */
    .block-container { padding-top: 1.5rem; padding-bottom: 1.5rem; }
    /* Styling judul utama */
    .main-title { font-size: 2.5rem; font-weight: 700; color: #0F172A; margin-bottom: 0px; }
    .sub-title { font-size: 1.1rem; color: #64748B; margin-bottom: 20px; }
    /* Styling untuk kartu metrik */
    div[data-testid="metric-container"] {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        padding: 15px 20px;
        border-radius: 10px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
    }
    </style>
""", unsafe_allow_html=True)

st.title("📊 Executive Retail Analytics")
st.markdown("#### Sistem Intelijen Kepadatan Pengunjung Berbasis Big Data & Machine Learning By Delfian")
st.markdown("---") 

# ==========================================
# 2. DYNAMIC PATH & SPARK INIT
# ==========================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

@st.cache_resource
def get_spark():
    return SparkSession.builder.appName("Dashboard_Retail_Ultimate").getOrCreate()

spark = get_spark()

# ==========================================
# 3. DATA LOADING & PREPROCESSING
# ==========================================
@st.cache_data
def load_data(folder_name):
    path = os.path.join(OUTPUT_DIR, folder_name)
    if not os.path.exists(path):
        st.error(f"🛑 Data {folder_name} tidak ditemukan. Silakan jalankan script PySpark Engine terlebih dahulu.")
        st.stop()
    return spark.read.parquet(path).toPandas()

with st.spinner("Menyinkronkan data dari Data Lake..."):
    pdf_total = load_data("visitor_total")
    pdf_time = load_data("visitor_time")
    pdf_ml = load_data("ml_visitor")

# Preprocessing waktu agar rapi
pdf_time["waktu_mulai"] = pdf_time["window"].apply(lambda x: x[0] if isinstance(x, tuple) else x.start)
pdf_time = pdf_time.sort_values("waktu_mulai")

# ==========================================
# 4. SIDEBAR - TACTICAL CONTROL PANEL
# ==========================================
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/2942/2942885.png", width=80)
    st.header("⚙️ Parameter Analisis")
    
    zones = pdf_total["zone"].unique()
    selected_zone = st.selectbox("Fokus Zona:", ["Semua Zona"] + list(zones))
    
    st.markdown("---")
    st.markdown("### 📡 Status Infrastruktur")
    st.success("PySpark Engine: Aktif")
    st.success("Parquet Storage: Sinkron")
    st.caption(f"Pembaruan Terakhir: {datetime.now().strftime('%H:%M:%S WIB')}")

# Logika Filter
if selected_zone == "Semua Zona":
    filtered_time = pdf_time
    total_vol = pdf_total["total_visitor"].sum()
else:
    filtered_time = pdf_time[pdf_time["zone"] == selected_zone]
    total_vol = pdf_total[pdf_total["zone"] == selected_zone]["total_visitor"].sum()

# ==========================================
# 5. HIGH-LEVEL KPI METRICS (Dengan Delta)
# ==========================================
# Menghitung estimasi perubahan (delta) untuk simulasi pergerakan ala ticker
avg_15m = filtered_time["total_visitor"].mean()
max_15m = filtered_time["total_visitor"].max()
latest_15m = filtered_time.iloc[-1]["total_visitor"] if not filtered_time.empty else 0
delta_val = latest_15m - avg_15m

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Total Volume Pengunjung", f"{int(total_vol):,}", "Akumulasi Harian")
with col2:
    st.metric("Rata-rata / 15 Menit", f"{int(avg_15m):,}", "Basis Baseline", delta_color="off")
with col3:
    st.metric("Pengunjung Saat Ini (Live)", f"{int(latest_15m):,}", f"{int(delta_val):,} vs Rata-rata")
with col4:
    st.metric("Puncak Kepadatan", f"{int(max_15m):,}", "Titik Resisten Tertinggi", delta_color="inverse")

st.markdown("<br>", unsafe_allow_html=True)

# ==========================================
# 6. MODUL DASHBOARD UTAMA
# ==========================================
tab1, tab2, tab3 = st.tabs(["📊 Analisis Kepadatan Real-Time", "🤖 Mesin Peramalan (Forecasting)", "🗃️ Audit Trail Data"])

# --- TAB 1: ADVANCED VISUALIZATION ---
with tab1:
    st.subheader(f"Pergerakan Volume Pengunjung: {selected_zone}")
    
    # Custom Plotly Figure untuk tampilan mewah
    fig = px.area(
        filtered_time, x="waktu_mulai", y="total_visitor", color="zone", 
        line_shape="spline", markers=True,
        color_discrete_sequence=px.colors.qualitative.Prism
    )
    
    fig.update_layout(
        hovermode="x unified",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        xaxis_title="Timeline Operasional",
        yaxis_title="Volume (Orang)",
        legend_title="Area",
        xaxis=dict(showgrid=False, zeroline=False),
        yaxis=dict(showgrid=True, gridcolor='#E2E8F0', zeroline=False),
        margin=dict(l=0, r=0, t=30, b=0)
    )
    
    # Menambahkan garis rata-rata (support line)
    fig.add_hline(y=avg_15m, line_dash="dot", annotation_text="Garis Rata-rata (Baseline)", annotation_position="bottom right")
    
    st.plotly_chart(fig, use_container_width=True)

# --- TAB 2: AI FORECASTING ENGINE ---
with tab2:
    st.subheader("Mesin Prediksi Linear Regression")
    st.markdown("Model dilatih menggunakan *historical data lake* untuk memetakan tren linear berdasarkan siklus per jam.")
    
    c_left, c_right = st.columns([1, 1.5])
    
    X = pdf_ml[["hour"]]
    y = pdf_ml["visitor_count"]
    model = LinearRegression()
    model.fit(X, y)
    
    with c_left:
        st.markdown("#### Konfigurasi Taktikal")
        st.info("Geser tuas di bawah ini untuk mengkalibrasi waktu prediksi.")
        target_hour = st.slider("Target Jam Operasional (00:00 - 23:00):", 0, 23, 16)
        
        # Eksekusi Prediksi
        pred_val = int(model.predict([[target_hour]])[0])
        
    with c_right:
        st.markdown("#### Hasil Eksekusi Model")
        st.metric(label=f"Proyeksi Pengunjung (Pukul {target_hour}:00)", value=f"{pred_val:,} Orang")
        
        st.markdown(f"""
        > **Rekomendasi Tindakan:** Berdasarkan perhitungan AI, kepadatan pada pukul {target_hour}:00 diproyeksikan berada di angka **{pred_val} pengunjung**. 
        Manajemen ritel direkomendasikan untuk menyesuaikan formasi staf keamanan dan memastikan sirkulasi udara (HVAC) beroperasi optimal pada jam tersebut.
        """)

# --- TAB 3: RAW DATA GRID ---
with tab3:
    st.subheader("Transkrip Data Pipeline")
    st.markdown("Representasi *DataFrame* dari file `.parquet` yang diproses oleh node Apache Spark.")
    
    st.dataframe(
        filtered_time[["waktu_mulai", "zone", "total_visitor"]].style.highlight_max(axis=0, color='#ffcccc'),
        use_container_width=True,
        hide_index=True
    )