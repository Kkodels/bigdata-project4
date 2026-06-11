import streamlit as st
import pandas as pd
import os
import plotly.express as px
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression

# Konfigurasi Halaman Streamlit
st.set_page_config(
    page_title="Smart Hospital Dashboard", 
    page_icon="🍀", 
    layout="wide", 
    initial_sidebar_state="expanded"
)

# --- Custom CSS for Modern UI ---
st.markdown("""
<style>
    /* Main background */
    .stApp {
        background-color: #f8f9fa;
    }
    
    /* Header styling */
    .main-header {
        font-family: 'Inter', sans-serif;
        font-weight: 800;
        color: #111827;
        text-align: center;
        padding-top: 1.5rem;
        padding-bottom: 0.25rem;
    }
    .sub-header {
        font-family: 'Inter', sans-serif;
        color: #6b7280;
        text-align: center;
        font-size: 1.15rem;
        margin-bottom: 2rem;
    }
    
    /* Custom Card Design for Metrics */
    div[data-testid="metric-container"] {
        background-color: #ffffff;
        border: 1px solid #e5e7eb;
        padding: 1.5rem;
        border-radius: 1rem;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05), 0 2px 4px -1px rgba(0, 0, 0, 0.03);
        transition: transform 0.2s ease-in-out;
    }
    div[data-testid="metric-container"]:hover {
        transform: translateY(-5px);
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.1), 0 4px 6px -2px rgba(0, 0, 0, 0.05);
    }
    
    /* Sidebar Styling */
    .css-1d391kg {
        background-color: #ffffff;
    }
    
    /* Separator */
    hr {
        border-color: #e5e7eb;
    }
</style>
""", unsafe_allow_html=True)

# --- Header ---
st.markdown('<h1 class="main-header">🍀 Smart Hospital Monitoring</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Real-time Patient Density & AI Prediction Dashboard</p>', unsafe_allow_html=True)
st.markdown("---")

script_dir = os.path.dirname(os.path.abspath(__file__))
output_base = os.path.join(script_dir, "output")

@st.cache_data
def load_data():
    try:
        total_df = pd.read_parquet(os.path.join(output_base, "patient_total"))
        time_df = pd.read_parquet(os.path.join(output_base, "patient_time"))
        ml_df = pd.read_parquet(os.path.join(output_base, "ml_data"))
        return total_df, time_df, ml_df
    except Exception as e:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

total_df, time_df, ml_df = load_data()

if total_df.empty or time_df.empty or ml_df.empty:
    st.error("⚠️ Data belum tersedia. Silakan jalankan script `main_uas_....py` terlebih dahulu untuk men-generate data.")
    st.stop()

# --- Sidebar ---
with st.sidebar:
    st.markdown("<h2 style='text-align: center;'>🍀 Menu</h2>", unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("### ⚙️ Filter Konfigurasi")
    rooms = total_df["room"].unique().tolist()
    selected_room = st.selectbox("🏥 Pilih Ruangan:", ["Semua Ruangan"] + rooms)
    
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### 🤖 Prediksi AI")
    input_hour = st.slider("Pilih Jam (0-23):", min_value=0, max_value=23, value=12, help="Pilih jam untuk memprediksi jumlah pasien di ruangan yang dipilih.")
    
    st.markdown("<br><br><br><br>", unsafe_allow_html=True)
    st.markdown("---")
    st.caption("🍀 *Smart Hospital System v2.0 Professional*")

# --- Filter Data ---
if selected_room != "Semua Ruangan":
    total_df_filtered = total_df[total_df["room"] == selected_room]
    time_df_filtered = time_df[time_df["room"] == selected_room]
    ml_df_filtered = ml_df[ml_df["room"] == selected_room]
else:
    total_df_filtered = total_df
    time_df_filtered = time_df
    ml_df_filtered = ml_df

# --- KPI Cards ---
st.markdown("### 📊 Key Performance Indicators")
col1, col2, col3 = st.columns(3)

with col1:
    total_patients = total_df_filtered["total_patient"].sum()
    st.metric(label="👥 Total Pasien Terpantau", value=f"{int(total_patients):,}")

with col2:
    if selected_room == "Semua Ruangan":
        st.metric(label="🏥 Ruangan Aktif", value=len(rooms))
    else:
        st.metric(label="📍 Ruangan Saat Ini", value=selected_room)

with col3:
    avg_patients = int(total_df_filtered["total_patient"].mean()) if not total_df_filtered.empty else 0
    st.metric(label="📈 Rata-rata Pasien/Ruangan", value=f"{avg_patients:,}")

st.markdown("<br>", unsafe_allow_html=True)

# --- Layout: Charts & ML ---
col_chart, col_ml = st.columns([3, 2])

# --- Grafik Tren Pasien ---
with col_chart:
    st.markdown("### 📈 Tren Kepadatan Pasien")
    st.caption("Data per 15 Menit berdasarkan rekaman sensor IoT.")
    
    if selected_room == "Semua Ruangan":
        trend_data = time_df_filtered.groupby("time_window")["total_patient"].sum().reset_index()
        color_seq = ["#10b981"] # Emerald
    else:
        trend_data = time_df_filtered.sort_values(by="time_window")
        color_seq = ["#3b82f6"] # Blue

    fig_trend = px.area(
        trend_data, 
        x="time_window", 
        y="total_patient", 
        markers=True,
        color_discrete_sequence=color_seq
    )
    
    fig_trend.update_layout(
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=20, r=20, t=20, b=20),
        xaxis_title="",
        yaxis_title="Jumlah Pasien",
        hovermode="x unified"
    )
    fig_trend.update_xaxes(showgrid=False)
    fig_trend.update_yaxes(showgrid=True, gridcolor="#e5e7eb")
    
    st.plotly_chart(fig_trend, use_container_width=True)

# --- Machine Learning Section ---
with col_ml:
    st.markdown("### 🤖 Prediksi Kepadatan")
    st.caption("Linear Regression Model untuk memprediksi jumlah pasien.")
    
    if selected_room == "Semua Ruangan":
        ml_train_data = ml_df_filtered.groupby("hour")["total_patient"].sum().reset_index()
    else:
        ml_train_data = ml_df_filtered

    if len(ml_train_data) >= 1:
        # Train Model
        X = ml_train_data[["hour"]]
        y = ml_train_data["total_patient"]
        model = LinearRegression()
        model.fit(X, y)
        
        # Predict based on user input
        predict_df = pd.DataFrame({"hour": [input_hour]})
        predicted_patients = int(max(0, model.predict(predict_df)[0]))
        
        # UI for Prediction Result
        st.success(f"**Hasil Prediksi:**  \nPada **jam {input_hour}:00**, diperkirakan ada **{predicted_patients} pasien** di {selected_room if selected_room != 'Semua Ruangan' else 'semua ruangan'}.")
        
        # Prediction Graph
        hours_range = pd.DataFrame({"hour": range(24)})
        hours_range["prediksi_pasien"] = model.predict(hours_range)
        hours_range["prediksi_pasien"] = hours_range["prediksi_pasien"].apply(lambda x: max(0, x))
        
        fig_ml = go.Figure()
        
        # Data Aktual
        fig_ml.add_trace(go.Scatter(
            x=ml_train_data["hour"], 
            y=ml_train_data["total_patient"],
            mode='markers',
            name='Data Aktual',
            marker=dict(color='#8b5cf6', size=10) # Violet
        ))
        
        # Garis Regresi
        fig_ml.add_trace(go.Scatter(
            x=hours_range["hour"], 
            y=hours_range["prediksi_pasien"],
            mode='lines',
            name='Garis Prediksi',
            line=dict(color='#ef4444', width=3, dash='dot') # Red
        ))
        
        # Highlight User Input
        fig_ml.add_trace(go.Scatter(
            x=[input_hour],
            y=[predicted_patients],
            mode='markers+text',
            name='Jam Terpilih',
            text=[f"{predicted_patients} Pasien"],
            textposition="top center",
            marker=dict(color='#f59e0b', size=14, symbol='star') # Amber
        ))
        
        fig_ml.update_layout(
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=20, r=20, t=30, b=20),
            xaxis_title="Jam",
            yaxis_title="Jumlah Pasien",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        fig_ml.update_xaxes(showgrid=False, tickmode='linear', tick0=0, dtick=4)
        fig_ml.update_yaxes(showgrid=True, gridcolor="#e5e7eb")
        
        st.plotly_chart(fig_ml, use_container_width=True)
    else:
        st.warning("Data terlalu sedikit untuk divisualisasikan oleh Machine Learning.")
