"""
app.py -- Streamlit app for AQI Prediction (KNN Model)
"""
import streamlit as st
import pickle, numpy as np, pandas as pd, os
import plotly.express as px

st.set_page_config(page_title="AQI Predictor", page_icon="🌬️", layout="wide", initial_sidebar_state="expanded")

# --- Custom CSS ---
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;800&display=swap');
.stApp { font-family: 'Inter', sans-serif; }
.main-header { background: linear-gradient(135deg, #0f0c29, #302b63, #24243e); padding: 2.5rem 2rem; border-radius: 16px; margin-bottom: 2rem; text-align: center; box-shadow: 0 8px 32px rgba(0,0,0,0.3); }
.main-header h1 { color: #fff; font-size: 2.4rem; font-weight: 800; margin: 0; }
.main-header p { color: #a0aec0; font-size: 1.05rem; margin-top: 0.5rem; }
.pred-card { padding: 2rem; border-radius: 16px; text-align: center; box-shadow: 0 4px 24px rgba(0,0,0,0.15); margin: 1rem 0; }
.pred-high { background: linear-gradient(135deg, #e53e3e, #c53030); }
.pred-low { background: linear-gradient(135deg, #38a169, #2f855a); }
.pred-card h2 { color: #fff; font-size: 2.2rem; font-weight: 800; margin: 0; }
.pred-card p { color: rgba(255,255,255,0.85); font-size: 1rem; margin-top: 0.5rem; }
.mcard { background: linear-gradient(135deg, #1a1a2e, #16213e); padding: 1.5rem; border-radius: 12px; text-align: center; border: 1px solid rgba(255,255,255,0.08); }
.mcard h3 { color: #63b3ed; font-size: 0.85rem; font-weight: 500; text-transform: uppercase; letter-spacing: 1px; margin: 0 0 0.5rem 0; }
.mcard .val { color: #fff; font-size: 1.8rem; font-weight: 700; }
.info-box { background: linear-gradient(135deg, #1a1a2e, #16213e); border-left: 4px solid #63b3ed; padding: 1.2rem 1.5rem; border-radius: 0 12px 12px 0; margin: 1rem 0; color: #e2e8f0; }
section[data-testid="stSidebar"] { background: linear-gradient(180deg, #0f0c29, #1a1a2e); }
#MainMenu, footer, header { visibility: hidden; }
</style>""", unsafe_allow_html=True)

# --- Load Artifacts ---
BASE = os.path.dirname(os.path.abspath(__file__))

@st.cache_resource
def load_all():
    a = {}
    try:
        for k, f in [("model","aqi_model.pkl"),("scaler","scaler.pkl"),("feature_columns","feature_columns.pkl"),("features_to_scale","features_to_scale.pkl")]:
            a[k] = pickle.load(open(os.path.join(BASE, f), "rb"))
        a["loaded"] = True
    except Exception as e:
        a["loaded"] = False; a["error"] = str(e)
    return a

A = load_all()

# --- Header ---
st.markdown('<div class="main-header"><h1>🌬️ Delhi AQI Predictor</h1><p>Predictive Analytics for Air Quality Index Classification — Powered by KNN</p></div>', unsafe_allow_html=True)

if not A.get("loaded"):
    st.error(f"Error: {A.get('error','')}"); st.info("Run `python train_model.py` first."); st.stop()

# --- Sidebar ---
with st.sidebar:
    st.markdown("## ⚙️ Input Parameters"); st.markdown("---")
    st.markdown("### 🏭 Pollutant Levels")
    pm25 = st.slider("PM2.5 (µg/m³)", 5.0, 500.0, 80.0, 1.0)
    pm10 = st.slider("PM10 (µg/m³)", 10.0, 800.0, 150.0, 1.0)
    no2 = st.slider("NO₂ (µg/m³)", 2.0, 200.0, 40.0, 1.0)
    so2 = st.slider("SO₂ (µg/m³)", 1.0, 100.0, 15.0, 0.5)
    co = st.slider("CO (mg/m³)", 0.2, 10.0, 1.5, 0.1)
    ozone = st.slider("Ozone (µg/m³)", 5.0, 250.0, 50.0, 1.0)

# --- Predict ---
def predict(vals):
    model = A["model"]
    raw = pd.DataFrame([{"Date": vals["day"], "Month": vals["month"], "Year": vals["year"], "PM2.5": vals["pm25"], "PM10": vals["pm10"], "NO2": vals["no2"], "SO2": vals["so2"], "CO": vals["co"], "Ozone": vals["ozone"], "Holidays_Count": vals["holiday"]}])
    cols = [c for c in A["features_to_scale"] if c in raw.columns]
    raw[cols] = A["scaler"].transform(raw[cols])
    raw["PM_Combined_Impact"] = raw["PM2.5"] * raw["PM10"]
    raw["NO2_SO2_Ratio"] = raw["NO2"] / (raw["SO2"] + 1e-6)
    fc = [c for c in A["feature_columns"] if c in raw.columns]
    pred = model.predict(raw[fc])[0]
    prob = model.predict_proba(raw[fc])[0] if hasattr(model, "predict_proba") else None
    return pred, prob

from datetime import datetime
now = datetime.now()
vals = {"pm25":pm25,"pm10":pm10,"no2":no2,"so2":so2,"co":co,"ozone":ozone,"month":now.month,"year":now.year,"day":now.day,"holiday":0}

# --- Tabs ---
tab1, tab2 = st.tabs(["🔮 Prediction", "📊 Data Explorer"])

with tab1:
    pred, prob = predict(vals)
    c1,c2,c3 = st.columns([1,2,1])
    with c2:
        if pred == 1:
            st.markdown('<div class="pred-card pred-high"><h2>⚠️ HIGH AQI</h2><p>Air quality is <strong>Poor</strong>. Consider staying indoors and wearing a mask.</p></div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="pred-card pred-low"><h2>✅ LOW AQI</h2><p>Air quality is <strong>Good</strong>. Safe for outdoor activities.</p></div>', unsafe_allow_html=True)
    if prob is not None:
        st.markdown("")
        m1,m2,m3 = st.columns(3)
        with m1: st.markdown(f'<div class="mcard"><h3>Confidence</h3><div class="val">{max(prob)*100:.1f}%</div></div>', unsafe_allow_html=True)
        with m2: st.markdown(f'<div class="mcard"><h3>P(Low AQI)</h3><div class="val">{prob[0]*100:.1f}%</div></div>', unsafe_allow_html=True)
        with m3: st.markdown(f'<div class="mcard"><h3>P(High AQI)</h3><div class="val">{prob[1]*100:.1f}%</div></div>', unsafe_allow_html=True)
    st.markdown(""); st.markdown("### 🧪 Input Pollutant Profile")
    pdf = pd.DataFrame({"Pollutant":["PM2.5","PM10","NO₂","SO₂","CO×100","Ozone"],"Value":[pm25,pm10,no2,so2,co*100,ozone]})
    fig = px.bar(pdf, x="Pollutant", y="Value", color="Value", color_continuous_scale=["#38a169","#ecc94b","#e53e3e"], template="plotly_dark")
    fig.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", font=dict(family="Inter",color="#e2e8f0"), height=320, showlegend=False, coloraxis_showscale=False)
    fig.update_traces(marker_cornerradius=8)
    st.plotly_chart(fig, use_container_width=True)
    st.markdown('<div class="info-box"><strong>💡 How it works:</strong> The KNN model analyzes pollutant concentrations with temporal features to classify AQI as High (>100) or Low (≤100), using StandardScaler normalization and engineered features trained on historical Delhi data.</div>', unsafe_allow_html=True)

with tab2:
    edf = None
    cp = os.path.join(BASE, "final_dataset.csv")
    if os.path.exists(cp): edf = pd.read_csv(cp)
    if edf is not None:
        v1, v2 = st.columns(2)
        with v1:
            if "AQI" in edf.columns:
                st.markdown("#### 🌡️ AQI Distribution")
                fh = px.histogram(edf, x="AQI", nbins=40, color_discrete_sequence=["#6366f1"], template="plotly_dark")
                fh.add_vline(x=100, line_dash="dash", line_color="#e53e3e", annotation_text="Threshold=100")
                fh.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", font=dict(family="Inter",color="#e2e8f0"), height=350)
                st.plotly_chart(fh, use_container_width=True)
        with v2:
            nc = edf.select_dtypes(include=[np.number]).columns.tolist()
            if len(nc) > 1:
                st.markdown("#### 🔥 Correlation Heatmap")
                fi = px.imshow(edf[nc].corr(), text_auto=".2f", color_continuous_scale="RdBu_r", template="plotly_dark", aspect="auto")
                fi.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", font=dict(family="Inter",color="#e2e8f0",size=10), height=400)
                st.plotly_chart(fi, use_container_width=True)
        if "Month" in edf.columns and "AQI" in edf.columns:
            st.markdown("#### 📅 Monthly AQI Trends")
            mg = edf.groupby("Month")["AQI"].mean().reset_index()
            mn = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
            mg["MName"] = mg["Month"].apply(lambda x: mn[int(x)-1] if 1<=int(x)<=12 else str(x))
            fl = px.line(mg, x="MName", y="AQI", markers=True, template="plotly_dark", color_discrete_sequence=["#f6ad55"])
            fl.add_hline(y=100, line_dash="dash", line_color="#e53e3e")
            fl.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", font=dict(family="Inter",color="#e2e8f0"), height=320, xaxis_title="Month", yaxis_title="Avg AQI")
            st.plotly_chart(fl, use_container_width=True)

st.markdown("---")
st.markdown('<div style="text-align:center;color:#4a5568;font-size:0.85rem;padding:1rem">Built with Streamlit & Scikit-Learn | Delhi Air Quality Predictive Analytics | TYB18</div>', unsafe_allow_html=True)
