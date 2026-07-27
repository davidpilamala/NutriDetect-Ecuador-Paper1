# ─────────────────────────────────────────────────────────────
# NutriScan Ecuador — End-user version
# More complete design without showing technical model terms
# Keeps the same .pkl files, scaler and encoders
# ─────────────────────────────────────────────────────────────

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import joblib
import numpy as np
from datetime import datetime

# ─── PAGE CONFIGURATION ─────────────────────────────
st.set_page_config(
    page_title="NutriScan Ecuador",
    page_icon="🩺",
    layout="wide"
)

# ─── LOAD MODELS ────────────────────────────────────
@st.cache_resource
def load_models():
    regressor  = joblib.load("modelos/mejor_regresor_fase1.pkl")
    classifier = joblib.load("modelos/mejor_clasificador_fase2b.pkl")
    scaler     = joblib.load("modelos/scaler.pkl")
    encoders   = joblib.load("modelos/encoders.pkl")
    return regressor, classifier, scaler, encoders

regressor, classifier, scaler, encoders = load_models()

# ─── MODEL VARIABLES ────────────────────────────────
FEATURES = [
    'edad_meses', 'edaddias', 'peso_kg', 'talla_cm', 'imc',
    'sexo', 'area', 'region', 'estrato',
    'control_prenatal', 'nro_controles', 'anio_encuesta'
]

CATEGORICAS = ['sexo', 'area', 'region', 'estrato', 'control_prenatal']

# ─── PREPROCESSING ────────────────────────────────────
def preprocess_input(edad_meses, peso_kg, talla_cm, sexo, area, region):
    edaddias = edad_meses * 30.4375
    imc = peso_kg / ((talla_cm / 100) ** 2)

    data = {
        'edad_meses': edad_meses,
        'edaddias': edaddias,
        'peso_kg': peso_kg,
        'talla_cm': talla_cm,
        'imc': imc,
        'sexo': sexo,
        'area': area,
        'region': region,

        # Internal variables required by the model.
        # They are not shown to the end user.
        'estrato': '2',
        'control_prenatal': 'Si',
        'nro_controles': 6,
        'anio_encuesta': 2023
    }

    df_input = pd.DataFrame([data])

    for col in CATEGORICAS:
        le = encoders[col]
        classes = set(le.classes_)
        df_input[col] = df_input[col].astype(str).map(
            lambda x: le.transform([x])[0] if x in classes else -1
        )

    X = scaler.transform(df_input[FEATURES].values)
    return X, imc

# ─── INTERPRETATION ──────────────────────────────────────
def estado_zscore(valor):
    if valor < -2:
        return "Low", "#dc2626", "🔴"
    if valor < -1:
        return "Mild risk", "#d97706", "🟡"
    return "Normal", "#059669", "🟢"

def resultado_final(haz, waz, whz, probabilidad, pred_clf):
    riesgo_por_zscore = haz < -2 or waz < -2 or whz < -2

    if pred_clf == 1 or riesgo_por_zscore:
        if probabilidad >= 0.70 or min(haz, waz, whz) < -3:
            return {
                "estado": "HIGH RISK",
                "subtitulo": "Possible high nutritional risk",
                "mensaje": "A professional nutritional assessment is recommended as soon as possible.",
                "color": "#dc2626",
                "icono": "🔴",
                "riesgo": "High",
                "control": "As soon as possible",
                "recomendaciones": [
                    "Visit a health center for a complete assessment.",
                    "Review weight, height and diet with a professional.",
                    "Maintain close nutritional follow-up."
                ]
            }

        return {
            "estado": "MODERATE RISK",
            "subtitulo": "Nutritional warning signs",
            "mensaje": "Follow-up and assessment by a health professional are recommended.",
            "color": "#d97706",
            "icono": "🟠",
            "riesgo": "Moderate",
            "control": "In the coming weeks",
            "recomendaciones": [
                "Monitor weight and height.",
                "Review the child’s eating habits.",
                "Repeat the assessment as indicated by a professional."
            ]
        }

    if probabilidad >= 0.35:
        return {
            "estado": "PREVENTIVE MONITORING",
            "subtitulo": "Acceptable general status with monitoring",
            "mensaje": "No malnutrition is detected, but preventive monitoring is recommended.",
            "color": "#ca8a04",
            "icono": "🟡",
            "riesgo": "Low with monitoring",
            "control": "3 months",
            "recomendaciones": [
                "Continue regular growth checkups.",
                "Maintain a varied and balanced diet.",
                "Repeat the assessment at the next checkup."
            ]
        }

    return {
        "estado": "NORMAL",
        "subtitulo": "Normal nutritional status",
        "mensaje": "The indicators are within acceptable ranges.",
        "color": "#059669",
        "icono": "🟢",
        "riesgo": "Very low",
        "control": "3 months",
        "recomendaciones": [
            "Continue regular growth and development monitoring.",
            "Maintain a balanced diet according to age.",
            "Perform a new assessment at the next checkup."
        ]
    }

def gauge_riesgo(probabilidad, color):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=probabilidad * 100,
        number={"suffix": "%", "font": {"size": 42, "color": color}},
        title={"text": "Risk probability", "font": {"size": 17, "color": "#0f172a"}},
        gauge={
            "axis": {
                "range": [0, 100],
                "tickwidth": 1,
                "tickcolor": "#94a3b8"
            },
            "bar": {"color": color},
            "bgcolor": "white",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 35], "color": "#dcfce7"},
                {"range": [35, 70], "color": "#fef3c7"},
                {"range": [70, 100], "color": "#fee2e2"}
            ],
            "threshold": {
                "line": {"color": "#111827", "width": 3},
                "thickness": 0.75,
                "value": probabilidad * 100
            }
        }
    ))

    fig.update_layout(
        height=260,
        margin=dict(l=20, r=20, t=45, b=10),
        paper_bgcolor="white"
    )
    return fig

def barra_zscore(valor, color):
    # Convierte Z-score de rango -3 a 3 en porcentaje visual.
    v = max(-3, min(3, valor))
    posicion = ((v + 3) / 6) * 100
    return f"""
    <div class="zbar-wrap">
        <div class="zbar">
            <div class="z-red left"></div>
            <div class="z-yellow"></div>
            <div class="z-green"></div>
            <div class="z-red right"></div>
            <div class="z-marker" style="left:{posicion}%; background:{color};"></div>
        </div>
        <div class="zscale">
            <span>-3</span><span>-2</span><span>0</span><span>2</span><span>3</span>
        </div>
    </div>
    """

# ─── STYLES ─────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');

    * { font-family: 'Inter', sans-serif; }

    .stApp { background: #f8fafc; }

    .block-container {
        max-width: 1320px;
        padding-top: 1rem;
        padding-left: 1.4rem;
        padding-right: 1.4rem;
    }

    header[data-testid="stHeader"] { background: #f8fafc; }

    section[data-testid="stSidebar"] {
        background: #ffffff;
        border-right: 1px solid #e2e8f0;
        width: 225px !important;
    }

    section[data-testid="stSidebar"] * { color: #0f172a !important; }

    .side-brand {
        padding: 0.4rem 0.2rem;
    }

    .side-title {
        font-size: 1.25rem;
        font-weight: 900;
        letter-spacing: -0.03em;
        color: #0f172a;
        margin-bottom: 0.3rem;
    }

    .side-text {
        color: #475569;
        font-size: 0.88rem;
        line-height: 1.45;
    }

    .side-note {
        background: #f0fdf4;
        border: 1px solid #bbf7d0;
        border-radius: 16px;
        padding: 0.85rem;
        margin-top: 1rem;
        color: #065f46;
        font-weight: 650;
        font-size: 0.82rem;
        line-height: 1.4;
    }

    .topbar {
        background: linear-gradient(135deg, #ffffff 0%, #ecfdf5 52%, #e0f2fe 100%);
        border: 1px solid #dbeafe;
        border-radius: 24px;
        padding: 1.3rem 1.5rem;
        margin-bottom: 1rem;
        box-shadow: 0 12px 34px rgba(15, 23, 42, 0.06);
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1rem;
    }

    .top-title {
        font-size: 2rem;
        font-weight: 900;
        color: #0f172a;
        letter-spacing: -0.04em;
        margin: 0;
    }

    .top-sub {
        color: #475569;
        margin-top: 0.25rem;
        font-size: 0.96rem;
    }

    .top-pill {
        background: #ffffffcc;
        border: 1px solid #bfdbfe;
        color: #075985;
        border-radius: 999px;
        padding: 0.55rem 0.85rem;
        font-size: 0.82rem;
        font-weight: 800;
        white-space: nowrap;
    }

    .card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 22px;
        padding: 1.2rem;
        margin-bottom: 1rem;
        box-shadow: 0 8px 26px rgba(15, 23, 42, 0.055);
    }

    .card-title {
        font-size: 1.05rem;
        font-weight: 900;
        color: #0f172a;
        margin-bottom: 0.2rem;
    }

    .card-subtitle {
        color: #64748b;
        font-size: 0.88rem;
        margin-bottom: 0.9rem;
    }

    .info-card {
        background: linear-gradient(135deg, #f0fdf4, #eff6ff);
        border: 1px solid #dbeafe;
        border-radius: 22px;
        padding: 1.2rem;
        min-height: 196px;
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.045);
    }

    .info-title {
        color: #047857;
        font-size: 1rem;
        font-weight: 900;
        margin-bottom: 0.5rem;
    }

    .info-text {
        color: #334155;
        font-size: 0.9rem;
        line-height: 1.6;
    }

    .result-strip {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 22px;
        padding: 0.9rem 1.2rem;
        margin-bottom: 1rem;
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.055);
    }

    .result-hero {
        color: white;
        border-radius: 22px;
        padding: 1.35rem;
        text-align: center;
        box-shadow: 0 14px 34px rgba(15, 23, 42, 0.16);
    }

    .result-hero h2 {
        color: white;
        font-size: 2.6rem;
        font-weight: 900;
        margin: 0;
        letter-spacing: -0.05em;
    }

    .result-hero p {
        color: white;
        margin: 0.35rem 0 0;
        font-size: 1rem;
        opacity: 0.95;
    }

    .zcard {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 20px;
        padding: 1rem;
        text-align: center;
        box-shadow: 0 8px 22px rgba(15, 23, 42, 0.045);
        min-height: 205px;
    }

    .zlabel {
        color: #0f172a;
        font-size: 0.95rem;
        font-weight: 900;
        margin-bottom: 0.1rem;
    }

    .zname {
        color: #64748b;
        font-size: 0.78rem;
        font-weight: 650;
        margin-bottom: 0.65rem;
    }

    .zvalue {
        font-size: 2.05rem;
        font-weight: 900;
        margin-top: 0.15rem;
    }

    .zstate {
        font-size: 0.82rem;
        font-weight: 800;
        margin-top: 0.1rem;
        margin-bottom: 0.7rem;
    }

    .zbar-wrap { margin-top: 0.65rem; }
    .zbar {
        height: 9px;
        width: 100%;
        border-radius: 999px;
        position: relative;
        display: flex;
        overflow: visible;
        background: #e2e8f0;
    }

    .z-red.left { background: #ef4444; width: 16.7%; border-radius: 999px 0 0 999px; }
    .z-yellow { background: #fbbf24; width: 16.7%; }
    .z-green { background: #86efac; width: 50%; }
    .z-red.right { background: #f87171; width: 16.6%; border-radius: 0 999px 999px 0; }

    .z-marker {
        position: absolute;
        top: -6px;
        width: 5px;
        height: 22px;
        border-radius: 999px;
        transform: translateX(-50%);
        box-shadow: 0 2px 5px rgba(15, 23, 42, 0.25);
    }

    .zscale {
        display: flex;
        justify-content: space-between;
        color: #64748b;
        font-size: 0.68rem;
        font-weight: 750;
        margin-top: 0.45rem;
    }

    .summary {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 16px;
        padding: 0.8rem;
        margin-bottom: 0.55rem;
    }

    .summary-label {
        color: #64748b;
        font-size: 0.7rem;
        font-weight: 900;
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }

    .summary-value {
        color: #0f172a;
        font-size: 0.98rem;
        font-weight: 850;
        margin-top: 0.2rem;
    }

    .recommendation {
        background: #f0fdf4;
        border: 1px solid #bbf7d0;
        border-left: 6px solid #059669;
        border-radius: 18px;
        padding: 1rem 1.15rem;
        color: #064e3b;
        font-weight: 650;
        line-height: 1.55;
    }

    .rec-item {
        margin-bottom: 0.35rem;
    }

    .next-control {
        background: #ffffff;
        border: 1px solid #dbeafe;
        border-radius: 16px;
        padding: 0.8rem;
        margin-top: 0.7rem;
        color: #0f172a;
        font-weight: 850;
    }

    .mini-grid {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 0.75rem;
        margin-top: 0.4rem;
    }

    .mini {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 16px;
        padding: 0.8rem;
        text-align: center;
    }

    .mini-label {
        color: #64748b;
        font-size: 0.7rem;
        font-weight: 900;
        text-transform: uppercase;
    }

    .mini-value {
        color: #0f172a;
        font-size: 1.05rem;
        font-weight: 900;
        margin-top: 0.15rem;
    }

    .warning {
        background: #eff6ff;
        border-top: 1px solid #bfdbfe;
        color: #1e40af;
        padding: 0.75rem 1rem;
        border-radius: 0 0 20px 20px;
        font-size: 0.82rem;
        font-weight: 650;
        margin-top: 0.7rem;
    }

    .stButton > button {
        background: linear-gradient(135deg, #059669, #0284c7);
        color: white !important;
        border: none;
        border-radius: 14px;
        height: 3rem;
        font-weight: 900;
        font-size: 1rem;
        margin-top: 0.4rem;
    }

    .stButton > button:hover {
        opacity: 0.96;
        transform: translateY(-1px);
    }

    div[data-testid="stNumberInput"] label,
    div[data-testid="stSelectbox"] label {
        font-weight: 800;
        color: #334155;
    }

    .footer {
        text-align: center;
        color: #94a3b8;
        font-size: 0.78rem;
        padding: 0.8rem 0 1rem;
    }
</style>
""", unsafe_allow_html=True)

# ─── SIMPLE SIDEBAR ──────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div class="side-brand">
        <div class="side-title">🩺 NutriScan Ecuador</div>
        <div class="side-text">
            Intelligent system for child nutritional assessment.
        </div>
        <div class="side-note">
            Support tool to guide growth checkups.
        </div>
    </div>
    """, unsafe_allow_html=True)

# ─── HEADER ──────────────────────────────────────────
fecha_actual = datetime.now().strftime("%d/%m/%Y")

st.markdown(f"""
<div class="topbar">
    <div>
        <div class="top-title">🩺 NutriScan Ecuador</div>
        <div class="top-sub">Fast and simple child nutritional assessment.</div>
    </div>
    <div class="top-pill">📅 Today: {fecha_actual}</div>
</div>
""", unsafe_allow_html=True)

# ─── INITIAL STATE ──────────────────────────────────────
if "prediccion" not in st.session_state:
    st.session_state.prediccion = None

# ─── FORM + INFO ───────────────────────────────────
form_col, info_col = st.columns([2.2, 0.85], gap="large")

with form_col:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="card-title">Child information</div>', unsafe_allow_html=True)
    st.markdown('<div class="card-subtitle">Complete the anthropometric and sociodemographic data.</div>', unsafe_allow_html=True)

    with st.form("form_evaluacion"):
        c1, c2, c3 = st.columns(3)
        edad_meses = c1.number_input("Age (months)", min_value=24, max_value=59, value=36)
        peso_kg = c2.number_input("Weight (kg)", min_value=5.0, max_value=30.0, value=13.0, step=0.1)
        talla_cm = c3.number_input("Height (cm)", min_value=68.0, max_value=120.0, value=90.0, step=0.1)

        c4, c5, c6 = st.columns(3)
        sexo = c4.selectbox("Sex", ["M", "F"], format_func=lambda x: "Male" if x == "M" else "Female")
        area_display = c5.selectbox("Area", ["Urban", "Rural"])
        region = c6.selectbox("Region", ["Sierra", "Costa", "Amazonia"])

        evaluar = st.form_submit_button("🔎 Assess nutritional status", use_container_width=True)

    st.markdown('</div>', unsafe_allow_html=True)

with info_col:
    st.markdown("""
    <div class="info-card">
        <div class="info-title">What do we assess?</div>
        <div class="info-text">
            The system estimates anthropometric indicators and calculates a nutritional
            risk probability to support child growth monitoring.
        </div>
        <br>
        <div style="font-size:3rem; text-align:center;">🛡️</div>
    </div>
    """, unsafe_allow_html=True)

# ─── PREDICTION ──────────────────────────────────────────
if evaluar:
    area_model = "Urbano" if area_display == "Urban" else "Rural"
    X, imc = preprocess_input(edad_meses, peso_kg, talla_cm, sexo, area_model, region)

    z_pred = regressor.predict(X)[0]
    haz = round(float(z_pred[0]), 2)
    waz = round(float(z_pred[1]), 2)
    whz = round(float(z_pred[2]), 2)

    X_clf = np.array([[haz, waz, whz]])
    pred_clf = int(classifier.predict(X_clf)[0])
    probabilidad = float(classifier.predict_proba(X_clf)[0][1])

    resultado = resultado_final(haz, waz, whz, probabilidad, pred_clf)

    st.session_state.prediccion = {
        "fecha": datetime.now().strftime("%d/%m/%Y %H:%M"),
        "edad_meses": edad_meses,
        "peso_kg": peso_kg,
        "talla_cm": talla_cm,
        "imc": round(imc, 2),
        "sexo": "Male" if sexo == "M" else "Female",
        "area": area_display,
        "region": region,
        "haz": haz,
        "waz": waz,
        "whz": whz,
        "probabilidad": probabilidad,
        "pred_clf": pred_clf,
        "resultado": resultado
    }

# ─── RESULTS ──────────────────────────────────────────
pred = st.session_state.prediccion

if pred is None:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.info("Complete the data and press **Assess nutritional status** to view the result.")
    st.markdown('</div>', unsafe_allow_html=True)

else:
    resultado = pred["resultado"]

    main_col, side_col = st.columns([1.55, 0.85], gap="large")

    with main_col:
        st.markdown('<div class="result-strip">', unsafe_allow_html=True)
        st.markdown(
            f"""
            <div class="result-hero" style="background: linear-gradient(135deg, {resultado['color']}, #0f172a);">
                <h2>{resultado['icono']} {resultado['estado']}</h2>
                <p><b>{resultado['subtitulo']}</b></p>
                <p>{resultado['mensaje']}</p>
            </div>
            """,
            unsafe_allow_html=True
        )
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="card-title">Anthropometric indicators</div>', unsafe_allow_html=True)
        z1, z2, z3 = st.columns(3)

        z_items = [
            (z1, "HAZ", "Height / Age", pred["haz"]),
            (z2, "WAZ", "Weight / Age", pred["waz"]),
            (z3, "WHZ", "Weight / Height", pred["whz"])
        ]

        for col, label, name, value in z_items:
            estado, color, icono = estado_zscore(value)
            with col:
                st.markdown(
                    f"""
                    <div class="zcard">
                        <div class="zlabel">{label}</div>
                        <div class="zname">{name}</div>
                        <div class="zvalue" style="color:{color};">{value:.2f}</div>
                        <div class="zstate" style="color:{color};">{icono} {estado}</div>
                        {barra_zscore(value, color)}
                    </div>
                    """,
                    unsafe_allow_html=True
                )

        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown("""
        <div class="card">
            <div class="mini-grid">
        """, unsafe_allow_html=True)

        st.markdown(
            f"""
            <div class="mini">
                <div class="mini-label">IMC</div>
                <div class="mini-value">{pred['imc']}</div>
            </div>
            <div class="mini">
                <div class="mini-label">Edad</div>
                <div class="mini-value">{pred['edad_meses']} meses</div>
            </div>
            <div class="mini">
                <div class="mini-label">Area</div>
                <div class="mini-value">{pred['area']}</div>
            </div>
            <div class="mini">
                <div class="mini-label">Date</div>
                <div class="mini-value">{pred['fecha']}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.markdown("""
            </div>
            <div class="warning">
                ℹ️ This tool provides support and does not replace the judgment of a health professional.
            </div>
        </div>
        """, unsafe_allow_html=True)

    with side_col:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="card-title">Probabilidad de riesgo</div>', unsafe_allow_html=True)
        st.plotly_chart(gauge_riesgo(pred["probabilidad"], resultado["color"]), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="card-title">Summary</div>', unsafe_allow_html=True)
        st.markdown(
            f"""
            <div class="summary">
                <div class="summary-label">Sex</div>
                <div class="summary-value">{pred['sexo']}</div>
            </div>
            <div class="summary">
                <div class="summary-label">Weight / Height</div>
                <div class="summary-value">{pred['peso_kg']} kg · {pred['talla_cm']} cm</div>
            </div>
            <div class="summary">
                <div class="summary-label">Region</div>
                <div class="summary-value">{pred['region']}</div>
            </div>
            <div class="summary">
                <div class="summary-label">Risk level</div>
                <div class="summary-value">{resultado['riesgo']}</div>
            </div>
            """,
            unsafe_allow_html=True
        )
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="card-title">Recommendation</div>', unsafe_allow_html=True)

        rec_html = "".join([f'<div class="rec-item">✅ {r}</div>' for r in resultado["recomendaciones"]])

        st.markdown(
            f"""
            <div class="recommendation">
                {rec_html}
            </div>
            <div class="next-control">
                📅 Suggested next checkup: {resultado['control']}
            </div>
            """,
            unsafe_allow_html=True
        )
        st.markdown('</div>', unsafe_allow_html=True)

# ─── FOOTER ───────────────────────────────────────
st.markdown("""
<div class="footer">
    NutriScan Ecuador · Child nutritional assessment system · ESPOCH Morona Santiago Campus
</div>
""", unsafe_allow_html=True)
