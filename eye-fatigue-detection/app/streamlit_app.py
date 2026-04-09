import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path
import os

# ─── Page Configuration ───
st.set_page_config(
    page_title="Eye Fatigue Detection | 眼疲労検出",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Resolve Paths ───
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "fatigue_model.pkl"
SCALER_PATH = BASE_DIR / "models" / "scaler.pkl"
DATA_PATH = BASE_DIR / "data" / "raw" / "eye_tracking_dataset.csv"

# ─── Load Model & Data ───
@st.cache_resource
def load_model():
    model = joblib.load(str(MODEL_PATH))
    scaler = joblib.load(str(SCALER_PATH))
    return model, scaler

@st.cache_data
def load_data():
    return pd.read_csv(str(DATA_PATH))

model, scaler = load_model()
df = load_data()

# ─── Bilingual i18n System ───
TRANSLATIONS = {
    "en": {
        "app_title": "Eye Tracking Fatigue Detection",
        "app_subtitle": "AI-Powered Cognitive Fatigue Analysis System",
        "app_tagline": "Monitor and predict fatigue levels using advanced eye-tracking biometrics and machine learning",
        "sidebar_title": "Control Panel",
        "sidebar_lang": "🌐 Language / 言語",
        "sidebar_nav": "Navigation",
        "nav_prediction": "🔮 Prediction",
        "nav_analytics": "📊 Analytics Dashboard",
        "nav_about": "ℹ️ About",
        "input_header": "Biometric Input Parameters",
        "input_desc": "Adjust the sliders to input the subject's biometric and eye-tracking measurements",
        "blink_rate": "Blink Rate",
        "blink_rate_unit": "blinks/min",
        "blink_rate_desc": "Number of eye blinks per minute",
        "pupil_diameter": "Pupil Diameter",
        "pupil_diameter_unit": "mm",
        "pupil_diameter_desc": "Average pupil diameter measurement",
        "fixation_duration": "Fixation Duration",
        "fixation_duration_unit": "ms",
        "fixation_duration_desc": "Duration of eye fixation on a point",
        "saccade_length": "Saccade Length",
        "saccade_length_unit": "deg",
        "saccade_length_desc": "Rapid eye movement distance",
        "reaction_time": "Reaction Time",
        "reaction_time_unit": "sec",
        "reaction_time_desc": "Response latency to stimuli",
        "sleep_hours": "Sleep Hours",
        "sleep_hours_unit": "hrs",
        "sleep_hours_desc": "Hours of sleep in last 24h",
        "stress_score": "Stress Score",
        "stress_score_unit": "/10",
        "stress_score_desc": "Self-reported stress level",
        "predict_btn": "🔍 Analyze Fatigue Level",
        "predicting": "Analyzing biometric data...",
        "result_title": "Diagnostic Result",
        "confidence": "Model Confidence",
        "recommendation": "Recommendation",
        "focused": "Focused",
        "focused_desc": "The subject is alert and fully concentrated. Cognitive performance is optimal.",
        "focused_rec": "Maintain current conditions. Ideal state for complex tasks.",
        "mild": "Mildly Fatigued",
        "mild_desc": "Early signs of cognitive fatigue detected. Attention may start declining.",
        "mild_rec": "Consider a 10-15 minute break. Light stretching and hydration recommended.",
        "high": "Highly Fatigued",
        "high_desc": "Significant fatigue detected. Cognitive performance is substantially impaired.",
        "high_rec": "Immediate rest required. Avoid critical tasks. Sleep recommended.",
        "analytics_title": "Analytics Dashboard",
        "analytics_desc": "Visual analysis of the dataset and model performance",
        "chart_dist": "Fatigue Level Distribution",
        "chart_feat": "Feature Importance Analysis",
        "chart_radar": "Input Parameters Radar",
        "chart_corr": "Feature Correlation Matrix",
        "about_title": "About This System",
        "about_p1": "This AI-powered system uses a Random Forest classifier trained on eye-tracking and biometric data to predict cognitive fatigue levels in real-time.",
        "about_p2": "The model analyzes 7 key biometric features to classify subjects into three fatigue states: Focused, Mildly Fatigued, and Highly Fatigued.",
        "about_tech": "Technology Stack",
        "about_model": "Model Information",
        "about_model_type": "Random Forest Classifier (100 estimators)",
        "about_features": "7 biometric features",
        "about_classes": "3 fatigue classes",
        "about_author": "Developed by Harshita Pahadia",
        "model_info": "Model Details",
        "model_type": "Random Forest Classifier",
        "model_est": "Estimators: 100",
        "model_feat": "Features: 7",
        "dataset_info": "Dataset: 200 samples",
        "footer": "Eye Tracking Fatigue Detection System • Built with Streamlit & Scikit-Learn",
        "fatigue_labels": {0: "Focused", 1: "Mildly Fatigued", 2: "Highly Fatigued"},
        "feature_names": {
            "blink_rate": "Blink Rate",
            "pupil_diameter": "Pupil Diameter",
            "fixation_duration": "Fixation Duration",
            "saccade_length": "Saccade Length",
            "reaction_time": "Reaction Time",
            "sleep_hours": "Sleep Hours",
            "stress_score": "Stress Score"
        }
    },
    "ja": {
        "app_title": "眼球追跡疲労検出システム",
        "app_subtitle": "AI駆動型 認知疲労分析システム",
        "app_tagline": "高度な眼球追跡バイオメトリクスと機械学習を用いて疲労レベルを監視・予測",
        "sidebar_title": "コントロールパネル",
        "sidebar_lang": "🌐 Language / 言語",
        "sidebar_nav": "ナビゲーション",
        "nav_prediction": "🔮 予測",
        "nav_analytics": "📊 分析ダッシュボード",
        "nav_about": "ℹ️ システム情報",
        "input_header": "バイオメトリック入力パラメータ",
        "input_desc": "スライダーを調整して被験者のバイオメトリクスと眼球追跡データを入力してください",
        "blink_rate": "瞬き率",
        "blink_rate_unit": "回/分",
        "blink_rate_desc": "1分あたりの瞬きの回数",
        "pupil_diameter": "瞳孔径",
        "pupil_diameter_unit": "mm",
        "pupil_diameter_desc": "平均瞳孔径の測定値",
        "fixation_duration": "固視持続時間",
        "fixation_duration_unit": "ms",
        "fixation_duration_desc": "一点への視線固定の持続時間",
        "saccade_length": "サッケード長",
        "saccade_length_unit": "度",
        "saccade_length_desc": "急速眼球運動の距離",
        "reaction_time": "反応時間",
        "reaction_time_unit": "秒",
        "reaction_time_desc": "刺激に対する反応の遅延",
        "sleep_hours": "睡眠時間",
        "sleep_hours_unit": "時間",
        "sleep_hours_desc": "過去24時間の睡眠時間",
        "stress_score": "ストレススコア",
        "stress_score_unit": "/10",
        "stress_score_desc": "自己申告のストレスレベル",
        "predict_btn": "🔍 疲労レベルを分析",
        "predicting": "バイオメトリックデータを分析中...",
        "result_title": "診断結果",
        "confidence": "モデル信頼度",
        "recommendation": "推奨事項",
        "focused": "集中状態",
        "focused_desc": "被験者は覚醒し、完全に集中しています。認知パフォーマンスは最適です。",
        "focused_rec": "現在の状態を維持してください。複雑なタスクに最適な状態です。",
        "mild": "軽度疲労",
        "mild_desc": "認知疲労の初期兆候が検出されました。注意力が低下し始める可能性があります。",
        "mild_rec": "10〜15分の休憩を検討してください。軽いストレッチと水分補給をお勧めします。",
        "high": "重度疲労",
        "high_desc": "重大な疲労が検出されました。認知パフォーマンスが著しく低下しています。",
        "high_rec": "即座の休息が必要です。重要なタスクを避けてください。睡眠を推奨します。",
        "analytics_title": "分析ダッシュボード",
        "analytics_desc": "データセットとモデルパフォーマンスの視覚分析",
        "chart_dist": "疲労レベル分布",
        "chart_feat": "特徴量重要度分析",
        "chart_radar": "入力パラメータレーダー",
        "chart_corr": "特徴量相関マトリックス",
        "about_title": "このシステムについて",
        "about_p1": "このAI駆動システムは、眼球追跡とバイオメトリックデータで訓練されたランダムフォレスト分類器を使用して、認知疲労レベルをリアルタイムで予測します。",
        "about_p2": "モデルは7つの主要なバイオメトリック特徴を分析し、被験者を3つの疲労状態に分類します：集中、軽度疲労、重度疲労。",
        "about_tech": "技術スタック",
        "about_model": "モデル情報",
        "about_model_type": "ランダムフォレスト分類器（100推定器）",
        "about_features": "7つのバイオメトリック特徴量",
        "about_classes": "3つの疲労クラス",
        "about_author": "開発者：Harshita Pahadia",
        "model_info": "モデル詳細",
        "model_type": "ランダムフォレスト分類器",
        "model_est": "推定器数: 100",
        "model_feat": "特徴量数: 7",
        "dataset_info": "データセット: 200サンプル",
        "footer": "眼球追跡疲労検出システム • Streamlit & Scikit-Learn で構築",
        "fatigue_labels": {0: "集中状態", 1: "軽度疲労", 2: "重度疲労"},
        "feature_names": {
            "blink_rate": "瞬き率",
            "pupil_diameter": "瞳孔径",
            "fixation_duration": "固視持続時間",
            "saccade_length": "サッケード長",
            "reaction_time": "反応時間",
            "sleep_hours": "睡眠時間",
            "stress_score": "ストレススコア"
        }
    }
}

def t(key):
    """Get translation for current language."""
    lang = st.session_state.get("lang", "en")
    return TRANSLATIONS[lang].get(key, key)


# ─── Premium CSS Theme ───
def inject_css():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&family=Noto+Sans+JP:wght@300;400;500;600;700&display=swap');

    /* ── Global Reset ── */
    .stApp {
        background: linear-gradient(135deg, #0a0e27 0%, #131842 40%, #0d1117 100%) !important;
        font-family: 'Inter', 'Noto Sans JP', sans-serif !important;
    }

    /* ── Hide default Streamlit elements ── */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    .stDeployButton {display: none;}

    /* ── Scrollbar ── */
    ::-webkit-scrollbar { width: 6px; }
    ::-webkit-scrollbar-track { background: #0a0e27; }
    ::-webkit-scrollbar-thumb { background: linear-gradient(180deg, #00d4ff, #7b2ff7); border-radius: 3px; }

    /* ── Sidebar ── */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0d1229 0%, #141832 50%, #0a0e27 100%) !important;
        border-right: 1px solid rgba(0, 212, 255, 0.15) !important;
    }
    section[data-testid="stSidebar"] .stMarkdown h1,
    section[data-testid="stSidebar"] .stMarkdown h2,
    section[data-testid="stSidebar"] .stMarkdown h3 {
        color: #00d4ff !important;
        font-family: 'Inter', 'Noto Sans JP', sans-serif !important;
    }
    section[data-testid="stSidebar"] .stMarkdown p,
    section[data-testid="stSidebar"] .stMarkdown span,
    section[data-testid="stSidebar"] .stMarkdown li {
        color: #a0aec0 !important;
    }

    /* ── Glass Card ── */
    .glass-card {
        background: rgba(20, 24, 50, 0.65);
        backdrop-filter: blur(20px);
        -webkit-backdrop-filter: blur(20px);
        border: 1px solid rgba(0, 212, 255, 0.12);
        border-radius: 20px;
        padding: 28px 32px;
        margin-bottom: 24px;
        transition: all 0.4s cubic-bezier(0.25, 0.8, 0.25, 1);
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3), inset 0 1px 0 rgba(255,255,255,0.05);
    }
    .glass-card:hover {
        border-color: rgba(0, 212, 255, 0.3);
        box-shadow: 0 12px 48px rgba(0, 212, 255, 0.08), inset 0 1px 0 rgba(255,255,255,0.08);
        transform: translateY(-2px);
    }

    /* ── Header ── */
    .hero-title {
        font-size: 2.8rem;
        font-weight: 800;
        background: linear-gradient(135deg, #00d4ff 0%, #7b2ff7 50%, #00ff88 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin-bottom: 4px;
        line-height: 1.15;
        letter-spacing: -0.02em;
        animation: fadeInUp 0.8s ease-out;
    }
    .hero-subtitle {
        font-size: 1.15rem;
        color: #7b8cab;
        font-weight: 400;
        margin-bottom: 6px;
        animation: fadeInUp 1s ease-out;
    }
    .hero-tagline {
        font-size: 0.92rem;
        color: #4a5568;
        font-weight: 300;
        animation: fadeInUp 1.2s ease-out;
    }

    /* ── Section Headers ── */
    .section-header {
        font-size: 1.5rem;
        font-weight: 700;
        color: #e0e6ed;
        margin-bottom: 8px;
        display: flex;
        align-items: center;
        gap: 10px;
    }
    .section-desc {
        font-size: 0.9rem;
        color: #5a6a85;
        margin-bottom: 20px;
    }

    /* ── Input Cards ── */
    .input-card {
        background: rgba(15, 19, 42, 0.7);
        backdrop-filter: blur(16px);
        border: 1px solid rgba(0, 212, 255, 0.08);
        border-radius: 16px;
        padding: 20px 24px;
        margin-bottom: 16px;
        transition: all 0.3s ease;
    }
    .input-card:hover {
        border-color: rgba(0, 212, 255, 0.25);
        background: rgba(15, 19, 42, 0.85);
    }
    .input-icon {
        font-size: 1.8rem;
        margin-bottom: 4px;
    }
    .input-label {
        font-size: 1rem;
        font-weight: 600;
        color: #e0e6ed;
        margin-bottom: 2px;
    }
    .input-unit {
        font-size: 0.75rem;
        color: #00d4ff;
        font-weight: 500;
        letter-spacing: 0.05em;
    }
    .input-desc {
        font-size: 0.78rem;
        color: #5a6a85;
        margin-top: 4px;
    }

    /* ── Result Cards ── */
    .result-card-focused {
        background: linear-gradient(135deg, rgba(0, 255, 136, 0.08), rgba(0, 212, 255, 0.05));
        border: 1px solid rgba(0, 255, 136, 0.3);
        border-radius: 20px;
        padding: 32px;
        text-align: center;
        animation: pulseGlow 2s ease-in-out infinite alternate;
    }
    .result-card-mild {
        background: linear-gradient(135deg, rgba(255, 167, 38, 0.08), rgba(255, 193, 7, 0.05));
        border: 1px solid rgba(255, 167, 38, 0.3);
        border-radius: 20px;
        padding: 32px;
        text-align: center;
        animation: pulseGlowAmber 2s ease-in-out infinite alternate;
    }
    .result-card-high {
        background: linear-gradient(135deg, rgba(255, 68, 68, 0.08), rgba(255, 23, 68, 0.05));
        border: 1px solid rgba(255, 68, 68, 0.3);
        border-radius: 20px;
        padding: 32px;
        text-align: center;
        animation: pulseGlowRed 2s ease-in-out infinite alternate;
    }
    .result-status {
        font-size: 2.2rem;
        font-weight: 800;
        margin: 12px 0 8px;
    }
    .result-status-focused { color: #00ff88; }
    .result-status-mild { color: #ffa726; }
    .result-status-high { color: #ff4444; }
    .result-desc {
        font-size: 0.95rem;
        color: #a0aec0;
        margin-bottom: 16px;
        line-height: 1.6;
    }
    .result-rec {
        background: rgba(0, 0, 0, 0.2);
        border-radius: 12px;
        padding: 16px 20px;
        font-size: 0.88rem;
        color: #7b8cab;
        line-height: 1.5;
    }
    .result-rec-title {
        font-weight: 600;
        color: #e0e6ed;
        margin-bottom: 6px;
        font-size: 0.9rem;
    }

    /* ── Metric Cards ── */
    .metric-row {
        display: flex;
        gap: 16px;
        margin-top: 20px;
    }
    .metric-card {
        flex: 1;
        background: rgba(10, 14, 39, 0.6);
        border: 1px solid rgba(0, 212, 255, 0.1);
        border-radius: 14px;
        padding: 16px 20px;
        text-align: center;
    }
    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #00d4ff;
    }
    .metric-label {
        font-size: 0.78rem;
        color: #5a6a85;
        margin-top: 4px;
        text-transform: uppercase;
        letter-spacing: 0.08em;
    }

    /* ── About Section ── */
    .tech-badge {
        display: inline-block;
        background: rgba(0, 212, 255, 0.1);
        border: 1px solid rgba(0, 212, 255, 0.2);
        border-radius: 20px;
        padding: 6px 16px;
        font-size: 0.82rem;
        color: #00d4ff;
        margin: 4px;
        font-weight: 500;
    }

    /* ── Footer ── */
    .custom-footer {
        text-align: center;
        padding: 32px 0 16px;
        color: #3a4560;
        font-size: 0.82rem;
        border-top: 1px solid rgba(0, 212, 255, 0.08);
        margin-top: 48px;
    }

    /* ── Status Indicator ── */
    .status-dot {
        display: inline-block;
        width: 8px;
        height: 8px;
        border-radius: 50%;
        margin-right: 8px;
        animation: blink 1.5s ease-in-out infinite;
    }
    .status-dot-green { background: #00ff88; box-shadow: 0 0 8px rgba(0,255,136,0.5); }
    .status-dot-amber { background: #ffa726; box-shadow: 0 0 8px rgba(255,167,38,0.5); }
    .status-dot-red { background: #ff4444; box-shadow: 0 0 8px rgba(255,68,68,0.5); }

    /* ── Divider ── */
    .gradient-divider {
        height: 2px;
        background: linear-gradient(90deg, transparent, #00d4ff, #7b2ff7, transparent);
        border: none;
        margin: 32px 0;
        border-radius: 1px;
    }

    /* ── Animations ── */
    @keyframes fadeInUp {
        from { opacity: 0; transform: translateY(24px); }
        to { opacity: 1; transform: translateY(0); }
    }
    @keyframes pulseGlow {
        from { box-shadow: 0 0 20px rgba(0, 255, 136, 0.05); }
        to { box-shadow: 0 0 40px rgba(0, 255, 136, 0.12); }
    }
    @keyframes pulseGlowAmber {
        from { box-shadow: 0 0 20px rgba(255, 167, 38, 0.05); }
        to { box-shadow: 0 0 40px rgba(255, 167, 38, 0.12); }
    }
    @keyframes pulseGlowRed {
        from { box-shadow: 0 0 20px rgba(255, 68, 68, 0.05); }
        to { box-shadow: 0 0 40px rgba(255, 68, 68, 0.12); }
    }
    @keyframes blink {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.3; }
    }

    /* ── Slider Styling ── */
    .stSlider > div > div > div > div {
        background: linear-gradient(90deg, #00d4ff, #7b2ff7) !important;
    }
    .stSlider > div > div > div > div > div {
        background: #00d4ff !important;
        border: 2px solid #0a0e27 !important;
    }

    /* ── Button Styling ── */
    .stButton > button {
        background: linear-gradient(135deg, #00d4ff 0%, #7b2ff7 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 14px !important;
        padding: 14px 48px !important;
        font-size: 1.05rem !important;
        font-weight: 600 !important;
        letter-spacing: 0.02em !important;
        transition: all 0.3s cubic-bezier(0.25, 0.8, 0.25, 1) !important;
        box-shadow: 0 4px 20px rgba(0, 212, 255, 0.25) !important;
        width: 100% !important;
    }
    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 32px rgba(0, 212, 255, 0.4) !important;
    }
    .stButton > button:active {
        transform: translateY(0px) !important;
    }

    /* ── Radio Buttons ── */
    .stRadio > div {
        gap: 4px !important;
    }
    .stRadio > div > label {
        background: rgba(15, 19, 42, 0.6) !important;
        border: 1px solid rgba(0, 212, 255, 0.1) !important;
        border-radius: 12px !important;
        padding: 10px 16px !important;
        transition: all 0.2s ease !important;
    }
    .stRadio > div > label:hover {
        border-color: rgba(0, 212, 255, 0.3) !important;
        background: rgba(0, 212, 255, 0.05) !important;
    }

    /* ── Plotly Chart Container ── */
    .stPlotlyChart {
        border-radius: 16px;
        overflow: hidden;
    }

    /* ── Select Box ── */
    .stSelectbox > div > div {
        background: rgba(15, 19, 42, 0.8) !important;
        border: 1px solid rgba(0, 212, 255, 0.15) !important;
        border-radius: 12px !important;
        color: #e0e6ed !important;
    }
    </style>
    """, unsafe_allow_html=True)


# ─── Plotly Theme Defaults ───
PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(10,14,39,0.4)",
    font=dict(family="Inter, Noto Sans JP, sans-serif", color="#a0aec0", size=12),
    margin=dict(l=40, r=40, t=50, b=40),
    xaxis=dict(gridcolor="rgba(0,212,255,0.06)", zerolinecolor="rgba(0,212,255,0.06)"),
    yaxis=dict(gridcolor="rgba(0,212,255,0.06)", zerolinecolor="rgba(0,212,255,0.06)"),
)

FATIGUE_COLORS = {0: "#00ff88", 1: "#ffa726", 2: "#ff4444"}
FATIGUE_COLORS_LIST = ["#00ff88", "#ffa726", "#ff4444"]


# ─── Initialize Session State ───
if "lang" not in st.session_state:
    st.session_state.lang = "en"

inject_css()

# ─── Sidebar ───
with st.sidebar:
    st.markdown("""
    <div style="text-align:center; margin-bottom:8px;">
        <span style="font-size:3rem;">👁️</span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(f"### {t('sidebar_title')}")
    st.markdown('<div class="gradient-divider" style="margin:12px 0 20px;"></div>', unsafe_allow_html=True)

    # Language Toggle
    st.markdown(f"**{t('sidebar_lang')}**")
    lang_choice = st.selectbox(
        "lang_select",
        options=["English", "日本語"],
        index=0 if st.session_state.lang == "en" else 1,
        label_visibility="collapsed"
    )
    new_lang = "en" if lang_choice == "English" else "ja"
    if new_lang != st.session_state.lang:
        st.session_state.lang = new_lang
        st.rerun()

    st.markdown('<div class="gradient-divider" style="margin:16px 0;"></div>', unsafe_allow_html=True)

    # Navigation
    st.markdown(f"**{t('sidebar_nav')}**")
    page = st.radio(
        "nav_radio",
        options=[t("nav_prediction"), t("nav_analytics"), t("nav_about")],
        label_visibility="collapsed"
    )

    st.markdown('<div class="gradient-divider" style="margin:16px 0;"></div>', unsafe_allow_html=True)

    # Model Info
    st.markdown(f"**{t('model_info')}**")
    st.markdown(f"""
    <div class="input-card" style="font-size:0.82rem;">
        <div><span class="status-dot status-dot-green"></span> {t('model_type')}</div>
        <div style="color:#5a6a85; margin-top:8px;">• {t('model_est')}</div>
        <div style="color:#5a6a85;">• {t('model_feat')}</div>
        <div style="color:#5a6a85;">• {t('dataset_info')}</div>
    </div>
    """, unsafe_allow_html=True)


# ─── Header ───
st.markdown(f"""
<div class="glass-card" style="text-align:center; padding:40px 32px 32px;">
    <div style="font-size:3.5rem; margin-bottom:8px;">👁️‍🗨️</div>
    <div class="hero-title">{t('app_title')}</div>
    <div class="hero-subtitle">{t('app_subtitle')}</div>
    <div class="hero-tagline">{t('app_tagline')}</div>
</div>
""", unsafe_allow_html=True)

st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)


# ───────────────────────────────────────
#  🔮 PREDICTION PAGE
# ───────────────────────────────────────
if page == t("nav_prediction"):
    # Input Section
    st.markdown(f"""
    <div class="section-header">🎛️ {t('input_header')}</div>
    <div class="section-desc">{t('input_desc')}</div>
    """, unsafe_allow_html=True)

    INPUT_CONFIG = [
        ("blink_rate", "👁️", 0, 50, 20, 1),
        ("pupil_diameter", "🔵", 1.0, 8.0, 3.5, 0.1),
        ("fixation_duration", "🎯", 50, 500, 200, 10),
        ("saccade_length", "↔️", 1, 50, 15, 1),
        ("reaction_time", "⚡", 0.1, 5.0, 1.0, 0.1),
        ("sleep_hours", "🌙", 0, 12, 7, 1),
        ("stress_score", "💢", 1, 10, 5, 1),
    ]

    values = {}
    col1, col2 = st.columns(2)

    for i, (key, icon, min_v, max_v, default_v, step_v) in enumerate(INPUT_CONFIG):
        target_col = col1 if i % 2 == 0 else col2
        with target_col:
            st.markdown(f"""
            <div class="input-card">
                <div class="input-icon">{icon}</div>
                <div style="display:flex; align-items:baseline; gap:8px;">
                    <span class="input-label">{t(key)}</span>
                    <span class="input-unit">{t(key + '_unit')}</span>
                </div>
                <div class="input-desc">{t(key + '_desc')}</div>
            </div>
            """, unsafe_allow_html=True)
            values[key] = st.slider(
                label=t(key),
                min_value=min_v,
                max_value=max_v,
                value=default_v,
                step=step_v,
                label_visibility="collapsed",
                key=f"slider_{key}"
            )

    st.markdown("<br>", unsafe_allow_html=True)

    # Predict Button
    if st.button(t("predict_btn"), use_container_width=True):
        with st.spinner(t("predicting")):
            import time
            time.sleep(0.8)  # Slight delay for effect

            input_data = pd.DataFrame([[
                values["blink_rate"],
                values["pupil_diameter"],
                values["fixation_duration"],
                values["saccade_length"],
                values["reaction_time"],
                values["sleep_hours"],
                values["stress_score"]
            ]])

            scaled_data = scaler.transform(input_data)
            prediction = model.predict(scaled_data)[0]
            probabilities = model.predict_proba(scaled_data)[0]

        # Result Display
        if prediction == 0:
            card_class = "result-card-focused"
            status_class = "result-status-focused"
            status_text = t("focused")
            desc_text = t("focused_desc")
            rec_text = t("focused_rec")
            result_icon = "✅"
            dot_class = "status-dot-green"
        elif prediction == 1:
            card_class = "result-card-mild"
            status_class = "result-status-mild"
            status_text = t("mild")
            desc_text = t("mild_desc")
            rec_text = t("mild_rec")
            result_icon = "⚠️"
            dot_class = "status-dot-amber"
        else:
            card_class = "result-card-high"
            status_class = "result-status-high"
            status_text = t("high")
            desc_text = t("high_desc")
            rec_text = t("high_rec")
            result_icon = "🔴"
            dot_class = "status-dot-red"

        st.markdown(f"""
        <div class="{card_class}">
            <div style="font-size:3.5rem;">{result_icon}</div>
            <div style="font-size:0.9rem; color:#5a6a85; text-transform:uppercase; letter-spacing:0.1em; margin-top:8px;">
                {t('result_title')}
            </div>
            <div class="result-status {status_class}">
                <span class="status-dot {dot_class}"></span>{status_text}
            </div>
            <div class="result-desc">{desc_text}</div>
            <div class="result-rec">
                <div class="result-rec-title">💡 {t('recommendation')}</div>
                {rec_text}
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Confidence Gauge
        st.markdown("<br>", unsafe_allow_html=True)
        conf_col1, conf_col2 = st.columns([1, 1])

        with conf_col1:
            max_prob = max(probabilities) * 100
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number+delta",
                value=max_prob,
                number={"suffix": "%", "font": {"size": 42, "color": "#e0e6ed"}},
                title={"text": t("confidence"), "font": {"size": 16, "color": "#7b8cab"}},
                gauge={
                    "axis": {"range": [0, 100], "tickcolor": "#3a4560"},
                    "bar": {"color": FATIGUE_COLORS.get(prediction, "#00d4ff")},
                    "bgcolor": "rgba(10,14,39,0.6)",
                    "borderwidth": 0,
                    "steps": [
                        {"range": [0, 33], "color": "rgba(0,255,136,0.08)"},
                        {"range": [33, 66], "color": "rgba(255,167,38,0.08)"},
                        {"range": [66, 100], "color": "rgba(255,68,68,0.08)"},
                    ],
                }
            ))
            fig_gauge.update_layout(
                **PLOTLY_LAYOUT,
                height=280,
            )
            st.plotly_chart(fig_gauge, use_container_width=True)

        with conf_col2:
            # Radar chart of user input
            feature_keys = ["blink_rate", "pupil_diameter", "fixation_duration",
                          "saccade_length", "reaction_time", "sleep_hours", "stress_score"]
            max_vals = [50, 8, 500, 50, 5, 12, 10]
            normalized = [values[k] / mx for k, mx in zip(feature_keys, max_vals)]
            labels = [t("feature_names").get(k, k) for k in feature_keys]

            fig_radar = go.Figure()
            fig_radar.add_trace(go.Scatterpolar(
                r=normalized + [normalized[0]],
                theta=labels + [labels[0]],
                fill='toself',
                fillcolor='rgba(0, 212, 255, 0.12)',
                line=dict(color='#00d4ff', width=2),
                marker=dict(size=6, color='#00d4ff'),
                name=t("chart_radar")
            ))
            fig_radar.update_layout(
                **PLOTLY_LAYOUT,
                height=280,
                polar=dict(
                    bgcolor="rgba(10,14,39,0.3)",
                    radialaxis=dict(
                        visible=True,
                        range=[0, 1],
                        gridcolor="rgba(0,212,255,0.08)",
                        tickfont=dict(size=9, color="#3a4560"),
                    ),
                    angularaxis=dict(
                        gridcolor="rgba(0,212,255,0.08)",
                        tickfont=dict(size=10, color="#7b8cab"),
                    ),
                ),
                showlegend=False,
                title=dict(text=t("chart_radar"), font=dict(size=14, color="#7b8cab")),
            )
            st.plotly_chart(fig_radar, use_container_width=True)

        # Class Probability Bars
        st.markdown(f"""
        <div class="metric-row">
            <div class="metric-card">
                <div class="metric-value" style="color:#00ff88;">{probabilities[0]*100:.1f}%</div>
                <div class="metric-label">{t('fatigue_labels')[0]}</div>
            </div>
            <div class="metric-card">
                <div class="metric-value" style="color:#ffa726;">{probabilities[1]*100:.1f}%</div>
                <div class="metric-label">{t('fatigue_labels')[1]}</div>
            </div>
            <div class="metric-card">
                <div class="metric-value" style="color:#ff4444;">{probabilities[2]*100:.1f}%</div>
                <div class="metric-label">{t('fatigue_labels')[2]}</div>
            </div>
        </div>
        """, unsafe_allow_html=True)


# ───────────────────────────────────────
#  📊 ANALYTICS PAGE
# ───────────────────────────────────────
elif page == t("nav_analytics"):
    st.markdown(f"""
    <div class="section-header">📊 {t('analytics_title')}</div>
    <div class="section-desc">{t('analytics_desc')}</div>
    """, unsafe_allow_html=True)

    chart_col1, chart_col2 = st.columns(2)

    # ── Fatigue Distribution ──
    with chart_col1:
        st.markdown(f'<div class="glass-card">', unsafe_allow_html=True)
        dist = df['fatigue_level'].value_counts().sort_index()
        fig_dist = go.Figure()
        for level in [0, 1, 2]:
            count = dist.get(level, 0)
            fig_dist.add_trace(go.Bar(
                x=[t("fatigue_labels")[level]],
                y=[count],
                marker_color=FATIGUE_COLORS[level],
                marker_line=dict(width=0),
                opacity=0.85,
                name=t("fatigue_labels")[level],
                text=[count],
                textposition="auto",
                textfont=dict(size=14, color="#e0e6ed"),
            ))
        fig_dist.update_layout(
            **PLOTLY_LAYOUT,
            title=dict(text=t("chart_dist"), font=dict(size=16, color="#e0e6ed")),
            height=380,
            showlegend=False,
            bargap=0.35,
        )
        st.plotly_chart(fig_dist, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    # ── Feature Importance ──
    with chart_col2:
        st.markdown(f'<div class="glass-card">', unsafe_allow_html=True)
        importances = model.feature_importances_
        feature_cols = [c for c in df.columns if c != 'fatigue_level']
        feat_labels = [t("feature_names").get(c, c) for c in feature_cols]
        sorted_idx = np.argsort(importances)

        fig_feat = go.Figure()
        fig_feat.add_trace(go.Bar(
            x=importances[sorted_idx],
            y=[feat_labels[i] for i in sorted_idx],
            orientation='h',
            marker=dict(
                color=importances[sorted_idx],
                colorscale=[[0, "#7b2ff7"], [0.5, "#00d4ff"], [1, "#00ff88"]],
            ),
            text=[f"{v:.3f}" for v in importances[sorted_idx]],
            textposition="auto",
            textfont=dict(size=11, color="#e0e6ed"),
        ))
        fig_feat.update_layout(
            **PLOTLY_LAYOUT,
            title=dict(text=t("chart_feat"), font=dict(size=16, color="#e0e6ed")),
            height=380,
            showlegend=False,
        )
        st.plotly_chart(fig_feat, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    # ── Correlation Heatmap ──
    st.markdown(f'<div class="glass-card">', unsafe_allow_html=True)
    corr = df.corr()
    corr_labels = [t("feature_names").get(c, c) if c != "fatigue_level" else (t("fatigue_labels")[0].split("/")[0] if "/" in t("fatigue_labels").get(0, "") else c) for c in corr.columns]
    # For the fatigue_level column, use a combined label
    corr_display = []
    for c in corr.columns:
        if c in t("feature_names"):
            corr_display.append(t("feature_names")[c])
        elif c == "fatigue_level":
            corr_display.append("Fatigue Level" if st.session_state.lang == "en" else "疲労レベル")
        else:
            corr_display.append(c)

    fig_corr = go.Figure(data=go.Heatmap(
        z=corr.values,
        x=corr_display,
        y=corr_display,
        colorscale=[[0, "#7b2ff7"], [0.5, "#0a0e27"], [1, "#00d4ff"]],
        zmin=-1, zmax=1,
        text=np.round(corr.values, 2),
        texttemplate="%{text}",
        textfont=dict(size=10, color="#e0e6ed"),
    ))
    corr_layout = {k: v for k, v in PLOTLY_LAYOUT.items() if k not in ("xaxis", "yaxis")}
    fig_corr.update_layout(
        **corr_layout,
        title=dict(text=t("chart_corr"), font=dict(size=16, color="#e0e6ed")),
        height=500,
        xaxis=dict(tickangle=-45, tickfont=dict(size=10), gridcolor="rgba(0,212,255,0.06)"),
        yaxis=dict(tickfont=dict(size=10), gridcolor="rgba(0,212,255,0.06)"),
    )
    st.plotly_chart(fig_corr, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

    # ── Scatter Plot: Sleep vs Stress ──
    st.markdown(f'<div class="glass-card">', unsafe_allow_html=True)
    scatter_col1, scatter_col2 = st.columns(2)

    with scatter_col1:
        fig_scatter = go.Figure()
        for level in [0, 1, 2]:
            subset = df[df['fatigue_level'] == level]
            fig_scatter.add_trace(go.Scatter(
                x=subset['sleep_hours'],
                y=subset['stress_score'],
                mode='markers',
                marker=dict(
                    color=FATIGUE_COLORS[level],
                    size=10,
                    opacity=0.7,
                    line=dict(width=1, color='rgba(255,255,255,0.2)')
                ),
                name=t("fatigue_labels")[level],
            ))
        sleep_label = t("feature_names").get("sleep_hours", "Sleep Hours")
        stress_label = t("feature_names").get("stress_score", "Stress Score")
        fig_scatter.update_layout(
            **PLOTLY_LAYOUT,
            title=dict(text=f"{sleep_label} vs {stress_label}", font=dict(size=14, color="#e0e6ed")),
            height=350,
            xaxis_title=sleep_label,
            yaxis_title=stress_label,
            legend=dict(font=dict(size=11)),
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

    with scatter_col2:
        fig_box = go.Figure()
        for level in [0, 1, 2]:
            subset = df[df['fatigue_level'] == level]
            fig_box.add_trace(go.Box(
                y=subset['reaction_time'],
                name=t("fatigue_labels")[level],
                marker_color=FATIGUE_COLORS[level],
                line=dict(color=FATIGUE_COLORS[level]),
                fillcolor=f"rgba({int(FATIGUE_COLORS[level][1:3],16)},{int(FATIGUE_COLORS[level][3:5],16)},{int(FATIGUE_COLORS[level][5:7],16)},0.15)",
            ))
        reaction_label = t("feature_names").get("reaction_time", "Reaction Time")
        fig_box.update_layout(
            **PLOTLY_LAYOUT,
            title=dict(text=f"{reaction_label} — Distribution", font=dict(size=14, color="#e0e6ed")),
            height=350,
            showlegend=False,
            yaxis_title=reaction_label,
        )
        st.plotly_chart(fig_box, use_container_width=True)

    st.markdown('</div>', unsafe_allow_html=True)


# ───────────────────────────────────────
#  ℹ️ ABOUT PAGE
# ───────────────────────────────────────
elif page == t("nav_about"):
    st.markdown(f"""
    <div class="section-header">ℹ️ {t('about_title')}</div>
    """, unsafe_allow_html=True)

    st.markdown(f"""
    <div class="glass-card">
        <p style="color:#a0aec0; font-size:1rem; line-height:1.8;">
            {t('about_p1')}
        </p>
        <p style="color:#a0aec0; font-size:1rem; line-height:1.8;">
            {t('about_p2')}
        </p>
    </div>
    """, unsafe_allow_html=True)

    about_col1, about_col2 = st.columns(2)

    with about_col1:
        st.markdown(f"""
        <div class="glass-card">
            <div class="section-header" style="font-size:1.2rem;">🛠️ {t('about_tech')}</div>
            <div style="margin-top:16px;">
                <span class="tech-badge">Python</span>
                <span class="tech-badge">Scikit-Learn</span>
                <span class="tech-badge">Streamlit</span>
                <span class="tech-badge">Plotly</span>
                <span class="tech-badge">Pandas</span>
                <span class="tech-badge">NumPy</span>
                <span class="tech-badge">Random Forest</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with about_col2:
        st.markdown(f"""
        <div class="glass-card">
            <div class="section-header" style="font-size:1.2rem;">🧠 {t('about_model')}</div>
            <div style="margin-top:16px; color:#a0aec0; line-height:2;">
                <div>• {t('about_model_type')}</div>
                <div>• {t('about_features')}</div>
                <div>• {t('about_classes')}</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown(f"""
    <div class="glass-card" style="text-align:center;">
        <div style="font-size:1.5rem; margin-bottom:8px;">👩‍💻</div>
        <div style="color:#e0e6ed; font-size:1.1rem; font-weight:600;">{t('about_author')}</div>
    </div>
    """, unsafe_allow_html=True)


# ─── Footer ───
st.markdown(f"""
<div class="custom-footer">
    {t('footer')}<br>
    <span style="color:#1a2035;">© 2026</span>
</div>
""", unsafe_allow_html=True)
