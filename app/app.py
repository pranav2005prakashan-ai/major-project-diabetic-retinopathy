"""
app.py  —  RetinaScan AI  |  Professional Medical AI Platform
Ultra-premium design: particles, glassmorphism, neon accents, scan animations.
Enhanced with batch upload, synthetic demo scans, TTA, session history & model evaluation.
Run: streamlit run app/app.py
"""

import os, sys, time
import numpy as np
import pandas as pd
import cv2
import streamlit as st
from PIL import Image
import tensorflow as tf

# ─────────────────────────────────────────────────────────────────
# Page config (MUST be the very first Streamlit call)
# ─────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="RetinaScan AI — DR Detection",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded"
)

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.preprocess import crop_image_from_gray, ben_graham_preprocessing
from src.gradcam import GradCAM, GRADE_LABELS

# ─────────────────────────────────────────────────────────────────
# Constants & Model paths
# ─────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "saved_models", "efficientnet_final.h5")
V2_MODEL_PATH = os.path.join(BASE_DIR, "models", "saved_models", "efficientnet_v2_best.h5")
V2_MODEL_ALT_PATH = os.path.join(BASE_DIR, "models", "efficientnet_v2_best.h5")
EVAL_DIR = os.path.join(BASE_DIR, "models", "evaluation")
MODELS_DIR = os.path.join(BASE_DIR, "models")

IMAGE_SIZE = 224

DR_INFO = {
    0: {"name":"No Diabetic Retinopathy","color":"#00e5a0","glow":"#00e5a044",
        "emoji":"✅","severity":"None","desc":"No signs of DR detected. Your retina appears healthy.",
        "action":"Routine annual screening recommended.","grade_color":"#00e5a0","bg":"rgba(0,229,160,0.06)"},
    1: {"name":"Mild NPDR","color":"#ffd60a","glow":"#ffd60a44",
        "emoji":"🟡","severity":"Mild","desc":"Microaneurysms present. Early-stage diabetic changes.",
        "action":"Follow-up in 9–12 months. Optimize blood sugar control.","grade_color":"#ffd60a","bg":"rgba(255,214,10,0.06)"},
    2: {"name":"Moderate NPDR","color":"#ff6b35","glow":"#ff6b3544",
        "emoji":"🟠","severity":"Moderate","desc":"Hemorrhages and exudates visible. Moderate vascular damage.",
        "action":"Ophthalmologist visit within 3–6 months.","grade_color":"#ff6b35","bg":"rgba(255,107,53,0.06)"},
    3: {"name":"Severe NPDR","color":"#ff2d55","glow":"#ff2d5544",
        "emoji":"🔴","severity":"Severe","desc":"Extensive hemorrhages and venous beading. High conversion risk.",
        "action":"Urgent referral — ophthalmologist within 1 month!","grade_color":"#ff2d55","bg":"rgba(255,45,85,0.06)"},
    4: {"name":"Proliferative DR","color":"#bf5af2","glow":"#bf5af244",
        "emoji":"🟣","severity":"Critical","desc":"Neovascularization / vitreous hemorrhage. Sight-threatening.",
        "action":"IMMEDIATE specialist visit required!","grade_color":"#bf5af2","bg":"rgba(191,90,242,0.06)"},
}

COLORS = ["#00e5a0","#ffd60a","#ff6b35","#ff2d55","#bf5af2"]
LABELS = ["No DR","Mild","Moderate","Severe","Proliferative"]
CLASS_NAMES = ["No DR (Grade 0)", "Mild NPDR (Grade 1)", "Moderate NPDR (Grade 2)", "Severe NPDR (Grade 3)", "Proliferative DR (Grade 4)"]

# ─────────────────────────────────────────────────────────────────
# FULL CSS — Ultra-premium design with additions for new features
# ─────────────────────────────────────────────────────────────────
def inject_css():
    st.markdown("""
    <style>
    /* ══════════════ FONTS ══════════════ */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&family=Space+Grotesk:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

    /* ══════════════ ROOT VARS ══════════════ */
    :root {
        --bg-primary: #020817;
        --bg-secondary: #040d21;
        --bg-card: rgba(8, 20, 50, 0.7);
        --bg-glass: rgba(255, 255, 255, 0.03);
        --border: rgba(255, 255, 255, 0.06);
        --border-glow: rgba(56, 189, 248, 0.3);
        --text-primary: #e2e8f0;
        --text-secondary: #64748b;
        --text-muted: #334155;
        --accent: #38bdf8;
        --accent-glow: rgba(56, 189, 248, 0.2);
        --neon-blue: #00d4ff;
        --neon-green: #00e5a0;
        --neon-purple: #bf5af2;
        --warn-yellow: #ffd60a;
        --alert-red: #ff2d55;
    }

    /* ══════════════ BASE ══════════════ */
    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, sans-serif;
        color: var(--text-primary);
    }
    .stApp {
        background: var(--bg-primary);
        background-image:
            radial-gradient(ellipse 80% 50% at 50% -20%, rgba(56,189,248,0.08), transparent),
            radial-gradient(ellipse 50% 80% at 80% 50%, rgba(191,90,242,0.05), transparent),
            radial-gradient(ellipse 60% 60% at 20% 80%, rgba(0,229,160,0.04), transparent);
        min-height: 100vh;
    }

    /* ══════════════ HIDE STREAMLIT UI ══════════════ */
    #MainMenu, footer, header { visibility: hidden; }
    .block-container {
        padding-top: 0.5rem !important;
        padding-bottom: 2rem !important;
        max-width: 1400px;
    }

    /* ══════════════ SCROLLBAR ══════════════ */
    ::-webkit-scrollbar { width: 4px; height: 4px; }
    ::-webkit-scrollbar-track { background: var(--bg-primary); }
    ::-webkit-scrollbar-thumb { background: var(--text-muted); border-radius: 2px; }
    ::-webkit-scrollbar-thumb:hover { background: var(--accent); }

    /* ══════════════ SIDEBAR ══════════════ */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #020c1e 0%, #030f26 100%);
        border-right: 1px solid var(--border);
        backdrop-filter: blur(20px);
    }
    [data-testid="stSidebar"] * { color: var(--text-primary) !important; }
    [data-testid="stSidebar"] .stMarkdown { color: var(--text-secondary) !important; }

    /* ══════════════ PARTICLES BG CANVAS ══════════════ */
    #particles-bg {
        position: fixed;
        top: 0; left: 0;
        width: 100%; height: 100%;
        pointer-events: none;
        z-index: 0;
        opacity: 0.4;
    }

    /* ══════════════ HERO ══════════════ */
    .hero-wrapper {
        position: relative;
        margin-bottom: 1.5rem;
        animation: heroFadeIn 1s ease both;
    }
    @keyframes heroFadeIn {
        from { opacity: 0; transform: translateY(-30px); }
        to   { opacity: 1; transform: translateY(0); }
    }
    .hero-card {
        background: linear-gradient(135deg,
            rgba(8,20,50,0.9) 0%,
            rgba(5,15,40,0.95) 50%,
            rgba(8,20,50,0.9) 100%);
        border: 1px solid var(--border);
        border-radius: 24px;
        padding: 2.5rem 3rem;
        position: relative;
        overflow: hidden;
        backdrop-filter: blur(40px);
    }
    .hero-card::before {
        content: '';
        position: absolute;
        inset: 0;
        border-radius: 24px;
        padding: 1px;
        background: linear-gradient(135deg, rgba(56,189,248,0.3), transparent 40%, rgba(191,90,242,0.2) 100%);
        -webkit-mask: linear-gradient(#fff 0 0) content-box, linear-gradient(#fff 0 0);
        mask: linear-gradient(#fff 0 0) content-box, linear-gradient(#fff 0 0);
        -webkit-mask-composite: xor;
        mask-composite: exclude;
        pointer-events: none;
    }
    .hero-card::after {
        content: '';
        position: absolute;
        top: -100px; right: -100px;
        width: 400px; height: 400px;
        background: radial-gradient(circle, rgba(56,189,248,0.08) 0%, transparent 70%);
        border-radius: 50%;
        pointer-events: none;
    }
    .hero-eyebrow {
        display: inline-flex;
        align-items: center;
        gap: 0.5rem;
        background: rgba(56,189,248,0.08);
        border: 1px solid rgba(56,189,248,0.2);
        border-radius: 100px;
        padding: 0.3rem 1rem;
        font-size: 0.75rem;
        font-weight: 600;
        color: var(--accent);
        letter-spacing: 1.5px;
        text-transform: uppercase;
        margin-bottom: 1rem;
        position: relative;
    }
    .hero-eyebrow::before {
        content: '';
        width: 6px; height: 6px;
        background: var(--neon-green);
        border-radius: 50%;
        box-shadow: 0 0 8px var(--neon-green);
        animation: blink 2s ease infinite;
    }
    @keyframes blink {
        0%,100% { opacity: 1; }
        50% { opacity: 0.3; }
    }
    .hero-title {
        font-family: 'Space Grotesk', sans-serif;
        font-size: clamp(2rem, 4vw, 3.2rem);
        font-weight: 700;
        line-height: 1.1;
        margin: 0 0 0.8rem;
        position: relative;
    }
    .hero-title .word-ai {
        background: linear-gradient(135deg, #38bdf8 0%, #818cf8 50%, #bf5af2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    .hero-subtitle {
        color: var(--text-secondary);
        font-size: 1rem;
        line-height: 1.6;
        max-width: 580px;
        position: relative;
    }
    .hero-tags {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
        margin-top: 1.5rem;
        position: relative;
    }
    .hero-tag {
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 8px;
        padding: 0.35rem 0.9rem;
        font-size: 0.78rem;
        font-weight: 500;
        color: #94a3b8;
        transition: all 0.3s;
    }
    .hero-tag:hover {
        background: rgba(56,189,248,0.08);
        border-color: rgba(56,189,248,0.3);
        color: var(--accent);
    }

    /* ══════════════ SCAN ANIMATION ══════════════ */
    .scan-anim-container {
        position: absolute;
        right: 3rem; top: 50%;
        transform: translateY(-50%);
        width: 160px; height: 160px;
        display: flex;
        align-items: center;
        justify-content: center;
    }
    .scan-ring {
        position: absolute;
        border-radius: 50%;
        border: 1px solid;
        animation: ringPulse 3s ease-in-out infinite;
    }
    .scan-ring-1 { width: 160px; height: 160px; border-color: rgba(56,189,248,0.15); animation-delay: 0s; }
    .scan-ring-2 { width: 120px; height: 120px; border-color: rgba(56,189,248,0.25); animation-delay: 0.5s; }
    .scan-ring-3 { width: 80px; height: 80px; border-color: rgba(56,189,248,0.4); animation-delay: 1s; }
    @keyframes ringPulse {
        0%, 100% { transform: scale(1); opacity: 0.6; }
        50% { transform: scale(1.08); opacity: 1; }
    }
    .scan-eye {
        font-size: 2.5rem;
        position: relative;
        z-index: 2;
        filter: drop-shadow(0 0 20px rgba(56,189,248,0.6));
        animation: eyeFloat 4s ease-in-out infinite;
    }
    @keyframes eyeFloat {
        0%,100% { transform: translateY(0); }
        50% { transform: translateY(-6px); }
    }
    .scan-line {
        position: absolute;
        width: 100%;
        height: 2px;
        background: linear-gradient(90deg, transparent 0%, rgba(56,189,248,0.8) 50%, transparent 100%);
        animation: scanLine 2.5s linear infinite;
        border-radius: 1px;
        box-shadow: 0 0 10px rgba(56,189,248,0.5);
    }
    @keyframes scanLine {
        0%   { top: 10%; opacity: 0; }
        10%  { opacity: 1; }
        90%  { opacity: 1; }
        100% { top: 90%; opacity: 0; }
    }

    /* ══════════════ STAT CARDS ══════════════ */
    .stats-row {
        display: grid;
        grid-template-columns: repeat(5, 1fr);
        gap: 0.75rem;
        margin-bottom: 1.5rem;
        animation: fadeUp 0.8s ease 0.2s both;
    }
    @keyframes fadeUp {
        from { opacity: 0; transform: translateY(24px); }
        to   { opacity: 1; transform: translateY(0); }
    }
    .stat-card {
        background: var(--bg-card);
        border: 1px solid var(--border);
        border-radius: 16px;
        padding: 1.2rem 1rem;
        text-align: center;
        position: relative;
        overflow: hidden;
        transition: all 0.4s cubic-bezier(0.175,0.885,0.32,1.275);
        cursor: default;
        backdrop-filter: blur(20px);
    }
    .stat-card::before {
        content: '';
        position: absolute;
        top: 0; left: 0; right: 0;
        height: 2px;
        background: var(--bar-color, linear-gradient(90deg, #38bdf8, #818cf8));
        opacity: 0.8;
    }
    .stat-card::after {
        content: '';
        position: absolute;
        inset: 0;
        background: radial-gradient(ellipse at 50% 0%, var(--glow-color, rgba(56,189,248,0.05)), transparent 70%);
        opacity: 0;
        transition: opacity 0.3s;
    }
    .stat-card:hover {
        transform: translateY(-6px) scale(1.02);
        border-color: rgba(56,189,248,0.3);
        box-shadow: 0 20px 40px rgba(0,0,0,0.4), 0 0 30px var(--glow-color, rgba(56,189,248,0.1));
    }
    .stat-card:hover::after { opacity: 1; }
    .stat-value {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.7rem;
        font-weight: 700;
        color: var(--val-color, var(--accent));
        line-height: 1;
        position: relative;
        z-index: 1;
    }
    .stat-label {
        font-size: 0.7rem;
        font-weight: 600;
        color: var(--text-muted);
        text-transform: uppercase;
        letter-spacing: 0.8px;
        margin-top: 0.4rem;
        position: relative;
        z-index: 1;
    }

    /* ══════════════ TABS ══════════════ */
    .stTabs [data-baseweb="tab-list"] {
        background: rgba(8,20,50,0.6);
        border-radius: 14px;
        padding: 0.4rem;
        gap: 0.2rem;
        border: 1px solid var(--border);
        backdrop-filter: blur(20px);
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 10px !important;
        color: var(--text-secondary) !important;
        font-weight: 500 !important;
        font-size: 0.88rem !important;
        padding: 0.55rem 1.4rem !important;
        transition: all 0.25s ease !important;
        background: transparent !important;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, rgba(56,189,248,0.15), rgba(129,140,248,0.15)) !important;
        color: var(--accent) !important;
        border: 1px solid rgba(56,189,248,0.2) !important;
    }
    .stTabs [data-baseweb="tab-panel"] { padding-top: 1.5rem; }

    /* ══════════════ FILE UPLOADER ══════════════ */
    [data-testid="stFileUploader"] { background: transparent !important; }
    [data-testid="stFileUploader"] > div {
        background: rgba(8,20,50,0.5) !important;
        border: 2px dashed rgba(56,189,248,0.2) !important;
        border-radius: 16px !important;
        color: var(--text-secondary) !important;
        transition: all 0.3s !important;
    }
    [data-testid="stFileUploader"] > div:hover {
        border-color: rgba(56,189,248,0.5) !important;
        background: rgba(56,189,248,0.04) !important;
    }

    /* ══════════════ UPLOAD ZONE ══════════════ */
    .upload-hero {
        text-align: center;
        padding: 3.5rem 2rem;
        background: linear-gradient(135deg, rgba(8,20,50,0.4), rgba(5,15,38,0.6));
        border: 1px solid rgba(56,189,248,0.1);
        border-radius: 20px;
        margin: 1rem 0;
        position: relative;
        overflow: hidden;
        animation: borderPulse 4s ease infinite;
    }
    @keyframes borderPulse {
        0%,100% { border-color: rgba(56,189,248,0.1); }
        50% { border-color: rgba(56,189,248,0.25); box-shadow: 0 0 30px rgba(56,189,248,0.05); }
    }
    .upload-icon-big {
        font-size: 4rem;
        display: block;
        margin: 0 auto 1rem;
        animation: iconFloat 3s ease-in-out infinite;
        filter: drop-shadow(0 0 20px rgba(56,189,248,0.3));
    }
    @keyframes iconFloat {
        0%,100% { transform: translateY(0) rotate(0deg); }
        50% { transform: translateY(-10px) rotate(5deg); }
    }
    .upload-title { font-size: 1.1rem; font-weight: 600; color: var(--text-primary); margin-bottom: 0.4rem; }
    .upload-sub { font-size: 0.85rem; color: var(--text-muted); }

    /* ══════════════ SECTION HEADERS ══════════════ */
    .sec-hdr {
        display: flex;
        align-items: center;
        gap: 0.7rem;
        margin: 1.8rem 0 1rem;
        padding-bottom: 0.7rem;
        border-bottom: 1px solid var(--border);
    }
    .sec-hdr-icon {
        width: 34px; height: 34px;
        background: linear-gradient(135deg, rgba(56,189,248,0.15), rgba(129,140,248,0.15));
        border: 1px solid rgba(56,189,248,0.2);
        border-radius: 10px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1rem;
    }
    .sec-hdr h3 {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1rem;
        font-weight: 600;
        color: var(--text-primary);
        margin: 0;
        letter-spacing: 0.2px;
    }

    /* ══════════════ IMAGE DISPLAY CARDS ══════════════ */
    .img-display-card {
        background: var(--bg-card);
        border: 1px solid var(--border);
        border-radius: 16px;
        padding: 1rem 1rem 0.8rem;
        text-align: center;
        transition: all 0.4s cubic-bezier(0.175,0.885,0.32,1.275);
        overflow: hidden;
        backdrop-filter: blur(20px);
    }
    .img-display-card:hover {
        border-color: rgba(56,189,248,0.25);
        transform: translateY(-4px);
        box-shadow: 0 16px 40px rgba(0,0,0,0.3), 0 0 20px rgba(56,189,248,0.08);
    }
    .img-display-label {
        font-size: 0.73rem;
        font-weight: 700;
        letter-spacing: 1.2px;
        text-transform: uppercase;
        color: var(--text-muted);
        margin-bottom: 0.7rem;
        display: flex;
        align-items: center;
        justify-content: center;
        gap: 0.4rem;
    }

    /* ══════════════ RESULT AREA ══════════════ */
    .result-card {
        border-radius: 20px;
        padding: 2rem;
        position: relative;
        overflow: hidden;
        animation: resultReveal 0.7s cubic-bezier(0.175,0.885,0.32,1.275) both;
        backdrop-filter: blur(30px);
    }
    @keyframes resultReveal {
        from { opacity: 0; transform: scale(0.92) translateY(20px); }
        to   { opacity: 1; transform: scale(1) translateY(0); }
    }
    .result-card::before {
        content: '';
        position: absolute;
        inset: 0;
        border-radius: 20px;
        padding: 1px;
        background: var(--result-border, linear-gradient(135deg, rgba(0,229,160,0.4), transparent));
        -webkit-mask: linear-gradient(#fff 0 0) content-box, linear-gradient(#fff 0 0);
        mask: linear-gradient(#fff 0 0) content-box, linear-gradient(#fff 0 0);
        -webkit-mask-composite: xor;
        mask-composite: exclude;
        pointer-events: none;
    }
    .result-card::after {
        content: '';
        position: absolute;
        top: -50%; right: -30%;
        width: 300px; height: 300px;
        background: radial-gradient(circle, var(--result-glow, rgba(0,229,160,0.08)) 0%, transparent 70%);
        border-radius: 50%;
        pointer-events: none;
    }
    .result-badge {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        background: rgba(255,255,255,0.05);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 100px;
        padding: 0.25rem 0.8rem;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 1.2px;
        text-transform: uppercase;
        margin-bottom: 0.8rem;
    }
    .result-grade-name {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.9rem;
        font-weight: 700;
        line-height: 1.1;
        margin-bottom: 0.5rem;
    }
    .result-desc-text {
        font-size: 0.9rem;
        color: rgba(255,255,255,0.65);
        line-height: 1.6;
        margin-bottom: 1rem;
    }
    .result-action-box {
        background: rgba(255,255,255,0.06);
        border: 1px solid rgba(255,255,255,0.1);
        border-radius: 10px;
        padding: 0.7rem 1rem;
        font-size: 0.85rem;
        font-weight: 500;
        color: rgba(255,255,255,0.8);
    }
    .result-stats-row {
        display: flex;
        gap: 1.5rem;
        margin-top: 1.2rem;
    }
    .result-stat {
        text-align: center;
    }
    .result-stat-val {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.4rem;
        font-weight: 700;
        color: white;
    }
    .result-stat-lbl {
        font-size: 0.7rem;
        color: rgba(255,255,255,0.4);
        text-transform: uppercase;
        letter-spacing: 0.8px;
        margin-top: 0.1rem;
    }

    /* ══════════════ CONFIDENCE BARS ══════════════ */
    .conf-section {
        background: var(--bg-card);
        border: 1px solid var(--border);
        border-radius: 16px;
        padding: 1.4rem;
        backdrop-filter: blur(20px);
        animation: fadeUp 0.5s ease 0.3s both;
    }
    .conf-section-title {
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 1.2px;
        text-transform: uppercase;
        color: var(--text-muted);
        margin-bottom: 1rem;
    }
    .conf-item { margin: 0.7rem 0; }
    .conf-item-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 0.35rem;
    }
    .conf-item-label {
        font-size: 0.82rem;
        font-weight: 500;
        color: var(--text-secondary);
        display: flex;
        align-items: center;
        gap: 0.4rem;
    }
    .conf-item-pct {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.8rem;
        font-weight: 600;
    }
    .conf-track {
        height: 6px;
        background: rgba(255,255,255,0.04);
        border-radius: 100px;
        overflow: hidden;
        border: 1px solid rgba(255,255,255,0.04);
    }
    .conf-fill {
        height: 100%;
        border-radius: 100px;
        position: relative;
        animation: fillGrow 1.4s cubic-bezier(0.22,1,0.36,1) both;
    }
    @keyframes fillGrow {
        from { width: 0 !important; opacity: 0; }
        to   { opacity: 1; }
    }

    /* ══════════════ INFO CARDS ══════════════ */
    .glass-card {
        background: var(--bg-card);
        border: 1px solid var(--border);
        border-radius: 16px;
        padding: 1.4rem 1.6rem;
        margin: 0.8rem 0;
        backdrop-filter: blur(20px);
        transition: all 0.3s;
    }
    .glass-card:hover {
        border-color: rgba(56,189,248,0.15);
        box-shadow: 0 8px 30px rgba(0,0,0,0.2);
    }
    .glass-card h4 {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 0.95rem;
        font-weight: 600;
        color: var(--accent);
        margin: 0 0 0.7rem;
    }
    .glass-card p, .glass-card li {
        color: var(--text-secondary);
        font-size: 0.88rem;
        line-height: 1.75;
        margin: 0;
    }

    /* ══════════════ GRADE PILLS ══════════════ */
    .grade-row {
        background: var(--bg-card);
        border: 1px solid var(--border);
        border-radius: 14px;
        padding: 1rem 1.2rem;
        margin: 0.5rem 0;
        display: flex;
        align-items: flex-start;
        gap: 1rem;
        transition: all 0.3s cubic-bezier(0.175,0.885,0.32,1.275);
        border-left: 3px solid var(--grade-color, var(--accent));
        backdrop-filter: blur(20px);
    }
    .grade-row:hover {
        transform: translateX(6px);
        background: rgba(8,20,50,0.9);
        box-shadow: -3px 0 20px var(--grade-glow, rgba(56,189,248,0.15));
    }
    .grade-num {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.7rem;
        font-weight: 700;
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(255,255,255,0.06);
        border-radius: 6px;
        padding: 0.2rem 0.5rem;
        color: var(--text-muted);
        white-space: nowrap;
        margin-top: 2px;
    }
    .grade-info { flex: 1; }
    .grade-name {
        font-weight: 600;
        font-size: 0.9rem;
        margin-bottom: 0.3rem;
    }
    .grade-desc { color: var(--text-secondary); font-size: 0.82rem; line-height: 1.5; }
    .grade-action { color: var(--text-muted); font-size: 0.78rem; margin-top: 0.25rem; }

    /* ══════════════ PIPELINE STEPS ══════════════ */
    .pipe-step {
        display: flex;
        align-items: flex-start;
        gap: 1rem;
        padding: 0.9rem 1rem;
        background: rgba(8,20,50,0.4);
        border-radius: 12px;
        margin: 0.4rem 0;
        border: 1px solid var(--border);
        transition: all 0.3s;
    }
    .pipe-step:hover {
        border-color: rgba(56,189,248,0.2);
        background: rgba(56,189,248,0.03);
        transform: translateX(4px);
    }
    .pipe-num {
        width: 28px; height: 28px;
        border-radius: 8px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: 700;
        font-size: 0.8rem;
        flex-shrink: 0;
        font-family: 'JetBrains Mono', monospace;
    }
    .pipe-content { flex: 1; }
    .pipe-title { font-size: 0.88rem; font-weight: 600; margin-bottom: 0.2rem; }
    .pipe-desc { font-size: 0.8rem; color: var(--text-secondary); line-height: 1.5; }

    /* ══════════════ DISCLAIMER ══════════════ */
    .disclaimer-bar {
        background: rgba(255,45,85,0.04);
        border: 1px solid rgba(255,45,85,0.12);
        border-radius: 10px;
        padding: 0.7rem 1.2rem;
        font-size: 0.8rem;
        color: rgba(255,45,85,0.7);
        margin-top: 1.2rem;
        display: flex;
        align-items: flex-start;
        gap: 0.6rem;
        line-height: 1.5;
    }

    /* ══════════════ SIDEBAR STATS ══════════════ */
    .sb-stat {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 0.5rem 0;
        border-bottom: 1px solid rgba(255,255,255,0.04);
        font-size: 0.83rem;
    }
    .sb-stat-label { color: var(--text-muted); }
    .sb-stat-val { color: var(--accent); font-weight: 600; font-family: 'JetBrains Mono', monospace; }

    /* ══════════════ DIVIDER ══════════════ */
    .hr { height: 1px; background: linear-gradient(90deg, transparent, var(--border), transparent); margin: 1.5rem 0; }

    /* ══════════════ HIGHLIGHT BOX ══════════════ */
    .highlight-stat {
        display: flex;
        flex-direction: column;
        align-items: center;
        padding: 0.6rem 0;
    }
    .highlight-stat-val {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.6rem;
        font-weight: 700;
        line-height: 1;
    }
    .highlight-stat-label { font-size: 0.75rem; color: var(--text-muted); margin-top: 0.3rem; text-align: center; }

    /* ══════════════ MODEL NOT FOUND ══════════════ */
    .model-missing {
        background: rgba(255,45,85,0.05);
        border: 1px solid rgba(255,45,85,0.2);
        border-radius: 16px;
        padding: 2rem;
        text-align: center;
    }

    /* ══════════════ NEW COMPONENT: CONFIDENCE WARNING BANNER ══════════════ */
    .conf-warning-banner {
        background: rgba(255, 214, 10, 0.08);
        border: 1px solid rgba(255, 214, 10, 0.35);
        border-radius: 12px;
        padding: 0.85rem 1.2rem;
        font-size: 0.88rem;
        color: #ffd60a;
        display: flex;
        align-items: center;
        gap: 0.6rem;
        margin: 1rem 0;
        box-shadow: 0 0 20px rgba(255, 214, 10, 0.08);
        animation: pulseWarn 3s infinite;
    }
    @keyframes pulseWarn {
        0%, 100% { border-color: rgba(255, 214, 10, 0.35); }
        50% { border-color: rgba(255, 214, 10, 0.7); box-shadow: 0 0 25px rgba(255, 214, 10, 0.18); }
    }

    /* ══════════════ NEW COMPONENT: DEMO NOTE BADGE ══════════════ */
    .demo-badge {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        background: rgba(56, 189, 248, 0.1);
        border: 1px solid rgba(56, 189, 248, 0.3);
        border-radius: 100px;
        padding: 0.3rem 0.9rem;
        font-size: 0.76rem;
        font-weight: 600;
        color: var(--accent);
        letter-spacing: 0.5px;
        margin-bottom: 0.9rem;
    }

    /* ══════════════ NEW COMPONENT: V2 BADGE ══════════════ */
    .v2-badge {
        background: linear-gradient(135deg, rgba(0, 229, 160, 0.12), rgba(56, 189, 248, 0.12));
        border: 1px solid rgba(0, 229, 160, 0.4);
        border-radius: 10px;
        padding: 0.6rem 0.8rem;
        font-size: 0.78rem;
        color: var(--neon-green);
        font-weight: 600;
        display: flex;
        align-items: center;
        gap: 0.5rem;
        margin-bottom: 1rem;
        box-shadow: 0 0 15px rgba(0, 229, 160, 0.12);
    }

    /* ══════════════ NEW COMPONENT: EVAL TABLE ══════════════ */
    .eval-table {
        width: 100%;
        border-collapse: separate;
        border-spacing: 0;
        margin: 1rem 0;
        border-radius: 14px;
        overflow: hidden;
        border: 1px solid var(--border);
        background: var(--bg-card);
    }
    .eval-table th {
        background: rgba(56, 189, 248, 0.08);
        color: var(--accent);
        padding: 0.85rem 1rem;
        font-size: 0.8rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.8px;
        border-bottom: 1px solid var(--border);
        text-align: left;
    }
    .eval-table td {
        padding: 0.8rem 1rem;
        font-size: 0.84rem;
        color: var(--text-primary);
        border-bottom: 1px solid rgba(255, 255, 255, 0.04);
    }
    .eval-table tr:last-child td {
        border-bottom: none;
    }
    .eval-table tr:hover td {
        background: rgba(255, 255, 255, 0.02);
    }

    /* ══════════════ NEW COMPONENT: EXPANDER STYLING ══════════════ */
    [data-testid="stExpander"] {
        background: rgba(8, 20, 50, 0.6) !important;
        border: 1px solid rgba(255, 255, 255, 0.08) !important;
        border-radius: 16px !important;
        backdrop-filter: blur(20px) !important;
        margin-bottom: 1rem !important;
        overflow: hidden !important;
    }
    [data-testid="stExpander"] > details > summary {
        padding: 0.9rem 1.2rem !important;
        color: var(--text-primary) !important;
        font-weight: 600 !important;
        font-size: 0.95rem !important;
    }
    [data-testid="stExpander"] > details > summary:hover {
        color: var(--accent) !important;
        background: rgba(56, 189, 248, 0.04) !important;
    }
    [data-testid="stExpander"] > details[open] > summary {
        border-bottom: 1px solid rgba(255, 255, 255, 0.06) !important;
    }
    </style>

    <!-- Particle canvas via JS -->
    <canvas id="particles-bg"></canvas>
    <script>
    (function() {
        const c = document.getElementById('particles-bg');
        if (!c) return;
        const ctx = c.getContext('2d');
        let w, h, particles = [];
        function resize() {
            w = c.width  = window.innerWidth;
            h = c.height = window.innerHeight;
        }
        resize();
        window.addEventListener('resize', resize);
        class P {
            constructor() { this.reset(); }
            reset() {
                this.x = Math.random() * w;
                this.y = Math.random() * h;
                this.r = Math.random() * 1.5 + 0.3;
                this.vx = (Math.random() - 0.5) * 0.3;
                this.vy = (Math.random() - 0.5) * 0.3;
                this.a = Math.random() * 0.5 + 0.1;
            }
            update() {
                this.x += this.vx; this.y += this.vy;
                if (this.x < 0 || this.x > w || this.y < 0 || this.y > h) this.reset();
            }
            draw() {
                ctx.beginPath();
                ctx.arc(this.x, this.y, this.r, 0, Math.PI*2);
                ctx.fillStyle = `rgba(56,189,248,${this.a})`;
                ctx.fill();
            }
        }
        for (let i=0;i<80;i++) particles.push(new P());
        function loop() {
            ctx.clearRect(0,0,w,h);
            particles.forEach(p => { p.update(); p.draw(); });
            // draw faint connection lines
            for (let i=0;i<particles.length;i++) {
                for (let j=i+1;j<particles.length;j++) {
                    const dx = particles[i].x - particles[j].x;
                    const dy = particles[i].y - particles[j].y;
                    const d  = Math.sqrt(dx*dx+dy*dy);
                    if (d < 120) {
                        ctx.beginPath();
                        ctx.moveTo(particles[i].x, particles[i].y);
                        ctx.lineTo(particles[j].x, particles[j].y);
                        ctx.strokeStyle = `rgba(56,189,248,${0.06*(1-d/120)})`;
                        ctx.lineWidth = 0.5;
                        ctx.stroke();
                    }
                }
            }
            requestAnimationFrame(loop);
        }
        loop();
    })();
    </script>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────
# Model loader
# ─────────────────────────────────────────────────────────────────
@st.cache_resource
def load_trained_model(path):
    if not os.path.exists(path):
        return None
    return tf.keras.models.load_model(path)


# ─────────────────────────────────────────────────────────────────
# Preprocess Helper (Supports uploaded files, PIL Images, numpy arrays)
# ─────────────────────────────────────────────────────────────────
def preprocess_image_input(img_input, use_v2: bool = True):
    """
    Process fundus image input: circular border crop, resize to 224x224.
    - When use_v2=True (efficientnet_v2_best.h5): passes clean cropped RGB
      in [0, 255] float32 (matching EfficientNetB3's built-in Rescaling layer).
    - When use_v2=False (legacy v1 model): applies Ben Graham enhancement in [0, 1].
    Also returns a preprocessed visualization image (uint8/float [0,1]) and quality dict.
    """
    if isinstance(img_input, np.ndarray):
        img_np = img_input
    elif isinstance(img_input, Image.Image):
        img_np = np.array(img_input.convert("RGB"))
    else:
        pil_img = Image.open(img_input).convert("RGB")
        img_np  = np.array(pil_img)

    img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
    img_cropped = crop_image_from_gray(img_bgr, is_bgr=True)
    if img_cropped.size == 0 or img_cropped.shape[0] < 10 or img_cropped.shape[1] < 10:
        img_cropped = img_bgr

    img_resized_bgr = cv2.resize(img_cropped, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
    cropped_rgb = cv2.cvtColor(img_resized_bgr, cv2.COLOR_BGR2RGB)
    img_enhanced = ben_graham_preprocessing(img_resized_bgr, is_bgr=True)
    original = cropped_rgb

    if use_v2:
        # EfficientNetB3 includes internal Rescaling(1./255) -> expects [0, 255] float32
        img_batch = np.expand_dims(cropped_rgb.astype(np.float32), axis=0)
        display_preproc = img_enhanced.astype(np.float32) / 255.0
    else:
        display_preproc = img_enhanced.astype(np.float32) / 255.0
        img_batch = np.expand_dims(display_preproc, axis=0)

    return img_batch, original, display_preproc


# Backward compatibility
preprocess_uploaded_image = preprocess_image_input


# ─────────────────────────────────────────────────────────────────
# Test-Time Augmentation (TTA)
# ─────────────────────────────────────────────────────────────────
def predict_with_tta(model, img_batch):
    """
    Run 5-fold Test-Time Augmentation:
      1. Original
      2. Horizontal Flip
      3. Vertical Flip
      4. 90-degree Rotation
      5. 180-degree Rotation
    Averages predictions across all 5 variations for improved diagnostic stability.
    """
    orig = img_batch[0]
    v1 = orig
    v2 = np.fliplr(orig)
    v3 = np.flipud(orig)
    v4 = np.rot90(orig, 1)
    v5 = np.rot90(orig, 2)
    ensemble = np.stack([v1, v2, v3, v4, v5], axis=0)
    preds = model.predict(ensemble, verbose=0)
    avg_probs = np.mean(preds, axis=0)
    avg_probs = avg_probs / np.sum(avg_probs)
    return avg_probs


# ─────────────────────────────────────────────────────────────────
# Synthetic Demo Image Generator
# ─────────────────────────────────────────────────────────────────
def generate_synthetic_fundus(sample_idx: int) -> np.ndarray:
    """
    Generates a realistic 224x224 RGB synthetic retinal fundus image
    simulating fundus disc, vascular arcades, macula, and DR lesions.
    """
    img = np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
    center = (112, 112)
    radius = 98

    # Create radial gradient on retinal fundus disk
    y, x = np.ogrid[:IMAGE_SIZE, :IMAGE_SIZE]
    dist_from_center = np.sqrt((x - center[0])**2 + (y - center[1])**2)
    mask = dist_from_center <= radius

    norm_dist = np.clip(dist_from_center / radius, 0, 1)
    red_ch = np.clip(195 - 45 * norm_dist, 0, 255).astype(np.uint8)
    green_ch = np.clip(75 - 35 * norm_dist, 0, 255).astype(np.uint8)
    blue_ch = np.clip(25 - 15 * norm_dist, 0, 255).astype(np.uint8)

    img[mask, 0] = red_ch[mask]
    img[mask, 1] = green_ch[mask]
    img[mask, 2] = blue_ch[mask]

    # Optic disc (yellowish oval on nasal side)
    cv2.circle(img, (76, 112), 16, (245, 205, 120), -1)
    cv2.circle(img, (76, 112), 10, (255, 230, 160), -1)

    # Fovea / Macula (dark reddish depression at temporal side)
    cv2.circle(img, (138, 112), 12, (120, 25, 15), -1)
    cv2.circle(img, (138, 112), 4, (75, 15, 10), -1)

    # Retinal blood vessels (superior and inferior vascular arcades)
    vessel_color = (130, 20, 15)
    cv2.ellipse(img, (95, 112), (45, 45), 25, 0, 150, vessel_color, 2)
    cv2.ellipse(img, (95, 112), (55, 55), -25, 0, 150, vessel_color, 2)
    cv2.ellipse(img, (105, 112), (65, 40), 15, 10, 120, vessel_color, 1)
    cv2.ellipse(img, (105, 112), (65, 40), -15, 10, 120, vessel_color, 1)

    if sample_idx == 1:
        # Sample 1: Healthy Retina (Normal) — clear margins, no lesions
        pass

    elif sample_idx == 2:
        # Sample 2: Moderate NPDR — scattered hard exudates & microaneurysms
        np.random.seed(42)
        for _ in range(18):
            ex_x = int(np.random.randint(95, 165))
            ex_y = int(np.random.randint(85, 145))
            ex_r = int(np.random.randint(2, 4))
            cv2.circle(img, (ex_x, ex_y), ex_r, (250, 235, 150), -1)
        for _ in range(12):
            ma_x = int(np.random.randint(85, 160))
            ma_y = int(np.random.randint(75, 150))
            cv2.circle(img, (ma_x, ma_y), 2, (70, 10, 10), -1)

    elif sample_idx == 3:
        # Sample 3: Severe / Proliferative — hemorrhages, cotton-wool spots, vascular loops
        np.random.seed(99)
        for _ in range(6):
            cw_x = int(np.random.randint(85, 155))
            cw_y = int(np.random.randint(80, 145))
            cv2.circle(img, (cw_x, cw_y), 7, (210, 215, 220), -1)
        for _ in range(15):
            h_x = int(np.random.randint(70, 165))
            h_y = int(np.random.randint(65, 160))
            axes = (int(np.random.randint(6, 12)), int(np.random.randint(3, 6)))
            angle = int(np.random.randint(0, 180))
            cv2.ellipse(img, (h_x, h_y), axes, angle, 0, 360, (65, 10, 10), -1)
        for _ in range(4):
            pts = np.array([[112 + int(np.random.randint(-20, 20)), 112 + int(np.random.randint(-20, 20))] for _ in range(5)], np.int32)
            cv2.polylines(img, [pts], False, (110, 15, 15), 1)

    return img


# ─────────────────────────────────────────────────────────────────
# Clinical Report Summary Text Generator
# ─────────────────────────────────────────────────────────────────
def generate_clinical_report(img_name, pred_class, probs, confidence, use_tta, is_demo=False):
    info = DR_INFO[pred_class]
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    report = f"""================================================================================
RetinaScan AI — Diabetic Retinopathy Diagnostic Screening Summary
================================================================================
Generated on       : {timestamp}
Analyzed File      : {img_name} {"(SYNTHETIC DEMO SAMPLE)" if is_demo else ""}
Inference Engine   : EfficientNetB3 Deep Convolutional Neural Network
TTA Mode           : {"5-Variation Ensemble (Flips & Rotations)" if use_tta else "Single-Pass Direct Inference"}
--------------------------------------------------------------------------------
AI DIAGNOSTIC FINDINGS:
--------------------------------------------------------------------------------
Predicted Grade    : Grade {pred_class} — {info['name']}
Severity Level     : {info['severity']}
Confidence Score   : {confidence * 100:.2f}%
Status Tag         : {info['emoji']} {info['name']}

Description:
{info['desc']}

Recommended Clinical Action:
{info['action']}
--------------------------------------------------------------------------------
FULL PROBABILITY DISTRIBUTION ACROSS ALL 5 DR GRADES:
--------------------------------------------------------------------------------
  • Grade 0 (No DR)            : {probs[0] * 100:.2f}%
  • Grade 1 (Mild NPDR)        : {probs[1] * 100:.2f}%
  • Grade 2 (Moderate NPDR)    : {probs[2] * 100:.2f}%
  • Grade 3 (Severe NPDR)      : {probs[3] * 100:.2f}%
  • Grade 4 (Proliferative DR) : {probs[4] * 100:.2f}%
--------------------------------------------------------------------------------
CONFIDENCE ASSESSMENT:
{"⚠️ LOW CONFIDENCE WARNING: Maximum class probability is below 55%. Specialist clinical review strongly recommended." if confidence < 0.55 else "✅ High confidence prediction based on extracted retinal feature maps."}
--------------------------------------------------------------------------------
DISCLAIMER:
This AI diagnostic summary is generated by a computer vision model trained on
the APTOS 2019 Blindness Detection dataset for research and educational purposes.
It is NOT a certified clinical diagnostic device and must NOT replace formal
evaluation by a licensed ophthalmologist or healthcare practitioner.
================================================================================
"""
    return report


# ─────────────────────────────────────────────────────────────────
# Confidence bars HTML
# ─────────────────────────────────────────────────────────────────
def render_conf_bars(probs, pred_class):
    html = '<div class="conf-section"><div class="conf-section-title">📊 Class Confidence Scores</div>'
    for i, (label, prob, color) in enumerate(zip(LABELS, probs, COLORS)):
        pct   = prob * 100
        is_top = (i == pred_class)
        label_style = f"color: {color}; font-weight: 700;" if is_top else ""
        pct_style   = f"color: {color}; font-weight: 700;" if is_top else "color: var(--text-muted);"
        dot = f'<span style="width:8px;height:8px;border-radius:50%;background:{color};display:inline-block;{"box-shadow:0 0 8px "+color+"88;" if is_top else ""}"></span>'
        selected_marker = "▶ " if is_top else ""
        html += f"""
        <div class="conf-item">
            <div class="conf-item-header">
                <span class="conf-item-label" style="{label_style}">{dot}{selected_marker}{label}</span>
                <span class="conf-item-pct" style="{pct_style}">{pct:.1f}%</span>
            </div>
            <div class="conf-track">
                <div class="conf-fill" style="width:{pct}%;background:linear-gradient(90deg,{color}66,{color});{"box-shadow:0 0 12px "+color+"55;" if is_top else ""}"></div>
            </div>
        </div>"""
    html += "</div>"
    return html


# ─────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────
def render_sidebar():
    with st.sidebar:
        st.markdown("""
        <div style="text-align:center;padding:2rem 0 1.2rem;">
            <div style="position:relative;display:inline-block;">
                <div style="font-size:3.5rem;filter:drop-shadow(0 0 20px rgba(56,189,248,0.5));animation:eyeFloat 4s ease-in-out infinite;">👁️</div>
            </div>
            <div style="font-family:'Space Grotesk',sans-serif;font-size:1.25rem;font-weight:700;
                        background:linear-gradient(135deg,#38bdf8,#818cf8);-webkit-background-clip:text;
                        -webkit-text-fill-color:transparent;background-clip:text;margin-top:0.6rem;">
                RetinaScan AI
            </div>
            <div style="font-size:0.75rem;color:#334155;margin-top:0.3rem;font-family:'JetBrains Mono',monospace;">
                v1.0 · EfficientNetB3
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Check for model v2
        v2_available = os.path.exists(V2_MODEL_PATH) or os.path.exists(V2_MODEL_ALT_PATH)
        if v2_available:
            st.markdown("""
            <div class="v2-badge">
                <span style="font-size:1.15rem;">🚀</span>
                <div>
                    <div>Model v2 Active</div>
                    <div style="font-size:0.7rem;color:rgba(255,255,255,0.72);font-weight:400;">81.7% Acc • 0.897 QWK • 0.945 AUC</div>
                </div>
            </div>
            """, unsafe_allow_html=True)

        # Architecture selector dropdown (display only)
        st.markdown('<div style="font-size:0.7rem;font-weight:700;letter-spacing:1.2px;text-transform:uppercase;color:#334155;margin-bottom:0.4rem;">Model Architecture</div>', unsafe_allow_html=True)
        st.selectbox(
            "Model Architecture",
            ["EfficientNetB3 (Active)", "EfficientNetB4 (Experimental)", "EfficientNetB5 (Experimental)"],
            index=0,
            label_visibility="collapsed",
            help="Select backbone architecture. EfficientNetB3 is the currently active production model."
        )

        st.markdown('<div class="hr" style="margin:1rem 0;"></div>', unsafe_allow_html=True)

        # TTA toggle checkbox
        st.markdown('<div style="font-size:0.7rem;font-weight:700;letter-spacing:1.2px;text-transform:uppercase;color:#334155;margin-bottom:0.4rem;">Inference Settings</div>', unsafe_allow_html=True)
        use_tta = st.checkbox(
            "Use Test-Time Augmentation (TTA)",
            value=False,
            help="Runs 5 augmented versions (original, horizontal flip, vertical flip, 90° rotation, 180° rotation) and averages predictions for enhanced stability."
        )
        if use_tta:
            st.markdown("""
            <div style="background:rgba(56,189,248,0.06);border:1px solid rgba(56,189,248,0.2);border-radius:8px;padding:0.4rem 0.6rem;font-size:0.73rem;color:#38bdf8;margin-bottom:0.6rem;">
                ⚡ 5-fold ensemble active (Flips & Rotations)
            </div>
            """, unsafe_allow_html=True)

        st.markdown('<div class="hr" style="margin:1rem 0;"></div>', unsafe_allow_html=True)
        st.markdown("""
        <div style="font-size:0.7rem;font-weight:700;letter-spacing:1.2px;text-transform:uppercase;
                    color:#334155;margin-bottom:0.8rem;">Model Info</div>
        """, unsafe_allow_html=True)

        stats = [
            ("Architecture","EfficientNetB3 v2"),
            ("Parameters","11.2M"),
            ("Input Size","224 × 224"),
            ("Test Accuracy","81.74%"),
            ("QWK Score","0.8974"),
            ("Macro AUC","0.9453"),
            ("Dataset","APTOS 2019"),
            ("Framework","TensorFlow 2.15"),
        ]
        for label, val in stats:
            st.markdown(f"""
            <div class="sb-stat">
                <span class="sb-stat-label">{label}</span>
                <span class="sb-stat-val">{val}</span>
            </div>""", unsafe_allow_html=True)

        st.markdown("""
        <div class="hr" style="margin:1.2rem 0;"></div>
        <div style="background:rgba(255,45,85,0.05);border:1px solid rgba(255,45,85,0.15);
                    border-radius:10px;padding:0.8rem;font-size:0.76rem;color:rgba(255,45,85,0.7);
                    line-height:1.6;text-align:center;">
            ⚠️ For research & educational purposes only. Not a clinical diagnostic tool.
        </div>
        """, unsafe_allow_html=True)

    return use_tta


# ─────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────
def main():
    # Initialize session state variables
    if "history" not in st.session_state:
        st.session_state.history = []
    if "processed_keys" not in st.session_state:
        st.session_state.processed_keys = set()
    if "active_demo_idx" not in st.session_state:
        st.session_state.active_demo_idx = None

    inject_css()
    use_tta = render_sidebar()

    # ── HERO ─────────────────────────────────────────────────────
    st.markdown("""
    <div class="hero-wrapper">
        <div class="hero-card">
            <div class="hero-eyebrow">
                <span></span>AI-Powered Retinal Analysis Platform
            </div>
            <div class="hero-title">
                Detect Diabetic Retinopathy<br>
                with <span class="word-ai">Deep AI</span>
            </div>
            <div class="hero-subtitle">
                Advanced EfficientNetB3 transfer learning with Grad-CAM explainability —
                analyze retinal fundus images and classify diabetic retinopathy in seconds.
            </div>
            <div class="hero-tags">
                <span class="hero-tag">🧠 EfficientNetB3</span>
                <span class="hero-tag">⚡ Transfer Learning</span>
                <span class="hero-tag">🔥 Grad-CAM XAI</span>
                <span class="hero-tag">🏥 APTOS 2019 Dataset</span>
                <span class="hero-tag">🎯 5-Class Classification</span>
                <span class="hero-tag">📦 Batch Screening</span>
            </div>
            <!-- Retinal scan animation -->
            <div class="scan-anim-container">
                <div class="scan-ring scan-ring-1"></div>
                <div class="scan-ring scan-ring-2"></div>
                <div class="scan-ring scan-ring-3"></div>
                <div class="scan-line"></div>
                <div class="scan-eye">👁️</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── STAT CARDS ────────────────────────────────────────────────
    st.markdown("""
    <div class="stats-row">
        <div class="stat-card" style="--bar-color:linear-gradient(90deg,#38bdf8,#818cf8);--glow-color:rgba(56,189,248,0.12);--val-color:#38bdf8;">
            <div class="stat-value">81.7%</div>
            <div class="stat-label">Test Accuracy</div>
        </div>
        <div class="stat-card" style="--bar-color:linear-gradient(90deg,#00e5a0,#38bdf8);--glow-color:rgba(0,229,160,0.1);--val-color:#00e5a0;">
            <div class="stat-value">0.897</div>
            <div class="stat-label">QWK Score</div>
        </div>
        <div class="stat-card" style="--bar-color:linear-gradient(90deg,#818cf8,#bf5af2);--glow-color:rgba(129,140,248,0.1);--val-color:#818cf8;">
            <div class="stat-value">0.945</div>
            <div class="stat-label">Macro AUC-ROC</div>
        </div>
        <div class="stat-card" style="--bar-color:linear-gradient(90deg,#ffd60a,#ff6b35);--glow-color:rgba(255,214,10,0.1);--val-color:#ffd60a;">
            <div class="stat-value">2,930</div>
            <div class="stat-label">APTOS Images</div>
        </div>
        <div class="stat-card" style="--bar-color:linear-gradient(90deg,#bf5af2,#ff2d55);--glow-color:rgba(191,90,242,0.1);--val-color:#bf5af2;">
            <div class="stat-value">5</div>
            <div class="stat-label">DR Classes</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── TABS ─────────────────────────────────────────────────────
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🔍  Analyze Image",
        "📚  About DR",
        "🧠  Model Details",
        "📊  Session History",
        "📈  Model Evaluation"
    ])

    # ═══════════════════════════════════════════════════════════════
    # TAB 1 — DETECTION (Batch Upload + Demo Samples + TTA + Warning)
    # ═══════════════════════════════════════════════════════════════
    with tab1:
        active_model_path = (
            V2_MODEL_PATH if os.path.exists(V2_MODEL_PATH)
            else (V2_MODEL_ALT_PATH if os.path.exists(V2_MODEL_ALT_PATH) else MODEL_PATH)
        )
        using_v2 = (active_model_path != MODEL_PATH)
        model = load_trained_model(active_model_path)

        if model is None:
            st.markdown("""
            <div class="model-missing">
                <div style="font-size:2.5rem;margin-bottom:1rem;">⚠️</div>
                <div style="font-size:1.1rem;font-weight:600;color:#ff2d55;margin-bottom:0.5rem;">Model Not Found</div>
                <div style="color:var(--text-secondary);font-size:0.9rem;">
                    Train the model first:<br><br>
                    <code style="background:rgba(56,189,248,0.08);color:#38bdf8;padding:0.3rem 0.8rem;
                                border-radius:6px;font-size:0.88rem;">python src/train.py</code>
                </div>
            </div>
            """, unsafe_allow_html=True)

        # ── Sample Demo Image Buttons ──────────────────────────────
        st.markdown("""
        <div class="sec-hdr">
            <div class="sec-hdr-icon">🧪</div>
            <h3>Quick Demo Scans</h3>
        </div>
        """, unsafe_allow_html=True)

        col_d1, col_d2, col_d3, col_d_reset = st.columns([1, 1, 1, 1])
        with col_d1:
            if st.button("👁️ Try Sample 1 (Normal)", use_container_width=True):
                st.session_state.active_demo_idx = 1
                st.rerun()
        with col_d2:
            if st.button("🟡 Try Sample 2 (Moderate)", use_container_width=True):
                st.session_state.active_demo_idx = 2
                st.rerun()
        with col_d3:
            if st.button("🟣 Try Sample 3 (Severe)", use_container_width=True):
                st.session_state.active_demo_idx = 3
                st.rerun()
        with col_d_reset:
            if st.session_state.get("active_demo_idx") is not None:
                if st.button("✖ Clear Demo Sample", use_container_width=True):
                    st.session_state.active_demo_idx = None
                    st.rerun()

        # ── Upload Section (Batch Support up to 10 images) ──────────
        st.markdown("""
        <div class="sec-hdr">
            <div class="sec-hdr-icon">📤</div>
            <h3>Upload Retinal Fundus Images (Batch up to 10)</h3>
        </div>
        """, unsafe_allow_html=True)

        col_up, col_tips = st.columns([5, 2])
        with col_up:
            uploaded_files = st.file_uploader(
                "Upload retinal fundus images (up to 10)",
                type=["jpg", "jpeg", "png"],
                accept_multiple_files=True,
                label_visibility="collapsed"
            )
        with col_tips:
            st.markdown("""
            <div class="glass-card" style="margin-top:0;">
                <h4>💡 Image Guidelines</h4>
                <ul style="padding-left:1.1rem;margin:0;">
                    <li>High-resolution fundus photos</li>
                    <li>Batch screening: up to 10 scans</li>
                    <li>Macula centered in frame</li>
                    <li>No severe blur or overexposure</li>
                    <li>Supported: JPG · PNG</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)

        # Process upload or demo sample
        target_items = []
        is_demo_mode = False

        if uploaded_files:
            # User uploaded files take precedence over sample demo
            if len(uploaded_files) > 10:
                st.warning("⚠️ Maximum 10 images supported per batch. Processing first 10 uploaded images.")
                uploaded_files = uploaded_files[:10]
            for uf in uploaded_files:
                target_items.append({
                    "name": uf.name,
                    "source": uf,
                    "is_demo": False,
                    "key_id": f"upload_{uf.name}_{uf.size}"
                })
        elif st.session_state.get("active_demo_idx") is not None:
            # User clicked a sample demo button
            idx = st.session_state.active_demo_idx
            sample_img = generate_synthetic_fundus(idx)
            demo_names = {
                1: "Synthetic_Fundus_Sample_1_Normal.png",
                2: "Synthetic_Fundus_Sample_2_Moderate_NPDR.png",
                3: "Synthetic_Fundus_Sample_3_Severe_PDR.png"
            }
            target_items.append({
                "name": demo_names.get(idx, f"Synthetic_Sample_{idx}.png"),
                "source": sample_img,
                "is_demo": True,
                "key_id": f"demo_sample_{idx}"
            })
            is_demo_mode = True

        if not target_items:
            st.markdown("""
            <div class="upload-hero">
                <span class="upload-icon-big">🩺</span>
                <div class="upload-title">Drop retinal fundus images or select a sample scan above</div>
                <div class="upload-sub">Batch screening enabled · TTA ensemble available in sidebar · Instant Grad-CAM heatmaps</div>
            </div>
            """, unsafe_allow_html=True)

        else:
            st.markdown('<div class="hr"></div>', unsafe_allow_html=True)

            if is_demo_mode:
                st.markdown("""
                <div class="demo-badge">
                    <span>🧪</span> Demo image — results are illustrative (Synthetic Retinal Phantom)
                </div>
                """, unsafe_allow_html=True)

            total_items = len(target_items)
            st.markdown(f"""
            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:1rem;">
                <div style="font-size:0.92rem;font-weight:600;color:var(--accent);">
                    ⚡ Processing {total_items} Retinal Scan{'s' if total_items > 1 else ''} {f'with TTA (5x ensemble)' if use_tta else ''}
                </div>
                <div style="font-size:0.75rem;color:var(--text-muted);font-family:'JetBrains Mono',monospace;">
                    Batch size: {total_items} / 10
                </div>
            </div>
            """, unsafe_allow_html=True)

            # Process each item in expandable card
            for item_idx, item in enumerate(target_items):
                item_name = item["name"]
                item_src = item["source"]
                is_demo = item["is_demo"]
                key_id = item["key_id"]

                try:
                    img_batch, original_display, img_float = preprocess_image_input(item_src, use_v2=using_v2)
                except Exception as prep_err:
                    st.error(f"Error preprocessing image '{item_name}': {prep_err}")
                    continue

                # Image quality / darkness check
                gray_chk = cv2.cvtColor(original_display, cv2.COLOR_RGB2GRAY)
                mean_brightness = float(gray_chk.mean())
                fundus_ratio = float((gray_chk > 10).mean())
                is_too_dark = (mean_brightness < 12.0 or fundus_ratio < 0.15)

                # Run inference
                if model is not None:
                    if use_tta:
                        pred_probs = predict_with_tta(model, img_batch)
                    else:
                        pred_probs = model.predict(img_batch, verbose=0)[0]

                    pred_class = int(np.argmax(pred_probs))
                    confidence = float(pred_probs[pred_class])
                else:
                    pred_probs = np.array([0.2, 0.2, 0.2, 0.2, 0.2])
                    pred_class = 0
                    confidence = 0.20

                info = DR_INFO[pred_class]

                # Record in session history (avoid duplicate insertions on state redraw)
                history_record_id = f"{key_id}_{'tta' if use_tta else 'direct'}_{pred_class}_{confidence:.3f}"
                if history_record_id not in st.session_state.processed_keys:
                    st.session_state.processed_keys.add(history_record_id)
                    st.session_state.history.append({
                        "Image Name": item_name,
                        "Predicted Grade": f"Grade {pred_class}",
                        "Class Name": info["name"],
                        "Confidence": f"{confidence * 100:.1f}%",
                        "Confidence_Raw": confidence,
                        "Grade_Num": pred_class,
                        "Timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "TTA": "Yes (5x)" if use_tta else "No"
                    })

                # Expandable card for each image
                expander_title = f"{info['emoji']} [{item_idx + 1}/{total_items}] {item_name} — {info['name']} ({confidence * 100:.1f}%)"
                with st.expander(expander_title, expanded=(total_items == 1 or item_idx == 0)):

                    # Image Quality / Darkness Warning
                    if is_too_dark:
                        st.markdown(f"""
                        <div class="conf-warning-banner">
                            <span>🌑</span>
                            <div>
                                <strong>Image too dark or invalid fundus photo</strong> (mean brightness {mean_brightness:.1f}/255, visible retina {fundus_ratio*100:.1f}%).
                                Predictions on underexposed or blank images are unreliable — please upload a well-lit retinal fundus scan.
                            </div>
                        </div>
                        """, unsafe_allow_html=True)

                    # Low Confidence Warning Banner (< 55%)
                    if confidence < 0.55:
                        st.markdown(f"""
                        <div class="conf-warning-banner">
                            <span>⚠️</span>
                            <div>
                                <strong>Low confidence prediction ({confidence * 100:.1f}%)</strong> — maximum class probability is below 55%.
                                Please consult an ophthalmology specialist for conclusive clinical evaluation.
                            </div>
                        </div>
                        """, unsafe_allow_html=True)

                    # ── Image processing pipeline row ──────────
                    st.markdown("""
                    <div class="sec-hdr" style="margin-top:0.5rem;">
                        <div class="sec-hdr-icon">🖼️</div>
                        <h3>Image Processing Pipeline & Attention Mapping</h3>
                    </div>
                    """, unsafe_allow_html=True)

                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.markdown('<div class="img-display-card"><div class="img-display-label">📷 Original (Cropped RGB)</div>', unsafe_allow_html=True)
                        st.image(original_display, width="stretch")
                        st.markdown('</div>', unsafe_allow_html=True)
                    with col2:
                        st.markdown('<div class="img-display-card"><div class="img-display-label">⚗️ Contrast Preview (Ben Graham)</div>', unsafe_allow_html=True)
                        st.image(img_float, width="stretch")
                        st.markdown('</div>', unsafe_allow_html=True)

                    # Grad-CAM heatmap (masked to retinal fundus region)
                    if model is not None:
                        try:
                            gradcam = GradCAM(model)
                            heatmap = gradcam.compute_heatmap(img_batch, class_idx=pred_class)
                            hm_up = np.clip(cv2.resize(heatmap, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_CUBIC), 0, 1)
                            fundus_mask = (gray_chk > 8).astype(np.float32)
                            hm_masked = hm_up * fundus_mask
                            if hm_masked.max() > 1e-6:
                                hm_masked = hm_masked / hm_masked.max()
                            overlay = gradcam.overlay_heatmap(hm_masked, original_display, alpha=0.45)
                            overlay = (overlay * fundus_mask[..., None]).astype(np.uint8)
                            with col3:
                                st.markdown('<div class="img-display-card"><div class="img-display-label">🔥 Grad-CAM Attention</div>', unsafe_allow_html=True)
                                st.image(overlay, width="stretch")
                                st.markdown('</div>', unsafe_allow_html=True)
                        except Exception:
                            with col3:
                                st.markdown("""
                                <div class="img-display-card">
                                    <div class="img-display-label">🔥 Grad-CAM Attention</div>
                                    <div style="color:var(--text-muted);padding:2rem 1rem;font-size:0.82rem;text-align:center;">
                                        Grad-CAM visualization unavailable for current tensor graph.
                                    </div>
                                </div>""", unsafe_allow_html=True)
                    else:
                        with col3:
                            st.info("Train the model to enable Grad-CAM attention maps.")

                    # ── Results & Confidence Bars Row ──────────
                    st.markdown("""
                    <div class="sec-hdr" style="margin-top:1.5rem;">
                        <div class="sec-hdr-icon">🎯</div>
                        <h3>AI Diagnostic Evaluation</h3>
                    </div>
                    """, unsafe_allow_html=True)

                    col_res, col_conf = st.columns([3, 2])
                    with col_res:
                        border_grad = f"linear-gradient(135deg, {info['color']}55, transparent 50%)"
                        st.markdown(f"""
                        <div class="result-card" style="background:{info['bg']};
                                    --result-border:{border_grad};
                                    --result-glow:{info['glow']};">
                            <div class="result-badge" style="color:{info['color']};border-color:{info['color']}22;background:{info['color']}0a;">
                                {info['emoji']} DR Grade {pred_class} {'· ⚡ TTA Ensemble' if use_tta else ''}
                            </div>
                            <div class="result-grade-name" style="color:{info['color']};">
                                {info['name']}
                            </div>
                            <div class="result-desc-text">{info['desc']}</div>
                            <div class="result-action-box">
                                📋 {info['action']}
                            </div>
                            <div class="result-stats-row">
                                <div class="result-stat">
                                    <div class="result-stat-val">{confidence*100:.1f}%</div>
                                    <div class="result-stat-lbl">Confidence</div>
                                </div>
                                <div class="result-stat">
                                    <div class="result-stat-val">Grade {pred_class}</div>
                                    <div class="result-stat-lbl">Severity Grade</div>
                                </div>
                                <div class="result-stat">
                                    <div class="result-stat-val">{info['severity']}</div>
                                    <div class="result-stat-lbl">Severity Level</div>
                                </div>
                            </div>
                        </div>
                        """, unsafe_allow_html=True)

                    with col_conf:
                        st.markdown(render_conf_bars(pred_probs, pred_class), unsafe_allow_html=True)

                    # Download Result Button
                    report_text = generate_clinical_report(item_name, pred_class, pred_probs, confidence, use_tta, is_demo)
                    clean_filename = f"DR_Report_{item_name.rsplit('.', 1)[0]}.txt"
                    col_dl_space, col_dl_btn = st.columns([3, 1])
                    with col_dl_btn:
                        st.download_button(
                            label=f"📥 Download Summary Report",
                            data=report_text,
                            file_name=clean_filename,
                            mime="text/plain",
                            key=f"dl_{item_idx}_{item_name}",
                            use_container_width=True
                        )

            st.markdown("""
            <div class="disclaimer-bar">
                <span>⚕️</span>
                <span><strong>Medical Disclaimer:</strong> This AI screening platform is engineered strictly for educational and research exploration.
                Do not utilize these automated outputs as a substitute for professional ophthalmic examination or certified medical care.</span>
            </div>
            """, unsafe_allow_html=True)

    # ═══════════════════════════════════════════════════════════════
    # TAB 2 — ABOUT DR
    # ═══════════════════════════════════════════════════════════════
    with tab2:
        col_a, col_b = st.columns([1, 1])

        with col_a:
            st.markdown("""
            <div class="sec-hdr">
                <div class="sec-hdr-icon">🔬</div>
                <h3>What is Diabetic Retinopathy?</h3>
            </div>
            <div class="glass-card">
                <p>
                    Diabetic Retinopathy (DR) is a <strong style="color:#38bdf8;">diabetes complication</strong>
                    that damages the blood vessels in the retina, potentially leading to vision loss and blindness
                    if left untreated.
                </p>
                <p style="margin-top:0.8rem;">
                    It is the <strong style="color:#38bdf8;">leading cause of blindness</strong> in working-age
                    adults worldwide. The condition develops silently — early stages have
                    <strong style="color:#ff2d55;">no visible symptoms</strong>, making regular AI-assisted
                    screening critical for early intervention.
                </p>
            </div>

            <div class="sec-hdr">
                <div class="sec-hdr-icon">⚠️</div>
                <h3>Who is at Risk?</h3>
            </div>
            """, unsafe_allow_html=True)

            risks = [
                "People with Type 1 or Type 2 diabetes",
                "Uncontrolled or poorly managed blood sugar",
                "High blood pressure or elevated cholesterol",
                "Diabetes duration longer than 5 years",
                "Pregnancy-related (gestational) diabetes",
                "Family history / genetic predisposition",
            ]
            risks_html = "".join([
                f'<li style="color:var(--text-secondary);padding:0.25rem 0;font-size:0.88rem;">{r}</li>'
                for r in risks
            ])
            st.markdown(f'<div class="glass-card"><ul style="margin:0;padding-left:1.2rem;">{risks_html}</ul></div>', unsafe_allow_html=True)

            st.markdown("""
            <div class="sec-hdr">
                <div class="sec-hdr-icon">📊</div>
                <h3>Global Impact</h3>
            </div>
            <div class="glass-card">
                <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:1rem;text-align:center;">
                    <div class="highlight-stat">
                        <div class="highlight-stat-val" style="color:#00e5a0;">95%</div>
                        <div class="highlight-stat-label">Vision loss<br>preventable early</div>
                    </div>
                    <div class="highlight-stat">
                        <div class="highlight-stat-val" style="color:#38bdf8;">463M</div>
                        <div class="highlight-stat-label">People living<br>with diabetes</div>
                    </div>
                    <div class="highlight-stat">
                        <div class="highlight-stat-val" style="color:#ffd60a;">1 in 3</div>
                        <div class="highlight-stat-label">Diabetics develop<br>some form of DR</div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

        with col_b:
            st.markdown("""
            <div class="sec-hdr">
                <div class="sec-hdr-icon">🏷️</div>
                <h3>DR Classification — APTOS Scale</h3>
            </div>
            """, unsafe_allow_html=True)

            for grade, dinfo in DR_INFO.items():
                st.markdown(f"""
                <div class="grade-row" style="--grade-color:{dinfo['color']};--grade-glow:{dinfo['glow']};">
                    <div class="grade-num">G{grade}</div>
                    <div class="grade-info">
                        <div class="grade-name" style="color:{dinfo['color']};">{dinfo['emoji']} {dinfo['name']}</div>
                        <div class="grade-desc">{dinfo['desc']}</div>
                        <div class="grade-action">📋 {dinfo['action']}</div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

    # ═══════════════════════════════════════════════════════════════
    # TAB 3 — MODEL DETAILS
    # ═══════════════════════════════════════════════════════════════
    with tab3:
        col_m1, col_m2 = st.columns([1, 1])

        with col_m1:
            st.markdown("""
            <div class="sec-hdr">
                <div class="sec-hdr-icon">🧠</div>
                <h3>EfficientNetB3 Architecture</h3>
            </div>
            """, unsafe_allow_html=True)

            arch_layers = [
                ("Input Layer","224 × 224 × 3 RGB fundus image","#38bdf8"),
                ("EfficientNetB3 Backbone","Pre-trained on ImageNet (1.2M images, 1000 classes)","#818cf8"),
                ("Global Average Pooling","Spatial feature aggregation from conv maps","#00e5a0"),
                ("Batch Normalization","Training stability & faster convergence","#ffd60a"),
                ("Dense(512) + Dropout(0.4)","High-level feature learning + regularization","#bf5af2"),
                ("Dense(256) + Dropout(0.3)","Refined classification features","#ff6b35"),
                ("Dense(5, Softmax)","DR Grade 0–4 class probability output","#38bdf8"),
            ]
            for i, (name, desc, color) in enumerate(arch_layers):
                st.markdown(f"""
                <div class="pipe-step">
                    <div class="pipe-num" style="background:linear-gradient(135deg,{color}22,{color}11);
                                color:{color};border:1px solid {color}33;">{i+1}</div>
                    <div class="pipe-content">
                        <div class="pipe-title" style="color:{color};">{name}</div>
                        <div class="pipe-desc">{desc}</div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("""
            <div class="sec-hdr" style="margin-top:1.5rem;">
                <div class="sec-hdr-icon">🔄</div>
                <h3>Two-Phase Training Strategy</h3>
            </div>
            """, unsafe_allow_html=True)

            phases = [
                ("Phase 1 — Feature Extraction",
                 "Backbone frozen. Custom classification head trained for rapid convergence.",
                 "20 epochs · LR 1e-3","#38bdf8"),
                ("Phase 2 — Fine-Tuning",
                 "Top 30 backbone layers unfrozen. End-to-end training adapts ImageNet features to retinal imaging.",
                 "15 epochs · LR 1e-5","#00e5a0"),
            ]
            for title, desc, meta, color in phases:
                st.markdown(f"""
                <div class="glass-card">
                    <div style="display:flex;justify-content:space-between;align-items:flex-start;margin-bottom:0.5rem;">
                        <h4 style="color:{color};margin:0;">{title}</h4>
                        <span style="background:{color}15;color:{color};border:1px solid {color}33;
                                     padding:0.2rem 0.6rem;border-radius:6px;font-size:0.72rem;
                                     font-weight:600;font-family:'JetBrains Mono',monospace;white-space:nowrap;">
                            {meta}
                        </span>
                    </div>
                    <p>{desc}</p>
                </div>
                """, unsafe_allow_html=True)

        with col_m2:
            st.markdown("""
            <div class="sec-hdr">
                <div class="sec-hdr-icon">⚗️</div>
                <h3>Ben Graham Preprocessing</h3>
            </div>
            """, unsafe_allow_html=True)

            preproc_steps = [
                ("Circle Crop","Detect and crop the circular fundus region, removing dark borders","#38bdf8"),
                ("Gaussian Blur Subtract","Subtract blurred version to enhance local contrast (Ben Graham method)","#00e5a0"),
                ("Resize to 224×224","Standardize dimensions for EfficientNetB3 input layer","#818cf8"),
                ("Normalize [0, 1]","Scale pixel intensities for stable gradient descent","#ffd60a"),
            ]
            for i, (title, desc, color) in enumerate(preproc_steps):
                st.markdown(f"""
                <div class="pipe-step">
                    <div class="pipe-num" style="background:linear-gradient(135deg,{color}22,{color}11);
                                color:{color};border:1px solid {color}33;">→</div>
                    <div class="pipe-content">
                        <div class="pipe-title" style="color:{color};">{title}</div>
                        <div class="pipe-desc">{desc}</div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("""
            <div class="sec-hdr" style="margin-top:1.5rem;">
                <div class="sec-hdr-icon">🔥</div>
                <h3>Grad-CAM Explainability</h3>
            </div>
            <div class="glass-card">
                <h4>What is Grad-CAM?</h4>
                <p>Gradient-weighted Class Activation Mapping (Grad-CAM) generates a
                <strong style="color:#38bdf8;">visual heatmap</strong> revealing which retinal regions
                influenced the model's decision.</p>
                <p style="margin-top:0.6rem;">
                    <span style="color:#ff2d55;font-weight:600;">🔴 Red/Hot</span> — High attention regions<br>
                    <span style="color:#38bdf8;font-weight:600;">🔵 Blue/Cool</span> — Low attention regions
                </p>
                <p style="margin-top:0.6rem;">This makes the AI <strong style="color:#38bdf8;">interpretable</strong>
                for clinical use — clinicians can verify the model focuses on lesions, not artifacts.</p>
            </div>

            <div class="sec-hdr" style="margin-top:1.5rem;">
                <div class="sec-hdr-icon">⚖️</div>
                <h3>Dataset Class Distribution</h3>
            </div>
            """, unsafe_allow_html=True)

            class_data = [
                ("No DR (Grade 0)","1,434","#00e5a0","48.9%"),
                ("Mild (Grade 1)","300","#ffd60a","10.2%"),
                ("Moderate (Grade 2)","808","#ff6b35","27.6%"),
                ("Severe (Grade 3)","154","#ff2d55","5.3%"),
                ("Proliferative (Grade 4)","234","#bf5af2","8.0%"),
            ]
            for cls, count, color, pct in class_data:
                st.markdown(f"""
                <div style="display:flex;align-items:center;gap:0.8rem;margin:0.5rem 0;
                            padding:0.6rem 0.8rem;background:rgba(8,20,50,0.3);border-radius:10px;
                            border:1px solid rgba(255,255,255,0.04);">
                    <div style="width:10px;height:10px;background:{color};border-radius:50%;
                                box-shadow:0 0 8px {color}66;flex-shrink:0;"></div>
                    <div style="flex:1;font-size:0.83rem;color:var(--text-secondary);">{cls}</div>
                    <div style="font-family:'JetBrains Mono',monospace;font-size:0.78rem;color:var(--text-muted);">{count}</div>
                    <div style="width:80px;height:5px;background:rgba(255,255,255,0.04);border-radius:100px;overflow:hidden;">
                        <div style="width:{pct};height:100%;background:{color};border-radius:100px;"></div>
                    </div>
                    <div style="font-family:'JetBrains Mono',monospace;font-size:0.78rem;color:{color};font-weight:700;width:38px;text-align:right;">{pct}</div>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("""
            <div style="background:rgba(56,189,248,0.04);border:1px solid rgba(56,189,248,0.12);
                        border-radius:8px;padding:0.6rem 0.9rem;font-size:0.78rem;
                        color:rgba(56,189,248,0.7);margin-top:0.6rem;">
                ⚖️ Inverse-frequency class weights applied during training to compensate for imbalance.
            </div>
            """, unsafe_allow_html=True)

    # ═══════════════════════════════════════════════════════════════
    # TAB 4 — SESSION HISTORY (Aggregate Stats, Bar Chart, Records Table)
    # ═══════════════════════════════════════════════════════════════
    with tab4:
        st.markdown("""
        <div class="sec-hdr">
            <div class="sec-hdr-icon">📊</div>
            <h3>Diagnostic Screening Session History</h3>
        </div>
        """, unsafe_allow_html=True)

        history_list = st.session_state.history

        if not history_list:
            st.markdown("""
            <div class="glass-card" style="text-align:center;padding:3rem 2rem;">
                <div style="font-size:3rem;margin-bottom:0.8rem;">📋</div>
                <div style="font-size:1.1rem;font-weight:600;color:var(--text-primary);margin-bottom:0.4rem;">
                    No Scans Analyzed Yet in this Session
                </div>
                <div style="color:var(--text-secondary);font-size:0.88rem;max-width:480px;margin:0 auto 1.5rem;">
                    Upload retinal fundus images in the "Analyze Image" tab or try one of the synthetic demo scans to track real-time session diagnostics.
                </div>
            </div>
            """, unsafe_allow_html=True)

        else:
            # Compute aggregate metrics
            total_scans = len(history_list)
            conf_values = [h["Confidence_Raw"] for h in history_list]
            avg_conf = np.mean(conf_values) * 100 if conf_values else 0.0

            grade_counts_raw = [h["Grade_Num"] for h in history_list]
            from collections import Counter
            c = Counter(grade_counts_raw)
            most_common_grade_num = c.most_common(1)[0][0]
            most_common_name = DR_INFO[most_common_grade_num]["name"]
            critical_cases = sum(1 for g in grade_counts_raw if g in [3, 4])

            # Header stats row
            st.markdown(f"""
            <div class="stats-row">
                <div class="stat-card" style="--bar-color:linear-gradient(90deg,#38bdf8,#818cf8);--glow-color:rgba(56,189,248,0.12);--val-color:#38bdf8;">
                    <div class="stat-value">{total_scans}</div>
                    <div class="stat-label">Total Scans</div>
                </div>
                <div class="stat-card" style="--bar-color:linear-gradient(90deg,#00e5a0,#38bdf8);--glow-color:rgba(0,229,160,0.1);--val-color:#00e5a0;">
                    <div class="stat-value">{avg_conf:.1f}%</div>
                    <div class="stat-label">Avg Confidence</div>
                </div>
                <div class="stat-card" style="--bar-color:linear-gradient(90deg,#ffd60a,#ff6b35);--glow-color:rgba(255,214,10,0.1);--val-color:#ffd60a;">
                    <div class="stat-value">Grade {most_common_grade_num}</div>
                    <div class="stat-label">Most Common Grade</div>
                </div>
                <div class="stat-card" style="--bar-color:linear-gradient(90deg,#ff2d55,#bf5af2);--glow-color:rgba(255,45,85,0.1);--val-color:#ff2d55;">
                    <div class="stat-value">{critical_cases}</div>
                    <div class="stat-label">Urgent / Sight Threatening</div>
                </div>
                <div class="stat-card" style="--bar-color:linear-gradient(90deg,#818cf8,#38bdf8);--glow-color:rgba(129,140,248,0.1);--val-color:#818cf8;">
                    <div class="stat-value">{len(set(h['Image Name'] for h in history_list))}</div>
                    <div class="stat-label">Unique Subjects</div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            # Chart and Table Columns
            col_chart, col_actions = st.columns([2, 1])
            with col_chart:
                st.markdown("""
                <div class="sec-hdr" style="margin-top:0.5rem;">
                    <div class="sec-hdr-icon">📈</div>
                    <h3>Session Grade Distribution</h3>
                </div>
                """, unsafe_allow_html=True)

                chart_data = {
                    "Grade 0 (No DR)": sum(1 for g in grade_counts_raw if g == 0),
                    "Grade 1 (Mild)": sum(1 for g in grade_counts_raw if g == 1),
                    "Grade 2 (Moderate)": sum(1 for g in grade_counts_raw if g == 2),
                    "Grade 3 (Severe)": sum(1 for g in grade_counts_raw if g == 3),
                    "Grade 4 (Proliferative)": sum(1 for g in grade_counts_raw if g == 4),
                }
                df_chart = pd.DataFrame(list(chart_data.items()), columns=["Severity", "Count"]).set_index("Severity")
                st.bar_chart(df_chart, color="#38bdf8")

            with col_actions:
                st.markdown("""
                <div class="sec-hdr" style="margin-top:0.5rem;">
                    <div class="sec-hdr-icon">⚙️</div>
                    <h3>Session Controls</h3>
                </div>
                """, unsafe_allow_html=True)

                st.markdown(f"""
                <div class="glass-card">
                    <h4>Session Snapshot</h4>
                    <p style="font-size:0.83rem;">
                        <strong>Primary Trend:</strong> {most_common_name}<br>
                        <strong>Total Evaluated:</strong> {total_scans} images<br>
                        <strong>Active Session Start:</strong> {history_list[0]['Timestamp'] if history_list else 'N/A'}
                    </p>
                </div>
                """, unsafe_allow_html=True)

                if st.button("🗑️ Clear Session History", use_container_width=True):
                    st.session_state.history = []
                    st.session_state.processed_keys = set()
                    st.rerun()

            # Session History Records Table
            st.markdown("""
            <div class="sec-hdr" style="margin-top:1.5rem;">
                <div class="sec-hdr-icon">📑</div>
                <h3>Detailed Prediction Records</h3>
            </div>
            """, unsafe_allow_html=True)

            display_cols = ["Image Name", "Predicted Grade", "Class Name", "Confidence", "Timestamp", "TTA"]
            df_table = pd.DataFrame(history_list)[display_cols]
            st.dataframe(df_table, use_container_width=True, hide_index=True)

    # ═══════════════════════════════════════════════════════════════
    # TAB 5 — MODEL EVALUATION (Metrics Table, QWK, Evaluation Plots)
    # ═══════════════════════════════════════════════════════════════
    with tab5:
        st.markdown("""
        <div class="sec-hdr">
            <div class="sec-hdr-icon">📈</div>
            <h3>Model Evaluation & Validation Benchmark</h3>
        </div>
        """, unsafe_allow_html=True)

        # Top benchmark metric cards (v2 measured results on held-out test set)
        st.markdown("""
        <div class="stats-row">
            <div class="stat-card" style="--bar-color:linear-gradient(90deg,#00e5a0,#38bdf8);--glow-color:rgba(0,229,160,0.15);--val-color:#00e5a0;">
                <div class="stat-value">0.8974</div>
                <div class="stat-label">QWK Score (v2 + TTA)</div>
            </div>
            <div class="stat-card" style="--bar-color:linear-gradient(90deg,#38bdf8,#818cf8);--glow-color:rgba(56,189,248,0.15);--val-color:#38bdf8;">
                <div class="stat-value">81.74%</div>
                <div class="stat-label">Test Accuracy (+29.1%)</div>
            </div>
            <div class="stat-card" style="--bar-color:linear-gradient(90deg,#818cf8,#bf5af2);--glow-color:rgba(129,140,248,0.15);--val-color:#818cf8;">
                <div class="stat-value">0.9453</div>
                <div class="stat-label">Macro AUC-ROC</div>
            </div>
            <div class="stat-card" style="--bar-color:linear-gradient(90deg,#ffd60a,#ff6b35);--glow-color:rgba(255,214,10,0.15);--val-color:#ffd60a;">
                <div class="stat-value">52.6%→81.7%</div>
                <div class="stat-label">v1 → v2 Jump</div>
            </div>
            <div class="stat-card" style="--bar-color:linear-gradient(90deg,#bf5af2,#ff2d55);--glow-color:rgba(191,90,242,0.15);--val-color:#bf5af2;">
                <div class="stat-value">586</div>
                <div class="stat-label">Hold-out Test Set</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        col_ev_a, col_ev_b = st.columns([1, 1])

        with col_ev_a:
            st.markdown("""
            <div class="sec-hdr" style="margin-top:0.5rem;">
                <div class="sec-hdr-icon">🎯</div>
                <h3>Per-Class Performance Matrix (v2 + 5x TTA)</h3>
            </div>
            <table class="eval-table">
                <thead>
                    <tr>
                        <th>DR Grade</th>
                        <th>Class Name</th>
                        <th>Precision</th>
                        <th>Recall</th>
                        <th>F1-Score</th>
                        <th>Support</th>
                    </tr>
                </thead>
                <tbody>
                    <tr>
                        <td><span style="color:#00e5a0;font-weight:700;">Grade 0</span></td>
                        <td>No DR</td>
                        <td>0.9618</td>
                        <td>0.9685</td>
                        <td>0.9652</td>
                        <td>286</td>
                    </tr>
                    <tr>
                        <td><span style="color:#ffd60a;font-weight:700;">Grade 1</span></td>
                        <td>Mild NPDR</td>
                        <td>0.5769</td>
                        <td>0.5000</td>
                        <td>0.5357</td>
                        <td>60</td>
                    </tr>
                    <tr>
                        <td><span style="color:#ff6b35;font-weight:700;">Grade 2</span></td>
                        <td>Moderate NPDR</td>
                        <td>0.7500</td>
                        <td>0.8519</td>
                        <td>0.7977</td>
                        <td>162</td>
                    </tr>
                    <tr>
                        <td><span style="color:#ff2d55;font-weight:700;">Grade 3</span></td>
                        <td>Severe NPDR</td>
                        <td>0.4333</td>
                        <td>0.4194</td>
                        <td>0.4262</td>
                        <td>31</td>
                    </tr>
                    <tr>
                        <td><span style="color:#bf5af2;font-weight:700;">Grade 4</span></td>
                        <td>Proliferative DR</td>
                        <td>0.6562</td>
                        <td>0.4468</td>
                        <td>0.5316</td>
                        <td>47</td>
                    </tr>
                </tbody>
            </table>
            """, unsafe_allow_html=True)

        with col_ev_b:
            st.markdown("""
            <div class="sec-hdr" style="margin-top:0.5rem;">
                <div class="sec-hdr-icon">📐</div>
                <h3>Understanding Quadratic Weighted Kappa (QWK)</h3>
            </div>
            <div class="glass-card">
                <h4>Why Quadratic Weighted Kappa?</h4>
                <p>
                    Standard accuracy penalizes all misclassifications uniformly. However, in medical grading,
                    confusing <strong>Grade 0 (Healthy)</strong> with <strong>Grade 1 (Mild)</strong> is clinically far less dangerous
                    than confusing <strong>Grade 0</strong> with <strong>Grade 4 (Proliferative DR)</strong>.
                </p>
                <p style="margin-top:0.8rem;">
                    <strong>Quadratic Weighted Kappa (QWK)</strong> scales penalization quadratically:
                </p>
                <div style="background:rgba(56,189,248,0.06);border:1px solid rgba(56,189,248,0.2);padding:0.7rem;border-radius:8px;font-family:'JetBrains Mono',monospace;font-size:0.82rem;color:#38bdf8;margin:0.8rem 0;">
                    w_{i,j} = (i - j)^2 / (N - 1)^2
                </div>
                <p>
                    Fixing the double-rescaling bug (<code>[0, 255]</code> EfficientNet input) and properly unfreezing top backbone layers
                    improved QWK from <strong style="color:#ffd60a;">0.1403 (v1)</strong> to <strong style="color:#00e5a0;">0.8974 (v2 + 5x TTA)</strong>.
                </p>
            </div>
            """, unsafe_allow_html=True)

        # ── Evaluation Plots Check & Display ──────────────────────
        st.markdown("""
        <div class="sec-hdr" style="margin-top:1.5rem;">
            <div class="sec-hdr-icon">🖼️</div>
            <h3>Diagnostic Evaluation Visualizations</h3>
        </div>
        """, unsafe_allow_html=True)

        cm_file = next((p for p in [os.path.join(EVAL_DIR, "confusion_matrix.png"), os.path.join(MODELS_DIR, "confusion_matrix.png")] if os.path.exists(p)), None)
        roc_file = next((p for p in [os.path.join(EVAL_DIR, "roc_curves.png"), os.path.join(MODELS_DIR, "roc_curves.png")] if os.path.exists(p)), None)
        pc_file = os.path.join(EVAL_DIR, "per_class_metrics.png") if os.path.exists(os.path.join(EVAL_DIR, "per_class_metrics.png")) else None
        history_file = next((p for p in [os.path.join(EVAL_DIR, "training_history.png"), os.path.join(MODELS_DIR, "training_history.png"), os.path.join(MODELS_DIR, "efficientnet_phase1_history.png")] if os.path.exists(p)), None)
        gc_file = os.path.join(EVAL_DIR, "gradcam_sample.png") if os.path.exists(os.path.join(EVAL_DIR, "gradcam_sample.png")) else None

        has_any_plot = cm_file or roc_file or history_file or pc_file or gc_file

        if has_any_plot:
            col_p1, col_p2 = st.columns(2)
            if cm_file:
                with col_p1:
                    st.markdown('<div class="img-display-card"><div class="img-display-label">📊 Confusion Matrix</div>', unsafe_allow_html=True)
                    st.image(cm_file, width="stretch")
                    st.markdown('</div>', unsafe_allow_html=True)

            if roc_file:
                with col_p2:
                    st.markdown('<div class="img-display-card"><div class="img-display-label">📈 Multiclass ROC Curves</div>', unsafe_allow_html=True)
                    st.image(roc_file, width="stretch")
                    st.markdown('</div>', unsafe_allow_html=True)

            col_p3, col_p4 = st.columns(2)
            if pc_file:
                with col_p3:
                    st.markdown('<div class="img-display-card" style="margin-top:1rem;"><div class="img-display-label">🎯 Per-Class Precision / Recall / F1</div>', unsafe_allow_html=True)
                    st.image(pc_file, width="stretch")
                    st.markdown('</div>', unsafe_allow_html=True)

            if history_file:
                with col_p4:
                    st.markdown('<div class="img-display-card" style="margin-top:1rem;"><div class="img-display-label">📉 Training & Validation Dynamics</div>', unsafe_allow_html=True)
                    st.image(history_file, width="stretch")
                    st.markdown('</div>', unsafe_allow_html=True)

            if gc_file:
                st.markdown('<div class="img-display-card" style="margin-top:1rem;"><div class="img-display-label">🔥 Grad-CAM Explainability Gallery (Moderate / Proliferative / Severe DR)</div>', unsafe_allow_html=True)
                st.image(gc_file, width="stretch")
                st.markdown('</div>', unsafe_allow_html=True)

        else:
            st.markdown("""
            <div class="glass-card" style="border:1px dashed rgba(56,189,248,0.3);text-align:center;padding:2.8rem 2rem;">
                <div style="font-size:2.5rem;margin-bottom:0.6rem;">📈</div>
                <div style="font-size:1.15rem;font-weight:700;color:var(--accent);margin-bottom:0.5rem;">
                    Run python src/evaluate.py to generate evaluation plots
                </div>
                <div style="color:var(--text-secondary);font-size:0.88rem;max-width:540px;margin:0 auto 1.4rem;line-height:1.6;">
                    The evaluation suite generates high-resolution confusion matrices, multi-class ROC curves,
                    and per-class precision/recall metrics directly from the test split.
                </div>
                <code style="background:rgba(56,189,248,0.1);color:#38bdf8;padding:0.5rem 1.2rem;border-radius:8px;font-size:0.92rem;font-family:'JetBrains Mono',monospace;border:1px solid rgba(56,189,248,0.25);">
                    python src/evaluate.py
                </code>
            </div>
            """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
