from facial_expression_recognition import *
from Backend import *

import hashlib
import html
import os
import random

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

# =============================================================================
# Page Configuration (must be the first Streamlit command)
# =============================================================================
st.set_page_config(
    page_title="MindBloom — Gentle Wellness Check-In",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =============================================================================
# Constants & Backend Mappings (preserved for full model compatibility)
# =============================================================================
OPTIONS1_ENCODING = {"Usually": 3, "Sometimes": 2, "Seldom": 1, "Most-Often": 0}
OPTIONS2_ENCODING = {"YES": 1, "NO": 0}
OPTIONS3_ENCODING = {i: i - 1 for i in range(1, 10)}
OPTIONS4_ENCODING = {
    "Bipolar Type-1": 0,
    "Bipolar Type-2": 1,
    "Depression": 2,
    "Normal": 3,
}
REVERSE_OPTIONS4_ENCODING = {v: k for k, v in OPTIONS4_ENCODING.items()}

OPTIONS1_REV_ENCODING = {v: k for k, v in OPTIONS1_ENCODING.items()}
OPTIONS2_REV_ENCODING = {0: "NO", 1: "YES"}
OPTIONS3_REV_ENCODING = {i: i + 1 for i in range(9)}

# Internal feature names passed to the trained model & SHAP (kept exact)
FEATURE_NAMES = [
    "Sadness",
    "Euphoric",
    "Exhausted",
    "Sleep disorder",
    "Mood Swing",
    "Suicidal thoughts",
    "Anorxiae",
    "Authority Respect",
    "Try-Explanation",
    "Aggressive Response",
    "Ignore & Move-On",
    "Nervous Break-down",
    "Admit Mistakes",
    "Overthinking",
    "Sexual Activity",
    "Concentration",
    "Optimism",
]

# Warm, human-friendly display labels shown in the UI
DISPLAY_FEATURE_NAMES = {
    "Sadness": "Sadness",
    "Euphoric": "High Energy / Euphoria",
    "Exhausted": "Fatigue & Exhaustion",
    "Sleep disorder": "Sleep Quality",
    "Mood Swing": "Mood Shifts",
    "Suicidal thoughts": "Thoughts of Self-Harm",
    "Anorxiae": "Appetite & Eating Habits",
    "Authority Respect": "Ease with Authority",
    "Try-Explanation": "Working Through Conflicts",
    "Aggressive Response": "Anger / Frustration Response",
    "Ignore & Move-On": "Letting Things Go",
    "Nervous Break-down": "Feeling Overwhelmed",
    "Admit Mistakes": "Owning Mistakes",
    "Overthinking": "Overthinking",
    "Sexual Activity": "Intimacy & Drive",
    "Concentration": "Focus & Concentration",
    "Optimism": "Hope & Optimism",
}

FAMILIAR_OPTIONS = {
    "Rarely": "Seldom",
    "Occasionally": "Sometimes",
    "Frequently": "Most-Often",
    "Almost Always": "Usually",
}
REVERSE_FAMILIAR_OPTIONS = {v: k for k, v in FAMILIAR_OPTIONS.items()}
DISPLAY_FREQ_OPTIONS = ["Select an option"] + list(FAMILIAR_OPTIONS.keys())

AFFIRMATIONS = [
    "Small gentle steps still carry you forward. 🌱",
    "You deserve the same kindness you offer everyone else. 💛",
    "A slow day does not undo your progress. Take a soft breath. ☁️",
    "Checking in with yourself is an act of courage and care. ✨",
    "Your feelings are visitors — you don't have to face them alone. 🌿",
    "Even under cloudy skies, the sun is still quietly shining. ☀️",
    "Rest is productive. Pause whenever your mind asks for quiet. 🌸",
]

EXPRESSION_META = {
    "happy": {
        "emoji": "😊",
        "title": "Bright & Happy",
        "message": "It's lovely to see a warm smile today! Let's capture how you've been feeling overall.",
        "bg": "#e6f5ee",
        "border": "#a7d7bf",
        "color": "#1f5c45",
    },
    "neutral": {
        "emoji": "😌",
        "title": "Calm & Neutral",
        "message": "You look peaceful and grounded. Take your time reflecting on the questions below.",
        "bg": "#eaf2f8",
        "border": "#b8d0e3",
        "color": "#28506e",
    },
    "sad": {
        "emoji": "💙",
        "title": "Soft / Sad",
        "message": "It's completely okay to have heavier days. We're glad you're checking in with yourself.",
        "bg": "#eef2fb",
        "border": "#c1cceb",
        "color": "#344875",
    },
    "angry": {
        "emoji": "🌬️",
        "title": "Tense / Frustrated",
        "message": "Carrying tension is exhausting. Try one slow breath before stepping into the check-in.",
        "bg": "#fdf0e8",
        "border": "#f0c7ad",
        "color": "#7a4425",
    },
    "fear": {
        "emoji": "🤗",
        "title": "Worried / Uneasy",
        "message": "You're safe here. Go at your own pace — you can adjust every pre-filled answer freely.",
        "bg": "#f3effa",
        "border": "#cfc2ea",
        "color": "#4f3e7a",
    },
    "disgust": {
        "emoji": "🌿",
        "title": "Uncomfortable",
        "message": "Something might feel off lately, and noticing it is a great first step. Let's reflect gently.",
        "bg": "#eef5ec",
        "border": "#c1d8bc",
        "color": "#385934",
    },
    "surprise": {
        "emoji": "✨",
        "title": "Surprised / Alert",
        "message": "Looks like you're feeling attentive right now! Let's check in on your recent weeks.",
        "bg": "#fef6e7",
        "border": "#f0d49d",
        "color": "#78531b",
    },
}

RESULT_META = {
    "Normal": {
        "emoji": "🌻",
        "display_title": "Balanced & Thriving",
        "badge": "Positive Wellness Signal",
        "accent": "#2d7d62",
        "bg": "linear-gradient(135deg, #e7f7ef 0%, #f4fbf7 100%)",
        "border": "#9ed6bc",
        "summary": (
            "Your responses suggest a steady, balanced emotional state right now. "
            "Celebrate what's working for you — your habits and care are paying off!"
        ),
        "tips": [
            ("☀️", "Keep your rhythm", "Protect the sleep, movement, and connection habits that already feel good."),
            ("📓", "Capture the good", "Jot down one small moment that made you smile today to revisit later."),
            ("🤝", "Share a kind word", "Checking in with a friend boosts happiness for both of you."),
        ],
    },
    "Depression": {
        "emoji": "💙",
        "display_title": "Low Mood Signals Noticed",
        "badge": "Gentle Check-In Recommended",
        "accent": "#3b6590",
        "bg": "linear-gradient(135deg, #ebf2fc 0%, #f5f8fd 100%)",
        "border": "#b5cceb",
        "summary": (
            "It sounds like you've been carrying a lot lately. Please remember: this isn't a medical "
            "diagnosis — just a gentle sign that extra rest, kindness toward yourself, and talking "
            "with someone you trust could feel really supportive."
        ),
        "tips": [
            ("🚶", "Tiny sunlight break", "Even 5–10 minutes near a window or outdoors can gently lift your energy."),
            ("💬", "Lean on someone safe", "Text a close friend, family member, or counselor — you don't have to carry this alone."),
            ("💧", "Start wonderfully small", "One glass of water, a warm meal, or an earlier bedtime counts as a real win."),
        ],
    },
    "Bipolar Type-1": {
        "emoji": "🌈",
        "display_title": "Strong Mood & Energy Shifts Noticed",
        "badge": "Supportive Reflection Suggested",
        "accent": "#6a5494",
        "bg": "linear-gradient(135deg, #f3eefc 0%, #faf8fe 100%)",
        "border": "#cbbbe8",
        "summary": (
            "Your answers reflect noticeable shifts in energy, sleep, or emotions. This is not a "
            "clinical diagnosis, and having ups and downs doesn't define you. Sharing these patterns "
            "with a caring healthcare professional can bring real clarity and steadiness."
        ),
        "tips": [
            ("🌙", "Anchor your sleep", "Keeping a consistent bedtime and wake window helps steady daily energy."),
            ("🗓️", "Track gentle patterns", "Noting sleep, mood, and energy in a quick daily log helps spot triggers early."),
            ("🩺", "Talk with a professional", "A counselor or doctor can help tailor practical tools that fit your life."),
        ],
    },
    "Bipolar Type-2": {
        "emoji": "🌸",
        "display_title": "Recurring Mood Fluctuations Noticed",
        "badge": "Supportive Reflection Suggested",
        "accent": "#7b538c",
        "bg": "linear-gradient(135deg, #f7eef9 0%, #fcf8fd 100%)",
        "border": "#d6bade",
        "summary": (
            "Your responses show a mix of low-energy stretches and brighter or more intense periods. "
            "This isn't a diagnosis — it's simply a helpful signal to slow down, notice your rhythms, "
            "and consider checking in with a supportive mental health professional."
        ),
        "tips": [
            ("🫁", "Ground in the moment", "Use the 4-4-4 breathing circle in the sidebar whenever thoughts feel loud."),
            ("🛌", "Gentle daily structure", "Regular meals, calm evenings, and steady wake times help smooth emotional swings."),
            ("💌", "Invite steady support", "Letting a trusted person or therapist know how your week feels makes things lighter."),
        ],
    },
}

QUESTION_LABELS = {
    "q1": "Sadness",
    "q2": "Euphoric / High Energy",
    "q3": "Exhausted",
    "q4": "Sleep Quality",
    "q5": "Mood Swings",
    "q6": "Thoughts of Self-Harm",
    "q7": "Appetite & Eating Habits",
    "q8": "Respect for Authority",
    "q9": "Working Through Conflicts",
    "q10": "Aggressive / Angry Response",
    "q11": "Ignore & Move On",
    "q12": "Feeling Overwhelmed",
    "q13": "Admitting Mistakes",
    "q14": "Overthinking",
}

# =============================================================================
# Custom CSS — Serene, Warm, Uplifting Design System
# =============================================================================
def inject_custom_css():
    st.markdown(
        """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&family=Quicksand:wght@600;700&display=swap');

:root {
  --mb-bg-1: #fbfaf6;
  --mb-bg-2: #edf7f2;
  --mb-bg-3: #f3f0fa;
  --mb-surface: #ffffff;
  --mb-ink: #1e3630;
  --mb-muted: #556d67;
  --mb-primary: #3b7d6e;
  --mb-primary-dark: #2c6256;
  --mb-primary-soft: #e3f2ec;
  --mb-border: #d7e6df;
  --mb-shadow: 0 10px 30px rgba(42, 92, 80, 0.07);
}

html, body, [class*="css"] {
  font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
  color: var(--mb-ink);
}

[data-testid="stAppViewContainer"] {
  background: radial-gradient(circle at 12% 10%, #e9f6ef 0%, transparent 45%),
              radial-gradient(circle at 88% 8%, #f3edfc 0%, transparent 42%),
              radial-gradient(circle at 80% 88%, #fdf2e8 0%, transparent 40%),
              linear-gradient(180deg, var(--mb-bg-1) 0%, var(--mb-bg-2) 100%);
  color: var(--mb-ink);
}

[data-testid="stHeader"] {
  background: transparent;
}

[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #f5faf7 0%, #f6f3fb 100%);
  border-right: 1px solid #dfeae4;
}

[data-testid="stSidebar"] * {
  color: var(--mb-ink);
}

h1, h2, h3, .mb-heading {
  font-family: 'Quicksand', 'Plus Jakarta Sans', sans-serif !important;
  color: var(--mb-ink) !important;
  letter-spacing: -0.01em;
}

.mb-hero {
  background: linear-gradient(135deg, rgba(255,255,255,0.92) 0%, rgba(235,247,241,0.92) 55%, rgba(244,239,252,0.92) 100%);
  border: 1px solid #d5e7de;
  border-radius: 26px;
  padding: 2rem 2.2rem;
  box-shadow: var(--mb-shadow);
  margin-bottom: 1.4rem;
}

.mb-pill {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  background: #e2f2eb;
  color: #295e50;
  border: 1px solid #c3e2d5;
  font-weight: 600;
  font-size: 0.82rem;
  padding: 0.32rem 0.9rem;
  border-radius: 999px;
  margin-bottom: 0.75rem;
}

.mb-hero-title {
  font-family: 'Quicksand', sans-serif;
  font-size: clamp(2rem, 4vw, 2.75rem);
  font-weight: 700;
  color: #19332d;
  margin: 0 0 0.45rem 0;
  line-height: 1.15;
}

.mb-hero-sub {
  font-size: 1.05rem;
  color: #46615a;
  max-width: 680px;
  margin: 0;
  line-height: 1.6;
}

.mb-note {
  margin-top: 0.95rem;
  font-size: 0.84rem;
  color: #5b736c;
}

/* Step progress tracker */
.mb-steps {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 0.85rem;
  margin: 0.4rem 0 1.5rem 0;
}

.mb-step {
  background: rgba(255,255,255,0.72);
  border: 1px solid #dce9e3;
  border-radius: 18px;
  padding: 0.85rem 1.05rem;
  display: flex;
  align-items: center;
  gap: 0.75rem;
  transition: all 0.25s ease;
}

.mb-step.active {
  background: #ffffff;
  border-color: #6aa897;
  box-shadow: 0 8px 20px rgba(59, 125, 110, 0.12);
}

.mb-step.done {
  background: #eaf6f0;
  border-color: #a6d5c1;
}

.mb-step-num {
  width: 34px;
  height: 34px;
  border-radius: 50%;
  display: flex;
  align-items: center;
  justify-content: center;
  font-weight: 700;
  font-size: 0.9rem;
  background: #e9efec;
  color: #4b665f;
  flex-shrink: 0;
}

.mb-step.active .mb-step-num {
  background: var(--mb-primary);
  color: #ffffff;
}

.mb-step.done .mb-step-num {
  background: #2f8569;
  color: #ffffff;
}

.mb-step-label {
  font-weight: 700;
  font-size: 0.92rem;
  color: #1f3933;
  line-height: 1.2;
}

.mb-step-desc {
  font-size: 0.78rem;
  color: #5c756e;
  margin-top: 2px;
}

/* Cards */
.mb-card {
  background: rgba(255,255,255,0.92);
  border: 1px solid #dbe9e3;
  border-radius: 22px;
  padding: 1.4rem 1.5rem;
  box-shadow: var(--mb-shadow);
  margin-bottom: 1rem;
}

.mb-section-banner {
  border-radius: 18px;
  padding: 1rem 1.25rem;
  margin: 0.4rem 0 1rem 0;
  border: 1px solid transparent;
}

.mb-section-banner h3 {
  margin: 0 0 0.2rem 0;
  font-size: 1.22rem !important;
}

.mb-section-banner p {
  margin: 0;
  font-size: 0.9rem;
  color: #4c645e;
}

.mb-sec-emotions {
  background: linear-gradient(135deg, #e9f6ef 0%, #f4fbf7 100%);
  border-color: #c5e3d5;
}

.mb-sec-behavior {
  background: linear-gradient(135deg, #f3eefc 0%, #faf7ff 100%);
  border-color: #d6c9ef;
}

.mb-sec-scale {
  background: linear-gradient(135deg, #fef4e9 0%, #fffaf4 100%);
  border-color: #f3d6b8;
}

/* Expression status banner */
.mb-emotion-card {
  border-radius: 20px;
  padding: 1.25rem 1.4rem;
  border: 1.5px solid;
  margin-bottom: 0.85rem;
}

.mb-emotion-title {
  font-family: 'Quicksand', sans-serif;
  font-size: 1.35rem;
  font-weight: 700;
  margin: 0.25rem 0 0.35rem 0;
}

/* Result Hero Card */
.mb-result-hero {
  border-radius: 24px;
  padding: 1.8rem 2rem;
  border: 1.5px solid;
  box-shadow: var(--mb-shadow);
  margin-bottom: 1.2rem;
}

.mb-tip-card {
  background: #ffffff;
  border: 1px solid #dbe9e3;
  border-radius: 18px;
  padding: 1.1rem 1.2rem;
  height: 100%;
  box-shadow: 0 4px 14px rgba(42, 92, 80, 0.05);
}

.mb-tip-title {
  font-weight: 700;
  font-size: 0.96rem;
  color: #1e3630;
  margin: 0.35rem 0 0.25rem 0;
}

.mb-tip-text {
  font-size: 0.85rem;
  color: #536b65;
  line-height: 1.5;
  margin: 0;
}

/* Crisis / Support Banner */
.mb-support-banner {
  background: linear-gradient(135deg, #fff3ee 0%, #fff9f6 100%);
  border: 1.5px solid #f2c0ad;
  border-radius: 18px;
  padding: 1.15rem 1.35rem;
  margin: 0.9rem 0 1.2rem 0;
}

.mb-support-banner h4 {
  font-family: 'Quicksand', sans-serif;
  color: #7c3820 !important;
  margin: 0 0 0.35rem 0;
  font-size: 1.08rem;
}

.mb-support-banner p {
  margin: 0;
  font-size: 0.9rem;
  color: #5c3a2c;
  line-height: 1.55;
}

/* Counterfactual suggestion cards */
.mb-shift-card {
  background: linear-gradient(135deg, #ffffff 0%, #f1faf5 100%);
  border: 1px solid #cbe5d8;
  border-radius: 18px;
  padding: 1.1rem 1.2rem;
  height: 100%;
  box-shadow: 0 6px 16px rgba(42, 92, 80, 0.06);
}

.mb-shift-gain {
  display: inline-block;
  background: #dff3ea;
  color: #1e6248;
  font-weight: 700;
  font-size: 0.82rem;
  padding: 0.22rem 0.65rem;
  border-radius: 999px;
  margin-bottom: 0.5rem;
}

/* Sidebar Breathing Orb */
.mb-breath-box {
  background: #ffffff;
  border: 1px solid #dfd6f0;
  border-radius: 20px;
  padding: 1.1rem 0.95rem 1rem 0.95rem;
  text-align: center;
  margin: 0.85rem 0;
  box-shadow: 0 6px 18px rgba(94, 80, 143, 0.07);
}

.mb-orb-wrap {
  height: 112px;
  display: flex;
  align-items: center;
  justify-content: center;
  margin: 0.4rem 0;
}

.mb-orb {
  width: 68px;
  height: 68px;
  border-radius: 50%;
  background: radial-gradient(circle at 35% 35%, #b8e6d5 0%, #6cb29d 58%, #8f84bf 100%);
  box-shadow: 0 0 0 12px rgba(108, 178, 157, 0.16), 0 0 0 24px rgba(143, 132, 191, 0.08);
  animation: mbBreathe 10s ease-in-out infinite;
}

@keyframes mbBreathe {
  0%, 100% { transform: scale(0.84); opacity: 0.82; }
  40%, 55% { transform: scale(1.22); opacity: 1; }
}

.mb-breath-cue::after {
  content: "Inhale slowly…";
  font-size: 0.84rem;
  font-weight: 600;
  color: #4f427a;
  animation: mbCue 10s infinite;
}

@keyframes mbCue {
  0%, 35% { content: "Breathe in gently…"; }
  36%, 55% { content: "Hold softly…"; }
  56%, 100% { content: "Breathe out slowly…"; }
}

.mb-affirmation {
  background: linear-gradient(135deg, #fff8eb 0%, #f4fbf7 100%);
  border: 1px solid #e9e0c5;
  border-radius: 18px;
  padding: 1rem 1.05rem;
  font-size: 0.92rem;
  line-height: 1.5;
  color: #364e47;
  font-weight: 500;
  margin-bottom: 0.65rem;
}

/* Native Streamlit widgets polish */
div[data-testid="stForm"] {
  background: rgba(255,255,255,0.68);
  border: 1px solid #d9e7e0;
  border-radius: 24px;
  padding: 1.5rem 1.6rem 1.6rem 1.6rem;
  box-shadow: var(--mb-shadow);
}

div[data-testid="stVerticalBlockBorderWrapper"] {
  background: rgba(255,255,255,0.94);
  border: 1px solid #deebe5 !important;
  border-radius: 18px !important;
  box-shadow: 0 4px 12px rgba(42, 92, 80, 0.04);
}

div[data-testid="stFormSubmitButton"] > button,
div[data-testid="stButton"] > button {
  background: linear-gradient(135deg, #3b7d6e 0%, #4e9887 100%) !important;
  color: #ffffff !important;
  border: none !important;
  border-radius: 999px !important;
  padding: 0.65rem 1.6rem !important;
  font-weight: 700 !important;
  font-size: 0.98rem !important;
  box-shadow: 0 8px 20px rgba(59, 125, 110, 0.22) !important;
  transition: transform 0.18s ease, box-shadow 0.18s ease !important;
}

div[data-testid="stFormSubmitButton"] > button:hover,
div[data-testid="stButton"] > button:hover {
  transform: translateY(-2px);
  box-shadow: 0 12px 24px rgba(59, 125, 110, 0.28) !important;
}

div[data-testid="stFormSubmitButton"] > button p,
div[data-testid="stButton"] > button p {
  color: #ffffff !important;
}

/* Soft tabs */
button[data-baseweb="tab"] {
  border-radius: 999px !important;
  padding: 0.45rem 1rem !important;
  font-weight: 600 !important;
  color: #3f5c55 !important;
}

button[data-baseweb="tab"][aria-selected="true"] {
  background: #e1f2ea !important;
  color: #1f5547 !important;
}

div[data-baseweb="tab-highlight"] {
  background-color: transparent !important;
}

div[data-baseweb="tab-list"] {
  gap: 0.45rem;
  margin-bottom: 0.65rem;
}

/* Legend chips */
.mb-scale-legend {
  display: flex;
  flex-wrap: wrap;
  gap: 0.6rem;
  margin-bottom: 1rem;
  justify-content: center;
}

.mb-legend-chip {
  font-size: 0.82rem;
  font-weight: 600;
  padding: 0.35rem 0.85rem;
  border-radius: 999px;
}

.mb-caption {
  font-size: 0.81rem;
  color: #5c756e;
  margin-top: -0.35rem;
  line-height: 1.45;
}

@media (max-width: 768px) {
  .mb-steps {
    grid-template-columns: 1fr;
  }
  .mb-hero {
    padding: 1.4rem 1.35rem;
  }
}
</style>
""",
        unsafe_allow_html=True,
    )


# =============================================================================
# Helper Functions
# =============================================================================
def get_default_values(label):
    """Return initial questionnaire defaults based on detected facial expression."""
    defaults = {f"q{i}": None for i in range(1, 18)}

    mapping = {
        "angry": {"q2": "Seldom", "q3": "Usually", "q4": "Usually", "q10": "YES"},
        "disgust": {"q2": "Seldom", "q3": "Sometimes", "q4": "Sometimes", "q10": "NO"},
        "fear": {"q2": "Seldom", "q3": "Usually", "q4": "Usually", "q10": "NO"},
        "happy": {"q2": "Usually", "q3": "Seldom", "q4": "Seldom", "q10": "NO"},
        "neutral": {"q2": "Sometimes", "q3": "Sometimes", "q4": "Sometimes", "q10": "NO"},
        "sad": {"q2": "Seldom", "q3": "Usually", "q4": "Usually", "q10": "NO"},
        "surprise": {"q2": "Most-Often", "q3": "Sometimes", "q4": "Sometimes", "q10": "NO"},
    }

    if label in mapping:
        defaults.update(mapping[label])
    return defaults


def render_sidebar():
    if "affirmation_idx" not in st.session_state:
        st.session_state.affirmation_idx = random.randrange(len(AFFIRMATIONS))

    with st.sidebar:
        st.markdown(
            """
<div style="text-align:center; padding: 0.4rem 0 0.8rem 0;">
<div style="font-size:2.1rem; line-height:1;">🌿</div>
<div style="font-family:'Quicksand',sans-serif; font-size:1.35rem; font-weight:700; color:#1e3630; margin-top:0.25rem;">MindBloom</div>
<div style="font-size:0.82rem; color:#5a746d;">Your gentle daily wellness space</div>
</div>
""",
            unsafe_allow_html=True,
        )

        quote = html.escape(AFFIRMATIONS[st.session_state.affirmation_idx])
        st.markdown(
            f'<div class="mb-affirmation"><strong>Today\'s Kind Thought</strong><br>{quote}</div>',
            unsafe_allow_html=True,
        )
        if st.button("✨ Another Kind Thought", use_container_width=True):
            next_idx = (st.session_state.affirmation_idx + 1) % len(AFFIRMATIONS)
            st.session_state.affirmation_idx = next_idx
            st.rerun()

        st.markdown(
            """
<div class="mb-breath-box">
<div style="font-family:'Quicksand',sans-serif; font-weight:700; font-size:0.98rem; color:#3d3263;">Take a Calm Moment</div>
<div class="mb-orb-wrap"><div class="mb-orb"></div></div>
<div class="mb-breath-cue"></div>
<div style="font-size:0.75rem; color:#6b6187; margin-top:0.35rem;">Follow the glowing circle for 2–3 slow breaths.</div>
</div>
""",
            unsafe_allow_html=True,
        )

        st.markdown(
            """
<div class="mb-card" style="padding:1rem 1.05rem; margin-top:0.6rem; border-color:#e8dfd6; background:#fffaf6;">
<div style="font-weight:700; font-size:0.88rem; color:#6e472c; margin-bottom:0.3rem;">💛 Need Someone to Talk To?</div>
<div style="font-size:0.8rem; color:#5f4c40; line-height:1.5;">
Free, confidential support is always available:<br>
• <strong>India (Tele-MANAS):</strong> 14416<br>
• <strong>US &amp; Canada:</strong> Call/text 988<br>
• <strong>Global:</strong> findahelpline.com
</div>
</div>
""",
            unsafe_allow_html=True,
        )

        st.caption("🔒 Your check-in photo is saved locally only for expression detection.")


def render_hero():
    st.markdown(
        """
<div class="mb-hero">
<div class="mb-pill">🌿 Safe · Gentle · Judgment-Free</div>
<h1 class="mb-hero-title">Welcome to MindBloom</h1>
<p class="mb-hero-sub">
Take a calm two-minute pause to check in with how you've been feeling. We pair a quick, friendly smile check with a warm reflection survey to share personalized, encouraging wellness insights.
</p>
<div class="mb-note">
💡 Remember: this tool is here to support self-awareness and gentle reflection — it is <strong>not</strong> a medical diagnosis.
</div>
</div>
""",
        unsafe_allow_html=True,
    )


def render_steps(current_step, container=None):
    steps = [
        (1, "Quick Photo Check", "Capture or upload a snapshot"),
        (2, "Gentle Reflection", "17 quick, judgment-free prompts"),
        (3, "Personal Insights", "Supportive guidance & ideas"),
    ]
    items_html = []
    for num, label, desc in steps:
        if num < current_step:
            cls, badge = "done", "✓"
        elif num == current_step:
            cls, badge = "active", str(num)
        else:
            cls, badge = "", str(num)
        items_html.append(
            f'<div class="mb-step {cls}">'
            f'<div class="mb-step-num">{badge}</div>'
            f'<div><div class="mb-step-label">{label}</div>'
            f'<div class="mb-step-desc">{desc}</div></div></div>'
        )
    target = container if container is not None else st
    target.markdown(f'<div class="mb-steps">{"".join(items_html)}</div>', unsafe_allow_html=True)


def render_support_banner():
    st.markdown(
        """
<div class="mb-support-banner">
<h4>🤗 You Are Not Alone — Warm Support Is Right Here</h4>
<p>
Because you shared that things have felt painfully heavy or that you've had thoughts of self-harm, please consider reaching out to someone who cares right away. Talking with a trained, kind listener is free and confidential:<br>
<strong>India (Tele-MANAS):</strong> 14416 or 1-800-891-4416 &nbsp;·&nbsp;
<strong>US &amp; Canada:</strong> Call or text <strong>988</strong> &nbsp;·&nbsp;
<strong>Worldwide:</strong> <a href="https://findahelpline.com/" target="_blank" style="color:#8f3c1e; font-weight:700;">findahelpline.com</a>
</p>
</div>
""",
        unsafe_allow_html=True,
    )


def user_interface(default_values):
    """Render the warm, grouped 17-question check-in form."""
    def get_select_index(options, default):
        return options.index(default) if default in options else 0

    def get_display_index(default_backend_value):
        friendly = REVERSE_FAMILIAR_OPTIONS.get(default_backend_value)
        return DISPLAY_FREQ_OPTIONS.index(friendly) if friendly in DISPLAY_FREQ_OPTIONS else 0

    def freq_card(title, caption, default_val, key):
        with st.container(border=True):
            chosen = st.selectbox(
                title,
                DISPLAY_FREQ_OPTIONS,
                index=get_display_index(default_val),
                key=key,
            )
            st.markdown(f'<div class="mb-caption">{html.escape(caption)}</div>', unsafe_allow_html=True)
        return FAMILIAR_OPTIONS.get(chosen)

    def yes_no_card(title, caption, default_val, key):
        options = ["Select an option", "YES", "NO"]
        with st.container(border=True):
            val = st.radio(
                title,
                options,
                index=get_select_index(options, default_val),
                horizontal=True,
                key=key,
            )
            st.markdown(f'<div class="mb-caption">{html.escape(caption)}</div>', unsafe_allow_html=True)
        return val

    with st.form(key="mental_health_form"):
        # Section 1: Feelings & Emotions
        st.markdown(
            """
<div class="mb-section-banner mb-sec-emotions">
<h3>🌤️ Part 1 · Feelings &amp; Emotions</h3>
<p>How often have these feelings visited you over the past few weeks?</p>
</div>
""",
            unsafe_allow_html=True,
        )

        col1, col2 = st.columns(2, gap="medium")
        with col1:
            q1 = freq_card(
                "Sadness",
                "Feeling down, blue, or emotionally heavy.",
                default_values["q1"],
                "mb_q1",
            )
            q3 = freq_card(
                "Exhausted",
                "Deep physical or emotional tiredness that rest doesn't fully ease.",
                default_values["q3"],
                "mb_q3",
            )
        with col2:
            q2 = freq_card(
                "Euphoric / Extra High Energy",
                "Feeling unusually elated, wired, or full of sudden energy.",
                default_values["q2"],
                "mb_q2",
            )
            q4 = freq_card(
                "Sleep Difficulties",
                "Trouble falling asleep, staying asleep, or waking up tired.",
                default_values["q4"],
                "mb_q4",
            )

        st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)

        # Section 2: Everyday Patterns & Responses
        st.markdown(
            """
<div class="mb-section-banner mb-sec-behavior">
<h3>🧭 Part 2 · Everyday Patterns &amp; Responses</h3>
<p>Have you noticed any of these patterns lately? There are no right or wrong answers.</p>
</div>
""",
            unsafe_allow_html=True,
        )

        b1, b2 = st.columns(2, gap="medium")
        with b1:
            q5 = yes_no_card(
                "Mood Swings",
                "Sudden or noticeable shifts in your mood without a clear reason.",
                default_values["q5"],
                "mb_q5",
            )
            q7 = yes_no_card(
                "Appetite & Eating Concerns",
                "Restricting food heavily or feeling distressed about eating or body image.",
                default_values["q7"],
                "mb_q7",
            )
            q9 = yes_no_card(
                "Working Through Conflicts",
                "Trying to explain yourself calmly during disagreements.",
                default_values["q9"],
                "mb_q9",
            )
            q11 = yes_no_card(
                "Ignore & Move On",
                "Tending to brush off or step away from stressful issues.",
                default_values["q11"],
                "mb_q11",
            )
            q13 = yes_no_card(
                "Admitting Mistakes",
                "Feeling comfortable acknowledging when something doesn't go right.",
                default_values["q13"],
                "mb_q13",
            )
        with b2:
            q6 = yes_no_card(
                "Thoughts of Self-Harm",
                "If this applies, please know warm, confidential help is right here for you.",
                default_values["q6"],
                "mb_q6",
            )
            q8 = yes_no_card(
                "Comfort with Authority",
                "Navigating guidance from parents, teachers, or managers smoothly.",
                default_values["q8"],
                "mb_q8",
            )
            q10 = yes_no_card(
                "Strong Frustration / Anger",
                "Reacting intensely or with hostility when stressed or confronted.",
                default_values["q10"],
                "mb_q10",
            )
            q12 = yes_no_card(
                "Feeling Overwhelmed (Nervous Breakdown)",
                "Experiencing moments where stress feels too heavy to hold.",
                default_values["q12"],
                "mb_q12",
            )
            q14 = yes_no_card(
                "Overthinking",
                "Replaying conversations, decisions, or worries on repeat.",
                default_values["q14"],
                "mb_q14",
            )

        st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)

        # Section 3: Self-Evaluation Sliders
        st.markdown(
            """
<div class="mb-section-banner mb-sec-scale">
<h3>💛 Part 3 · Gentle Self-Check (1 to 9)</h3>
<p>Slide to the number that best reflects how these areas feel for you today.</p>
</div>
<div class="mb-scale-legend">
<span class="mb-legend-chip" style="background:#fdeee8; color:#84432a;">1–3 · Needs Extra Care</span>
<span class="mb-legend-chip" style="background:#fef6e3; color:#7c5b1b;">4–6 · Steady &amp; Growing</span>
<span class="mb-legend-chip" style="background:#e4f5ed; color:#216148;">7–9 · Healthy &amp; Thriving</span>
</div>
""",
            unsafe_allow_html=True,
        )

        s1, s2, s3 = st.columns(3, gap="medium")
        with s1:
            with st.container(border=True):
                q15 = st.slider(
                    "Intimacy & Drive",
                    min_value=1,
                    max_value=9,
                    value=int(default_values["q15"]) if default_values["q15"] else 5,
                    key="mb_q15",
                )
                st.markdown(
                    '<div class="mb-caption">Reflects energy, closeness, and satisfaction. Changes are very common with stress.</div>',
                    unsafe_allow_html=True,
                )
        with s2:
            with st.container(border=True):
                q16 = st.slider(
                    "Focus & Concentration",
                    min_value=1,
                    max_value=9,
                    value=int(default_values["q16"]) if default_values["q16"] else 5,
                    key="mb_q16",
                )
                st.markdown(
                    '<div class="mb-caption">How easily you can stay present with tasks, reading, or conversations.</div>',
                    unsafe_allow_html=True,
                )
        with s3:
            with st.container(border=True):
                q17 = st.slider(
                    "Hope & Optimism",
                    min_value=1,
                    max_value=9,
                    value=int(default_values["q17"]) if default_values["q17"] else 5,
                    key="mb_q17",
                )
                st.markdown(
                    '<div class="mb-caption">How hopeful and bright the days ahead feel to you right now.</div>',
                    unsafe_allow_html=True,
                )

        st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)
        _, btn_col, _ = st.columns([1, 2, 1])
        with btn_col:
            submit_button = st.form_submit_button(
                label="✨ See My Wellness Insights",
                use_container_width=True,
            )

    return {
        "submit_button": submit_button,
        "responses": {
            "q1": q1, "q2": q2, "q3": q3, "q4": q4,
            "q5": q5, "q6": q6, "q7": q7, "q8": q8,
            "q9": q9, "q10": q10, "q11": q11, "q12": q12,
            "q13": q13, "q14": q14, "q15": q15,
            "q16": q16, "q17": q17,
        },
    }


def render_counterfactuals(input_data):
    """Compute independent single-feature counterfactuals and display warm suggestions."""
    normal_class_index = 3  # 'Normal' class index
    baseline_prob = float(modelxgb.predict_proba(input_data)[0][normal_class_index])

    feature_ranges = (
        [np.linspace(0, 3, 4) for _ in range(4)]      # q1..q4
        + [np.linspace(0, 1, 2) for _ in range(10)]   # q5..q14
        + [np.linspace(0, 8, 9) for _ in range(3)]    # q15..q17
    )

    rows = []
    for feature_index, perturb_range in enumerate(feature_ranges):
        feature_name = FEATURE_NAMES[feature_index]
        current_value = int(round(float(input_data[0, feature_index])))
        best_val, best_prob = current_value, baseline_prob

        # Reset a fresh copy per feature so perturbations never leak across features
        for raw_val in perturb_range:
            val_int = int(round(float(raw_val)))
            perturbed = input_data.copy()
            perturbed[0, feature_index] = val_int
            prob = float(modelxgb.predict_proba(perturbed)[0][normal_class_index])
            if prob > best_prob:
                best_prob = prob
                best_val = val_int

        delta = best_prob - baseline_prob
        if feature_index < 4:
            rev_val = OPTIONS1_REV_ENCODING.get(best_val, str(best_val))
            suggested_display = REVERSE_FAMILIAR_OPTIONS.get(rev_val, rev_val)
            curr_rev = OPTIONS1_REV_ENCODING.get(current_value, str(current_value))
            current_display = REVERSE_FAMILIAR_OPTIONS.get(curr_rev, curr_rev)
        elif feature_index < 14:
            suggested_display = OPTIONS2_REV_ENCODING.get(best_val, str(best_val))
            current_display = OPTIONS2_REV_ENCODING.get(current_value, str(current_value))
        else:
            suggested_display = f"{OPTIONS3_REV_ENCODING.get(best_val, best_val + 1)} / 9"
            current_display = f"{OPTIONS3_REV_ENCODING.get(current_value, current_value + 1)} / 9"

        rows.append(
            {
                "Area": DISPLAY_FEATURE_NAMES.get(feature_name, feature_name),
                "Current": current_display,
                "Helpful Target": suggested_display,
                "Balance Score": best_prob,
                "Improvement": delta,
            }
        )

    rows.sort(key=lambda r: r["Improvement"], reverse=True)
    positive_rows = [r for r in rows if r["Improvement"] > 0.005]

    st.markdown(
        f"""
<div class="mb-card" style="padding:1.15rem 1.35rem; background:#f4fbf7;">
<strong style="color:#1f5547;">Gentle "What-If" Suggestions</strong><br>
<span style="font-size:0.9rem; color:#4f6962;">
Your current balance probability is <strong>{baseline_prob * 100:.0f}%</strong>. Here are the individual shifts our model found could move things most gently toward feeling steady and well.
</span>
</div>
""",
        unsafe_allow_html=True,
    )

    if positive_rows:
        st.markdown("#### 🌟 Top Areas to Nurture First")
        top = positive_rows[:3]
        cols = st.columns(len(top), gap="medium")
        for col, item in zip(cols, top):
            with col:
                area_esc = html.escape(str(item["Area"]))
                curr_esc = html.escape(str(item["Current"]))
                target_esc = html.escape(str(item["Helpful Target"]))
                st.markdown(
                    f"""
<div class="mb-shift-card">
<div class="mb-shift-gain">+{item['Improvement'] * 100:.1f}% balance lift</div>
<div style="font-family:'Quicksand',sans-serif; font-weight:700; font-size:1.05rem; color:#1e3630; margin-bottom:0.35rem;">{area_esc}</div>
<div style="font-size:0.86rem; color:#4f6962; line-height:1.5;">
From <strong>{curr_esc}</strong> → closer to <strong>{target_esc}</strong><br>
<span style="font-size:0.8rem; color:#5e7a72;">Moves balance score to {item['Balance Score'] * 100:.0f}%</span>
</div>
</div>
""",
                    unsafe_allow_html=True,
                )
        st.markdown("<div style='height:0.75rem'></div>", unsafe_allow_html=True)

    with st.expander("See the full breakdown across all 17 check-in areas", expanded=not bool(positive_rows)):
        df = pd.DataFrame(
            [
                {
                    "Check-In Area": r["Area"],
                    "Current": r["Current"],
                    "Suggested Shift": r["Helpful Target"],
                    "New Balance Probability": f"{r['Balance Score'] * 100:.1f}%",
                    "Change": f"+{r['Improvement'] * 100:.1f}%" if r["Improvement"] > 0 else "0.0%",
                }
                for r in rows
            ]
        )
        st.dataframe(df, use_container_width=True, hide_index=True)


def render_probability_chart(input_data):
    """Plot a soft, calming horizontal bar chart of class probabilities."""
    try:
        probs = modelxgb.predict_proba(input_data)[0]
    except Exception:
        return

    labels = [RESULT_META[REVERSE_OPTIONS4_ENCODING[i]]["display_title"] for i in range(len(probs))]
    colors = ["#9585bd", "#b38bc2", "#6b96c2", "#51a384"]
    values = [float(p) * 100 for p in probs]

    fig, ax = plt.subplots(figsize=(7.2, 2.7))
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")

    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, values, color=colors[: len(labels)], height=0.58, edgecolor="none")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9.5, color="#254039", fontweight="medium")
    ax.set_xlim(0, 112)
    ax.set_xlabel("Model Estimate (%)", fontsize=8.8, color="#5c756e")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#dbe8e2")
    ax.spines["bottom"].set_color("#dbe8e2")
    ax.tick_params(axis="x", colors="#5c756e", labelsize=8.5)
    ax.grid(axis="x", linestyle="--", alpha=0.35, color="#b8cfc5")
    ax.set_axisbelow(True)

    for bar, val in zip(bars, values):
        ax.text(
            val + 2,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.0f}%",
            va="center",
            fontsize=9,
            fontweight="bold",
            color="#24423b",
        )

    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


# =============================================================================
# Main Application Flow
# =============================================================================
def main():
    inject_custom_css()
    render_sidebar()
    render_hero()

    # Determine progress step
    if st.session_state.get("mb_has_results"):
        current_step = 3
    elif st.session_state.get("mb_image_hash"):
        current_step = 2
    else:
        current_step = 1
    steps_placeholder = st.empty()
    render_steps(current_step, container=steps_placeholder)

    # -------------------------------------------------------------------------
    # Step 1: Capture or Upload Photo
    # -------------------------------------------------------------------------
    st.markdown("### 📸 Step 1 · A Quick Smile Check")
    st.caption("Take a relaxed photo or upload one — we'll gently pre-fill a few answers to save you time. You can always change anything!")

    img_bytes = None
    cam_tab, upload_tab = st.tabs(["📷 Use Camera", "🖼️ Upload a Photo"])
    with cam_tab:
        captured_image = st.camera_input("Take a quick picture when you're ready", label_visibility="collapsed")
        if captured_image is not None:
            img_bytes = captured_image.getvalue()
    with upload_tab:
        uploaded_image = st.file_uploader(
            "Choose a clear front-facing photo",
            type=["jpg", "jpeg", "png"],
        )
        if uploaded_image is not None:
            img_bytes = uploaded_image.getvalue()

    if not img_bytes:
        st.markdown(
            """
<div class="mb-card" style="text-align:center; padding:1.6rem 1.4rem; background:rgba(255,255,255,0.78);">
<div style="font-size:2rem; margin-bottom:0.35rem;">🌸</div>
<div style="font-family:'Quicksand',sans-serif; font-weight:700; font-size:1.12rem; color:#1f3933;">Ready whenever you are</div>
<div style="font-size:0.9rem; color:#5a746d; max-width:460px; margin:0.25rem auto 0 auto;">
Take a photo above (or upload one) to unlock your personalized 17-question check-in. No rush at all.
</div>
</div>
""",
            unsafe_allow_html=True,
        )
        return

    # Save photo & cache expression prediction per unique image
    img_hash = hashlib.sha256(img_bytes).hexdigest()
    img_path = "captured_image.jpg"

    if st.session_state.get("mb_image_hash") != img_hash or not os.path.exists(img_path):
        from io import BytesIO

        image = Image.open(BytesIO(img_bytes)).convert("RGB")
        img_array = np.array(image)
        cv2.imwrite(img_path, cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR))

        with st.spinner("Reading your expression gently…"):
            predicted_facial_label = detect_and_predict()

        st.session_state["mb_image_hash"] = img_hash
        st.session_state["mb_facial_label"] = str(predicted_facial_label).strip().lower()
        st.session_state["mb_has_results"] = False

    predicted_facial_label = st.session_state["mb_facial_label"]
    if not st.session_state.get("mb_has_results"):
        render_steps(2, container=steps_placeholder)
    default_values = get_default_values(predicted_facial_label)
    expr = EXPRESSION_META.get(
        predicted_facial_label,
        {
            "emoji": "🌼",
            "title": predicted_facial_label.title() if predicted_facial_label else "Checked In",
            "message": "Thanks for checking in! Review and adjust the prompts below so they fit how you truly feel.",
            "bg": "#eef5f2",
            "border": "#c4dfd4",
            "color": "#264d41",
        },
    )

    p_col, info_col = st.columns([1, 2.1], gap="large")
    with p_col:
        st.image(img_path, caption="Your check-in snapshot ✨", use_container_width=True)
    with info_col:
        st.markdown(
            f"""
<div class="mb-emotion-card" style="background:{expr['bg']}; border-color:{expr['border']};">
<div style="font-size:0.8rem; font-weight:700; text-transform:uppercase; letter-spacing:0.05em; color:{expr['color']}; opacity:0.85;">
Expression Check Complete
</div>
<div class="mb-emotion-title" style="color:{expr['color']};">
{expr['emoji']} {html.escape(expr['title'])}
</div>
<div style="font-size:0.94rem; color:#314d46; line-height:1.55;">
{html.escape(expr['message'])}
</div>
</div>
<div class="mb-card" style="padding:0.95rem 1.2rem; margin-bottom:0;">
<span style="font-size:0.86rem; color:#4f6861;">
✨ We pre-filled a few gentle starting options based on this snapshot — feel free to change any answer so it reflects your real week.
</span>
</div>
""",
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:0.8rem'></div>", unsafe_allow_html=True)

    # -------------------------------------------------------------------------
    # Step 2: Questionnaire
    # -------------------------------------------------------------------------
    st.markdown("### 💬 Step 2 · Your Gentle Reflection")
    result = user_interface(default_values)

    if not result["submit_button"]:
        return

    q_values = result["responses"]
    missing = [
        QUESTION_LABELS[k]
        for k in [f"q{i}" for i in range(1, 15)]
        if q_values[k] in [None, "Select an option"]
    ]

    if missing:
        st.warning(
            "Almost there! Please choose an option for these questions so we can share accurate insights: **"
            + ", ".join(missing)
            + "**."
        )
        return

    # -------------------------------------------------------------------------
    # Step 3: Prediction & Supportive Insights
    # -------------------------------------------------------------------------
    st.session_state["mb_has_results"] = True
    render_steps(3, container=steps_placeholder)

    encoded_answers = (
        [OPTIONS1_ENCODING[q_values[f"q{i}"]] for i in range(1, 5)]
        + [OPTIONS2_ENCODING[q_values[f"q{i}"]] for i in range(5, 15)]
        + [OPTIONS3_ENCODING[q_values[f"q{i}"]] for i in range(15, 18)]
    )

    input_data = np.array(encoded_answers).reshape(1, -1)
    prediction = modelxgb.predict(input_data)
    pred_idx = int(prediction[0])
    predicted_label = REVERSE_OPTIONS4_ENCODING[pred_idx]
    meta = RESULT_META[predicted_label]

    st.markdown("<div style='height:0.9rem'></div>", unsafe_allow_html=True)
    st.markdown("### ✨ Step 3 · Your Personal Wellness Insights")

    # Always show compassionate crisis support if user indicated self-harm thoughts
    if q_values["q6"] == "YES":
        render_support_banner()

    if predicted_label == "Normal":
        st.balloons()

    # Empathetic hero card
    st.markdown(
        f"""
<div class="mb-result-hero" style="background:{meta['bg']}; border-color:{meta['border']};">
<div class="mb-pill" style="background:rgba(255,255,255,0.78); color:{meta['accent']}; border-color:{meta['border']};">
{html.escape(meta['badge'])}
</div>
<div style="font-family:'Quicksand',sans-serif; font-size:clamp(1.65rem,3vw,2.2rem); font-weight:700; color:{meta['accent']}; margin:0.15rem 0 0.5rem 0;">
{meta['emoji']} {html.escape(meta['display_title'])}
</div>
<p style="font-size:1rem; color:#2b4640; line-height:1.65; max-width:780px; margin:0;">
{html.escape(meta['summary'])}
</p>
</div>
""",
        unsafe_allow_html=True,
    )

    # Insight Tabs
    tab_summary, tab_shifts, tab_shap, tab_lime = st.tabs(
        [
            "🌱 Summary & Care Ideas",
            "💡 Helpful Shifts",
            "📊 Why This Result?",
            "📸 Photo Expression Insight",
        ]
    )

    with tab_summary:
        tip_cols = st.columns(3, gap="medium")
        for col, (icon, title, body) in zip(tip_cols, meta["tips"]):
            with col:
                st.markdown(
                    f"""
<div class="mb-tip-card">
<div style="font-size:1.55rem;">{icon}</div>
<div class="mb-tip-title">{html.escape(title)}</div>
<p class="mb-tip-text">{html.escape(body)}</p>
</div>
""",
                    unsafe_allow_html=True,
                )

        st.markdown("<div style='height:0.9rem'></div>", unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown("#### 🌈 Your Wellness Balance Snapshot")
            st.caption("These bars show how strongly each pattern resembles your answers today — not a label or diagnosis.")
            render_probability_chart(input_data)

    with tab_shifts:
        if predicted_label == "Normal":
            st.success("You're already in a balanced place! You can still explore gentle ways to keep feeling your best below.")
        render_counterfactuals(input_data)

    with tab_shap:
        st.markdown(
            f"""
<div class="mb-card" style="padding:1.05rem 1.25rem; background:#f7f5fc;">
<strong style="color:#4b3d75;">How to read this chart (SHAP)</strong><br>
<span style="font-size:0.88rem; color:#524d66;">
Each bar shows which of your check-in answers pushed this view <strong>higher</strong> (warm tones) or <strong>lower</strong> (cool tones) toward <em>{html.escape(meta['display_title'])}</em>.
</span>
</div>
""",
            unsafe_allow_html=True,
        )
        with st.spinner("Building your visual breakdown…"):
            shap_explanations = generate_shap_explanations(input_data, FEATURE_NAMES)
            shap_index = 3 if predicted_label == "Normal" else pred_idx
            fig_shap, _ = plt.subplots()
            shap.waterfall_plot(shap_explanations[shap_index], show=False)
            plt.tight_layout()
            st.pyplot(fig_shap, use_container_width=True)
            plt.close(fig_shap)

    with tab_lime:
        st.markdown(
            """
<div class="mb-card" style="padding:1.05rem 1.25rem; background:#f4fbf7;">
<strong style="color:#1f5547;">What our expression check noticed (LIME)</strong><br>
<span style="font-size:0.88rem; color:#4f6962;">
The highlighted areas show the regions of your photo that helped our facial expression model recognize your expression.
</span>
</div>
""",
            unsafe_allow_html=True,
        )
        with st.spinner("Preparing photo expression insight…"):
            try:
                explanation_fig = lime_explaination()
                if explanation_fig is not None:
                    st.pyplot(fig=explanation_fig, use_container_width=True)
                    plt.close(explanation_fig)
                else:
                    st.info("No photo explanation visual was returned for this snapshot.")
            except Exception as exc:
                st.info(f"We couldn't display the photo insight just now ({exc}), and your check-in summary is still complete.")

    st.markdown(
        """
<div style="text-align:center; padding:1.4rem 0 0.6rem 0; font-size:0.86rem; color:#5d766f;">
🌿 Thank you for taking a moment to care for your mind today. You matter.
</div>
""",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
