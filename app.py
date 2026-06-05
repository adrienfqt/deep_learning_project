"""
Streamlit dashboard — SMS Spam Detector
Jalon 9 : Déploiement interactif
FOUQUET Adrien
"""
import os
import re
import string
import sys

import joblib
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import nltk
import numpy as np
import pandas as pd
import streamlit as st
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# Ensure src/ is importable when launching from root
sys.path.insert(0, os.path.dirname(__file__))

nltk.download("stopwords", quiet=True)
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)

# ─────────────────────────── Page config ─────────────────────────────────────
st.set_page_config(
    page_title="SMS Spam Detector",
    page_icon="📩",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────── Helpers ─────────────────────────────────────────

def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    tokens = word_tokenize(text)
    stops = set(stopwords.words("english"))
    tokens = [t for t in tokens if t not in stops and len(t) > 1]
    return " ".join(tokens)


def msg_stats(text: str) -> dict:
    return {
        "Characters": len(text),
        "Words": len(text.split()),
        "Contains URL": bool(re.search(r"http\S+|www\S+", text, re.I)),
        "Capitals %": f"{sum(c.isupper() for c in text) / max(len(text), 1):.1%}",
        "Contains £/$": bool(re.search(r"[£$€]", text)),
        "Exclamations": text.count("!"),
    }


# ─────────────────────────── Model loading ───────────────────────────────────

@st.cache_resource
def load_ml():
    p = "models/best_ml_model.joblib"
    return joblib.load(p) if os.path.exists(p) else None


@st.cache_resource
def load_tokenizer():
    p = "models/tokenizer.joblib"
    return joblib.load(p) if os.path.exists(p) else None


@st.cache_resource
def load_thresholds() -> dict:
    p = "models/thresholds.json"
    if os.path.exists(p):
        import json
        with open(p) as f:
            return json.load(f)
    return {"bilstm_threshold": 0.5, "transformer_threshold": 0.5}


@st.cache_resource
def load_bilstm():
    p = "models/best_lstm.keras"
    if not os.path.exists(p):
        return None
    import tensorflow as tf
    return tf.keras.models.load_model(p)


@st.cache_resource
def load_transformer():
    p = "models/transformer_model.keras"
    if not os.path.exists(p):
        return None
    from src.advanced_dl import CUSTOM_OBJECTS
    import tensorflow as tf
    return tf.keras.models.load_model(p, custom_objects=CUSTOM_OBJECTS)


# ─────────────────────────── Gauge chart ─────────────────────────────────────

def draw_gauge(prob: float):
    fig, ax = plt.subplots(figsize=(4, 2.5), subplot_kw={"aspect": "equal"})
    fig.patch.set_alpha(0)
    ax.patch.set_alpha(0)

    theta = np.linspace(np.pi, 0, 200)
    ax.plot(np.cos(theta), np.sin(theta), color="#cccccc", lw=8, solid_capstyle="round")

    split = int(prob * 200)
    if split > 0:
        ax.plot(
            np.cos(theta[:split]), np.sin(theta[:split]),
            color="#e74c3c" if prob > 0.5 else "#2ecc71", lw=8, solid_capstyle="round",
        )

    angle = np.pi * (1 - prob)
    ax.annotate(
        "", xy=(0.65 * np.cos(angle), 0.65 * np.sin(angle)),
        xytext=(0.05 * np.cos(angle), 0.05 * np.sin(angle)),
        arrowprops=dict(arrowstyle="->", color="#2c3e50", lw=2.5),
    )

    ax.text(0, 0.15, f"{prob:.0%}", ha="center", va="center",
            fontsize=22, fontweight="bold",
            color="#e74c3c" if prob > 0.5 else "#2ecc71")
    ax.text(-0.85, -0.05, "HAM", color="#2ecc71", fontsize=10, fontweight="bold")
    ax.text(0.75, -0.05, "SPAM", color="#e74c3c", fontsize=10, fontweight="bold")

    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-0.25, 1.2)
    ax.axis("off")
    return fig


# ─────────────────────────── Word importance ─────────────────────────────────

def word_importance(text: str, ml_model) -> pd.DataFrame:
    """Leave-one-word-out importance for ML pipeline."""
    words = text.split()
    if len(words) < 2:
        return pd.DataFrame()
    base = ml_model.predict_proba([text])[0][1]
    rows = []
    for w in words:
        reduced = " ".join(x for x in words if x != w)
        delta = base - ml_model.predict_proba([reduced])[0][1]
        rows.append({"Word": w, "Impact": delta})
    return pd.DataFrame(rows).sort_values("Impact", ascending=False)


# ─────────────────────────── Sidebar ─────────────────────────────────────────

with st.sidebar:
    st.title("📩 SMS Spam Detector")
    st.markdown("---")

    ml_model = load_ml()
    tokenizer = load_tokenizer()
    bilstm = load_bilstm()
    transformer = load_transformer()
    thresholds = load_thresholds()

    st.markdown("### Models")
    st.markdown(f"- **Logistic Reg. (TF-IDF)**: {'✅ ready' if ml_model else '❌ not trained'}")
    st.markdown(f"- **BiLSTM**: {'✅ ready' if bilstm else '❌ not trained'}")
    st.markdown(f"- **Transformer**: {'✅ ready' if transformer else '❌ not trained'}")
    st.markdown("---")

    available = []
    if ml_model:
        available.append("Logistic Regression (TF-IDF)")
    if bilstm and tokenizer:
        available.append("BiLSTM")
    if transformer and tokenizer:
        available.append("Transformer")

    if not available:
        available = ["(no model ready — run notebook first)"]

    selected_model = st.radio("Select model:", available)
    st.markdown("---")
    st.caption("FOUQUET Adrien — Deep Learning Project")


# ─────────────────────────── Main layout ─────────────────────────────────────

st.title("📩 SMS Spam Detector")
st.markdown("*Classify SMS messages as **Ham** (legit) or **Spam** using ML & DL.*")
st.divider()

EXAMPLES = {
    "Select a sample…": "",
    "✅ Ham — casual": "Hey, are you coming to dinner tonight? Let me know!",
    "✅ Ham — work": "The meeting has been moved to 3pm. Please update your calendar.",
    "🚨 Spam — prize": "WINNER!! You've been selected to receive a £1000 cash prize! Call 09061701461 now!",
    "🚨 Spam — free offer": "Free entry in 2 a wkly comp to win FA Cup final tkts 21st May 2005. Text FA to 87121",
    "🚨 Spam — urgent": "URGENT! Your mobile number has WON £2000. To claim call 09050000327.",
}

col_input, col_stats = st.columns([3, 2])

with col_input:
    st.subheader("Message Input")
    example_choice = st.selectbox("Quick sample:", list(EXAMPLES.keys()))
    user_text = st.text_area(
        "Or type your message:",
        value=EXAMPLES[example_choice],
        height=130,
        placeholder="Type an SMS here…",
    )
    analyze = st.button("🔍 Analyze", type="primary", use_container_width=True)

with col_stats:
    st.subheader("Message Statistics")
    if user_text.strip():
        stats = msg_stats(user_text)
        c1, c2 = st.columns(2)
        items = list(stats.items())
        for i, (k, v) in enumerate(items):
            col = c1 if i % 2 == 0 else c2
            col.metric(k, str(v))
    else:
        st.info("Enter a message to see statistics.")


# ─────────────────────────── Prediction ──────────────────────────────────────

if analyze:
    if not user_text.strip():
        st.warning("Please enter a message first.")
        st.stop()

    cleaned = clean_text(user_text)
    prob = None

    with st.spinner("Analyzing…"):
        if selected_model == "Logistic Regression (TF-IDF)" and ml_model:
            prob = ml_model.predict_proba([cleaned])[0][1]
            pred = int(prob > 0.5)
            model_label = "Logistic Regression + TF-IDF"

        elif selected_model == "BiLSTM" and bilstm and tokenizer:
            from tensorflow.keras.preprocessing.sequence import pad_sequences
            seq = tokenizer.texts_to_sequences([cleaned])
            X = pad_sequences(seq, maxlen=150, padding="post", truncating="post")
            prob = float(bilstm.predict(X, verbose=0)[0][0])
            thr = thresholds.get("bilstm_threshold", 0.5)
            pred = int(prob > thr)
            model_label = f"Bidirectional LSTM (thr={thr:.2f})"

        elif selected_model == "Transformer" and transformer and tokenizer:
            from tensorflow.keras.preprocessing.sequence import pad_sequences
            seq = tokenizer.texts_to_sequences([cleaned])
            X = pad_sequences(seq, maxlen=150, padding="post", truncating="post")
            prob = float(transformer.predict(X, verbose=0)[0][0])
            thr = thresholds.get("transformer_threshold", 0.5)
            pred = int(prob > thr)
            model_label = f"Custom Transformer (thr={thr:.2f})"

        else:
            st.error("Selected model is not available. Run the notebook to train models first.")
            st.stop()

    st.divider()
    st.subheader("Result")
    res_col, gauge_col = st.columns([2, 2])

    with res_col:
        if pred == 1:
            st.error("### 🚨 SPAM DETECTED")
            st.markdown(f"This message is classified as **spam** with **{prob:.1%}** confidence.")
        else:
            st.success("### ✅ HAM (Legitimate)")
            st.markdown(f"This message appears **legitimate** (spam probability: **{prob:.1%}**).")
        st.caption(f"Model: {model_label}")

        st.progress(prob, text=f"Spam probability: {prob:.1%}")

    with gauge_col:
        st.pyplot(draw_gauge(prob), use_container_width=True)
        plt.close()

    # Word importance for ML model
    if selected_model == "Logistic Regression (TF-IDF)" and ml_model and len(cleaned.split()) > 1:
        st.divider()
        st.subheader("🔍 Word Contribution Analysis")
        imp_df = word_importance(cleaned, ml_model)
        if not imp_df.empty:
            fig, ax = plt.subplots(figsize=(10, max(3, len(imp_df) * 0.4)))
            colors = ["#e74c3c" if v > 0 else "#2ecc71" for v in imp_df["Impact"]]
            ax.barh(imp_df["Word"], imp_df["Impact"], color=colors, edgecolor="white")
            ax.axvline(0, color="black", lw=0.8)
            ax.set_xlabel("Change in spam probability (positive → more spam-like)")
            ax.set_title("Leave-one-out word importance", fontweight="bold")
            red_p = mpatches.Patch(color="#e74c3c", label="Increases spam probability")
            grn_p = mpatches.Patch(color="#2ecc71", label="Decreases spam probability")
            ax.legend(handles=[red_p, grn_p], loc="lower right")
            ax.grid(axis="x", alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close()

# ─────────────────────────── Footer ──────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<div style='text-align:center;color:gray;font-size:0.8em;'>"
    "FOUQUET Adrien · SMS Spam Detection · Deep Learning Project · 2026"
    "</div>",
    unsafe_allow_html=True,
)
