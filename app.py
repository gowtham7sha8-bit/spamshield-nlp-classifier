"""
SpamShield -- Streamlit Demo App
Interactive web interface for the SpamShield spam classifier.
"""

import os
import streamlit as st
import joblib

# -- ensure src/ imports work --
import sys
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(SCRIPT_DIR, "src"))

from utils import clean_text

# -- paths --
MODEL_PATH = os.path.join(SCRIPT_DIR, "model", "spam_classifier.pkl")
VEC_PATH = os.path.join(SCRIPT_DIR, "model", "vectorizer.pkl")
CM_PATH = os.path.join(SCRIPT_DIR, "results", "confusion_matrix.png")
METRICS_PATH = os.path.join(SCRIPT_DIR, "results", "metrics.txt")


@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VEC_PATH)
    return model, vectorizer


def load_metrics():
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        return f.read()


def main():
    st.set_page_config(page_title="SpamShield", page_icon="[SHIELD]", layout="centered")

    st.title("[SHIELD] SpamShield")
    st.subheader("AI-Powered Spam Email / SMS Classifier")
    st.markdown("---")

    model, vectorizer = load_model()

    # -- Text input --
    message = st.text_area(
        "Enter a message to classify:",
        height=120,
        placeholder="e.g. Congratulations! You've won a free iPhone. Click here to claim...",
    )

    if st.button("[SEARCH] Classify", type="primary"):
        if not message.strip():
            st.warning("Please enter a message first.")
        else:
            cleaned = clean_text(message)
            tfidf = vectorizer.transform([cleaned])
            label = model.predict(tfidf)[0]
            proba = model.predict_proba(tfidf)[0]
            class_idx = list(model.classes_).index(label)
            confidence = proba[class_idx] * 100

            if label == "spam":
                st.error(f"[ALERT] **SPAM** -- Confidence: {confidence:.2f}%")
            else:
                st.success(f"[OK] **HAM (Not Spam)** -- Confidence: {confidence:.2f}%")

    # -- Model performance section --
    st.markdown("---")
    st.subheader("[CHART] Model Performance")

    if os.path.exists(METRICS_PATH):
        st.code(load_metrics(), language=None)

    if os.path.exists(CM_PATH):
        st.image(CM_PATH, caption="Confusion Matrix (Test Set)", use_container_width=True)


if __name__ == "__main__":
    main()
