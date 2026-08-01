"""
SpamShield -- Prediction Script
Loads saved model + vectorizer, classifies a user-provided message,
prints label and confidence percentage.
"""

import os
import sys
import joblib

# -- ensure src/ imports work --
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)

from utils import clean_text

MODEL_PATH = os.path.join(PROJECT_DIR, "model", "spam_classifier.pkl")
VEC_PATH = os.path.join(PROJECT_DIR, "model", "vectorizer.pkl")


def predict_message(message, model=None, vectorizer=None):
    """Return (label, confidence_pct) for a single message."""
    if model is None:
        model = joblib.load(MODEL_PATH)
    if vectorizer is None:
        vectorizer = joblib.load(VEC_PATH)

    cleaned = clean_text(message)
    tfidf = vectorizer.transform([cleaned])
    label = model.predict(tfidf)[0]
    proba = model.predict_proba(tfidf)[0]
    # Confidence of the predicted class
    class_idx = list(model.classes_).index(label)
    confidence = proba[class_idx] * 100
    return label, confidence


def main():
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VEC_PATH)

    # If a CLI argument is provided, classify it and exit
    if len(sys.argv) > 1:
        message = " ".join(sys.argv[1:])
        label, conf = predict_message(message, model, vectorizer)
        print(f"Message : {message}")
        print(f"Label   : {label.upper()}")
        print(f"Confidence: {conf:.2f}%")
        return

    # Interactive mode
    print("SpamShield -- Interactive Classifier")
    print("Type a message and press Enter. Type 'quit' to exit.\n")
    while True:
        try:
            message = input(">> ")
        except (EOFError, KeyboardInterrupt):
            break
        if message.strip().lower() == "quit":
            break
        label, conf = predict_message(message, model, vectorizer)
        print(f"   Label   : {label.upper()}")
        print(f"   Confidence: {conf:.2f}%\n")


if __name__ == "__main__":
    main()
