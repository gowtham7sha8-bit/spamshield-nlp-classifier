"""
SpamShield - Training Script
Loads SMS Spam Collection dataset, trains a Multinomial Naive Bayes
classifier with TF-IDF features, evaluates on test set, saves model
and results.
"""

import os
import sys
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# -- ensure src/ imports work regardless of how the script is invoked --
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)

from utils import clean_text

# -- paths --
DATA_DIR = os.path.join(PROJECT_DIR, "data")
MODEL_DIR = os.path.join(PROJECT_DIR, "model")
RESULTS_DIR = os.path.join(PROJECT_DIR, "results")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


def load_dataset():
    """Download SMS Spam Collection and return a DataFrame."""
    # Primary source
    primary_url = (
        "https://raw.githubusercontent.com/justmarkham/"
        "pycon-2016-tutorial/master/data/sms.tsv"
    )
    # Mirror
    mirror_url = (
        "https://raw.githubusercontent.com/mohitgupta-omg/"
        "Kaggle-SMS-Spam-Collection-Dataset-/master/spam.csv"
    )

    try:
        print("[INFO] Trying primary URL ...")
        df = pd.read_csv(primary_url, sep="\t", header=None,
                         names=["label", "message"])
        print(f"[INFO] Loaded from primary URL.")
    except Exception as e1:
        print(f"[WARN] Primary URL failed: {e1}")
        try:
            print(f"[INFO] Trying mirror URL ...")
            df = pd.read_csv(mirror_url, encoding="latin-1")
            # Mirror has extra unnamed columns; keep only first two
            df = df.iloc[:, :2]
            df.columns = ["label", "message"]
            print(f"[INFO] Loaded from mirror URL.")
        except Exception as e2:
            print(f"[ERROR] Both URLs failed.\n  Primary: {e1}\n  Mirror: {e2}")
            sys.exit(1)

    return df


def main():
    # -- 1. Load data --------------------------------------------------
    df = load_dataset()
    print(f"\n[INFO] Dataset shape: {df.shape}")
    print(f"[INFO] Label distribution:\n{df['label'].value_counts().to_string()}")

    # Sanity check
    assert df.shape[0] > 5000, f"Unexpected row count: {df.shape[0]}"
    assert set(df["label"].unique()) == {"ham", "spam"}, (
        f"Unexpected labels: {df['label'].unique()}"
    )

    # Save local copy
    local_csv = os.path.join(DATA_DIR, "spam.csv")
    df.to_csv(local_csv, index=False)
    print(f"[INFO] Saved local copy -> {local_csv}")

    # -- 2. Preprocess -------------------------------------------------
    df["clean"] = df["message"].apply(clean_text)

    # -- 3. Train/test split -------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        df["clean"], df["label"],
        test_size=0.20,
        stratify=df["label"],
        random_state=42,
    )
    print(f"\n[INFO] Train size: {len(X_train)}  |  Test size: {len(X_test)}")

    # -- 4. TF-IDF Vectorization --------------------------------------
    vectorizer = TfidfVectorizer(max_features=3000, stop_words="english")
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    # -- 5. Train Multinomial Naive Bayes -----------------------------
    model = MultinomialNB()
    model.fit(X_train_tfidf, y_train)
    print("[INFO] Model trained.")

    # -- 6. Evaluate --------------------------------------------------
    y_pred = model.predict(X_test_tfidf)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, pos_label="spam")
    rec = recall_score(y_test, y_pred, pos_label="spam")
    f1 = f1_score(y_test, y_pred, pos_label="spam")

    metrics_text = (
        f"Accuracy : {acc:.4f}\n"
        f"Precision: {prec:.4f}\n"
        f"Recall   : {rec:.4f}\n"
        f"F1 Score : {f1:.4f}\n"
    )
    print(f"\n{'='*40}")
    print("  TEST-SET METRICS")
    print(f"{'='*40}")
    print(metrics_text)

    # Sanity-check accuracy
    if acc < 0.90:
        print("[WARN] Accuracy below 90% -- something may be wrong with "
              "the preprocessing or split.")
    if acc == 1.0:
        print("[WARN] Accuracy is 100% -- possible data leakage, check split.")

    metrics_path = os.path.join(RESULTS_DIR, "metrics.txt")
    with open(metrics_path, "w", encoding="utf-8") as f:
        f.write(metrics_text)
    print(f"[INFO] Metrics saved -> {metrics_path}")

    # -- 7. Confusion Matrix ------------------------------------------
    cm = confusion_matrix(y_test, y_pred, labels=["ham", "spam"])

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Ham", "Spam"],
                yticklabels=["Ham", "Spam"], ax=ax)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title("SpamShield - Confusion Matrix")
    plt.tight_layout()
    cm_path = os.path.join(RESULTS_DIR, "confusion_matrix.png")
    fig.savefig(cm_path, dpi=150)
    plt.close(fig)
    print(f"[INFO] Confusion matrix saved -> {cm_path}")

    # -- 8. Save model & vectorizer -----------------------------------
    model_path = os.path.join(MODEL_DIR, "spam_classifier.pkl")
    vec_path = os.path.join(MODEL_DIR, "vectorizer.pkl")
    joblib.dump(model, model_path)
    joblib.dump(vectorizer, vec_path)
    print(f"[INFO] Model saved      -> {model_path}")
    print(f"[INFO] Vectorizer saved -> {vec_path}")

    print(f"\n{'='*40}")
    print("  TRAINING COMPLETE [OK]")
    print(f"{'='*40}")


if __name__ == "__main__":
    main()
