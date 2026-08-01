# SpamShield - AI-Powered Spam Email/SMS Classifier

An end-to-end NLP machine learning project that classifies SMS/email messages as **spam** or **ham** (legitimate) using TF-IDF vectorization and a Multinomial Naive Bayes classifier.

---

## Overview

SpamShield processes text messages through a trained NLP pipeline to detect spam with **97.04% accuracy** and **100% precision**. It includes a full training pipeline, command-line prediction tool, and interactive Streamlit web app.

---

## Project Structure

```
spamshield-nlp-classifier/
|-- data/
|   \-- spam.csv                  # SMS Spam Collection dataset (5,572 messages)
|-- src/
|   |-- train.py                  # Training pipeline
|   |-- predict.py                # CLI prediction script
|   \-- utils.py                  # Shared text preprocessing
|-- app.py                        # Streamlit demo app
|-- model/
|   |-- spam_classifier.pkl       # Trained Naive Bayes model
|   \-- vectorizer.pkl            # Fitted TF-IDF vectorizer
|-- results/
|   |-- confusion_matrix.png      # Confusion matrix visualization
|   \-- metrics.txt               # Evaluation metrics
|-- report/
|   \-- SpamShield_Project_Report.md  # Full project report
|-- requirements.txt
|-- README.md
\-- .gitignore
```

---

## Tech Stack

| Component        | Technology                        |
|------------------|-----------------------------------|
| Language         | Python 3.10                       |
| ML Framework     | scikit-learn 1.7.2                |
| Data Processing  | pandas 2.3.3                      |
| Visualization    | matplotlib 3.10.8, seaborn 0.13.2 |
| Serialization    | joblib 1.5.3                      |
| Web App          | Streamlit 1.60.0                  |

---

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Train the Model

```bash
python src/train.py
```

This downloads the SMS Spam Collection dataset, preprocesses it, trains the classifier, evaluates on a held-out test set, and saves the model, vectorizer, confusion matrix, and metrics.

### 3. Classify a Message

```bash
python src/predict.py "Congratulations! You've won a free cruise. Call now!"
```

Or run interactively (without arguments) for a REPL-style interface.

### 4. Launch the Web App

```bash
streamlit run app.py
```

Then open [http://localhost:8501](http://localhost:8501) in your browser.

> **Screenshot:**
> ![Streamlit App Screenshot](results/app_screenshot.png)

---

## Model Performance

| Metric    | Score  |
|-----------|--------|
| Accuracy  | 0.9704 |
| Precision | 1.0000 |
| Recall    | 0.7785 |
| F1 Score  | 0.8755 |

---

## Full Report

See [SpamShield_Project_Report.md](report/SpamShield_Project_Report.md) for detailed methodology, results analysis, example predictions, and limitations.

---

## License

This project is for educational and portfolio purposes.
