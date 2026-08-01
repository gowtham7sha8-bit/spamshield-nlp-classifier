# SpamShield - Project Report

## 1. Title & Objective

**SpamShield** is an AI-powered spam classifier that uses Natural Language Processing (NLP) to distinguish between legitimate (ham) and spam SMS/email messages. The objective is to build an end-to-end machine learning pipeline -- from data loading and preprocessing through model training, evaluation, and deployment as an interactive web app.

---

## 2. Tools & Technologies

| Tool / Library   | Version  | Purpose                                |
|------------------|----------|----------------------------------------|
| Python           | 3.10     | Core programming language              |
| pandas           | 2.3.3    | Data loading and manipulation          |
| scikit-learn     | 1.7.2    | TF-IDF vectorization, Naive Bayes, metrics |
| matplotlib       | 3.10.8   | Confusion matrix visualization         |
| seaborn          | 0.13.2   | Enhanced heatmap styling               |
| joblib           | 1.5.3    | Model serialization (pickle)           |
| Streamlit        | 1.60.0   | Interactive demo web application       |

---

## 3. Dataset Description

- **Name:** SMS Spam Collection Dataset
- **Source:** [UCI ML Repository / justmarkham GitHub mirror](https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv)
- **Total messages:** 5,572
- **Class distribution:**
  - Ham (legitimate): **4,825** (86.6%)
  - Spam: **747** (13.4%)
- **Format:** Tab-separated, two columns -- `label` and `message`

The dataset is imbalanced, with spam comprising only ~13% of all messages.

---

## 4. Methodology

### Text Preprocessing
Each message is cleaned by converting to lowercase, removing all punctuation and digits, and collapsing whitespace into single spaces. This standardizes the text so the model focuses on meaningful word content rather than formatting artifacts.

### TF-IDF Vectorization
Messages are converted into numerical feature vectors using Term Frequency-Inverse Document Frequency (TF-IDF). This technique gives higher weight to words that appear frequently in a specific message but rarely across the entire dataset, capturing discriminative words like "free," "win," or "prize." We use a vocabulary limited to the top 3,000 features, with English stop words removed by scikit-learn's built-in list.

### Multinomial Naive Bayes Classifier
We train a Multinomial Naive Bayes model, which works well with TF-IDF text features by modeling word occurrence probabilities for each class. It assumes features are conditionally independent given the class label -- a simplification that works surprisingly well for text classification, especially on smaller datasets.

### Train/Test Split
The data is split 80/20 with stratified sampling (preserving the ham/spam ratio in both sets) and `random_state=42` for reproducibility. Training set: 4,457 messages; test set: 1,115 messages.

---

## 5. Results

### Metrics (Test Set)

| Metric    | Score  |
|-----------|--------|
| Accuracy  | 0.9704 |
| Precision | 1.0000 |
| Recall    | 0.7785 |
| F1 Score  | 0.8755 |

- **Accuracy (97.04%):** The model correctly classifies over 97% of all messages.
- **Precision (100%):** When the model predicts spam, it is always correct -- zero false positives.
- **Recall (77.85%):** The model catches about 78% of actual spam messages; 22% of spam slips through as ham.
- **F1 Score (87.55%):** The harmonic mean of precision and recall, reflecting strong overall spam-detection performance.

### Confusion Matrix

![Confusion Matrix](../results/confusion_matrix.png)

### Example Predictions

| Message                                                                        | Prediction | Confidence |
|--------------------------------------------------------------------------------|------------|------------|
| WINNER!! You have been selected for a free prize. Call 09061701461 to claim...  | SPAM       | 99.34%     |
| Hey, are we still meeting for lunch tomorrow at noon?                          | HAM        | 99.53%     |
| Your account has been updated. Click here to verify your information.          | SPAM       | 66.50%     |

The ambiguous third message receives a notably lower confidence (66.50%), showing the model correctly recognizes uncertainty.

---

## 6. Conclusion & Limitations

### Conclusion
SpamShield successfully demonstrates a complete NLP classification pipeline. With 97% accuracy and perfect precision, the model is practical for filtering spam messages. The TF-IDF + Naive Bayes approach is lightweight, interpretable, and trains in under a second.

### Limitations

1. **English-only:** The model was trained exclusively on English SMS text and will not generalize to messages in other languages.
2. **SMS-specific:** The training data consists of short SMS messages. The model may underperform on longer emails, phishing messages, or social media spam that use different linguistic patterns.
3. **Static vocabulary:** The model uses a fixed 3,000-feature vocabulary. New spam tactics using novel words or obfuscation (e.g., "fr33", "w1n") may evade detection since our preprocessing strips digits.
4. **No context awareness:** The model treats each message independently -- it has no awareness of sender reputation, frequency, or metadata that could improve detection.
5. **Recall trade-off:** While precision is perfect (no false positives), recall is 78%, meaning about 1 in 5 spam messages passes undetected. In production, ensemble methods or threshold tuning could improve recall.

---

## 7. How to Run

```bash
# 1. Clone the repository
git clone <repo-url>
cd spamshield-nlp-classifier

# 2. Install dependencies
pip install -r requirements.txt

# 3. Train the model (downloads dataset, trains, saves model + results)
python src/train.py

# 4. Classify a single message
python src/predict.py "Your free prize is waiting! Call now!"

# 5. Launch the interactive web app
streamlit run app.py
```
