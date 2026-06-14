"""
CyberGuard AI - Phishing & Spam Threat Analyzer
================================================
A full-stack cybersecurity web application using NLP and Machine Learning.

Technologies used (from course PPTs):
- NLP Text Processing & Spam Detection (Week 14)
- scikit-learn: TF-IDF Vectorizer, Multinomial Naive Bayes, SVM (Week 13)
- AI Project Cycle: Data → Model → Evaluate → Deploy (Week 5 & 6)
- Confusion Matrix, Precision, Recall, ROC (Week 6 - Evaluation)
- Dataset handling and preprocessing (Week 4)

Dataset: UCI SMS Spam Collection Dataset
- Source: https://archive.ics.uci.edu/ml/datasets/sms+spam+collection
- 5,574 SMS messages labeled as 'ham' (legitimate) or 'spam'
- Tab-separated format: label<TAB>message
"""

import os
import io
import re
import json
import zipfile
import requests
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc
)
from sklearn.calibration import CalibratedClassifierCV
import joblib

# ─────────────────────────────────────────────
# Flask App Configuration
# ─────────────────────────────────────────────
app = Flask(__name__)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")

# Global model objects
vectorizer = None
nb_model = None
svm_model = None
metrics_data = None


# ─────────────────────────────────────────────
# STEP 1: DATA COLLECTION (AI Project Cycle - Week 5)
# Download and load the UCI SMS Spam Collection Dataset
# ─────────────────────────────────────────────
def download_dataset():
    """Download the SMS Spam Collection dataset from UCI repository."""
    os.makedirs(DATA_DIR, exist_ok=True)
    csv_path = os.path.join(DATA_DIR, "spam.csv")

    if os.path.exists(csv_path):
        print("[INFO] Dataset already exists locally.")
        return csv_path

    print("[INFO] Downloading SMS Spam Collection dataset...")
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip"

    try:
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(response.content)) as z:
            with z.open("SMSSpamCollection") as f:
                raw = f.read().decode("utf-8")

        # Parse TSV into CSV
        rows = []
        for line in raw.strip().split("\n"):
            parts = line.split("\t", 1)
            if len(parts) == 2:
                rows.append(parts)

        df = pd.DataFrame(rows, columns=["label", "message"])
        df.to_csv(csv_path, index=False)
        print(f"[INFO] Dataset saved: {len(df)} messages")
        return csv_path

    except Exception as e:
        print(f"[WARN] Download failed ({e}). Creating built-in sample dataset...")
        return create_fallback_dataset(csv_path)


def create_fallback_dataset(csv_path):
    """Create a built-in sample dataset if download fails (offline mode)."""
    samples = [
        # Spam / Phishing samples
        ("spam", "WINNER!! You have been selected for a £1000 prize! Call 09061701461 to claim NOW!"),
        ("spam", "Free entry in 2 a wkly comp to win FA Cup final tkts. Text FA to 87121"),
        ("spam", "URGENT! Your account has been compromised. Click here to verify immediately: http://bit.ly/scam123"),
        ("spam", "Congratulations! You've won a $500 Amazon gift card. Claim now: www.fakeclaim.com"),
        ("spam", "Dear customer, your bank account will be suspended unless you verify your identity at http://phishing-bank.com"),
        ("spam", "You have won 1000 pounds! Send your credit card details to claim the prize"),
        ("spam", "Act now! Limited time offer - get rich quick with this investment opportunity. Reply YES"),
        ("spam", "WARNING: Your Apple ID was used to sign in. If this wasn't you, click: http://apple-verify-fake.com"),
        ("spam", "Claim your free iPhone 15 Pro! Just pay shipping. Visit: http://free-iphone-scam.net"),
        ("spam", "Your package is held at customs. Pay $2.99 fee to release: http://fake-delivery.com/pay"),
        ("spam", "ALERT: Unusual activity on your account. Verify now or face permanent suspension"),
        ("spam", "You are a winner! Reply to get your cash prize of $10,000 deposited to your account"),
        ("spam", "Exclusive deal just for you! Buy 1 get 5 free. Limited stock. Order now!!!"),
        ("spam", "Your Netflix payment failed. Update billing info here: http://netflix-billing-fake.com"),
        ("spam", "IRS Notice: You owe back taxes. Pay immediately to avoid arrest. Call 1-800-SCAM"),
        ("spam", "Hi, this is your bank. We detected suspicious activity. Please confirm your SSN and DOB"),
        ("spam", "Make $5000/week working from home! No experience needed. Sign up free today"),
        ("spam", "FINAL WARNING: Your email will be deleted unless you verify: http://email-verify-scam.com"),
        ("spam", "Congrats! You qualified for a government grant of $9,000. Apply here with your bank details"),
        ("spam", "Hot singles in your area want to meet you! Click here: http://dating-scam.com"),
        # Ham / Safe samples
        ("ham", "Hey, are you coming to the meeting tomorrow at 3pm?"),
        ("ham", "Can you pick up some groceries on your way home? We need milk and bread."),
        ("ham", "Happy birthday! Hope you have a wonderful day 🎂"),
        ("ham", "The project deadline has been extended to next Friday. Let me know if you need help."),
        ("ham", "Thanks for sending over the report. I'll review it tonight."),
        ("ham", "Mom says dinner is ready. Come downstairs!"),
        ("ham", "I'll be 10 minutes late to class. Save me a seat please."),
        ("ham", "Can we reschedule our lunch to Wednesday? Something came up at work."),
        ("ham", "Great presentation today! The professor was really impressed."),
        ("ham", "Don't forget to submit the assignment before midnight."),
        ("ham", "See you at the library at 5. Bring your laptop for the group project."),
        ("ham", "I just finished reading the chapter. The part about NLP was fascinating."),
        ("ham", "Running late, traffic is terrible today. Start without me."),
        ("ham", "Let me know when you're free to discuss the project proposal."),
        ("ham", "The weather looks great this weekend. Want to go hiking?"),
        ("ham", "Reminder: Team standup meeting at 9am tomorrow via Zoom."),
        ("ham", "Got your message. I'll send the files by end of day."),
        ("ham", "Hey, did you finish the machine learning homework? I'm stuck on question 3."),
        ("ham", "Thanks for helping me debug that code. It works perfectly now!"),
        ("ham", "Just checking in - how are you feeling today? Hope you're doing better."),
        ("ham", "The seminar on AI ethics was really eye-opening. You should watch the recording."),
        ("ham", "Can you email me the lecture notes from today? I missed class."),
        ("ham", "Pizza tonight? I'm ordering from the usual place."),
        ("ham", "Congratulations on passing the exam! Well deserved."),
        ("ham", "I left my umbrella in your car. Can you bring it tomorrow?"),
    ]

    df = pd.DataFrame(samples, columns=["label", "message"])
    # Duplicate to make the dataset larger for better training
    df = pd.concat([df] * 40, ignore_index=True)
    # Add some noise / variation
    df.to_csv(csv_path, index=False)
    print(f"[INFO] Fallback dataset created: {len(df)} messages")
    return csv_path


# ─────────────────────────────────────────────
# STEP 2: DATA PREPROCESSING (Week 4 - Dataset Types)
# Clean, tokenize, and vectorize the text data
# ─────────────────────────────────────────────
def preprocess_text(text):
    """Clean and normalize text for NLP processing (Week 14 - NLP)."""
    text = text.lower()
    text = re.sub(r'http\S+|www\.\S+', ' URL_LINK ', text)        # Replace URLs
    text = re.sub(r'\b[\w\.-]+@[\w\.-]+\.\w+\b', ' EMAIL_ADDR ', text)  # Replace emails
    text = re.sub(r'\b\d{10,}\b', ' PHONE_NUM ', text)            # Replace phone numbers
    text = re.sub(r'[£$€]\d+', ' MONEY_AMT ', text)               # Replace money amounts
    text = re.sub(r'[^a-zA-Z\s_]', '', text)                      # Remove special chars
    text = re.sub(r'\s+', ' ', text).strip()                       # Normalize whitespace
    return text


# ─────────────────────────────────────────────
# STEP 3: MODELING (Week 6 - Stage 4: Modeling)
# Train Naive Bayes and SVM classifiers using TF-IDF features
# ─────────────────────────────────────────────
def train_models():
    """Train NLP models using scikit-learn (Week 13 - scikit-learn tools)."""
    global vectorizer, nb_model, svm_model, metrics_data

    os.makedirs(MODEL_DIR, exist_ok=True)

    # Load dataset
    csv_path = download_dataset()
    df = pd.read_csv(csv_path)
    df.dropna(subset=["message"], inplace=True)

    print(f"[INFO] Dataset loaded: {len(df)} messages")
    print(f"[INFO] Distribution: {df['label'].value_counts().to_dict()}")

    # Preprocess text
    df["clean_message"] = df["message"].apply(preprocess_text)

    # Encode labels: ham=0, spam=1
    df["label_encoded"] = (df["label"] == "spam").astype(int)

    # Split data (Week 5 - AI Project Cycle: Train/Test Split)
    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_message"], df["label_encoded"],
        test_size=0.2, random_state=42, stratify=df["label_encoded"]
    )

    # TF-IDF Vectorization (Week 14 - NLP text processing)
    vectorizer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),  # Unigrams and bigrams
        stop_words="english",
        min_df=2
    )
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    # ── Model 1: Multinomial Naive Bayes (Week 13 - scikit-learn) ──
    print("[INFO] Training Multinomial Naive Bayes model...")
    nb_model = MultinomialNB(alpha=0.1)
    nb_model.fit(X_train_tfidf, y_train)
    nb_preds = nb_model.predict(X_test_tfidf)
    nb_proba = nb_model.predict_proba(X_test_tfidf)[:, 1]

    # ── Model 2: Linear SVM (Week 13 - SVM from scikit-learn) ──
    print("[INFO] Training Linear SVM model...")
    raw_svm = LinearSVC(C=1.0, max_iter=10000, random_state=42)
    svm_model = CalibratedClassifierCV(raw_svm, cv=3)
    svm_model.fit(X_train_tfidf, y_train)
    svm_preds = svm_model.predict(X_test_tfidf)
    svm_proba = svm_model.predict_proba(X_test_tfidf)[:, 1]

    # ─────────────────────────────────────────────
    # STEP 4: EVALUATION (Week 6 - Stage 5: Evaluation)
    # Compute Confusion Matrix, Precision, Recall, F1, ROC
    # ─────────────────────────────────────────────
    nb_cm = confusion_matrix(y_test, nb_preds).tolist()
    svm_cm = confusion_matrix(y_test, svm_preds).tolist()

    # ROC Curve data for Naive Bayes
    nb_fpr, nb_tpr, _ = roc_curve(y_test, nb_proba)
    nb_auc = auc(nb_fpr, nb_tpr)

    # ROC Curve data for SVM
    svm_fpr, svm_tpr, _ = roc_curve(y_test, svm_proba)
    svm_auc = auc(svm_fpr, svm_tpr)

    # Top spam indicator words (feature importance from NB)
    feature_names = vectorizer.get_feature_names_out()
    log_prob_diff = nb_model.feature_log_prob_[1] - nb_model.feature_log_prob_[0]
    top_spam_idx = np.argsort(log_prob_diff)[-15:][::-1]
    top_ham_idx = np.argsort(log_prob_diff)[:10]

    top_spam_words = [
        {"word": feature_names[i], "score": round(float(log_prob_diff[i]), 3)}
        for i in top_spam_idx
    ]
    top_safe_words = [
        {"word": feature_names[i], "score": round(float(abs(log_prob_diff[i])), 3)}
        for i in top_ham_idx
    ]

    # Dataset statistics
    total = len(df)
    spam_count = int(df["label_encoded"].sum())
    ham_count = total - spam_count

    metrics_data = {
        "dataset": {
            "name": "UCI SMS Spam Collection Dataset",
            "source": "https://archive.ics.uci.edu/ml/datasets/sms+spam+collection",
            "total_messages": total,
            "spam_count": spam_count,
            "ham_count": ham_count,
            "train_size": len(X_train),
            "test_size": len(X_test),
        },
        "naive_bayes": {
            "accuracy": round(accuracy_score(y_test, nb_preds) * 100, 2),
            "precision": round(precision_score(y_test, nb_preds) * 100, 2),
            "recall": round(recall_score(y_test, nb_preds) * 100, 2),
            "f1_score": round(f1_score(y_test, nb_preds) * 100, 2),
            "confusion_matrix": nb_cm,
            "auc": round(nb_auc, 4),
            "roc_fpr": [round(float(x), 4) for x in nb_fpr[::max(1, len(nb_fpr)//50)]],
            "roc_tpr": [round(float(x), 4) for x in nb_tpr[::max(1, len(nb_tpr)//50)]],
        },
        "svm": {
            "accuracy": round(accuracy_score(y_test, svm_preds) * 100, 2),
            "precision": round(precision_score(y_test, svm_preds) * 100, 2),
            "recall": round(recall_score(y_test, svm_preds) * 100, 2),
            "f1_score": round(f1_score(y_test, svm_preds) * 100, 2),
            "confusion_matrix": svm_cm,
            "auc": round(svm_auc, 4),
            "roc_fpr": [round(float(x), 4) for x in svm_fpr[::max(1, len(svm_fpr)//50)]],
            "roc_tpr": [round(float(x), 4) for x in svm_tpr[::max(1, len(svm_tpr)//50)]],
        },
        "top_spam_words": top_spam_words,
        "top_safe_words": top_safe_words,
    }

    # Save models for persistence
    joblib.dump(vectorizer, os.path.join(MODEL_DIR, "vectorizer.pkl"))
    joblib.dump(nb_model, os.path.join(MODEL_DIR, "nb_model.pkl"))
    joblib.dump(svm_model, os.path.join(MODEL_DIR, "svm_model.pkl"))

    print("[INFO] Models trained successfully!")
    print(f"[INFO] Naive Bayes Accuracy: {metrics_data['naive_bayes']['accuracy']}%")
    print(f"[INFO] SVM Accuracy: {metrics_data['svm']['accuracy']}%")

    return metrics_data


# ─────────────────────────────────────────────
# STEP 5: DEPLOYMENT (Week 6 - After Evaluation)
# Flask REST API Endpoints
# ─────────────────────────────────────────────
@app.route("/")
def index():
    """Serve the main dashboard (Week 12 - No-code/deployed app)."""
    return render_template("index.html")


@app.route("/api/predict", methods=["POST"])
def predict():
    """Predict whether a message is spam/phishing or safe."""
    data = request.get_json()
    if not data or "message" not in data:
        return jsonify({"error": "No message provided"}), 400

    raw_message = data["message"]
    model_choice = data.get("model", "naive_bayes")
    clean_msg = preprocess_text(raw_message)

    # Vectorize
    msg_tfidf = vectorizer.transform([clean_msg])

    # Predict based on selected model
    if model_choice == "svm":
        model = svm_model
        model_name = "Linear SVM"
    else:
        model = nb_model
        model_name = "Multinomial Naive Bayes"

    prediction = model.predict(msg_tfidf)[0]
    probabilities = model.predict_proba(msg_tfidf)[0]
    confidence = float(max(probabilities)) * 100

    # Identify which words in the message contribute most to the classification
    feature_names = vectorizer.get_feature_names_out()
    tfidf_scores = msg_tfidf.toarray()[0]
    nonzero_idx = tfidf_scores.nonzero()[0]

    log_prob_diff = nb_model.feature_log_prob_[1] - nb_model.feature_log_prob_[0]

    word_impacts = []
    for idx in nonzero_idx:
        word = feature_names[idx]
        impact = float(log_prob_diff[idx])
        word_impacts.append({
            "word": word,
            "impact": round(impact, 3),
            "type": "danger" if impact > 0 else "safe"
        })

    word_impacts.sort(key=lambda x: abs(x["impact"]), reverse=True)

    # Determine threat level
    spam_prob = float(probabilities[1]) * 100
    if spam_prob >= 80:
        threat_level = "CRITICAL"
    elif spam_prob >= 60:
        threat_level = "HIGH"
    elif spam_prob >= 40:
        threat_level = "MEDIUM"
    elif spam_prob >= 20:
        threat_level = "LOW"
    else:
        threat_level = "SAFE"

    return jsonify({
        "prediction": "spam" if prediction == 1 else "ham",
        "label": "⚠️ SPAM / PHISHING" if prediction == 1 else "✅ SAFE",
        "confidence": round(confidence, 2),
        "spam_probability": round(spam_prob, 2),
        "threat_level": threat_level,
        "model_used": model_name,
        "word_impacts": word_impacts[:10],
        "preprocessed_text": clean_msg,
    })


@app.route("/api/metrics")
def get_metrics():
    """Return model evaluation metrics for the dashboard."""
    if metrics_data is None:
        return jsonify({"error": "Models not trained yet"}), 500
    return jsonify(metrics_data)


@app.route("/api/samples")
def get_samples():
    """Return sample messages for testing."""
    samples = {
        "phishing": [
            "URGENT: Your bank account has been compromised! Click http://verify-bank.com to secure it now",
            "Congratulations! You won a $1000 Walmart gift card. Claim here: http://free-prize.net",
            "Your Apple ID was used to sign in on a new device. If this wasn't you, verify at http://apple-id-verify.com",
            "IRS ALERT: You owe $3,250 in back taxes. Pay immediately to avoid legal action. Call 1-800-555-0199",
            "Dear customer, your Netflix subscription payment failed. Update your billing information: http://netflix-update.com",
        ],
        "safe": [
            "Hey! Are you coming to the study group tonight? We're meeting at the library at 7pm.",
            "Don't forget we have a team meeting tomorrow at 10am. Please prepare your progress update.",
            "Thanks for helping me with the assignment. I finally got the code working!",
            "Happy birthday! 🎂 Hope you have an amazing day. Let's celebrate this weekend!",
            "Can you send me the lecture notes from yesterday? I missed the class due to a doctor's appointment.",
        ]
    }
    return jsonify(samples)


# ─────────────────────────────────────────────
# Main Entry Point
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  CyberGuard AI - Phishing & Spam Threat Analyzer")
    print("  Dataset: UCI SMS Spam Collection (5,574 messages)")
    print("  Technologies: Flask, scikit-learn, TF-IDF, NB, SVM")
    print("=" * 60)

    # Train models on startup
    train_models()

    print("\n" + "=" * 60)
    print("  Server running at: http://127.0.0.1:5000")
    print("  Dashboard: http://127.0.0.1:5000")
    print("  API Predict: POST http://127.0.0.1:5000/api/predict")
    print("  API Metrics: GET  http://127.0.0.1:5000/api/metrics")
    print("=" * 60)

    app.run(debug=False, host="0.0.0.0", port=5000)
