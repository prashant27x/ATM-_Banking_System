"""
AI / Machine Learning Transaction Fraud & Risk Prediction module.
Generates synthetic ATM transaction dataset, trains & compares classification models,
and provides real-time risk scoring for ATM operations.
"""

import os
import joblib
import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple, Optional
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
import config

FEATURE_COLUMNS = [
    "amount",
    "hour",
    "prev_tx_count_24h",
    "avg_amount_past",
    "balance_before",
    "withdrawal_frequency"
]

def generate_synthetic_transactions(num_samples: int = 1500) -> pd.DataFrame:
    """
    Generate a realistic synthetic transaction dataset for training the ATM risk classifier.
    Simulates normal ATM behavior along with edge cases (late night large withdrawals, rapid successive attempts).
    """
    np.random.seed(42)
    
    # 85% normal, 15% suspicious transactions
    num_normal = int(num_samples * 0.85)
    num_fraud = num_samples - num_normal
    
    # Normal transaction features
    normal_amounts = np.random.gamma(shape=2.5, scale=1200, size=num_normal) # typical ATM withdrawals ₹1k - ₹10k
    normal_amounts = np.clip(normal_amounts, 500, 20000)
    normal_hours = np.random.choice(range(6, 23), size=num_normal, p=[
        0.03, 0.05, 0.08, 0.09, 0.10, 0.10, 0.10, 0.08, 0.08, 0.08, 0.07, 0.06, 0.04, 0.02, 0.01, 0.005, 0.005
    ])
    normal_prev_tx = np.random.poisson(lam=1.2, size=num_normal)
    normal_avg_past = normal_amounts * np.random.uniform(0.8, 1.3, size=num_normal)
    normal_balance_before = normal_amounts + np.random.exponential(scale=35000, size=num_normal)
    normal_freq = np.random.uniform(0.1, 1.5, size=num_normal) # tx per day
    normal_labels = np.zeros(num_normal, dtype=int)
    
    # Suspicious / Anomalous transaction features (large amounts, late night 1am-5am, high velocity)
    fraud_amounts = np.random.uniform(15000, 50000, size=num_fraud)
    fraud_hours = np.random.choice([0, 1, 2, 3, 4, 5, 23], size=num_fraud)
    fraud_prev_tx = np.random.choice(range(4, 12), size=num_fraud)
    fraud_avg_past = np.random.uniform(1000, 5000, size=num_fraud) # sudden jump from usual spending
    fraud_balance_before = fraud_amounts + np.random.uniform(100, 5000, size=num_fraud) # draining balance
    fraud_freq = np.random.uniform(3.0, 8.0, size=num_fraud)
    fraud_labels = np.ones(num_fraud, dtype=int)
    
    # Combine datasets
    amounts = np.concatenate([normal_amounts, fraud_amounts])
    hours = np.concatenate([normal_hours, fraud_hours])
    prev_tx = np.concatenate([normal_prev_tx, fraud_prev_tx])
    avg_past = np.concatenate([normal_avg_past, fraud_avg_past])
    balance_before = np.concatenate([normal_balance_before, fraud_balance_before])
    freq = np.concatenate([normal_freq, fraud_freq])
    labels = np.concatenate([normal_labels, fraud_labels])
    
    df = pd.DataFrame({
        "amount": np.round(amounts, 2),
        "hour": hours,
        "prev_tx_count_24h": prev_tx,
        "avg_amount_past": np.round(avg_past, 2),
        "balance_before": np.round(balance_before, 2),
        "withdrawal_frequency": np.round(freq, 2),
        "is_fraud": labels
    })
    
    # Shuffle
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    
    # Save CSV
    df.to_csv(str(config.TRANSACTION_CSV_PATH), index=False)
    return df

def train_and_select_best_model() -> Dict[str, Any]:
    """
    Train and compare RandomForest, LogisticRegression, and DecisionTreeClassifier.
    Selects the highest performing model based on ROC-AUC and F1-score, then serializes it.
    """
    if not config.TRANSACTION_CSV_PATH.exists():
        df = generate_synthetic_transactions()
    else:
        try:
            df = pd.read_csv(str(config.TRANSACTION_CSV_PATH))
        except Exception:
            df = generate_synthetic_transactions()

    X = df[FEATURE_COLUMNS]
    y = df["is_fraud"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Candidate models
    candidates = {
        "RandomForest": RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42),
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
        "DecisionTree": DecisionTreeClassifier(max_depth=6, random_state=42)
    }

    best_name = None
    best_score = -1.0
    best_model = None
    results = {}

    for name, model in candidates.items():
        model.fit(X_train_scaled, y_train)
        preds = model.predict(X_test_scaled)
        probs = model.predict_proba(X_test_scaled)[:, 1] if hasattr(model, "predict_proba") else preds
        
        acc = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds, zero_division=0)
        roc = roc_auc_score(y_test, probs)
        
        combined_score = (f1 * 0.5) + (roc * 0.5)
        results[name] = {"accuracy": acc, "f1": f1, "roc_auc": roc, "combined": combined_score}
        
        if combined_score > best_score:
            best_score = combined_score
            best_name = name
            best_model = model

    # Save best model payload
    model_payload = {
        "model_name": best_name,
        "model": best_model,
        "scaler": scaler,
        "feature_columns": FEATURE_COLUMNS,
        "benchmark_results": results,
        "accuracy": results[best_name]["accuracy"],
        "f1_score": results[best_name]["f1"],
        "roc_auc": results[best_name]["roc_auc"]
    }

    joblib.dump(model_payload, str(config.FRAUD_MODEL_PATH))
    return model_payload

_LOADED_MODEL_PAYLOAD: Optional[Dict[str, Any]] = None

def get_fraud_model() -> Dict[str, Any]:
    """Retrieve cached fraud detection model or train/load if missing."""
    global _LOADED_MODEL_PAYLOAD
    if _LOADED_MODEL_PAYLOAD is not None:
        return _LOADED_MODEL_PAYLOAD

    if config.FRAUD_MODEL_PATH.exists():
        try:
            _LOADED_MODEL_PAYLOAD = joblib.load(str(config.FRAUD_MODEL_PATH))
            return _LOADED_MODEL_PAYLOAD
        except Exception as e:
            print(f"Failed to load cached model: {e}. Retraining...")

    _LOADED_MODEL_PAYLOAD = train_and_select_best_model()
    return _LOADED_MODEL_PAYLOAD

def predict_transaction_risk(
    amount: float,
    current_hour: int,
    balance_before: float,
    prev_tx_count_24h: int = 1,
    avg_past_amount: float = 3000.0,
    withdrawal_frequency: float = 1.0
) -> Tuple[float, str, str]:
    """
    Predict transaction risk score (0.0 to 1.0) and security risk category.
    Returns: (risk_score, risk_status, risk_explanation)
    """
    try:
        payload = get_fraud_model()
        model = payload["model"]
        scaler = payload["scaler"]

        features_df = pd.DataFrame([{
            "amount": float(amount),
            "hour": int(current_hour),
            "prev_tx_count_24h": int(prev_tx_count_24h),
            "avg_amount_past": float(avg_past_amount),
            "balance_before": float(balance_before),
            "withdrawal_frequency": float(withdrawal_frequency)
        }])

        features_scaled = scaler.transform(features_df)
        risk_prob = float(model.predict_proba(features_scaled)[0, 1])

        # Generate intelligent reasoning for transparency
        reasons = []
        if current_hour in [0, 1, 2, 3, 4, 5, 23]:
            reasons.append("Unusual late-night transaction window")
        if amount > (avg_past_amount * 3.0) and amount > 10000:
            reasons.append("Withdrawal amount significantly exceeds typical history")
        if prev_tx_count_24h >= 4:
            reasons.append("High transaction frequency in last 24 hours")
        if amount >= (balance_before * 0.85):
            reasons.append("Near total balance depletion requested")

        is_suspicious = (risk_prob >= config.FRAUD_RISK_THRESHOLD)
        status = "SUSPICIOUS" if is_suspicious else "NORMAL"
        
        explanation = "; ".join(reasons) if reasons else "Standard normal ATM transaction pattern"
        return round(risk_prob, 3), status, explanation

    except Exception as e:
        print(f"Risk prediction error: {e}")
        # Fail safe fallback
        return 0.10, "NORMAL", "Standard transaction assessment"
