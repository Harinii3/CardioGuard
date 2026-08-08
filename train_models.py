import os
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix
)
from preprocessing import build_preprocessor, ALL_FEATURES, TARGET_COLUMN
from download_data import fetch_dataset, CSV_PATH

MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")

def train_and_evaluate():
    # 1. Fetch data if missing
    fetch_dataset()

    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(f"Dataset not found at {CSV_PATH}")

    df = pd.read_csv(CSV_PATH)
    print(f"Loaded dataset: {df.shape[0]} samples, {df.shape[1]} columns.")

    # Clean target column if binary standard (>0 = 1)
    if 'target' not in df.columns and 'num' in df.columns:
        df['target'] = (df['num'] > 0).astype(int)

    # Handle missing values if any
    for col in ALL_FEATURES:
        if df[col].isnull().sum() > 0:
            if df[col].dtype in [np.float64, np.int64]:
                df[col] = df[col].fillna(df[col].median())
            else:
                df[col] = df[col].fillna(df[col].mode()[0])

    X = df[ALL_FEATURES]
    y = df[TARGET_COLUMN]

    # Stratified Train/Test Split to avoid data leakage
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Fit Preprocessor ONLY on Training set
    preprocessor = build_preprocessor()
    X_train_trans = preprocessor.fit_transform(X_train)
    X_test_trans = preprocessor.transform(X_test)

    # Instantiate Models
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, C=1.0, random_state=42),
        'Decision Tree': DecisionTreeClassifier(max_depth=4, criterion='gini', random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
    }

    eval_results = {}
    fitted_models = {}

    print("\n" + "="*70)
    print("CARDIO GUARD AI — MODEL TRAINING & EVALUATION REPORT")
    print("="*70 + "\n")

    for name, model in models.items():
        # Fit model on preprocessed training data
        model.fit(X_train_trans, y_train)
        fitted_models[name] = model

        # Test set predictions & probabilities
        y_pred = model.predict(X_test_trans)
        y_proba = model.predict_proba(X_test_trans)[:, 1] if hasattr(model, "predict_proba") else None

        # Metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        roc = roc_auc_score(y_test, y_proba) if y_proba is not None else np.nan
        cm = confusion_matrix(y_test, y_pred).tolist()

        eval_results[name] = {
            'accuracy': round(acc, 4),
            'precision': round(prec, 4),
            'recall': round(rec, 4),
            'f1_score': round(f1, 4),
            'roc_auc': round(roc, 4),
            'confusion_matrix': cm
        }

        print(f"--- {name} ---")
        print(f"Accuracy  : {acc:.4f}")
        print(f"Precision : {prec:.4f}")
        print(f"Recall    : {rec:.4f} (Sensitivity)")
        print(f"F1-Score  : {f1:.4f}")
        print(f"ROC-AUC   : {roc:.4f}")
        print(f"Confusion Matrix:\n{np.array(cm)}\n")

    # Select best model dynamically
    # Priority in cardiovascular risk screening: High Recall (minimizes missed risk) balanced with F1 & ROC-AUC
    best_model_name = None
    best_score = -1.0

    for name, res in eval_results.items():
        # Combined score weighting Recall (0.4), F1 (0.4), and ROC-AUC (0.2)
        score = (res['recall'] * 0.4) + (res['f1_score'] * 0.4) + (res['roc_auc'] * 0.2)
        if score > best_score:
            best_score = score
            best_model_name = name

    best_res = eval_results[best_model_name]
    selection_reason = (
        f"{best_model_name} achieved the highest composite performance for cardiovascular risk screening "
        f"with a Recall of {best_res['recall']*100:.1f}%, F1-score of {best_res['f1_score']:.4f}, "
        f"and ROC-AUC of {best_res['roc_auc']:.4f}. In clinical risk screening, minimizing False Negatives "
        f"(high Recall) is prioritized to ensure high-risk individuals receive timely clinical review."
    )

    print("="*70)
    print(f"SELECTED MODEL: {best_model_name}")
    print(f"REASON        : {selection_reason}")
    print("="*70 + "\n")

    # Save models and preprocessor using joblib
    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(preprocessor, os.path.join(MODELS_DIR, "preprocessor.pkl"))
    joblib.dump(fitted_models['Logistic Regression'], os.path.join(MODELS_DIR, "logistic_regression.pkl"))
    joblib.dump(fitted_models['Decision Tree'], os.path.join(MODELS_DIR, "decision_tree.pkl"))
    joblib.dump(fitted_models['Random Forest'], os.path.join(MODELS_DIR, "random_forest.pkl"))

    payload = {
        'evaluation': eval_results,
        'selected_model': best_model_name,
        'selection_reason': selection_reason,
        'feature_names': ALL_FEATURES
    }
    joblib.dump(payload, os.path.join(MODELS_DIR, "evaluation_results.pkl"))

    print(f"All models, preprocessor, and evaluation metadata successfully saved to {MODELS_DIR}/")

if __name__ == "__main__":
    train_and_evaluate()
