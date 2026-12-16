from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score
)

DATA_PATH = Path("data/processed/pcg_features_v3.csv")
MODEL_PATH = Path("models/ecg_guard_pcg_rf_v3.pkl")
METRICS_PATH = Path("results/metrics/pcg_model_v3_metrics.json")
PREDICTIONS_PATH = Path("results/pcg_model_v3_predictions.csv")

df = pd.read_csv(DATA_PATH)

# Exclude metadata and retain only the 48 model features
metadata = [
    "recording",
    "source_database",
    "label",
    "original_rms",
    "normalization_gain"
]

feature_columns = [c for c in df.columns if c not in metadata]

X = df[feature_columns]
y = df["label"]
groups = df["source_database"]

if len(df) != 3240:
    raise ValueError("Unexpected dataset size")

if len(feature_columns) != 48:
    raise ValueError(f"Expected 48 features, found {len(feature_columns)}")

if not np.isfinite(X.to_numpy()).all():
    raise ValueError("Invalid feature values detected")

all_predictions = []
fold_results = []

print("\nPCG MODEL V3")
print("=" * 50)
print("Total recordings:", len(df))
print("Features:", len(feature_columns))

# Leave-One-Database-Out validation
for source in sorted(groups.unique()):

    train_mask = groups != source
    test_mask = groups == source

    X_train = X.loc[train_mask]
    X_test = X.loc[test_mask]

    y_train = y.loc[train_mask]
    y_test = y.loc[test_mask]

    model = RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    abnormal_index = list(model.classes_).index(1)
    scores = model.predict_proba(X_test)[:, abnormal_index]

    cm = confusion_matrix(y_test, predictions, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    result = {
        "source": source,
        "training_samples": int(len(X_train)),
        "testing_samples": int(len(X_test)),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(
            y_test, predictions, zero_division=0
        )),
        "sensitivity": float(recall_score(
            y_test, predictions, zero_division=0
        )),
        "specificity": float(tn / (tn + fp)),
        "f1_score": float(f1_score(
            y_test, predictions, zero_division=0
        )),
        "roc_auc": float(roc_auc_score(y_test, scores)),
        "confusion_matrix": cm.tolist()
    }

    fold_results.append(result)

    print(f"\nTesting source: {source}")
    print("-" * 40)

    for metric in [
        "accuracy", "precision", "sensitivity",
        "specificity", "f1_score", "roc_auc"
    ]:
        print(f"{metric}: {result[metric]:.4f}")

    print("Confusion matrix:")
    print(cm)

    for index, actual, predicted, score in zip(
        X_test.index, y_test, predictions, scores
    ):
        all_predictions.append({
            "recording": df.loc[index, "recording"],
            "source_database": source,
            "actual": int(actual),
            "predicted": int(predicted),
            "abnormal_score": float(score)
        })

# Combined out-of-source evaluation
oof = pd.DataFrame(all_predictions)

actual = oof["actual"]
predicted = oof["predicted"]
scores = oof["abnormal_score"]

cm = confusion_matrix(actual, predicted, labels=[0, 1])
tn, fp, fn, tp = cm.ravel()

overall = {
    "accuracy": float(accuracy_score(actual, predicted)),
    "precision": float(precision_score(actual, predicted, zero_division=0)),
    "sensitivity": float(recall_score(actual, predicted, zero_division=0)),
    "specificity": float(tn / (tn + fp)),
    "f1_score": float(f1_score(actual, predicted, zero_division=0)),
    "roc_auc": float(roc_auc_score(actual, scores)),
    "confusion_matrix": cm.tolist(),
    "total_recordings": int(len(oof))
}

print("\nOVERALL V3 OUT-OF-SOURCE PERFORMANCE")
print("=" * 50)

for key, value in overall.items():
    print(f"{key}: {value}")

# Save predictions
PREDICTIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
oof.to_csv(PREDICTIONS_PATH, index=False)

# Train final deployment model on all recordings
print("\nTraining final V3 deployment model...")

final_model = RandomForestClassifier(
    n_estimators=300,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

final_model.fit(X, y)

MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)

joblib.dump(final_model, MODEL_PATH)

report = {
    "validation_method": "Leave-One-Database-Out",
    "normalization": "Per-recording RMS normalization",
    "target_rms": 0.1,
    "feature_columns": feature_columns,
    "fold_results": fold_results,
    "overall_performance": overall
}

with open(METRICS_PATH, "w") as file:
    json.dump(report, file, indent=4)

print("\nPCG MODEL V3 COMPLETE")
print("Model:", MODEL_PATH)
print("Metrics:", METRICS_PATH)
print("Predictions:", PREDICTIONS_PATH)