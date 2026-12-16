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

DATA_PATH = Path("data/processed/pcg_features_v2.csv")

MODEL_PATH = Path("models/ecg_guard_pcg_rf_v2.pkl")
METRICS_PATH = Path("results/metrics/pcg_model_v2_metrics.json")
PREDICTIONS_PATH = Path("results/pcg_model_v2_predictions.csv")

df = pd.read_csv(DATA_PATH)

# Separate features and metadata
metadata_columns = ["recording", "source_database", "label"]

feature_columns = [
    col for col in df.columns
    if col not in metadata_columns
]

X = df[feature_columns]
y = df["label"]
groups = df["source_database"]

# Data validation
if len(df) != 3240:
    raise ValueError(f"Expected 3240 recordings, found {len(df)}")

if len(feature_columns) != 48:
    raise ValueError(f"Expected 48 features, found {len(feature_columns)}")

if X.isna().any().any():
    raise ValueError("Missing feature values detected")

if not np.isfinite(X.to_numpy()).all():
    raise ValueError("Non-finite feature values detected")

if set(y.unique()) != {0, 1}:
    raise ValueError("Expected labels 0 and 1")

if df.duplicated(["source_database", "recording"]).any():
    raise ValueError("Duplicate recordings detected")

sources = sorted(groups.unique())

all_predictions = []
fold_results = []

print("\nPCG MODEL V2")
print("=" * 55)
print("Total recordings:", len(df))
print("Total features:", len(feature_columns))
print("Source databases:", len(sources))

# Leave-One-Database-Out validation
for source in sources:

    train_mask = groups != source
    test_mask = groups == source

    X_train = X.loc[train_mask]
    X_test = X.loc[test_mask]

    y_train = y.loc[train_mask]
    y_test = y.loc[test_mask]

    print(f"\nTesting source: {source}")
    print("-" * 40)

    print("Training samples:", len(X_train))
    print("Testing samples:", len(X_test))

    if y_train.nunique() != 2 or y_test.nunique() != 2:
        raise ValueError(
            f"Both classes must be present in training and test data: {source}"
        )

    model = RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    abnormal_index = list(model.classes_).index(1)
    abnormal_scores = model.predict_proba(X_test)[:, abnormal_index]

    cm = confusion_matrix(y_test, predictions, labels=[0, 1])

    tn, fp, fn, tp = cm.ravel()

    specificity = tn / (tn + fp) if (tn + fp) else 0

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, zero_division=0)
    sensitivity = recall_score(y_test, predictions, zero_division=0)
    f1 = f1_score(y_test, predictions, zero_division=0)
    auc = roc_auc_score(y_test, abnormal_scores)

    result = {
        "source": source,
        "training_samples": int(len(X_train)),
        "testing_samples": int(len(X_test)),
        "accuracy": float(accuracy),
        "precision": float(precision),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "f1_score": float(f1),
        "roc_auc": float(auc),
        "confusion_matrix": cm.tolist()
    }

    fold_results.append(result)

    print(f"Accuracy:     {accuracy:.4f}")
    print(f"Precision:    {precision:.4f}")
    print(f"Sensitivity:  {sensitivity:.4f}")
    print(f"Specificity:  {specificity:.4f}")
    print(f"F1 Score:     {f1:.4f}")
    print(f"ROC-AUC:      {auc:.4f}")
    print("Confusion Matrix:")
    print(cm)

    for index, actual, predicted, score in zip(
        X_test.index,
        y_test,
        predictions,
        abnormal_scores
    ):
        all_predictions.append({
            "recording": df.loc[index, "recording"],
            "source_database": source,
            "actual": int(actual),
            "predicted": int(predicted),
            "abnormal_score": float(score)
        })

# Combined out-of-source predictions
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

print("\n" + "=" * 55)
print("OVERALL OUT-OF-SOURCE PERFORMANCE")
print("=" * 55)

for metric, value in overall.items():
    print(f"{metric}: {value}")

# Save out-of-source predictions
PREDICTIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
oof.to_csv(PREDICTIONS_PATH, index=False)

# Train final deployment model on all recordings
print("\nTraining final deployment model on all 3240 recordings...")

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
    "fold_results": fold_results,
    "overall_out_of_source_performance": overall,
    "final_model_training_samples": int(len(X)),
    "feature_columns": feature_columns
}

with open(METRICS_PATH, "w") as file:
    json.dump(report, file, indent=4)

print("\nPCG MODEL V2 COMPLETE")
print("Model saved:", MODEL_PATH)
print("Metrics saved:", METRICS_PATH)
print("Predictions saved:", PREDICTIONS_PATH)