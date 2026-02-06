# Training script
import joblib
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from utils import ensure_dir, save_json, utc_now

DATA_PATH = "data/train.csv"
ARTIFACT_DIR = "artifacts"

MODEL_PATH = f"{ARTIFACT_DIR}/model.joblib"
SCALER_PATH = f"{ARTIFACT_DIR}/scaler.joblib"
SCHEMA_PATH = f"{ARTIFACT_DIR}/schema.json"
METADATA_PATH = f"{ARTIFACT_DIR}/metadata.json"

RANDOM_SEED = 42


def main():
    ensure_dir(ARTIFACT_DIR)

    df = pd.read_csv(DATA_PATH)

    # Drop non-feature columns
    feature_cols = [c for c in df.columns if c not in ["timestamp", "anomaly_type"]]
    X = df[feature_cols]

    # Save schema (contract for inference)
    schema = {
        "features": feature_cols,
        "timestamp_column": "timestamp",
        "label_column": None,
        "description": "Expected input schema for Kubernetes metrics anomaly detection model.",
    }
    save_json(SCHEMA_PATH, schema)

    # Scaling is required because IsolationForest is distance-sensitive
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = IsolationForest(
        n_estimators=200,
        contamination=0.03,  # assumption: ~3% anomalies in real traffic
        random_state=RANDOM_SEED,
    )

    model.fit(X_scaled)

    # IsolationForest gives anomaly score via decision_function
    scores = model.decision_function(X_scaled)
    mean_score = float(scores.mean())
    std_score = float(scores.std())
    min_score = float(scores.min())
    max_score = float(scores.max())

    # Persist artifacts
    joblib.dump(model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)

    metadata = {
        "trained_at_utc": utc_now(),
        "model_type": "IsolationForest",
        "random_seed": RANDOM_SEED,
        "contamination": 0.03,
        "training_rows": int(df.shape[0]),
        "feature_count": int(len(feature_cols)),
        "feature_columns": feature_cols,
        "baseline_score_stats": {
            "mean": mean_score,
            "std": std_score,
            "min": min_score,
            "max": max_score,
        },
        "notes": "Baseline model trained on synthetic Kubernetes-like metrics.",
    }

    save_json(METADATA_PATH, metadata)

    print("Training complete. Artifacts written to ./artifacts/")
    print(f" - {MODEL_PATH}")
    print(f" - {SCALER_PATH}")
    print(f" - {SCHEMA_PATH}")
    print(f" - {METADATA_PATH}")


if __name__ == "__main__":
    main()