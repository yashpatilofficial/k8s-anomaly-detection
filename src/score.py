import joblib
import pandas as pd
from utils import load_json

MODEL_PATH = "artifacts/model.joblib"
SCALER_PATH = "artifacts/scaler.joblib"
SCHEMA_PATH = "artifacts/schema.json"

LIVE_DATA_PATH = "data/live.csv"
OUTPUT_PATH = "data/scored_live.csv"


def main():
    schema = load_json(SCHEMA_PATH)
    feature_cols = schema["features"]

    df = pd.read_csv(LIVE_DATA_PATH)

    X = df[feature_cols]

    scaler = joblib.load(SCALER_PATH)
    model = joblib.load(MODEL_PATH)

    X_scaled = scaler.transform(X)

    # Higher = normal, Lower = anomaly
    score = model.decision_function(X_scaled)

    # Normalize into 0-1 anomaly_score
    anomaly_score = 1 - ((score - score.min()) / (score.max() - score.min() + 1e-9))

    df["anomaly_score"] = anomaly_score
    df["is_anomaly"] = df["anomaly_score"] > 0.75

    df.to_csv(OUTPUT_PATH, index=False)

    anomalies = df[df["is_anomaly"] == True]

    print(f"Scored live dataset saved to: {OUTPUT_PATH}")
    print(f"Detected anomalies: {len(anomalies)}")

    if len(anomalies) > 0:
        print("\nSample anomaly events:")
        sample = anomalies.head(10)
        for _, row in sample.iterrows():
            print(
                f"timestamp={row['timestamp']} "
                f"score={row['anomaly_score']:.3f} "
                f"type={row.get('anomaly_type','unknown')}"
            )


if __name__ == "__main__":
    main()