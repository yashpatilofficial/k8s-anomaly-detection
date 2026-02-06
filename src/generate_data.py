# Data generation script
import numpy as np
import pandas as pd
from datetime import datetime, timedelta, timezone
from utils import ensure_dir

DATA_DIR = "data"

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)


def seasonal_wave(t, period_minutes=1440):
    # daily periodicity (1440 minutes = 24h)
    return np.sin(2 * np.pi * (t / period_minutes))


def clamp(x, lo, hi):
    return np.maximum(lo, np.minimum(hi, x))


def generate_k8s_metrics(start_time, minutes, anomaly=False):
    rows = []
    base_time = start_time

    for i in range(minutes):
        ts = base_time + timedelta(minutes=i)

        wave = seasonal_wave(i)
        noise = np.random.normal(0, 0.05)

        # --- Normal patterns (Prometheus-like) ---
        node_cpu = 35 + 25 * wave + np.random.normal(0, 4)
        node_mem = 50 + 15 * wave + np.random.normal(0, 3)
        node_disk = 55 + 5 * wave + np.random.normal(0, 2)

        http_rps = 120 + 80 * (wave + 1) + np.random.normal(0, 10)
        http_error_rate = 0.01 + abs(noise) * 0.01
        latency_p95 = 120 + 50 * (wave + 1) + np.random.normal(0, 8)

        pod_restarts_rate = abs(np.random.normal(0.05, 0.02))
        pending_pods = max(0, int(np.random.normal(2, 1)))
        replica_mismatch = max(0, int(np.random.normal(0.2, 0.5)))

        apiserver_rps = 30 + 10 * (wave + 1) + np.random.normal(0, 2)
        etcd_disk_usage = 60 + 3 * wave + np.random.normal(0, 1)

        anomaly_type = "none"

        # --- Inject anomalies into LIVE data ---
        if anomaly:
            # choose anomaly window
            if 400 <= i <= 430:
                # traffic spike
                http_rps *= 2.5
                node_cpu += 35
                latency_p95 += 80
                anomaly_type = "traffic_spike"

            if 700 <= i <= 760:
                # memory leak pattern (gradual increase)
                node_mem += (i - 700) * 0.35
                anomaly_type = "memory_leak"

            if 900 <= i <= 920:
                # restart storm
                pod_restarts_rate += 0.8
                pending_pods += 15
                replica_mismatch += 5
                anomaly_type = "restart_storm"

            if 1050 <= i <= 1070:
                # latency regression without huge CPU increase
                latency_p95 += 180
                http_error_rate += 0.05
                anomaly_type = "latency_regression"

            if 1200 <= i <= 1230:
                # disk pressure event
                node_disk += 25
                etcd_disk_usage += 15
                anomaly_type = "disk_pressure"

        # clamp realistic ranges
        node_cpu = clamp(node_cpu, 0, 100)
        node_mem = clamp(node_mem, 0, 100)
        node_disk = clamp(node_disk, 0, 100)
        http_error_rate = clamp(http_error_rate, 0, 1)
        latency_p95 = clamp(latency_p95, 10, 5000)
        etcd_disk_usage = clamp(etcd_disk_usage, 0, 100)

        rows.append(
            {
                "timestamp": ts.isoformat(),
                "node_cpu_usage_percent": float(node_cpu),
                "node_memory_usage_percent": float(node_mem),
                "node_disk_usage_percent": float(node_disk),
                "pod_restarts_total_rate": float(pod_restarts_rate),
                "pending_pods_count": int(pending_pods),
                "deployment_replica_mismatch": int(replica_mismatch),
                "http_requests_per_second": float(http_rps),
                "http_error_rate": float(http_error_rate),
                "http_latency_p95_ms": float(latency_p95),
                "apiserver_request_rate": float(apiserver_rps),
                "etcd_disk_fs_usage_percent": float(etcd_disk_usage),
                "anomaly_type": anomaly_type,
            }
        )

    return pd.DataFrame(rows)


def main():
    ensure_dir(DATA_DIR)

    start = datetime(2026, 1, 1, tzinfo=timezone.utc)

    train_df = generate_k8s_metrics(start, minutes=1440, anomaly=False)
    live_df = generate_k8s_metrics(start, minutes=1440, anomaly=True)

    train_df.to_csv(f"{DATA_DIR}/train.csv", index=False)
    live_df.to_csv(f"{DATA_DIR}/live.csv", index=False)

    print("Generated datasets:")
    print(" - data/train.csv (normal-ish baseline)")
    print(" - data/live.csv  (contains injected anomalies)")


if __name__ == "__main__":
    main()