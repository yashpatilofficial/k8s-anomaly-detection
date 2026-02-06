# Kubernetes Metrics Anomaly Detection (Week 1)

This project simulates Prometheus-style Kubernetes cluster telemetry and trains an anomaly detection model.

## Goal
Build a reproducible ML pipeline that produces:
- model artifact
- scaler artifact
- schema contract
- metadata with baseline score distribution

## Setup
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt