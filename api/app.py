"""Prediction API for early job-failure prediction (runs on the Auto Scaling group behind the ALB).

The model and a sample of test jobs are loaded from S3 at start-up using the instance role.
Endpoints:
  GET  /health                  -> load balancer health check
  GET  /                        -> short status page (instance id, AZ, model threshold)
  POST /predict                 -> JSON list of jobs (feature dicts) -> P(fail) + stop decision
  GET  /predict_sample?n=500    -> scores n random test jobs (used for the load test)
"""
import io
import json
import os
import time
import urllib.request

import boto3
import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request

BUCKET = os.environ.get("BUCKET", "cs489-job-failure-2026")
REGION = os.environ.get("AWS_REGION", "eu-north-1")
s3 = boto3.client("s3", region_name=REGION)


def _load(key):
    return s3.get_object(Bucket=BUCKET, Key=key)["Body"].read()


bundle = joblib.load(io.BytesIO(_load("results/model.joblib")))
MODEL, FEATURES, THRESHOLD = bundle["model"], bundle["features"], bundle["threshold"]
SAMPLE = pd.read_csv(io.BytesIO(_load("processed/test.csv")))[FEATURES]


def _metadata(path):
    try:
        tok = urllib.request.Request("http://169.254.169.254/latest/api/token", method="PUT",
                                     headers={"X-aws-ec2-metadata-token-ttl-seconds": "60"})
        token = urllib.request.urlopen(tok, timeout=1).read().decode()
        req = urllib.request.Request(f"http://169.254.169.254/latest/meta-data/{path}",
                                     headers={"X-aws-ec2-metadata-token": token})
        return urllib.request.urlopen(req, timeout=1).read().decode()
    except Exception:
        return "local"


INSTANCE, AZ = _metadata("instance-id"), _metadata("placement/availability-zone")
app = Flask(__name__)


@app.get("/health")
def health():
    return "ok", 200


@app.get("/")
def index():
    return jsonify({"service": "CS489 early job-failure prediction", "instance": INSTANCE,
                    "availability_zone": AZ, "threshold": THRESHOLD, "features": len(FEATURES)})


@app.post("/predict")
def predict():
    jobs = request.get_json(force=True)
    jobs = jobs if isinstance(jobs, list) else [jobs]
    X = pd.DataFrame(jobs).reindex(columns=FEATURES).astype(float)
    p = MODEL.predict_proba(X)[:, 1]
    return jsonify({"instance": INSTANCE, "availability_zone": AZ, "predictions": [
        {"p_fail": round(float(v), 4), "decision": "STOP" if v >= THRESHOLD else "CONTINUE"}
        for v in p]})


@app.get("/predict_sample")
def predict_sample():
    n = min(int(request.args.get("n", 500)), 5000)
    t0 = time.time()
    X = SAMPLE.sample(n, replace=True, random_state=np.random.randint(1e9))
    p = MODEL.predict_proba(X)[:, 1]
    return jsonify({"instance": INSTANCE, "availability_zone": AZ, "jobs_scored": n,
                    "jobs_to_stop": int((p >= THRESHOLD).sum()),
                    "latency_ms": round(1000 * (time.time() - t0), 1)})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080)
