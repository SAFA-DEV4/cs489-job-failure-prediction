"""Train and evaluate early job-failure predictors; estimate compute hours saved.

Runs on EC2. Reads the raw trace from S3, writes processed data and results back to S3.

Usage (on EC2, credentials come from the instance profile - no keys):
    python3 src/train.py --bucket cs489-job-failure-2026 --region eu-north-1
Local test:
    python3 src/train.py --local-csv borg_traces_data.csv --out-dir out
"""
import argparse
import io
import json
import logging
import os
import platform
import sys
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (average_precision_score, f1_score, matthews_corrcoef,  # noqa: E402
                             precision_score, recall_score, roc_auc_score, accuracy_score)
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import (STATIC_FEATURES, USAGE_FEATURES, add_user_history,  # noqa: E402
                      load_and_clean, temporal_group_split)

SEED = 42
RAW_KEY = "raw/borg_traces_data.csv"
log = logging.getLogger("cs489")


# ----------------------------------------------------------------------------- I/O helpers
class Store:
    """Reads/writes either S3 (default, on EC2) or a local folder (testing)."""

    def __init__(self, bucket=None, region=None, out_dir=None):
        self.bucket, self.out_dir = bucket, out_dir
        if bucket:
            import boto3
            self.s3 = boto3.client("s3", region_name=region)

    def read_csv(self, key, local_csv=None):
        if local_csv:
            return pd.read_csv(local_csv)
        obj = self.s3.get_object(Bucket=self.bucket, Key=key)
        return pd.read_csv(obj["Body"])

    def put_bytes(self, key, data: bytes, content_type="application/octet-stream"):
        if self.bucket:
            self.s3.put_object(Bucket=self.bucket, Key=key, Body=data, ContentType=content_type)
            log.info("wrote s3://%s/%s (%d bytes)", self.bucket, key, len(data))
        else:
            path = os.path.join(self.out_dir, key)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "wb") as f:
                f.write(data)
            log.info("wrote %s", path)

    def put_df(self, key, df):
        self.put_bytes(key, df.to_csv(index=False).encode(), "text/csv")

    def put_json(self, key, obj):
        self.put_bytes(key, json.dumps(obj, indent=2, default=float).encode(), "application/json")

    def put_fig(self, key, fig):
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        self.put_bytes(key, buf.getvalue(), "image/png")


def setup_logging(log_group=None, region=None):
    handlers = [logging.StreamHandler(sys.stdout)]
    os.makedirs("logs", exist_ok=True)
    handlers.append(logging.FileHandler("logs/train.log"))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=handlers)
    if log_group:
        try:
            import boto3
            import watchtower
            log.addHandler(watchtower.CloudWatchLogHandler(
                log_group_name=log_group, log_stream_name="train-{strftime:%Y-%m-%d-%H%M%S}",
                boto3_client=boto3.client("logs", region_name=region)))
            log.info("CloudWatch Logs enabled: group %s", log_group)
        except Exception as e:  # keep training even if logging to CloudWatch fails
            log.warning("CloudWatch Logs not enabled: %s", e)


def put_metrics(region, metrics: dict):
    try:
        import boto3
        cw = boto3.client("cloudwatch", region_name=region)
        cw.put_metric_data(Namespace="CS489/JobFailure", MetricData=[
            {"MetricName": k, "Value": float(v), "Unit": "None"} for k, v in metrics.items()])
        log.info("published %d CloudWatch metrics", len(metrics))
    except Exception as e:
        log.warning("CloudWatch metrics not published: %s", e)


# ----------------------------------------------------------------------------- evaluation
def classification_metrics(y, p, thr):
    yhat = (p >= thr).astype(int)
    return {
        "accuracy": accuracy_score(y, yhat), "precision": precision_score(y, yhat, zero_division=0),
        "recall": recall_score(y, yhat), "f1": f1_score(y, yhat), "mcc": matthews_corrcoef(y, yhat),
        "roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p), "threshold": thr,
    }


def savings(df, p, thr):
    """Net compute saved by stopping instances predicted to fail at the decision point.

    True positive  -> saves the CPU the failing instance would still use: remaining_h x avg CPU.
    False positive -> loses a healthy instance; it must be rerun from the observed window
                      start to its finish: (finish - window start) x avg CPU (lower bound).
    CPU is in Google's normalized CPU units, so results are normalized CPU-hours (NCU-h).
    """
    stop = p >= thr
    cpu = df["avg_cpus"].fillna(0).to_numpy()
    y = df["label"].to_numpy()
    saved = (df["remaining_hours"].to_numpy() * cpu)[stop & (y == 1)].sum()
    lost = (df["elapsed_to_end_hours"].to_numpy() * cpu)[stop & (y == 0)].sum()
    wasted_total = (df["remaining_hours"].to_numpy() * cpu)[y == 1].sum()
    return {"saved_ncu_h": saved, "lost_ncu_h": lost, "net_saved_ncu_h": saved - lost,
            "failed_waste_ncu_h": wasted_total,
            "net_saved_pct_of_waste": 100 * (saved - lost) / wasted_total if wasted_total else 0,
            "jobs_stopped": int(stop.sum()), "healthy_jobs_killed": int((stop & (y == 0)).sum())}


def cost_aware_threshold(df, p, min_precision=0.9):
    """Highest net compute saved on the VALIDATION set, among thresholds whose precision
    is at least `min_precision` (i.e. at most ~1 healthy job stopped per 10 stops)."""
    best_t, best_s = 0.5, -np.inf
    for t in np.round(np.arange(0.05, 0.96, 0.05), 2):
        stop = p >= t
        if stop.sum() == 0 or precision_score(df["label"], stop) < min_precision:
            continue
        s = savings(df, p, t)["net_saved_ncu_h"]
        if s > best_s:
            best_t, best_s = float(t), s
    return best_t


BASELINE = "Baseline: LogReg (submission features)"
PROPOSED = "Proposed: RandomForest (submission + early usage)"


def make_models():
    lr = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                       LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED))
    rf = make_pipeline(SimpleImputer(strategy="median"),
                       RandomForestClassifier(n_estimators=300, min_samples_leaf=50, n_jobs=-1,
                                              class_weight="balanced", random_state=SEED))
    return {BASELINE: (lr, STATIC_FEATURES), PROPOSED: (rf, STATIC_FEATURES + USAGE_FEATURES)}


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bucket")
    ap.add_argument("--region", default=os.environ.get("AWS_REGION", "eu-north-1"))
    ap.add_argument("--raw-key", default=RAW_KEY)
    ap.add_argument("--local-csv")
    ap.add_argument("--out-dir", default="out")
    ap.add_argument("--log-group", default=None)
    args = ap.parse_args()

    setup_logging(args.log_group, args.region)
    np.random.seed(SEED)
    t_start = time.time()
    store = Store(args.bucket, args.region, args.out_dir)
    log.info("python %s | pandas %s | sklearn %s | host %s", platform.python_version(),
             pd.__version__, sklearn.__version__, platform.node())

    # 1. load raw data from S3
    t0 = time.time()
    raw = store.read_csv(args.raw_key, args.local_csv)
    log.info("loaded raw data: %d rows x %d cols in %.1fs", *raw.shape, time.time() - t0)

    # 2. preprocess
    t0 = time.time()
    df = load_and_clean(raw)
    del raw
    log.info("after filtering: %d instance events (%.1f%% FAIL), %d jobs, %.1fs", len(df),
             100 * df["label"].mean(), df["collection_id"].nunique(), time.time() - t0)

    # 3. temporal, job-grouped split (no job appears in two splits)
    train, val, test = temporal_group_split(df)
    (train, val, test), user_stats = add_user_history(train, [val, test])
    for name, part in [("train", train), ("val", val), ("test", test)]:
        log.info("%s: %d rows, %.1f%% FAIL", name, len(part), 100 * part["label"].mean())
    keep = ["collection_id", "day", "label", "remaining_hours", "elapsed_to_end_hours"] + \
        STATIC_FEATURES + USAGE_FEATURES
    for name, part in [("train", train), ("val", val), ("test", test)]:
        store.put_df(f"processed/{name}.csv", part[keep])

    # 4. train + evaluate (each model with the default 0.5 threshold and the cost-aware one)
    rows, curves, fitted = [], {}, {}
    grid = np.round(np.arange(0.05, 0.96, 0.05), 2)
    for name, (model, feats) in make_models().items():
        t0 = time.time()
        model.fit(train[feats], train["label"])
        fit_s = time.time() - t0
        p_val = model.predict_proba(val[feats])[:, 1]
        t0 = time.time()
        p_test = model.predict_proba(test[feats])[:, 1]
        pred_ms = 1000 * (time.time() - t0) / len(test)
        for policy, thr in [("default 0.5", 0.5), ("cost-aware", cost_aware_threshold(val, p_val))]:
            row = {"model": name, "threshold_policy": policy,
                   **classification_metrics(test["label"].to_numpy(), p_test, thr),
                   **savings(test, p_test, thr), "train_time_s": fit_s,
                   "predict_ms_per_job": pred_ms}
            rows.append(row)
            log.info("%s [%s] | P %.3f R %.3f F1 %.3f | ROC-AUC %.3f PR-AUC %.3f | thr %.2f | "
                     "net saved %.1f NCU-h (%.1f%% of waste) | healthy killed %d", name, policy,
                     row["precision"], row["recall"], row["f1"], row["roc_auc"], row["pr_auc"], thr,
                     row["net_saved_ncu_h"], row["net_saved_pct_of_waste"],
                     row["healthy_jobs_killed"])
        curves[name] = (grid, [savings(test, p_test, t)["net_saved_ncu_h"] for t in grid],
                        [savings(test, p_test, t)["healthy_jobs_killed"] for t in grid])
        fitted[name] = (model, feats, p_test)
    results = pd.DataFrame(rows)

    # 5. leakage check: same proposed model with a RANDOM row split (what most prior work does)
    model, feats = make_models()[PROPOSED]
    tr, te = train_test_split(df, test_size=0.3, random_state=SEED, stratify=df["label"])
    (tr, te), _ = add_user_history(tr, [te])
    model.fit(tr[feats], tr["label"])
    p = model.predict_proba(te[feats])[:, 1]
    random_split = classification_metrics(te["label"].to_numpy(), p, 0.5)
    log.info("random-split check (optimistic): F1 %.3f ROC-AUC %.3f", random_split["f1"],
             random_split["roc_auc"])

    # 6. how early: recall of the proposed model by remaining time before the failure
    name = PROPOSED
    model, feats, p_test = fitted[name]
    best = results[(results.model == name) & (results.threshold_policy == "cost-aware")].iloc[0]
    thr = float(best["threshold"])
    fails = test[test["label"] == 1].copy()
    fails["caught"] = p_test[test["label"].to_numpy() == 1] >= thr
    bins = [0, 0.5, 2, 6, 24, 1e9]
    labels = ["<30 min", "30 min-2 h", "2-6 h", "6-24 h", ">24 h"]
    fails["lead_time"] = pd.cut(fails["remaining_hours"], bins=bins, labels=labels)
    lead = fails.groupby("lead_time", observed=False)["caught"].agg(["mean", "count"]).reset_index()
    lead.columns = ["time_before_failure", "recall", "n_failed_jobs"]

    # 7. feature importance (permutation would be slow; use RF impurity importance)
    rf_model, rf_feats, _ = fitted[PROPOSED]
    imp = pd.Series(rf_model[-1].feature_importances_, index=rf_feats).sort_values(ascending=False)

    # 8. save results to S3
    store.put_df("results/comparison_table.csv", results)
    store.put_df("results/recall_by_lead_time.csv", lead)
    store.put_df("results/feature_importance.csv", imp.rename("importance").reset_index())
    total_s = time.time() - t_start
    summary = {
        "run_finished_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
        "host": platform.node(), "python": platform.python_version(), "pandas": pd.__version__,
        "sklearn": sklearn.__version__, "numpy": np.__version__, "seed": SEED,
        "rows_after_filter": len(df), "fail_rate": float(df["label"].mean()),
        "split_rows": {"train": len(train), "val": len(val), "test": len(test)},
        "split_days": "train: jobs first seen day<20, val: 20-24, test: >=25",
        "random_split_check": random_split, "total_runtime_s": total_s,
        "results": rows,
    }
    store.put_json("results/summary.json", summary)
    store.put_bytes("results/model.joblib", _dump_model(model, feats, thr, user_stats))

    _plots(store, results, curves, lead, imp, random_split)
    if args.bucket:
        put_metrics(args.region, {"ProposedF1": best["f1"], "ProposedPRAUC": best["pr_auc"],
                                  "NetSavedNCUh": best["net_saved_ncu_h"],
                                  "TrainingRuntimeSeconds": total_s})
    log.info("DONE in %.1fs", total_s)
    print(results[["model", "threshold_policy", "precision", "recall", "f1", "roc_auc", "pr_auc", "threshold",
                   "net_saved_ncu_h", "net_saved_pct_of_waste"]].round(3).to_string(index=False))


def _dump_model(model, feats, thr, user_stats):
    buf = io.BytesIO()
    joblib.dump({"model": model, "features": feats, "threshold": thr,
                 "user_stats": user_stats}, buf)
    return buf.getvalue()


def _plots(store, results, curves, lead, imp, random_split):
    colors = {BASELINE: "#8C96A3", PROPOSED: "#C8473F"}
    label = {BASELINE: "Baseline (LogReg, submission features)",
             PROPOSED: "Proposed (RF, submission + early usage)"}

    # Fig A: classification metrics at the default 0.5 threshold
    fig, ax = plt.subplots(figsize=(8, 4.2))
    mets, names = ["precision", "recall", "f1", "roc_auc", "pr_auc"], [BASELINE, PROPOSED]
    x = np.arange(len(mets))
    for i, n in enumerate(names):
        r = results[(results.model == n) & (results.threshold_policy == "default 0.5")].iloc[0]
        vals = [r[m] for m in mets]
        bars = ax.bar(x + (i - 0.5) * 0.38, vals, 0.38, color=colors[n], label=label[n])
        ax.bar_label(bars, fmt="%.2f", fontsize=7, padding=2)
    ax.set_xticks(x, ["Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score on test set (threshold 0.5)")
    ax.set_title("Failure prediction quality: baseline vs. proposed")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    store.put_fig("results/fig_metrics_comparison.png", fig)

    # Fig B: net savings and healthy jobs killed vs threshold
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    for n, (grid, net, killed) in curves.items():
        ax1.plot(grid, net, marker="o", ms=3, color=colors[n], label=label[n])
        ax2.plot(grid, killed, marker="o", ms=3, color=colors[n], label=label[n])
    ax1.axhline(0, color="black", lw=0.8)
    ax1.set_xlabel("Threshold (stop job if P(fail) >= threshold)")
    ax1.set_ylabel("Net compute saved (normalized CPU-hours)")
    ax1.set_title("Net compute saved on test set")
    ax2.set_xlabel("Threshold")
    ax2.set_ylabel("Healthy jobs stopped by mistake")
    ax2.set_title("Cost of wrong decisions")
    ax1.legend(frameon=False, fontsize=8)
    store.put_fig("results/fig_net_savings_vs_threshold.png", fig)

    # Fig C: savings summary per policy
    fig, ax = plt.subplots(figsize=(8, 4))
    lbls = [f"{'Baseline' if r.model == BASELINE else 'Proposed'}\n{r.threshold_policy} ({r.threshold:.2f})"
            for r in results.itertuples()]
    bars = ax.bar(lbls, results["net_saved_ncu_h"], color=[colors[m] for m in results.model])
    ax.bar_label(bars, labels=[f"{v:.0f} NCU-h\n{k} killed" for v, k in
                               zip(results["net_saved_ncu_h"], results["healthy_jobs_killed"])],
                 fontsize=8, padding=2)
    ax.set_ylabel("Net compute saved (normalized CPU-hours)")
    ax.set_ylim(0, results["net_saved_ncu_h"].max() * 1.3)
    ax.set_title("Net compute saved by early termination (test set)")
    store.put_fig("results/fig_savings_by_policy.png", fig)

    # Fig D: recall by lead time
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(lead["time_before_failure"].astype(str), lead["recall"].fillna(0), color=colors[PROPOSED])
    for i, (r, n) in enumerate(zip(lead["recall"].fillna(0), lead["n_failed_jobs"])):
        ax.text(i, r + 0.02, f"n={n}", ha="center", fontsize=8)
    ax.set_ylim(0, 1.1)
    ax.set_xlabel("Time between prediction and actual failure")
    ax.set_ylabel("Recall (failed jobs caught)")
    ax.set_title("How early the proposed model catches failures (cost-aware threshold)")
    store.put_fig("results/fig_recall_by_lead_time.png", fig)

    # Fig E: feature importance
    fig, ax = plt.subplots(figsize=(7, 5))
    top = imp.head(15)[::-1]
    ax.barh(top.index, top.values, color="#5B8DB8")
    ax.set_xlabel("Importance (Random Forest, mean decrease in impurity)")
    ax.set_title("Top 15 features of the proposed model")
    store.put_fig("results/fig_feature_importance.png", fig)


if __name__ == "__main__":
    main()
