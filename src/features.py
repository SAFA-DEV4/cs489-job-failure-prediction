"""Feature engineering for early job-failure prediction on the Google 2019 cluster sample.

Each row of borg_traces_data.csv is one instance (task) event joined with one
5-minute resource-usage window of that instance. We keep FAIL / FINISH events
whose usage window ends BEFORE the terminal event, so the prediction is made
while the instance is still running (the "early" decision point = end of the
observed usage window).
"""
import re

import numpy as np
import pandas as pd

NS_PER_SEC = 1_000_000  # trace timestamps are in microseconds
TERMINAL = {"FAIL": 1, "FINISH": 0}

# Columns that reveal the outcome or are only known after the job ends -> never used.
LEAKY = ["time", "event", "failed", "instance_events_type", "collections_events_type"]

STATIC_FEATURES = [
    "scheduling_class", "collection_type", "priority", "vertical_scaling", "scheduler",
    "cluster", "req_cpus", "req_mem", "n_constraints", "n_start_after", "has_alloc_set",
    "user_rows_train", "user_fail_rate_train",
]

USAGE_FEATURES = [
    "avg_cpus", "avg_mem", "max_cpus", "max_mem", "sample_cpus", "assigned_memory",
    "page_cache_memory", "cycles_per_instruction", "memory_accesses_per_instruction",
    "sample_rate", "window_sec", "cpu_util_ratio", "mem_util_ratio", "cpu_peak_ratio",
    "cpu_p10", "cpu_p50", "cpu_p90", "cpu_max", "cpu_tail_p99", "cpu_dist_std",
]

_num = r"([-+0-9.eE]+|None|nan)"


def _dict_field(series: pd.Series, key: str) -> pd.Series:
    out = series.astype(str).str.extract(rf"'{key}':\s*{_num}")[0]
    return pd.to_numeric(out.replace({"None": np.nan}), errors="coerce")


def _parse_array(text) -> np.ndarray:
    if not isinstance(text, str):
        return np.array([])
    vals = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", text)
    return np.array(vals, dtype=float)


def _count_items(series: pd.Series) -> pd.Series:
    s = series.fillna("[]").astype(str)
    return s.apply(lambda x: 0 if x.strip() in ("[]", "") else x.count("{") or x.count(",") + 1)


def load_and_clean(df: pd.DataFrame) -> pd.DataFrame:
    """Filter to terminal events observed after an early usage window and parse raw fields."""
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")].copy()
    df = df[df["event"].isin(TERMINAL) & (df["time"] < 2**62)]
    df = df[df["time"] > df["end_time"]]  # instance still running at the decision point
    df = df.drop_duplicates()

    df["label"] = df["event"].map(TERMINAL).astype(int)
    df["decision_sec"] = df["end_time"] / NS_PER_SEC
    df["remaining_hours"] = (df["time"] - df["end_time"]) / NS_PER_SEC / 3600.0
    df["elapsed_to_end_hours"] = (df["time"] - df["start_time"]) / NS_PER_SEC / 3600.0
    df["day"] = (df["start_time"] / NS_PER_SEC / 86400.0).astype(int)

    df["req_cpus"] = _dict_field(df["resource_request"], "cpus")
    df["req_mem"] = _dict_field(df["resource_request"], "memory")
    df["avg_cpus"] = _dict_field(df["average_usage"], "cpus")
    df["avg_mem"] = _dict_field(df["average_usage"], "memory")
    df["max_cpus"] = _dict_field(df["maximum_usage"], "cpus")
    df["max_mem"] = _dict_field(df["maximum_usage"], "memory")
    df["sample_cpus"] = _dict_field(df["random_sample_usage"], "cpus")
    df["n_constraints"] = _count_items(df["constraint"])
    df["n_start_after"] = _count_items(df["start_after_collection_ids"])
    df["has_alloc_set"] = (df["alloc_collection_id"] != 0).astype(int)
    df["window_sec"] = (df["end_time"] - df["start_time"]) / NS_PER_SEC

    eps = 1e-6
    df["cpu_util_ratio"] = df["avg_cpus"] / (df["req_cpus"] + eps)
    df["mem_util_ratio"] = df["avg_mem"] / (df["req_mem"] + eps)
    df["cpu_peak_ratio"] = df["max_cpus"] / (df["avg_cpus"] + eps)

    dist = df["cpu_usage_distribution"].apply(_parse_array)
    tail = df["tail_cpu_usage_distribution"].apply(_parse_array)
    df["cpu_p10"] = dist.apply(lambda a: a[1] if a.size > 1 else np.nan)
    df["cpu_p50"] = dist.apply(lambda a: a[5] if a.size > 5 else np.nan)
    df["cpu_p90"] = dist.apply(lambda a: a[9] if a.size > 9 else np.nan)
    df["cpu_max"] = dist.apply(lambda a: a[-1] if a.size else np.nan)
    df["cpu_tail_p99"] = tail.apply(lambda a: a[-1] if a.size else np.nan)
    df["cpu_dist_std"] = dist.apply(lambda a: float(np.std(a)) if a.size else np.nan)

    for c in ["vertical_scaling", "scheduler"]:
        df[c] = df[c].fillna(-1)
    return df.reset_index(drop=True)


def add_user_history(train: pd.DataFrame, others: list, prior_weight: float = 20.0):
    """User statistics computed from the TRAINING period only (no look-ahead)."""
    global_rate = train["label"].mean()
    stats = train.groupby("user")["label"].agg(["sum", "count"])
    rate = (stats["sum"] + prior_weight * global_rate) / (stats["count"] + prior_weight)
    out = []
    for part in [train] + others:
        part = part.copy()
        part["user_rows_train"] = part["user"].map(stats["count"]).fillna(0)
        part["user_fail_rate_train"] = part["user"].map(rate).fillna(global_rate)
        out.append(part)
    return out, {"global_rate": float(global_rate), "rate": rate.to_dict(), "count": stats["count"].to_dict()}


def temporal_group_split(df: pd.DataFrame, train_end_day: int = 20, val_end_day: int = 25):
    """Assign each job (collection) to one split by the day it is first observed."""
    first_day = df.groupby("collection_id")["day"].transform("min")
    train = df[first_day < train_end_day]
    val = df[(first_day >= train_end_day) & (first_day < val_end_day)]
    test = df[first_day >= val_end_day]
    return train, val, test
