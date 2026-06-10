#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import copy
import gc
import json
import logging
import math
import os
import random
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from dateutil.relativedelta import relativedelta
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader, Dataset


# ============================================================
# Defaults
# ============================================================

TRAIN_DATASET_ID = 1
PRETEST_DATASET_ID = 2
TEST_DATASET_ID = 3

TRAIN_START = datetime(2024, 10, 1)
VALIDATION_START = datetime(2025, 1, 1)
TRAIN_END_EXCLUSIVE = datetime(2025, 6, 1)

DEFAULT_HISTORY_WINDOWS_STR = "3,10,30,100,300"
DEFAULT_LAST_N = 384
DEFAULT_MAX_PRED_SEQ_LEN = 256
DEFAULT_MAX_EPOCHS = 20
DEFAULT_PATIENCE = 4
DEFAULT_LR = 3e-4
DEFAULT_WEIGHT_DECAY = 1e-4
DEFAULT_DROPOUT = 0.15
DEFAULT_HIDDEN_DIM = 192
DEFAULT_EVENT_DIM = 48
DEFAULT_SLIDING_TRAIN_MONTHS = 3
DEFAULT_BATCH_SIZE_CPU = 16
DEFAULT_BATCH_SIZE_GPU = 192
DEFAULT_GRAD_CLIP = 1.0
DEFAULT_TRAIN_AP_EVERY_N_EPOCHS = 1
DEFAULT_TARGET1_SAMPLE_FRAC = 0.05
DEFAULT_ONE_HOT_MAX_CARDINALITY = 32
DEFAULT_TEACHER_DISTILL_WEIGHT = 0.15
DEFAULT_RANK_LOSS_WEIGHT = 0.05
DEFAULT_RECENT_BLEND_WEIGHT = 0.25
DEFAULT_TEACHER_BLEND_WEIGHT = 0.15
DEFAULT_PSEUDO_RED_MIN = 0.995
DEFAULT_PSEUDO_YELLOW_MAX = 0.08
DEFAULT_PSEUDO_GREEN_MAX = 0.005
DEFAULT_PSEUDO_MAX_RED = 15000
DEFAULT_PSEUDO_MAX_YELLOW = 25000
DEFAULT_PSEUDO_MAX_GREEN = 120000
DEFAULT_PSEUDO_WEIGHT_RED = 0.80
DEFAULT_PSEUDO_WEIGHT_YELLOW = 0.60
DEFAULT_PSEUDO_WEIGHT_GREEN = 0.35
DEFAULT_RECENT_BORDER = "2025-02-01 00:00:00"
DEFAULT_CUSTOMER_BUCKETS = 16
DEFAULT_CV_PRETRAIN_TAIL_EVENTS = 0
DEFAULT_INFER_HISTORY_TAIL_EVENTS = 128
DEFAULT_FINAL_PRETRAIN_TAIL_EVENTS = 128

BASE_CAT_COLS = [
    "event_desc",
    "event_type_nm",
    "channel_indicator_type",
    "channel_indicator_sub_type",
    "mcc_code",
    "pos_cd",
    "currency_iso_cd",
    "browser_language",
    "timezone",
    "operating_system_type",
    "developer_tools",
    "phone_voip_call_state",
    "web_rdp_connection",
    "compromised",
    "accept_lang_primary",
    "device_fp",
    "pair_event_type_subtype",
    "pair_event_desc_mcc",
    "pair_timezone_os",
    "pair_mcc_pos",
    "transition_desc_prev_to_curr",
    "transition_mcc_prev_to_curr",
    "transition_subtype_prev_to_curr",
    "transition_device_prev_to_curr",
    "transition_type_subtype_prev_to_curr",
]

BASE_NUM_COLS = [
    "amount_log",
    "amount_missing",
    "battery_value",
    "battery_available",
    "battery_neg",
    "device_version_norm",
    "device_parts_norm",
    "screen1_norm",
    "screen2_norm",
    "screen_ratio_norm",
    "screen_area_log_norm",
    "session_present",
    "delta_time_log",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "is_weekend",
    "accept_lang_missing",
    "browser_language_known",
    "operating_system_type_known",
    "developer_tools_known",
    "phone_voip_call_state_known",
    "web_rdp_connection_known",
    "compromised_known",
    "device_version_known",
    "screen_known",
    "accept_lang_primary_known",
    "telemetry_available_any",
    "customer_txn_count_log",
    "customer_amt_mean_log",
    "customer_amt_std_log",
    "customer_amt_z_clip",
    "customer_hour_match_rate",
    "customer_weekend_rate",
    "seen_desc_before",
    "seen_mcc_before",
    "seen_timezone_before",
    "seen_device_before",
    "time_since_same_desc_log",
    "time_since_same_mcc_log",
    "time_since_same_device_log",
    "time_since_same_timezone_log",
    "customer_recent_cnt_1d_log",
    "customer_recent_cnt_7d_log",
    "customer_recent_cnt_30d_log",
    "transition_changed_desc",
    "transition_changed_mcc",
    "transition_changed_subtype",
    "transition_changed_device",
    "transition_changed_timezone",
    "lh_prev_yellow_count_log",
    "lh_prev_red_count_log",
    "lh_since_last_yellow_log",
    "lh_since_last_red_log",
    "lh_prev_suspicious_count_log",
    "lh_since_last_suspicious_log",
    "prior_event_desc_red",
    "prior_event_desc_susp",
    "prior_event_type_red",
    "prior_event_type_susp",
    "prior_mcc_red",
    "prior_mcc_susp",
    "prior_channel_subtype_red",
    "prior_pair_desc_mcc_red",
    "prior_device_fp_red",
]

LABEL_HISTORY_KEY_DTYPE = np.dtype([("ts", np.int64), ("pos", np.int64)])


# ============================================================
# Dataclasses
# ============================================================

@dataclass
class ModelConfig:
    history_windows: List[int]
    all_num_cols: List[str]
    hidden_dim: int
    event_dim: int
    dropout: float
    multitask_inference_blend: float
    one_hot_max_cardinality: int


@dataclass
class EncodedSequenceStore:
    event_id: np.ndarray
    customer_id: np.ndarray
    event_dttm: np.ndarray
    dataset_id: np.ndarray
    target_raw: np.ndarray
    teacher_score: np.ndarray
    sample_weight_mult: np.ndarray
    session_id_value: np.ndarray
    telemetry_hist_available: np.ndarray
    active_cat_cols: List[str]
    active_num_cols: List[str]
    cat_matrix: np.ndarray
    num_matrix: np.ndarray


# ============================================================
# CLI / utils
# ============================================================

def parse_int_list(arg: str) -> List[int]:
    vals = sorted(set(int(x.strip()) for x in arg.split(",") if x.strip()))
    if not vals or any(v <= 0 for v in vals):
        raise ValueError("history windows must be positive integers")
    return vals


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Self-contained Guardian NN pipeline from raw parquet data.")
    p.add_argument("--data-dir", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--cv-mode", choices=["expanding", "sliding"], default="sliding")
    p.add_argument("--train-final-model", action="store_true")
    p.add_argument("--random-state", type=int, default=42)
    p.add_argument("--threads", type=int, default=max(1, os.cpu_count() or 1))
    p.add_argument("--gpu", action="store_true")
    p.add_argument("--history-windows", type=str, default=DEFAULT_HISTORY_WINDOWS_STR)
    p.add_argument("--last-n", type=int, default=DEFAULT_LAST_N)
    p.add_argument("--max-pred-seq-len", type=int, default=DEFAULT_MAX_PRED_SEQ_LEN)
    p.add_argument("--max-epochs", type=int, default=DEFAULT_MAX_EPOCHS)
    p.add_argument("--patience", type=int, default=DEFAULT_PATIENCE)
    p.add_argument("--lr", type=float, default=DEFAULT_LR)
    p.add_argument("--weight-decay", type=float, default=DEFAULT_WEIGHT_DECAY)
    p.add_argument("--dropout", type=float, default=DEFAULT_DROPOUT)
    p.add_argument("--hidden-dim", type=int, default=DEFAULT_HIDDEN_DIM)
    p.add_argument("--event-dim", type=int, default=DEFAULT_EVENT_DIM)
    p.add_argument("--sliding-train-months", type=int, default=DEFAULT_SLIDING_TRAIN_MONTHS)
    p.add_argument("--batch-size-cpu", type=int, default=DEFAULT_BATCH_SIZE_CPU)
    p.add_argument("--batch-size-gpu", type=int, default=DEFAULT_BATCH_SIZE_GPU)
    p.add_argument("--grad-clip", type=float, default=DEFAULT_GRAD_CLIP)
    p.add_argument("--train-ap-every-n-epochs", type=int, default=DEFAULT_TRAIN_AP_EVERY_N_EPOCHS)
    p.add_argument("--multitask-inference-blend", type=float, default=0.0)
    p.add_argument("--one-hot-max-cardinality", type=int, default=DEFAULT_ONE_HOT_MAX_CARDINALITY)
    p.add_argument("--target1-sample-frac", type=float, default=DEFAULT_TARGET1_SAMPLE_FRAC)
    p.add_argument("--num-matrix-dtype", choices=["float16", "float32"], default="float16")
    p.add_argument("--use-teacher-distill", action="store_true")
    p.add_argument("--teacher-preds", default=None)
    p.add_argument("--teacher-distill-weight", type=float, default=DEFAULT_TEACHER_DISTILL_WEIGHT)
    p.add_argument("--rank-loss-weight", type=float, default=DEFAULT_RANK_LOSS_WEIGHT)
    p.add_argument("--use-pseudolabeling", action="store_true")
    p.add_argument("--pseudo-max-red", type=int, default=DEFAULT_PSEUDO_MAX_RED)
    p.add_argument("--pseudo-max-yellow", type=int, default=DEFAULT_PSEUDO_MAX_YELLOW)
    p.add_argument("--pseudo-max-green", type=int, default=DEFAULT_PSEUDO_MAX_GREEN)
    p.add_argument("--pseudo-red-min", type=float, default=DEFAULT_PSEUDO_RED_MIN)
    p.add_argument("--pseudo-yellow-max", type=float, default=DEFAULT_PSEUDO_YELLOW_MAX)
    p.add_argument("--pseudo-green-max", type=float, default=DEFAULT_PSEUDO_GREEN_MAX)
    p.add_argument("--pseudo-weight-red", type=float, default=DEFAULT_PSEUDO_WEIGHT_RED)
    p.add_argument("--pseudo-weight-yellow", type=float, default=DEFAULT_PSEUDO_WEIGHT_YELLOW)
    p.add_argument("--pseudo-weight-green", type=float, default=DEFAULT_PSEUDO_WEIGHT_GREEN)
    p.add_argument("--use-recent-model", action="store_true")
    p.add_argument("--recent-border", type=str, default=DEFAULT_RECENT_BORDER)
    p.add_argument("--recent-blend-weight", type=float, default=DEFAULT_RECENT_BLEND_WEIGHT)
    p.add_argument("--teacher-blend-weight", type=float, default=DEFAULT_TEACHER_BLEND_WEIGHT)
    p.add_argument("--customer-buckets", type=int, default=DEFAULT_CUSTOMER_BUCKETS)
    p.add_argument("--cv-pretrain-tail-events", type=int, default=DEFAULT_CV_PRETRAIN_TAIL_EVENTS)
    p.add_argument("--infer-history-tail-events", type=int, default=DEFAULT_INFER_HISTORY_TAIL_EVENTS)
    p.add_argument("--final-pretrain-tail-events", type=int, default=DEFAULT_FINAL_PRETRAIN_TAIL_EVENTS)
    args = p.parse_args()
    args.history_windows = parse_int_list(args.history_windows)
    if args.last_n < max(args.history_windows):
        raise ValueError("--last-n must be >= max(history_windows)")
    if args.use_teacher_distill and not args.teacher_preds:
        raise ValueError("--teacher-preds is required with --use-teacher-distill")
    return args


def resolve_output_dir(pattern: str) -> Path:
    now = datetime.now()
    path = Path(pattern.format(date=now.strftime("%Y-%m-%d"), time=now.strftime("%H-%M-%S")))
    path.mkdir(parents=True, exist_ok=True)
    return path


def setup_logging(output_dir: Path) -> logging.Logger:
    logger = logging.getLogger("guardian_nn_full_pipeline_v2")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(output_dir / "debug.log", mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def save_json(path: Path, data: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=str)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def dt64(x: datetime) -> np.datetime64:
    return np.datetime64(x)


def safe_average_precision(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if len(y_true) == 0 or int(np.sum(y_true)) == 0:
        return float("nan")
    return float(average_precision_score(y_true, y_score))


def embedding_dim(cardinality_with_padding: int) -> int:
    return int(min(64, max(4, round(1.6 * (cardinality_with_padding ** 0.35)))))


def mean_ignore_none(values: List[Optional[float]]) -> Optional[float]:
    vals = [float(v) for v in values if v is not None and not np.isnan(v)]
    return None if not vals else float(np.mean(vals))


# ============================================================
# Teacher scores
# ============================================================

def load_teacher_scores(path: str, logger: logging.Logger) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(path)
    if p.suffix.lower() == ".parquet":
        df = pl.read_parquet(p).to_pandas()
    else:
        df = pd.read_csv(p)
    if "event_id" not in df.columns:
        raise ValueError("teacher predictions must contain event_id")
    score_col = None
    for c in ["predict", "pred_blend", "predict_final", "pred_main", "pred_recent", "pred_prod"]:
        if c in df.columns:
            score_col = c
            break
    if score_col is None:
        raise ValueError("teacher predictions must contain event_id and one of: predict,pred_blend,predict_final,pred_main,pred_recent,pred_prod")
    out = df[["event_id", score_col]].copy()
    out.columns = ["event_id", "teacher_score"]
    out = out.drop_duplicates("event_id", keep="last")
    logger.info("Loaded teacher predictions: %d rows using column=%s", len(out), score_col)
    return out


# ============================================================
# Raw loading / conversion
# ============================================================

def _convert_events_lazy(lf: pl.LazyFrame, dataset_id: int, labels_lf: Optional[pl.LazyFrame] = None) -> pl.LazyFrame:
    lf = lf.with_columns([
        pl.col("event_dttm").str.strptime(pl.Datetime, format="%Y-%m-%d %H:%M:%S", strict=False).dt.cast_time_unit("ns"),
        pl.col("event_type_nm").cast(pl.UInt16),
        pl.col("event_desc").cast(pl.UInt16),
        pl.col("channel_indicator_type").cast(pl.UInt16),
        pl.col("channel_indicator_sub_type").cast(pl.UInt16),
        (pl.col("currency_iso_cd").cast(pl.Float64).fill_null(-1.0) + 1).cast(pl.UInt16),
        (pl.col("mcc_code").cast(pl.Utf8).fill_null("-1").cast(pl.Int64) + 1).cast(pl.UInt16),
        (pl.col("pos_cd").cast(pl.Float64).fill_null(-1.0) + 1).cast(pl.UInt16),
        (pl.col("timezone").cast(pl.Float64).fill_null(-1.0) + 1).cast(pl.UInt32),
        (pl.col("operating_system_type").cast(pl.Float64).fill_null(-1.0) + 1).cast(pl.UInt16),
        (pl.col("developer_tools").cast(pl.Utf8).fill_null("-1").cast(pl.Int64) + 1).cast(pl.UInt16),
        (pl.col("phone_voip_call_state").cast(pl.Float64).fill_null(-1.0) + 1).cast(pl.UInt16),
        (pl.col("web_rdp_connection").cast(pl.Float64).fill_null(-1.0) + 1).cast(pl.UInt16),
        (pl.col("compromised").cast(pl.Utf8).fill_null("-1").cast(pl.Int64) + 1).cast(pl.UInt16),
        pl.lit(dataset_id).cast(pl.UInt8).alias("dataset"),
    ])

    battery = pl.col("battery").cast(pl.Utf8)
    browser = pl.col("browser_language").cast(pl.Utf8)
    accept = pl.col("accept_language").cast(pl.Utf8)
    dsv = pl.col("device_system_version").cast(pl.Utf8)
    screen = pl.col("screen_size").cast(pl.Utf8)

    lf = lf.with_columns([
        pl.when(browser.is_null()).then(0)
          .when(browser == "not available").then(1)
          .otherwise(browser.str.to_lowercase().str.split(",").list.get(0, null_on_oob=True).fill_null("").str.split(";").list.get(0, null_on_oob=True).fill_null("").str.split("-").list.get(0, null_on_oob=True).fill_null("").hash().cast(pl.UInt64) % pl.lit(65535, dtype=pl.UInt64) + 2)
          .cast(pl.UInt32).alias("browser_language"),
        pl.when(accept.is_null()).then(0)
          .otherwise(accept.str.to_lowercase().str.split(",").list.get(0, null_on_oob=True).fill_null("").str.split(";").list.get(0, null_on_oob=True).fill_null("").str.split("-").list.get(0, null_on_oob=True).fill_null("").hash().cast(pl.UInt64) % pl.lit(65535, dtype=pl.UInt64) + 1)
          .cast(pl.UInt32).alias("accept_lang_primary"),
        pl.when(battery.is_null()).then(None)
          .when(battery == "NaN%").then(-2.0)
          .when(battery == "not available").then(-1.0)
          .otherwise(
              pl.when(battery.str.ends_with("%"))
                .then(battery.str.replace("%", "").cast(pl.Float32, strict=False))
                .otherwise(None)
          ).cast(pl.Float32).alias("battery_value_raw"),
        pl.when(dsv.is_null()).then(0)
          .otherwise(
              dsv.str.split(".").list.get(0, null_on_oob=True).cast(pl.Int64, strict=False).fill_null(0) * 10000 +
              dsv.str.split(".").list.get(1, null_on_oob=True).cast(pl.Int64, strict=False).fill_null(0) * 100 +
              dsv.str.split(".").list.get(2, null_on_oob=True).cast(pl.Int64, strict=False).fill_null(0)
          ).cast(pl.UInt32).alias("device_system_version"),
        pl.when(dsv.is_null()).then(0).otherwise(dsv.str.count_matches(r"\.") + 1).cast(pl.UInt8).alias("device_system_version_parts"),
        pl.when(screen.is_null()).then(0).otherwise(screen.str.split("x").list.get(0, null_on_oob=True).cast(pl.Int64, strict=False).fill_null(0)).cast(pl.UInt16).alias("screen_size_1"),
        pl.when(screen.is_null()).then(0).otherwise(screen.str.split("x").list.get(1, null_on_oob=True).cast(pl.Int64, strict=False).fill_null(0)).cast(pl.UInt16).alias("screen_size_2"),
    ])

    if labels_lf is None:
        lf = lf.with_columns(pl.lit(0).cast(pl.UInt8).alias("target_raw"))
    else:
        labels = labels_lf.select([pl.col("event_id").cast(pl.Int64), pl.col("target").cast(pl.Int8)])
        lf = (
            lf.join(labels, on="event_id", how="left")
              .with_columns(
                  pl.when(pl.col("target").is_null()).then(1)
                    .when(pl.col("target") == 0).then(2)
                    .when(pl.col("target") == 1).then(3)
                    .otherwise(1)
                    .cast(pl.UInt8)
                    .alias("target_raw")
              )
              .drop("target")
        )
    return lf


def build_scan_for_dataset(data_dir: Path, dataset_ids: List[int]) -> pl.LazyFrame:
    labels_lf = pl.scan_parquet(data_dir / "train_labels.parquet")
    parts = []
    if 0 in dataset_ids:
        for i in [1, 2, 3]:
            lf = pl.scan_parquet(data_dir / f"pretrain_part_{i}.parquet")
            parts.append(_convert_events_lazy(lf, 0, None))
    if 1 in dataset_ids:
        for i in [1, 2, 3]:
            lf = pl.scan_parquet(data_dir / f"train_part_{i}.parquet")
            parts.append(_convert_events_lazy(lf, 1, labels_lf))
    if 2 in dataset_ids:
        parts.append(_convert_events_lazy(pl.scan_parquet(data_dir / "pretest.parquet"), 2, None))
    if 3 in dataset_ids:
        parts.append(_convert_events_lazy(pl.scan_parquet(data_dir / "test.parquet"), 3, None))
    if not parts:
        raise ValueError("no dataset ids specified")
    return pl.concat(parts, how="vertical_relaxed")


def _dataset_in_expr(dataset_ids: List[int]) -> pl.Expr:
    if not dataset_ids:
        return pl.lit(False)
    return pl.col("dataset").is_in([int(x) for x in dataset_ids])


def build_stage_lazyframe(
    data_dir: Path,
    raw_cols: List[str],
    dataset_filter: List[int],
    history_tail_dataset_ids: Optional[List[int]] = None,
    history_tail_before_dt: Optional[datetime] = None,
    history_tail_events: int = 0,
    direct_after_dt: Optional[datetime] = None,
    direct_before_dt: Optional[datetime] = None,
) -> pl.LazyFrame:
    all_ids = sorted(set(list(dataset_filter) + list(history_tail_dataset_ids or [])))
    base = build_scan_for_dataset(data_dir, all_ids).select(raw_cols)

    parts: List[pl.LazyFrame] = []
    if history_tail_dataset_ids and history_tail_events > 0:
        hist = base.filter(_dataset_in_expr(history_tail_dataset_ids))
        if history_tail_before_dt is not None:
            hist = hist.filter(pl.col("event_dttm") < pl.lit(history_tail_before_dt))
        hist = hist.group_by("customer_id", maintain_order=True).tail(int(history_tail_events))
        parts.append(hist)

    if dataset_filter:
        direct = base.filter(_dataset_in_expr(dataset_filter))
        if direct_after_dt is not None:
            direct = direct.filter(pl.col("event_dttm") >= pl.lit(direct_after_dt))
        if direct_before_dt is not None:
            direct = direct.filter(pl.col("event_dttm") < pl.lit(direct_before_dt))
        parts.append(direct)

    if not parts:
        raise ValueError("build_stage_lazyframe produced no parts")

    lf = parts[0] if len(parts) == 1 else pl.concat(parts, how="vertical_relaxed")
    return lf.sort(["customer_id", "event_dttm", "dataset", "event_id"])


# ============================================================
# Feature engineering
# ============================================================

def _hash_pair(a: np.ndarray, b: np.ndarray, mod: int = 1_000_003) -> np.ndarray:
    return ((a.astype(np.int64) * 1000003 + b.astype(np.int64)) % mod + 1).astype(np.int32)


def _time_log_from_delta_ns(delta_ns: np.ndarray) -> np.ndarray:
    delta_sec = np.clip(delta_ns.astype(np.float64) / 1e9, 0.0, 365.0 * 24.0 * 3600.0)
    return np.log1p(delta_sec).astype(np.float32)


def add_causal_customer_features(df: pd.DataFrame, logger: logging.Logger) -> pd.DataFrame:
    logger.info("Engineering causal customer features on %d rows ...", len(df))
    n = len(df)
    ts_ns = df["event_dttm"].values.astype("datetime64[ns]").astype(np.int64)

    arr_count_log = np.zeros(n, dtype=np.float32)
    arr_amt_mean_log = np.zeros(n, dtype=np.float32)
    arr_amt_std_log = np.zeros(n, dtype=np.float32)
    arr_amt_z = np.zeros(n, dtype=np.float32)
    arr_hour_match = np.zeros(n, dtype=np.float32)
    arr_weekend_rate = np.zeros(n, dtype=np.float32)
    seen_desc = np.zeros(n, dtype=np.float32)
    seen_mcc = np.zeros(n, dtype=np.float32)
    seen_timezone = np.zeros(n, dtype=np.float32)
    seen_device = np.zeros(n, dtype=np.float32)
    since_desc = np.full(n, np.log1p(365.0 * 24.0 * 3600.0), dtype=np.float32)
    since_mcc = np.full(n, np.log1p(365.0 * 24.0 * 3600.0), dtype=np.float32)
    since_device = np.full(n, np.log1p(365.0 * 24.0 * 3600.0), dtype=np.float32)
    since_timezone = np.full(n, np.log1p(365.0 * 24.0 * 3600.0), dtype=np.float32)
    cnt_1d = np.zeros(n, dtype=np.float32)
    cnt_7d = np.zeros(n, dtype=np.float32)
    cnt_30d = np.zeros(n, dtype=np.float32)
    changed_desc = np.zeros(n, dtype=np.float32)
    changed_mcc = np.zeros(n, dtype=np.float32)
    changed_subtype = np.zeros(n, dtype=np.float32)
    changed_device = np.zeros(n, dtype=np.float32)
    changed_timezone = np.zeros(n, dtype=np.float32)

    customer = df["customer_id"].to_numpy()
    amount_log = df["amount_log"].to_numpy()
    event_hour = df["event_hour"].to_numpy()
    is_weekend = df["is_weekend"].to_numpy()
    event_desc = df["event_desc"].to_numpy()
    mcc = df["mcc_code"].to_numpy()
    timezone = df["timezone"].to_numpy()
    device_fp = df["device_fp"].to_numpy()
    subtype = df["channel_indicator_sub_type"].to_numpy()

    boundaries = np.concatenate([[0], np.flatnonzero(customer[1:] != customer[:-1]) + 1, [n]])
    for bi, (s, e) in enumerate(zip(boundaries[:-1], boundaries[1:])):
        if bi > 0 and bi % 5000 == 0:
            logger.info("Customer feature progress: %d / %d", bi, len(boundaries) - 1)
        last_desc: Dict[int, int] = {}
        last_mcc: Dict[int, int] = {}
        last_tz: Dict[int, int] = {}
        last_dev: Dict[int, int] = {}
        hour_counts: Dict[int, int] = {}
        q1: List[int] = []
        q7: List[int] = []
        q30: List[int] = []
        sum_amt = 0.0
        sumsq_amt = 0.0
        wk_sum = 0.0
        prev_desc = None
        prev_mcc = None
        prev_sub = None
        prev_dev = None
        prev_tz = None
        j1 = j7 = j30 = s
        for i in range(s, e):
            k = i - s
            if k > 0:
                cnt = float(k)
                mean = sum_amt / cnt
                var = max(0.0, sumsq_amt / cnt - mean * mean)
                std = math.sqrt(var)
                arr_count_log[i] = math.log1p(cnt)
                arr_amt_mean_log[i] = float(mean)
                arr_amt_std_log[i] = float(math.log1p(std))
                arr_amt_z[i] = float(np.clip((amount_log[i] - mean) / max(std, 1e-3), -10.0, 10.0))
                arr_hour_match[i] = float(hour_counts.get(int(event_hour[i]), 0) / cnt)
                arr_weekend_rate[i] = float(wk_sum / cnt)
            t = ts_ns[i]
            while j1 < i and ts_ns[j1] < t - 1 * 24 * 3600 * int(1e9):
                j1 += 1
            while j7 < i and ts_ns[j7] < t - 7 * 24 * 3600 * int(1e9):
                j7 += 1
            while j30 < i and ts_ns[j30] < t - 30 * 24 * 3600 * int(1e9):
                j30 += 1
            cnt_1d[i] = float(math.log1p(i - j1))
            cnt_7d[i] = float(math.log1p(i - j7))
            cnt_30d[i] = float(math.log1p(i - j30))
            ed = int(event_desc[i]); mc = int(mcc[i]); tz = int(timezone[i]); dv = int(device_fp[i])
            if ed in last_desc:
                seen_desc[i] = 1.0
                since_desc[i] = _time_log_from_delta_ns(np.array([t - ts_ns[last_desc[ed]]], dtype=np.int64))[0]
            if mc in last_mcc:
                seen_mcc[i] = 1.0
                since_mcc[i] = _time_log_from_delta_ns(np.array([t - ts_ns[last_mcc[mc]]], dtype=np.int64))[0]
            if tz in last_tz:
                seen_timezone[i] = 1.0
                since_timezone[i] = _time_log_from_delta_ns(np.array([t - ts_ns[last_tz[tz]]], dtype=np.int64))[0]
            if dv in last_dev:
                seen_device[i] = 1.0
                since_device[i] = _time_log_from_delta_ns(np.array([t - ts_ns[last_dev[dv]]], dtype=np.int64))[0]
            if prev_desc is not None:
                changed_desc[i] = float(prev_desc != ed)
                changed_mcc[i] = float(prev_mcc != mc)
                changed_subtype[i] = float(prev_sub != int(subtype[i]))
                changed_device[i] = float(prev_dev != dv)
                changed_timezone[i] = float(prev_tz != tz)
            last_desc[ed] = i
            last_mcc[mc] = i
            last_tz[tz] = i
            last_dev[dv] = i
            hour_counts[int(event_hour[i])] = hour_counts.get(int(event_hour[i]), 0) + 1
            wk_sum += float(is_weekend[i])
            sum_amt += float(amount_log[i])
            sumsq_amt += float(amount_log[i] * amount_log[i])
            prev_desc = ed; prev_mcc = mc; prev_sub = int(subtype[i]); prev_dev = dv; prev_tz = tz

    df["customer_txn_count_log"] = arr_count_log
    df["customer_amt_mean_log"] = arr_amt_mean_log
    df["customer_amt_std_log"] = arr_amt_std_log
    df["customer_amt_z_clip"] = arr_amt_z
    df["customer_hour_match_rate"] = arr_hour_match
    df["customer_weekend_rate"] = arr_weekend_rate
    df["seen_desc_before"] = seen_desc
    df["seen_mcc_before"] = seen_mcc
    df["seen_timezone_before"] = seen_timezone
    df["seen_device_before"] = seen_device
    df["time_since_same_desc_log"] = since_desc
    df["time_since_same_mcc_log"] = since_mcc
    df["time_since_same_device_log"] = since_device
    df["time_since_same_timezone_log"] = since_timezone
    df["customer_recent_cnt_1d_log"] = cnt_1d
    df["customer_recent_cnt_7d_log"] = cnt_7d
    df["customer_recent_cnt_30d_log"] = cnt_30d
    df["transition_changed_desc"] = changed_desc
    df["transition_changed_mcc"] = changed_mcc
    df["transition_changed_subtype"] = changed_subtype
    df["transition_changed_device"] = changed_device
    df["transition_changed_timezone"] = changed_timezone
    return df


def add_label_history_features(df: pd.DataFrame, logger: logging.Logger) -> pd.DataFrame:
    logger.info("Engineering label-history features on %d rows ...", len(df))
    n = len(df)
    ts_ns = df["event_dttm"].values.astype("datetime64[ns]").astype(np.int64)
    customer = df["customer_id"].to_numpy()
    target_raw = df["target_raw"].to_numpy()
    out = {c: np.zeros(n, dtype=np.float32) for c in [
        "lh_prev_yellow_count_log", "lh_prev_red_count_log", "lh_since_last_yellow_log",
        "lh_since_last_red_log", "lh_prev_suspicious_count_log", "lh_since_last_suspicious_log"
    ]}
    default_log = np.log1p(365.0 * 24.0 * 3600.0)
    boundaries = np.concatenate([[0], np.flatnonzero(customer[1:] != customer[:-1]) + 1, [n]])
    for s, e in zip(boundaries[:-1], boundaries[1:]):
        yellow_count = 0
        red_count = 0
        susp_count = 0
        last_y = None
        last_r = None
        last_s = None
        for i in range(s, e):
            out["lh_prev_yellow_count_log"][i] = math.log1p(yellow_count)
            out["lh_prev_red_count_log"][i] = math.log1p(red_count)
            out["lh_prev_suspicious_count_log"][i] = math.log1p(susp_count)
            out["lh_since_last_yellow_log"][i] = default_log if last_y is None else _time_log_from_delta_ns(np.array([ts_ns[i] - last_y], dtype=np.int64))[0]
            out["lh_since_last_red_log"][i] = default_log if last_r is None else _time_log_from_delta_ns(np.array([ts_ns[i] - last_r], dtype=np.int64))[0]
            out["lh_since_last_suspicious_log"][i] = default_log if last_s is None else _time_log_from_delta_ns(np.array([ts_ns[i] - last_s], dtype=np.int64))[0]
            if target_raw[i] == 2:
                yellow_count += 1
                susp_count += 1
                last_y = ts_ns[i]
                last_s = ts_ns[i]
            elif target_raw[i] == 3:
                red_count += 1
                susp_count += 1
                last_r = ts_ns[i]
                last_s = ts_ns[i]
    for k, v in out.items():
        df[k] = v
    return df


def add_global_prior_features(df: pd.DataFrame, train_visible_mask: np.ndarray, logger: logging.Logger) -> pd.DataFrame:
    logger.info("Building global prior features on visible train rows=%d ...", int(train_visible_mask.sum()))
    fit = df.loc[train_visible_mask].copy()
    fit["y_red"] = (fit["target_raw"] == 3).astype(np.float32)
    fit["y_susp"] = fit["target_raw"].isin([2, 3]).astype(np.float32)

    def _map_prior(col: str, ycol: str, out_name: str, m: float = 50.0):
        global_mean = float(fit[ycol].mean()) if len(fit) else 0.0
        g = fit.groupby(col)[ycol].agg(["sum", "count"]).reset_index()
        g[out_name] = (g["sum"] + m * global_mean) / (g["count"] + m)
        mp = dict(zip(g[col].astype(np.int64).tolist(), g[out_name].astype(np.float32).tolist()))
        df[out_name] = df[col].astype(np.int64).map(mp).fillna(global_mean).astype(np.float32)

    _map_prior("event_desc", "y_red", "prior_event_desc_red")
    _map_prior("event_desc", "y_susp", "prior_event_desc_susp")
    _map_prior("event_type_nm", "y_red", "prior_event_type_red")
    _map_prior("event_type_nm", "y_susp", "prior_event_type_susp")
    _map_prior("mcc_code", "y_red", "prior_mcc_red")
    _map_prior("mcc_code", "y_susp", "prior_mcc_susp")
    _map_prior("channel_indicator_sub_type", "y_red", "prior_channel_subtype_red")
    _map_prior("pair_event_desc_mcc", "y_red", "prior_pair_desc_mcc_red")
    _map_prior("device_fp", "y_red", "prior_device_fp_red")
    return df


def preprocess_frame(df: pd.DataFrame, train_visible_mask: np.ndarray, teacher_df: Optional[pd.DataFrame], logger: logging.Logger) -> pd.DataFrame:
    df = df.sort_values(["customer_id", "event_dttm", "dataset", "event_id"]).reset_index(drop=True)
    if ((df["dataset"] == TEST_DATASET_ID) | (df["dataset"] == PRETEST_DATASET_ID)).any():
        test_pref = (df["dataset"] == TEST_DATASET_ID).astype(np.int8)
        df = (df.assign(__test_pref=test_pref)
                .sort_values(["customer_id", "event_id", "__test_pref", "event_dttm"], ascending=[True, True, False, True])
                .drop_duplicates(["customer_id", "event_id"], keep="first")
                .drop(columns="__test_pref")
                .sort_values(["customer_id", "event_dttm", "dataset", "event_id"]) 
                .reset_index(drop=True))

    df["operaton_amt"] = pd.to_numeric(df["operaton_amt"], errors="coerce")
    amt_clean = np.where(df["operaton_amt"].isna() | (df["operaton_amt"].values < 0), 0.0, df["operaton_amt"].fillna(0.0).values)
    df["amount_log"] = np.log1p(amt_clean).astype(np.float32)
    df["amount_missing"] = df["operaton_amt"].isna().astype(np.float32)

    battery = pd.to_numeric(df["battery_value_raw"], errors="coerce")
    df["battery_available"] = ((battery >= 0) & np.isfinite(battery)).astype(np.float32)
    df["battery_value"] = np.where(df["battery_available"].values > 0, np.clip(battery.values, 0, 100) / 100.0, 0.0).astype(np.float32)
    df["battery_neg"] = np.where(np.isfinite(battery.values) & (battery.values < 0), -battery.values, 0.0).astype(np.float32)

    df["device_version_norm"] = (pd.to_numeric(df["device_system_version"], errors="coerce").fillna(0).values / 100000.0).astype(np.float32)
    df["device_parts_norm"] = (pd.to_numeric(df["device_system_version_parts"], errors="coerce").fillna(0).values / 4.0).astype(np.float32)
    s1 = pd.to_numeric(df["screen_size_1"], errors="coerce").fillna(0).values.astype(np.float32)
    s2 = pd.to_numeric(df["screen_size_2"], errors="coerce").fillna(0).values.astype(np.float32)
    df["screen1_norm"] = s1 / 4000.0
    df["screen2_norm"] = s2 / 4000.0
    df["screen_ratio_norm"] = np.where((s1 > 0) & (s2 > 0), np.minimum(s1, s2) / np.maximum(s1, s2), 0.0).astype(np.float32)
    df["screen_area_log_norm"] = np.where((s1 > 0) & (s2 > 0), np.log1p(s1 * s2) / 20.0, 0.0).astype(np.float32)

    session = pd.to_numeric(df["session_id"], errors="coerce")
    df["session_present"] = session.notna().astype(np.float32)
    df["session_id_value"] = np.where(session.notna(), session.fillna(0).astype(np.int64).values + 1, 0).astype(np.int64)

    df["browser_language_known"] = (pd.to_numeric(df["browser_language"], errors="coerce").fillna(0).values > 0).astype(np.float32)
    df["operating_system_type_known"] = (pd.to_numeric(df["operating_system_type"], errors="coerce").fillna(0).values > 0).astype(np.float32)
    df["developer_tools_known"] = (pd.to_numeric(df["developer_tools"], errors="coerce").fillna(0).values > 0).astype(np.float32)
    df["phone_voip_call_state_known"] = (pd.to_numeric(df["phone_voip_call_state"], errors="coerce").fillna(0).values > 0).astype(np.float32)
    df["web_rdp_connection_known"] = (pd.to_numeric(df["web_rdp_connection"], errors="coerce").fillna(0).values > 0).astype(np.float32)
    df["compromised_known"] = (pd.to_numeric(df["compromised"], errors="coerce").fillna(0).values > 0).astype(np.float32)
    df["device_version_known"] = (pd.to_numeric(df["device_system_version"], errors="coerce").fillna(0).values > 0).astype(np.float32)
    df["screen_known"] = (((s1 > 0) | (s2 > 0))).astype(np.float32)
    df["accept_lang_missing"] = (pd.to_numeric(df["accept_lang_primary"], errors="coerce").fillna(0).values == 0).astype(np.float32)
    df["accept_lang_primary_known"] = (1.0 - df["accept_lang_missing"].values).astype(np.float32)
    df["telemetry_available_any"] = np.maximum.reduce([
        df["session_present"].values,
        df["browser_language_known"].values,
        df["operating_system_type_known"].values,
        df["developer_tools_known"].values,
        df["phone_voip_call_state_known"].values,
        df["web_rdp_connection_known"].values,
        df["compromised_known"].values,
        df["battery_available"].values,
        df["device_version_known"].values,
        df["screen_known"].values,
        df["accept_lang_primary_known"].values,
    ]).astype(np.float32)

    dt = pd.to_datetime(df["event_dttm"])
    df["event_hour"] = dt.dt.hour.astype(np.int16)
    dow = dt.dt.weekday.values.astype(np.float32)
    hour = dt.dt.hour.values.astype(np.float32)
    df["hour_sin"] = np.sin(hour * 2.0 * math.pi / 24.0).astype(np.float32)
    df["hour_cos"] = np.cos(hour * 2.0 * math.pi / 24.0).astype(np.float32)
    df["dow_sin"] = np.sin(dow * 2.0 * math.pi / 7.0).astype(np.float32)
    df["dow_cos"] = np.cos(dow * 2.0 * math.pi / 7.0).astype(np.float32)
    df["is_weekend"] = (dow >= 5.0).astype(np.float32)
    ts_ns = dt.values.astype("datetime64[ns]").astype(np.int64)
    df["delta_time_log"] = np.log1p(30.0 * 24 * 3600).astype(np.float32)
    grp_change = df["customer_id"].ne(df["customer_id"].shift(1))
    delta_ns = ts_ns - np.concatenate([[ts_ns[0]], ts_ns[:-1]])
    valid = (~grp_change.values) & (delta_ns >= 0)
    df.loc[valid, "delta_time_log"] = _time_log_from_delta_ns(delta_ns[valid])

    # pair / transition categorical hashes
    evt = pd.to_numeric(df["event_type_nm"], errors="coerce").fillna(0).astype(np.int64).values
    desc = pd.to_numeric(df["event_desc"], errors="coerce").fillna(0).astype(np.int64).values
    sub = pd.to_numeric(df["channel_indicator_sub_type"], errors="coerce").fillna(0).astype(np.int64).values
    mcc = pd.to_numeric(df["mcc_code"], errors="coerce").fillna(0).astype(np.int64).values
    tz = pd.to_numeric(df["timezone"], errors="coerce").fillna(0).astype(np.int64).values
    os_type = pd.to_numeric(df["operating_system_type"], errors="coerce").fillna(0).astype(np.int64).values
    pos = pd.to_numeric(df["pos_cd"], errors="coerce").fillna(0).astype(np.int64).values
    devtools = pd.to_numeric(df["developer_tools"], errors="coerce").fillna(0).astype(np.int64).values
    comp = pd.to_numeric(df["compromised"], errors="coerce").fillna(0).astype(np.int64).values
    br = pd.to_numeric(df["browser_language"], errors="coerce").fillna(0).astype(np.int64).values
    acc = pd.to_numeric(df["accept_lang_primary"], errors="coerce").fillna(0).astype(np.int64).values
    scr1 = pd.to_numeric(df["screen_size_1"], errors="coerce").fillna(0).astype(np.int64).values
    scr2 = pd.to_numeric(df["screen_size_2"], errors="coerce").fillna(0).astype(np.int64).values
    dsv = pd.to_numeric(df["device_system_version"], errors="coerce").fillna(0).astype(np.int64).values

    df["device_fp"] = (
        (os_type * 1315423911 + dsv * 2654435761 + scr1 * 97531 + scr2 * 314159 + tz * 911 + br * 131 + acc * 17 + devtools * 7 + comp) % 1000003 + 1
    ).astype(np.int32)
    device_fp = df["device_fp"].values.astype(np.int64)
    df["pair_event_type_subtype"] = _hash_pair(evt, sub)
    df["pair_event_desc_mcc"] = _hash_pair(desc, mcc)
    df["pair_timezone_os"] = _hash_pair(tz, os_type)
    df["pair_mcc_pos"] = _hash_pair(mcc, pos)

    prev_desc = np.concatenate([[0], desc[:-1]])
    prev_mcc = np.concatenate([[0], mcc[:-1]])
    prev_sub = np.concatenate([[0], sub[:-1]])
    prev_dev = np.concatenate([[0], device_fp[:-1]])
    prev_type_sub = np.concatenate([[0], df["pair_event_type_subtype"].values[:-1]])
    same_customer = (~grp_change.values)
    prev_desc = np.where(same_customer, prev_desc, 0)
    prev_mcc = np.where(same_customer, prev_mcc, 0)
    prev_sub = np.where(same_customer, prev_sub, 0)
    prev_dev = np.where(same_customer, prev_dev, 0)
    prev_type_sub = np.where(same_customer, prev_type_sub, 0)
    df["transition_desc_prev_to_curr"] = _hash_pair(prev_desc, desc)
    df["transition_mcc_prev_to_curr"] = _hash_pair(prev_mcc, mcc)
    df["transition_subtype_prev_to_curr"] = _hash_pair(prev_sub, sub)
    df["transition_device_prev_to_curr"] = _hash_pair(prev_dev, device_fp)
    df["transition_type_subtype_prev_to_curr"] = _hash_pair(prev_type_sub, df["pair_event_type_subtype"].values.astype(np.int64))

    df = add_causal_customer_features(df, logger)
    df = add_label_history_features(df, logger)
    df = add_global_prior_features(df, train_visible_mask=train_visible_mask, logger=logger)

    if teacher_df is not None:
        df = df.merge(teacher_df, on="event_id", how="left")
        df["teacher_score"] = pd.to_numeric(df["teacher_score"], errors="coerce").fillna(0.0).astype(np.float32)
    else:
        df["teacher_score"] = 0.0

    df["sample_weight_mult"] = pd.to_numeric(df.get("sample_weight_mult", 1.0), errors="coerce").fillna(1.0).astype(np.float32)
    df["target_raw"] = pd.to_numeric(df["target_raw"], errors="coerce").fillna(0).astype(np.uint8)
    df["dataset"] = pd.to_numeric(df["dataset"], errors="coerce").fillna(0).astype(np.uint8)
    return df


def load_and_engineer_dataset(
    data_dir: Path,
    dataset_filter: List[int],
    train_visible_mask_fn,
    teacher_df: Optional[pd.DataFrame],
    logger: logging.Logger,
    history_tail_dataset_ids: Optional[List[int]] = None,
    history_tail_before_dt: Optional[datetime] = None,
    history_tail_events: int = 0,
    direct_after_dt: Optional[datetime] = None,
    direct_before_dt: Optional[datetime] = None,
) -> pd.DataFrame:
    logger.info(
        "Loading dataset_filter=%s history_tail_dataset_ids=%s history_tail_before_dt=%s history_tail_events=%s direct_after_dt=%s direct_before_dt=%s from raw parquet ...",
        dataset_filter, history_tail_dataset_ids, history_tail_before_dt, history_tail_events, direct_after_dt, direct_before_dt,
    )
    collect_cols = [
        "customer_id", "event_id", "event_dttm", "dataset", "target_raw",
        "event_desc", "event_type_nm", "channel_indicator_type", "channel_indicator_sub_type",
        "currency_iso_cd", "mcc_code", "pos_cd", "browser_language", "timezone", "operating_system_type",
        "developer_tools", "phone_voip_call_state", "web_rdp_connection", "compromised", "accept_lang_primary",
        "operaton_amt", "session_id", "battery_value_raw", "device_system_version", "device_system_version_parts",
        "screen_size_1", "screen_size_2",
    ]
    lf = build_stage_lazyframe(
        data_dir=data_dir,
        raw_cols=collect_cols,
        dataset_filter=dataset_filter,
        history_tail_dataset_ids=history_tail_dataset_ids,
        history_tail_before_dt=history_tail_before_dt,
        history_tail_events=history_tail_events,
        direct_after_dt=direct_after_dt,
        direct_before_dt=direct_before_dt,
    )
    df = lf.select(collect_cols).collect().to_pandas()
    df["event_dttm"] = pd.to_datetime(df["event_dttm"])
    train_visible_mask = train_visible_mask_fn(df)
    return preprocess_frame(df, train_visible_mask=train_visible_mask, teacher_df=teacher_df, logger=logger)


# ============================================================
# Encoding
# ============================================================

def encode_with_unk(values: np.ndarray, fit_values: np.ndarray) -> Tuple[np.ndarray, int, int, np.ndarray]:
    uniq = np.unique(fit_values)
    if len(uniq) == 0:
        return np.ones(len(values), dtype=np.int32), 2, 1, uniq
    pos = np.searchsorted(uniq, values)
    valid = pos < len(uniq)
    known = np.zeros(len(values), dtype=bool)
    if np.any(valid):
        idx = np.flatnonzero(valid)
        known[idx] = uniq[pos[valid]] == values[valid]
    codes = np.ones(len(values), dtype=np.int32)
    codes[known] = pos[known].astype(np.int32) + 2
    return codes, int(len(uniq) + 2), int(len(uniq) + 1), uniq


def build_encoded_store(df: pd.DataFrame, vocab_fit_mask: np.ndarray, num_dtype: str) -> Tuple[EncodedSequenceStore, Dict[str, int], Dict[str, int], Dict[str, str], Dict[str, np.ndarray]]:
    cat_matrix = np.empty((len(df), len(BASE_CAT_COLS)), dtype=np.int32)
    cat_card_total: Dict[str, int] = {}
    cat_real: Dict[str, int] = {}
    cat_mode: Dict[str, str] = {}
    cat_vocab: Dict[str, np.ndarray] = {}
    for i, c in enumerate(BASE_CAT_COLS):
        vals = pd.to_numeric(df[c], errors="coerce").fillna(0).astype(np.int64).values
        codes, total, real, uniq = encode_with_unk(vals, vals[vocab_fit_mask])
        cat_matrix[:, i] = codes
        cat_card_total[c] = total
        cat_real[c] = real
        cat_mode[c] = "one_hot" if real <= DEFAULT_ONE_HOT_MAX_CARDINALITY else "embedding"
        cat_vocab[c] = uniq
    ndt = np.float16 if num_dtype == "float16" else np.float32
    num_matrix = np.zeros((len(df), len(BASE_NUM_COLS)), dtype=ndt)
    for i, c in enumerate(BASE_NUM_COLS):
        num_matrix[:, i] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype(ndt).values
    store = EncodedSequenceStore(
        event_id=df["event_id"].astype(np.int64).values,
        customer_id=df["customer_id"].astype(np.int64).values,
        event_dttm=df["event_dttm"].values.astype("datetime64[ns]"),
        dataset_id=df["dataset"].astype(np.uint8).values,
        target_raw=df["target_raw"].astype(np.uint8).values,
        teacher_score=df["teacher_score"].astype(np.float32).values,
        sample_weight_mult=df["sample_weight_mult"].astype(np.float32).values,
        session_id_value=df["session_id_value"].astype(np.int64).values,
        telemetry_hist_available=(df["telemetry_available_any"].astype(np.float32).values > 0),
        active_cat_cols=list(BASE_CAT_COLS),
        active_num_cols=list(BASE_NUM_COLS),
        cat_matrix=cat_matrix,
        num_matrix=num_matrix,
    )
    return store, cat_card_total, cat_real, cat_mode, cat_vocab


def build_encoded_store_from_vocab(df: pd.DataFrame, cat_vocab: Dict[str, np.ndarray], num_dtype: str) -> EncodedSequenceStore:
    cat_matrix = np.empty((len(df), len(BASE_CAT_COLS)), dtype=np.int32)
    for i, c in enumerate(BASE_CAT_COLS):
        vals = pd.to_numeric(df[c], errors="coerce").fillna(0).astype(np.int64).values
        uniq = cat_vocab[c]
        if len(uniq) == 0:
            codes = np.ones(len(vals), dtype=np.int32)
        else:
            pos = np.searchsorted(uniq, vals)
            valid = pos < len(uniq)
            known = np.zeros(len(vals), dtype=bool)
            if np.any(valid):
                idx = np.flatnonzero(valid)
                known[idx] = uniq[pos[valid]] == vals[valid]
            codes = np.ones(len(vals), dtype=np.int32)
            codes[known] = pos[known].astype(np.int32) + 2
        cat_matrix[:, i] = codes
    ndt = np.float16 if num_dtype == "float16" else np.float32
    num_matrix = np.zeros((len(df), len(BASE_NUM_COLS)), dtype=ndt)
    for i, c in enumerate(BASE_NUM_COLS):
        num_matrix[:, i] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype(ndt).values
    store = EncodedSequenceStore(
        event_id=df["event_id"].astype(np.int64).values,
        customer_id=df["customer_id"].astype(np.int64).values,
        event_dttm=df["event_dttm"].values.astype("datetime64[ns]"),
        dataset_id=df["dataset"].astype(np.uint8).values,
        target_raw=df["target_raw"].astype(np.uint8).values,
        teacher_score=df["teacher_score"].astype(np.float32).values,
        sample_weight_mult=df["sample_weight_mult"].astype(np.float32).values,
        session_id_value=df["session_id_value"].astype(np.int64).values,
        telemetry_hist_available=(df["telemetry_available_any"].astype(np.float32).values > 0),
        active_cat_cols=list(BASE_CAT_COLS),
        active_num_cols=list(BASE_NUM_COLS),
        cat_matrix=cat_matrix,
        num_matrix=num_matrix,
    )
    return store


# ============================================================
# Segments / dataset
# ============================================================

def build_segments(customer_id: np.ndarray, event_dttm: np.ndarray, last_n: int, max_pred_seq_len: int) -> np.ndarray:
    boundaries = np.concatenate([[0], np.flatnonzero(customer_id[1:] != customer_id[:-1]) + 1, [len(customer_id)]])
    segs = []
    for s, e in zip(boundaries[:-1], boundaries[1:]):
        pos = s
        while pos < e:
            pred_end = min(pos + max_pred_seq_len, e)
            ctx_start = max(s, pos - last_n)
            segs.append((ctx_start, pos, pred_end))
            pos = pred_end
    return np.asarray(segs, dtype=np.int64)


def filter_segments_by_target_mask(segments: np.ndarray, row_mask: np.ndarray) -> np.ndarray:
    prefix = np.concatenate([[0], np.cumsum(row_mask.astype(np.int64))])
    keep = (prefix[segments[:, 2]] - prefix[segments[:, 1]]) > 0
    return segments[keep]


class SequenceSegmentDataset(Dataset):
    def __init__(self, store: EncodedSequenceStore, segments: np.ndarray, row_train_mask: np.ndarray, row_pred_mask: np.ndarray):
        self.store = store
        self.segments = segments
        self.row_train_mask = row_train_mask
        self.row_pred_mask = row_pred_mask

    def __len__(self):
        return len(self.segments)

    def __getitem__(self, idx):
        ctx_start, pred_start, pred_end = self.segments[idx]
        sl = slice(ctx_start, pred_end)
        seq_len = pred_end - ctx_start
        po0 = pred_start - ctx_start
        po1 = pred_end - ctx_start
        valid = np.ones(seq_len, dtype=bool)
        train_mask = self.row_train_mask[sl].copy(); train_mask[:po0] = False
        pred_mask = self.row_pred_mask[sl].copy(); pred_mask[:po0] = False
        return {
            "cats": self.store.cat_matrix[sl],
            "nums": self.store.num_matrix[sl],
            "labels_red": (self.store.target_raw[sl] == 3).astype(np.float32),
            "labels_susp": np.isin(self.store.target_raw[sl], [2, 3]).astype(np.float32),
            "labels_ry": (self.store.target_raw[sl] == 3).astype(np.float32),
            "target_raw": self.store.target_raw[sl].astype(np.int64),
            "teacher_score": self.store.teacher_score[sl].astype(np.float32),
            "sample_weight_mult": self.store.sample_weight_mult[sl].astype(np.float32),
            "session_ids": self.store.session_id_value[sl].astype(np.int64),
            "telemetry_hist_available": self.store.telemetry_hist_available[sl].astype(np.bool_),
            "valid_mask": valid,
            "train_mask": train_mask,
            "pred_mask": pred_mask,
            "row_idx": np.arange(ctx_start, pred_end, dtype=np.int64),
        }


def collate_segments(batch: List[dict]) -> dict:
    B = len(batch); T = max(x["cats"].shape[0] for x in batch)
    C = batch[0]["cats"].shape[1]; N = batch[0]["nums"].shape[1]
    out = {
        "cats": torch.zeros((B, T, C), dtype=torch.long),
        "nums": torch.zeros((B, T, N), dtype=torch.float32),
        "labels_red": torch.zeros((B, T), dtype=torch.float32),
        "labels_susp": torch.zeros((B, T), dtype=torch.float32),
        "labels_ry": torch.zeros((B, T), dtype=torch.float32),
        "target_raw": torch.zeros((B, T), dtype=torch.long),
        "teacher_score": torch.zeros((B, T), dtype=torch.float32),
        "sample_weight_mult": torch.ones((B, T), dtype=torch.float32),
        "session_ids": torch.zeros((B, T), dtype=torch.long),
        "telemetry_hist_available": torch.zeros((B, T), dtype=torch.bool),
        "valid_mask": torch.zeros((B, T), dtype=torch.bool),
        "train_mask": torch.zeros((B, T), dtype=torch.bool),
        "pred_mask": torch.zeros((B, T), dtype=torch.bool),
        "row_idx": torch.full((B, T), -1, dtype=torch.long),
    }
    for i, x in enumerate(batch):
        L = x["cats"].shape[0]
        for k in out:
            out[k][i, :L] = torch.as_tensor(x[k])
    return out


# ============================================================
# Model
# ============================================================

class HybridSeqModel(nn.Module):
    def __init__(self, cat_cols: List[str], cat_total: Dict[str, int], cat_real: Dict[str, int], model_config: ModelConfig):
        super().__init__()
        self.cat_cols = cat_cols
        self.cat_idx = {c: i for i, c in enumerate(cat_cols)}
        self.num_idx = {c: i for i, c in enumerate(model_config.all_num_cols)}
        self.model_config = model_config
        self.cat_total = cat_total
        self.cat_real = cat_real
        self.embeddings = nn.ModuleDict()
        self.cat_modes = {}
        total_cat_dim = 0
        for c in cat_cols:
            if cat_real[c] <= model_config.one_hot_max_cardinality:
                self.cat_modes[c] = "one_hot"
                total_cat_dim += cat_real[c]
            else:
                self.cat_modes[c] = "embedding"
                dim = embedding_dim(cat_total[c])
                self.embeddings[c] = nn.Embedding(cat_total[c], dim, padding_idx=0)
                total_cat_dim += dim
        input_dim = total_cat_dim + len(model_config.all_num_cols)
        self.event_encoder = nn.Sequential(
            nn.Linear(input_dim, model_config.hidden_dim),
            nn.GELU(),
            nn.Dropout(model_config.dropout),
            nn.Linear(model_config.hidden_dim, model_config.event_dim),
            nn.GELU(),
        )
        head_dim = model_config.event_dim + len(model_config.history_windows) * (4 * model_config.event_dim + 2)
        self.head_red = nn.Sequential(nn.Linear(head_dim, model_config.hidden_dim), nn.GELU(), nn.Dropout(model_config.dropout), nn.Linear(model_config.hidden_dim, 1))
        self.head_susp = nn.Sequential(nn.Linear(head_dim, model_config.hidden_dim), nn.GELU(), nn.Dropout(model_config.dropout), nn.Linear(model_config.hidden_dim, 1))
        self.head_ry = nn.Sequential(nn.Linear(head_dim, model_config.hidden_dim), nn.GELU(), nn.Dropout(model_config.dropout), nn.Linear(model_config.hidden_dim, 1))

    def _encode_cats(self, cats: torch.Tensor) -> torch.Tensor:
        parts = []
        for c in self.cat_cols:
            x = cats[:, :, self.cat_idx[c]]
            if self.cat_modes[c] == "one_hot":
                oh = F.one_hot(x, num_classes=self.cat_total[c]).float()[:, :, 1:]
                parts.append(oh)
            else:
                parts.append(self.embeddings[c](x))
        return torch.cat(parts, dim=-1)

    def _make_pair_mask(self, valid_mask: torch.Tensor, window: int) -> torch.Tensor:
        B, T = valid_mask.shape
        i = torch.arange(T, device=valid_mask.device).view(T, 1)
        j = torch.arange(T, device=valid_mask.device).view(1, T)
        pm = (j < i) & (j >= (i - window))
        pm = pm.unsqueeze(0).expand(B, T, T)
        pm = pm & valid_mask.unsqueeze(1)
        return pm

    def _pool(self, emb: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        feats = [emb]
        for w in self.model_config.history_windows:
            pm = self._make_pair_mask(valid_mask, w)
            weights = pm.float()
            count = weights.sum(-1)
            mean = torch.bmm(weights, emb) / count.clamp_min(1e-8).unsqueeze(-1)
            masked_emb = emb.unsqueeze(1).expand(-1, emb.shape[1], -1, -1)
            minus_inf = torch.full_like(masked_emb, -1e9)
            maxv = torch.where(pm.unsqueeze(-1), masked_emb, minus_inf).max(dim=2).values
            maxv = torch.where(torch.isfinite(maxv), maxv, torch.zeros_like(maxv))
            sq = torch.bmm(weights, emb * emb) / count.clamp_min(1e-8).unsqueeze(-1)
            std = (sq - mean * mean).clamp_min(0).sqrt()
            frac = (count / float(w)).clamp(0.0, 1.0).unsqueeze(-1)
            has = (count > 0).float().unsqueeze(-1)
            feats.extend([mean * has, maxv * has, std * has, (emb - mean) * has, frac, has])
        return torch.cat(feats, dim=-1) * valid_mask.unsqueeze(-1).float()

    def forward(self, cats: torch.Tensor, nums: torch.Tensor, valid_mask: torch.Tensor) -> Dict[str, torch.Tensor]:
        x = torch.cat([self._encode_cats(cats), nums], dim=-1)
        emb = self.event_encoder(x) * valid_mask.unsqueeze(-1).float()
        fused = self._pool(emb, valid_mask)
        red_logits = self.head_red(fused).squeeze(-1)
        susp_logits = self.head_susp(fused).squeeze(-1)
        ry_logits = self.head_ry(fused).squeeze(-1)
        p_red = torch.sigmoid(red_logits)
        p_susp = torch.sigmoid(susp_logits)
        p_ry = torch.sigmoid(ry_logits)
        final_score = (1.0 - self.model_config.multitask_inference_blend) * p_red + self.model_config.multitask_inference_blend * (p_susp * p_ry)
        return {"red_logits": red_logits, "susp_logits": susp_logits, "ry_logits": ry_logits, "final_score": final_score, "p_red": p_red, "p_susp": p_susp, "p_ry": p_ry}


# ============================================================
# Training
# ============================================================

def make_loader(dataset: Dataset, batch_size: int, shuffle: bool, device: torch.device) -> DataLoader:
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0, pin_memory=(device.type == "cuda"), collate_fn=collate_segments)


def compute_pos_weight_from_binary(binary_targets: np.ndarray, max_cap: float = 100.0) -> float:
    pos = float(np.sum(binary_targets == 1)); neg = float(np.sum(binary_targets == 0))
    if pos <= 0: return 1.0
    return float(min(max_cap, max(1.0, neg / pos)))


def rank_loss(scores: torch.Tensor, target_raw: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask & (target_raw > 0)
    pos = scores[(target_raw == 3) & m]
    neg = scores[(target_raw != 3) & m]
    if len(pos) == 0 or len(neg) == 0:
        return scores.new_tensor(0.0)
    pos = pos[:256]
    neg = neg[:1024]
    diff = pos.unsqueeze(1) - neg.unsqueeze(0)
    return F.softplus(-diff).mean()


def train_one_epoch(model, loader, optimizer, device, pos_w_red, pos_w_susp, pos_w_ry, args):
    model.train()
    crit_red = nn.BCEWithLogitsLoss(reduction="none", pos_weight=torch.tensor(pos_w_red, device=device))
    crit_susp = nn.BCEWithLogitsLoss(reduction="none", pos_weight=torch.tensor(pos_w_susp, device=device))
    crit_ry = nn.BCEWithLogitsLoss(reduction="none", pos_weight=torch.tensor(pos_w_ry, device=device))
    total_loss = 0.0; total_count = 0
    for batch in loader:
        cats = batch["cats"].to(device); nums = batch["nums"].to(device)
        labels_red = batch["labels_red"].to(device); labels_susp = batch["labels_susp"].to(device); labels_ry = batch["labels_ry"].to(device)
        target_raw = batch["target_raw"].to(device); train_mask = batch["train_mask"].to(device); valid_mask = batch["valid_mask"].to(device)
        teacher_score = batch["teacher_score"].to(device); w_mult = batch["sample_weight_mult"].to(device)
        labeled_mask = train_mask & (target_raw > 0)
        ry_mask = train_mask & ((target_raw == 2) | (target_raw == 3))
        if int(labeled_mask.sum()) == 0:
            continue
        out = model(cats, nums, valid_mask)
        loss_red = (crit_red(out["red_logits"], labels_red) * labeled_mask.float() * w_mult).sum() / (labeled_mask.float() * w_mult).sum().clamp_min(1.0)
        loss_susp = (crit_susp(out["susp_logits"], labels_susp) * labeled_mask.float() * w_mult).sum() / (labeled_mask.float() * w_mult).sum().clamp_min(1.0)
        loss_ry = (crit_ry(out["ry_logits"], labels_ry) * ry_mask.float() * w_mult).sum() / (ry_mask.float() * w_mult).sum().clamp_min(1.0)
        loss = loss_red + 0.5 * loss_susp + 0.5 * loss_ry
        if args.use_teacher_distill:
            distill = ((out["red_logits"] - teacher_score) ** 2 * train_mask.float()).sum() / train_mask.float().sum().clamp_min(1.0)
            loss = loss + args.teacher_distill_weight * distill
        if args.rank_loss_weight > 0:
            loss = loss + args.rank_loss_weight * rank_loss(out["red_logits"], target_raw, train_mask)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        total_loss += float(loss.item()) * int(labeled_mask.sum().item())
        total_count += int(labeled_mask.sum().item())
    return float(total_loss / max(total_count, 1))


@torch.no_grad()
def predict_loader_all(model, loader, device, use_pred_mask: bool = True) -> dict:
    model.eval()
    all_idx=[]; all_final=[]; all_red=[]; all_susp=[]; all_ry=[]; all_target=[]
    for batch in loader:
        cats = batch["cats"].to(device); nums = batch["nums"].to(device); valid_mask = batch["valid_mask"].to(device)
        out = model(cats, nums, valid_mask)
        mask = batch["pred_mask"] if use_pred_mask else batch["train_mask"]
        all_idx.append(batch["row_idx"][mask].numpy())
        all_final.append(out["final_score"].cpu()[mask].numpy())
        all_red.append(out["p_red"].cpu()[mask].numpy())
        all_susp.append(out["p_susp"].cpu()[mask].numpy())
        all_ry.append(out["p_ry"].cpu()[mask].numpy())
        all_target.append(batch["target_raw"][mask].numpy())
    if not all_idx:
        return {k: np.empty(0) for k in ["idx","final_score","red_score","suspicious_score","ry_score","target_raw"]}
    return {
        "idx": np.concatenate(all_idx).astype(np.int64),
        "final_score": np.concatenate(all_final).astype(np.float32),
        "red_score": np.concatenate(all_red).astype(np.float32),
        "suspicious_score": np.concatenate(all_susp).astype(np.float32),
        "ry_score": np.concatenate(all_ry).astype(np.float32),
        "target_raw": np.concatenate(all_target).astype(np.int64),
    }


def compute_ap_metrics(target_raw, final_score, red_score, suspicious_score, ry_score) -> dict:
    labeled = target_raw > 0
    if np.any(labeled):
        y_red = (target_raw[labeled] == 3).astype(np.float32)
        y_susp = np.isin(target_raw[labeled], [2, 3]).astype(np.float32)
        final_ap = safe_average_precision(y_red, final_score[labeled])
        red_ap = safe_average_precision(y_red, red_score[labeled])
        susp_ap = safe_average_precision(y_susp, suspicious_score[labeled])
    else:
        final_ap = red_ap = susp_ap = float("nan")
    ry_mask = np.isin(target_raw, [2, 3])
    ry_ap = safe_average_precision((target_raw[ry_mask] == 3).astype(np.float32), ry_score[ry_mask]) if np.any(ry_mask) else float("nan")
    return {"final_ap": None if np.isnan(final_ap) else float(final_ap), "red_ap": None if np.isnan(red_ap) else float(red_ap), "suspicious_ap": None if np.isnan(susp_ap) else float(susp_ap), "ry_ap": None if np.isnan(ry_ap) else float(ry_ap)}


def build_model_config(args) -> ModelConfig:
    return ModelConfig(history_windows=list(args.history_windows), all_num_cols=list(BASE_NUM_COLS), hidden_dim=args.hidden_dim, event_dim=args.event_dim, dropout=args.dropout, multitask_inference_blend=args.multitask_inference_blend, one_hot_max_cardinality=args.one_hot_max_cardinality)


def build_model(cat_cols, cat_card_total, cat_real, model_config, device):
    return HybridSeqModel(cat_cols, cat_card_total, cat_real, model_config).to(device)


def make_monthly_folds(cv_mode: str, sliding_train_months: int) -> List[dict]:
    folds = []; valid_start = VALIDATION_START; fold_idx = 0
    while valid_start < TRAIN_END_EXCLUSIVE:
        valid_end = min(valid_start + relativedelta(months=1), TRAIN_END_EXCLUSIVE)
        train_start = TRAIN_START if cv_mode == "expanding" else max(TRAIN_START, valid_start - relativedelta(months=sliding_train_months))
        if valid_start > train_start:
            folds.append({"fold_idx": fold_idx, "train_start": train_start, "train_end_exclusive": valid_start, "valid_start": valid_start, "valid_end_exclusive": valid_end})
            fold_idx += 1
        valid_start = valid_end
    return folds


def map_positions(sorted_index: np.ndarray, query_index: np.ndarray) -> np.ndarray:
    pos = np.searchsorted(sorted_index, query_index)
    if np.any(pos >= len(sorted_index)) or np.any(sorted_index[pos] != query_index):
        raise ValueError("index mapping failed")
    return pos


def run_training_job(job_name, store, segments, train_mask, eval_mask, model_config, cat_card_total, cat_real, args, device, batch_size, logger):
    train_segments = filter_segments_by_target_mask(segments, train_mask)
    eval_segments = filter_segments_by_target_mask(segments, eval_mask)
    train_ds = SequenceSegmentDataset(store, train_segments, train_mask, np.zeros_like(train_mask, dtype=bool))
    eval_ds = SequenceSegmentDataset(store, eval_segments, np.zeros_like(eval_mask, dtype=bool), eval_mask)
    train_loader = make_loader(train_ds, batch_size, True, device)
    train_eval_loader = make_loader(train_ds, batch_size, False, device)
    eval_loader = make_loader(eval_ds, batch_size, False, device)
    model = build_model(store.active_cat_cols, cat_card_total, cat_real, model_config, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    tr_targets = store.target_raw[train_mask]
    pos_red = compute_pos_weight_from_binary((tr_targets == 3).astype(np.int64))
    pos_susp = compute_pos_weight_from_binary(np.isin(tr_targets, [2, 3]).astype(np.int64))
    pos_ry = compute_pos_weight_from_binary((tr_targets[np.isin(tr_targets, [2, 3])] == 3).astype(np.int64))
    best_state = None; best_ap = -1.0; best_epoch = 0; no_imp = 0; epoch_hist = []
    for epoch in range(1, args.max_epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, device, pos_red, pos_susp, pos_ry, args)
        eval_pred = predict_loader_all(model, eval_loader, device, True)
        eval_metrics = compute_ap_metrics(eval_pred["target_raw"], eval_pred["final_score"], eval_pred["red_score"], eval_pred["suspicious_score"], eval_pred["ry_score"])
        train_metrics = None
        if epoch % args.train_ap_every_n_epochs == 0:
            train_pred = predict_loader_all(model, train_eval_loader, device, False)
            train_metrics = compute_ap_metrics(train_pred["target_raw"], train_pred["final_score"], train_pred["red_score"], train_pred["suspicious_score"], train_pred["ry_score"])
        ap = -1.0 if eval_metrics["final_ap"] is None else float(eval_metrics["final_ap"])
        epoch_hist.append({"epoch": epoch, "train_loss": train_loss, "eval_metrics": eval_metrics, "train_metrics": train_metrics})
        logger.info("%s | epoch=%d | train_loss=%.6f | eval_final_ap=%s", job_name, epoch, train_loss, "nan" if eval_metrics["final_ap"] is None else f"{eval_metrics['final_ap']:.6f}")
        if ap > best_ap:
            best_ap = ap; best_epoch = epoch; best_state = copy.deepcopy(model.state_dict()); no_imp = 0
        else:
            no_imp += 1
            if no_imp >= args.patience:
                logger.info("%s | early stopping at epoch %d", job_name, epoch)
                break
    model.load_state_dict(best_state)
    eval_pred = predict_loader_all(model, eval_loader, device, True)
    eval_metrics = compute_ap_metrics(eval_pred["target_raw"], eval_pred["final_score"], eval_pred["red_score"], eval_pred["suspicious_score"], eval_pred["ry_score"])
    return model, {"best_epoch": best_epoch, "best_monitor": None if best_ap < 0 else best_ap, "eval_metrics": eval_metrics, "epoch_history": epoch_hist}, eval_pred


def build_ensemble_prediction(pred_arrays: List[np.ndarray]) -> np.ndarray:
    if not pred_arrays:
        return np.empty(0, dtype=np.float32)
    return np.nanmean(np.vstack(pred_arrays), axis=0).astype(np.float32)


def save_event_prediction_files(event_id: np.ndarray, predict: np.ndarray, parquet_path: Path, csv_path: Optional[Path] = None):
    df = pl.DataFrame({"event_id": event_id, "predict": predict})
    df.write_parquet(parquet_path)
    if csv_path is not None:
        df.write_csv(csv_path)


# ============================================================
# Pseudolabeling
# ============================================================

def build_pseudolabel_rows(pretest_df: pd.DataFrame, score_col: str, args, logger: logging.Logger) -> pd.DataFrame:
    s = pretest_df[score_col].astype(np.float32).values
    pseudo = []
    red = pretest_df.loc[s >= args.pseudo_red_min].copy().sort_values(score_col, ascending=False).head(args.pseudo_max_red)
    if not red.empty:
        red["target_raw"] = 3
        red["sample_weight_mult"] = args.pseudo_weight_red
        pseudo.append(red)
    yellow = pretest_df.loc[s <= args.pseudo_yellow_max].copy().sort_values(score_col, ascending=True).head(args.pseudo_max_yellow)
    if not yellow.empty:
        yellow["target_raw"] = 2
        yellow["sample_weight_mult"] = args.pseudo_weight_yellow
        pseudo.append(yellow)
    green = pretest_df.loc[s <= args.pseudo_green_max].copy().sort_values(score_col, ascending=True).head(args.pseudo_max_green)
    if not green.empty:
        green["target_raw"] = 1
        green["sample_weight_mult"] = args.pseudo_weight_green
        pseudo.append(green)
    if not pseudo:
        logger.info("No pseudolabel rows selected.")
        return pretest_df.iloc[:0].copy()
    out = pd.concat(pseudo, ignore_index=True)
    out = out.drop_duplicates("event_id", keep="first").sort_values(["customer_id", "event_dttm", "event_id"]).reset_index(drop=True)
    logger.info("Pseudo rows selected: total=%d red=%d yellow=%d green=%d", len(out), int((out["target_raw"] == 3).sum()), int((out["target_raw"] == 2).sum()), int((out["target_raw"] == 1).sum()))
    return out


# ============================================================
# Main
# ============================================================

def main():
    args = parse_args()
    output_dir = resolve_output_dir(args.output_dir)
    logger = setup_logging(output_dir)
    save_json(output_dir / "run_options.json", vars(args))
    set_seed(args.random_state)
    torch.set_num_threads(args.threads)
    data_dir = Path(args.data_dir)
    device = torch.device("cuda" if args.gpu and torch.cuda.is_available() else "cpu")
    if args.gpu and device.type != "cuda":
        logger.warning("GPU requested but not available. Falling back to CPU.")
    batch_size = args.batch_size_gpu if device.type == "cuda" else args.batch_size_cpu
    model_config = build_model_config(args)
    logger.info("Device: %s", device)
    logger.info(
        "Memory-safe staging | cv_pretrain_tail_events=%d infer_history_tail_events=%d final_pretrain_tail_events=%d",
        int(args.cv_pretrain_tail_events), int(args.infer_history_tail_events), int(args.final_pretrain_tail_events),
    )

    teacher_df = load_teacher_scores(args.teacher_preds, logger) if args.use_teacher_distill else None

    # inference frame from raw data (shared across folds)
    infer_df = load_and_engineer_dataset(
        data_dir=data_dir,
        dataset_filter=[2, 3],
        history_tail_dataset_ids=[0, 1] if args.infer_history_tail_events > 0 else None,
        history_tail_before_dt=TRAIN_END_EXCLUSIVE,
        history_tail_events=max(0, int(args.infer_history_tail_events)),
        train_visible_mask_fn=lambda df: np.zeros(len(df), dtype=bool),
        teacher_df=teacher_df,
        logger=logger,
    )
    infer_test_mask = infer_df["dataset"].values == TEST_DATASET_ID
    test_event_id = infer_df.loc[infer_test_mask, "event_id"].astype(np.int64).values

    folds = make_monthly_folds(args.cv_mode, args.sliding_train_months)
    logger.info("Built %d folds", len(folds))

    oof_event_ids = []
    oof_customer_ids = []
    oof_event_dttm = []
    oof_target = []
    oof_pred_final_list = []
    oof_pred_red_list = []
    oof_pred_susp_list = []
    oof_pred_ry_list = []
    oof_fold_list = []

    fold_metrics = []
    test_fold_pred_arrays = []

    for fold in folds:
        logger.info("Fold %d: train %s -> %s | valid %s -> %s", fold["fold_idx"], fold["train_start"], fold["train_end_exclusive"], fold["valid_start"], fold["valid_end_exclusive"])
        hist_ids = [0]
        if fold["train_start"] > TRAIN_START:
            hist_ids.append(1)
        fold_df = load_and_engineer_dataset(
            data_dir=data_dir,
            dataset_filter=[1],
            history_tail_dataset_ids=hist_ids if args.cv_pretrain_tail_events > 0 else None,
            history_tail_before_dt=fold["train_start"],
            history_tail_events=max(0, int(args.cv_pretrain_tail_events)),
            direct_after_dt=fold["train_start"],
            direct_before_dt=fold["valid_end_exclusive"],
            train_visible_mask_fn=lambda df, valid_start=fold["valid_start"]: (df["dataset"].values == 1) & (pd.to_datetime(df["event_dttm"]).values < dt64(valid_start)),
            teacher_df=teacher_df,
            logger=logger,
        )
        vocab_fit_mask = (fold_df["dataset"].values == TRAIN_DATASET_ID) & (fold_df["event_dttm"].values < dt64(fold["valid_start"]))
        store, cat_total, cat_real, _, cat_vocab = build_encoded_store(fold_df, vocab_fit_mask, args.num_matrix_dtype)
        segments = build_segments(store.customer_id, store.event_dttm, args.last_n, args.max_pred_seq_len)
        train_mask = (
            (store.dataset_id == TRAIN_DATASET_ID)
            & (store.event_dttm >= dt64(fold["train_start"]))
            & (store.event_dttm < dt64(fold["train_end_exclusive"]))
        )
        valid_mask = (
            (store.dataset_id == TRAIN_DATASET_ID)
            & (store.event_dttm >= dt64(fold["valid_start"]))
            & (store.event_dttm < dt64(fold["valid_end_exclusive"]))
        )
        if args.target1_sample_frac < 1.0:
            rng = np.random.default_rng(args.random_state + fold["fold_idx"] * 17 + 3)
            t1 = train_mask & (store.target_raw == 1)
            keep = rng.random(int(t1.sum())) < args.target1_sample_frac
            idx = np.flatnonzero(t1)
            sampled = train_mask.copy()
            sampled[idx] = keep
            train_mask = sampled
        model, job_info, valid_pred = run_training_job(f"Fold {fold['fold_idx']}", store, segments, train_mask, valid_mask, model_config, cat_total, cat_real, args, device, batch_size, logger)

        valid_global_idx = valid_pred["idx"]
        oof_event_ids.append(store.event_id[valid_global_idx])
        oof_customer_ids.append(store.customer_id[valid_global_idx])
        oof_event_dttm.append(store.event_dttm[valid_global_idx])
        oof_target.append(store.target_raw[valid_global_idx])
        oof_pred_final_list.append(valid_pred["final_score"])
        oof_pred_red_list.append(valid_pred["red_score"])
        oof_pred_susp_list.append(valid_pred["suspicious_score"])
        oof_pred_ry_list.append(valid_pred["ry_score"])
        oof_fold_list.append(np.full(len(valid_global_idx), fold["fold_idx"], dtype=np.int16))

        infer_store = build_encoded_store_from_vocab(infer_df, cat_vocab, args.num_matrix_dtype)
        infer_segments = build_segments(infer_store.customer_id, infer_store.event_dttm, args.last_n, args.max_pred_seq_len)
        test_mask = infer_store.dataset_id == TEST_DATASET_ID
        test_segments = filter_segments_by_target_mask(infer_segments, test_mask)
        test_ds = SequenceSegmentDataset(infer_store, test_segments, np.zeros_like(test_mask, dtype=bool), test_mask)
        test_loader = make_loader(test_ds, batch_size, False, device)
        test_pred = predict_loader_all(model, test_loader, device, True)
        test_global_idx = np.flatnonzero(test_mask)
        fold_pred_full = np.full(len(test_global_idx), np.nan, dtype=np.float32)
        tpos = map_positions(test_global_idx, test_pred["idx"])
        fold_pred_full[tpos] = test_pred["final_score"]
        test_fold_pred_arrays.append(fold_pred_full)
        pl.DataFrame({"event_id": infer_store.event_id[test_global_idx], "predict": fold_pred_full}).write_parquet(output_dir / f"test_predictions_fold_{fold['fold_idx']:02d}.parquet")
        fold_metrics.append({"fold_idx": fold["fold_idx"], **job_info})
        del model, store, fold_df, infer_store; gc.collect();
        if device.type == "cuda": torch.cuda.empty_cache()

    oof_event_id = np.concatenate(oof_event_ids) if oof_event_ids else np.empty(0, dtype=np.int64)
    oof_customer_id = np.concatenate(oof_customer_ids) if oof_customer_ids else np.empty(0, dtype=np.int64)
    oof_event_dttm_arr = np.concatenate(oof_event_dttm) if oof_event_dttm else np.empty(0, dtype='datetime64[ns]')
    oof_target_arr = np.concatenate(oof_target) if oof_target else np.empty(0, dtype=np.uint8)
    oof_pred_final = np.concatenate(oof_pred_final_list) if oof_pred_final_list else np.empty(0, dtype=np.float32)
    oof_pred_red = np.concatenate(oof_pred_red_list) if oof_pred_red_list else np.empty(0, dtype=np.float32)
    oof_pred_susp = np.concatenate(oof_pred_susp_list) if oof_pred_susp_list else np.empty(0, dtype=np.float32)
    oof_pred_ry = np.concatenate(oof_pred_ry_list) if oof_pred_ry_list else np.empty(0, dtype=np.float32)
    oof_fold = np.concatenate(oof_fold_list) if oof_fold_list else np.empty(0, dtype=np.int16)

    order = np.argsort(oof_event_id)
    oof_event_id = oof_event_id[order]; oof_customer_id = oof_customer_id[order]; oof_event_dttm_arr = oof_event_dttm_arr[order]; oof_target_arr = oof_target_arr[order]
    oof_pred_final = oof_pred_final[order]; oof_pred_red = oof_pred_red[order]; oof_pred_susp = oof_pred_susp[order]; oof_pred_ry = oof_pred_ry[order]; oof_fold = oof_fold[order]

    oof_metrics = compute_ap_metrics(oof_target_arr, oof_pred_final, oof_pred_red, oof_pred_susp, oof_pred_ry)
    pl.DataFrame({
        "event_id": oof_event_id,
        "customer_id": oof_customer_id,
        "event_dttm": oof_event_dttm_arr,
        "target": oof_target_arr,
        "predict": oof_pred_final,
        "predict_red": oof_pred_red,
        "predict_susp": oof_pred_susp,
        "predict_ry": oof_pred_ry,
        "fold_idx": oof_fold,
    }).write_parquet(output_dir / "oof_predictions.parquet")

    cv_ensemble = build_ensemble_prediction(test_fold_pred_arrays)
    save_event_prediction_files(test_event_id, cv_ensemble, output_dir / "test_predictions_cv_ensemble.parquet", output_dir / "submission_cv_ensemble.csv")

    # optional final-model training with pseudolabeling
    final_info = None
    if args.train_final_model:
        logger.info("Training final model on full train and optional pseudolabels ...")
        final_train_df = load_and_engineer_dataset(
            data_dir=data_dir,
            dataset_filter=[1],
            history_tail_dataset_ids=[0] if args.final_pretrain_tail_events > 0 else None,
            history_tail_before_dt=TRAIN_START,
            history_tail_events=max(0, int(args.final_pretrain_tail_events)),
            train_visible_mask_fn=lambda df: (df["dataset"].values == 1) & (pd.to_datetime(df["event_dttm"]).values < dt64(TRAIN_END_EXCLUSIVE)),
            teacher_df=teacher_df,
            logger=logger,
        )
        if args.use_pseudolabeling:
            pretest_mask = infer_df["dataset"].values == PRETEST_DATASET_ID
            source_col = "teacher_score" if args.use_teacher_distill else None
            if source_col is None:
                logger.warning("Pseudolabeling requested without teacher. Falling back to no pseudolabeling.")
            else:
                pseudo_rows = build_pseudolabel_rows(infer_df.loc[pretest_mask].copy(), source_col, args, logger)
                if not pseudo_rows.empty:
                    final_train_df = pd.concat([final_train_df, pseudo_rows], ignore_index=True).sort_values(["customer_id", "event_dttm", "dataset", "event_id"]).reset_index(drop=True)
        final_vocab_fit_mask = final_train_df["event_dttm"].values < dt64(TRAIN_END_EXCLUSIVE)
        final_store, cat_total, cat_real, _, cat_vocab = build_encoded_store(final_train_df, final_vocab_fit_mask, args.num_matrix_dtype)
        final_segments = build_segments(final_store.customer_id, final_store.event_dttm, args.last_n, args.max_pred_seq_len)
        final_train_mask = (
            ((final_store.dataset_id == TRAIN_DATASET_ID) & (final_store.event_dttm >= dt64(TRAIN_START)) & (final_store.event_dttm < dt64(TRAIN_END_EXCLUSIVE)))
            | ((final_store.dataset_id == PRETEST_DATASET_ID) & (final_store.target_raw > 0))
        )
        dummy_eval_mask = final_train_mask.copy()
        model, job_info, _ = run_training_job("Final", final_store, final_segments, final_train_mask, dummy_eval_mask, model_config, cat_total, cat_real, args, device, batch_size, logger)
        infer_store_final = build_encoded_store_from_vocab(infer_df, cat_vocab, args.num_matrix_dtype)
        infer_segments_final = build_segments(infer_store_final.customer_id, infer_store_final.event_dttm, args.last_n, args.max_pred_seq_len)
        final_eval_mask = infer_store_final.dataset_id == TEST_DATASET_ID
        test_segments = filter_segments_by_target_mask(infer_segments_final, final_eval_mask)
        test_ds = SequenceSegmentDataset(infer_store_final, test_segments, np.zeros_like(final_eval_mask, dtype=bool), final_eval_mask)
        test_loader = make_loader(test_ds, batch_size, False, device)
        final_pred = predict_loader_all(model, test_loader, device, True)
        test_global_idx = np.flatnonzero(final_eval_mask)
        full_pred = np.full(len(test_global_idx), np.nan, dtype=np.float32)
        tpos = map_positions(test_global_idx, final_pred["idx"])
        full_pred[tpos] = final_pred["final_score"]
        blended = full_pred.copy()
        if args.use_recent_model:
            blended = (1.0 - args.recent_blend_weight) * blended + args.recent_blend_weight * cv_ensemble
        if args.use_teacher_distill:
            teacher_test = infer_df.loc[infer_df["dataset"].values == TEST_DATASET_ID, "teacher_score"].astype(np.float32).values
            blended = (1.0 - args.teacher_blend_weight) * blended + args.teacher_blend_weight * teacher_test
        save_event_prediction_files(infer_store_final.event_id[test_global_idx], blended, output_dir / "test_predictions_final_model.parquet", output_dir / "submission_final_model.csv")
        final_info = {"training": job_info, "n_final_train_rows": int(final_train_mask.sum())}
        del model, final_store, final_train_df, infer_store_final; gc.collect();
        if device.type == "cuda": torch.cuda.empty_cache()

    results = {
        "status": "ok",
        "device": str(device),
        "oof_metrics": oof_metrics,
        "mean_fold_final_ap": mean_ignore_none([fm["eval_metrics"]["final_ap"] for fm in fold_metrics]),
        "fold_metrics": fold_metrics,
        "final_model": final_info,
    }
    save_json(output_dir / "results.json", results)
    logger.info("Finished. OOF final AP=%s", "nan" if oof_metrics["final_ap"] is None else f"{oof_metrics['final_ap']:.6f}")


if __name__ == "__main__":
    main()
