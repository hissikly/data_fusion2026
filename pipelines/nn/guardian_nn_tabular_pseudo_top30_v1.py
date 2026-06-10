#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Guardian / DFC 2026 - neural tabular pipeline with causal top-30 features and pseudolabeling.

Design goals
------------
1. Keep the pipeline temporal and causal.
2. Use a compact set of strong tabular features inspired by the better LGBM stack.
3. Add self-training on pretest with strict pseudo-label thresholds.
4. Stay memory-conscious: training is done on sampled train rows, while pretest/test
   inference is processed bucket-wise.

Input
-----
Prepared parquet shards produced by prepare_data_original_memsafe_v1.py.
Expected columns include dataset ids:
    0 = pretrain
    1 = train
    2 = pretest
    3 = test
and target ids:
    0 = unlabeled outside train labels
    1 = green train rows
    2 = yellow labeled rows
    3 = red labeled rows

Top-30 features used here
-------------------------
Categorical (10)
1  event_desc
2  event_type_nm
3  channel_indicator_type
4  channel_indicator_sub_type
5  mcc_code
6  pos_cd
7  currency_iso_cd
8  timezone
9  operating_system_type
10 accept_lang_primary

Numeric (20)
11 amount_log
12 delta_time_log
13 hour_sin
14 hour_cos
15 dow_sin
16 dow_cos
17 is_weekend
18 session_present
19 battery_value
20 device_version_norm
21 screen1_norm
22 screen2_norm
23 telemetry_available_any
24 lh_prev_red_count_log
25 lh_since_last_red_log
26 lh_prev_suspicious_count_log
27 lh_since_last_suspicious_log
28 cust_event_idx_log
29 cust_amount_mean_prev
30 amt_zscore_prev

The following additional helper columns are also computed for sampling/weights/outputs,
but they are not fed into the model by default.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import os
import random
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader, Dataset


TRAIN_DATASET_ID = 1
PRETEST_DATASET_ID = 2
TEST_DATASET_ID = 3

TRAIN_START = datetime(2024, 10, 1)
TRAIN_END_EXCLUSIVE = datetime(2025, 6, 1)
DEFAULT_VAL_START = datetime(2025, 5, 1)

TOP_CAT_COLS = [
    "event_desc",
    "event_type_nm",
    "channel_indicator_type",
    "channel_indicator_sub_type",
    "mcc_code",
    "pos_cd",
    "currency_iso_cd",
    "timezone",
    "operating_system_type",
    "accept_lang_primary",
]

TOP_NUM_COLS = [
    "amount_log",
    "delta_time_log",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "is_weekend",
    "session_present",
    "battery_value",
    "device_version_norm",
    "screen1_norm",
    "screen2_norm",
    "telemetry_available_any",
    "lh_prev_red_count_log",
    "lh_since_last_red_log",
    "lh_prev_suspicious_count_log",
    "lh_since_last_suspicious_log",
    "cust_event_idx_log",
    "cust_amount_mean_prev",
    "amt_zscore_prev",
]

OUTPUT_SCORE_COLS = [
    "predict_final",
    "predict_red_main",
    "predict_suspicious",
    "predict_red_given_suspicious",
]


@dataclass
class Config:
    input_path: str
    output_dir: Path
    random_state: int = 42
    threads: int = 16
    gpu: bool = False
    val_start: str = "2025-05-01 00:00:00"

    neg_sample_mod_recent: int = 10
    neg_sample_mod_old: int = 30
    neg_sample_border: str = "2025-04-01 00:00:00"

    batch_size_cpu: int = 8192
    batch_size_gpu: int = 32768
    max_epochs_honest: int = 8
    max_epochs_final: int = 8
    patience: int = 2
    lr: float = 2e-3
    weight_decay: float = 1e-5
    dropout: float = 0.15
    hidden_dim: int = 192
    emb_dim_cap: int = 32

    aux_loss_weight_suspicious: float = 0.40
    aux_loss_weight_red_yellow: float = 0.35
    multitask_inference_blend: float = 0.25

    pseudo_enabled: bool = True
    pseudo_red_min: float = 0.992
    pseudo_susp_red_min: float = 0.985
    pseudo_ry_red_min: float = 0.80
    pseudo_yellow_susp_min: float = 0.985
    pseudo_yellow_ry_max: float = 0.10
    pseudo_yellow_red_max: float = 0.10
    pseudo_green_max: float = 0.003
    pseudo_susp_green_max: float = 0.015
    pseudo_max_red: int = 12000
    pseudo_max_yellow: int = 20000
    pseudo_max_green: int = 100000
    pseudo_weight_red: float = 0.80
    pseudo_weight_yellow: float = 0.60
    pseudo_weight_green: float = 0.30

    infer_customer_buckets: int = 24

    @property
    def val_start_ts(self) -> pd.Timestamp:
        return pd.Timestamp(self.val_start)

    @property
    def neg_sample_border_ts(self) -> pd.Timestamp:
        return pd.Timestamp(self.neg_sample_border)


def parse_args() -> Config:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-path", required=True, help="Glob or folder with prepared parquet shards")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--threads", type=int, default=max(1, os.cpu_count() or 1))
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--val-start", type=str, default="2025-05-01 00:00:00")
    parser.add_argument("--neg-sample-mod-recent", type=int, default=10)
    parser.add_argument("--neg-sample-mod-old", type=int, default=30)
    parser.add_argument("--neg-sample-border", type=str, default="2025-04-01 00:00:00")
    parser.add_argument("--batch-size-cpu", type=int, default=8192)
    parser.add_argument("--batch-size-gpu", type=int, default=32768)
    parser.add_argument("--max-epochs-honest", type=int, default=8)
    parser.add_argument("--max-epochs-final", type=int, default=8)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--hidden-dim", type=int, default=192)
    parser.add_argument("--emb-dim-cap", type=int, default=32)
    parser.add_argument("--aux-loss-weight-suspicious", type=float, default=0.40)
    parser.add_argument("--aux-loss-weight-red-yellow", type=float, default=0.35)
    parser.add_argument("--multitask-inference-blend", type=float, default=0.25)
    parser.add_argument("--disable-pseudolabeling", action="store_true")
    parser.add_argument("--pseudo-red-min", type=float, default=0.992)
    parser.add_argument("--pseudo-susp-red-min", type=float, default=0.985)
    parser.add_argument("--pseudo-ry-red-min", type=float, default=0.80)
    parser.add_argument("--pseudo-yellow-susp-min", type=float, default=0.985)
    parser.add_argument("--pseudo-yellow-ry-max", type=float, default=0.10)
    parser.add_argument("--pseudo-yellow-red-max", type=float, default=0.10)
    parser.add_argument("--pseudo-green-max", type=float, default=0.003)
    parser.add_argument("--pseudo-susp-green-max", type=float, default=0.015)
    parser.add_argument("--pseudo-max-red", type=int, default=12000)
    parser.add_argument("--pseudo-max-yellow", type=int, default=20000)
    parser.add_argument("--pseudo-max-green", type=int, default=100000)
    parser.add_argument("--pseudo-weight-red", type=float, default=0.80)
    parser.add_argument("--pseudo-weight-yellow", type=float, default=0.60)
    parser.add_argument("--pseudo-weight-green", type=float, default=0.30)
    parser.add_argument("--infer-customer-buckets", type=int, default=24)
    args = parser.parse_args()
    return Config(
        input_path=args.input_path,
        output_dir=Path(args.output_dir),
        random_state=args.random_state,
        threads=args.threads,
        gpu=args.gpu,
        val_start=args.val_start,
        neg_sample_mod_recent=args.neg_sample_mod_recent,
        neg_sample_mod_old=args.neg_sample_mod_old,
        neg_sample_border=args.neg_sample_border,
        batch_size_cpu=args.batch_size_cpu,
        batch_size_gpu=args.batch_size_gpu,
        max_epochs_honest=args.max_epochs_honest,
        max_epochs_final=args.max_epochs_final,
        patience=args.patience,
        lr=args.lr,
        weight_decay=args.weight_decay,
        dropout=args.dropout,
        hidden_dim=args.hidden_dim,
        emb_dim_cap=args.emb_dim_cap,
        aux_loss_weight_suspicious=args.aux_loss_weight_suspicious,
        aux_loss_weight_red_yellow=args.aux_loss_weight_red_yellow,
        multitask_inference_blend=args.multitask_inference_blend,
        pseudo_enabled=not args.disable_pseudolabeling,
        pseudo_red_min=args.pseudo_red_min,
        pseudo_susp_red_min=args.pseudo_susp_red_min,
        pseudo_ry_red_min=args.pseudo_ry_red_min,
        pseudo_yellow_susp_min=args.pseudo_yellow_susp_min,
        pseudo_yellow_ry_max=args.pseudo_yellow_ry_max,
        pseudo_yellow_red_max=args.pseudo_yellow_red_max,
        pseudo_green_max=args.pseudo_green_max,
        pseudo_susp_green_max=args.pseudo_susp_green_max,
        pseudo_max_red=args.pseudo_max_red,
        pseudo_max_yellow=args.pseudo_max_yellow,
        pseudo_max_green=args.pseudo_max_green,
        pseudo_weight_red=args.pseudo_weight_red,
        pseudo_weight_yellow=args.pseudo_weight_yellow,
        pseudo_weight_green=args.pseudo_weight_green,
        infer_customer_buckets=max(1, args.infer_customer_buckets),
    )


def resolve_scan_target(input_path: str) -> str:
    p = Path(input_path)
    if p.is_dir():
        return str(p / "*.parquet")
    return str(p)


def setup_logger(output_dir: Path) -> logging.Logger:
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("guardian_nn_tabular_pseudo_top30")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    fh = logging.FileHandler(output_dir / "run.log", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def save_json(path: Path, payload: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, default=str)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    try:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        pass


def safe_ap(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if len(y_true) == 0 or int(np.sum(y_true)) == 0:
        return float("nan")
    return float(average_precision_score(y_true, y_score))


# -----------------------------------------------------------------------------
# Feature engineering
# -----------------------------------------------------------------------------

def build_feature_lazyframe(input_path: str) -> pl.LazyFrame:
    scan_target = resolve_scan_target(input_path)
    lf = pl.scan_parquet(scan_target)

    # base helpers
    dt_ns = pl.col("event_dttm").dt.cast_time_unit("ns").cast(pl.Int64)
    amount_clean = (
        pl.when(pl.col("operaton_amt").is_null() | (pl.col("operaton_amt") < 0))
        .then(0.0)
        .otherwise(pl.col("operaton_amt"))
        .cast(pl.Float32)
    )
    delta_sec = (dt_ns.diff().over("customer_id") / 1_000_000_000.0).cast(pl.Float32)
    hour_expr = pl.col("event_dttm").dt.hour().cast(pl.Float32)
    dow_expr = (pl.col("event_dttm").dt.weekday().cast(pl.Float32) - 1.0)

    accept_lang_str = pl.col("accept_language").cast(pl.Utf8).fill_null("").str.to_lowercase()
    accept_lang_primary_str = (
        accept_lang_str
        .str.split(",").list.get(0).fill_null("")
        .str.split(";").list.get(0).fill_null("")
        .str.split("-").list.get(0).fill_null("")
    )
    accept_lang_primary = (
        pl.when(accept_lang_primary_str == "")
        .then(pl.lit(0, dtype=pl.UInt64))
        .otherwise(accept_lang_primary_str.hash().cast(pl.UInt64))
        .alias("accept_lang_primary")
    )

    battery_col = pl.col("battery").cast(pl.Float32)
    battery_available = ((battery_col.is_finite()) & (battery_col >= 0)).cast(pl.Float32).alias("battery_available")
    battery_value = (
        pl.when((battery_col.is_finite()) & (battery_col >= 0))
        .then((battery_col.clip(lower_bound=0.0, upper_bound=100.0) / 100.0).cast(pl.Float32))
        .otherwise(pl.lit(0.0, dtype=pl.Float32))
        .alias("battery_value")
    )

    session_raw = pl.col("session_id").cast(pl.Float64)
    session_present = session_raw.is_finite().cast(pl.Float32).alias("session_present")

    telemetry_available_any = (
        (
            session_raw.is_finite()
            | (pl.col("browser_language").fill_null(0) > 0)
            | (pl.col("operating_system_type").fill_null(0) > 0)
            | (pl.col("developer_tools").fill_null(0) > 0)
            | (pl.col("phone_voip_call_state").fill_null(0) > 0)
            | (pl.col("web_rdp_connection").fill_null(0) > 0)
            | (pl.col("compromised").fill_null(0) > 0)
            | ((battery_col.is_finite()) & (battery_col >= 0))
            | (pl.col("device_system_version").fill_null(0) > 0)
            | ((pl.col("screen_size_1").fill_null(0) > 0) | (pl.col("screen_size_2").fill_null(0) > 0))
            | (accept_lang_primary_str != "")
        )
        .cast(pl.Float32)
        .alias("telemetry_available_any")
    )

    base = lf.select(
        [
            pl.col("customer_id").cast(pl.Int64),
            pl.col("event_id").cast(pl.Int64),
            pl.col("event_dttm").dt.cast_time_unit("ns"),
            pl.col("dataset").cast(pl.UInt8),
            pl.col("target").cast(pl.UInt8).alias("target_raw"),
            pl.col("event_desc").fill_null(0).cast(pl.UInt16),
            pl.col("event_type_nm").fill_null(0).cast(pl.UInt16),
            pl.col("channel_indicator_type").fill_null(0).cast(pl.UInt16),
            pl.col("channel_indicator_sub_type").fill_null(0).cast(pl.UInt16),
            pl.col("mcc_code").fill_null(0).cast(pl.UInt16),
            pl.col("pos_cd").fill_null(0).cast(pl.UInt16),
            pl.col("currency_iso_cd").fill_null(0).cast(pl.UInt16),
            pl.col("timezone").fill_null(0).cast(pl.UInt32),
            pl.col("operating_system_type").fill_null(0).cast(pl.UInt16),
            accept_lang_primary,
            amount_clean.alias("amount_raw"),
            amount_clean.log1p().cast(pl.Float32).alias("amount_log"),
            (
                pl.when(delta_sec.is_null() | (delta_sec < 0))
                .then(pl.lit(30.0 * 24 * 3600, dtype=pl.Float32))
                .otherwise(delta_sec.clip(lower_bound=0.0, upper_bound=365.0 * 24 * 3600))
                .log1p()
                .cast(pl.Float32)
                .alias("delta_time_log")
            ),
            (hour_expr * (2.0 * math.pi / 24.0)).sin().cast(pl.Float32).alias("hour_sin"),
            (hour_expr * (2.0 * math.pi / 24.0)).cos().cast(pl.Float32).alias("hour_cos"),
            (dow_expr * (2.0 * math.pi / 7.0)).sin().cast(pl.Float32).alias("dow_sin"),
            (dow_expr * (2.0 * math.pi / 7.0)).cos().cast(pl.Float32).alias("dow_cos"),
            (dow_expr >= 5.0).cast(pl.Float32).alias("is_weekend"),
            session_present,
            battery_value,
            (pl.col("device_system_version").fill_null(0).cast(pl.Float32) / 100000.0).alias("device_version_norm"),
            (pl.col("screen_size_1").fill_null(0).cast(pl.Float32) / 4000.0).alias("screen1_norm"),
            (pl.col("screen_size_2").fill_null(0).cast(pl.Float32) / 4000.0).alias("screen2_norm"),
            telemetry_available_any,
        ]
    ).sort(["customer_id", "event_dttm", "dataset", "event_id"])

    count_prev = (pl.col("event_id").cum_count().over("customer_id") - 1).cast(pl.Int64).alias("count_prev")
    sum_prev = (pl.col("amount_raw").cum_sum().over("customer_id") - pl.col("amount_raw")).cast(pl.Float32).alias("sum_prev")
    sq_prev = ((pl.col("amount_raw") * pl.col("amount_raw")).cum_sum().over("customer_id") - (pl.col("amount_raw") * pl.col("amount_raw"))).cast(pl.Float32).alias("sq_prev")

    with_counts = base.with_columns([count_prev, sum_prev, sq_prev])

    last_red_ts = (
        pl.when(pl.col("target_raw") == 3)
        .then(pl.col("event_dttm"))
        .otherwise(None)
        .forward_fill()
        .shift(1)
        .over("customer_id")
        .alias("last_red_ts")
    )
    last_susp_ts = (
        pl.when((pl.col("target_raw") == 2) | (pl.col("target_raw") == 3))
        .then(pl.col("event_dttm"))
        .otherwise(None)
        .forward_fill()
        .shift(1)
        .over("customer_id")
        .alias("last_susp_ts")
    )

    prev_red_count = (
        (pl.when(pl.col("target_raw") == 3).then(1).otherwise(0).cum_sum().over("customer_id")
         - pl.when(pl.col("target_raw") == 3).then(1).otherwise(0))
        .cast(pl.Float32)
        .log1p()
        .alias("lh_prev_red_count_log")
    )
    prev_susp_count = (
        (pl.when((pl.col("target_raw") == 2) | (pl.col("target_raw") == 3)).then(1).otherwise(0).cum_sum().over("customer_id")
         - pl.when((pl.col("target_raw") == 2) | (pl.col("target_raw") == 3)).then(1).otherwise(0))
        .cast(pl.Float32)
        .log1p()
        .alias("lh_prev_suspicious_count_log")
    )

    feat = with_counts.with_columns([last_red_ts, last_susp_ts]).with_columns(
        [
            prev_red_count,
            prev_susp_count,
            (
                pl.when(pl.col("last_red_ts").is_null())
                .then(pl.lit(np.log1p(365.0 * 24.0 * 3600.0), dtype=pl.Float32))
                .otherwise(
                    (((pl.col("event_dttm").dt.cast_time_unit("ns").cast(pl.Int64) - pl.col("last_red_ts").dt.cast_time_unit("ns").cast(pl.Int64)) / 1_000_000_000.0)
                     .clip(lower_bound=0.0, upper_bound=365.0 * 24.0 * 3600.0)
                     .log1p()
                     .cast(pl.Float32))
                )
                .alias("lh_since_last_red_log")
            ),
            (
                pl.when(pl.col("last_susp_ts").is_null())
                .then(pl.lit(np.log1p(365.0 * 24.0 * 3600.0), dtype=pl.Float32))
                .otherwise(
                    (((pl.col("event_dttm").dt.cast_time_unit("ns").cast(pl.Int64) - pl.col("last_susp_ts").dt.cast_time_unit("ns").cast(pl.Int64)) / 1_000_000_000.0)
                     .clip(lower_bound=0.0, upper_bound=365.0 * 24.0 * 3600.0)
                     .log1p()
                     .cast(pl.Float32))
                )
                .alias("lh_since_last_suspicious_log")
            ),
            pl.col("count_prev").cast(pl.Float32).log1p().alias("cust_event_idx_log"),
            (
                pl.when(pl.col("count_prev") > 0)
                .then((pl.col("sum_prev") / pl.col("count_prev").cast(pl.Float32)).cast(pl.Float32))
                .otherwise(pl.lit(0.0, dtype=pl.Float32))
                .alias("cust_amount_mean_prev")
            ),
            (
                pl.when(pl.col("count_prev") > 1)
                .then(
                    ((pl.col("sq_prev") / pl.col("count_prev").cast(pl.Float32)) - (pl.col("sum_prev") / pl.col("count_prev").cast(pl.Float32)) ** 2)
                    .clip(lower_bound=0.0)
                    .sqrt()
                )
                .otherwise(pl.lit(0.0, dtype=pl.Float32))
                .alias("cust_amount_std_prev")
            ),
        ]
    ).with_columns(
        [
            (
                pl.when(pl.col("count_prev") > 1)
                .then(
                    ((pl.col("amount_raw") - pl.col("cust_amount_mean_prev")) / (pl.col("cust_amount_std_prev") + pl.lit(1e-3, dtype=pl.Float32)))
                    .clip(lower_bound=-20.0, upper_bound=20.0)
                    .cast(pl.Float32)
                )
                .otherwise(pl.lit(0.0, dtype=pl.Float32))
                .alias("amt_zscore_prev")
            ),
            (pl.col("event_id").cum_count().over(["customer_id", "event_desc"]) - 1).cast(pl.Float32).log1p().alias("same_event_desc_prev_count_log"),
            (pl.col("event_id").cum_count().over(["customer_id", "mcc_code"]) - 1).cast(pl.Float32).log1p().alias("same_mcc_prev_count_log"),
            (pl.col("event_id").cum_count().over(["customer_id", "channel_indicator_type"]) - 1).cast(pl.Float32).log1p().alias("same_channel_prev_count_log"),
        ]
    )

    keep_cols = [
        "customer_id",
        "event_id",
        "event_dttm",
        "dataset",
        "target_raw",
        *TOP_CAT_COLS,
        *TOP_NUM_COLS,
        "same_event_desc_prev_count_log",
        "same_mcc_prev_count_log",
        "same_channel_prev_count_log",
    ]
    return feat.select(keep_cols)


# -----------------------------------------------------------------------------
# Sampling / encoding
# -----------------------------------------------------------------------------

def add_targets_and_sampling(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    out = df.copy()
    out["event_dttm"] = pd.to_datetime(out["event_dttm"])
    out["is_train"] = out["dataset"].eq(TRAIN_DATASET_ID)
    out["is_pretest"] = out["dataset"].eq(PRETEST_DATASET_ID)
    out["is_test"] = out["dataset"].eq(TEST_DATASET_ID)

    out["target_bin_red"] = (out["target_raw"] == 3).astype(np.int8)
    out["target_bin_suspicious"] = out["target_raw"].isin([2, 3]).astype(np.int8)
    out["target_bin_ry"] = (out["target_raw"] == 3).astype(np.int8)
    out["ry_labeled_mask"] = out["target_raw"].isin([2, 3]).astype(np.int8)

    is_green = out["target_raw"].eq(1)
    recent_green = is_green & (out["event_dttm"] >= cfg.neg_sample_border_ts)
    old_green = is_green & (out["event_dttm"] < cfg.neg_sample_border_ts)
    keep_green = np.zeros(len(out), dtype=bool)
    event_hash = (pd.to_numeric(out["event_id"], errors="raise").astype(np.int64).values % 9973).astype(np.int64)
    keep_green[recent_green.values] = (event_hash[recent_green.values] % max(cfg.neg_sample_mod_recent, 1)) == 0
    keep_green[old_green.values] = (event_hash[old_green.values] % max(cfg.neg_sample_mod_old, 1)) == 0

    out["train_keep"] = (~is_green) | keep_green | (~out["is_train"])
    out["sample_weight"] = 1.0
    out.loc[out["target_raw"] == 3, "sample_weight"] = 10.0
    out.loc[out["target_raw"] == 2, "sample_weight"] = 5.0
    out.loc[out["target_raw"] == 1, "sample_weight"] = 1.0
    return out


class CategoryEncoder:
    def __init__(self, cat_cols: Sequence[str]):
        self.cat_cols = list(cat_cols)
        self.vocabs: Dict[str, np.ndarray] = {}
        self.total_cardinalities: Dict[str, int] = {}

    def fit(self, df: pd.DataFrame) -> None:
        for c in self.cat_cols:
            vals = pd.to_numeric(df[c], errors="coerce").fillna(0).astype(np.int64).values
            uniq = np.unique(vals)
            self.vocabs[c] = uniq
            self.total_cardinalities[c] = int(len(uniq) + 2)  # pad=0, unk=1

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        arr = np.zeros((len(df), len(self.cat_cols)), dtype=np.int64)
        for i, c in enumerate(self.cat_cols):
            vals = pd.to_numeric(df[c], errors="coerce").fillna(0).astype(np.int64).values
            vocab = self.vocabs[c]
            pos = np.searchsorted(vocab, vals)
            known = (pos < len(vocab))
            if np.any(known):
                valid = known.copy()
                valid_idx = np.flatnonzero(valid)
                valid[valid_idx] = vocab[pos[valid]] == vals[valid]
                pos_out = np.ones(len(vals), dtype=np.int64)
                pos_out[valid] = pos[valid] + 2
            else:
                pos_out = np.ones(len(vals), dtype=np.int64)
            arr[:, i] = pos_out
        return arr


class NumericScaler:
    def __init__(self, num_cols: Sequence[str]):
        self.num_cols = list(num_cols)
        self.means: Dict[str, float] = {}
        self.stds: Dict[str, float] = {}

    def fit(self, df: pd.DataFrame) -> None:
        for c in self.num_cols:
            s = pd.to_numeric(df[c], errors="coerce").astype(np.float32)
            mean = float(np.nanmean(s.values)) if len(s) else 0.0
            std = float(np.nanstd(s.values)) if len(s) else 1.0
            if not np.isfinite(std) or std < 1e-6:
                std = 1.0
            if not np.isfinite(mean):
                mean = 0.0
            self.means[c] = mean
            self.stds[c] = std

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        out = np.zeros((len(df), len(self.num_cols)), dtype=np.float32)
        for i, c in enumerate(self.num_cols):
            s = pd.to_numeric(df[c], errors="coerce").astype(np.float32).fillna(self.means[c])
            out[:, i] = ((s.values - self.means[c]) / self.stds[c]).astype(np.float32)
        return out


# -----------------------------------------------------------------------------
# Dataset / model
# -----------------------------------------------------------------------------

class TabularDataset(Dataset):
    def __init__(
        self,
        cat_array: np.ndarray,
        num_array: np.ndarray,
        red: np.ndarray,
        suspicious: np.ndarray,
        ry: np.ndarray,
        ry_mask: np.ndarray,
        sample_weight: np.ndarray,
        event_id: np.ndarray,
        target_raw: np.ndarray,
    ):
        self.cat_array = cat_array
        self.num_array = num_array
        self.red = red.astype(np.float32)
        self.suspicious = suspicious.astype(np.float32)
        self.ry = ry.astype(np.float32)
        self.ry_mask = ry_mask.astype(np.float32)
        self.sample_weight = sample_weight.astype(np.float32)
        self.event_id = event_id.astype(np.int64)
        self.target_raw = target_raw.astype(np.int64)

    def __len__(self) -> int:
        return len(self.event_id)

    def __getitem__(self, idx: int) -> dict:
        return {
            "cats": torch.as_tensor(self.cat_array[idx], dtype=torch.long),
            "nums": torch.as_tensor(self.num_array[idx], dtype=torch.float32),
            "red": torch.tensor(self.red[idx], dtype=torch.float32),
            "suspicious": torch.tensor(self.suspicious[idx], dtype=torch.float32),
            "ry": torch.tensor(self.ry[idx], dtype=torch.float32),
            "ry_mask": torch.tensor(self.ry_mask[idx], dtype=torch.float32),
            "sample_weight": torch.tensor(self.sample_weight[idx], dtype=torch.float32),
            "event_id": torch.tensor(self.event_id[idx], dtype=torch.long),
            "target_raw": torch.tensor(self.target_raw[idx], dtype=torch.long),
        }


class MultiTaskTabularNet(nn.Module):
    def __init__(self, cat_cardinalities: Dict[str, int], num_dim: int, hidden_dim: int, dropout: float, emb_dim_cap: int, multitask_inference_blend: float):
        super().__init__()
        self.cat_names = list(cat_cardinalities.keys())
        self.multitask_inference_blend = float(multitask_inference_blend)

        self.embeddings = nn.ModuleList()
        emb_total = 0
        for c in self.cat_names:
            card = int(cat_cardinalities[c])
            dim = int(min(emb_dim_cap, max(4, round(1.6 * (card ** 0.30)))))
            self.embeddings.append(nn.Embedding(card, dim, padding_idx=0))
            emb_total += dim

        input_dim = emb_total + num_dim
        self.backbone = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.red_head = nn.Linear(hidden_dim, 1)
        self.susp_head = nn.Linear(hidden_dim, 1)
        self.ry_head = nn.Linear(hidden_dim, 1)

    def forward(self, cats: torch.Tensor, nums: torch.Tensor) -> Dict[str, torch.Tensor]:
        emb_parts = [emb(cats[:, i]) for i, emb in enumerate(self.embeddings)]
        x = torch.cat(emb_parts + [nums], dim=1)
        h = self.backbone(x)
        red_logits = self.red_head(h).squeeze(-1)
        suspicious_logits = self.susp_head(h).squeeze(-1)
        ry_logits = self.ry_head(h).squeeze(-1)

        p_red_main = torch.sigmoid(red_logits)
        p_suspicious = torch.sigmoid(suspicious_logits)
        p_red_given_suspicious = torch.sigmoid(ry_logits)
        p_red_aux = p_suspicious * p_red_given_suspicious
        final_score = (1.0 - self.multitask_inference_blend) * p_red_main + self.multitask_inference_blend * p_red_aux
        return {
            "red_logits": red_logits,
            "suspicious_logits": suspicious_logits,
            "ry_logits": ry_logits,
            "p_red_main": p_red_main,
            "p_suspicious": p_suspicious,
            "p_red_given_suspicious": p_red_given_suspicious,
            "final_score": final_score,
        }


# -----------------------------------------------------------------------------
# Train / eval
# -----------------------------------------------------------------------------

def make_loader(dataset: Dataset, batch_size: int, shuffle: bool, device: torch.device) -> DataLoader:
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0, pin_memory=(device.type == "cuda"), drop_last=False)


def compute_pos_weight(y: np.ndarray, cap: float = 100.0) -> float:
    pos = float(np.sum(y == 1))
    neg = float(np.sum(y == 0))
    if pos <= 0:
        return 1.0
    return float(min(cap, max(1.0, neg / pos)))


@torch.no_grad()
def predict_dataset(model: nn.Module, loader: DataLoader, device: torch.device) -> pd.DataFrame:
    model.eval()
    rows: List[pd.DataFrame] = []
    for batch in loader:
        cats = batch["cats"].to(device, non_blocking=True)
        nums = batch["nums"].to(device, non_blocking=True)
        out = model(cats, nums)
        rows.append(
            pd.DataFrame(
                {
                    "event_id": batch["event_id"].cpu().numpy().astype(np.int64),
                    "target_raw": batch["target_raw"].cpu().numpy().astype(np.int64),
                    "predict_final": out["final_score"].cpu().numpy().astype(np.float32),
                    "predict_red_main": out["p_red_main"].cpu().numpy().astype(np.float32),
                    "predict_suspicious": out["p_suspicious"].cpu().numpy().astype(np.float32),
                    "predict_red_given_suspicious": out["p_red_given_suspicious"].cpu().numpy().astype(np.float32),
                }
            )
        )
    if not rows:
        return pd.DataFrame(columns=["event_id", "target_raw", *OUTPUT_SCORE_COLS])
    return pd.concat(rows, ignore_index=True)


def evaluate_prediction_frame(df_pred: pd.DataFrame) -> dict:
    labeled = df_pred["target_raw"].isin([2, 3]).values
    ry_mask = df_pred["target_raw"].isin([2, 3]).values
    red_true = (df_pred.loc[labeled, "target_raw"].values == 3).astype(np.int8)
    susp_true = np.isin(df_pred.loc[labeled, "target_raw"].values, [2, 3]).astype(np.int8)
    ry_true = (df_pred.loc[ry_mask, "target_raw"].values == 3).astype(np.int8)
    return {
        "final_ap": safe_ap(red_true, df_pred.loc[labeled, "predict_final"].values.astype(np.float32)),
        "red_ap": safe_ap(red_true, df_pred.loc[labeled, "predict_red_main"].values.astype(np.float32)),
        "suspicious_ap": safe_ap(susp_true, df_pred.loc[labeled, "predict_suspicious"].values.astype(np.float32)),
        "ry_ap": safe_ap(ry_true, df_pred.loc[ry_mask, "predict_red_given_suspicious"].values.astype(np.float32)),
    }


def train_model(
    train_ds: TabularDataset,
    valid_ds: Optional[TabularDataset],
    cat_cardinalities: Dict[str, int],
    cfg: Config,
    device: torch.device,
    logger: logging.Logger,
    stage_name: str,
    max_epochs: int,
) -> Tuple[nn.Module, dict]:
    batch_size = cfg.batch_size_gpu if device.type == "cuda" else cfg.batch_size_cpu
    model = MultiTaskTabularNet(
        cat_cardinalities=cat_cardinalities,
        num_dim=train_ds.num_array.shape[1],
        hidden_dim=cfg.hidden_dim,
        dropout=cfg.dropout,
        emb_dim_cap=cfg.emb_dim_cap,
        multitask_inference_blend=cfg.multitask_inference_blend,
    ).to(device)

    train_loader = make_loader(train_ds, batch_size=batch_size, shuffle=True, device=device)
    valid_loader = make_loader(valid_ds, batch_size=batch_size, shuffle=False, device=device) if valid_ds is not None else None

    pos_red = compute_pos_weight(train_ds.red)
    pos_susp = compute_pos_weight(train_ds.suspicious)
    ry_train = train_ds.ry[train_ds.ry_mask > 0]
    pos_ry = compute_pos_weight(ry_train) if len(ry_train) else 1.0

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    best_state = None
    best_metric = -1.0
    best_epoch = 0
    bad_epochs = 0
    history: List[dict] = []

    logger.info("[%s] pos_weight_red=%.4f pos_weight_susp=%.4f pos_weight_ry=%.4f", stage_name, pos_red, pos_susp, pos_ry)

    for epoch in range(1, max_epochs + 1):
        model.train()
        total_loss = 0.0
        total_rows = 0
        for batch in train_loader:
            cats = batch["cats"].to(device, non_blocking=True)
            nums = batch["nums"].to(device, non_blocking=True)
            red = batch["red"].to(device, non_blocking=True)
            suspicious = batch["suspicious"].to(device, non_blocking=True)
            ry = batch["ry"].to(device, non_blocking=True)
            ry_mask = batch["ry_mask"].to(device, non_blocking=True)
            sample_weight = batch["sample_weight"].to(device, non_blocking=True)

            out = model(cats, nums)

            red_loss = F.binary_cross_entropy_with_logits(out["red_logits"], red, reduction="none", pos_weight=torch.tensor(pos_red, device=device))
            red_loss = (red_loss * sample_weight).mean()

            susp_loss = F.binary_cross_entropy_with_logits(out["suspicious_logits"], suspicious, reduction="none", pos_weight=torch.tensor(pos_susp, device=device))
            susp_loss = (susp_loss * sample_weight).mean()

            ry_raw = F.binary_cross_entropy_with_logits(out["ry_logits"], ry, reduction="none", pos_weight=torch.tensor(pos_ry, device=device))
            ry_loss = ((ry_raw * ry_mask) * sample_weight).sum() / torch.clamp((ry_mask * sample_weight).sum(), min=1.0)

            loss = red_loss + cfg.aux_loss_weight_suspicious * susp_loss + cfg.aux_loss_weight_red_yellow * ry_loss

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            bs = cats.size(0)
            total_rows += bs
            total_loss += float(loss.detach().cpu()) * bs

        epoch_info = {"epoch": epoch, "train_loss": total_loss / max(total_rows, 1)}
        if valid_loader is not None:
            valid_pred = predict_dataset(model, valid_loader, device)
            metrics = evaluate_prediction_frame(valid_pred)
            epoch_info.update({f"valid_{k}": v for k, v in metrics.items()})
            selection_metric = metrics.get("final_ap")
            logger.info("[%s] epoch=%d loss=%.6f valid_final_ap=%s valid_susp_ap=%s valid_ry_ap=%s",
                        stage_name, epoch, epoch_info["train_loss"],
                        "nan" if selection_metric is None or np.isnan(selection_metric) else f"{selection_metric:.6f}",
                        "nan" if np.isnan(metrics["suspicious_ap"]) else f"{metrics['suspicious_ap']:.6f}",
                        "nan" if np.isnan(metrics["ry_ap"]) else f"{metrics['ry_ap']:.6f}")
            if selection_metric is not None and not np.isnan(selection_metric) and selection_metric > best_metric:
                best_metric = float(selection_metric)
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                bad_epochs = 0
            else:
                bad_epochs += 1
                if bad_epochs >= cfg.patience:
                    logger.info("[%s] early stop at epoch %d", stage_name, epoch)
                    break
        else:
            logger.info("[%s] epoch=%d loss=%.6f", stage_name, epoch, epoch_info["train_loss"])
            best_epoch = epoch
            best_metric = float("nan")
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        history.append(epoch_info)

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, {
        "best_epoch": int(best_epoch),
        "best_metric": None if np.isnan(best_metric) else float(best_metric),
        "history": history,
        "pos_weight_red": float(pos_red),
        "pos_weight_suspicious": float(pos_susp),
        "pos_weight_ry": float(pos_ry),
    }


# -----------------------------------------------------------------------------
# Pseudolabeling
# -----------------------------------------------------------------------------

def select_pseudolabels(scored_df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    if scored_df.empty:
        return pd.DataFrame()

    df = scored_df.copy()
    red_mask = (
        (df["predict_final"] >= cfg.pseudo_red_min)
        & (df["predict_suspicious"] >= cfg.pseudo_susp_red_min)
        & (df["predict_red_given_suspicious"] >= cfg.pseudo_ry_red_min)
    )
    red = df.loc[red_mask].copy()
    if not red.empty:
        red["pseudo_target_raw"] = 3
        red["pseudo_weight"] = cfg.pseudo_weight_red * (
            0.5 + 0.5 * ((red["predict_final"] - cfg.pseudo_red_min) / max(1e-6, 1.0 - cfg.pseudo_red_min)).clip(0, 1)
        )
        red["pseudo_conf"] = red["predict_final"] * red["predict_suspicious"] * red["predict_red_given_suspicious"]
        red = red.sort_values(["pseudo_conf", "predict_final"], ascending=False).head(cfg.pseudo_max_red)

    taken = set(red["event_id"].tolist()) if not red.empty else set()

    yellow_mask = (
        (df["predict_suspicious"] >= cfg.pseudo_yellow_susp_min)
        & (df["predict_red_given_suspicious"] <= cfg.pseudo_yellow_ry_max)
        & (df["predict_red_main"] <= cfg.pseudo_yellow_red_max)
        & (~df["event_id"].isin(taken))
    )
    yellow = df.loc[yellow_mask].copy()
    if not yellow.empty:
        yellow["pseudo_target_raw"] = 2
        yellow["pseudo_weight"] = cfg.pseudo_weight_yellow * (
            0.5 + 0.5 * ((yellow["predict_suspicious"] - cfg.pseudo_yellow_susp_min) / max(1e-6, 1.0 - cfg.pseudo_yellow_susp_min)).clip(0, 1)
        )
        yellow["pseudo_conf"] = yellow["predict_suspicious"] * (1.0 - yellow["predict_red_given_suspicious"]) * (1.0 - yellow["predict_red_main"])
        yellow = yellow.sort_values(["pseudo_conf", "predict_suspicious"], ascending=False).head(cfg.pseudo_max_yellow)

    taken.update(yellow["event_id"].tolist() if not yellow.empty else [])
    green_mask = (
        (df["predict_final"] <= cfg.pseudo_green_max)
        & (df["predict_suspicious"] <= cfg.pseudo_susp_green_max)
        & (~df["event_id"].isin(taken))
    )
    green = df.loc[green_mask].copy()
    if not green.empty:
        green["pseudo_target_raw"] = 1
        green["pseudo_weight"] = cfg.pseudo_weight_green * (
            0.5 + 0.5 * ((cfg.pseudo_green_max - green["predict_final"]) / max(1e-6, cfg.pseudo_green_max)).clip(0, 1)
        )
        green["pseudo_conf"] = (1.0 - green["predict_final"]) * (1.0 - green["predict_suspicious"])
        green = green.sort_values(["predict_final", "predict_suspicious"], ascending=True).head(cfg.pseudo_max_green)

    out = pd.concat([red, yellow, green], ignore_index=True)
    if out.empty:
        return out
    out["sample_weight"] = out["pseudo_weight"].astype(np.float32)
    out["target_raw"] = out["pseudo_target_raw"].astype(np.uint8)
    out["target_bin_red"] = (out["target_raw"] == 3).astype(np.int8)
    out["target_bin_suspicious"] = out["target_raw"].isin([2, 3]).astype(np.int8)
    out["target_bin_ry"] = (out["target_raw"] == 3).astype(np.int8)
    out["ry_labeled_mask"] = out["target_raw"].isin([2, 3]).astype(np.int8)
    out["is_train"] = True
    out["is_pretest"] = False
    out["is_test"] = False
    out["train_keep"] = True
    return out


# -----------------------------------------------------------------------------
# Helpers to materialize subsets / buckets
# -----------------------------------------------------------------------------

def collect_train_valid_df(feature_lf: pl.LazyFrame, cfg: Config, logger: logging.Logger) -> pd.DataFrame:
    event_hash = (pl.col("event_id") % 9973).cast(pl.Int64)
    green = pl.col("target_raw") == 1
    recent_green = green & (pl.col("event_dttm") >= pl.lit(cfg.neg_sample_border_ts.to_pydatetime()))
    old_green = green & (pl.col("event_dttm") < pl.lit(cfg.neg_sample_border_ts.to_pydatetime()))
    keep_green = (
        (recent_green & ((event_hash % max(cfg.neg_sample_mod_recent, 1)) == 0))
        | (old_green & ((event_hash % max(cfg.neg_sample_mod_old, 1)) == 0))
    )
    lf = feature_lf.filter((pl.col("dataset") == TRAIN_DATASET_ID) & ((~green) | keep_green))
    df = lf.collect().to_pandas()
    df = add_targets_and_sampling(df, cfg)
    df = df.loc[df["train_keep"]].reset_index(drop=True)
    logger.info("Collected train sampled dataframe shape=%s", df.shape)
    return df


def iterate_bucket_dataset_frames(feature_lf: pl.LazyFrame, dataset_id: int, cfg: Config, logger: logging.Logger) -> Iterable[pd.DataFrame]:
    for bucket in range(cfg.infer_customer_buckets):
        bucket_df = (
            feature_lf
            .filter((pl.col("dataset") == dataset_id) & ((pl.col("customer_id") % cfg.infer_customer_buckets) == bucket))
            .collect()
            .to_pandas()
        )
        if bucket_df.empty:
            continue
        bucket_df = add_targets_and_sampling(bucket_df, cfg)
        logger.info("Collected dataset=%d bucket=%d/%d shape=%s", dataset_id, bucket + 1, cfg.infer_customer_buckets, bucket_df.shape)
        yield bucket_df


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def build_dataset_from_df(df: pd.DataFrame, cat_encoder: CategoryEncoder, scaler: NumericScaler) -> TabularDataset:
    cat_array = cat_encoder.transform(df)
    num_array = scaler.transform(df)
    return TabularDataset(
        cat_array=cat_array,
        num_array=num_array,
        red=df["target_bin_red"].values,
        suspicious=df["target_bin_suspicious"].values,
        ry=df["target_bin_ry"].values,
        ry_mask=df["ry_labeled_mask"].values,
        sample_weight=df["sample_weight"].values.astype(np.float32),
        event_id=df["event_id"].values,
        target_raw=df["target_raw"].values,
    )


def score_frame(df: pd.DataFrame, cat_encoder: CategoryEncoder, scaler: NumericScaler, model: nn.Module, cfg: Config, device: torch.device) -> pd.DataFrame:
    ds = build_dataset_from_df(df, cat_encoder, scaler)
    loader = make_loader(ds, cfg.batch_size_gpu if device.type == "cuda" else cfg.batch_size_cpu, shuffle=False, device=device)
    pred = predict_dataset(model, loader, device)
    meta_cols = ["event_id", "customer_id", "event_dttm", "dataset", "target_raw", *TOP_CAT_COLS, *TOP_NUM_COLS, "same_event_desc_prev_count_log", "same_mcc_prev_count_log", "same_channel_prev_count_log"]
    pred = pred.merge(df[meta_cols], on=["event_id", "target_raw"], how="left")
    return pred


def main() -> None:
    cfg = parse_args()
    logger = setup_logger(cfg.output_dir)
    set_seed(cfg.random_state)
    torch.set_num_threads(cfg.threads)
    device = torch.device("cuda" if cfg.gpu and torch.cuda.is_available() else "cpu")

    logger.info("Device: %s", device)
    logger.info("Config:\n%s", json.dumps(asdict(cfg), ensure_ascii=False, indent=2, default=str))
    save_json(cfg.output_dir / "run_config.json", asdict(cfg))
    save_json(cfg.output_dir / "selected_top30_features.json", {"cat_cols": TOP_CAT_COLS, "num_cols": TOP_NUM_COLS})

    feature_lf = build_feature_lazyframe(cfg.input_path)

    # Honest stage: train/valid on labeled train period.
    train_valid_df = collect_train_valid_df(feature_lf, cfg, logger)
    train_mask = train_valid_df["event_dttm"] < cfg.val_start_ts
    valid_mask = train_valid_df["event_dttm"] >= cfg.val_start_ts

    honest_train_df = train_valid_df.loc[train_mask].reset_index(drop=True)
    honest_valid_df = train_valid_df.loc[valid_mask].reset_index(drop=True)

    cat_encoder = CategoryEncoder(TOP_CAT_COLS)
    scaler = NumericScaler(TOP_NUM_COLS)
    cat_encoder.fit(honest_train_df)
    scaler.fit(honest_train_df)

    honest_train_ds = build_dataset_from_df(honest_train_df, cat_encoder, scaler)
    honest_valid_ds = build_dataset_from_df(honest_valid_df, cat_encoder, scaler)

    honest_model, honest_info = train_model(
        train_ds=honest_train_ds,
        valid_ds=honest_valid_ds,
        cat_cardinalities=cat_encoder.total_cardinalities,
        cfg=cfg,
        device=device,
        logger=logger,
        stage_name="honest",
        max_epochs=cfg.max_epochs_honest,
    )

    honest_valid_loader = make_loader(honest_valid_ds, cfg.batch_size_gpu if device.type == "cuda" else cfg.batch_size_cpu, shuffle=False, device=device)
    honest_valid_pred = predict_dataset(honest_model, honest_valid_loader, device)
    honest_valid_pred = honest_valid_pred.merge(honest_valid_df[["event_id", "customer_id", "event_dttm", "dataset"]], on="event_id", how="left")
    honest_valid_metrics = evaluate_prediction_frame(honest_valid_pred)
    honest_valid_pred.to_parquet(cfg.output_dir / "valid_predictions_honest.parquet", index=False)
    logger.info("Honest valid metrics: %s", honest_valid_metrics)

    # Pretest scoring and pseudolabel selection.
    pseudo_frames: List[pd.DataFrame] = []
    pretest_scored_chunks: List[pd.DataFrame] = []
    if cfg.pseudo_enabled:
        for bucket_df in iterate_bucket_dataset_frames(feature_lf, PRETEST_DATASET_ID, cfg, logger):
            scored = score_frame(bucket_df, cat_encoder, scaler, honest_model, cfg, device)
            pretest_scored_chunks.append(scored[["event_id", "target_raw", *OUTPUT_SCORE_COLS]])
            pseudo_frames.append(select_pseudolabels(scored, cfg))
            del bucket_df, scored
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
        pretest_scored_df = pd.concat(pretest_scored_chunks, ignore_index=True) if pretest_scored_chunks else pd.DataFrame(columns=["event_id", "target_raw", *OUTPUT_SCORE_COLS])
        pretest_scored_df.to_parquet(cfg.output_dir / "pretest_predictions_honest.parquet", index=False)
        pseudo_df = pd.concat(pseudo_frames, ignore_index=True) if pseudo_frames else pd.DataFrame()
        if not pseudo_df.empty:
            pseudo_df = pseudo_df.drop_duplicates(subset=["event_id"], keep="first").sort_values(["event_dttm", "event_id"]).reset_index(drop=True)
            pseudo_df.to_parquet(cfg.output_dir / "pseudo_selected.parquet", index=False)
        logger.info("Pseudo selected rows=%d", 0 if pseudo_df.empty else len(pseudo_df))
    else:
        pseudo_df = pd.DataFrame()
        pretest_scored_df = pd.DataFrame(columns=["event_id", "target_raw", *OUTPUT_SCORE_COLS])

    # Final stage: full train + pseudolabels.
    final_train_df = train_valid_df.copy()
    if not pseudo_df.empty:
        final_train_df = pd.concat([final_train_df, pseudo_df[final_train_df.columns]], ignore_index=True)
    final_train_df = final_train_df.loc[final_train_df["train_keep"]].reset_index(drop=True)

    final_cat_encoder = CategoryEncoder(TOP_CAT_COLS)
    final_scaler = NumericScaler(TOP_NUM_COLS)
    final_cat_encoder.fit(final_train_df)
    final_scaler.fit(final_train_df)
    final_train_ds = build_dataset_from_df(final_train_df, final_cat_encoder, final_scaler)

    final_model, final_info = train_model(
        train_ds=final_train_ds,
        valid_ds=None,
        cat_cardinalities=final_cat_encoder.total_cardinalities,
        cfg=cfg,
        device=device,
        logger=logger,
        stage_name="final",
        max_epochs=cfg.max_epochs_final,
    )

    # Score test bucket-wise with final model.
    test_pred_chunks: List[pd.DataFrame] = []
    for bucket_df in iterate_bucket_dataset_frames(feature_lf, TEST_DATASET_ID, cfg, logger):
        scored = score_frame(bucket_df, final_cat_encoder, final_scaler, final_model, cfg, device)
        test_pred_chunks.append(scored[["event_id", *OUTPUT_SCORE_COLS]])
        del bucket_df, scored
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    test_pred_df = pd.concat(test_pred_chunks, ignore_index=True) if test_pred_chunks else pd.DataFrame(columns=["event_id", *OUTPUT_SCORE_COLS])
    test_pred_df = test_pred_df.sort_values("event_id").reset_index(drop=True)
    test_pred_df.to_parquet(cfg.output_dir / "test_predictions_final.parquet", index=False)

    # Optional: score pretest with final model too for diagnostics.
    pretest_final_chunks: List[pd.DataFrame] = []
    for bucket_df in iterate_bucket_dataset_frames(feature_lf, PRETEST_DATASET_ID, cfg, logger):
        scored = score_frame(bucket_df, final_cat_encoder, final_scaler, final_model, cfg, device)
        pretest_final_chunks.append(scored[["event_id", "target_raw", *OUTPUT_SCORE_COLS]])
        del bucket_df, scored
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    pretest_final_df = pd.concat(pretest_final_chunks, ignore_index=True) if pretest_final_chunks else pd.DataFrame(columns=["event_id", "target_raw", *OUTPUT_SCORE_COLS])
    pretest_final_df.to_parquet(cfg.output_dir / "pretest_predictions_final.parquet", index=False)

    metrics_payload = {
        "honest": {**honest_info, "valid_metrics": honest_valid_metrics},
        "final": final_info,
        "pseudolabeling": {
            "enabled": bool(cfg.pseudo_enabled),
            "selected_total": int(len(pseudo_df)) if not pseudo_df.empty else 0,
            "selected_red": int((pseudo_df["target_raw"] == 3).sum()) if not pseudo_df.empty else 0,
            "selected_yellow": int((pseudo_df["target_raw"] == 2).sum()) if not pseudo_df.empty else 0,
            "selected_green": int((pseudo_df["target_raw"] == 1).sum()) if not pseudo_df.empty else 0,
        },
        "selected_feature_counts": {"cat": len(TOP_CAT_COLS), "num": len(TOP_NUM_COLS), "total": len(TOP_CAT_COLS) + len(TOP_NUM_COLS)},
        "selected_features": {"cat_cols": TOP_CAT_COLS, "num_cols": TOP_NUM_COLS},
        "dataset_shapes": {
            "train_valid_sampled": list(train_valid_df.shape),
            "honest_train": list(honest_train_df.shape),
            "honest_valid": list(honest_valid_df.shape),
            "final_train": list(final_train_df.shape),
        },
    }
    save_json(cfg.output_dir / "metrics.json", metrics_payload)

    logger.info("Done. Outputs are in %s", cfg.output_dir)


if __name__ == "__main__":
    main()
