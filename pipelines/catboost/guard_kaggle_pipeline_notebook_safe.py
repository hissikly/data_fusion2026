#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Kaggle-ready pipeline for Data Fusion Contest 2026 / Task 1 "Страж".

Design goals
------------
- Causal, time-aware feature engineering.
- Deduplicate pretest/test with TEST priority.
- Keep memory usage realistic for Kaggle (2xT4, 32 GB RAM).
- Use several complementary CatBoost experts.
- Add a compact GPU sequence model over lagged history tokens.
- Train a proper meta-model on out-of-fold predictions.

Key ideas implemented
---------------------
1) strict customer-time sorting
2) TEST-priority dedup by (customer_id, event_id)
3) missingness + language/device/profile features
4) novelty / profile deviation features
5) exact customer activity windows (1h, 1d, 7d)
6) hard-negative aware green sampling
7) multiple experts:
   - main red vs rest
   - recent red vs rest
   - suspicious (red+yellow) vs green
   - red vs yellow
8) compact sequence model on lagged categorical/numeric history
9) meta CatBoost trained on OOF predictions

Notes
-----
- The script assumes the same source filenames as in the user's notebook.
- All heavy operations are chunked by train part and cached to parquet.
- Priors are computed on sampled train rows for memory/runtime stability.
- The sequence model uses lagged tokens already materialized in the tabular table,
  so it does not need a second raw-history pass.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import polars as pl
import torch
import torch.nn as nn
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader, Dataset

warnings.filterwarnings("ignore")
pl.Config.set_tbl_rows(12)
pl.Config.set_tbl_cols(200)


# ============================================================
# Configuration
# ============================================================
@dataclass
class Config:
    data_dir: Path
    cache_dir: Path
    output_dir: Path

    random_seed: int = 42
    use_gpu: bool = True
    catboost_devices: str = "0"
    seq_device: str = "cuda:1"

    force_rebuild_features: bool = False
    force_rebuild_test_shards: bool = False

    # Negative sampling
    neg_sample_recent_mod: int = 8
    neg_sample_old_mod: int = 24
    neg_sample_border: str = "2025-04-01 00:00:00"
    recent_border: str = "2025-02-01 00:00:00"

    # Folds for stacking (2 folds by default to stay Kaggle-friendly)
    fold_starts: Tuple[str, ...] = (
        "2025-04-10 00:00:00",
        "2025-05-01 00:00:00",
    )

    # Sequence model
    max_lag: int = 8
    train_seq: bool = True
    seq_max_train_rows: int = 1_400_000
    seq_batch_size: int = 4096
    seq_epochs: int = 4
    seq_lr: float = 2e-3
    seq_weight_decay: float = 1e-5
    seq_hidden_dim: int = 128
    seq_dropout: float = 0.10

    # CatBoost
    cb_iterations: int = 3200
    cb_learning_rate: float = 0.05
    cb_depth: int = 8
    cb_od_wait: int = 200

    # Final training
    retrain_full: bool = True

    # Misc
    save_model_artifacts: bool = False


BASE_COLS = [
    "customer_id",
    "event_id",
    "event_dttm",
    "event_type_nm",
    "event_desc",
    "channel_indicator_type",
    "channel_indicator_sub_type",
    "operaton_amt",
    "currency_iso_cd",
    "mcc_code",
    "pos_cd",
    "accept_language",
    "browser_language",
    "timezone",
    "session_id",
    "operating_system_type",
    "battery",
    "device_system_version",
    "screen_size",
    "developer_tools",
    "phone_voip_call_state",
    "web_rdp_connection",
    "compromised",
]

META_COLS = [
    "event_id",
    "period",
    "event_ts",
    "is_train_sample",
    "is_test",
    "train_target_raw",
    "target_bin",
    "hard_green",
]

PAIR_PRIOR_SPECS = [
    ("event_desc", "channel_indicator_sub_type"),
    ("event_type_nm", "mcc_code_i"),
    ("timezone", "accept_lang_id"),
    ("event_desc", "timezone"),
]

SINGLE_PRIOR_KEYS = [
    "event_desc",
    "mcc_code_i",
    "timezone",
    "operating_system_type",
    "channel_indicator_sub_type",
    "event_type_nm",
    "pos_cd",
    "accept_lang_id",
    "browser_lang_id",
    "device_profile_id",
]


# ============================================================
# General utilities
# ============================================================
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_dirs(cfg: Config) -> None:
    cfg.cache_dir.mkdir(parents=True, exist_ok=True)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)


def sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -40, 40)
    return 1.0 / (1.0 + np.exp(-x))


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-8, 1 - 1e-8)
    return np.log(p / (1 - p))


def ap_score(y_true: np.ndarray, raw_pred: np.ndarray) -> float:
    return float(average_precision_score(y_true, raw_pred))


# ============================================================
# Lazy readers / preprocessing helpers
# ============================================================
def labels_lazy(cfg: Config) -> pl.LazyFrame:
    return pl.scan_parquet(cfg.data_dir / "train_labels.parquet")


def parse_event_ts_expr() -> pl.Expr:
    return pl.col("event_dttm").str.strptime(
        pl.Datetime, format="%Y-%m-%d %H:%M:%S", strict=False
    )


def normalize_lang_expr(col_name: str, out_name: str) -> pl.Expr:
    return (
        pl.col(col_name)
        .cast(pl.Utf8, strict=False)
        .str.to_lowercase()
        .str.extract(r"([a-z]{2})", 1)
        .fill_null("na")
        .alias(out_name)
    )


def build_test_customer_shard(cfg: Config, part_id: int) -> Tuple[Path, Path]:
    """Create per-part pretest/test shards filtered by train customers to reduce memory."""
    out_pretest = cfg.cache_dir / f"pretest_part_{part_id}.parquet"
    out_test = cfg.cache_dir / f"test_part_{part_id}.parquet"
    if (
        out_pretest.exists()
        and out_test.exists()
        and (not cfg.force_rebuild_test_shards)
    ):
        return out_pretest, out_test

    custs = (
        pl.scan_parquet(cfg.data_dir / f"pretrain_part_{part_id}.parquet")
        .select("customer_id")
        .unique()
    )

    pretest = (
        pl.scan_parquet(cfg.data_dir / "pretest.parquet")
        .select(BASE_COLS)
        .join(custs, on="customer_id", how="inner")
        .collect()
    )
    test = (
        pl.scan_parquet(cfg.data_dir / "test.parquet")
        .select(BASE_COLS)
        .join(custs, on="customer_id", how="inner")
        .collect()
    )
    pretest.write_parquet(out_pretest, compression="zstd")
    test.write_parquet(out_test, compression="zstd")
    del pretest, test
    gc.collect()
    return out_pretest, out_test


# ============================================================
# Feature engineering
# ============================================================
def _read_periods_for_part(cfg: Config, part_id: int) -> pl.DataFrame:
    pretest_path, test_path = build_test_customer_shard(cfg, part_id)

    pretrain = (
        pl.read_parquet(cfg.data_dir / f"pretrain_part_{part_id}.parquet", columns=BASE_COLS)
        .with_columns(pl.lit("pretrain").alias("period"), pl.lit(3).alias("period_priority"))
    )
    train = (
        pl.read_parquet(cfg.data_dir / f"train_part_{part_id}.parquet", columns=BASE_COLS)
        .with_columns(pl.lit("train").alias("period"), pl.lit(2).alias("period_priority"))
    )
    pretest = (
        pl.read_parquet(pretest_path)
        .with_columns(pl.lit("pretest").alias("period"), pl.lit(1).alias("period_priority"))
    )
    test = (
        pl.read_parquet(test_path)
        .with_columns(pl.lit("test").alias("period"), pl.lit(0).alias("period_priority"))
    )

    # extra cleanup inside pretest: exact dup by customer/event/time
    pretest = pretest.unique(subset=["customer_id", "event_id", "event_dttm"], keep="first")

    df = pl.concat([pretrain, train, pretest, test], how="vertical_relaxed")

    # TEST-priority dedup by customer_id, event_id
    df = (
        df.with_columns(parse_event_ts_expr().alias("event_ts"))
        .sort(["customer_id", "event_id", "period_priority", "event_ts"])
        .unique(subset=["customer_id", "event_id"], keep="first")
        .drop("period_priority")
        .sort(["customer_id", "event_ts", "event_id"])
    )
    return df


def _add_base_parsed_columns(df: pl.DataFrame) -> pl.DataFrame:
    df = df.with_columns(
        [
            pl.col("operaton_amt").cast(pl.Float32).fill_null(0.0).alias("amt"),
            pl.col("session_id").cast(pl.Int64, strict=False).fill_null(-1).alias("session_id"),
            pl.col("event_type_nm").cast(pl.Int32, strict=False).fill_null(-1).alias("event_type_nm"),
            pl.col("event_desc").cast(pl.Int32, strict=False).fill_null(-1).alias("event_desc"),
            pl.col("channel_indicator_type").cast(pl.Int16, strict=False).fill_null(-1).alias("channel_indicator_type"),
            pl.col("channel_indicator_sub_type").cast(pl.Int16, strict=False).fill_null(-1).alias("channel_indicator_sub_type"),
            pl.col("currency_iso_cd").cast(pl.Int16, strict=False).fill_null(-1).alias("currency_iso_cd"),
            pl.col("pos_cd").cast(pl.Int16, strict=False).fill_null(-1).alias("pos_cd"),
            pl.col("timezone").cast(pl.Int32, strict=False).fill_null(-1).alias("timezone"),
            pl.col("operating_system_type").cast(pl.Int16, strict=False).fill_null(-1).alias("operating_system_type"),
            pl.col("phone_voip_call_state").cast(pl.Int8, strict=False).fill_null(-1).alias("phone_voip_call_state"),
            pl.col("web_rdp_connection").cast(pl.Int8, strict=False).fill_null(-1).alias("web_rdp_connection"),
            pl.col("mcc_code").cast(pl.Int32, strict=False).fill_null(-1).alias("mcc_code_i"),
            pl.col("battery").str.extract(r"(\d{1,3})", 1).cast(pl.Int16, strict=False).fill_null(-1).alias("battery_pct"),
            pl.col("device_system_version").str.extract(r"^(\d+)", 1).cast(pl.Int16, strict=False).fill_null(-1).alias("os_ver_major"),
            pl.col("screen_size").str.extract(r"^(\d+)", 1).cast(pl.Int16, strict=False).fill_null(-1).alias("screen_w"),
            pl.col("screen_size").str.extract(r"x(\d+)$", 1).cast(pl.Int16, strict=False).fill_null(-1).alias("screen_h"),
            pl.col("developer_tools").cast(pl.Int8, strict=False).fill_null(-1).alias("developer_tools_i"),
            pl.col("compromised").cast(pl.Int8, strict=False).fill_null(-1).alias("compromised_i"),
            normalize_lang_expr("accept_language", "accept_lang_raw"),
            normalize_lang_expr("browser_language", "browser_lang_raw"),
        ]
    )

    df = df.with_columns(
        [
            (pl.col("accept_lang_raw").hash(seed=101) % 4093).cast(pl.Int16).fill_null(0).alias("accept_lang_id"),
            (pl.col("browser_lang_raw").hash(seed=103) % 4093).cast(pl.Int16).fill_null(0).alias("browser_lang_id"),
        ]
    )

    df = df.with_columns(
        [
            pl.col("operaton_amt").is_null().cast(pl.Int8).alias("amt_missing"),
            pl.col("mcc_code").is_null().cast(pl.Int8).alias("mcc_missing"),
            pl.col("session_id").eq(-1).cast(pl.Int8).alias("session_missing"),
            pl.col("timezone").eq(-1).cast(pl.Int8).alias("timezone_missing"),
            pl.col("battery_pct").eq(-1).cast(pl.Int8).alias("battery_missing"),
            pl.col("os_ver_major").eq(-1).cast(pl.Int8).alias("os_ver_missing"),
            ((pl.col("screen_w") <= 0) | (pl.col("screen_h") <= 0)).cast(pl.Int8).alias("screen_missing"),
            pl.col("accept_lang_raw").eq("na").cast(pl.Int8).alias("accept_lang_missing"),
            pl.col("browser_lang_raw").eq("na").cast(pl.Int8).alias("browser_lang_missing"),
        ]
    )

    df = df.with_columns(
        [
            pl.col("amt").abs().log1p().cast(pl.Float32).alias("amt_log_abs"),
            (pl.col("amt") < 0).cast(pl.Int8).alias("amt_is_negative"),
            pl.col("event_ts").dt.hour().cast(pl.Int8).alias("hour"),
            pl.col("event_ts").dt.weekday().cast(pl.Int8).alias("weekday"),
            pl.col("event_ts").dt.day().cast(pl.Int8).alias("day"),
            pl.col("event_ts").dt.month().cast(pl.Int8).alias("month"),
            (pl.col("event_ts").dt.weekday() >= 5).cast(pl.Int8).alias("is_weekend"),
            (pl.col("event_ts").dt.epoch("s") // 86400).cast(pl.Int32).alias("event_day_number"),
            pl.col("event_ts").dt.date().alias("event_date"),
            (pl.col("screen_w").cast(pl.Int32) * pl.col("screen_h").cast(pl.Int32)).cast(pl.Int32).alias("screen_pixels"),
            pl.when((pl.col("screen_h") > 0) & (pl.col("screen_w") > 0))
            .then(pl.col("screen_w").cast(pl.Float32) / pl.col("screen_h").cast(pl.Float32))
            .otherwise(0.0)
            .cast(pl.Float32)
            .alias("screen_ratio"),
        ]
    )

    df = df.with_columns(
        [
            (
                pl.struct(
                    [
                        pl.col("operating_system_type"),
                        pl.col("os_ver_major"),
                        pl.col("screen_w"),
                        pl.col("screen_h"),
                        pl.col("developer_tools_i"),
                        pl.col("compromised_i"),
                    ]
                )
                .hash(seed=13)
                .cast(pl.UInt64)
                % pl.lit(2**31 - 1, dtype=pl.UInt64)
            )
            .cast(pl.Int32)
            .alias("device_profile_id")
        ]
    )
    return df


def _add_sequential_features(df: pl.DataFrame, max_lag: int) -> pl.DataFrame:
    df = df.with_columns(
        [
            pl.cum_count("event_id").over("customer_id").cast(pl.Int32).alias("cust_event_idx"),
            pl.col("amt").cum_sum().over("customer_id").cast(pl.Float64).alias("cust_cum_amt"),
            (pl.col("amt") * pl.col("amt")).cum_sum().over("customer_id").cast(pl.Float64).alias("cust_cum_amt_sq"),
            pl.col("event_ts").shift(1).over("customer_id").alias("prev_event_ts"),
            pl.col("amt").shift(1).over("customer_id").alias("prev_amt"),
            (pl.cum_count("event_id").over(["customer_id", "event_type_nm"]) - 1).cast(pl.Int32).alias("cnt_prev_same_type"),
            (pl.cum_count("event_id").over(["customer_id", "event_desc"]) - 1).cast(pl.Int32).alias("cnt_prev_same_desc"),
            (pl.cum_count("event_id").over(["customer_id", "mcc_code_i"]) - 1).cast(pl.Int32).alias("cnt_prev_same_mcc"),
            (pl.cum_count("event_id").over(["customer_id", "channel_indicator_sub_type"]) - 1).cast(pl.Int32).alias("cnt_prev_same_subtype"),
            (pl.cum_count("event_id").over(["customer_id", "session_id"]) - 1).cast(pl.Int32).alias("cnt_prev_same_session"),
            (pl.cum_count("event_id").over(["customer_id", "timezone"]) - 1).cast(pl.Int32).alias("cnt_prev_same_timezone"),
            (pl.cum_count("event_id").over(["customer_id", "device_profile_id"]) - 1).cast(pl.Int32).alias("cnt_prev_same_device"),
            (pl.cum_count("event_id").over(["customer_id", "accept_lang_id"]) - 1).cast(pl.Int32).alias("cnt_prev_same_accept_lang"),
            pl.col("event_ts").shift(1).over(["customer_id", "event_type_nm"]).alias("prev_same_type_ts"),
            pl.col("event_ts").shift(1).over(["customer_id", "event_desc"]).alias("prev_same_desc_ts"),
            pl.col("event_ts").shift(1).over(["customer_id", "session_id"]).alias("prev_same_session_ts"),
            pl.col("event_ts").shift(1).over(["customer_id", "timezone"]).alias("prev_same_timezone_ts"),
            pl.col("event_ts").shift(1).over(["customer_id", "device_profile_id"]).alias("prev_same_device_ts"),
            pl.col("event_ts").shift(1).over(["customer_id", "accept_lang_id"]).alias("prev_same_accept_lang_ts"),
        ]
    )

    df = df.with_columns(
        [
            (pl.col("cust_event_idx") - 1).cast(pl.Int32).alias("cust_prev_events"),
            (pl.col("cust_cum_amt") - pl.col("amt")).cast(pl.Float64).alias("cust_prev_cum_amt"),
            pl.when(pl.col("cust_event_idx") > 1)
            .then((pl.col("cust_cum_amt") - pl.col("amt")) / (pl.col("cust_event_idx") - 1))
            .otherwise(0.0)
            .cast(pl.Float32)
            .alias("cust_prev_amt_mean"),
            pl.when(pl.col("prev_event_ts").is_not_null())
            .then((pl.col("event_ts") - pl.col("prev_event_ts")).dt.total_seconds())
            .otherwise(-1)
            .cast(pl.Int32)
            .alias("sec_since_prev_event"),
            (pl.col("amt") - pl.col("prev_amt").fill_null(0.0)).cast(pl.Float32).alias("amt_delta_prev"),
            pl.when(pl.col("prev_same_type_ts").is_not_null())
            .then((pl.col("event_ts") - pl.col("prev_same_type_ts")).dt.total_seconds())
            .otherwise(-1)
            .cast(pl.Int32)
            .alias("sec_since_prev_same_type"),
            pl.when(pl.col("prev_same_desc_ts").is_not_null())
            .then((pl.col("event_ts") - pl.col("prev_same_desc_ts")).dt.total_seconds())
            .otherwise(-1)
            .cast(pl.Int32)
            .alias("sec_since_prev_same_desc"),
            pl.when(pl.col("prev_same_session_ts").is_not_null())
            .then((pl.col("event_ts") - pl.col("prev_same_session_ts")).dt.total_seconds())
            .otherwise(-1)
            .cast(pl.Int32)
            .alias("sec_since_prev_same_session"),
            pl.when(pl.col("prev_same_timezone_ts").is_not_null())
            .then((pl.col("event_ts") - pl.col("prev_same_timezone_ts")).dt.total_seconds())
            .otherwise(-1)
            .cast(pl.Int32)
            .alias("sec_since_prev_same_timezone"),
            pl.when(pl.col("prev_same_device_ts").is_not_null())
            .then((pl.col("event_ts") - pl.col("prev_same_device_ts")).dt.total_seconds())
            .otherwise(-1)
            .cast(pl.Int32)
            .alias("sec_since_prev_same_device"),
            (pl.cum_count("event_id").over(["customer_id", "event_date"]) - 1).cast(pl.Int16).alias("events_before_today"),
        ]
    )

    df = df.with_columns(
        [
            pl.when(pl.col("cust_event_idx") > 2)
            .then(
                (
                    ((pl.col("cust_cum_amt_sq") - pl.col("amt") * pl.col("amt")) / (pl.col("cust_event_idx") - 1))
                    - (pl.col("cust_prev_amt_mean") * pl.col("cust_prev_amt_mean"))
                )
                .clip(lower_bound=0)
                .sqrt()
            )
            .otherwise(0.0)
            .cast(pl.Float32)
            .alias("cust_prev_amt_std")
        ]
    )

    # novelty/profile-shift features
    df = df.with_columns(
        [
            (pl.col("cnt_prev_same_desc") == 0).cast(pl.Int8).alias("is_new_desc"),
            (pl.col("cnt_prev_same_mcc") == 0).cast(pl.Int8).alias("is_new_mcc"),
            (pl.col("cnt_prev_same_subtype") == 0).cast(pl.Int8).alias("is_new_subtype"),
            (pl.col("cnt_prev_same_timezone") == 0).cast(pl.Int8).alias("is_new_timezone"),
            (pl.col("cnt_prev_same_device") == 0).cast(pl.Int8).alias("is_new_device"),
            (pl.col("cnt_prev_same_accept_lang") == 0).cast(pl.Int8).alias("is_new_accept_lang"),
            pl.when(pl.col("cust_prev_amt_mean").abs() > 1e-6)
            .then(pl.col("amt").abs() / pl.col("cust_prev_amt_mean").abs())
            .otherwise(0.0)
            .cast(pl.Float32)
            .alias("amt_to_prev_mean_ratio"),
            pl.when(pl.col("cust_prev_amt_std") > 1e-6)
            .then((pl.col("amt") - pl.col("cust_prev_amt_mean")) / pl.col("cust_prev_amt_std"))
            .otherwise(0.0)
            .cast(pl.Float32)
            .alias("amt_zscore_prev"),
        ]
    )

    # lag tokens for compact sequence model
    lag_exprs: List[pl.Expr] = []
    lag_cat_cols = [
        "event_desc",
        "event_type_nm",
        "channel_indicator_sub_type",
        "mcc_code_i",
        "timezone",
        "device_profile_id",
        "accept_lang_id",
    ]
    for lag in range(1, max_lag + 1):
        for col in lag_cat_cols:
            lag_exprs.append(
                pl.col(col).shift(lag).over("customer_id").fill_null(-1).alias(f"lag{lag}_{col}")
            )
        lag_exprs.append(
            pl.col("amt_log_abs").shift(lag).over("customer_id").fill_null(0.0).cast(pl.Float32).alias(f"lag{lag}_amt_log_abs")
        )
        lag_exprs.append(
            pl.when(pl.col("event_ts").shift(lag).over("customer_id").is_not_null())
            .then((pl.col("event_ts") - pl.col("event_ts").shift(lag).over("customer_id")).dt.total_seconds())
            .otherwise(-1)
            .cast(pl.Int32)
            .alias(f"lag{lag}_delta_sec")
        )
    df = df.with_columns(lag_exprs)
    return df


def _add_customer_window_features(df: pl.DataFrame) -> pl.DataFrame:
    """
    Exact causal customer activity windows using join_asof on cumulative counters.
    Windows are kept deliberately small in number to stay memory-safe.
    """
    base = (
        df.select(
            [
                "event_id",
                "customer_id",
                "event_ts",
                "cust_prev_events",
                "cust_prev_cum_amt",
            ]
        )
        .sort(["customer_id", "event_ts", "event_id"])
    )
    ref = (
        base.select(
            [
                "customer_id",
                pl.col("event_ts").alias("ref_ts"),
                pl.col("cust_prev_events").alias("ref_prev_cnt"),
                pl.col("cust_prev_cum_amt").alias("ref_prev_amt"),
            ]
        )
        .sort(["customer_id", "ref_ts"])
    )

    window_defs = {
        "1h": 3600,
        "1d": 86400,
        "7d": 7 * 86400,
    }

    out = base
    for name, sec in window_defs.items():
        left = (
            base.select(
                [
                    "event_id",
                    "customer_id",
                    (pl.col("event_ts") - pl.duration(seconds=sec)).alias("boundary_ts"),
                    "cust_prev_events",
                    "cust_prev_cum_amt",
                ]
            )
            .sort(["customer_id", "boundary_ts"])
        )
        joined = left.join_asof(
            ref,
            left_on="boundary_ts",
            right_on="ref_ts",
            by="customer_id",
            strategy="backward",
        )
        joined = joined.select(
            [
                "event_id",
                (pl.col("cust_prev_events") - pl.col("ref_prev_cnt").fill_null(0)).cast(pl.Int32).alias(f"cnt_prev_{name}"),
                (pl.col("cust_prev_cum_amt") - pl.col("ref_prev_amt").fill_null(0.0)).cast(pl.Float32).alias(f"amt_prev_{name}"),
            ]
        )
        out = out.join(joined, on="event_id", how="left")

    df = df.join(out.select([c for c in out.columns if c != "customer_id" and c != "event_ts" and c != "cust_prev_events" and c != "cust_prev_cum_amt"]), on="event_id", how="left")
    df = df.with_columns(
        [
            pl.when(pl.col("cnt_prev_7d") > 0)
            .then(pl.col("cnt_prev_1h") / ((pl.col("cnt_prev_7d") + 1.0) / 168.0))
            .otherwise(0.0)
            .cast(pl.Float32)
            .alias("activity_spike_1h_vs_7d"),
            pl.when(pl.col("amt_prev_7d").abs() > 1e-6)
            .then(pl.col("amt_prev_1d").abs() / ((pl.col("amt_prev_7d").abs() + 1e-3) / 7.0))
            .otherwise(0.0)
            .cast(pl.Float32)
            .alias("amt_spike_1d_vs_7d"),
        ]
    )
    return df


def _join_labels_and_sample(cfg: Config, df: pl.DataFrame) -> pl.DataFrame:
    labels = pl.read_parquet(cfg.data_dir / "train_labels.parquet")
    border = pd.Timestamp(cfg.neg_sample_border)

    df = df.join(labels, on="event_id", how="left")
    df = df.with_columns(
        [
            pl.when(pl.col("period") == "train")
            .then(pl.when(pl.col("target").is_null()).then(pl.lit(-1)).otherwise(pl.col("target")))
            .otherwise(pl.lit(None))
            .alias("train_target_raw")
        ]
    )

    risk_green = (
        (pl.col("developer_tools_i") > 0)
        | (pl.col("compromised_i") > 0)
        | (pl.col("web_rdp_connection") > 0)
        | (pl.col("phone_voip_call_state") > 0)
        | ((pl.col("is_new_desc") + pl.col("is_new_device") + pl.col("is_new_timezone")) >= 2)
        | (pl.col("cnt_prev_1h") >= 4)
        | (pl.col("cnt_prev_1d") >= 12)
        | (pl.col("activity_spike_1h_vs_7d") >= 3.0)
        | (pl.col("amt_to_prev_mean_ratio") >= 3.5)
        | (pl.col("amt_zscore_prev") >= 4.0)
    )

    df = df.with_columns(
        [
            risk_green.cast(pl.Int8).alias("hard_green"),
            (pl.col("period") == "test").alias("is_test"),
        ]
    )

    recent_border_expr = pl.lit(cfg.neg_sample_border).str.strptime(pl.Datetime, format="%Y-%m-%d %H:%M:%S", strict=False)

    df = df.with_columns(
        [
            (
                (pl.col("period") == "train")
                & (pl.col("train_target_raw") == -1)
                & (
                    pl.col("hard_green").cast(pl.Boolean)
                    |
                    (
                        (pl.col("event_ts") >= recent_border_expr)
                        & ((pl.struct(["event_id", "customer_id"]).hash(seed=cfg.random_seed) % cfg.neg_sample_recent_mod) == 0)
                    )
                    |
                    (
                        (pl.col("event_ts") < recent_border_expr)
                        & ((pl.struct(["event_id", "customer_id"]).hash(seed=cfg.random_seed + 17) % cfg.neg_sample_old_mod) == 0)
                    )
                )
            ).alias("keep_green")
        ]
    )

    df = df.with_columns(
        [
            ((pl.col("period") == "train") & ((pl.col("train_target_raw") != -1) | pl.col("keep_green"))).alias("is_train_sample"),
            pl.when(pl.col("period") == "train")
            .then((pl.col("train_target_raw") == 1).cast(pl.Int8))
            .otherwise(pl.lit(None))
            .alias("target_bin"),
        ]
    )
    return df


def build_features_for_part(cfg: Config, part_id: int) -> Path:
    out_path = cfg.cache_dir / f"features_part_{part_id}.parquet"
    if out_path.exists() and (not cfg.force_rebuild_features):
        return out_path

    print(f"[part {part_id}] building features")
    df = _read_periods_for_part(cfg, part_id)
    df = _add_base_parsed_columns(df)
    df = _add_sequential_features(df, cfg.max_lag)
    df = _add_customer_window_features(df)
    df = _join_labels_and_sample(cfg, df)

    # compact final set
    select_cols = [
        "event_id",
        "period",
        "event_ts",
        "is_train_sample",
        "is_test",
        "train_target_raw",
        "target_bin",
        "hard_green",
        # raw/categorical
        "customer_id",
        "event_type_nm",
        "event_desc",
        "channel_indicator_type",
        "channel_indicator_sub_type",
        "currency_iso_cd",
        "mcc_code_i",
        "pos_cd",
        "timezone",
        "operating_system_type",
        "phone_voip_call_state",
        "web_rdp_connection",
        "developer_tools_i",
        "compromised_i",
        "accept_lang_id",
        "browser_lang_id",
        "device_profile_id",
        # numeric current
        "amt",
        "amt_log_abs",
        "amt_is_negative",
        "hour",
        "weekday",
        "day",
        "month",
        "is_weekend",
        "event_day_number",
        "battery_pct",
        "os_ver_major",
        "screen_w",
        "screen_h",
        "screen_pixels",
        "screen_ratio",
        "session_id",
        "amt_missing",
        "mcc_missing",
        "session_missing",
        "timezone_missing",
        "battery_missing",
        "os_ver_missing",
        "screen_missing",
        "accept_lang_missing",
        "browser_lang_missing",
        # seq/profile windows
        "cust_prev_events",
        "cust_prev_amt_mean",
        "cust_prev_amt_std",
        "sec_since_prev_event",
        "amt_delta_prev",
        "cnt_prev_same_type",
        "cnt_prev_same_desc",
        "cnt_prev_same_mcc",
        "cnt_prev_same_subtype",
        "cnt_prev_same_session",
        "cnt_prev_same_timezone",
        "cnt_prev_same_device",
        "cnt_prev_same_accept_lang",
        "sec_since_prev_same_type",
        "sec_since_prev_same_desc",
        "sec_since_prev_same_session",
        "sec_since_prev_same_timezone",
        "sec_since_prev_same_device",
        "events_before_today",
        "is_new_desc",
        "is_new_mcc",
        "is_new_subtype",
        "is_new_timezone",
        "is_new_device",
        "is_new_accept_lang",
        "amt_to_prev_mean_ratio",
        "amt_zscore_prev",
        "cnt_prev_1h",
        "cnt_prev_1d",
        "cnt_prev_7d",
        "amt_prev_1h",
        "amt_prev_1d",
        "amt_prev_7d",
        "activity_spike_1h_vs_7d",
        "amt_spike_1d_vs_7d",
    ]
    for lag in range(1, cfg.max_lag + 1):
        select_cols.extend(
            [
                f"lag{lag}_event_desc",
                f"lag{lag}_event_type_nm",
                f"lag{lag}_channel_indicator_sub_type",
                f"lag{lag}_mcc_code_i",
                f"lag{lag}_timezone",
                f"lag{lag}_device_profile_id",
                f"lag{lag}_accept_lang_id",
                f"lag{lag}_amt_log_abs",
                f"lag{lag}_delta_sec",
            ]
        )

    out_df = (
        df.filter(pl.col("is_train_sample") | pl.col("is_test"))
        .select(select_cols)
        .collect() if isinstance(df, pl.LazyFrame) else df.filter(pl.col("is_train_sample") | pl.col("is_test")).select(select_cols)
    )

    out_df.write_parquet(out_path, compression="zstd")
    n_train = int(out_df.filter(pl.col("is_train_sample")).height)
    n_test = int(out_df.filter(pl.col("is_test")).height)
    print(f"[part {part_id}] rows={out_df.height:,} train={n_train:,} test={n_test:,}")
    del out_df, df
    gc.collect()
    return out_path


# ============================================================
# Priors
# ============================================================
def _prior_name(keys: Sequence[str]) -> str:
    return "__".join(keys)


def compute_prior_stats(
    df: pd.DataFrame,
    keys: Sequence[str],
    raw_target_col: str = "train_target_raw",
    alpha_cnt: float = 200.0,
    alpha_lbl: float = 2.0,
) -> pd.DataFrame:
    use = df[list(keys) + [raw_target_col]].copy()
    use["is_labeled"] = (use[raw_target_col] != -1).astype(np.int8)
    use["is_red"] = (use[raw_target_col] == 1).astype(np.int8)

    grp = use.groupby(list(keys), dropna=False, observed=True).agg(
        cnt=(raw_target_col, "size"),
        lbl_cnt=("is_labeled", "sum"),
        red_cnt=("is_red", "sum"),
    )
    grp = grp.reset_index()
    prefix = _prior_name(keys)
    grp[f"prior_{prefix}_red_rate_all"] = ((grp["red_cnt"] + 1.0) / (grp["cnt"] + alpha_cnt)).astype(np.float32)
    grp[f"prior_{prefix}_labeled_rate_all"] = ((grp["lbl_cnt"] + 1.0) / (grp["cnt"] + alpha_cnt)).astype(np.float32)
    grp[f"prior_{prefix}_red_share_labeled"] = ((grp["red_cnt"] + 1.0) / (grp["lbl_cnt"] + alpha_lbl)).astype(np.float32)
    grp[f"prior_{prefix}_cnt"] = grp["cnt"].astype(np.int32)
    keep_cols = list(keys) + [
        f"prior_{prefix}_cnt",
        f"prior_{prefix}_red_rate_all",
        f"prior_{prefix}_labeled_rate_all",
        f"prior_{prefix}_red_share_labeled",
    ]
    return grp[keep_cols]


def apply_priors(
    train_df: pd.DataFrame,
    apply_frames: Dict[str, pd.DataFrame],
    single_keys: Sequence[str],
    pair_specs: Sequence[Tuple[str, str]],
) -> Tuple[Dict[str, pd.DataFrame], List[str]]:
    out = {k: v.copy() for k, v in apply_frames.items()}
    prior_feature_cols: List[str] = []

    all_specs: List[Tuple[str, ...]] = [(k,) for k in single_keys] + [tuple(p) for p in pair_specs]
    for spec in all_specs:
        stats = compute_prior_stats(train_df, list(spec))
        prefix = _prior_name(spec)
        new_cols = [c for c in stats.columns if c not in spec]
        prior_feature_cols.extend(new_cols)
        for name, frame in out.items():
            out[name] = frame.merge(stats, on=list(spec), how="left")
        del stats
        gc.collect()

    # fill missing priors with TRAIN means only
    train_ref = out.get("tr")
    train_fill_values = {
        c: float(train_ref[c].mean())
        for c in prior_feature_cols
        if (train_ref is not None) and (c in train_ref.columns) and np.issubdtype(train_ref[c].dtype, np.number)
    }
    for name, frame in out.items():
        frame.fillna(value=train_fill_values, inplace=True)
        out[name] = frame
    return out, sorted(set(prior_feature_cols))


# ============================================================
# Data prep for CatBoost
# ============================================================
def make_weights_main(raw_target: np.ndarray, hard_green: np.ndarray) -> np.ndarray:
    weights = np.where(raw_target == 1, 12.0, np.where(raw_target == 0, 3.0, 1.0)).astype(np.float32)
    weights = np.where((raw_target == -1) & (hard_green > 0), 1.8, weights)
    return weights


def make_weights_susp(raw_target: np.ndarray, hard_green: np.ndarray) -> np.ndarray:
    weights = np.where(raw_target != -1, 6.0, 1.0).astype(np.float32)
    weights = np.where((raw_target == -1) & (hard_green > 0), 1.6, weights)
    return weights


def make_weights_rg(raw_target: np.ndarray) -> np.ndarray:
    return np.where(raw_target == 1, 2.5, 1.0).astype(np.float32)


def get_categorical_columns(df: pd.DataFrame, max_lag: int) -> List[str]:
    cat_cols = [
        "customer_id",
        "event_type_nm",
        "event_desc",
        "channel_indicator_type",
        "channel_indicator_sub_type",
        "currency_iso_cd",
        "mcc_code_i",
        "pos_cd",
        "timezone",
        "operating_system_type",
        "phone_voip_call_state",
        "web_rdp_connection",
        "developer_tools_i",
        "compromised_i",
        "accept_lang_id",
        "browser_lang_id",
        "device_profile_id",
    ]
    for lag in range(1, max_lag + 1):
        cat_cols.extend(
            [
                f"lag{lag}_event_desc",
                f"lag{lag}_event_type_nm",
                f"lag{lag}_channel_indicator_sub_type",
                f"lag{lag}_mcc_code_i",
                f"lag{lag}_timezone",
                f"lag{lag}_device_profile_id",
                f"lag{lag}_accept_lang_id",
            ]
        )
    return [c for c in cat_cols if c in df.columns]


def prepare_frame_types(train_df: pd.DataFrame, test_df: pd.DataFrame, cat_cols: Sequence[str]) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    feature_cols = [c for c in train_df.columns if c not in META_COLS]
    for bad in ["target", "keep_green", "event_date", "accept_lang_raw", "browser_lang_raw"]:
        if bad in feature_cols:
            feature_cols.remove(bad)

    num_cols = [c for c in feature_cols if c not in cat_cols]
    for c in cat_cols:
        train_df[c] = train_df[c].fillna(-1).astype(np.int32)
        test_df[c] = test_df[c].fillna(-1).astype(np.int32)
    medians = train_df[num_cols].median(numeric_only=True)
    train_df[num_cols] = train_df[num_cols].fillna(medians).astype(np.float32)
    test_df[num_cols] = test_df[num_cols].fillna(medians).astype(np.float32)

    train_df["event_ts"] = pd.to_datetime(train_df["event_ts"])
    test_df["event_ts"] = pd.to_datetime(test_df["event_ts"])
    train_df.sort_values("event_ts", inplace=True)
    train_df.reset_index(drop=True, inplace=True)
    test_df.sort_values("event_ts", inplace=True)
    test_df.reset_index(drop=True, inplace=True)
    return train_df, test_df, feature_cols


# ============================================================
# CatBoost models
# ============================================================
def fit_catboost(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    w_val: np.ndarray,
    cat_cols: Sequence[str],
    cfg: Config,
    custom_params: Optional[Dict] = None,
) -> Tuple[CatBoostClassifier, int, float, Dict]:
    params = {
        "iterations": cfg.cb_iterations,
        "learning_rate": cfg.cb_learning_rate,
        "depth": cfg.cb_depth,
        "loss_function": "Logloss",
        "eval_metric": "PRAUC:type=Classic",
        "random_seed": cfg.random_seed,
        "allow_writing_files": False,
        "verbose": 200,
        "metric_period": 100,
        "od_type": "Iter",
        "od_wait": cfg.cb_od_wait,
    }
    if custom_params:
        params.update(custom_params)

    if cfg.use_gpu:
        params.update({"task_type": "GPU", "devices": cfg.catboost_devices})
    else:
        params.update({"task_type": "CPU", "thread_count": max(1, (os.cpu_count() or 4) - 1)})

    train_pool = Pool(X_tr, y_tr, weight=w_tr, cat_features=list(cat_cols))
    val_pool = Pool(X_val, y_val, weight=w_val, cat_features=list(cat_cols))

    try:
        model = CatBoostClassifier(**params)
        model.fit(train_pool, eval_set=val_pool, use_best_model=True)
    except Exception as e:
        print("GPU training failed, fallback to CPU:", e)
        params.pop("devices", None)
        params["task_type"] = "CPU"
        params["thread_count"] = max(1, (os.cpu_count() or 4) - 1)
        model = CatBoostClassifier(**params)
        model.fit(train_pool, eval_set=val_pool, use_best_model=True)

    val_raw = model.predict(val_pool, prediction_type="RawFormulaVal")
    val_ap = ap_score(y_val, val_raw)
    best_iter = model.get_best_iteration() or params["iterations"]
    return model, int(best_iter), val_ap, params


def refit_catboost_full(
    X: pd.DataFrame,
    y: np.ndarray,
    w: np.ndarray,
    cat_cols: Sequence[str],
    base_params: Dict,
    best_iter: int,
) -> CatBoostClassifier:
    params = dict(base_params)
    params.pop("od_type", None)
    params.pop("od_wait", None)
    params["iterations"] = int(max(500, best_iter))
    pool = Pool(X, y, weight=w, cat_features=list(cat_cols))
    model = CatBoostClassifier(**params)
    model.fit(pool, verbose=200)
    return model


# ============================================================
# Sequence model on lagged history tokens
# ============================================================
class LagSequenceDataset(Dataset):
    def __init__(self, cat_tensors: np.ndarray, num_tensors: np.ndarray, y: Optional[np.ndarray] = None):
        self.cat_tensors = cat_tensors.astype(np.int32, copy=False)
        self.num_tensors = num_tensors.astype(np.float32, copy=False)
        self.y = None if y is None else y.astype(np.float32, copy=False)

    def __len__(self) -> int:
        return self.cat_tensors.shape[0]

    def __getitem__(self, idx: int):
        if self.y is None:
            return self.cat_tensors[idx], self.num_tensors[idx]
        return self.cat_tensors[idx], self.num_tensors[idx], self.y[idx]


class LagSequenceModel(nn.Module):
    def __init__(self, cardinalities: Sequence[int], n_num_features: int, hidden_dim: int, dropout: float):
        super().__init__()
        emb_dims = [min(32, max(4, int(math.sqrt(c)))) for c in cardinalities]
        self.emb_layers = nn.ModuleList(
            [nn.Embedding(c, d, padding_idx=0) for c, d in zip(cardinalities, emb_dims)]
        )
        in_dim = sum(emb_dims) + n_num_features
        self.step_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x_cat: torch.Tensor, x_num: torch.Tensor) -> torch.Tensor:
        parts = []
        for i, emb in enumerate(self.emb_layers):
            parts.append(emb(x_cat[..., i]))
        parts.append(x_num)
        x = torch.cat(parts, dim=-1)
        x = self.step_proj(x)
        out, _ = self.gru(x)
        feat = out[:, -1, :]
        return self.head(feat).squeeze(-1)


class SequenceFeatureBuilder:
    def __init__(self, max_lag: int):
        self.max_lag = max_lag
        self.seq_cat_base = [
            "event_desc",
            "event_type_nm",
            "channel_indicator_sub_type",
            "mcc_code_i",
            "timezone",
            "device_profile_id",
            "accept_lang_id",
        ]
        self.seq_num_base = ["amt_log_abs", "delta_sec_log"]

    def tensorize(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, List[int]]:
        cat_steps = []
        num_steps = []
        cardinalities: List[int] = []
        for lag in range(self.max_lag, 0, -1):
            step_cat = []
            for base in self.seq_cat_base:
                col = f"lag{lag}_{base}"
                vals = df[col].fillna(-1).astype(np.int32).values + 1  # reserve 0 for padding
                step_cat.append(vals)
            step_cat_np = np.stack(step_cat, axis=1)
            cat_steps.append(step_cat_np)

            delta_sec = df[f"lag{lag}_delta_sec"].fillna(-1).astype(np.float32).values
            delta_sec = np.where(delta_sec < 0, 0.0, np.log1p(delta_sec))
            amt = df[f"lag{lag}_amt_log_abs"].fillna(0.0).astype(np.float32).values
            step_num_np = np.stack([amt, delta_sec], axis=1)
            num_steps.append(step_num_np)

        cat_tensor = np.stack(cat_steps, axis=1)  # [N, L, C]
        num_tensor = np.stack(num_steps, axis=1)  # [N, L, F]

        for i, base in enumerate(self.seq_cat_base):
            mx = 1
            for lag in range(1, self.max_lag + 1):
                mx = max(mx, int(df[f"lag{lag}_{base}"].fillna(-1).max()) + 2)
            cardinalities.append(mx)
        return cat_tensor, num_tensor, cardinalities


def choose_seq_device(cfg: Config) -> torch.device:
    if not cfg.train_seq or (not torch.cuda.is_available()):
        return torch.device("cpu")
    try:
        device = torch.device(cfg.seq_device)
        _ = torch.zeros(1, device=device)
        return device
    except Exception:
        return torch.device("cuda:0")


def train_sequence_model(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    train_y: np.ndarray,
    val_y: np.ndarray,
    cfg: Config,
) -> Tuple[LagSequenceModel, np.ndarray, np.ndarray]:
    seq_builder = SequenceFeatureBuilder(cfg.max_lag)

    # Keep all labeled + suspicious recent hard greens, then cap memory.
    if len(train_df) > cfg.seq_max_train_rows:
        labeled_mask = train_df["train_target_raw"].values != -1
        hard_mask = train_df["hard_green"].values > 0
        recent_mask = train_df["event_ts"].values >= np.datetime64(cfg.recent_border)
        keep_mask = labeled_mask | hard_mask | recent_mask
        keep_idx = np.where(keep_mask)[0]
        if len(keep_idx) < cfg.seq_max_train_rows:
            rest_idx = np.where(~keep_mask)[0]
            add_n = cfg.seq_max_train_rows - len(keep_idx)
            rng = np.random.default_rng(cfg.random_seed)
            add_idx = rng.choice(rest_idx, size=min(add_n, len(rest_idx)), replace=False)
            keep_idx = np.concatenate([keep_idx, add_idx])
        else:
            rng = np.random.default_rng(cfg.random_seed)
            keep_idx = rng.choice(keep_idx, size=cfg.seq_max_train_rows, replace=False)
        train_df = train_df.iloc[np.sort(keep_idx)].copy()
        train_y = train_y[np.sort(keep_idx)]

    xtr_cat, xtr_num, cardinalities = seq_builder.tensorize(train_df)
    xva_cat, xva_num, _ = seq_builder.tensorize(val_df)

    device = choose_seq_device(cfg)
    ds_tr = LagSequenceDataset(xtr_cat, xtr_num, train_y)
    ds_va = LagSequenceDataset(xva_cat, xva_num, val_y)

    loader_tr = DataLoader(ds_tr, batch_size=cfg.seq_batch_size, shuffle=True, num_workers=2, pin_memory=(device.type == "cuda"))
    loader_va = DataLoader(ds_va, batch_size=cfg.seq_batch_size, shuffle=False, num_workers=2, pin_memory=(device.type == "cuda"))

    model = LagSequenceModel(cardinalities, n_num_features=xtr_num.shape[-1], hidden_dim=cfg.seq_hidden_dim, dropout=cfg.seq_dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.seq_lr, weight_decay=cfg.seq_weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()

    best_state = None
    best_ap = -1.0
    best_val_raw = None

    for epoch in range(cfg.seq_epochs):
        model.train()
        for xb_cat, xb_num, yb in loader_tr:
            xb_cat = xb_cat.to(device, non_blocking=True)
            xb_num = xb_num.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            logits = model(xb_cat, xb_num)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()

        model.eval()
        preds = []
        with torch.no_grad():
            for xb_cat, xb_num, yb in loader_va:
                xb_cat = xb_cat.to(device, non_blocking=True)
                xb_num = xb_num.to(device, non_blocking=True)
                logits = model(xb_cat, xb_num)
                preds.append(logits.detach().cpu().numpy())
        val_raw = np.concatenate(preds)
        val_ap = ap_score(val_y, val_raw)
        print(f"  seq epoch={epoch+1} val_pr_auc={val_ap:.6f}")
        if val_ap > best_ap:
            best_ap = val_ap
            best_val_raw = val_raw.copy()
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    return model, best_val_raw, np.array(cardinalities, dtype=np.int32)


@torch.no_grad()
def predict_sequence_model(model: LagSequenceModel, df: pd.DataFrame, cfg: Config) -> np.ndarray:
    seq_builder = SequenceFeatureBuilder(cfg.max_lag)
    x_cat, x_num, _ = seq_builder.tensorize(df)
    device = next(model.parameters()).device
    ds = LagSequenceDataset(x_cat, x_num, None)
    loader = DataLoader(ds, batch_size=cfg.seq_batch_size, shuffle=False, num_workers=2, pin_memory=(device.type == "cuda"))
    model.eval()
    out = []
    for xb_cat, xb_num in loader:
        xb_cat = xb_cat.to(device, non_blocking=True)
        xb_num = xb_num.to(device, non_blocking=True)
        logits = model(xb_cat, xb_num)
        out.append(logits.detach().cpu().numpy())
    return np.concatenate(out)


# ============================================================
# Fold training / stacking
# ============================================================
def train_base_models_for_fold(
    fold_idx: int,
    train_hist_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: Sequence[str],
    cat_cols: Sequence[str],
    cfg: Config,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, Dict]]:
    """Train experts on one historical fold and return val/test raw predictions."""
    # leakage-safe priors for this fold
    prior_frames, prior_cols = apply_priors(
        train_hist_df,
        {"tr": train_hist_df, "va": val_df, "te": test_df},
        SINGLE_PRIOR_KEYS,
        PAIR_PRIOR_SPECS,
    )
    tr = prior_frames["tr"]
    va = prior_frames["va"]
    te = prior_frames["te"]

    fold_feature_cols = list(feature_cols) + [c for c in prior_cols if c in tr.columns and c not in feature_cols]
    fold_cat_cols = [c for c in cat_cols if c in fold_feature_cols]

    preds_val: Dict[str, np.ndarray] = {}
    preds_test: Dict[str, np.ndarray] = {}
    fitted: Dict[str, Dict] = {}

    # MAIN
    y_tr_main = tr["target_bin"].astype(np.int8).values
    y_va_main = va["target_bin"].astype(np.int8).values
    w_tr_main = make_weights_main(tr["train_target_raw"].values, tr["hard_green"].values)
    w_va_main = make_weights_main(va["train_target_raw"].values, va["hard_green"].values)
    model_main, best_iter_main, ap_main, params_main = fit_catboost(
        tr[fold_feature_cols], y_tr_main, w_tr_main,
        va[fold_feature_cols], y_va_main, w_va_main,
        fold_cat_cols, cfg,
    )
    preds_val["main"] = model_main.predict(Pool(va[fold_feature_cols], cat_features=fold_cat_cols), prediction_type="RawFormulaVal")
    preds_test["main"] = model_main.predict(Pool(te[fold_feature_cols], cat_features=fold_cat_cols), prediction_type="RawFormulaVal")
    fitted["main"] = {"model": model_main, "best_iter": best_iter_main, "params": params_main, "ap": ap_main, "feature_cols": fold_feature_cols, "cat_cols": fold_cat_cols}

    # RECENT expert
    recent_mask_tr = (tr["event_ts"] >= pd.Timestamp(cfg.recent_border)) | (tr["train_target_raw"] != -1)
    recent_mask_va = (va["event_ts"] >= pd.Timestamp(cfg.recent_border)) | (va["train_target_raw"] != -1)
    tr_r = tr.loc[recent_mask_tr].copy()
    va_r = va.loc[recent_mask_va].copy()
    y_tr_recent = tr_r["target_bin"].astype(np.int8).values
    y_va_recent = va_r["target_bin"].astype(np.int8).values
    w_tr_recent = make_weights_main(tr_r["train_target_raw"].values, tr_r["hard_green"].values)
    w_va_recent = make_weights_main(va_r["train_target_raw"].values, va_r["hard_green"].values)
    model_recent, best_iter_recent, ap_recent, params_recent = fit_catboost(
        tr_r[fold_feature_cols], y_tr_recent, w_tr_recent,
        va_r[fold_feature_cols], y_va_recent, w_va_recent,
        fold_cat_cols, cfg,
    )
    pred_recent_va_local = model_recent.predict(Pool(va_r[fold_feature_cols], cat_features=fold_cat_cols), prediction_type="RawFormulaVal")
    pred_recent_va = pd.Series(pred_recent_va_local, index=va_r.index).reindex(va.index).fillna(float(np.mean(pred_recent_va_local))).values
    preds_val["recent"] = pred_recent_va
    preds_test["recent"] = model_recent.predict(Pool(te[fold_feature_cols], cat_features=fold_cat_cols), prediction_type="RawFormulaVal")
    fitted["recent"] = {"model": model_recent, "best_iter": best_iter_recent, "params": params_recent, "ap": ap_recent, "feature_cols": fold_feature_cols, "cat_cols": fold_cat_cols}

    # SUSPICIOUS expert: labeled vs green
    y_tr_susp = (tr["train_target_raw"].values != -1).astype(np.int8)
    y_va_susp = (va["train_target_raw"].values != -1).astype(np.int8)
    w_tr_susp = make_weights_susp(tr["train_target_raw"].values, tr["hard_green"].values)
    w_va_susp = make_weights_susp(va["train_target_raw"].values, va["hard_green"].values)
    model_susp, best_iter_susp, ap_susp, params_susp = fit_catboost(
        tr[fold_feature_cols], y_tr_susp, w_tr_susp,
        va[fold_feature_cols], y_va_susp, w_va_susp,
        fold_cat_cols, cfg,
    )
    preds_val["susp"] = model_susp.predict(Pool(va[fold_feature_cols], cat_features=fold_cat_cols), prediction_type="RawFormulaVal")
    preds_test["susp"] = model_susp.predict(Pool(te[fold_feature_cols], cat_features=fold_cat_cols), prediction_type="RawFormulaVal")
    fitted["susp"] = {"model": model_susp, "best_iter": best_iter_susp, "params": params_susp, "ap": ap_susp, "feature_cols": fold_feature_cols, "cat_cols": fold_cat_cols}

    # RED vs YELLOW expert
    tr_rg = tr.loc[tr["train_target_raw"] != -1].copy()
    va_rg = va.loc[va["train_target_raw"] != -1].copy()
    y_tr_rg = (tr_rg["train_target_raw"].values == 1).astype(np.int8)
    y_va_rg = (va_rg["train_target_raw"].values == 1).astype(np.int8)
    w_tr_rg = make_weights_rg(tr_rg["train_target_raw"].values)
    w_va_rg = make_weights_rg(va_rg["train_target_raw"].values)
    model_rg, best_iter_rg, ap_rg, params_rg = fit_catboost(
        tr_rg[fold_feature_cols], y_tr_rg, w_tr_rg,
        va_rg[fold_feature_cols], y_va_rg, w_va_rg,
        fold_cat_cols, cfg,
    )
    pred_rg_va_local = model_rg.predict(Pool(va_rg[fold_feature_cols], cat_features=fold_cat_cols), prediction_type="RawFormulaVal")
    pred_rg_va = pd.Series(pred_rg_va_local, index=va_rg.index).reindex(va.index).fillna(float(np.mean(pred_rg_va_local))).values
    preds_val["rg"] = pred_rg_va
    preds_test["rg"] = model_rg.predict(Pool(te[fold_feature_cols], cat_features=fold_cat_cols), prediction_type="RawFormulaVal")
    fitted["rg"] = {"model": model_rg, "best_iter": best_iter_rg, "params": params_rg, "ap": ap_rg, "feature_cols": fold_feature_cols, "cat_cols": fold_cat_cols}

    preds_val["prod"] = logit(sigmoid(preds_val["susp"]) * sigmoid(preds_val["rg"]))
    preds_test["prod"] = logit(sigmoid(preds_test["susp"]) * sigmoid(preds_test["rg"]))

    if cfg.train_seq:
        print(f"[fold {fold_idx}] training compact sequence model")
        seq_train = tr.copy()
        seq_val = va.copy()
        seq_y_tr = tr["target_bin"].astype(np.float32).values
        seq_y_va = va["target_bin"].astype(np.float32).values
        seq_model, seq_val_raw, _ = train_sequence_model(seq_train, seq_val, seq_y_tr, seq_y_va, cfg)
        preds_val["seq"] = seq_val_raw
        preds_test["seq"] = predict_sequence_model(seq_model, te, cfg)
        fitted["seq"] = {"model": seq_model}
    else:
        preds_val["seq"] = np.zeros(len(va), dtype=np.float32)
        preds_test["seq"] = np.zeros(len(te), dtype=np.float32)

    # some concise fold metrics
    print(
        f"[fold {fold_idx}] AP main={ap_score(va['target_bin'].values, preds_val['main']):.6f} "
        f"recent={ap_score(va['target_bin'].values, preds_val['recent']):.6f} "
        f"prod={ap_score(va['target_bin'].values, preds_val['prod']):.6f} "
        f"seq={ap_score(va['target_bin'].values, preds_val['seq']):.6f}"
    )
    return preds_val, preds_test, fitted


# ============================================================
# Final full-data training
# ============================================================
def train_final_models(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: Sequence[str],
    cat_cols: Sequence[str],
    cfg: Config,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Dict], List[str]]:
    prior_frames, prior_cols = apply_priors(
        train_df,
        {"tr": train_df, "te": test_df},
        SINGLE_PRIOR_KEYS,
        PAIR_PRIOR_SPECS,
    )
    tr = prior_frames["tr"]
    te = prior_frames["te"]

    full_feature_cols = list(feature_cols) + [c for c in prior_cols if c in tr.columns and c not in feature_cols]
    full_cat_cols = [c for c in cat_cols if c in full_feature_cols]

    models: Dict[str, Dict] = {}
    preds_test: Dict[str, np.ndarray] = {}

    # light internal split only to determine best_iter robustly before full refit
    split_time = pd.Timestamp(cfg.fold_starts[-1])
    val_mask = tr["event_ts"] >= split_time
    hist = tr.loc[~val_mask].copy()
    val = tr.loc[val_mask].copy()

    # MAIN
    y_hist_main = hist["target_bin"].astype(np.int8).values
    y_val_main = val["target_bin"].astype(np.int8).values
    w_hist_main = make_weights_main(hist["train_target_raw"].values, hist["hard_green"].values)
    w_val_main = make_weights_main(val["train_target_raw"].values, val["hard_green"].values)
    model_main, best_iter_main, _, params_main = fit_catboost(hist[full_feature_cols], y_hist_main, w_hist_main, val[full_feature_cols], y_val_main, w_val_main, full_cat_cols, cfg)
    if cfg.retrain_full:
        model_main = refit_catboost_full(tr[full_feature_cols], tr["target_bin"].astype(np.int8).values, make_weights_main(tr["train_target_raw"].values, tr["hard_green"].values), full_cat_cols, params_main, best_iter_main)
    preds_test["main"] = model_main.predict(Pool(te[full_feature_cols], cat_features=full_cat_cols), prediction_type="RawFormulaVal")
    models["main"] = {"model": model_main, "feature_cols": full_feature_cols, "cat_cols": full_cat_cols, "best_iter": best_iter_main, "params": params_main}

    # RECENT
    tr_recent = tr.loc[(tr["event_ts"] >= pd.Timestamp(cfg.recent_border)) | (tr["train_target_raw"] != -1)].copy()
    hist_recent = tr_recent.loc[tr_recent["event_ts"] < split_time].copy()
    val_recent = tr_recent.loc[tr_recent["event_ts"] >= split_time].copy()
    y_hist_recent = hist_recent["target_bin"].astype(np.int8).values
    y_val_recent = val_recent["target_bin"].astype(np.int8).values
    w_hist_recent = make_weights_main(hist_recent["train_target_raw"].values, hist_recent["hard_green"].values)
    w_val_recent = make_weights_main(val_recent["train_target_raw"].values, val_recent["hard_green"].values)
    model_recent, best_iter_recent, _, params_recent = fit_catboost(hist_recent[full_feature_cols], y_hist_recent, w_hist_recent, val_recent[full_feature_cols], y_val_recent, w_val_recent, full_cat_cols, cfg)
    if cfg.retrain_full:
        model_recent = refit_catboost_full(tr_recent[full_feature_cols], tr_recent["target_bin"].astype(np.int8).values, make_weights_main(tr_recent["train_target_raw"].values, tr_recent["hard_green"].values), full_cat_cols, params_recent, best_iter_recent)
    preds_test["recent"] = model_recent.predict(Pool(te[full_feature_cols], cat_features=full_cat_cols), prediction_type="RawFormulaVal")
    models["recent"] = {"model": model_recent, "feature_cols": full_feature_cols, "cat_cols": full_cat_cols, "best_iter": best_iter_recent, "params": params_recent}

    # SUSP
    y_hist_susp = (hist["train_target_raw"].values != -1).astype(np.int8)
    y_val_susp = (val["train_target_raw"].values != -1).astype(np.int8)
    w_hist_susp = make_weights_susp(hist["train_target_raw"].values, hist["hard_green"].values)
    w_val_susp = make_weights_susp(val["train_target_raw"].values, val["hard_green"].values)
    model_susp, best_iter_susp, _, params_susp = fit_catboost(hist[full_feature_cols], y_hist_susp, w_hist_susp, val[full_feature_cols], y_val_susp, w_val_susp, full_cat_cols, cfg)
    if cfg.retrain_full:
        model_susp = refit_catboost_full(tr[full_feature_cols], (tr["train_target_raw"].values != -1).astype(np.int8), make_weights_susp(tr["train_target_raw"].values, tr["hard_green"].values), full_cat_cols, params_susp, best_iter_susp)
    preds_test["susp"] = model_susp.predict(Pool(te[full_feature_cols], cat_features=full_cat_cols), prediction_type="RawFormulaVal")
    models["susp"] = {"model": model_susp, "feature_cols": full_feature_cols, "cat_cols": full_cat_cols, "best_iter": best_iter_susp, "params": params_susp}

    # RG
    tr_rg = tr.loc[tr["train_target_raw"] != -1].copy()
    hist_rg = tr_rg.loc[tr_rg["event_ts"] < split_time].copy()
    val_rg = tr_rg.loc[tr_rg["event_ts"] >= split_time].copy()
    y_hist_rg = (hist_rg["train_target_raw"].values == 1).astype(np.int8)
    y_val_rg = (val_rg["train_target_raw"].values == 1).astype(np.int8)
    w_hist_rg = make_weights_rg(hist_rg["train_target_raw"].values)
    w_val_rg = make_weights_rg(val_rg["train_target_raw"].values)
    model_rg, best_iter_rg, _, params_rg = fit_catboost(hist_rg[full_feature_cols], y_hist_rg, w_hist_rg, val_rg[full_feature_cols], y_val_rg, w_val_rg, full_cat_cols, cfg)
    if cfg.retrain_full:
        model_rg = refit_catboost_full(tr_rg[full_feature_cols], (tr_rg["train_target_raw"].values == 1).astype(np.int8), make_weights_rg(tr_rg["train_target_raw"].values), full_cat_cols, params_rg, best_iter_rg)
    preds_test["rg"] = model_rg.predict(Pool(te[full_feature_cols], cat_features=full_cat_cols), prediction_type="RawFormulaVal")
    models["rg"] = {"model": model_rg, "feature_cols": full_feature_cols, "cat_cols": full_cat_cols, "best_iter": best_iter_rg, "params": params_rg}

    preds_test["prod"] = logit(sigmoid(preds_test["susp"]) * sigmoid(preds_test["rg"]))

    # Sequence final
    if cfg.train_seq:
        print("[final] training compact sequence model")
        seq_model, _, _ = train_sequence_model(
            tr,
            tr.iloc[-min(200_000, len(tr)) :].copy(),
            tr["target_bin"].astype(np.float32).values,
            tr.iloc[-min(200_000, len(tr)) :]["target_bin"].astype(np.float32).values,
            cfg,
        )
        preds_test["seq"] = predict_sequence_model(seq_model, te, cfg)
        models["seq"] = {"model": seq_model}
    else:
        preds_test["seq"] = np.zeros(len(te), dtype=np.float32)

    return preds_test, models, full_feature_cols


# ============================================================
# Meta-model
# ============================================================
def build_meta_features(df: pd.DataFrame) -> pd.DataFrame:
    meta = pd.DataFrame(index=df.index)
    for c in ["main", "recent", "susp", "rg", "prod", "seq"]:
        meta[f"pred_{c}"] = df[f"pred_{c}"].astype(np.float32)
    meta["pred_main_minus_recent"] = (meta["pred_main"] - meta["pred_recent"]).astype(np.float32)
    meta["pred_main_minus_prod"] = (meta["pred_main"] - meta["pred_prod"]).astype(np.float32)
    meta["pred_prod_minus_seq"] = (meta["pred_prod"] - meta["pred_seq"]).astype(np.float32)
    if "activity_spike_1h_vs_7d" in df.columns:
        meta["activity_spike_1h_vs_7d"] = df["activity_spike_1h_vs_7d"].astype(np.float32)
    if "amt_to_prev_mean_ratio" in df.columns:
        meta["amt_to_prev_mean_ratio"] = df["amt_to_prev_mean_ratio"].astype(np.float32)
    if "cnt_prev_1h" in df.columns:
        meta["cnt_prev_1h"] = df["cnt_prev_1h"].astype(np.float32)
    if "cnt_prev_1d" in df.columns:
        meta["cnt_prev_1d"] = df["cnt_prev_1d"].astype(np.float32)
    if "is_new_desc" in df.columns:
        meta["is_new_desc"] = df["is_new_desc"].astype(np.float32)
    if "is_new_device" in df.columns:
        meta["is_new_device"] = df["is_new_device"].astype(np.float32)
    if "hard_green" in df.columns:
        meta["hard_green"] = df["hard_green"].astype(np.float32)
    return meta


def fit_meta_model(
    meta_train: pd.DataFrame,
    y_train: np.ndarray,
    meta_val: pd.DataFrame,
    y_val: np.ndarray,
    cfg: Config,
) -> Tuple[CatBoostClassifier, int, float, Dict]:
    cat_cols: List[str] = []
    w_tr = np.where(y_train == 1, 4.0, 1.0).astype(np.float32)
    w_val = np.where(y_val == 1, 4.0, 1.0).astype(np.float32)
    params = {
        "iterations": 2200,
        "learning_rate": 0.03,
        "depth": 4,
        "l2_leaf_reg": 6.0,
    }
    return fit_catboost(meta_train, y_train, w_tr, meta_val, y_val, w_val, cat_cols, cfg, params)


# ============================================================
# Main orchestration
# ============================================================
def load_feature_table(cfg: Config) -> pl.DataFrame:
    paths = [build_features_for_part(cfg, i) for i in [1, 2, 3]]
    features = pl.concat([pl.read_parquet(p) for p in paths], how="vertical_relaxed")
    return features


def run_pipeline(cfg: Config) -> None:
    make_dirs(cfg)
    set_seed(cfg.random_seed)

    print("Loading / building features...")
    features = load_feature_table(cfg)
    print("Feature table shape:", features.shape)

    train_pl = features.filter(pl.col("is_train_sample"))
    test_pl = features.filter(pl.col("is_test"))

    train_df = train_pl.to_pandas()
    test_df = test_pl.to_pandas()
    del features, train_pl, test_pl
    gc.collect()

    cat_cols = get_categorical_columns(train_df, cfg.max_lag)
    train_df, test_df, feature_cols = prepare_frame_types(train_df, test_df, cat_cols)

    print(f"Train rows: {len(train_df):,}")
    print(f"Test rows:  {len(test_df):,}")
    print(f"Feature cols: {len(feature_cols)}")
    print(f"Categorical cols: {len(cat_cols)}")

    oof_pred_cols = ["pred_main", "pred_recent", "pred_susp", "pred_rg", "pred_prod", "pred_seq"]
    oof_df = train_df[["event_id", "event_ts", "target_bin", "train_target_raw", "hard_green", "activity_spike_1h_vs_7d", "amt_to_prev_mean_ratio", "cnt_prev_1h", "cnt_prev_1d", "is_new_desc", "is_new_device"]].copy()
    for col in oof_pred_cols:
        oof_df[col] = np.nan

    test_pred_acc = {k: np.zeros(len(test_df), dtype=np.float32) for k in ["main", "recent", "susp", "rg", "prod", "seq"]}

    fold_meta = []
    fold_infos = []
    fold_starts = [pd.Timestamp(x) for x in cfg.fold_starts]

    for fold_idx, fold_start in enumerate(fold_starts, start=1):
        hist_mask = train_df["event_ts"] < fold_start
        val_mask = train_df["event_ts"] >= fold_start
        val_mask &= train_df["event_ts"] < (fold_start + pd.Timedelta(days=28))

        hist = train_df.loc[hist_mask].copy()
        val = train_df.loc[val_mask].copy()
        if len(val) == 0:
            print(f"[fold {fold_idx}] skipped, empty validation")
            continue

        print(f"\n[fold {fold_idx}] train={len(hist):,} val={len(val):,} start={fold_start}")
        preds_val, preds_test, fitted = train_base_models_for_fold(
            fold_idx,
            hist,
            val,
            test_df,
            feature_cols,
            cat_cols,
            cfg,
        )

        for k, arr in preds_val.items():
            oof_df.loc[val.index, f"pred_{k}"] = arr
        for k, arr in preds_test.items():
            test_pred_acc[k] += arr / len(fold_starts)

        fold_infos.append(
            {
                "fold": fold_idx,
                "start": str(fold_start),
                "val_rows": int(len(val)),
                "ap_main": ap_score(val["target_bin"].values, preds_val["main"]),
                "ap_prod": ap_score(val["target_bin"].values, preds_val["prod"]),
                "ap_seq": ap_score(val["target_bin"].values, preds_val["seq"]),
            }
        )
        del hist, val, preds_val, preds_test, fitted
        gc.collect()

    oof_ready = oof_df.dropna(subset=["pred_main"]).copy()
    meta_train = build_meta_features(oof_ready.rename(columns={c: c for c in oof_ready.columns}))
    y_meta = oof_ready["target_bin"].astype(np.int8).values

    # last slice as meta-validation
    meta_val_cut = pd.Timestamp(cfg.fold_starts[-1])
    meta_val_mask = oof_ready["event_ts"] >= meta_val_cut
    meta_hist = meta_train.loc[~meta_val_mask].copy()
    meta_val = meta_train.loc[meta_val_mask].copy()
    y_meta_hist = y_meta[~meta_val_mask]
    y_meta_val = y_meta[meta_val_mask]

    print("\nTraining meta-model...")
    meta_model, meta_best_iter, meta_ap, meta_params = fit_meta_model(meta_hist, y_meta_hist, meta_val, y_meta_val, cfg)
    print(f"Meta val PR-AUC: {meta_ap:.6f}")

    # final full-data base models
    print("\nTraining final full-data experts...")
    final_test_preds, final_models, _ = train_final_models(train_df, test_df, feature_cols, cat_cols, cfg)

    # final meta features for test
    test_meta_input = test_df[["activity_spike_1h_vs_7d", "amt_to_prev_mean_ratio", "cnt_prev_1h", "cnt_prev_1d", "is_new_desc", "is_new_device", "hard_green"]].copy()
    for k in ["main", "recent", "susp", "rg", "prod", "seq"]:
        test_meta_input[f"pred_{k}"] = final_test_preds[k]
    test_meta = build_meta_features(test_meta_input)

    # refit meta on all available OOF
    meta_full = refit_catboost_full(
        meta_train,
        y_meta,
        np.where(y_meta == 1, 4.0, 1.0).astype(np.float32),
        cat_cols=[],
        base_params=meta_params,
        best_iter=meta_best_iter,
    )
    test_meta_raw = meta_full.predict(Pool(test_meta), prediction_type="RawFormulaVal")

    # also save strong linear blend as backup
    backup_blend = 0.55 * final_test_preds["main"] + 0.20 * final_test_preds["recent"] + 0.20 * final_test_preds["prod"] + 0.05 * final_test_preds["seq"]

    sample_submit = pd.read_csv(cfg.data_dir / "sample_submit.csv")
    pred_df = pd.DataFrame(
        {
            "event_id": test_df["event_id"].values,
            "predict": test_meta_raw,
            "predict_backup": backup_blend,
        }
    )
    submission = sample_submit[["event_id"]].merge(pred_df[["event_id", "predict"]], on="event_id", how="left")
    backup_submission = sample_submit[["event_id"]].merge(pred_df[["event_id", "predict_backup"]].rename(columns={"predict_backup": "predict"}), on="event_id", how="left")

    missing_main = int(submission["predict"].isna().sum())
    missing_backup = int(backup_submission["predict"].isna().sum())
    assert missing_main == 0, f"Missing test predictions in meta submission: {missing_main}"
    assert missing_backup == 0, f"Missing test predictions in backup submission: {missing_backup}"

    sub_path = cfg.output_dir / "submission_meta.csv"
    sub_backup_path = cfg.output_dir / "submission_backup_blend.csv"
    submission.to_csv(sub_path, index=False)
    backup_submission.to_csv(sub_backup_path, index=False)

    run_info = {
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "feature_cols": len(feature_cols),
        "cat_cols": len(cat_cols),
        "folds": fold_infos,
        "meta_val_pr_auc": float(meta_ap),
        "submission_path": str(sub_path),
        "backup_submission_path": str(sub_backup_path),
        "config": {
            k: (str(v) if isinstance(v, Path) else v) for k, v in cfg.__dict__.items()
        },
    }
    with open(cfg.output_dir / "run_info.json", "w", encoding="utf-8") as f:
        json.dump(run_info, f, ensure_ascii=False, indent=2)

    print("\nSaved:")
    print(" -", sub_path)
    print(" -", sub_backup_path)
    print(" -", cfg.output_dir / "run_info.json")


# ============================================================
# CLI
# ============================================================
def parse_args() -> Config:
    parser = argparse.ArgumentParser(description="Kaggle-ready pipeline for DFC 2026 / Страж")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--cache-dir", type=str, default="cache_guard")
    parser.add_argument("--output-dir", type=str, default="outputs_guard")
    parser.add_argument("--force-rebuild-features", action="store_true")
    parser.add_argument("--force-rebuild-test-shards", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--skip-seq", action="store_true")
    parser.add_argument("--catboost-devices", type=str, default="0")
    parser.add_argument("--seq-device", type=str, default="cuda:1")
    parser.add_argument("--max-lag", type=int, default=8)
    parser.add_argument("--fold-starts", type=str, nargs="*", default=["2025-04-10 00:00:00", "2025-05-01 00:00:00"])
    args, _unknown = parser.parse_known_args()

    return Config(
        data_dir=Path(args.data_dir),
        cache_dir=Path(args.cache_dir),
        output_dir=Path(args.output_dir),
        force_rebuild_features=args.force_rebuild_features,
        force_rebuild_test_shards=args.force_rebuild_test_shards,
        use_gpu=not args.cpu,
        train_seq=not args.skip_seq,
        catboost_devices=args.catboost_devices,
        seq_device=args.seq_device,
        max_lag=args.max_lag,
        fold_starts=tuple(args.fold_starts),
    )


if __name__ == "__main__":
    cfg = parse_args()
    run_pipeline(cfg)
