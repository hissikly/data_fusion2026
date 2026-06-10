#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Guardian / Data Fusion Contest 2026 Task 1 "Страж"
CatBoost GPU ensemble pipeline based on main1.ipynb, extended with:
  - ensemble for each task-head:
      1) main: red vs rest (green+yellow as 0), weights red=10, yellow=2.5, green=1
      2) recent: stronger focus on latest regime + all labeled
      3) suspicious: (red+yellow) vs green
      4) red|susp: red vs yellow on labeled only
  - yellow-risk prior features
  - blend search on holdout in raw logits
  - refit on full train and submission
  - only final full-train models are saved

This script intentionally stays close to the original notebook logic.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import polars as pl
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import average_precision_score

warnings.filterwarnings("ignore")
pl.Config.set_tbl_rows(12)
pl.Config.set_tbl_cols(200)


# ----------------------------- CONFIG -----------------------------

BASE_COLS = [
    "customer_id", "event_id", "event_dttm", "event_type_nm", "event_desc",
    "channel_indicator_type", "channel_indicator_sub_type", "operaton_amt", "currency_iso_cd",
    "mcc_code", "pos_cd", "timezone", "session_id", "operating_system_type",
    "battery", "device_system_version", "screen_size", "developer_tools",
    "phone_voip_call_state", "web_rdp_connection", "compromised"
]

FINAL_FEATURE_COLS = [
    # raw categorical-ish
    "customer_id", "event_type_nm", "event_desc", "channel_indicator_type",
    "channel_indicator_sub_type", "currency_iso_cd", "mcc_code_i", "pos_cd", "timezone",
    "operating_system_type", "phone_voip_call_state", "web_rdp_connection",
    "developer_tools_i", "compromised_i",
    # event numeric
    "amt", "amt_log_abs", "amt_is_negative", "hour", "weekday", "day", "month",
    "is_weekend", "event_day_number", "battery_pct", "os_ver_major", "screen_w",
    "screen_h", "screen_pixels", "screen_ratio", "session_id",
    # sequence
    "cust_prev_events", "cust_prev_amt_mean", "cust_prev_amt_std", "sec_since_prev_event",
    "amt_delta_prev", "cnt_prev_same_type", "cnt_prev_same_desc", "cnt_prev_same_mcc",
    "cnt_prev_same_subtype", "cnt_prev_same_session", "sec_since_prev_same_type",
    "sec_since_prev_same_desc", "events_before_today",
]

CAT_COLS = [
    "customer_id", "event_type_nm", "event_desc", "channel_indicator_type",
    "channel_indicator_sub_type", "currency_iso_cd", "mcc_code_i", "pos_cd",
    "timezone", "operating_system_type", "phone_voip_call_state", "web_rdp_connection",
    "developer_tools_i", "compromised_i",
]

META_COLS = [
    "event_id", "period", "event_ts", "is_train_sample", "is_test", "train_target_raw", "target_bin"
]

PRIOR_COL_DEFS = {
    "event_desc": pl.col("event_desc").cast(pl.Int32, strict=False).fill_null(-1).alias("event_desc"),
    "mcc_code_i": pl.col("mcc_code").cast(pl.Int32, strict=False).fill_null(-1).alias("mcc_code_i"),
    "timezone": pl.col("timezone").cast(pl.Int32, strict=False).fill_null(-1).alias("timezone"),
    "operating_system_type": pl.col("operating_system_type").cast(pl.Int16, strict=False).fill_null(-1).alias("operating_system_type"),
    "channel_indicator_sub_type": pl.col("channel_indicator_sub_type").cast(pl.Int16, strict=False).fill_null(-1).alias("channel_indicator_sub_type"),
    "event_type_nm": pl.col("event_type_nm").cast(pl.Int32, strict=False).fill_null(-1).alias("event_type_nm"),
    "pos_cd": pl.col("pos_cd").cast(pl.Int16, strict=False).fill_null(-1).alias("pos_cd"),
}

TASK_ENSEMBLES: Dict[str, List[Dict[str, Any]]] = {
    "main": [
        {"iterations": 6000, "learning_rate": 0.05, "depth": 8, "l2_leaf_reg": 8.0, "random_strength": 1.0, "bagging_temperature": 0.0, "seed": 42},
        {"iterations": 7000, "learning_rate": 0.04, "depth": 9, "l2_leaf_reg": 10.0, "random_strength": 0.6, "bagging_temperature": 0.5, "seed": 52},
        {"iterations": 8000, "learning_rate": 0.035, "depth": 10, "l2_leaf_reg": 12.0, "random_strength": 0.3, "bagging_temperature": 1.0, "seed": 62},
    ],
    "recent": [
        {"iterations": 6000, "learning_rate": 0.05, "depth": 8, "l2_leaf_reg": 8.0, "random_strength": 1.0, "bagging_temperature": 0.0, "seed": 43},
        {"iterations": 7000, "learning_rate": 0.04, "depth": 9, "l2_leaf_reg": 10.0, "random_strength": 0.6, "bagging_temperature": 0.5, "seed": 53},
        {"iterations": 8000, "learning_rate": 0.035, "depth": 10, "l2_leaf_reg": 12.0, "random_strength": 0.3, "bagging_temperature": 1.0, "seed": 63},
    ],
    "suspicious": [
        {"iterations": 6000, "learning_rate": 0.05, "depth": 8, "l2_leaf_reg": 8.0, "random_strength": 1.0, "bagging_temperature": 0.0, "seed": 44},
        {"iterations": 7500, "learning_rate": 0.04, "depth": 9, "l2_leaf_reg": 10.0, "random_strength": 0.5, "bagging_temperature": 0.5, "seed": 54},
    ],
    "red_given_susp": [
        {"iterations": 5000, "learning_rate": 0.05, "depth": 8, "l2_leaf_reg": 7.0, "random_strength": 1.0, "bagging_temperature": 0.0, "seed": 45},
        {"iterations": 6500, "learning_rate": 0.04, "depth": 9, "l2_leaf_reg": 9.0, "random_strength": 0.5, "bagging_temperature": 0.5, "seed": 55},
    ],
}


# ----------------------------- UTILS -----------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--cache-dir", type=Path, default=Path("cache"))
    p.add_argument("--out-dir", type=Path, default=Path("out_guardian_ensemble"))
    p.add_argument("--use-gpu", action="store_true", default=False)
    p.add_argument("--devices", type=str, default="0")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--neg-sample-mod-recent", type=int, default=10)
    p.add_argument("--neg-sample-mod-old", type=int, default=30)
    p.add_argument("--neg-sample-border", type=str, default="2025-04-01 00:00:00")
    p.add_argument("--val-start", type=str, default="2025-05-01")
    p.add_argument("--recent-border", type=str, default="2025-02-01")
    p.add_argument("--force-rebuild-features", action="store_true")
    p.add_argument("--force-rebuild-priors", action="store_true")
    p.add_argument("--retrain-on-full", action="store_true", default=False)
    p.add_argument("--save-models", action="store_true", default=False)
    p.add_argument("--save-holdout-models", action="store_true", default=False)
    return p.parse_args()


def sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -40, 40)
    return 1.0 / (1.0 + np.exp(-x))


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-8, 1.0 - 1e-8)
    return np.log(p / (1.0 - p))


def make_main_like_weights(raw_target: np.ndarray) -> np.ndarray:
    # raw_target: 1=red, 0=yellow, -1=green sampled
    return np.where(raw_target == 1, 10.0, np.where(raw_target == 0, 2.5, 1.0)).astype(np.float32)


def make_suspicious_weights(raw_target: np.ndarray) -> np.ndarray:
    # (red+yellow) vs green
    return np.where(raw_target != -1, 6.0, 1.2).astype(np.float32)


def make_red_given_susp_weights(raw_target: np.ndarray) -> np.ndarray:
    # red vs yellow on labeled only
    return np.where(raw_target == 1, 2.2, 1.0).astype(np.float32)


def blend_member_logits(preds: List[np.ndarray], weights: List[float]) -> np.ndarray:
    if len(preds) == 1:
        return preds[0]
    w = np.asarray(weights, dtype=np.float64)
    w = w / w.sum()
    out = np.zeros_like(preds[0], dtype=np.float64)
    for wi, pi in zip(w, preds):
        out += wi * pi
    return out.astype(np.float32)


# ----------------------------- FEATURE ENGINEERING -----------------------------

def dedup_pretest_test_for_part(data_dir: Path, part_id: int) -> pl.LazyFrame:
    custs_lf = (
        pl.scan_parquet(data_dir / f"pretrain_part_{part_id}.parquet")
        .select("customer_id")
        .unique()
    )

    pretest_lf = (
        pl.scan_parquet(data_dir / "pretest.parquet")
        .select(BASE_COLS)
        .join(custs_lf, on="customer_id", how="inner")
        .with_columns([
            pl.lit("pretest").alias("period"),
            pl.lit(0).alias("__test_priority"),
        ])
        .unique(subset=["customer_id", "event_id", "event_dttm"], keep="first")
    )

    test_lf = (
        pl.scan_parquet(data_dir / "test.parquet")
        .select(BASE_COLS)
        .join(custs_lf, on="customer_id", how="inner")
        .with_columns([
            pl.lit("test").alias("period"),
            pl.lit(1).alias("__test_priority"),
        ])
        .unique(subset=["customer_id", "event_id", "event_dttm"], keep="first")
    )

    return (
        pl.concat([test_lf, pretest_lf], how="vertical_relaxed")
        .sort(["customer_id", "event_id", "__test_priority", "event_dttm"], descending=[False, False, True, False])
        .unique(subset=["customer_id", "event_id"], keep="first")
        .drop("__test_priority")
    )


def period_frames_for_part(data_dir: Path, part_id: int) -> pl.LazyFrame:
    pretrain_lf = (
        pl.scan_parquet(data_dir / f"pretrain_part_{part_id}.parquet")
        .select(BASE_COLS)
        .with_columns(pl.lit("pretrain").alias("period"))
    )
    train_lf = (
        pl.scan_parquet(data_dir / f"train_part_{part_id}.parquet")
        .select(BASE_COLS)
        .with_columns(pl.lit("train").alias("period"))
    )
    test_hist_lf = dedup_pretest_test_for_part(data_dir, part_id)
    return pl.concat([pretrain_lf, train_lf, test_hist_lf], how="vertical_relaxed")


def build_features_for_part(
    data_dir: Path,
    cache_dir: Path,
    labels_lf: pl.LazyFrame,
    part_id: int,
    seed: int,
    neg_sample_mod_recent: int,
    neg_sample_mod_old: int,
    neg_sample_border: str,
    force: bool = False,
) -> Path:
    out_path = cache_dir / f"features_part_{part_id}.parquet"
    if out_path.exists() and (not force):
        print(f"[part {part_id}] use cache -> {out_path.name}")
        return out_path

    print(f"[part {part_id}] building features...")
    lf = period_frames_for_part(data_dir, part_id)

    lf = (
        lf.with_columns([
            pl.col("event_dttm").str.strptime(pl.Datetime, format="%Y-%m-%d %H:%M:%S", strict=False).alias("event_ts"),
            pl.col("operaton_amt").cast(pl.Float64).alias("amt"),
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
        ])
        .drop([
            "event_dttm", "operaton_amt", "mcc_code", "battery",
            "device_system_version", "screen_size", "developer_tools", "compromised"
        ])
        .sort(["customer_id", "event_ts", "event_id"])
    )

    lf = lf.join(labels_lf, on="event_id", how="left")
    lf = lf.with_columns([
        pl.when(pl.col("period") == "train")
        .then(pl.when(pl.col("target").is_null()).then(pl.lit(-1)).otherwise(pl.col("target")))
        .otherwise(pl.lit(None))
        .alias("train_target_raw")
    ])

    border_expr = pl.lit(neg_sample_border).str.strptime(pl.Datetime, format="%Y-%m-%d %H:%M:%S", strict=False)
    lf = lf.with_columns([
        (
            (pl.col("period") == "train") &
            (pl.col("train_target_raw") == -1) &
            (
                (
                    (pl.col("event_ts") >= border_expr) &
                    ((pl.struct(["event_id", "customer_id"]).hash(seed=seed) % neg_sample_mod_recent) == 0)
                ) |
                (
                    (pl.col("event_ts") < border_expr) &
                    ((pl.struct(["event_id", "customer_id"]).hash(seed=seed + 17) % neg_sample_mod_old) == 0)
                )
            )
        ).alias("keep_green")
    ])

    lf = lf.with_columns([
        ((pl.col("period") == "train") & ((pl.col("train_target_raw") != -1) | pl.col("keep_green"))).alias("is_train_sample"),
        (pl.col("period") == "test").alias("is_test"),

        pl.col("event_ts").dt.hour().cast(pl.Int8).alias("hour"),
        pl.col("event_ts").dt.weekday().cast(pl.Int8).alias("weekday"),
        pl.col("event_ts").dt.day().cast(pl.Int8).alias("day"),
        pl.col("event_ts").dt.month().cast(pl.Int8).alias("month"),
        (pl.col("event_ts").dt.weekday() >= 5).cast(pl.Int8).alias("is_weekend"),
        (pl.col("event_ts").dt.epoch("s") // 86400).cast(pl.Int32).alias("event_day_number"),
        pl.col("event_ts").dt.date().alias("event_date"),

        pl.col("amt").abs().log1p().cast(pl.Float32).alias("amt_log_abs"),
        (pl.col("amt") < 0).cast(pl.Int8).alias("amt_is_negative"),
        (pl.col("screen_w").cast(pl.Int32) * pl.col("screen_h").cast(pl.Int32)).alias("screen_pixels"),
        pl.when((pl.col("screen_h") > 0) & (pl.col("screen_w") > 0))
        .then(pl.col("screen_w").cast(pl.Float32) / pl.col("screen_h").cast(pl.Float32))
        .otherwise(0.0)
        .alias("screen_ratio"),
    ])

    lf = lf.with_columns([
        pl.cum_count("event_id").over("customer_id").cast(pl.Int32).alias("cust_event_idx"),
        pl.col("amt").cum_sum().over("customer_id").alias("cust_cum_amt"),
        (pl.col("amt") * pl.col("amt")).cum_sum().over("customer_id").alias("cust_cum_amt_sq"),
        pl.col("event_ts").shift(1).over("customer_id").alias("prev_event_ts"),
        pl.col("amt").shift(1).over("customer_id").alias("prev_amt"),

        (pl.cum_count("event_id").over(["customer_id", "event_type_nm"]) - 1).cast(pl.Int16).alias("cnt_prev_same_type"),
        (pl.cum_count("event_id").over(["customer_id", "event_desc"]) - 1).cast(pl.Int16).alias("cnt_prev_same_desc"),
        (pl.cum_count("event_id").over(["customer_id", "mcc_code_i"]) - 1).cast(pl.Int16).alias("cnt_prev_same_mcc"),
        (pl.cum_count("event_id").over(["customer_id", "channel_indicator_sub_type"]) - 1).cast(pl.Int16).alias("cnt_prev_same_subtype"),
        (pl.cum_count("event_id").over(["customer_id", "session_id"]) - 1).cast(pl.Int16).alias("cnt_prev_same_session"),

        pl.col("event_ts").shift(1).over(["customer_id", "event_type_nm"]).alias("prev_same_type_ts"),
        pl.col("event_ts").shift(1).over(["customer_id", "event_desc"]).alias("prev_same_desc_ts"),
    ])

    lf = lf.with_columns([
        (pl.col("cust_event_idx") - 1).cast(pl.Int32).alias("cust_prev_events"),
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
        (pl.cum_count("event_id").over(["customer_id", "event_date"]) - 1).cast(pl.Int16).alias("events_before_today"),
    ])

    lf = lf.with_columns([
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
    ])

    lf = lf.with_columns([
        pl.when(pl.col("is_train_sample"))
        .then((pl.col("train_target_raw") == 1).cast(pl.Int8))
        .otherwise(pl.lit(None))
        .alias("target_bin")
    ])

    select_cols = ["event_id", "period", "event_ts", "is_train_sample", "is_test", "train_target_raw", "target_bin"] + FINAL_FEATURE_COLS
    out_df = (
        lf.filter(pl.col("is_train_sample") | pl.col("is_test"))
        .select(select_cols)
        .collect()
    )

    out_df.write_parquet(out_path, compression="zstd")
    n_train = int(out_df.filter(pl.col("is_train_sample")).height)
    n_test = int(out_df.filter(pl.col("is_test")).height)
    print(f"[part {part_id}] done: rows={out_df.height:,}, train_sample={n_train:,}, test={n_test:,}")

    del out_df
    gc.collect()
    return out_path


# ----------------------------- PRIORS -----------------------------

def train_scan_with_expr(data_dir: Path, expr: pl.Expr) -> pl.LazyFrame:
    return pl.concat(
        [
            pl.scan_parquet(data_dir / f"train_part_{i}.parquet").select([pl.col("event_id"), expr])
            for i in [1, 2, 3]
        ],
        how="vertical_relaxed",
    )


def build_prior_table(
    data_dir: Path,
    cache_dir: Path,
    labels_lf: pl.LazyFrame,
    key_name: str,
    expr: pl.Expr,
    force: bool = False,
) -> pl.DataFrame:
    out_path = cache_dir / f"prior_{key_name}.parquet"
    if out_path.exists() and (not force):
        return pl.read_parquet(out_path)

    print(f"Building priors for: {key_name}")
    lf = train_scan_with_expr(data_dir, expr)

    cnt_col = f"prior_{key_name}_cnt"
    lbl_cnt_col = f"prior_{key_name}_lbl_cnt"
    red_cnt_col = f"prior_{key_name}_red_cnt"
    yellow_cnt_col = f"prior_{key_name}_yellow_cnt"

    total = lf.group_by(key_name).len().rename({"len": cnt_col})
    labeled = (
        lf.join(labels_lf, on="event_id", how="inner")
        .group_by(key_name)
        .agg([
            pl.len().alias(lbl_cnt_col),
            pl.sum("target").cast(pl.Float64).alias(red_cnt_col),
            (pl.len() - pl.sum("target")).cast(pl.Float64).alias(yellow_cnt_col),
        ])
    )

    prior = (
        total.join(labeled, on=key_name, how="left")
        .with_columns([
            pl.col(lbl_cnt_col).fill_null(0.0),
            pl.col(red_cnt_col).fill_null(0.0),
            pl.col(yellow_cnt_col).fill_null(0.0),
        ])
        .with_columns([
            ((pl.col(red_cnt_col) + 1.0) / (pl.col(cnt_col) + 200.0)).cast(pl.Float32).alias(f"prior_{key_name}_red_rate_all"),
            ((pl.col(yellow_cnt_col) + 1.0) / (pl.col(cnt_col) + 200.0)).cast(pl.Float32).alias(f"prior_{key_name}_yellow_rate_all"),
            ((pl.col(lbl_cnt_col) + 1.0) / (pl.col(cnt_col) + 200.0)).cast(pl.Float32).alias(f"prior_{key_name}_labeled_rate_all"),
            ((pl.col(red_cnt_col) + 1.0) / (pl.col(lbl_cnt_col) + 2.0)).cast(pl.Float32).alias(f"prior_{key_name}_red_share_labeled"),
            ((pl.col(yellow_cnt_col) + 1.0) / (pl.col(lbl_cnt_col) + 2.0)).cast(pl.Float32).alias(f"prior_{key_name}_yellow_share_labeled"),
            ((pl.col(red_cnt_col) + 1.0) / (pl.col(yellow_cnt_col) + 1.0)).cast(pl.Float32).alias(f"prior_{key_name}_red_to_yellow_ratio"),
            (((pl.col(yellow_cnt_col) + 1.0) / (pl.col(lbl_cnt_col) + 2.0)) - ((pl.col(red_cnt_col) + 1.0) / (pl.col(lbl_cnt_col) + 2.0))).cast(pl.Float32).alias(f"prior_{key_name}_yellow_minus_red_share"),
        ])
        .select([
            key_name,
            cnt_col,
            f"prior_{key_name}_red_rate_all",
            f"prior_{key_name}_yellow_rate_all",
            f"prior_{key_name}_labeled_rate_all",
            f"prior_{key_name}_red_share_labeled",
            f"prior_{key_name}_yellow_share_labeled",
            f"prior_{key_name}_red_to_yellow_ratio",
            f"prior_{key_name}_yellow_minus_red_share",
        ])
        .collect()
    )

    prior.write_parquet(out_path, compression="zstd")
    return prior


def add_priors(features: pl.DataFrame, data_dir: Path, cache_dir: Path, labels_lf: pl.LazyFrame, force: bool = False) -> Tuple[pl.DataFrame, List[str]]:
    prior_feature_cols: List[str] = []
    for key_name, expr in PRIOR_COL_DEFS.items():
        prior_df = build_prior_table(data_dir, cache_dir, labels_lf, key_name, expr, force=force)
        features = features.join(prior_df, on=key_name, how="left")
        prior_feature_cols.extend([c for c in prior_df.columns if c != key_name])

    fill_exprs = [pl.col(c).fill_null(pl.col(c).mean()).alias(c) for c in prior_feature_cols]
    if fill_exprs:
        features = features.with_columns(fill_exprs)

    yellow_rate_cols = [c for c in prior_feature_cols if c.endswith("_yellow_rate_all")]
    yellow_share_cols = [c for c in prior_feature_cols if c.endswith("_yellow_share_labeled")]
    red_share_cols = [c for c in prior_feature_cols if c.endswith("_red_share_labeled")]
    ratio_cols = [c for c in prior_feature_cols if c.endswith("_red_to_yellow_ratio")]

    exprs = []
    if yellow_rate_cols:
        exprs.append(pl.mean_horizontal([pl.col(c) for c in yellow_rate_cols]).cast(pl.Float32).alias("yellow_risk_mean_all"))
    if yellow_share_cols:
        exprs.append(pl.mean_horizontal([pl.col(c) for c in yellow_share_cols]).cast(pl.Float32).alias("yellow_risk_mean_labeled"))
    if red_share_cols and yellow_share_cols:
        exprs.append((pl.mean_horizontal([pl.col(c) for c in yellow_share_cols]) - pl.mean_horizontal([pl.col(c) for c in red_share_cols])).cast(pl.Float32).alias("yellow_minus_red_risk_mean"))
    if ratio_cols:
        exprs.append(pl.mean_horizontal([pl.col(c) for c in ratio_cols]).cast(pl.Float32).alias("red_to_yellow_ratio_mean"))

    if exprs:
        features = features.with_columns(exprs)
        prior_feature_cols.extend([e.meta.output_name() for e in exprs])

    return features, prior_feature_cols


# ----------------------------- MODELING -----------------------------

def prepare_matrices(features: pl.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, List[str], List[str], List[str]]:
    train_pl = features.filter(pl.col("is_train_sample")).with_columns([pl.col("target_bin").cast(pl.Int8)])
    test_pl = features.filter(pl.col("is_test"))

    print("Train sample:", train_pl.shape)
    print("Test rows:", test_pl.shape)

    train_df = train_pl.to_pandas()
    test_df = test_pl.to_pandas()

    del features, train_pl, test_pl
    gc.collect()

    train_df["event_ts"] = pd.to_datetime(train_df["event_ts"])
    test_df["event_ts"] = pd.to_datetime(test_df["event_ts"])

    feature_cols = [c for c in train_df.columns if c not in META_COLS]
    for bad_col in ["target", "keep_green", "event_date"]:
        if bad_col in feature_cols:
            feature_cols.remove(bad_col)

    cat_cols = [c for c in CAT_COLS if c in feature_cols]
    num_cols = [c for c in feature_cols if c not in cat_cols]

    for c in cat_cols:
        train_df[c] = train_df[c].fillna(-1).astype(np.int64)
        test_df[c] = test_df[c].fillna(-1).astype(np.int64)

    medians = train_df[num_cols].median(numeric_only=True)
    train_df[num_cols] = train_df[num_cols].fillna(medians)
    test_df[num_cols] = test_df[num_cols].fillna(medians)

    train_df = train_df.sort_values("event_ts").reset_index(drop=True)

    print("Features:", len(feature_cols))
    print("Categorical features:", len(cat_cols))
    print("Numerical features:", len(num_cols))
    return train_df, test_df, feature_cols, cat_cols, num_cols


def fit_single_catboost_holdout(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    w_val: np.ndarray,
    cat_cols: List[str],
    params: Dict[str, Any],
    use_gpu: bool,
    devices: str,
    model_name: str,
) -> Tuple[CatBoostClassifier, int, float, Dict[str, Any], np.ndarray]:
    params = params.copy()
    seed = int(params.pop("seed"))
    params.update({
        "loss_function": "Logloss",
        "eval_metric": "AUC",
        "random_seed": seed,
        "allow_writing_files": False,
        "verbose": 200,
        "metric_period": 100,
        "bootstrap_type": "Bayesian",
    })

    if use_gpu:
        params.update({"task_type": "GPU", "devices": devices})
    else:
        params.update({"task_type": "CPU", "thread_count": max(1, (os.cpu_count() or 4) - 1)})

    train_pool = Pool(X_tr, y_tr, weight=w_tr, cat_features=cat_cols)
    val_pool = Pool(X_val, y_val, weight=w_val, cat_features=cat_cols)

    try:
        model = CatBoostClassifier(**params)
        model.fit(train_pool, eval_set=val_pool, use_best_model=True)
    except Exception as e:
        print(f"{model_name}: GPU fit failed, fallback to CPU: {e}")
        params.pop("devices", None)
        params["task_type"] = "CPU"
        params["thread_count"] = max(1, (os.cpu_count() or 4) - 1)
        model = CatBoostClassifier(**params)
        model.fit(train_pool, eval_set=val_pool, use_best_model=True)

    val_raw = model.predict(val_pool, prediction_type="RawFormulaVal")
    val_ap = average_precision_score(y_val, val_raw)
    best_iter = model.get_best_iteration()
    if best_iter is None or best_iter <= 0:
        best_iter = int(params.get("iterations", 1000))

    print(f"{model_name}: best_iter={best_iter}, val_pr_auc={val_ap:.6f}")
    return model, int(best_iter), float(val_ap), params, val_raw


def fit_task_ensemble_holdout(
    task_name: str,
    ensemble_cfgs: List[Dict[str, Any]],
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    w_val: np.ndarray,
    cat_cols: List[str],
    use_gpu: bool,
    devices: str,
    save_holdout_dir: Path | None = None,
) -> Dict[str, Any]:
    models: List[CatBoostClassifier] = []
    model_infos: List[Dict[str, Any]] = []
    val_preds: List[np.ndarray] = []

    for i, cfg in enumerate(ensemble_cfgs):
        name = f"{task_name}[{i}]"
        model, best_iter, ap, used_params, val_raw = fit_single_catboost_holdout(
            X_tr=X_tr, y_tr=y_tr, w_tr=w_tr,
            X_val=X_val, y_val=y_val, w_val=w_val,
            cat_cols=cat_cols, params=cfg,
            use_gpu=use_gpu, devices=devices,
            model_name=name,
        )
        models.append(model)
        val_preds.append(val_raw.astype(np.float32))
        model_infos.append({
            "member_id": i,
            "best_iter": int(best_iter),
            "val_pr_auc": float(ap),
            "params": used_params,
        })
        if save_holdout_dir is not None:
            save_holdout_dir.mkdir(parents=True, exist_ok=True)
            model.save_model(str(save_holdout_dir / f"{task_name}_holdout_{i}.cbm"))

    member_weights = [max(1e-6, info["val_pr_auc"]) for info in model_infos]
    ensemble_val = blend_member_logits(val_preds, member_weights)
    ensemble_ap = average_precision_score(y_val, ensemble_val)
    print(f"{task_name}: ensemble holdout PR-AUC={ensemble_ap:.6f}")

    return {
        "task_name": task_name,
        "models": models,
        "model_infos": model_infos,
        "member_weights": member_weights,
        "val_pred": ensemble_val,
        "val_member_preds": val_preds,
        "val_pr_auc": float(ensemble_ap),
    }


def refit_full_catboost(
    X: pd.DataFrame,
    y: np.ndarray,
    w: np.ndarray,
    cat_cols: List[str],
    base_params: Dict[str, Any],
    best_iter: int,
    use_gpu: bool,
    devices: str,
) -> CatBoostClassifier:
    params = base_params.copy()
    params.pop("od_type", None)
    params.pop("od_wait", None)
    params["iterations"] = int(max(300, best_iter))
    if use_gpu:
        params["task_type"] = "GPU"
        params["devices"] = devices
    else:
        params["task_type"] = "CPU"
        params["thread_count"] = max(1, (os.cpu_count() or 4) - 1)

    y_arr = np.asarray(y)
    w_arr = np.asarray(w, dtype=np.float32)
    if w_arr.ndim == 0:
        w_arr = np.full(shape=(len(y_arr),), fill_value=float(w_arr), dtype=np.float32)
    elif w_arr.shape[0] != len(y_arr):
        fill_value = float(np.nanmean(w_arr)) if w_arr.size > 0 else 1.0
        if not np.isfinite(fill_value):
            fill_value = 1.0
        w_arr = np.full(shape=(len(y_arr),), fill_value=fill_value, dtype=np.float32)

    pool = Pool(X, y_arr, weight=w_arr, cat_features=cat_cols)
    model = CatBoostClassifier(**params)
    model.fit(pool, verbose=200)
    return model


def refit_full_task_ensemble(
    task_name: str,
    holdout_result: Dict[str, Any],
    X_full: pd.DataFrame,
    y_full: np.ndarray,
    w_full: np.ndarray,
    cat_cols: List[str],
    use_gpu: bool,
    devices: str,
    save_dir: Path | None = None,
) -> Dict[str, Any]:
    final_models: List[CatBoostClassifier] = []
    for info in holdout_result["model_infos"]:
        print(f"Refit full {task_name} member {info['member_id']} ...")
        model = refit_full_catboost(
            X=X_full,
            y=y_full,
            w=w_full,
            cat_cols=cat_cols,
            base_params=info["params"],
            best_iter=info["best_iter"],
            use_gpu=use_gpu,
            devices=devices,
        )
        final_models.append(model)
        if save_dir is not None:
            save_dir.mkdir(parents=True, exist_ok=True)
            model.save_model(str(save_dir / f"{task_name}_{info['member_id']}.cbm"))

    return {
        "task_name": task_name,
        "models": final_models,
        "member_weights": holdout_result["member_weights"],
        "model_infos": holdout_result["model_infos"],
    }


def predict_task_ensemble_raw(models: List[CatBoostClassifier], member_weights: List[float], X: pd.DataFrame, cat_cols: List[str]) -> np.ndarray:
    pool = Pool(X, cat_features=cat_cols)
    member_preds: List[np.ndarray] = []
    for model in models:
        member_preds.append(model.predict(pool, prediction_type="RawFormulaVal").astype(np.float32))
    return blend_member_logits(member_preds, member_weights)


# ----------------------------- MAIN -----------------------------

def main() -> None:
    args = parse_args()
    data_dir: Path = args.data_dir
    cache_dir: Path = args.cache_dir
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    models_dir = out_dir / "models"
    cache_dir.mkdir(parents=True, exist_ok=True)

    print("DATA_DIR:", data_dir.resolve())
    print("CACHE_DIR:", cache_dir.resolve())
    print("OUT_DIR:", out_dir.resolve())

    labels_lf = pl.scan_parquet(data_dir / "train_labels.parquet")
    labels_df = pl.read_parquet(data_dir / "train_labels.parquet")
    print("Labels:", labels_df.shape)

    feature_paths = []
    for part_id in [1, 2, 3]:
        path = build_features_for_part(
            data_dir=data_dir,
            cache_dir=cache_dir,
            labels_lf=labels_lf,
            part_id=part_id,
            seed=args.seed,
            neg_sample_mod_recent=args.neg_sample_mod_recent,
            neg_sample_mod_old=args.neg_sample_mod_old,
            neg_sample_border=args.neg_sample_border,
            force=args.force_rebuild_features,
        )
        feature_paths.append(path)

    features = pl.concat([pl.scan_parquet(p) for p in feature_paths], how="vertical_relaxed").collect()
    print("Feature table shape:", features.shape)
    print("Train sample rows:", features.filter(pl.col("is_train_sample")).height)
    print("Test rows:", features.filter(pl.col("is_test")).height)

    features, prior_feature_cols = add_priors(
        features=features,
        data_dir=data_dir,
        cache_dir=cache_dir,
        labels_lf=labels_lf,
        force=args.force_rebuild_priors,
    )
    print("Feature table after priors:", features.shape)
    print("Added priors:", len(prior_feature_cols), "columns")

    train_df, test_df, feature_cols, cat_cols, _ = prepare_matrices(features)

    val_start = pd.Timestamp(args.val_start)
    recent_border = pd.Timestamp(args.recent_border)
    val_mask = train_df["event_ts"] >= val_start
    raw_target = train_df["train_target_raw"].values
    y_main = train_df["target_bin"].astype(np.int8).values
    X_all = train_df[feature_cols]

    # ---------------- MAIN ----------------
    print("\n=== HOLDOUT: MAIN ===")
    X_main_tr = X_all.loc[~val_mask]
    y_main_tr = y_main[~val_mask]
    w_main_tr = make_main_like_weights(raw_target[~val_mask])

    X_main_val = X_all.loc[val_mask]
    y_main_val = y_main[val_mask]
    w_main_val = make_main_like_weights(raw_target[val_mask])

    holdout_main = fit_task_ensemble_holdout(
        task_name="main",
        ensemble_cfgs=TASK_ENSEMBLES["main"],
        X_tr=X_main_tr, y_tr=y_main_tr, w_tr=w_main_tr,
        X_val=X_main_val, y_val=y_main_val, w_val=w_main_val,
        cat_cols=cat_cols,
        use_gpu=args.use_gpu,
        devices=args.devices,
        save_holdout_dir=(models_dir if args.save_holdout_models else None),
    )

    # ---------------- RECENT ----------------
    print("\n=== HOLDOUT: RECENT ===")
    recent_mask = (train_df["event_ts"] >= recent_border) | (train_df["train_target_raw"] != -1)
    recent_train_mask = recent_mask & (~val_mask)
    recent_val_mask = recent_mask & val_mask

    holdout_recent = fit_task_ensemble_holdout(
        task_name="recent",
        ensemble_cfgs=TASK_ENSEMBLES["recent"],
        X_tr=train_df.loc[recent_train_mask, feature_cols],
        y_tr=train_df.loc[recent_train_mask, "target_bin"].astype(np.int8).values,
        w_tr=make_main_like_weights(train_df.loc[recent_train_mask, "train_target_raw"].values),
        X_val=train_df.loc[recent_val_mask, feature_cols],
        y_val=train_df.loc[recent_val_mask, "target_bin"].astype(np.int8).values,
        w_val=make_main_like_weights(train_df.loc[recent_val_mask, "train_target_raw"].values),
        cat_cols=cat_cols,
        use_gpu=args.use_gpu,
        devices=args.devices,
        save_holdout_dir=(models_dir if args.save_holdout_models else None),
    )

    # align recent val predictions to global val frame
    val_index = train_df.index[val_mask]
    recent_val_index = train_df.index[recent_val_mask]
    recent_pred_map = pd.Series(holdout_recent["val_pred"], index=recent_val_index)
    recent_pred_aligned = recent_pred_map.reindex(val_index).fillna(recent_pred_map.mean()).values.astype(np.float32)

    # ---------------- SUSPICIOUS ----------------
    print("\n=== HOLDOUT: SUSPICIOUS ===")
    y_susp = (raw_target != -1).astype(np.int8)
    holdout_susp = fit_task_ensemble_holdout(
        task_name="suspicious",
        ensemble_cfgs=TASK_ENSEMBLES["suspicious"],
        X_tr=X_all.loc[~val_mask],
        y_tr=y_susp[~val_mask],
        w_tr=make_suspicious_weights(raw_target[~val_mask]),
        X_val=X_all.loc[val_mask],
        y_val=y_susp[val_mask],
        w_val=make_suspicious_weights(raw_target[val_mask]),
        cat_cols=cat_cols,
        use_gpu=args.use_gpu,
        devices=args.devices,
        save_holdout_dir=(models_dir if args.save_holdout_models else None),
    )

    # ---------------- RED|SUSP ----------------
    print("\n=== HOLDOUT: RED|SUSP ===")
    labeled_mask = raw_target != -1
    labeled_train_mask = labeled_mask & (~val_mask)
    labeled_val_mask = labeled_mask & val_mask

    holdout_rg = fit_task_ensemble_holdout(
        task_name="red_given_susp",
        ensemble_cfgs=TASK_ENSEMBLES["red_given_susp"],
        X_tr=train_df.loc[labeled_train_mask, feature_cols],
        y_tr=train_df.loc[labeled_train_mask, "target_bin"].astype(np.int8).values,
        w_tr=make_red_given_susp_weights(train_df.loc[labeled_train_mask, "train_target_raw"].values),
        X_val=train_df.loc[labeled_val_mask, feature_cols],
        y_val=train_df.loc[labeled_val_mask, "target_bin"].astype(np.int8).values,
        w_val=make_red_given_susp_weights(train_df.loc[labeled_val_mask, "train_target_raw"].values),
        cat_cols=cat_cols,
        use_gpu=args.use_gpu,
        devices=args.devices,
        save_holdout_dir=(models_dir if args.save_holdout_models else None),
    )

    # global validation
    pred_main_val = holdout_main["val_pred"]
    pred_recent_val = recent_pred_aligned
    pred_susp_val = holdout_susp["val_pred"]

    rg_val_map = pd.Series(holdout_rg["val_pred"], index=train_df.index[labeled_val_mask])
    rg_pred_aligned = rg_val_map.reindex(val_index).fillna(rg_val_map.mean()).values.astype(np.float32)

    pred_prod_val = logit(sigmoid(pred_susp_val) * sigmoid(rg_pred_aligned))

    best_ap = -1.0
    best_w: Tuple[float, float, float] | None = None
    for blend_w_main in np.arange(0.30, 0.91, 0.05):
        for blend_w_recent in np.arange(0.00, 0.41, 0.05):
            blend_w_prod = 1.0 - blend_w_main - blend_w_recent
            if blend_w_prod < 0:
                continue
            blend = blend_w_main * pred_main_val + blend_w_recent * pred_recent_val + blend_w_prod * pred_prod_val
            ap = average_precision_score(y_main_val, blend)
            if ap > best_ap:
                best_ap = float(ap)
                best_w = (float(blend_w_main), float(blend_w_recent), float(blend_w_prod))

    assert best_w is not None
    print(f"Main val PR-AUC:   {average_precision_score(y_main_val, pred_main_val):.6f}")
    print(f"Recent val PR-AUC: {average_precision_score(y_main_val, pred_recent_val):.6f}")
    print(f"Prod val PR-AUC:   {average_precision_score(y_main_val, pred_prod_val):.6f}")
    print("Best blend weights (main,recent,prod):", best_w)
    print(f"Best blended val PR-AUC: {best_ap:.6f}")

    # free holdout-only models if we refit from scratch
    if args.retrain_on_full:
        del holdout_main["models"], holdout_recent["models"], holdout_susp["models"], holdout_rg["models"]
        gc.collect()

        print("\n=== REFIT FULL ===")
        final_main = refit_full_task_ensemble(
            "main", holdout_main,
            X_full=X_all,
            y_full=y_main,
            w_full=make_main_like_weights(raw_target),
            cat_cols=cat_cols,
            use_gpu=args.use_gpu,
            devices=args.devices,
            save_dir=(models_dir if args.save_models else None),
        )
        final_recent = refit_full_task_ensemble(
            "recent", holdout_recent,
            X_full=train_df.loc[recent_mask, feature_cols],
            y_full=train_df.loc[recent_mask, "target_bin"].astype(np.int8).values,
            w_full=make_main_like_weights(train_df.loc[recent_mask, "train_target_raw"].values),
            cat_cols=cat_cols,
            use_gpu=args.use_gpu,
            devices=args.devices,
            save_dir=(models_dir if args.save_models else None),
        )
        final_susp = refit_full_task_ensemble(
            "suspicious", holdout_susp,
            X_full=X_all,
            y_full=y_susp,
            w_full=make_suspicious_weights(raw_target),
            cat_cols=cat_cols,
            use_gpu=args.use_gpu,
            devices=args.devices,
            save_dir=(models_dir if args.save_models else None),
        )
        final_rg = refit_full_task_ensemble(
            "red_given_susp", holdout_rg,
            X_full=train_df.loc[labeled_mask, feature_cols],
            y_full=train_df.loc[labeled_mask, "target_bin"].astype(np.int8).values,
            w_full=make_red_given_susp_weights(train_df.loc[labeled_mask, "train_target_raw"].values),
            cat_cols=cat_cols,
            use_gpu=args.use_gpu,
            devices=args.devices,
            save_dir=(models_dir if args.save_models else None),
        )
    else:
        final_main = {
            "task_name": "main",
            "models": holdout_main["models"],
            "member_weights": holdout_main["member_weights"],
            "model_infos": holdout_main["model_infos"],
        }
        final_recent = {
            "task_name": "recent",
            "models": holdout_recent["models"],
            "member_weights": holdout_recent["member_weights"],
            "model_infos": holdout_recent["model_infos"],
        }
        final_susp = {
            "task_name": "suspicious",
            "models": holdout_susp["models"],
            "member_weights": holdout_susp["member_weights"],
            "model_infos": holdout_susp["model_infos"],
        }
        final_rg = {
            "task_name": "red_given_susp",
            "models": holdout_rg["models"],
            "member_weights": holdout_rg["member_weights"],
            "model_infos": holdout_rg["model_infos"],
        }

    X_test = test_df[feature_cols]
    test_pred_main = predict_task_ensemble_raw(final_main["models"], final_main["member_weights"], X_test, cat_cols)
    test_pred_recent = predict_task_ensemble_raw(final_recent["models"], final_recent["member_weights"], X_test, cat_cols)
    test_pred_susp = predict_task_ensemble_raw(final_susp["models"], final_susp["member_weights"], X_test, cat_cols)
    test_pred_rg = predict_task_ensemble_raw(final_rg["models"], final_rg["member_weights"], X_test, cat_cols)
    test_pred_prod = logit(sigmoid(test_pred_susp) * sigmoid(test_pred_rg))

    w_m, w_r, w_p = best_w
    test_pred_blend = w_m * test_pred_main + w_r * test_pred_recent + w_p * test_pred_prod

    pred_df = pd.DataFrame({
        "event_id": test_df["event_id"].values,
        "predict": test_pred_blend,
    })
    sample_submit = pd.read_csv(data_dir / "sample_submit.csv")
    submission = sample_submit[["event_id"]].merge(pred_df, on="event_id", how="left")
    missing = int(submission["predict"].isna().sum())
    print("Submission rows:", len(submission), "Missing predictions:", missing)
    assert missing == 0, "Some test event_id are missing in predictions"

    submission_path = out_dir / "submission_blend.csv"
    submission.to_csv(submission_path, index=False)
    print("Saved ->", submission_path)

    meta = {
        "val_start": args.val_start,
        "recent_border": args.recent_border,
        "neg_sample_mod_recent": args.neg_sample_mod_recent,
        "neg_sample_mod_old": args.neg_sample_mod_old,
        "neg_sample_border": args.neg_sample_border,
        "use_gpu": bool(args.use_gpu),
        "devices": args.devices,
        "retrain_on_full": bool(args.retrain_on_full),
        "save_models": bool(args.save_models),
        "main_val_pr_auc": float(average_precision_score(y_main_val, pred_main_val)),
        "recent_val_pr_auc": float(average_precision_score(y_main_val, pred_recent_val)),
        "prod_val_pr_auc": float(average_precision_score(y_main_val, pred_prod_val)),
        "best_blend_val_pr_auc": float(best_ap),
        "best_blend_weights": {"main": best_w[0], "recent": best_w[1], "prod": best_w[2]},
        "task_ensembles": {
            "main": holdout_main["model_infos"],
            "recent": holdout_recent["model_infos"],
            "suspicious": holdout_susp["model_infos"],
            "red_given_susp": holdout_rg["model_infos"],
        },
        "n_features": len(feature_cols),
        "n_cat_features": len(cat_cols),
        "n_train_rows": int(len(train_df)),
        "n_test_rows": int(len(test_df)),
        "prior_feature_count": int(len(prior_feature_cols)),
    }
    with open(out_dir / "run_info.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print("Done.")


if __name__ == "__main__":
    main()
