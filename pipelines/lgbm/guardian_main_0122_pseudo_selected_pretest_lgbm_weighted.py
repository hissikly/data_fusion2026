#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Python rewrite of main-0,122.ipynb with one deliberate modification:
uses pseudo-labeling on PRETEST after the base ensemble is trained,
but only a confident subset of PRETEST is added to the final refit.

The code keeps the original notebook logic as close as practical:
- same feature engineering
- same prior features
- same 4 CatBoost heads
- same validation / blend search
- same final blend structure

Added on top:
- PRETEST rows are kept in the feature table
- teacher ensemble scores the whole PRETEST
- confident pseudo-red / pseudo-yellow / pseudo-green rows are selected
- final MAIN / RECENT / SUSP / RED|SUSP refits use only that selected subset
"""

from pathlib import Path
import gc
import json
import os
import warnings

import numpy as np
import pandas as pd
import polars as pl

from sklearn.metrics import average_precision_score, f1_score
from catboost import CatBoostClassifier, Pool


warnings.filterwarnings("ignore")
pl.Config.set_tbl_rows(12)
pl.Config.set_tbl_cols(200)

DATA_DIR = Path(os.environ.get("GUARDIAN_DATA_DIR", "data"))
CACHE_DIR = Path(os.environ.get("GUARDIAN_CACHE_DIR", "cache"))
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# sampling negatives (green) from train period
NEG_SAMPLE_MOD_RECENT = 10  # from 2025-04-01
NEG_SAMPLE_MOD_OLD = 30     # before 2025-04-01
NEG_SAMPLE_BORDER_STR = "2025-04-01 00:00:00"

# holdout for local validation
VAL_START = pd.Timestamp("2025-05-01")
RECENT_BORDER = pd.Timestamp("2025-02-01")

RANDOM_SEED = 42
FORCE_REBUILD_FEATURES = False
FORCE_REBUILD_PRIORS = False
ADD_CATEGORY_PRIORS = True
USE_GPU = True
RETRAIN_ON_FULL = True

# pseudo-labeling config
PSEUDO_ALL_PRETEST = True

PSEUDO_RED_MIN = 0.995
PSEUDO_SUSP_RED_MIN = 0.98
PSEUDO_RG_RED_MIN = 0.90

PSEUDO_GREEN_MAX = 0.005
PSEUDO_SUSP_GREEN_MAX = 0.02

PSEUDO_YELLOW_SUSP_MIN = 0.98
PSEUDO_RG_YELLOW_MAX = 0.08
PSEUDO_BLEND_YELLOW_MAX = 0.25

PSEUDO_MAX_RED = 15000
PSEUDO_MAX_YELLOW = 25000
PSEUDO_MAX_GREEN = 120000

PSEUDO_WEIGHT_RED = 0.80
PSEUDO_WEIGHT_YELLOW = 0.60
PSEUDO_WEIGHT_GREEN = 0.35

print("DATA_DIR:", DATA_DIR.resolve())
print("CACHE_DIR:", CACHE_DIR.resolve())


BASE_COLS = [
    "customer_id", "event_id", "event_dttm", "event_type_nm", "event_desc",
    "channel_indicator_type", "channel_indicator_sub_type", "operaton_amt", "currency_iso_cd",
    "mcc_code", "pos_cd", "timezone", "session_id", "operating_system_type",
    "battery", "device_system_version", "screen_size", "developer_tools",
    "phone_voip_call_state", "web_rdp_connection", "compromised"
]

FINAL_FEATURE_COLS = [
    # raw (mostly categorical)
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
    # dynamic feedback history (strictly from previous labeled events)
    "cust_prev_red_lbl_cnt", "cust_prev_yellow_lbl_cnt", "cust_prev_labeled_cnt",
    "cust_prev_red_lbl_rate", "cust_prev_yellow_lbl_rate", "cust_prev_susp_lbl_rate",
    "cust_prev_any_red_flag", "cust_prev_any_yellow_flag",
    "sec_since_prev_red_lbl", "sec_since_prev_yellow_lbl",
    "cnt_prev_labeled_same_desc", "cnt_prev_red_same_desc_lbl", "cnt_prev_yellow_same_desc_lbl",
    "red_rate_prev_same_desc_lbl",
]

CAT_COLS = [
    "customer_id", "event_type_nm", "event_desc", "channel_indicator_type",
    "channel_indicator_sub_type", "currency_iso_cd", "mcc_code_i", "pos_cd",
    "timezone", "operating_system_type", "phone_voip_call_state", "web_rdp_connection",
    "developer_tools_i", "compromised_i",
]

META_COLS = [
    "event_id", "period", "event_ts", "is_train_sample", "is_pretest", "is_test",
    "train_target_raw", "target_bin"
]

labels_lf = pl.scan_parquet(DATA_DIR / "train_labels.parquet")
labels_df = pl.read_parquet(DATA_DIR / "train_labels.parquet")
print("Labels:", labels_df.shape)


def _sigmoid(x):
    x = np.clip(np.asarray(x, dtype=np.float64), -40, 40)
    return 1.0 / (1.0 + np.exp(-x))


def _logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-8, 1 - 1e-8)
    return np.log(p / (1 - p))


def choose_best_threshold(y_true: np.ndarray, prob: np.ndarray, grid_size: int = 501) -> float:
    thresholds = np.linspace(0.001, 0.999, grid_size)
    best_thr = 0.5
    best_score = -1.0
    y_true = np.asarray(y_true).astype(np.int8)
    prob = np.asarray(prob, dtype=np.float64)
    for thr in thresholds:
        pred = (prob >= thr).astype(np.int8)
        score = f1_score(y_true, pred, zero_division=0)
        if score > best_score:
            best_score = score
            best_thr = float(thr)
    return best_thr


def confidence_from_threshold(prob: np.ndarray, thr: float) -> np.ndarray:
    prob = np.asarray(prob, dtype=np.float64)
    upper = np.maximum(1.0 - thr, 1e-6)
    lower = np.maximum(thr, 1e-6)
    conf = np.where(
        prob >= thr,
        (prob - thr) / upper,
        (thr - prob) / lower,
    )
    return np.clip(conf, 0.0, 1.0).astype(np.float32)


def _period_frames_for_part(part_id: int) -> pl.LazyFrame:
    custs_lf = (
        pl.scan_parquet(DATA_DIR / f"pretrain_part_{part_id}.parquet")
        .select("customer_id")
        .unique()
    )

    pretrain_lf = (
        pl.scan_parquet(DATA_DIR / f"pretrain_part_{part_id}.parquet")
        .select(BASE_COLS)
        .with_columns(pl.lit("pretrain").alias("period"))
    )
    train_lf = (
        pl.scan_parquet(DATA_DIR / f"train_part_{part_id}.parquet")
        .select(BASE_COLS)
        .with_columns(pl.lit("train").alias("period"))
    )
    pretest_lf = (
        pl.scan_parquet(DATA_DIR / "pretest.parquet")
        .select(BASE_COLS)
        .join(custs_lf, on="customer_id", how="inner")
        .with_columns(pl.lit("pretest").alias("period"))
    )
    test_lf = (
        pl.scan_parquet(DATA_DIR / "test.parquet")
        .select(BASE_COLS)
        .join(custs_lf, on="customer_id", how="inner")
        .with_columns(pl.lit("test").alias("period"))
    )

    return pl.concat([pretrain_lf, train_lf, pretest_lf, test_lf], how="vertical_relaxed")


def build_features_for_part(part_id: int, force: bool = False) -> Path:
    out_path = CACHE_DIR / f"features_v2_pseudoall_part_{part_id}.parquet"
    if out_path.exists() and (not force):
        print(f"[part {part_id}] use cache -> {out_path.name}")
        return out_path

    print(f"[part {part_id}] building features...")
    lf = _period_frames_for_part(part_id)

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
        .drop(["event_dttm", "operaton_amt", "mcc_code", "battery", "device_system_version", "screen_size", "developer_tools", "compromised"])
        .sort(["customer_id", "event_ts", "event_id"])
    )

    lf = lf.join(labels_lf, on="event_id", how="left")
    lf = lf.with_columns([
        pl.when(pl.col("period") == "train")
          .then(pl.when(pl.col("target").is_null()).then(pl.lit(-1)).otherwise(pl.col("target")))
          .otherwise(pl.lit(None))
          .alias("train_target_raw")
    ])

    border_expr = pl.lit(NEG_SAMPLE_BORDER_STR).str.strptime(pl.Datetime, format="%Y-%m-%d %H:%M:%S", strict=False)
    lf = lf.with_columns([
        ((pl.col("period") == "train") &
         (pl.col("train_target_raw") == -1) &
         (((pl.col("event_ts") >= border_expr) & ((pl.struct(["event_id", "customer_id"]).hash(seed=RANDOM_SEED) % NEG_SAMPLE_MOD_RECENT) == 0)) |
          ((pl.col("event_ts") < border_expr) & ((pl.struct(["event_id", "customer_id"]).hash(seed=RANDOM_SEED + 17) % NEG_SAMPLE_MOD_OLD) == 0))))
          .alias("keep_green")
    ])
    lf = lf.with_columns([
        ((pl.col("period") == "train") & ((pl.col("train_target_raw") != -1) | pl.col("keep_green"))).alias("is_train_sample"),
        (pl.col("period") == "pretest").alias("is_pretest"),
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

    # feedback flags (known only for train period), then lagged/cumulative stats from past only
    lf = lf.with_columns([
        ((pl.col("period") == "train") & (pl.col("train_target_raw") == 1)).cast(pl.Int8).alias("is_red_lbl"),
        ((pl.col("period") == "train") & (pl.col("train_target_raw") == 0)).cast(pl.Int8).alias("is_yellow_lbl"),
    ])
    lf = lf.with_columns([
        (pl.col("is_red_lbl") + pl.col("is_yellow_lbl")).cast(pl.Int8).alias("is_labeled_fb")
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

        pl.col("is_red_lbl").cum_sum().over("customer_id").cast(pl.Int32).alias("cust_red_lbl_cum"),
        pl.col("is_yellow_lbl").cum_sum().over("customer_id").cast(pl.Int32).alias("cust_yellow_lbl_cum"),
        pl.col("is_labeled_fb").cum_sum().over("customer_id").cast(pl.Int32).alias("cust_labeled_fb_cum"),

        pl.col("is_red_lbl").cum_sum().over(["customer_id", "event_desc"]).cast(pl.Int16).alias("desc_red_lbl_cum"),
        pl.col("is_yellow_lbl").cum_sum().over(["customer_id", "event_desc"]).cast(pl.Int16).alias("desc_yellow_lbl_cum"),
        pl.col("is_labeled_fb").cum_sum().over(["customer_id", "event_desc"]).cast(pl.Int16).alias("desc_labeled_fb_cum"),

        pl.when(pl.col("is_red_lbl") == 1).then(pl.col("event_ts")).otherwise(None).alias("red_lbl_ts"),
        pl.when(pl.col("is_yellow_lbl") == 1).then(pl.col("event_ts")).otherwise(None).alias("yellow_lbl_ts"),
    ])

    # Polars in some environments rejects nested window expressions like
    # shift().over(...).forward_fill().over(...). Use a single partitioned window.
    lf = lf.with_columns([
        pl.col("red_lbl_ts").forward_fill().shift(1).over("customer_id").alias("prev_red_lbl_ts"),
        pl.col("yellow_lbl_ts").forward_fill().shift(1).over("customer_id").alias("prev_yellow_lbl_ts"),
    ])

    # Compute same-day running count in a separate step to avoid referencing a just-created
    # date key inside another window expression in the same projection on newer Polars.
    lf = lf.with_columns([
        (pl.cum_count("event_id").over(["customer_id", "event_date"]) - 1).cast(pl.Int16).alias("events_before_today"),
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

        (pl.col("cust_red_lbl_cum") - pl.col("is_red_lbl")).cast(pl.Int32).alias("cust_prev_red_lbl_cnt"),
        (pl.col("cust_yellow_lbl_cum") - pl.col("is_yellow_lbl")).cast(pl.Int32).alias("cust_prev_yellow_lbl_cnt"),
        (pl.col("cust_labeled_fb_cum") - pl.col("is_labeled_fb")).cast(pl.Int32).alias("cust_prev_labeled_cnt"),

        (pl.col("desc_labeled_fb_cum") - pl.col("is_labeled_fb")).cast(pl.Int16).alias("cnt_prev_labeled_same_desc"),
        (pl.col("desc_red_lbl_cum") - pl.col("is_red_lbl")).cast(pl.Int16).alias("cnt_prev_red_same_desc_lbl"),
        (pl.col("desc_yellow_lbl_cum") - pl.col("is_yellow_lbl")).cast(pl.Int16).alias("cnt_prev_yellow_same_desc_lbl"),

        pl.when(pl.col("prev_red_lbl_ts").is_not_null())
          .then((pl.col("event_ts") - pl.col("prev_red_lbl_ts")).dt.total_seconds())
          .otherwise(-1)
          .cast(pl.Int32)
          .alias("sec_since_prev_red_lbl"),
        pl.when(pl.col("prev_yellow_lbl_ts").is_not_null())
          .then((pl.col("event_ts") - pl.col("prev_yellow_lbl_ts")).dt.total_seconds())
          .otherwise(-1)
          .cast(pl.Int32)
          .alias("sec_since_prev_yellow_lbl"),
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
          .alias("cust_prev_amt_std"),

        ((pl.col("cust_prev_red_lbl_cnt") + 0.1) / (pl.col("cust_prev_labeled_cnt") + 1.0)).cast(pl.Float32).alias("cust_prev_red_lbl_rate"),
        ((pl.col("cust_prev_yellow_lbl_cnt") + 0.1) / (pl.col("cust_prev_labeled_cnt") + 1.0)).cast(pl.Float32).alias("cust_prev_yellow_lbl_rate"),
        (((pl.col("cust_prev_red_lbl_cnt") + pl.col("cust_prev_yellow_lbl_cnt")) + 0.1) / (pl.col("cust_prev_events") + 1.0)).cast(pl.Float32).alias("cust_prev_susp_lbl_rate"),
        (pl.col("cust_prev_red_lbl_cnt") > 0).cast(pl.Int8).alias("cust_prev_any_red_flag"),
        (pl.col("cust_prev_yellow_lbl_cnt") > 0).cast(pl.Int8).alias("cust_prev_any_yellow_flag"),
        ((pl.col("cnt_prev_red_same_desc_lbl") + 0.1) / (pl.col("cnt_prev_labeled_same_desc") + 1.0)).cast(pl.Float32).alias("red_rate_prev_same_desc_lbl"),
    ])

    lf = lf.with_columns([
        pl.when(pl.col("is_train_sample")).then((pl.col("train_target_raw") == 1).cast(pl.Int8)).otherwise(pl.lit(None)).alias("target_bin")
    ])

    select_cols = [
        "event_id", "period", "event_ts", "is_train_sample", "is_pretest", "is_test",
        "train_target_raw", "target_bin"
    ] + FINAL_FEATURE_COLS

    out_df = (
        lf.filter(pl.col("is_train_sample") | pl.col("is_pretest") | pl.col("is_test"))
          .select(select_cols)
          .collect()
    )

    out_df.write_parquet(out_path, compression="zstd")

    n_train = int(out_df.filter(pl.col("is_train_sample")).height)
    n_pretest = int(out_df.filter(pl.col("is_pretest")).height)
    n_test = int(out_df.filter(pl.col("is_test")).height)
    print(
        f"[part {part_id}] done: rows={out_df.height:,}, "
        f"train_sample={n_train:,}, pretest={n_pretest:,}, test={n_test:,}"
    )

    del out_df
    gc.collect()
    return out_path


PRIOR_COL_DEFS = {
    "event_desc": pl.col("event_desc").cast(pl.Int32, strict=False).fill_null(-1).alias("event_desc"),
    "mcc_code_i": pl.col("mcc_code").cast(pl.Int32, strict=False).fill_null(-1).alias("mcc_code_i"),
    "timezone": pl.col("timezone").cast(pl.Int32, strict=False).fill_null(-1).alias("timezone"),
    "operating_system_type": pl.col("operating_system_type").cast(pl.Int16, strict=False).fill_null(-1).alias("operating_system_type"),
    "channel_indicator_sub_type": pl.col("channel_indicator_sub_type").cast(pl.Int16, strict=False).fill_null(-1).alias("channel_indicator_sub_type"),
    "event_type_nm": pl.col("event_type_nm").cast(pl.Int32, strict=False).fill_null(-1).alias("event_type_nm"),
    "pos_cd": pl.col("pos_cd").cast(pl.Int16, strict=False).fill_null(-1).alias("pos_cd"),
}


def _train_scan_with_expr(expr: pl.Expr, key_name: str) -> pl.LazyFrame:
    return pl.concat([
        pl.scan_parquet(DATA_DIR / f"train_part_{i}.parquet")
          .select([pl.col("event_id"), expr])
        for i in [1, 2, 3]
    ], how="vertical_relaxed")


def build_prior_table(key_name: str, expr: pl.Expr, force: bool = False) -> pl.DataFrame:
    out_path = CACHE_DIR / f"prior_{key_name}.parquet"
    if out_path.exists() and (not force):
        return pl.read_parquet(out_path)

    print(f"Building priors for: {key_name}")
    lf = _train_scan_with_expr(expr, key_name)

    cnt_col = f"prior_{key_name}_cnt"
    lbl_cnt_col = f"prior_{key_name}_lbl_cnt"
    red_cnt_col = f"prior_{key_name}_red_cnt"

    total = lf.group_by(key_name).len().rename({"len": cnt_col})
    labeled = (
        lf.join(labels_lf, on="event_id", how="inner")
          .group_by(key_name)
          .agg([
              pl.len().alias(lbl_cnt_col),
              pl.sum("target").cast(pl.Float64).alias(red_cnt_col),
          ])
    )

    prior = (
        total.join(labeled, on=key_name, how="left")
             .with_columns([
                 pl.col(lbl_cnt_col).fill_null(0.0),
                 pl.col(red_cnt_col).fill_null(0.0),
             ])
             .with_columns([
                 ((pl.col(red_cnt_col) + 1.0) / (pl.col(cnt_col) + 200.0)).cast(pl.Float32).alias(f"prior_{key_name}_red_rate_all"),
                 ((pl.col(lbl_cnt_col) + 1.0) / (pl.col(cnt_col) + 200.0)).cast(pl.Float32).alias(f"prior_{key_name}_labeled_rate_all"),
                 ((pl.col(red_cnt_col) + 1.0) / (pl.col(lbl_cnt_col) + 2.0)).cast(pl.Float32).alias(f"prior_{key_name}_red_share_labeled"),
             ])
             .select([
                 key_name,
                 cnt_col,
                 f"prior_{key_name}_red_rate_all",
                 f"prior_{key_name}_labeled_rate_all",
                 f"prior_{key_name}_red_share_labeled",
             ])
             .collect()
    )

    prior.write_parquet(out_path, compression="zstd")
    return prior


def make_weights(raw_target: np.ndarray, event_ts=None) -> np.ndarray:
    # raw_target: 1=red, 0=yellow, -1=green sampled
    w = np.where(raw_target == 1, 10.0, np.where(raw_target == 0, 2.5, 1.0)).astype(np.float32)
    if event_ts is not None:
        ts = pd.to_datetime(event_ts)
        border = pd.Timestamp(NEG_SAMPLE_BORDER_STR)
        green_mask = (raw_target == -1)
        recent_green = green_mask & (ts >= border)
        old_green = green_mask & (ts < border)
        w[recent_green] = 1.8
        w[old_green] = 3.0
    return w


def fit_catboost_with_holdout(X_tr, y_tr, w_tr, X_val, y_val, w_val, cat_cols, params, use_gpu=True):
    params = params.copy()
    params.update({
        "loss_function": "Logloss",
        "eval_metric": "AUC",
        "random_seed": RANDOM_SEED,
        "allow_writing_files": False,
        "verbose": 200,
        "metric_period": 100,
    })

    if use_gpu:
        params.update({"task_type": "GPU", "devices": "0"})
    else:
        params.update({"task_type": "CPU", "thread_count": max(1, (os.cpu_count() or 4) - 1)})

    train_pool = Pool(X_tr, y_tr, weight=w_tr, cat_features=cat_cols)
    val_pool = Pool(X_val, y_val, weight=w_val, cat_features=cat_cols)

    try:
        model = CatBoostClassifier(**params)
        model.fit(train_pool, eval_set=val_pool, use_best_model=True)
    except Exception as e:
        print("GPU fit failed, fallback to CPU:", e)
        params.pop("devices", None)
        params["task_type"] = "CPU"
        params["thread_count"] = max(1, (os.cpu_count() or 4) - 1)
        model = CatBoostClassifier(**params)
        model.fit(train_pool, eval_set=val_pool, use_best_model=True)

    val_raw = model.predict(val_pool, prediction_type="RawFormulaVal")
    val_ap = average_precision_score(y_val, val_raw)
    best_iter = model.get_best_iteration()
    if best_iter is None or best_iter <= 0:
        best_iter = params.get("iterations", 1000)

    print(f"best_iter={best_iter}, val_pr_auc={val_ap:.6f}")
    return model, best_iter, val_ap, params


def refit_full_catboost(X, y, w, cat_cols, base_params, best_iter):
    params = base_params.copy()
    params.pop("od_type", None)
    params.pop("od_wait", None)
    params["iterations"] = int(max(300, best_iter))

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


def fit_base_models(train_df: pd.DataFrame, feature_cols: list[str], cat_cols: list[str]):
    val_mask = train_df["event_ts"] >= VAL_START

    # MAIN MODEL: full sample timeline
    X_main = train_df[feature_cols]
    y_main = train_df["target_bin"].astype(np.int8).values
    w_main = make_weights(train_df["train_target_raw"].values, train_df["event_ts"].values)

    X_main_tr = X_main.loc[~val_mask]
    y_main_tr = y_main[~val_mask]
    w_main_tr = w_main[~val_mask]

    X_main_val = X_main.loc[val_mask]
    y_main_val = y_main[val_mask]
    w_main_val = w_main[val_mask]

    print("Main train rows:", len(X_main_tr), "Main val rows:", len(X_main_val))

    params_main = {
        "iterations": 5000,
        "learning_rate": 0.05,
        "depth": 8,
        "l2_leaf_reg": 8.0,
        "od_type": "Iter",
        "od_wait": 300,
    }

    model_main, best_iter_main, ap_main, used_params_main = fit_catboost_with_holdout(
        X_main_tr, y_main_tr, w_main_tr,
        X_main_val, y_main_val, w_main_val,
        cat_cols=cat_cols,
        params=params_main,
        use_gpu=USE_GPU,
    )

    # RECENT MODEL
    recent_mask = (train_df["event_ts"] >= RECENT_BORDER) | (train_df["train_target_raw"] != -1)
    recent_train_mask = recent_mask & (~val_mask)
    recent_val_mask = recent_mask & val_mask

    X_recent = train_df.loc[recent_mask, feature_cols]
    y_recent = train_df.loc[recent_mask, "target_bin"].astype(np.int8).values
    w_recent = make_weights(
        train_df.loc[recent_mask, "train_target_raw"].values,
        train_df.loc[recent_mask, "event_ts"].values,
    )

    X_recent_tr = train_df.loc[recent_train_mask, feature_cols]
    y_recent_tr = train_df.loc[recent_train_mask, "target_bin"].astype(np.int8).values
    w_recent_tr = make_weights(
        train_df.loc[recent_train_mask, "train_target_raw"].values,
        train_df.loc[recent_train_mask, "event_ts"].values,
    )

    X_recent_val = train_df.loc[recent_val_mask, feature_cols]
    y_recent_val = train_df.loc[recent_val_mask, "target_bin"].astype(np.int8).values
    w_recent_val = make_weights(
        train_df.loc[recent_val_mask, "train_target_raw"].values,
        train_df.loc[recent_val_mask, "event_ts"].values,
    )

    print("Recent train rows:", len(X_recent_tr), "Recent val rows:", len(X_recent_val))

    params_recent = {
        "iterations": 5000,
        "learning_rate": 0.05,
        "depth": 8,
        "l2_leaf_reg": 8.0,
        "od_type": "Iter",
        "od_wait": 250,
    }

    model_recent, best_iter_recent, ap_recent, used_params_recent = fit_catboost_with_holdout(
        X_recent_tr, y_recent_tr, w_recent_tr,
        X_recent_val, y_recent_val, w_recent_val,
        cat_cols=cat_cols,
        params=params_recent,
        use_gpu=USE_GPU,
    )

    # extra models
    raw_target = train_df["train_target_raw"].values
    X_all = train_df[feature_cols]

    # suspicious: (red + yellow) vs green
    y_susp = (raw_target != -1).astype(np.int8)
    w_susp = np.where(raw_target != -1, 6.0, 1.2).astype(np.float32)

    X_susp_tr = X_all.loc[~val_mask]
    y_susp_tr = y_susp[~val_mask]
    w_susp_tr = w_susp[~val_mask]

    X_susp_val = X_all.loc[val_mask]
    y_susp_val = y_susp[val_mask]
    w_susp_val = w_susp[val_mask]

    params_susp = {
        "iterations": 5000,
        "learning_rate": 0.05,
        "depth": 8,
        "l2_leaf_reg": 8.0,
        "od_type": "Iter",
        "od_wait": 250,
    }

    model_susp, best_iter_susp, ap_susp, used_params_susp = fit_catboost_with_holdout(
        X_susp_tr, y_susp_tr, w_susp_tr,
        X_susp_val, y_susp_val, w_susp_val,
        cat_cols=cat_cols,
        params=params_susp,
        use_gpu=USE_GPU,
    )

    # red|suspicious: red vs yellow on labeled only
    labeled_mask = train_df["train_target_raw"].values != -1
    labeled_train_mask = labeled_mask & (~val_mask)
    labeled_val_mask = labeled_mask & val_mask

    y_rg = train_df.loc[labeled_mask, "target_bin"].astype(np.int8).values
    w_rg = np.where(train_df.loc[labeled_mask, "train_target_raw"].values == 1, 2.2, 1.0).astype(np.float32)

    X_rg_tr = train_df.loc[labeled_train_mask, feature_cols]
    y_rg_tr = train_df.loc[labeled_train_mask, "target_bin"].astype(np.int8).values
    w_rg_tr = np.where(train_df.loc[labeled_train_mask, "train_target_raw"].values == 1, 2.2, 1.0).astype(np.float32)

    X_rg_val = train_df.loc[labeled_val_mask, feature_cols]
    y_rg_val = train_df.loc[labeled_val_mask, "target_bin"].astype(np.int8).values
    w_rg_val = np.where(train_df.loc[labeled_val_mask, "train_target_raw"].values == 1, 2.2, 1.0).astype(np.float32)

    params_rg = {
        "iterations": 5000,
        "learning_rate": 0.05,
        "depth": 8,
        "l2_leaf_reg": 8.0,
        "od_type": "Iter",
        "od_wait": 250,
    }

    model_rg, best_iter_rg, ap_rg, used_params_rg = fit_catboost_with_holdout(
        X_rg_tr, y_rg_tr, w_rg_tr,
        X_rg_val, y_rg_val, w_rg_val,
        cat_cols=cat_cols,
        params=params_rg,
        use_gpu=USE_GPU,
    )

    # global validation predictions
    val_pool = Pool(X_main_val, y_main_val, cat_features=cat_cols)
    pred_main_val = model_main.predict(val_pool, prediction_type="RawFormulaVal")
    pred_recent_val = model_recent.predict(val_pool, prediction_type="RawFormulaVal")
    pred_susp_val = model_susp.predict(val_pool, prediction_type="RawFormulaVal")
    pred_rg_val = model_rg.predict(val_pool, prediction_type="RawFormulaVal")
    pred_prod_val = _logit(_sigmoid(pred_susp_val) * _sigmoid(pred_rg_val))

    best_ap = -1.0
    best_w = None
    for blend_w_main in np.arange(0.20, 0.96, 0.02):
        for blend_w_recent in np.arange(0.00, 0.51, 0.02):
            blend_w_prod = 1.0 - blend_w_main - blend_w_recent
            if blend_w_prod < 0:
                continue
            blend = blend_w_main * pred_main_val + blend_w_recent * pred_recent_val + blend_w_prod * pred_prod_val
            ap = average_precision_score(y_main_val, blend)
            if ap > best_ap:
                best_ap = ap
                best_w = (float(blend_w_main), float(blend_w_recent), float(blend_w_prod))

    print(f"Main val PR-AUC:   {average_precision_score(y_main_val, pred_main_val):.6f}")
    print(f"Recent val PR-AUC: {average_precision_score(y_main_val, pred_recent_val):.6f}")
    print(f"Prod val PR-AUC:   {average_precision_score(y_main_val, pred_prod_val):.6f}")
    print("Best blend weights (main,recent,prod):", best_w)
    print(f"Best blended val PR-AUC: {best_ap:.6f}")

    red_thr = choose_best_threshold(y_main_val, _sigmoid(best_w[0] * pred_main_val + best_w[1] * pred_recent_val + best_w[2] * pred_prod_val))
    susp_thr = choose_best_threshold(y_susp_val, _sigmoid(pred_susp_val))
    rg_thr = choose_best_threshold(y_rg_val, _sigmoid(model_rg.predict(Pool(X_rg_val, y_rg_val, cat_features=cat_cols), prediction_type="RawFormulaVal")))

    return {
        "val_mask": val_mask,
        "recent_mask": recent_mask,
        "labeled_mask": labeled_mask,
        "X_main": X_main,
        "y_main": y_main,
        "w_main": w_main,
        "X_recent": X_recent,
        "y_recent": y_recent,
        "w_recent": w_recent,
        "X_all": X_all,
        "y_susp": y_susp,
        "w_susp": w_susp,
        "y_rg": y_rg,
        "w_rg": w_rg,
        "models": {
            "main": model_main,
            "recent": model_recent,
            "susp": model_susp,
            "rg": model_rg,
        },
        "best_iters": {
            "main": best_iter_main,
            "recent": best_iter_recent,
            "susp": best_iter_susp,
            "rg": best_iter_rg,
        },
        "used_params": {
            "main": used_params_main,
            "recent": used_params_recent,
            "susp": used_params_susp,
            "rg": used_params_rg,
        },
        "best_w": best_w,
        "thresholds": {
            "red": red_thr,
            "susp": susp_thr,
            "rg": rg_thr,
        },
        "validation": {
            "ap_main": float(ap_main),
            "ap_recent": float(ap_recent),
            "ap_susp": float(ap_susp),
            "ap_rg": float(ap_rg),
            "ap_blend": float(best_ap),
        },
    }


def refit_teacher_models(train_df: pd.DataFrame, feature_cols: list[str], cat_cols: list[str], fit_state: dict):
    recent_mask = fit_state["recent_mask"]
    labeled_mask = fit_state["labeled_mask"]

    if RETRAIN_ON_FULL:
        print("Refit full MAIN model...")
        model_main_final = refit_full_catboost(
            fit_state["X_main"], fit_state["y_main"], fit_state["w_main"],
            cat_cols=cat_cols,
            base_params=fit_state["used_params"]["main"],
            best_iter=fit_state["best_iters"]["main"],
        )

        print("Refit full RECENT model...")
        model_recent_final = refit_full_catboost(
            fit_state["X_recent"], fit_state["y_recent"], fit_state["w_recent"],
            cat_cols=cat_cols,
            base_params=fit_state["used_params"]["recent"],
            best_iter=fit_state["best_iters"]["recent"],
        )

        print("Refit full SUSP model...")
        model_susp_final = refit_full_catboost(
            fit_state["X_all"], fit_state["y_susp"], fit_state["w_susp"],
            cat_cols=cat_cols,
            base_params=fit_state["used_params"]["susp"],
            best_iter=fit_state["best_iters"]["susp"],
        )

        print("Refit full RED|SUSP model...")
        model_rg_final = refit_full_catboost(
            train_df.loc[labeled_mask, feature_cols], fit_state["y_rg"], fit_state["w_rg"],
            cat_cols=cat_cols,
            base_params=fit_state["used_params"]["rg"],
            best_iter=fit_state["best_iters"]["rg"],
        )
    else:
        model_main_final = fit_state["models"]["main"]
        model_recent_final = fit_state["models"]["recent"]
        model_susp_final = fit_state["models"]["susp"]
        model_rg_final = fit_state["models"]["rg"]

    return {
        "main": model_main_final,
        "recent": model_recent_final,
        "susp": model_susp_final,
        "rg": model_rg_final,
    }


def make_pretest_pseudo(pretest_df: pd.DataFrame, cat_cols: list[str], feature_cols: list[str], teacher_models: dict, best_w, thresholds: dict | None = None):
    X_pretest = pretest_df[feature_cols]
    pretest_pool = Pool(X_pretest, cat_features=cat_cols)

    pred_main = teacher_models["main"].predict(pretest_pool, prediction_type="RawFormulaVal")
    pred_recent = teacher_models["recent"].predict(pretest_pool, prediction_type="RawFormulaVal")
    pred_susp = teacher_models["susp"].predict(pretest_pool, prediction_type="RawFormulaVal")
    pred_rg = teacher_models["rg"].predict(pretest_pool, prediction_type="RawFormulaVal")
    pred_prod = _logit(_sigmoid(pred_susp) * _sigmoid(pred_rg))

    w_m, w_r, w_p = best_w
    blend_raw = w_m * pred_main + w_r * pred_recent + w_p * pred_prod

    p_red = _sigmoid(blend_raw)
    p_susp = _sigmoid(pred_susp)
    p_rg = _sigmoid(pred_rg)

    pred_df = pretest_df[["event_id", "customer_id", "event_ts"]].copy()
    pred_df["raw_main"] = pred_main.astype(np.float32)
    pred_df["raw_recent"] = pred_recent.astype(np.float32)
    pred_df["raw_susp"] = pred_susp.astype(np.float32)
    pred_df["raw_rg"] = pred_rg.astype(np.float32)
    pred_df["raw_prod"] = pred_prod.astype(np.float32)
    pred_df["raw_blend"] = blend_raw.astype(np.float32)
    pred_df["pseudo_prob_red"] = p_red.astype(np.float32)
    pred_df["pseudo_prob_susp"] = p_susp.astype(np.float32)
    pred_df["pseudo_prob_rg"] = p_rg.astype(np.float32)

    red_mask = (pred_df["pseudo_prob_red"] >= PSEUDO_RED_MIN) & (pred_df["pseudo_prob_susp"] >= PSEUDO_SUSP_RED_MIN) & (pred_df["pseudo_prob_rg"] >= PSEUDO_RG_RED_MIN)
    red = pred_df.loc[red_mask].copy()
    red["pseudo_conf"] = red["pseudo_prob_red"] * red["pseudo_prob_susp"] * red["pseudo_prob_rg"]
    red = red.sort_values(["pseudo_conf", "pseudo_prob_red"], ascending=False).head(PSEUDO_MAX_RED)
    red["pseudo_raw_target"] = 1
    red["pseudo_main_target"] = 1
    red["pseudo_susp_target"] = 1
    red["pseudo_rg_target"] = 1
    red["pseudo_main_weight"] = (
        PSEUDO_WEIGHT_RED * (0.5 + 0.5 * ((red["pseudo_prob_red"] - PSEUDO_RED_MIN) / max(1e-6, 1.0 - PSEUDO_RED_MIN)).clip(lower=0, upper=1))
    ).astype(np.float32)
    red["pseudo_susp_weight"] = (
        PSEUDO_WEIGHT_RED * (0.5 + 0.5 * ((red["pseudo_prob_susp"] - PSEUDO_SUSP_RED_MIN) / max(1e-6, 1.0 - PSEUDO_SUSP_RED_MIN)).clip(lower=0, upper=1))
    ).astype(np.float32)
    red["pseudo_rg_weight"] = (
        PSEUDO_WEIGHT_RED * (0.5 + 0.5 * ((red["pseudo_prob_rg"] - PSEUDO_RG_RED_MIN) / max(1e-6, 1.0 - PSEUDO_RG_RED_MIN)).clip(lower=0, upper=1))
    ).astype(np.float32)

    taken_ids = set(red["event_id"].tolist())

    yellow_mask = (pred_df["pseudo_prob_susp"] >= PSEUDO_YELLOW_SUSP_MIN) & (pred_df["pseudo_prob_rg"] <= PSEUDO_RG_YELLOW_MAX) & (pred_df["pseudo_prob_red"] <= PSEUDO_BLEND_YELLOW_MAX) & (~pred_df["event_id"].isin(taken_ids))
    yellow = pred_df.loc[yellow_mask].copy()
    yellow["pseudo_conf"] = yellow["pseudo_prob_susp"] * (1.0 - yellow["pseudo_prob_rg"]) * (1.0 - yellow["pseudo_prob_red"])
    yellow = yellow.sort_values(["pseudo_conf", "pseudo_prob_susp"], ascending=False).head(PSEUDO_MAX_YELLOW)
    yellow["pseudo_raw_target"] = 0
    yellow["pseudo_main_target"] = 0
    yellow["pseudo_susp_target"] = 1
    yellow["pseudo_rg_target"] = 0
    yellow["pseudo_main_weight"] = PSEUDO_WEIGHT_YELLOW
    yellow["pseudo_susp_weight"] = (
        PSEUDO_WEIGHT_YELLOW * (0.5 + 0.5 * ((yellow["pseudo_prob_susp"] - PSEUDO_YELLOW_SUSP_MIN) / max(1e-6, 1.0 - PSEUDO_YELLOW_SUSP_MIN)).clip(lower=0, upper=1))
    ).astype(np.float32)
    yellow["pseudo_rg_weight"] = (
        PSEUDO_WEIGHT_YELLOW * (0.5 + 0.5 * ((PSEUDO_RG_YELLOW_MAX - yellow["pseudo_prob_rg"]) / max(1e-6, PSEUDO_RG_YELLOW_MAX)).clip(lower=0, upper=1))
    ).astype(np.float32)

    taken_ids.update(yellow["event_id"].tolist())

    green_mask = (pred_df["pseudo_prob_red"] <= PSEUDO_GREEN_MAX) & (pred_df["pseudo_prob_susp"] <= PSEUDO_SUSP_GREEN_MAX) & (~pred_df["event_id"].isin(taken_ids))
    green = pred_df.loc[green_mask].copy()
    green["pseudo_conf"] = (1.0 - green["pseudo_prob_red"]) * (1.0 - green["pseudo_prob_susp"])
    green = green.sort_values(["pseudo_prob_susp", "pseudo_prob_red"], ascending=True).head(PSEUDO_MAX_GREEN)
    green["pseudo_raw_target"] = -1
    green["pseudo_main_target"] = 0
    green["pseudo_susp_target"] = 0
    green["pseudo_rg_target"] = 0
    green["pseudo_main_weight"] = (
        PSEUDO_WEIGHT_GREEN * (0.5 + 0.5 * ((PSEUDO_GREEN_MAX - green["pseudo_prob_red"]) / max(1e-6, PSEUDO_GREEN_MAX)).clip(lower=0, upper=1))
    ).astype(np.float32)
    green["pseudo_susp_weight"] = (
        PSEUDO_WEIGHT_GREEN * (0.5 + 0.5 * ((PSEUDO_SUSP_GREEN_MAX - green["pseudo_prob_susp"]) / max(1e-6, PSEUDO_SUSP_GREEN_MAX)).clip(lower=0, upper=1))
    ).astype(np.float32)
    green["pseudo_rg_weight"] = np.zeros(len(green), dtype=np.float32)

    pseudo_pred_df = pd.concat([red, yellow, green], ignore_index=True)

    if pseudo_pred_df.empty:
        stats = {
            "pretest_rows": int(len(pretest_df)),
            "selected_total": 0,
            "selected_red": 0,
            "selected_yellow": 0,
            "selected_green": 0,
            "caps": {"red": PSEUDO_MAX_RED, "yellow": PSEUDO_MAX_YELLOW, "green": PSEUDO_MAX_GREEN},
            "thresholds": {
                "pseudo_red_min": PSEUDO_RED_MIN,
                "pseudo_susp_red_min": PSEUDO_SUSP_RED_MIN,
                "pseudo_rg_red_min": PSEUDO_RG_RED_MIN,
                "pseudo_green_max": PSEUDO_GREEN_MAX,
                "pseudo_susp_green_max": PSEUDO_SUSP_GREEN_MAX,
                "pseudo_yellow_susp_min": PSEUDO_YELLOW_SUSP_MIN,
                "pseudo_rg_yellow_max": PSEUDO_RG_YELLOW_MAX,
                "pseudo_blend_yellow_max": PSEUDO_BLEND_YELLOW_MAX,
            },
        }
        print("Pseudo-label stats:")
        print(json.dumps(stats, indent=2, ensure_ascii=False))
        return pd.DataFrame(), stats

    pseudo_pred_df["pseudo_main_weight"] = pseudo_pred_df["pseudo_main_weight"].clip(lower=0.05).astype(np.float32)
    pseudo_pred_df["pseudo_susp_weight"] = pseudo_pred_df["pseudo_susp_weight"].clip(lower=0.05).astype(np.float32)
    pseudo_pred_df["pseudo_rg_weight"] = pseudo_pred_df["pseudo_rg_weight"].clip(lower=0.0).astype(np.float32)
    pseudo_pred_df = pseudo_pred_df.sort_values(["event_ts", "event_id"]).reset_index(drop=True)

    pseudo_df = pretest_df.merge(
        pseudo_pred_df[[
            "event_id", "raw_main", "raw_recent", "raw_susp", "raw_rg", "raw_prod", "raw_blend",
            "pseudo_prob_red", "pseudo_prob_susp", "pseudo_prob_rg", "pseudo_conf",
            "pseudo_raw_target", "pseudo_main_target", "pseudo_susp_target", "pseudo_rg_target",
            "pseudo_main_weight", "pseudo_susp_weight", "pseudo_rg_weight",
        ]],
        on="event_id",
        how="inner",
    ).copy()

    stats = {
        "pretest_rows": int(len(pretest_df)),
        "selected_total": int(len(pseudo_df)),
        "selected_red": int((pseudo_df["pseudo_raw_target"] == 1).sum()),
        "selected_yellow": int((pseudo_df["pseudo_raw_target"] == 0).sum()),
        "selected_green": int((pseudo_df["pseudo_raw_target"] == -1).sum()),
        "selected_share": float(len(pseudo_df) / max(len(pretest_df), 1)),
        "mean_pseudo_main_weight": float(pseudo_df["pseudo_main_weight"].mean()),
        "mean_pseudo_susp_weight": float(pseudo_df["pseudo_susp_weight"].mean()),
        "mean_pseudo_rg_weight": float(pseudo_df.loc[pseudo_df["pseudo_susp_target"] == 1, "pseudo_rg_weight"].mean()) if (pseudo_df["pseudo_susp_target"] == 1).any() else 0.0,
        "caps": {"red": PSEUDO_MAX_RED, "yellow": PSEUDO_MAX_YELLOW, "green": PSEUDO_MAX_GREEN},
        "thresholds": {
            "pseudo_red_min": PSEUDO_RED_MIN,
            "pseudo_susp_red_min": PSEUDO_SUSP_RED_MIN,
            "pseudo_rg_red_min": PSEUDO_RG_RED_MIN,
            "pseudo_green_max": PSEUDO_GREEN_MAX,
            "pseudo_susp_green_max": PSEUDO_SUSP_GREEN_MAX,
            "pseudo_yellow_susp_min": PSEUDO_YELLOW_SUSP_MIN,
            "pseudo_rg_yellow_max": PSEUDO_RG_YELLOW_MAX,
            "pseudo_blend_yellow_max": PSEUDO_BLEND_YELLOW_MAX,
        },
    }
    print("Pseudo-label stats:")
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    return pseudo_df, stats


def final_refit_with_pseudo(train_df: pd.DataFrame, pretest_df: pd.DataFrame, feature_cols: list[str], cat_cols: list[str], fit_state: dict, pseudo_df: pd.DataFrame):
    if pseudo_df is None or pseudo_df.empty:
        print("No pseudo rows selected; using teacher models as final models.")
        return {
            "main": fit_state["models"]["main"],
            "recent": fit_state["models"]["recent"],
            "susp": fit_state["models"]["susp"],
            "rg": fit_state["models"]["rg"],
        }

    pseudo_df = pseudo_df.copy()

    # Match LightGBM logic: final pseudo weight = base class/task weight * pseudo confidence multiplier.
    pseudo_main_raw_target = pseudo_df["pseudo_raw_target"].astype(np.int8).values
    pseudo_event_ts = pseudo_df["event_ts"].values

    pseudo_main_base_w = make_weights(pseudo_main_raw_target, pseudo_event_ts)
    pseudo_main_final_w = (
        pseudo_main_base_w * pseudo_df["pseudo_main_weight"].astype(np.float32).values
    ).astype(np.float32)

    pseudo_susp_raw_target = np.where(
        pseudo_df["pseudo_susp_target"].astype(np.int8).values == 1,
        1,
        -1,
    ).astype(np.int8)
    pseudo_susp_base_w = np.where(pseudo_susp_raw_target != -1, 6.0, 1.2).astype(np.float32)
    pseudo_susp_final_w = (
        pseudo_susp_base_w * pseudo_df["pseudo_susp_weight"].astype(np.float32).values
    ).astype(np.float32)

    pseudo_rg_mask = pseudo_df["pseudo_susp_target"].astype(np.int8).values == 1
    pseudo_rg_raw_target = np.where(
        pseudo_df.loc[pseudo_rg_mask, "pseudo_rg_target"].astype(np.int8).values == 1,
        1,
        0,
    ).astype(np.int8)
    pseudo_rg_base_w = np.where(pseudo_rg_raw_target == 1, 2.2, 1.0).astype(np.float32)
    pseudo_rg_final_w = (
        pseudo_rg_base_w * pseudo_df.loc[pseudo_rg_mask, "pseudo_rg_weight"].astype(np.float32).values
    ).astype(np.float32)

    # MAIN: train + selected pseudo pretest (red vs all)
    X_main_aug = pd.concat([
        train_df[feature_cols],
        pseudo_df[feature_cols],
    ], axis=0, ignore_index=True)
    y_main_aug = np.concatenate([
        train_df["target_bin"].astype(np.int8).values,
        pseudo_df["pseudo_main_target"].astype(np.int8).values,
    ])
    w_main_aug = np.concatenate([
        make_weights(train_df["train_target_raw"].values, train_df["event_ts"].values),
        pseudo_main_final_w,
    ])

    # RECENT: original recent slice + selected pseudo pretest
    recent_mask = fit_state["recent_mask"]
    X_recent_aug = pd.concat([
        train_df.loc[recent_mask, feature_cols],
        pseudo_df[feature_cols],
    ], axis=0, ignore_index=True)
    y_recent_aug = np.concatenate([
        train_df.loc[recent_mask, "target_bin"].astype(np.int8).values,
        pseudo_df["pseudo_main_target"].astype(np.int8).values,
    ])
    w_recent_aug = np.concatenate([
        make_weights(
            train_df.loc[recent_mask, "train_target_raw"].values,
            train_df.loc[recent_mask, "event_ts"].values,
        ),
        (1.05 * pseudo_main_final_w).astype(np.float32),
    ])

    # SUSP: all train + selected pseudo pretest (red/yellow vs green)
    raw_target = train_df["train_target_raw"].values
    X_all = train_df[feature_cols]
    y_susp = (raw_target != -1).astype(np.int8)
    w_susp = np.where(raw_target != -1, 6.0, 1.2).astype(np.float32)

    X_susp_aug = pd.concat([X_all, pseudo_df[feature_cols]], axis=0, ignore_index=True)
    y_susp_aug = np.concatenate([y_susp, pseudo_df["pseudo_susp_target"].astype(np.int8).values])
    w_susp_aug = np.concatenate([w_susp, pseudo_susp_final_w])

    # RED|SUSP: labeled train + selected pseudo suspicious pretest only
    labeled_mask = train_df["train_target_raw"].values != -1

    X_rg_aug = pd.concat([
        train_df.loc[labeled_mask, feature_cols],
        pseudo_df.loc[pseudo_rg_mask, feature_cols],
    ], axis=0, ignore_index=True)
    y_rg_aug = np.concatenate([
        train_df.loc[labeled_mask, "target_bin"].astype(np.int8).values,
        pseudo_df.loc[pseudo_rg_mask, "pseudo_rg_target"].astype(np.int8).values,
    ])
    w_rg_aug = np.concatenate([
        np.where(train_df.loc[labeled_mask, "train_target_raw"].values == 1, 2.2, 1.0).astype(np.float32),
        pseudo_rg_final_w,
    ])

    print("Final pseudo-augmented shapes:")
    print("MAIN:", X_main_aug.shape)
    print("RECENT:", X_recent_aug.shape)
    print("SUSP:", X_susp_aug.shape)
    print("RG:", X_rg_aug.shape)
    print(
        "Pseudo final weight means -> "
        f"MAIN={float(np.mean(pseudo_main_final_w)):.4f}, "
        f"SUSP={float(np.mean(pseudo_susp_final_w)):.4f}, "
        f"RG={float(np.mean(pseudo_rg_final_w)):.4f if len(pseudo_rg_final_w) else 0.0:.4f}"
    )

    print("Refit final MAIN with selected pseudo PRETEST...")
    model_main_final = refit_full_catboost(
        X_main_aug, y_main_aug, w_main_aug,
        cat_cols=cat_cols,
        base_params=fit_state["used_params"]["main"],
        best_iter=fit_state["best_iters"]["main"],
    )

    print("Refit final RECENT with selected pseudo PRETEST...")
    model_recent_final = refit_full_catboost(
        X_recent_aug, y_recent_aug, w_recent_aug,
        cat_cols=cat_cols,
        base_params=fit_state["used_params"]["recent"],
        best_iter=fit_state["best_iters"]["recent"],
    )

    print("Refit final SUSP with selected pseudo PRETEST...")
    model_susp_final = refit_full_catboost(
        X_susp_aug, y_susp_aug, w_susp_aug,
        cat_cols=cat_cols,
        base_params=fit_state["used_params"]["susp"],
        best_iter=fit_state["best_iters"]["susp"],
    )

    print("Refit final RED|SUSP with selected pseudo PRETEST...")
    model_rg_final = refit_full_catboost(
        X_rg_aug, y_rg_aug, w_rg_aug,
        cat_cols=cat_cols,
        base_params=fit_state["used_params"]["rg"],
        best_iter=fit_state["best_iters"]["rg"],
    )

    return {
        "main": model_main_final,
        "recent": model_recent_final,
        "susp": model_susp_final,
        "rg": model_rg_final,
    }


def main():
    feature_paths = []
    for part_id in [1, 2, 3]:
        path = build_features_for_part(part_id, force=FORCE_REBUILD_FEATURES)
        feature_paths.append(path)

    features = pl.concat([pl.scan_parquet(p) for p in feature_paths], how="vertical_relaxed").collect()

    print("Feature table shape:", features.shape)
    print("Train sample rows:", features.filter(pl.col("is_train_sample")).height)
    print("Pretest rows:", features.filter(pl.col("is_pretest")).height)
    print("Test rows:", features.filter(pl.col("is_test")).height)

    prior_feature_cols = []
    if ADD_CATEGORY_PRIORS:
        for key_name, expr in PRIOR_COL_DEFS.items():
            prior_df = build_prior_table(key_name, expr, force=FORCE_REBUILD_PRIORS)
            features = features.join(prior_df, on=key_name, how="left")
            prior_feature_cols.extend([c for c in prior_df.columns if c != key_name])

        fill_exprs = [pl.col(c).fill_null(pl.col(c).mean()).alias(c) for c in prior_feature_cols]
        if fill_exprs:
            features = features.with_columns(fill_exprs)

    print("Feature table after priors:", features.shape)

    train_pl = features.filter(pl.col("is_train_sample")).with_columns([pl.col("target_bin").cast(pl.Int8)])
    pretest_pl = features.filter(pl.col("is_pretest"))
    test_pl = features.filter(pl.col("is_test"))

    print("Train sample:", train_pl.shape)
    print("Pretest rows:", pretest_pl.shape)
    print("Test rows:", test_pl.shape)

    train_df = train_pl.to_pandas()
    pretest_df = pretest_pl.to_pandas()
    test_df = test_pl.to_pandas()

    del features, train_pl, pretest_pl, test_pl
    gc.collect()

    for df in [train_df, pretest_df, test_df]:
        df["event_ts"] = pd.to_datetime(df["event_ts"])

    feature_cols = [c for c in train_df.columns if c not in META_COLS]
    if ADD_CATEGORY_PRIORS:
        feature_cols = [c for c in feature_cols if c != "target"]

    for bad_col in ["target", "keep_green", "event_date"]:
        if bad_col in feature_cols:
            feature_cols.remove(bad_col)

    cat_cols = [c for c in CAT_COLS if c in feature_cols]
    num_cols = [c for c in feature_cols if c not in cat_cols]

    for c in cat_cols:
        train_df[c] = train_df[c].fillna(-1).astype(np.int64)
        pretest_df[c] = pretest_df[c].fillna(-1).astype(np.int64)
        test_df[c] = test_df[c].fillna(-1).astype(np.int64)

    medians = train_df[num_cols].median(numeric_only=True)
    train_df[num_cols] = train_df[num_cols].fillna(medians)
    pretest_df[num_cols] = pretest_df[num_cols].fillna(medians)
    test_df[num_cols] = test_df[num_cols].fillna(medians)

    train_df = train_df.sort_values("event_ts").reset_index(drop=True)
    pretest_df = pretest_df.sort_values("event_ts").reset_index(drop=True)
    test_df = test_df.sort_values("event_ts").reset_index(drop=True)

    print("Features:", len(feature_cols))
    print("Categorical features:", len(cat_cols))
    print("Numerical features:", len(num_cols))

    fit_state = fit_base_models(train_df, feature_cols, cat_cols)
    teacher_models = refit_teacher_models(train_df, feature_cols, cat_cols, fit_state)

    if PSEUDO_ALL_PRETEST:
        pseudo_df, pseudo_stats = make_pretest_pseudo(
            pretest_df=pretest_df,
            cat_cols=cat_cols,
            feature_cols=feature_cols,
            teacher_models=teacher_models,
            best_w=fit_state["best_w"],
            thresholds=fit_state["thresholds"],
        )
        final_models = final_refit_with_pseudo(
            train_df=train_df,
            pretest_df=pretest_df,
            feature_cols=feature_cols,
            cat_cols=cat_cols,
            fit_state=fit_state,
            pseudo_df=pseudo_df,
        )
    else:
        pseudo_df = None
        pseudo_stats = {}
        final_models = teacher_models

    X_test = test_df[feature_cols]
    test_pool = Pool(X_test, cat_features=cat_cols)

    test_pred_main = final_models["main"].predict(test_pool, prediction_type="RawFormulaVal")
    test_pred_recent = final_models["recent"].predict(test_pool, prediction_type="RawFormulaVal")
    test_pred_susp = final_models["susp"].predict(test_pool, prediction_type="RawFormulaVal")
    test_pred_rg = final_models["rg"].predict(test_pool, prediction_type="RawFormulaVal")
    test_pred_prod = _logit(_sigmoid(test_pred_susp) * _sigmoid(test_pred_rg))

    w_m, w_r, w_p = fit_state["best_w"]
    test_pred_blend = w_m * test_pred_main + w_r * test_pred_recent + w_p * test_pred_prod

    pred_df = pd.DataFrame({
        "event_id": test_df["event_id"].values,
        "predict": test_pred_blend,
    })

    sample_submit = pd.read_csv(DATA_DIR / "sample_submit.csv")
    submission = sample_submit[["event_id"]].merge(pred_df, on="event_id", how="left")

    missing = submission["predict"].isna().sum()
    print("Submission rows:", len(submission), "Missing predictions:", int(missing))
    assert missing == 0, "Some test event_id are missing in predictions"

    out_name = "submission_pseudo_selected_pretest.csv"
    submission.to_csv(out_name, index=False)
    print(f"Saved -> {out_name}")

    if pseudo_df is not None:
        pseudo_df[[
            "event_id", "pseudo_prob_red", "pseudo_prob_susp", "pseudo_prob_rg",
            "pseudo_main_target", "pseudo_susp_target", "pseudo_rg_target",
            "pseudo_main_weight", "pseudo_susp_weight", "pseudo_rg_weight",
        ]].to_parquet("pretest_pseudo_labels_selected.parquet", index=False)

    run_info = {
        "validation": fit_state["validation"],
        "best_blend": {
            "main": float(w_m),
            "recent": float(w_r),
            "prod": float(w_p),
        },
        "thresholds": fit_state["thresholds"],
        "pseudo_stats": pseudo_stats,
        "feature_count": len(feature_cols),
        "categorical_count": len(cat_cols),
        "numerical_count": len(num_cols),
    }
    Path("run_info_pseudo_selected_pretest.json").write_text(
        json.dumps(run_info, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print("Saved -> run_info_pseudo_selected_pretest.json")


if __name__ == "__main__":
    main()
