#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import ctypes
import gc
import os
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd
import polars as pl
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import average_precision_score

# ----------------------------- CONFIG / SCHEMA -----------------------------

BASE_COLS = [
    "customer_id", "event_id", "event_dttm", "event_type_nm", "event_desc",
    "channel_indicator_type", "channel_indicator_sub_type", "operaton_amt", "currency_iso_cd",
    "mcc_code", "pos_cd", "timezone", "session_id", "operating_system_type",
    "battery", "device_system_version", "screen_size", "developer_tools",
    "phone_voip_call_state", "web_rdp_connection", "compromised",
]

FINAL_FEATURE_COLS = [
    "customer_id", "event_type_nm", "event_desc", "channel_indicator_type",
    "channel_indicator_sub_type", "currency_iso_cd", "mcc_code_i", "pos_cd", "timezone",
    "operating_system_type", "phone_voip_call_state", "web_rdp_connection",
    "developer_tools_i", "compromised_i",
    "amt", "amt_log_abs", "amt_is_negative", "hour", "weekday", "day", "month",
    "is_weekend", "event_day_number", "battery_pct", "os_ver_major", "screen_w",
    "screen_h", "screen_pixels", "screen_ratio", "session_id",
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
    "event_id", "period", "event_ts", "is_train_sample", "is_test",
    "train_target_raw", "target_bin",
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

# Copy-on-write dramatically reduces accidental pandas copies on recent versions.
try:
    pd.options.mode.copy_on_write = True
except Exception:
    pass


def trim_memory() -> None:
    gc.collect()
    if os.name == "posix":
        try:
            libc = ctypes.CDLL("libc.so.6")
            libc.malloc_trim(0)
        except Exception:
            pass


# ----------------------------- FEATURE BUILDING -----------------------------

def period_frames_for_part(data_dir: Path, part_id: int) -> pl.LazyFrame:
    custs_lf = (
        pl.scan_parquet(data_dir / f"pretrain_part_{part_id}.parquet")
        .select("customer_id")
        .unique()
    )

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
    pretest_lf = (
        pl.scan_parquet(data_dir / "pretest.parquet")
        .select(BASE_COLS)
        .join(custs_lf, on="customer_id", how="inner")
        .with_columns(pl.lit("pretest").alias("period"))
    )
    test_lf = (
        pl.scan_parquet(data_dir / "test.parquet")
        .select(BASE_COLS)
        .join(custs_lf, on="customer_id", how="inner")
        .with_columns(pl.lit("test").alias("period"))
    )

    return pl.concat([pretrain_lf, train_lf, pretest_lf, test_lf], how="vertical_relaxed")


def build_features_for_part(
    data_dir: Path,
    cache_dir: Path,
    labels_lf: pl.LazyFrame,
    part_id: int,
    random_seed: int,
    neg_sample_mod_recent: int,
    neg_sample_mod_old: int,
    neg_sample_border: str,
    force: bool = False,
) -> Path:
    out_path = cache_dir / f"features_part_{part_id}.parquet"
    if out_path.exists() and not force:
        print(f"[part {part_id}] use cache -> {out_path.name}")
        return out_path

    print(f"[part {part_id}] building base features...")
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
            pl.col("battery").str.extract(r"(\\d{1,3})", 1).cast(pl.Int16, strict=False).fill_null(-1).alias("battery_pct"),
            pl.col("device_system_version").str.extract(r"^(\\d+)", 1).cast(pl.Int16, strict=False).fill_null(-1).alias("os_ver_major"),
            pl.col("screen_size").str.extract(r"^(\\d+)", 1).cast(pl.Int16, strict=False).fill_null(-1).alias("screen_w"),
            pl.col("screen_size").str.extract(r"x(\\d+)$", 1).cast(pl.Int16, strict=False).fill_null(-1).alias("screen_h"),
            pl.col("developer_tools").cast(pl.Int8, strict=False).fill_null(-1).alias("developer_tools_i"),
            pl.col("compromised").cast(pl.Int8, strict=False).fill_null(-1).alias("compromised_i"),
        ])
        .drop([
            "event_dttm", "operaton_amt", "mcc_code", "battery",
            "device_system_version", "screen_size", "developer_tools", "compromised",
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
        ((pl.col("period") == "train") &
         (pl.col("train_target_raw") == -1) &
         (((pl.col("event_ts") >= border_expr) & ((pl.struct(["event_id", "customer_id"]).hash(seed=random_seed) % neg_sample_mod_recent) == 0)) |
          ((pl.col("event_ts") < border_expr) & ((pl.struct(["event_id", "customer_id"]).hash(seed=random_seed + 17) % neg_sample_mod_old) == 0))))
        .alias("keep_green")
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
        (pl.col("screen_w").cast(pl.Int32) * pl.col("screen_h").cast(pl.Int32)).cast(pl.Int32).alias("screen_pixels"),
        pl.when((pl.col("screen_h") > 0) & (pl.col("screen_w") > 0))
        .then(pl.col("screen_w").cast(pl.Float32) / pl.col("screen_h").cast(pl.Float32))
        .otherwise(0.0)
        .cast(pl.Float32)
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

    select_cols = [
        "event_id", "period", "event_ts", "is_train_sample", "is_test",
        "train_target_raw", "target_bin",
    ] + FINAL_FEATURE_COLS

    out_df = (
        lf.filter(pl.col("is_train_sample") | pl.col("is_test"))
        .select(select_cols)
        .collect()
    )

    out_df.write_parquet(out_path, compression="zstd")
    print(
        f"[part {part_id}] done: rows={out_df.height:,}, "
        f"train_sample={int(out_df.filter(pl.col('is_train_sample')).height):,}, "
        f"test={int(out_df.filter(pl.col('is_test')).height):,}"
    )
    del out_df
    trim_memory()
    return out_path


# ----------------------------- PRIORS -----------------------------

def train_scan_with_expr(data_dir: Path, expr: pl.Expr) -> pl.LazyFrame:
    return pl.concat([
        pl.scan_parquet(data_dir / f"train_part_{i}.parquet").select([pl.col("event_id"), expr])
        for i in [1, 2, 3]
    ], how="vertical_relaxed")


def build_prior_table(
    data_dir: Path,
    cache_dir: Path,
    labels_lf: pl.LazyFrame,
    key_name: str,
    expr: pl.Expr,
    force: bool = False,
) -> Path:
    out_path = cache_dir / f"prior_{key_name}.parquet"
    if out_path.exists() and not force:
        return out_path

    print(f"Building priors for: {key_name}")
    lf = train_scan_with_expr(data_dir, expr)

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
    del prior
    trim_memory()
    return out_path


def enrich_split_part(
    cache_dir: Path,
    part_id: int,
    prior_paths: Sequence[Path],
    force: bool = False,
) -> Tuple[Path, Path]:
    train_out = cache_dir / f"train_enriched_part_{part_id}.parquet"
    test_out = cache_dir / f"test_enriched_part_{part_id}.parquet"
    if train_out.exists() and test_out.exists() and not force:
        print(f"[part {part_id}] enriched splits cache hit")
        return train_out, test_out

    print(f"[part {part_id}] joining priors and splitting train/test...")
    lf = pl.scan_parquet(cache_dir / f"features_part_{part_id}.parquet")

    prior_feature_cols: List[str] = []
    for prior_path in prior_paths:
        prior_scan = pl.scan_parquet(prior_path)
        key_name = prior_scan.collect_schema().names()[0]
        prior_cols = prior_scan.collect_schema().names()[1:]
        lf = lf.join(prior_scan, on=key_name, how="left")
        prior_feature_cols.extend(prior_cols)

    if prior_feature_cols:
        lf = lf.with_columns([pl.col(c).fill_null(pl.col(c).mean()).alias(c) for c in prior_feature_cols])

    train_df = lf.filter(pl.col("is_train_sample")).collect()
    test_df = lf.filter(pl.col("is_test")).collect()

    train_df.write_parquet(train_out, compression="zstd")
    test_df.write_parquet(test_out, compression="zstd")
    print(f"[part {part_id}] train={train_df.height:,}, test={test_df.height:,}")

    del train_df, test_df
    trim_memory()
    return train_out, test_out


# ----------------------------- DATAFRAME LOADING -----------------------------

def load_parquet_parts(paths: Sequence[Path]) -> pl.DataFrame:
    return pl.concat([pl.read_parquet(p) for p in paths], how="vertical_relaxed")


def cast_polars_for_memory(df: pl.DataFrame, feature_cols: Sequence[str]) -> pl.DataFrame:
    casts: List[pl.Expr] = []
    for c in feature_cols:
        dt = df.schema.get(c)
        if dt is None:
            continue
        if c in CAT_COLS:
            if dt in (pl.Int64, pl.UInt64):
                casts.append(pl.col(c).cast(pl.Int32).alias(c))
            elif dt not in (pl.Int8, pl.Int16, pl.Int32, pl.UInt8, pl.UInt16, pl.UInt32):
                casts.append(pl.col(c).cast(pl.Int32, strict=False).fill_null(-1).alias(c))
        else:
            if dt == pl.Float64:
                casts.append(pl.col(c).cast(pl.Float32).alias(c))
            elif dt == pl.Int64:
                casts.append(pl.col(c).cast(pl.Int32).alias(c))
            elif dt == pl.UInt64:
                casts.append(pl.col(c).cast(pl.UInt32).alias(c))
    if casts:
        df = df.with_columns(casts)
    return df


def to_pandas_optimized(df: pl.DataFrame, feature_cols: Sequence[str]) -> pd.DataFrame:
    df = cast_polars_for_memory(df, feature_cols)
    pdf = df.to_pandas()

    for c in feature_cols:
        if c not in pdf.columns:
            continue
        s = pdf[c]
        if c in CAT_COLS:
            if pd.api.types.is_integer_dtype(s):
                pdf[c] = pd.to_numeric(s, downcast="integer")
            else:
                pdf[c] = pd.to_numeric(s, errors="coerce").fillna(-1).astype(np.int32)
        else:
            if pd.api.types.is_float_dtype(s):
                pdf[c] = pd.to_numeric(s, downcast="float")
            elif pd.api.types.is_integer_dtype(s):
                pdf[c] = pd.to_numeric(s, downcast="integer")

    if "event_ts" in pdf.columns:
        pdf["event_ts"] = pd.to_datetime(pdf["event_ts"])
    return pdf


def load_train_df(
    cache_dir: Path,
    part_ids: Sequence[int],
    feature_cols: Sequence[str],
) -> pd.DataFrame:
    train_paths = [cache_dir / f"train_enriched_part_{i}.parquet" for i in part_ids]
    print("Loading train parts...")
    train_pl = load_parquet_parts(train_paths)
    train_df = to_pandas_optimized(train_pl, feature_cols)
    del train_pl
    trim_memory()
    return train_df


def load_test_df(
    cache_dir: Path,
    part_ids: Sequence[int],
    feature_cols: Sequence[str],
) -> pd.DataFrame:
    test_paths = [cache_dir / f"test_enriched_part_{i}.parquet" for i in part_ids]
    print("Loading test parts...")
    test_pl = load_parquet_parts(test_paths)
    test_df = to_pandas_optimized(test_pl, feature_cols)
    del test_pl
    trim_memory()
    return test_df


# ----------------------------- MODEL HELPERS -----------------------------

def make_weights(raw_target: np.ndarray) -> np.ndarray:
    return np.where(raw_target == 1, 10.0, np.where(raw_target == 0, 2.5, 1.0)).astype(np.float32)


def base_perf_params(use_gpu: bool, devices: str = "0") -> Dict[str, object]:
    params: Dict[str, object] = {
        "random_seed": 42,
        "allow_writing_files": False,
        "verbose": 200,
        "metric_period": 100,
    }
    if use_gpu:
        params.update({
            "task_type": "GPU",
            "devices": devices,
            "gpu_ram_part": 0.80,
            "pinned_memory_size": "4gb",
            "gpu_cat_features_storage": "CpuPinnedMemory",
            "thread_count": min(8, os.cpu_count() or 8),
        })
    else:
        params.update({
            "task_type": "CPU",
            "thread_count": max(1, (os.cpu_count() or 4) - 1),
            "used_ram_limit": "26gb",
        })
    return params


def fit_with_holdout(
    *,
    train_df: pd.DataFrame,
    feature_cols: Sequence[str],
    cat_cols: Sequence[str],
    fit_mask: np.ndarray,
    eval_mask: np.ndarray,
    global_val_mask: np.ndarray,
    y_fit_full: np.ndarray,
    w_fit_full: np.ndarray,
    model_params: Dict[str, object],
    use_gpu: bool,
    devices: str,
    model_name: str,
) -> Tuple[int, float, np.ndarray, Dict[str, object]]:
    fit_idx = np.flatnonzero(fit_mask)
    eval_idx = np.flatnonzero(eval_mask)
    global_val_idx = np.flatnonzero(global_val_mask)

    X_tr = train_df.iloc[fit_idx][list(feature_cols)]
    y_tr = y_fit_full[fit_idx]
    w_tr = w_fit_full[fit_idx]

    X_eval = train_df.iloc[eval_idx][list(feature_cols)]
    y_eval = y_fit_full[eval_idx]
    w_eval = w_fit_full[eval_idx]

    params = model_params.copy()
    params.update(base_perf_params(use_gpu=use_gpu, devices=devices))

    train_pool = Pool(X_tr, y_tr, weight=w_tr, cat_features=list(cat_cols))
    eval_pool = Pool(X_eval, y_eval, weight=w_eval, cat_features=list(cat_cols))

    model = CatBoostClassifier(**params)
    print(f"Training holdout {model_name}...")
    model.fit(train_pool, eval_set=eval_pool, use_best_model=True)

    best_iter = model.get_best_iteration()
    if best_iter is None or best_iter <= 0:
        best_iter = int(params.get("iterations", 1000))

    eval_raw = model.predict(eval_pool, prediction_type="RawFormulaVal")
    eval_ap = average_precision_score(y_eval, eval_raw)
    print(f"[{model_name}] best_iter={best_iter}, subset_val_pr_auc={eval_ap:.6f}")

    del train_pool, eval_pool, X_tr, y_tr, w_tr, X_eval, y_eval, w_eval
    trim_memory()

    X_global_val = train_df.iloc[global_val_idx][list(feature_cols)]
    global_val_pool = Pool(X_global_val, cat_features=list(cat_cols))
    pred_global_val = model.predict(global_val_pool, prediction_type="RawFormulaVal").astype(np.float32)

    del global_val_pool, X_global_val, model
    trim_memory()
    return int(best_iter), float(eval_ap), pred_global_val, params


def refit_full_and_predict(
    *,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: Sequence[str],
    cat_cols: Sequence[str],
    fit_mask: np.ndarray,
    y_full: np.ndarray,
    w_full: np.ndarray,
    base_params: Dict[str, object],
    best_iter: int,
    model_name: str,
) -> np.ndarray:
    fit_idx = np.flatnonzero(fit_mask)
    X_fit = train_df.iloc[fit_idx][list(feature_cols)]
    y_fit = y_full[fit_idx]
    w_fit = w_full[fit_idx]

    params = base_params.copy()
    params.pop("od_type", None)
    params.pop("od_wait", None)
    params["iterations"] = int(max(300, best_iter))

    fit_pool = Pool(X_fit, y_fit, weight=w_fit, cat_features=list(cat_cols))
    test_pool = Pool(test_df[list(feature_cols)], cat_features=list(cat_cols))

    model = CatBoostClassifier(**params)
    print(f"Refit full {model_name}...")
    model.fit(fit_pool, verbose=200)
    pred = model.predict(test_pool, prediction_type="RawFormulaVal").astype(np.float32)

    del X_fit, y_fit, w_fit, fit_pool, test_pool, model
    trim_memory()
    return pred


def sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -40, 40)
    return 1.0 / (1.0 + np.exp(-x))


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-8, 1 - 1e-8)
    return np.log(p / (1 - p))


# ----------------------------- MAIN PIPELINE -----------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--cache-dir", type=Path, default=Path("cache_opt"))
    parser.add_argument("--out-dir", type=Path, default=Path("out_opt"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use-gpu", action="store_true")
    parser.add_argument("--devices", type=str, default="0")
    parser.add_argument("--neg-sample-mod-recent", type=int, default=10)
    parser.add_argument("--neg-sample-mod-old", type=int, default=30)
    parser.add_argument("--neg-sample-border", type=str, default="2025-04-01 00:00:00")
    parser.add_argument("--val-start", type=str, default="2025-05-01")
    parser.add_argument("--recent-border", type=str, default="2025-02-01")
    parser.add_argument("--force-rebuild-features", action="store_true")
    parser.add_argument("--force-rebuild-priors", action="store_true")
    parser.add_argument("--force-rebuild-enriched", action="store_true")
    parser.add_argument("--retrain-on-full", action="store_true")
    args = parser.parse_args()

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    labels_lf = pl.scan_parquet(args.data_dir / "train_labels.parquet")

    # 1) build compact per-part feature caches
    feature_paths: List[Path] = []
    for part_id in [1, 2, 3]:
        feature_paths.append(
            build_features_for_part(
                data_dir=args.data_dir,
                cache_dir=args.cache_dir,
                labels_lf=labels_lf,
                part_id=part_id,
                random_seed=args.seed,
                neg_sample_mod_recent=args.neg_sample_mod_recent,
                neg_sample_mod_old=args.neg_sample_mod_old,
                neg_sample_border=args.neg_sample_border,
                force=args.force_rebuild_features,
            )
        )
    print("Feature caches ready:", [p.name for p in feature_paths])

    # 2) priors once, from raw train only
    prior_paths: List[Path] = []
    for key_name, expr in PRIOR_COL_DEFS.items():
        prior_paths.append(
            build_prior_table(
                data_dir=args.data_dir,
                cache_dir=args.cache_dir,
                labels_lf=labels_lf,
                key_name=key_name,
                expr=expr,
                force=args.force_rebuild_priors,
            )
        )

    # 3) join priors per part and split train/test to avoid one giant feature frame in RAM
    for part_id in [1, 2, 3]:
        enrich_split_part(
            cache_dir=args.cache_dir,
            part_id=part_id,
            prior_paths=prior_paths,
            force=args.force_rebuild_enriched,
        )

    # Inspect schema once to derive final feature list.
    schema_df = pl.read_parquet(args.cache_dir / "train_enriched_part_1.parquet", n_rows=5)
    feature_cols = [c for c in schema_df.columns if c not in META_COLS and c != "target"]
    cat_cols = [c for c in CAT_COLS if c in feature_cols]
    print("n_features=", len(feature_cols), "n_cat=", len(cat_cols))
    del schema_df
    trim_memory()

    # 4) load TRAIN only first; keep test off-RAM until refit stage
    train_df = load_train_df(args.cache_dir, [1, 2, 3], feature_cols)

    raw_target = train_df["train_target_raw"].to_numpy(np.int8, copy=False)
    y_main = (raw_target == 1).astype(np.int8)
    w_main = make_weights(raw_target)

    val_start = pd.Timestamp(args.val_start)
    recent_border = pd.Timestamp(args.recent_border)
    val_mask = train_df["event_ts"].to_numpy() >= np.datetime64(val_start)

    # Base hyperparameters: IDENTICAL model capacity to notebook.
    params_main = {
        "loss_function": "Logloss",
        "eval_metric": "AUC",
        "iterations": 5000,
        "learning_rate": 0.05,
        "depth": 8,
        "od_type": "Iter",
        "od_wait": 300,
    }
    params_recent = params_main.copy()
    params_susp = params_main.copy()
    params_rg = params_main.copy()

    # MAIN
    best_iter_main, ap_main, pred_main_val, used_params_main = fit_with_holdout(
        train_df=train_df,
        feature_cols=feature_cols,
        cat_cols=cat_cols,
        fit_mask=~val_mask,
        eval_mask=val_mask,
        global_val_mask=val_mask,
        y_fit_full=y_main,
        w_fit_full=w_main,
        model_params=params_main,
        use_gpu=args.use_gpu,
        devices=args.devices,
        model_name="MAIN",
    )

    # RECENT
    recent_mask = ((train_df["event_ts"].to_numpy() >= np.datetime64(recent_border)) | (raw_target != -1))
    best_iter_recent, ap_recent, pred_recent_val, used_params_recent = fit_with_holdout(
        train_df=train_df,
        feature_cols=feature_cols,
        cat_cols=cat_cols,
        fit_mask=recent_mask & (~val_mask),
        eval_mask=recent_mask & val_mask,
        global_val_mask=val_mask,
        y_fit_full=y_main,
        w_fit_full=w_main,
        model_params=params_recent,
        use_gpu=args.use_gpu,
        devices=args.devices,
        model_name="RECENT",
    )

    # SUSPICIOUS
    y_susp = (raw_target != -1).astype(np.int8)
    w_susp = np.where(raw_target != -1, 6.0, 1.2).astype(np.float32)
    best_iter_susp, ap_susp, pred_susp_val, used_params_susp = fit_with_holdout(
        train_df=train_df,
        feature_cols=feature_cols,
        cat_cols=cat_cols,
        fit_mask=~val_mask,
        eval_mask=val_mask,
        global_val_mask=val_mask,
        y_fit_full=y_susp,
        w_fit_full=w_susp,
        model_params=params_susp,
        use_gpu=args.use_gpu,
        devices=args.devices,
        model_name="SUSP",
    )

    # RED|SUSP (red vs yellow on labeled only)
    labeled_mask = raw_target != -1
    y_rg = (raw_target[labeled_mask] == 1).astype(np.int8)
    y_rg_full = np.zeros_like(raw_target, dtype=np.int8)
    y_rg_full[labeled_mask] = y_rg
    w_rg_full = np.ones_like(raw_target, dtype=np.float32)
    w_rg_full[labeled_mask] = np.where(raw_target[labeled_mask] == 1, 2.2, 1.0).astype(np.float32)
    best_iter_rg, ap_rg, pred_rg_val, used_params_rg = fit_with_holdout(
        train_df=train_df,
        feature_cols=feature_cols,
        cat_cols=cat_cols,
        fit_mask=labeled_mask & (~val_mask),
        eval_mask=labeled_mask & val_mask,
        global_val_mask=val_mask,
        y_fit_full=y_rg_full,
        w_fit_full=w_rg_full,
        model_params=params_rg,
        use_gpu=args.use_gpu,
        devices=args.devices,
        model_name="RED_VS_YELLOW",
    )

    # Blend on validation only. Predictions are already aligned to global val.
    y_val = y_main[val_mask]
    pred_prod_val = logit(sigmoid(pred_susp_val) * sigmoid(pred_rg_val)).astype(np.float32)

    best_ap = -1.0
    best_w = None
    for w_m in np.arange(0.30, 0.91, 0.05):
        for w_r in np.arange(0.00, 0.41, 0.05):
            w_p = 1.0 - w_m - w_r
            if w_p < 0:
                continue
            blend = w_m * pred_main_val + w_r * pred_recent_val + w_p * pred_prod_val
            ap = average_precision_score(y_val, blend)
            if ap > best_ap:
                best_ap = float(ap)
                best_w = (float(w_m), float(w_r), float(w_p))

    print(f"MAIN global val PR-AUC:   {average_precision_score(y_val, pred_main_val):.6f}")
    print(f"RECENT global val PR-AUC: {average_precision_score(y_val, pred_recent_val):.6f}")
    print(f"PROD global val PR-AUC:   {average_precision_score(y_val, pred_prod_val):.6f}")
    print("Best blend weights:", best_w)
    print(f"Best blended PR-AUC:      {best_ap:.6f}")

    del pred_main_val, pred_recent_val, pred_susp_val, pred_rg_val, pred_prod_val, y_val
    trim_memory()

    # 5) load TEST only now.
    test_df = load_test_df(args.cache_dir, [1, 2, 3], feature_cols)

    if args.retrain_on_full:
        pred_main_test = refit_full_and_predict(
            train_df=train_df,
            test_df=test_df,
            feature_cols=feature_cols,
            cat_cols=cat_cols,
            fit_mask=np.ones(len(train_df), dtype=bool),
            y_full=y_main,
            w_full=w_main,
            base_params=used_params_main,
            best_iter=best_iter_main,
            model_name="MAIN",
        )
        pred_recent_test = refit_full_and_predict(
            train_df=train_df,
            test_df=test_df,
            feature_cols=feature_cols,
            cat_cols=cat_cols,
            fit_mask=recent_mask,
            y_full=y_main,
            w_full=w_main,
            base_params=used_params_recent,
            best_iter=best_iter_recent,
            model_name="RECENT",
        )
        pred_susp_test = refit_full_and_predict(
            train_df=train_df,
            test_df=test_df,
            feature_cols=feature_cols,
            cat_cols=cat_cols,
            fit_mask=np.ones(len(train_df), dtype=bool),
            y_full=y_susp,
            w_full=w_susp,
            base_params=used_params_susp,
            best_iter=best_iter_susp,
            model_name="SUSP",
        )
        pred_rg_test = refit_full_and_predict(
            train_df=train_df,
            test_df=test_df,
            feature_cols=feature_cols,
            cat_cols=cat_cols,
            fit_mask=labeled_mask,
            y_full=y_rg_full,
            w_full=w_rg_full,
            base_params=used_params_rg,
            best_iter=best_iter_rg,
            model_name="RED_VS_YELLOW",
        )
    else:
        raise ValueError("This optimized script is intended to run with --retrain-on-full")

    pred_prod_test = logit(sigmoid(pred_susp_test) * sigmoid(pred_rg_test)).astype(np.float32)
    w_m, w_r, w_p = best_w
    pred_blend = (w_m * pred_main_test + w_r * pred_recent_test + w_p * pred_prod_test).astype(np.float32)

    pred_df = pd.DataFrame({
        "event_id": test_df["event_id"].to_numpy(copy=False),
        "predict": pred_blend,
    })

    sample_submit = pd.read_csv(args.data_dir / "sample_submit.csv")
    submission = sample_submit[["event_id"]].merge(pred_df, on="event_id", how="left")
    missing = int(submission["predict"].isna().sum())
    print("Submission rows:", len(submission), "Missing predictions:", missing)
    if missing != 0:
        raise RuntimeError("Some test event_id are missing in predictions")

    out_path = args.out_dir / "submission_optimized.csv"
    submission.to_csv(out_path, index=False)
    print("Saved ->", out_path)


if __name__ == "__main__":
    main()
