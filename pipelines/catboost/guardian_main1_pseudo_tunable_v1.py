
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
guardian_main1_pseudo_tunable_v1.py

What this script does
---------------------
A full rewrite of the original main1.ipynb pipeline with the same core idea:
- causal sequential features in Polars
- sampled green class from train only
- optional smoothed category priors
- 4 CatBoost experts:
    1) MAIN: red vs rest
    2) RECENT: recent regime + all labeled
    3) SUSP: (red + yellow) vs green
    4) RG: red vs yellow on labeled only
- blend search on holdout

Added compared to the notebook
------------------------------
1) PRETEST is explicitly included into feature cache.
2) PRETEST / TEST are deduplicated by event_id with TEST priority.
3) Pseudo-labeling on recent PRETEST is supported.
4) A dedicated hyperparameter search mode is built in.
5) Blend weights that affect final answer are searched too.

Typical usage
-------------
Build/train final model:
    python guardian_main1_pseudo_tunable_v1.py train \
      --data-dir guardian_data \
      --cache-dir cache_main1_pseudo \
      --out-dir out_guardian_MAIN1_PSEUDO_TUNED_v1 \
      --use-gpu --devices 0 \
      --retrain-on-full

Tune:
    python guardian_main1_pseudo_tunable_v1.py tune \
      --data-dir guardian_data \
      --cache-dir cache_main1_pseudo \
      --out-dir out_guardian_MAIN1_PSEUDO_TUNE_v1 \
      --use-gpu --devices 0 \
      --stage1-trials 18 \
      --stage2-trials 8 \
      --topk-stage1 4
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import os
import random
import shutil
import sys
from copy import deepcopy
from dataclasses import asdict, dataclass
from datetime import timedelta
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import polars as pl
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import average_precision_score


# =============================================================================
# Schema from main1 notebook
# =============================================================================

BASE_COLS = [
    "customer_id", "event_id", "event_dttm", "event_type_nm", "event_desc",
    "channel_indicator_type", "channel_indicator_sub_type", "operaton_amt", "currency_iso_cd",
    "mcc_code", "pos_cd", "timezone", "session_id", "operating_system_type",
    "battery", "device_system_version", "screen_size", "developer_tools",
    "phone_voip_call_state", "web_rdp_connection", "compromised",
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
]

CAT_COLS = [
    "customer_id", "event_type_nm", "event_desc", "channel_indicator_type",
    "channel_indicator_sub_type", "currency_iso_cd", "mcc_code_i", "pos_cd",
    "timezone", "operating_system_type", "phone_voip_call_state", "web_rdp_connection",
    "developer_tools_i", "compromised_i",
]

META_COLS = [
    "event_id", "period", "event_ts", "is_train_sample", "is_pretest", "is_test",
    "train_target_raw", "target_bin",
]

PRIOR_COL_DEFS: Dict[str, pl.Expr] = {
    "event_desc": pl.col("event_desc").cast(pl.Int32, strict=False).fill_null(-1).alias("event_desc"),
    "mcc_code_i": pl.col("mcc_code").cast(pl.Int32, strict=False).fill_null(-1).alias("mcc_code_i"),
    "timezone": pl.col("timezone").cast(pl.Int32, strict=False).fill_null(-1).alias("timezone"),
    "operating_system_type": pl.col("operating_system_type").cast(pl.Int16, strict=False).fill_null(-1).alias("operating_system_type"),
    "channel_indicator_sub_type": pl.col("channel_indicator_sub_type").cast(pl.Int16, strict=False).fill_null(-1).alias("channel_indicator_sub_type"),
    "event_type_nm": pl.col("event_type_nm").cast(pl.Int32, strict=False).fill_null(-1).alias("event_type_nm"),
    "pos_cd": pl.col("pos_cd").cast(pl.Int16, strict=False).fill_null(-1).alias("pos_cd"),
}


# =============================================================================
# Configs
# =============================================================================

@dataclass
class CommonCFG:
    data_dir: Path
    cache_dir: Path
    out_dir: Path
    seed: int
    use_gpu: bool
    devices: str

    # green sampling from train
    neg_sample_mod_recent: int
    neg_sample_mod_old: int
    neg_sample_border: str

    # split logic
    val_start: str
    recent_border: str

    # feature / cache
    force_rebuild_features: bool
    force_rebuild_priors: bool
    add_priors: bool
    save_part_features: bool
    keep_temp: bool
    pretest_tail_days: int

@dataclass
class TrainCFG(CommonCFG):
    retrain_on_full: bool
    submission_name: str

    # model params
    iterations: int
    learning_rate: float
    depth: int
    l2_leaf_reg: float
    random_strength: float
    border_count: int
    od_wait: int
    subsample: float

    # class/sample weights
    main_red_weight: float
    main_yellow_weight: float
    main_green_weight: float
    susp_pos_weight: float
    susp_neg_weight: float
    rg_red_weight: float
    rg_yellow_weight: float

    # pseudo
    use_pretest_pseudo: bool
    pseudo_recent_days: int
    pseudo_pos_quantile: float
    pseudo_neg_quantile: float
    pseudo_susp_pos_quantile: float
    pseudo_susp_neg_quantile: float
    pseudo_rg_pos_quantile: float
    pseudo_pos_min_prob: float
    pseudo_neg_max_prob: float
    pseudo_susp_pos_min_prob: float
    pseudo_susp_neg_max_prob: float
    pseudo_rg_pos_min_prob: float
    pseudo_pos_weight: float
    pseudo_neg_weight: float
    pseudo_max_pos: int
    pseudo_max_neg: int
    pseudo_anomaly_min: int
    pseudo_calm_min: int
    pseudo_amt_ratio_anom_thr: float
    pseudo_amt_ratio_calm_max: float

    # blend
    blend_search_kind: str
    blend_step: float
    blend_fine_step: float

@dataclass
class TuneCFG(CommonCFG):
    stage1_trials: int
    stage2_trials: int
    topk_stage1: int
    trial_train_frac: float
    max_recent_pretest_rows: int
    predict_batch_size: int
    save_trial_preds: bool


# =============================================================================
# Utils
# =============================================================================

def json_default(obj):
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (pd.Timestamp,)):
        return obj.isoformat()
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, default=json_default)


def setup_logger(out_dir: Path, name: str) -> logging.Logger:
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    fh = logging.FileHandler(out_dir / "run.log", encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    return logger


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(x, dtype=np.float64), -40, 40)
    return 1.0 / (1.0 + np.exp(-x))


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-8, 1 - 1e-8)
    return np.log(p / (1.0 - p))


def safe_ap(y_true: np.ndarray, raw_score: np.ndarray) -> float:
    y_true = np.asarray(y_true)
    raw_score = np.asarray(raw_score)
    if y_true.sum() <= 0:
        return float("nan")
    return float(average_precision_score(y_true, raw_score))


def ensure_dirs(cfg: CommonCFG) -> None:
    cfg.cache_dir.mkdir(parents=True, exist_ok=True)
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    (cfg.out_dir / "models").mkdir(parents=True, exist_ok=True)


def base_catboost_params(cfg: TrainCFG | TuneCFG, seed: Optional[int] = None, extra: Optional[dict] = None) -> Dict[str, object]:
    params: Dict[str, object] = {
        "loss_function": "Logloss",
        "eval_metric": "AUC",
        "iterations": int(getattr(cfg, "iterations", 5000)),
        "learning_rate": float(getattr(cfg, "learning_rate", 0.05)),
        "depth": int(getattr(cfg, "depth", 8)),
        "l2_leaf_reg": float(getattr(cfg, "l2_leaf_reg", 8.0)),
        "random_strength": float(getattr(cfg, "random_strength", 0.5)),
        "border_count": int(getattr(cfg, "border_count", 128)),
        "bootstrap_type": "Bernoulli",
        "subsample": float(getattr(cfg, "subsample", 0.8)),
        "od_type": "Iter",
        "od_wait": int(getattr(cfg, "od_wait", 300)),
        "random_seed": int(cfg.seed if seed is None else seed),
        "allow_writing_files": False,
        "verbose": 200,
        "metric_period": 100,
    }
    if cfg.use_gpu:
        params.update({"task_type": "GPU", "devices": cfg.devices})
    else:
        params.update({"task_type": "CPU", "thread_count": max(1, (os.cpu_count() or 8) - 1)})
    if extra:
        params.update(extra)
    return params


def maybe_cleanup_part_files(cache_dir: Path, save_part_features: bool, keep_temp: bool) -> None:
    if save_part_features or keep_temp:
        return
    for p in cache_dir.glob("features_part_*.parquet"):
        try:
            p.unlink(missing_ok=True)
        except Exception:
            pass


def to_datetime_str(x: str | pd.Timestamp) -> pd.Timestamp:
    return pd.Timestamp(x)


def align_series_to_index(values: np.ndarray, src_index: np.ndarray, dst_index: np.ndarray, fill_value: Optional[float] = None) -> np.ndarray:
    s = pd.Series(values, index=src_index)
    if fill_value is None:
        fill_value = float(np.nanmean(values)) if len(values) else 0.0
    return s.reindex(dst_index).fillna(fill_value).values


# =============================================================================
# Feature engineering
# =============================================================================

def load_labels(data_dir: Path) -> Tuple[pl.LazyFrame, pl.DataFrame]:
    path = data_dir / "train_labels.parquet"
    return pl.scan_parquet(path), pl.read_parquet(path)


def prepare_pretest_test_union(data_dir: Path, custs_lf: pl.LazyFrame) -> pl.LazyFrame:
    pretest_lf = (
        pl.scan_parquet(data_dir / "pretest.parquet")
        .select(BASE_COLS)
        .join(custs_lf, on="customer_id", how="inner")
        .with_columns([
            pl.lit("pretest").alias("period"),
            pl.lit(0).alias("period_priority"),
        ])
    )
    test_lf = (
        pl.scan_parquet(data_dir / "test.parquet")
        .select(BASE_COLS)
        .join(custs_lf, on="customer_id", how="inner")
        .with_columns([
            pl.lit("test").alias("period"),
            pl.lit(1).alias("period_priority"),
        ])
    )

    union_lf = pl.concat([pretest_lf, test_lf], how="vertical_relaxed")
    union_lf = union_lf.sort(["event_id", "period_priority"]).unique(subset=["event_id"], keep="last")
    return union_lf.drop("period_priority")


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
    pretest_test_lf = prepare_pretest_test_union(data_dir, custs_lf)
    return pl.concat([pretrain_lf, train_lf, pretest_test_lf], how="vertical_relaxed")


def build_features_for_part(cfg: CommonCFG, labels_lf: pl.LazyFrame, part_id: int, logger: logging.Logger) -> Path:
    out_path = cfg.cache_dir / f"features_part_{part_id}.parquet"
    if out_path.exists() and (not cfg.force_rebuild_features):
        logger.info(f"[part {part_id}] use cache -> {out_path.name}")
        return out_path

    logger.info(f"[part {part_id}] building features...")
    lf = period_frames_for_part(cfg.data_dir, part_id)

    lf = (
        lf.with_columns([
            pl.col("event_dttm").str.strptime(pl.Datetime, format="%Y-%m-%d %H:%M:%S", strict=False).alias("event_ts"),
            pl.col("operaton_amt").cast(pl.Float64).fill_null(0.0).alias("amt"),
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
            "event_dttm", "operaton_amt", "mcc_code", "battery", "device_system_version",
            "screen_size", "developer_tools", "compromised",
        ])
        .sort(["customer_id", "event_ts", "event_id"])
    )

    # join labels
    lf = lf.join(labels_lf, on="event_id", how="left")
    lf = lf.with_columns([
        pl.when(pl.col("period") == "train")
        .then(pl.when(pl.col("target").is_null()).then(pl.lit(-1)).otherwise(pl.col("target")))
        .otherwise(pl.lit(None))
        .alias("train_target_raw")
    ])

    border_expr = pl.lit(cfg.neg_sample_border).str.strptime(pl.Datetime, format="%Y-%m-%d %H:%M:%S", strict=False)
    lf = lf.with_columns([
        (
            (pl.col("period") == "train")
            & (pl.col("train_target_raw") == -1)
            & (
                (
                    (pl.col("event_ts") >= border_expr)
                    & ((pl.struct(["event_id", "customer_id"]).hash(seed=cfg.seed) % cfg.neg_sample_mod_recent) == 0)
                )
                | (
                    (pl.col("event_ts") < border_expr)
                    & ((pl.struct(["event_id", "customer_id"]).hash(seed=cfg.seed + 17) % cfg.neg_sample_mod_old) == 0)
                )
            )
        ).alias("keep_green")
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
        (pl.col("screen_w").cast(pl.Int32) * pl.col("screen_h").cast(pl.Int32)).cast(pl.Int32).alias("screen_pixels"),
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
        (pl.cum_count("event_id").over(["customer_id", "event_type_nm"]) - 1).cast(pl.Int32).alias("cnt_prev_same_type"),
        (pl.cum_count("event_id").over(["customer_id", "event_desc"]) - 1).cast(pl.Int32).alias("cnt_prev_same_desc"),
        (pl.cum_count("event_id").over(["customer_id", "mcc_code_i"]) - 1).cast(pl.Int32).alias("cnt_prev_same_mcc"),
        (pl.cum_count("event_id").over(["customer_id", "channel_indicator_sub_type"]) - 1).cast(pl.Int32).alias("cnt_prev_same_subtype"),
        (pl.cum_count("event_id").over(["customer_id", "session_id"]) - 1).cast(pl.Int32).alias("cnt_prev_same_session"),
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
        (pl.cum_count("event_id").over(["customer_id", "event_date"]) - 1).cast(pl.Int32).alias("events_before_today"),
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

    select_cols = META_COLS + FINAL_FEATURE_COLS
    out_df = (
        lf.filter(pl.col("is_train_sample") | pl.col("is_pretest") | pl.col("is_test"))
        .select(select_cols)
        .collect(engine="streaming")
    )

    out_df.write_parquet(out_path, compression="zstd")
    logger.info(
        f"[part {part_id}] done: rows={out_df.height:,}, train_sample={int(out_df.filter(pl.col('is_train_sample')).height):,}, "
        f"pretest={int(out_df.filter(pl.col('is_pretest')).height):,}, test={int(out_df.filter(pl.col('is_test')).height):,}"
    )

    del out_df
    gc.collect()
    return out_path


def _train_scan_with_expr(data_dir: Path, expr: pl.Expr) -> pl.LazyFrame:
    return pl.concat([
        pl.scan_parquet(data_dir / f"train_part_{i}.parquet").select([pl.col("event_id"), expr])
        for i in [1, 2, 3]
    ], how="vertical_relaxed")


def build_prior_table(cfg: CommonCFG, labels_lf: pl.LazyFrame, key_name: str, expr: pl.Expr, logger: logging.Logger) -> pl.DataFrame:
    out_path = cfg.cache_dir / f"prior_{key_name}.parquet"
    if out_path.exists() and (not cfg.force_rebuild_priors):
        logger.info(f"use prior cache -> {out_path.name}")
        return pl.read_parquet(out_path)

    logger.info(f"building priors -> {key_name}")
    lf = _train_scan_with_expr(cfg.data_dir, expr)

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
        .collect(engine="streaming")
    )
    prior.write_parquet(out_path, compression="zstd")
    return prior


def load_feature_table(cfg: CommonCFG, logger: logging.Logger) -> pl.DataFrame:
    labels_lf, labels_df = load_labels(cfg.data_dir)
    logger.info(f"labels: {labels_df.shape}")

    feature_paths = [build_features_for_part(cfg, labels_lf, i, logger) for i in [1, 2, 3]]
    features = pl.concat([pl.scan_parquet(p) for p in feature_paths], how="vertical_relaxed").collect(engine="streaming")

    if cfg.add_priors:
        prior_feature_cols: List[str] = []
        for key_name, expr in PRIOR_COL_DEFS.items():
            prior_df = build_prior_table(cfg, labels_lf, key_name, expr, logger)
            features = features.join(prior_df, on=key_name, how="left")
            prior_feature_cols.extend([c for c in prior_df.columns if c != key_name])
        if prior_feature_cols:
            features = features.with_columns([pl.col(c).fill_null(pl.col(c).mean()).alias(c) for c in prior_feature_cols])

    logger.info(f"feature table shape: {features.shape}")
    logger.info(f"train sample rows: {features.filter(pl.col('is_train_sample')).height:,}")
    logger.info(f"pretest rows:      {features.filter(pl.col('is_pretest')).height:,}")
    logger.info(f"test rows:         {features.filter(pl.col('is_test')).height:,}")

    maybe_cleanup_part_files(cfg.cache_dir, cfg.save_part_features, cfg.keep_temp)
    return features


def to_pandas_tables(features: pl.DataFrame, cfg: CommonCFG, logger: logging.Logger, include_test: bool = True):
    train_pl = features.filter(pl.col("is_train_sample")).with_columns(pl.col("target_bin").cast(pl.Int8))
    pretest_pl = features.filter(pl.col("is_pretest"))

    if cfg.pretest_tail_days > 0 and pretest_pl.height > 0:
        max_pretest_ts = pretest_pl.select(pl.max("event_ts")).item()
        cutoff = pd.Timestamp(max_pretest_ts) - pd.Timedelta(days=cfg.pretest_tail_days)
        pretest_pl = pretest_pl.filter(pl.col("event_ts") >= cutoff)
        logger.info(f"keep only recent PRETEST tail: {cfg.pretest_tail_days} days -> {pretest_pl.height:,} rows")

    test_pl = features.filter(pl.col("is_test")) if include_test else None

    train_df = train_pl.to_pandas()
    pretest_df = pretest_pl.to_pandas()
    test_df = test_pl.to_pandas() if test_pl is not None else None

    del features, train_pl, pretest_pl, test_pl
    gc.collect()

    for df in [train_df, pretest_df] + ([test_df] if test_df is not None else []):
        df["event_ts"] = pd.to_datetime(df["event_ts"])

    feature_cols = [c for c in train_df.columns if c not in META_COLS]
    for bad_col in ["target", "keep_green", "event_date"]:
        if bad_col in feature_cols:
            feature_cols.remove(bad_col)

    cat_cols = [c for c in CAT_COLS if c in feature_cols]
    num_cols = [c for c in feature_cols if c not in cat_cols]

    fill_frames = [train_df, pretest_df] + ([test_df] if test_df is not None else [])
    for c in cat_cols:
        for df in fill_frames:
            df[c] = df[c].fillna(-1).astype(np.int64)

    medians = train_df[num_cols].median(numeric_only=True)
    for df in fill_frames:
        df[num_cols] = df[num_cols].fillna(medians)

    train_df = train_df.sort_values("event_ts").reset_index(drop=True)
    pretest_df = pretest_df.sort_values("event_ts").reset_index(drop=True)
    if test_df is not None:
        test_df = test_df.sort_values("event_ts").reset_index(drop=True)

    logger.info(f"features={len(feature_cols)}, cat={len(cat_cols)}, num={len(num_cols)}")
    return train_df, pretest_df, test_df, feature_cols, cat_cols, num_cols


# =============================================================================
# Modeling helpers
# =============================================================================

def make_main_weights(raw_target: np.ndarray, red_w: float, yellow_w: float, green_w: float) -> np.ndarray:
    raw_target = np.asarray(raw_target)
    return np.where(raw_target == 1, red_w, np.where(raw_target == 0, yellow_w, green_w)).astype(np.float32)


def make_susp_weights(raw_target: np.ndarray, pos_w: float, neg_w: float) -> np.ndarray:
    raw_target = np.asarray(raw_target)
    return np.where(raw_target != -1, pos_w, neg_w).astype(np.float32)


def make_rg_weights(raw_target_labeled: np.ndarray, red_w: float, yellow_w: float) -> np.ndarray:
    raw_target_labeled = np.asarray(raw_target_labeled)
    return np.where(raw_target_labeled == 1, red_w, yellow_w).astype(np.float32)


def fit_catboost_with_holdout(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    w_val: np.ndarray,
    cat_cols: List[str],
    params: Dict[str, object],
    logger: logging.Logger,
) -> Tuple[CatBoostClassifier, int, float, Dict[str, object]]:
    params = params.copy()
    train_pool = Pool(X_tr, y_tr, weight=w_tr, cat_features=cat_cols)
    val_pool = Pool(X_val, y_val, weight=w_val, cat_features=cat_cols)

    try:
        model = CatBoostClassifier(**params)
        model.fit(train_pool, eval_set=val_pool, use_best_model=True)
    except Exception as e:
        logger.warning(f"GPU fit failed, fallback to CPU: {e}")
        params.pop("devices", None)
        params["task_type"] = "CPU"
        params["thread_count"] = max(1, (os.cpu_count() or 8) - 1)
        model = CatBoostClassifier(**params)
        model.fit(train_pool, eval_set=val_pool, use_best_model=True)

    val_raw = model.predict(val_pool, prediction_type="RawFormulaVal")
    val_ap = safe_ap(y_val, val_raw)
    best_iter = model.get_best_iteration()
    if best_iter is None or best_iter <= 0:
        best_iter = int(params.get("iterations", 1000))

    logger.info(f"best_iter={best_iter} val_pr_auc={val_ap:.6f}")
    return model, int(best_iter), float(val_ap), params


def refit_full_catboost(
    X: pd.DataFrame,
    y: np.ndarray,
    w: np.ndarray,
    cat_cols: List[str],
    base_params: Dict[str, object],
    best_iter: int,
    logger: logging.Logger,
) -> CatBoostClassifier:
    params = base_params.copy()
    params.pop("od_type", None)
    params.pop("od_wait", None)
    params["iterations"] = int(max(300, best_iter))

    pool = Pool(X, np.asarray(y), weight=np.asarray(w, dtype=np.float32), cat_features=cat_cols)
    model = CatBoostClassifier(**params)
    model.fit(pool, verbose=200)
    return model


def val_weekly_report(df_val: pd.DataFrame, y_val: np.ndarray, raw_pred: np.ndarray) -> Dict[str, float]:
    tmp = df_val[["event_ts"]].copy()
    tmp["y"] = y_val
    tmp["pred"] = raw_pred
    tmp["val_week"] = ((tmp["event_ts"].dt.floor("D") - tmp["event_ts"].min().floor("D")).dt.days // 7) + 1
    out: Dict[str, float] = {}
    for wk, part in tmp.groupby("val_week", sort=True):
        if part["y"].sum() <= 0:
            continue
        out[f"week_{int(wk)}"] = float(average_precision_score(part["y"], part["pred"]))
    return out


def search_blend_3way(y_val: np.ndarray, pred_main: np.ndarray, pred_recent: np.ndarray, pred_prod: np.ndarray, step: float = 0.05) -> Tuple[dict, float]:
    best_ap = -1.0
    best_cfg = {"kind": "3way", "w_main": 0.70, "w_recent": 0.20, "w_prod": 0.10}
    grid = np.arange(0.0, 1.0 + 1e-9, step)
    for w_main in grid:
        for w_recent in grid:
            w_prod = 1.0 - w_main - w_recent
            if w_prod < -1e-12 or w_prod > 1.0:
                continue
            score = w_main * pred_main + w_recent * pred_recent + w_prod * pred_prod
            ap = safe_ap(y_val, score)
            if ap > best_ap:
                best_ap = ap
                best_cfg = {"kind": "3way", "w_main": float(w_main), "w_recent": float(w_recent), "w_prod": float(max(0.0, w_prod))}
    return best_cfg, float(best_ap)


def search_blend_4way(y_val: np.ndarray, pred_main: np.ndarray, pred_recent: np.ndarray, pred_prod: np.ndarray, pred_susp: np.ndarray, step: float = 0.05) -> Tuple[dict, float]:
    best_ap = -1.0
    best_cfg = {"kind": "4way", "w_main": 0.50, "w_recent": 0.15, "w_prod": 0.25, "w_susp": 0.10}
    grid = np.arange(0.0, 1.0 + 1e-9, step)
    for w_main in grid:
        for w_recent in grid:
            for w_prod in grid:
                w_susp = 1.0 - w_main - w_recent - w_prod
                if w_susp < -1e-12 or w_susp > 1.0:
                    continue
                score = w_main * pred_main + w_recent * pred_recent + w_prod * pred_prod + w_susp * pred_susp
                ap = safe_ap(y_val, score)
                if ap > best_ap:
                    best_ap = ap
                    best_cfg = {
                        "kind": "4way",
                        "w_main": float(w_main),
                        "w_recent": float(w_recent),
                        "w_prod": float(w_prod),
                        "w_susp": float(max(0.0, w_susp)),
                    }
    return best_cfg, float(best_ap)


def refine_blend_search(
    y_val: np.ndarray,
    pred_main: np.ndarray,
    pred_recent: np.ndarray,
    pred_prod: np.ndarray,
    pred_susp: np.ndarray,
    coarse_cfg: dict,
    fine_step: float = 0.01,
    radius: float = 0.08,
) -> Tuple[dict, float]:
    best_ap = -1.0
    best_cfg = deepcopy(coarse_cfg)

    def ar(center: float):
        lo = max(0.0, center - radius)
        hi = min(1.0, center + radius)
        return np.arange(lo, hi + 1e-9, fine_step)

    if coarse_cfg["kind"] == "3way":
        for w_main in ar(coarse_cfg["w_main"]):
            for w_recent in ar(coarse_cfg["w_recent"]):
                w_prod = 1.0 - w_main - w_recent
                if w_prod < -1e-12 or w_prod > 1.0:
                    continue
                score = w_main * pred_main + w_recent * pred_recent + w_prod * pred_prod
                ap = safe_ap(y_val, score)
                if ap > best_ap:
                    best_ap = ap
                    best_cfg = {"kind": "3way", "w_main": float(w_main), "w_recent": float(w_recent), "w_prod": float(max(0.0, w_prod))}
    else:
        for w_main in ar(coarse_cfg["w_main"]):
            for w_recent in ar(coarse_cfg["w_recent"]):
                for w_prod in ar(coarse_cfg["w_prod"]):
                    w_susp = 1.0 - w_main - w_recent - w_prod
                    if w_susp < -1e-12 or w_susp > 1.0:
                        continue
                    score = w_main * pred_main + w_recent * pred_recent + w_prod * pred_prod + w_susp * pred_susp
                    ap = safe_ap(y_val, score)
                    if ap > best_ap:
                        best_ap = ap
                        best_cfg = {
                            "kind": "4way",
                            "w_main": float(w_main),
                            "w_recent": float(w_recent),
                            "w_prod": float(w_prod),
                            "w_susp": float(max(0.0, w_susp)),
                        }
    return best_cfg, float(best_ap)


def apply_blend_cfg(cfg: dict, pred_main: np.ndarray, pred_recent: np.ndarray, pred_prod: np.ndarray, pred_susp: np.ndarray) -> np.ndarray:
    if cfg["kind"] == "3way":
        return cfg["w_main"] * pred_main + cfg["w_recent"] * pred_recent + cfg["w_prod"] * pred_prod
    return cfg["w_main"] * pred_main + cfg["w_recent"] * pred_recent + cfg["w_prod"] * pred_prod + cfg["w_susp"] * pred_susp


# =============================================================================
# Pseudo-labeling
# =============================================================================

def build_pseudo_anomaly_score(df: pd.DataFrame, amt_ratio_anom_thr: float, amt_ratio_calm_max: float) -> Tuple[np.ndarray, np.ndarray]:
    amt_prev_ratio = np.abs(df["amt"].values) / (np.abs(df["cust_prev_amt_mean"].values) + 1.0)
    amt_delta_z = np.abs(df["amt_delta_prev"].values) / (np.abs(df["cust_prev_amt_std"].values) + 1.0)

    anomaly_score = (
        (df["cnt_prev_same_desc"].values == 0).astype(np.int16)
        + (df["cnt_prev_same_subtype"].values == 0).astype(np.int16)
        + (df["cnt_prev_same_mcc"].values == 0).astype(np.int16)
        + ((df["sec_since_prev_event"].values >= 0) & (df["sec_since_prev_event"].values <= 300)).astype(np.int16)
        + (amt_prev_ratio >= amt_ratio_anom_thr).astype(np.int16)
        + (amt_delta_z >= 3.0).astype(np.int16)
        + (df["events_before_today"].values >= 5).astype(np.int16)
        + (df["cust_prev_events"].values <= 3).astype(np.int16)
    )

    calm_score = (
        (df["cnt_prev_same_desc"].values > 0).astype(np.int16)
        + (df["cnt_prev_same_subtype"].values > 0).astype(np.int16)
        + ((df["sec_since_prev_event"].values == -1) | (df["sec_since_prev_event"].values > 1800)).astype(np.int16)
        + (amt_prev_ratio <= amt_ratio_calm_max).astype(np.int16)
        + (np.abs(df["amt_delta_prev"].values) <= (np.abs(df["cust_prev_amt_std"].values) + 10.0)).astype(np.int16)
    )
    return anomaly_score, calm_score


def score_pretest_in_batches(
    pretest_df: pd.DataFrame,
    feature_cols: List[str],
    cat_cols: List[str],
    model_main: CatBoostClassifier,
    model_recent: CatBoostClassifier,
    model_susp: CatBoostClassifier,
    model_rg: CatBoostClassifier,
    batch_size: int = 200_000,
) -> Dict[str, np.ndarray]:
    n = len(pretest_df)
    out_main = np.empty(n, dtype=np.float32)
    out_recent = np.empty(n, dtype=np.float32)
    out_susp = np.empty(n, dtype=np.float32)
    out_rg = np.empty(n, dtype=np.float32)

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        part = pretest_df.iloc[start:end]
        pool = Pool(part[feature_cols], cat_features=cat_cols)
        out_main[start:end] = model_main.predict(pool, prediction_type="RawFormulaVal")
        out_recent[start:end] = model_recent.predict(pool, prediction_type="RawFormulaVal")
        out_susp[start:end] = model_susp.predict(pool, prediction_type="RawFormulaVal")
        out_rg[start:end] = model_rg.predict(pool, prediction_type="RawFormulaVal")

    return {
        "main": out_main,
        "recent": out_recent,
        "susp": out_susp,
        "rg": out_rg,
    }


def select_pretest_pseudo(
    pretest_df: pd.DataFrame,
    feature_cols: List[str],
    cat_cols: List[str],
    model_main: CatBoostClassifier,
    model_recent: CatBoostClassifier,
    model_susp: CatBoostClassifier,
    model_rg: CatBoostClassifier,
    blend_cfg: dict,
    cfg: TrainCFG,
    logger: logging.Logger,
    batch_size: int = 200_000,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    if (not cfg.use_pretest_pseudo) or len(pretest_df) == 0:
        return pd.DataFrame(), {"used": False, "reason": "disabled_or_empty"}

    max_ts = pretest_df["event_ts"].max()
    late_cutoff = max_ts - pd.Timedelta(days=cfg.pseudo_recent_days)
    late_df = pretest_df.loc[pretest_df["event_ts"] >= late_cutoff].copy().reset_index(drop=True)
    logger.info(f"pseudo-labeling on late PRETEST only: rows={len(late_df):,} / total={len(pretest_df):,}")

    if len(late_df) == 0:
        return pd.DataFrame(), {"used": False, "reason": "no_recent_pretest"}

    preds = score_pretest_in_batches(
        late_df, feature_cols, cat_cols,
        model_main, model_recent, model_susp, model_rg,
        batch_size=batch_size,
    )

    raw_main = preds["main"]
    raw_recent = preds["recent"]
    raw_susp = preds["susp"]
    raw_rg = preds["rg"]
    raw_prod = _logit(_sigmoid(raw_susp) * _sigmoid(raw_rg))
    raw_blend = apply_blend_cfg(blend_cfg, raw_main, raw_recent, raw_prod, raw_susp)

    p_blend = _sigmoid(raw_blend)
    p_susp = _sigmoid(raw_susp)
    p_rg = _sigmoid(raw_rg)

    pos_thr = max(cfg.pseudo_pos_min_prob, float(np.quantile(p_blend, cfg.pseudo_pos_quantile)))
    neg_thr = min(cfg.pseudo_neg_max_prob, float(np.quantile(p_blend, cfg.pseudo_neg_quantile)))
    susp_pos_thr = max(cfg.pseudo_susp_pos_min_prob, float(np.quantile(p_susp, cfg.pseudo_susp_pos_quantile)))
    susp_neg_thr = min(cfg.pseudo_susp_neg_max_prob, float(np.quantile(p_susp, cfg.pseudo_susp_neg_quantile)))
    rg_pos_thr = max(cfg.pseudo_rg_pos_min_prob, float(np.quantile(p_rg, cfg.pseudo_rg_pos_quantile)))

    anomaly_score, calm_score = build_pseudo_anomaly_score(
        late_df,
        amt_ratio_anom_thr=cfg.pseudo_amt_ratio_anom_thr,
        amt_ratio_calm_max=cfg.pseudo_amt_ratio_calm_max,
    )

    pos_mask = (
        (p_blend >= pos_thr)
        & (p_susp >= susp_pos_thr)
        & (p_rg >= rg_pos_thr)
        & (anomaly_score >= cfg.pseudo_anomaly_min)
    )
    neg_mask = (
        (p_blend <= neg_thr)
        & (p_susp <= susp_neg_thr)
        & (calm_score >= cfg.pseudo_calm_min)
    )

    pos_idx = np.where(pos_mask)[0]
    neg_idx = np.where(neg_mask)[0]

    if len(pos_idx) > cfg.pseudo_max_pos:
        rank = raw_blend[pos_idx] + 0.20 * raw_susp[pos_idx] + 0.10 * anomaly_score[pos_idx]
        pos_idx = pos_idx[np.argsort(-rank)[: cfg.pseudo_max_pos]]

    if len(neg_idx) > cfg.pseudo_max_neg:
        rank = raw_blend[neg_idx] + 0.15 * raw_susp[neg_idx] - 0.05 * calm_score[neg_idx]
        neg_idx = neg_idx[np.argsort(rank)[: cfg.pseudo_max_neg]]

    pos_df = late_df.iloc[pos_idx].copy()
    neg_df = late_df.iloc[neg_idx].copy()

    pos_df["pseudo_label"] = 1
    pos_df["pseudo_weight"] = cfg.pseudo_pos_weight
    pos_df["pseudo_source"] = "pretest_pos"

    neg_df["pseudo_label"] = 0
    neg_df["pseudo_weight"] = cfg.pseudo_neg_weight
    neg_df["pseudo_source"] = "pretest_neg"

    pseudo_df = pd.concat([pos_df, neg_df], axis=0, ignore_index=True)
    if len(pseudo_df) > 0:
        pseudo_df = pseudo_df.sort_values("event_ts").reset_index(drop=True)

    stats = {
        "used": True,
        "pretest_rows": int(len(pretest_df)),
        "pretest_late_rows": int(len(late_df)),
        "pseudo_pos": int(len(pos_df)),
        "pseudo_neg": int(len(neg_df)),
        "pos_thr": pos_thr,
        "neg_thr": neg_thr,
        "susp_pos_thr": susp_pos_thr,
        "susp_neg_thr": susp_neg_thr,
        "rg_pos_thr": rg_pos_thr,
        "late_cutoff": str(late_cutoff),
        "pseudo_pos_weight": cfg.pseudo_pos_weight,
        "pseudo_neg_weight": cfg.pseudo_neg_weight,
    }
    logger.info(f"pseudo stats: {stats}")
    return pseudo_df, stats


# =============================================================================
# Core training / evaluation
# =============================================================================

def fit_four_models_holdout(
    train_df: pd.DataFrame,
    feature_cols: List[str],
    cat_cols: List[str],
    cfg: TrainCFG,
    logger: logging.Logger,
    seed_shift: int = 0,
) -> dict:
    val_mask = train_df["event_ts"] >= pd.Timestamp(cfg.val_start)
    recent_border = pd.Timestamp(cfg.recent_border)

    X_all = train_df[feature_cols]
    raw_target = train_df["train_target_raw"].values
    y_main = train_df["target_bin"].astype(np.int8).values
    y_val = train_df.loc[val_mask, "target_bin"].astype(np.int8).values

    main_params = base_catboost_params(cfg, seed=cfg.seed + seed_shift)
    recent_params = base_catboost_params(cfg, seed=cfg.seed + seed_shift + 101)
    susp_params = base_catboost_params(cfg, seed=cfg.seed + seed_shift + 202)
    rg_params = base_catboost_params(cfg, seed=cfg.seed + seed_shift + 303)

    # MAIN
    w_main = make_main_weights(raw_target, cfg.main_red_weight, cfg.main_yellow_weight, cfg.main_green_weight)
    model_main, best_iter_main, ap_main, used_params_main = fit_catboost_with_holdout(
        X_all.loc[~val_mask], y_main[~val_mask], w_main[~val_mask],
        X_all.loc[val_mask], y_main[val_mask], w_main[val_mask],
        cat_cols, main_params, logger,
    )

    # RECENT
    recent_mask = (train_df["event_ts"] >= recent_border) | (train_df["train_target_raw"] != -1)
    recent_train_mask = recent_mask & (~val_mask)
    recent_val_mask = recent_mask & val_mask

    y_recent_full = train_df.loc[recent_mask, "target_bin"].astype(np.int8).values
    w_recent_full = make_main_weights(
        train_df.loc[recent_mask, "train_target_raw"].values,
        cfg.main_red_weight, cfg.main_yellow_weight, cfg.main_green_weight
    )

    model_recent, best_iter_recent, ap_recent, used_params_recent = fit_catboost_with_holdout(
        train_df.loc[recent_train_mask, feature_cols],
        train_df.loc[recent_train_mask, "target_bin"].astype(np.int8).values,
        make_main_weights(
            train_df.loc[recent_train_mask, "train_target_raw"].values,
            cfg.main_red_weight, cfg.main_yellow_weight, cfg.main_green_weight
        ),
        train_df.loc[recent_val_mask, feature_cols],
        train_df.loc[recent_val_mask, "target_bin"].astype(np.int8).values,
        make_main_weights(
            train_df.loc[recent_val_mask, "train_target_raw"].values,
            cfg.main_red_weight, cfg.main_yellow_weight, cfg.main_green_weight
        ),
        cat_cols, recent_params, logger,
    )

    # SUSP
    y_susp = (raw_target != -1).astype(np.int8)
    w_susp = make_susp_weights(raw_target, cfg.susp_pos_weight, cfg.susp_neg_weight)
    model_susp, best_iter_susp, ap_susp_task, used_params_susp = fit_catboost_with_holdout(
        X_all.loc[~val_mask], y_susp[~val_mask], w_susp[~val_mask],
        X_all.loc[val_mask], y_susp[val_mask], w_susp[val_mask],
        cat_cols, susp_params, logger,
    )

    # RG
    labeled_mask = train_df["train_target_raw"].values != -1
    labeled_train_mask = labeled_mask & (~val_mask)
    labeled_val_mask = labeled_mask & val_mask

    y_rg = train_df.loc[labeled_mask, "target_bin"].astype(np.int8).values
    w_rg_full = make_rg_weights(train_df.loc[labeled_mask, "train_target_raw"].values, cfg.rg_red_weight, cfg.rg_yellow_weight)

    model_rg, best_iter_rg, ap_rg_task, used_params_rg = fit_catboost_with_holdout(
        train_df.loc[labeled_train_mask, feature_cols],
        train_df.loc[labeled_train_mask, "target_bin"].astype(np.int8).values,
        make_rg_weights(train_df.loc[labeled_train_mask, "train_target_raw"].values, cfg.rg_red_weight, cfg.rg_yellow_weight),
        train_df.loc[labeled_val_mask, feature_cols],
        train_df.loc[labeled_val_mask, "target_bin"].astype(np.int8).values,
        make_rg_weights(train_df.loc[labeled_val_mask, "train_target_raw"].values, cfg.rg_red_weight, cfg.rg_yellow_weight),
        cat_cols, rg_params, logger,
    )

    # Global validation predictions aligned to full val
    val_pool = Pool(train_df.loc[val_mask, feature_cols], y_val, cat_features=cat_cols)
    pred_main_val = model_main.predict(val_pool, prediction_type="RawFormulaVal")

    recent_pred_local = model_recent.predict(
        Pool(train_df.loc[recent_val_mask, feature_cols], train_df.loc[recent_val_mask, "target_bin"].astype(np.int8).values, cat_features=cat_cols),
        prediction_type="RawFormulaVal",
    )
    pred_recent_val = align_series_to_index(
        recent_pred_local,
        train_df.index[recent_val_mask].values,
        train_df.index[val_mask].values,
        fill_value=float(np.mean(recent_pred_local)) if len(recent_pred_local) else 0.0,
    )

    pred_susp_val = model_susp.predict(val_pool, prediction_type="RawFormulaVal")

    rg_pred_local = model_rg.predict(
        Pool(train_df.loc[labeled_val_mask, feature_cols], train_df.loc[labeled_val_mask, "target_bin"].astype(np.int8).values, cat_features=cat_cols),
        prediction_type="RawFormulaVal",
    )
    pred_rg_val = align_series_to_index(
        rg_pred_local,
        train_df.index[labeled_val_mask].values,
        train_df.index[val_mask].values,
        fill_value=float(np.mean(rg_pred_local)) if len(rg_pred_local) else 0.0,
    )

    pred_prod_val = _logit(_sigmoid(pred_susp_val) * _sigmoid(pred_rg_val))

    # blend search
    if cfg.blend_search_kind in {"3way", "both"}:
        best3, ap3 = search_blend_3way(y_val, pred_main_val, pred_recent_val, pred_prod_val, step=cfg.blend_step)
        best3, ap3 = refine_blend_search(y_val, pred_main_val, pred_recent_val, pred_prod_val, pred_susp_val, best3, fine_step=cfg.blend_fine_step)
    else:
        best3, ap3 = None, -1.0

    if cfg.blend_search_kind in {"4way", "both"}:
        best4, ap4 = search_blend_4way(y_val, pred_main_val, pred_recent_val, pred_prod_val, pred_susp_val, step=cfg.blend_step)
        best4, ap4 = refine_blend_search(y_val, pred_main_val, pred_recent_val, pred_prod_val, pred_susp_val, best4, fine_step=cfg.blend_fine_step)
    else:
        best4, ap4 = None, -1.0

    if ap4 > ap3:
        blend_cfg = best4
        best_blend_ap = ap4
    else:
        blend_cfg = best3
        best_blend_ap = ap3

    pred_blend_val = apply_blend_cfg(blend_cfg, pred_main_val, pred_recent_val, pred_prod_val, pred_susp_val)

    return {
        "val_mask": val_mask,
        "recent_mask": recent_mask,
        "labeled_mask": labeled_mask,
        "X_all": X_all,
        "y_main": y_main,
        "w_main": w_main,
        "y_recent_full": y_recent_full,
        "w_recent_full": w_recent_full,
        "y_susp": y_susp,
        "w_susp": w_susp,
        "y_rg": y_rg,
        "w_rg_full": w_rg_full,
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
        "metrics": {
            "ap_main": float(safe_ap(y_val, pred_main_val)),
            "ap_recent": float(safe_ap(y_val, pred_recent_val)),
            "ap_susp": float(safe_ap(y_val, pred_susp_val)),
            "ap_rg": float(safe_ap(y_val, pred_rg_val)),
            "ap_prod": float(safe_ap(y_val, pred_prod_val)),
            "ap_blend": float(best_blend_ap),
        },
        "preds_val": {
            "main": pred_main_val,
            "recent": pred_recent_val,
            "susp": pred_susp_val,
            "rg": pred_rg_val,
            "prod": pred_prod_val,
            "blend": pred_blend_val,
        },
        "blend_cfg": blend_cfg,
        "weekly_main": val_weekly_report(train_df.loc[val_mask], y_val, pred_main_val),
        "weekly_blend": val_weekly_report(train_df.loc[val_mask], y_val, pred_blend_val),
    }


def refit_final_models(
    train_df: pd.DataFrame,
    pretest_df: pd.DataFrame,
    feature_cols: List[str],
    cat_cols: List[str],
    cfg: TrainCFG,
    holdout_res: dict,
    logger: logging.Logger,
) -> Tuple[Dict[str, CatBoostClassifier], Dict[str, object]]:
    pseudo_df, pseudo_stats = select_pretest_pseudo(
        pretest_df=pretest_df,
        feature_cols=feature_cols,
        cat_cols=cat_cols,
        model_main=holdout_res["models"]["main"],
        model_recent=holdout_res["models"]["recent"],
        model_susp=holdout_res["models"]["susp"],
        model_rg=holdout_res["models"]["rg"],
        blend_cfg=holdout_res["blend_cfg"],
        cfg=cfg,
        logger=logger,
        batch_size=200_000,
    )

    if not cfg.retrain_on_full:
        return holdout_res["models"], {"pseudo_stats": pseudo_stats}

    X_main_full = train_df[feature_cols].copy()
    y_main_full = train_df["target_bin"].astype(np.int8).values.copy()
    w_main_full = make_main_weights(train_df["train_target_raw"].values, cfg.main_red_weight, cfg.main_yellow_weight, cfg.main_green_weight)

    X_recent_full = train_df.loc[holdout_res["recent_mask"], feature_cols].copy()
    y_recent_full = train_df.loc[holdout_res["recent_mask"], "target_bin"].astype(np.int8).values.copy()
    w_recent_full = make_main_weights(
        train_df.loc[holdout_res["recent_mask"], "train_target_raw"].values,
        cfg.main_red_weight, cfg.main_yellow_weight, cfg.main_green_weight
    )

    if len(pseudo_df) > 0:
        X_main_full = pd.concat([X_main_full, pseudo_df[feature_cols]], axis=0, ignore_index=True)
        y_main_full = np.concatenate([y_main_full, pseudo_df["pseudo_label"].astype(np.int8).values])
        w_main_full = np.concatenate([w_main_full, pseudo_df["pseudo_weight"].astype(np.float32).values])

        X_recent_full = pd.concat([X_recent_full, pseudo_df[feature_cols]], axis=0, ignore_index=True)
        y_recent_full = np.concatenate([y_recent_full, pseudo_df["pseudo_label"].astype(np.int8).values])
        w_recent_full = np.concatenate([w_recent_full, pseudo_df["pseudo_weight"].astype(np.float32).values])

    final_models = {
        "main": refit_full_catboost(X_main_full, y_main_full, w_main_full, cat_cols, holdout_res["used_params"]["main"], holdout_res["best_iters"]["main"], logger),
        "recent": refit_full_catboost(X_recent_full, y_recent_full, w_recent_full, cat_cols, holdout_res["used_params"]["recent"], holdout_res["best_iters"]["recent"], logger),
        "susp": refit_full_catboost(
            train_df[feature_cols],
            holdout_res["y_susp"],
            holdout_res["w_susp"],
            cat_cols,
            holdout_res["used_params"]["susp"],
            holdout_res["best_iters"]["susp"],
            logger,
        ),
        "rg": refit_full_catboost(
            train_df.loc[holdout_res["labeled_mask"], feature_cols],
            holdout_res["y_rg"],
            holdout_res["w_rg_full"],
            cat_cols,
            holdout_res["used_params"]["rg"],
            holdout_res["best_iters"]["rg"],
            logger,
        ),
    }
    return final_models, {"pseudo_stats": pseudo_stats}


# =============================================================================
# Final train mode
# =============================================================================

def run_train(cfg: TrainCFG) -> None:
    ensure_dirs(cfg)
    logger = setup_logger(cfg.out_dir, "guardian_main1_pseudo_train")
    logger.info("start train")
    logger.info(json.dumps(asdict(cfg), ensure_ascii=False, indent=2, default=json_default))

    features = load_feature_table(cfg, logger)
    train_df, pretest_df, test_df, feature_cols, cat_cols, num_cols = to_pandas_tables(features, cfg, logger, include_test=True)

    save_json(cfg.out_dir / "run_info_init.json", {
        "cfg": asdict(cfg),
        "n_train": len(train_df),
        "n_pretest": len(pretest_df),
        "n_test": len(test_df),
        "n_features": len(feature_cols),
        "n_cat": len(cat_cols),
        "n_num": len(num_cols),
    })

    holdout_res = fit_four_models_holdout(train_df, feature_cols, cat_cols, cfg, logger)

    logger.info(f"MAIN   val PR-AUC = {holdout_res['metrics']['ap_main']:.6f}")
    logger.info(f"RECENT val PR-AUC = {holdout_res['metrics']['ap_recent']:.6f}")
    logger.info(f"SUSP   val PR-AUC = {holdout_res['metrics']['ap_susp']:.6f}")
    logger.info(f"RG     val PR-AUC = {holdout_res['metrics']['ap_rg']:.6f}")
    logger.info(f"PROD   val PR-AUC = {holdout_res['metrics']['ap_prod']:.6f}")
    logger.info(f"BLEND  val PR-AUC = {holdout_res['metrics']['ap_blend']:.6f}")
    logger.info(f"Best blend cfg = {holdout_res['blend_cfg']}")

    final_models, extra = refit_final_models(train_df, pretest_df, feature_cols, cat_cols, cfg, holdout_res, logger)
    pseudo_stats = extra["pseudo_stats"]
    save_json(cfg.out_dir / "pseudo_stats.json", pseudo_stats)

    # save models
    final_models["main"].save_model(str(cfg.out_dir / "models" / "main.cbm"))
    final_models["recent"].save_model(str(cfg.out_dir / "models" / "recent.cbm"))
    final_models["susp"].save_model(str(cfg.out_dir / "models" / "suspicious.cbm"))
    final_models["rg"].save_model(str(cfg.out_dir / "models" / "red_vs_yellow.cbm"))

    # inference
    X_test = test_df[feature_cols]
    test_pool = Pool(X_test, cat_features=cat_cols)

    test_pred_main = final_models["main"].predict(test_pool, prediction_type="RawFormulaVal")
    test_pred_recent = final_models["recent"].predict(test_pool, prediction_type="RawFormulaVal")
    test_pred_susp = final_models["susp"].predict(test_pool, prediction_type="RawFormulaVal")
    test_pred_rg = final_models["rg"].predict(test_pool, prediction_type="RawFormulaVal")
    test_pred_prod = _logit(_sigmoid(test_pred_susp) * _sigmoid(test_pred_rg))
    test_pred_blend = apply_blend_cfg(holdout_res["blend_cfg"], test_pred_main, test_pred_recent, test_pred_prod, test_pred_susp)

    pred_df = pd.DataFrame({"event_id": test_df["event_id"].values, "predict": test_pred_blend})
    sample_submit = pd.read_csv(cfg.data_dir / "sample_submit.csv")
    submission = sample_submit[["event_id"]].merge(pred_df, on="event_id", how="left")
    missing = int(submission["predict"].isna().sum())
    if missing != 0:
        raise RuntimeError(f"Missing predictions for {missing} test rows")

    submission_path = cfg.out_dir / cfg.submission_name
    submission.to_csv(submission_path, index=False)
    logger.info(f"saved submission -> {submission_path}")

    run_info = {
        "cfg": asdict(cfg),
        "n_train": int(len(train_df)),
        "n_pretest": int(len(pretest_df)),
        "n_test": int(len(test_df)),
        "n_features": int(len(feature_cols)),
        "n_cat": int(len(cat_cols)),
        "n_num": int(len(num_cols)),
        "metrics": holdout_res["metrics"],
        "blend_cfg": holdout_res["blend_cfg"],
        "weekly_main": holdout_res["weekly_main"],
        "weekly_blend": holdout_res["weekly_blend"],
        "pseudo_stats": pseudo_stats,
        "models": {
            "main": str(cfg.out_dir / "models" / "main.cbm"),
            "recent": str(cfg.out_dir / "models" / "recent.cbm"),
            "suspicious": str(cfg.out_dir / "models" / "suspicious.cbm"),
            "red_vs_yellow": str(cfg.out_dir / "models" / "red_vs_yellow.cbm"),
        },
        "submission": str(submission_path),
    }
    save_json(cfg.out_dir / "run_info.json", run_info)
    logger.info("done")


# =============================================================================
# Hyperparameter tuning
# =============================================================================

def sample_train_for_trials(train_df: pd.DataFrame, frac: float, seed: int) -> pd.DataFrame:
    if frac >= 0.999:
        return train_df.copy()

    rng = np.random.default_rng(seed)
    val_mask = train_df["event_ts"] >= train_df["event_ts"].quantile(0.83)
    # keep all validation rows, subsample only train part
    pre_val = train_df.loc[~val_mask].copy()
    val = train_df.loc[val_mask].copy()
    take = max(100_000, int(len(pre_val) * frac))
    idx = rng.choice(len(pre_val), size=min(take, len(pre_val)), replace=False)
    pre_val = pre_val.iloc[np.sort(idx)].copy()
    out = pd.concat([pre_val, val], axis=0, ignore_index=True).sort_values("event_ts").reset_index(drop=True)
    return out


def cap_recent_pretest(pretest_df: pd.DataFrame, max_rows: int) -> pd.DataFrame:
    if max_rows <= 0 or len(pretest_df) <= max_rows:
        return pretest_df.copy()
    return pretest_df.iloc[-max_rows:].copy().reset_index(drop=True)


def trial_to_train_cfg(common: TuneCFG, trial: dict) -> TrainCFG:
    return TrainCFG(
        data_dir=common.data_dir,
        cache_dir=common.cache_dir,
        out_dir=common.out_dir,
        seed=common.seed,
        use_gpu=common.use_gpu,
        devices=common.devices,
        neg_sample_mod_recent=common.neg_sample_mod_recent,
        neg_sample_mod_old=common.neg_sample_mod_old,
        neg_sample_border=common.neg_sample_border,
        val_start=common.val_start,
        recent_border=common.recent_border,
        force_rebuild_features=False,
        force_rebuild_priors=False,
        add_priors=common.add_priors,
        save_part_features=True,
        keep_temp=True,
        pretest_tail_days=common.pretest_tail_days,
        retrain_on_full=False,
        submission_name="unused.csv",
        iterations=trial["iterations"],
        learning_rate=trial["learning_rate"],
        depth=trial["depth"],
        l2_leaf_reg=trial["l2_leaf_reg"],
        random_strength=trial["random_strength"],
        border_count=trial["border_count"],
        od_wait=trial["od_wait"],
        subsample=trial["subsample"],
        main_red_weight=trial["main_red_weight"],
        main_yellow_weight=trial["main_yellow_weight"],
        main_green_weight=trial["main_green_weight"],
        susp_pos_weight=trial["susp_pos_weight"],
        susp_neg_weight=trial["susp_neg_weight"],
        rg_red_weight=trial["rg_red_weight"],
        rg_yellow_weight=1.0,
        use_pretest_pseudo=True,
        pseudo_recent_days=trial["pseudo_recent_days"],
        pseudo_pos_quantile=trial["pseudo_pos_quantile"],
        pseudo_neg_quantile=trial["pseudo_neg_quantile"],
        pseudo_susp_pos_quantile=trial["pseudo_susp_pos_quantile"],
        pseudo_susp_neg_quantile=trial["pseudo_susp_neg_quantile"],
        pseudo_rg_pos_quantile=trial["pseudo_rg_pos_quantile"],
        pseudo_pos_min_prob=trial["pseudo_pos_min_prob"],
        pseudo_neg_max_prob=trial["pseudo_neg_max_prob"],
        pseudo_susp_pos_min_prob=trial["pseudo_susp_pos_min_prob"],
        pseudo_susp_neg_max_prob=trial["pseudo_susp_neg_max_prob"],
        pseudo_rg_pos_min_prob=trial["pseudo_rg_pos_min_prob"],
        pseudo_pos_weight=trial["pseudo_pos_weight"],
        pseudo_neg_weight=trial["pseudo_neg_weight"],
        pseudo_max_pos=trial["pseudo_max_pos"],
        pseudo_max_neg=trial["pseudo_max_neg"],
        pseudo_anomaly_min=trial["pseudo_anomaly_min"],
        pseudo_calm_min=trial["pseudo_calm_min"],
        pseudo_amt_ratio_anom_thr=trial["pseudo_amt_ratio_anom_thr"],
        pseudo_amt_ratio_calm_max=trial["pseudo_amt_ratio_calm_max"],
        blend_search_kind=trial["blend_search_kind"],
        blend_step=0.05,
        blend_fine_step=0.01,
    )


def sample_trial(rng: random.Random) -> dict:
    return {
        "iterations": rng.choice([3000, 4000, 5000, 6500]),
        "learning_rate": rng.choice([0.03, 0.04, 0.05, 0.06]),
        "depth": rng.choice([7, 8, 9, 10]),
        "l2_leaf_reg": rng.choice([4.0, 6.0, 8.0, 10.0, 12.0]),
        "random_strength": rng.choice([0.0, 0.25, 0.5, 0.75, 1.0]),
        "border_count": rng.choice([64, 128, 254]),
        "od_wait": rng.choice([200, 300, 450, 600]),
        "subsample": rng.choice([0.7, 0.8, 0.9]),
        "main_red_weight": rng.choice([8.0, 10.0, 12.0]),
        "main_yellow_weight": rng.choice([2.0, 2.5, 3.0]),
        "main_green_weight": rng.choice([1.0]),
        "susp_pos_weight": rng.choice([5.0, 6.0, 7.0, 8.0]),
        "susp_neg_weight": rng.choice([1.0, 1.2, 1.5]),
        "rg_red_weight": rng.choice([2.0, 2.2, 2.5, 3.0]),
        "pseudo_recent_days": rng.choice([14, 21, 28]),
        "pseudo_pos_quantile": rng.choice([0.998, 0.999, 0.9995]),
        "pseudo_neg_quantile": rng.choice([0.01, 0.02, 0.03]),
        "pseudo_susp_pos_quantile": rng.choice([0.99, 0.992, 0.995]),
        "pseudo_susp_neg_quantile": rng.choice([0.03, 0.05, 0.08]),
        "pseudo_rg_pos_quantile": rng.choice([0.60, 0.70, 0.80]),
        "pseudo_pos_min_prob": rng.choice([0.94, 0.97, 0.985]),
        "pseudo_neg_max_prob": rng.choice([0.01, 0.015, 0.02]),
        "pseudo_susp_pos_min_prob": rng.choice([0.78, 0.85, 0.90]),
        "pseudo_susp_neg_max_prob": rng.choice([0.07, 0.10, 0.12]),
        "pseudo_rg_pos_min_prob": rng.choice([0.55, 0.60, 0.65]),
        "pseudo_pos_weight": rng.choice([0.08, 0.12, 0.18]),
        "pseudo_neg_weight": rng.choice([0.03, 0.05, 0.06]),
        "pseudo_max_pos": rng.choice([1200, 2000, 3000]),
        "pseudo_max_neg": rng.choice([50_000, 80_000, 120_000]),
        "pseudo_anomaly_min": rng.choice([1, 2, 3]),
        "pseudo_calm_min": rng.choice([3, 4]),
        "pseudo_amt_ratio_anom_thr": rng.choice([2.5, 3.0, 4.0]),
        "pseudo_amt_ratio_calm_max": rng.choice([1.2, 1.5, 2.0]),
        "blend_search_kind": rng.choice(["3way", "4way", "both"]),
    }


def mutate_trial(base: dict, rng: random.Random) -> dict:
    new = deepcopy(base)
    keys = list(new.keys())
    mutate_n = rng.randint(4, 9)
    choices = [sample_trial(rng) for _ in range(mutate_n)]
    latest = choices[-1]
    mutate_keys = rng.sample(keys, k=mutate_n)
    for k in mutate_keys:
        new[k] = latest[k]
    return new


def evaluate_trial_stage1(
    train_df: pd.DataFrame,
    feature_cols: List[str],
    cat_cols: List[str],
    cfg: TrainCFG,
    logger: logging.Logger,
    trial_id: str,
) -> dict:
    res = fit_four_models_holdout(train_df, feature_cols, cat_cols, cfg, logger, seed_shift=abs(hash(trial_id)) % 1000)
    out = {
        "trial_id": trial_id,
        "stage": "stage1",
        "trial_cfg": asdict(cfg),
        "metrics": res["metrics"],
        "blend_cfg": res["blend_cfg"],
        "weekly_blend": res["weekly_blend"],
    }
    return out


def evaluate_trial_stage2(
    train_df: pd.DataFrame,
    pretest_df: pd.DataFrame,
    feature_cols: List[str],
    cat_cols: List[str],
    cfg: TrainCFG,
    logger: logging.Logger,
    trial_id: str,
) -> dict:
    res = fit_four_models_holdout(train_df, feature_cols, cat_cols, cfg, logger, seed_shift=abs(hash(trial_id)) % 1000)
    pseudo_df, pseudo_stats = select_pretest_pseudo(
        pretest_df=pretest_df,
        feature_cols=feature_cols,
        cat_cols=cat_cols,
        model_main=res["models"]["main"],
        model_recent=res["models"]["recent"],
        model_susp=res["models"]["susp"],
        model_rg=res["models"]["rg"],
        blend_cfg=res["blend_cfg"],
        cfg=cfg,
        logger=logger,
        batch_size=200_000,
    )

    # refit only train-part + pseudo, evaluate on same holdout
    val_mask = train_df["event_ts"] >= pd.Timestamp(cfg.val_start)
    fit_df = train_df.loc[~val_mask].copy().reset_index(drop=True)
    val_df = train_df.loc[val_mask].copy().reset_index(drop=True)

    # MAIN
    X_main_fit = fit_df[feature_cols].copy()
    y_main_fit = fit_df["target_bin"].astype(np.int8).values.copy()
    w_main_fit = make_main_weights(fit_df["train_target_raw"].values, cfg.main_red_weight, cfg.main_yellow_weight, cfg.main_green_weight)

    recent_border = pd.Timestamp(cfg.recent_border)
    recent_fit_mask = (fit_df["event_ts"] >= recent_border) | (fit_df["train_target_raw"] != -1)
    X_recent_fit = fit_df.loc[recent_fit_mask, feature_cols].copy()
    y_recent_fit = fit_df.loc[recent_fit_mask, "target_bin"].astype(np.int8).values.copy()
    w_recent_fit = make_main_weights(
        fit_df.loc[recent_fit_mask, "train_target_raw"].values,
        cfg.main_red_weight, cfg.main_yellow_weight, cfg.main_green_weight
    )

    if len(pseudo_df) > 0:
        X_main_fit = pd.concat([X_main_fit, pseudo_df[feature_cols]], axis=0, ignore_index=True)
        y_main_fit = np.concatenate([y_main_fit, pseudo_df["pseudo_label"].astype(np.int8).values])
        w_main_fit = np.concatenate([w_main_fit, pseudo_df["pseudo_weight"].astype(np.float32).values])

        X_recent_fit = pd.concat([X_recent_fit, pseudo_df[feature_cols]], axis=0, ignore_index=True)
        y_recent_fit = np.concatenate([y_recent_fit, pseudo_df["pseudo_label"].astype(np.int8).values])
        w_recent_fit = np.concatenate([w_recent_fit, pseudo_df["pseudo_weight"].astype(np.float32).values])

    model_main_refit = refit_full_catboost(X_main_fit, y_main_fit, w_main_fit, cat_cols, res["used_params"]["main"], res["best_iters"]["main"], logger)
    model_recent_refit = refit_full_catboost(X_recent_fit, y_recent_fit, w_recent_fit, cat_cols, res["used_params"]["recent"], res["best_iters"]["recent"], logger)

    y_susp_fit = (fit_df["train_target_raw"].values != -1).astype(np.int8)
    w_susp_fit = make_susp_weights(fit_df["train_target_raw"].values, cfg.susp_pos_weight, cfg.susp_neg_weight)
    model_susp_refit = refit_full_catboost(fit_df[feature_cols], y_susp_fit, w_susp_fit, cat_cols, res["used_params"]["susp"], res["best_iters"]["susp"], logger)

    labeled_fit_mask = fit_df["train_target_raw"].values != -1
    y_rg_fit = fit_df.loc[labeled_fit_mask, "target_bin"].astype(np.int8).values
    w_rg_fit = make_rg_weights(fit_df.loc[labeled_fit_mask, "train_target_raw"].values, cfg.rg_red_weight, cfg.rg_yellow_weight)
    model_rg_refit = refit_full_catboost(fit_df.loc[labeled_fit_mask, feature_cols], y_rg_fit, w_rg_fit, cat_cols, res["used_params"]["rg"], res["best_iters"]["rg"], logger)

    y_val = val_df["target_bin"].astype(np.int8).values
    val_pool = Pool(val_df[feature_cols], y_val, cat_features=cat_cols)

    pred_main_val = model_main_refit.predict(val_pool, prediction_type="RawFormulaVal")
    pred_recent_val = model_recent_refit.predict(val_pool, prediction_type="RawFormulaVal")
    pred_susp_val = model_susp_refit.predict(val_pool, prediction_type="RawFormulaVal")

    labeled_val_mask = val_df["train_target_raw"].values != -1
    rg_pred_local = model_rg_refit.predict(
        Pool(val_df.loc[labeled_val_mask, feature_cols], val_df.loc[labeled_val_mask, "target_bin"].astype(np.int8).values, cat_features=cat_cols),
        prediction_type="RawFormulaVal",
    )
    pred_rg_val = align_series_to_index(
        rg_pred_local,
        val_df.index[labeled_val_mask].values,
        val_df.index.values,
        fill_value=float(np.mean(rg_pred_local)) if len(rg_pred_local) else 0.0,
    )
    pred_prod_val = _logit(_sigmoid(pred_susp_val) * _sigmoid(pred_rg_val))

    best3, ap3 = search_blend_3way(y_val, pred_main_val, pred_recent_val, pred_prod_val, step=cfg.blend_step)
    best3, ap3 = refine_blend_search(y_val, pred_main_val, pred_recent_val, pred_prod_val, pred_susp_val, best3, fine_step=cfg.blend_fine_step)
    best4, ap4 = search_blend_4way(y_val, pred_main_val, pred_recent_val, pred_prod_val, pred_susp_val, step=cfg.blend_step)
    best4, ap4 = refine_blend_search(y_val, pred_main_val, pred_recent_val, pred_prod_val, pred_susp_val, best4, fine_step=cfg.blend_fine_step)

    if ap4 > ap3:
        best_cfg = best4
        best_ap = ap4
        pred_blend_val = apply_blend_cfg(best4, pred_main_val, pred_recent_val, pred_prod_val, pred_susp_val)
    else:
        best_cfg = best3
        best_ap = ap3
        pred_blend_val = apply_blend_cfg(best3, pred_main_val, pred_recent_val, pred_prod_val, pred_susp_val)

    out = {
        "trial_id": trial_id,
        "stage": "stage2",
        "trial_cfg": asdict(cfg),
        "metrics_holdout": res["metrics"],
        "metrics_refit": {
            "ap_main": float(safe_ap(y_val, pred_main_val)),
            "ap_recent": float(safe_ap(y_val, pred_recent_val)),
            "ap_susp": float(safe_ap(y_val, pred_susp_val)),
            "ap_rg": float(safe_ap(y_val, pred_rg_val)),
            "ap_prod": float(safe_ap(y_val, pred_prod_val)),
            "ap_blend": float(best_ap),
        },
        "blend_cfg_refit": best_cfg,
        "pseudo_stats": pseudo_stats,
        "weekly_blend_refit": val_weekly_report(val_df, y_val, pred_blend_val),
    }
    return out


def run_tune(cfg: TuneCFG) -> None:
    ensure_dirs(cfg)
    logger = setup_logger(cfg.out_dir, "guardian_main1_pseudo_tune")
    logger.info("start hparam search")
    logger.info(json.dumps(asdict(cfg), ensure_ascii=False, indent=2, default=json_default))

    features = load_feature_table(cfg, logger)
    train_df, pretest_df, _, feature_cols, cat_cols, num_cols = to_pandas_tables(features, cfg, logger, include_test=False)

    # cap for tuning speed
    if cfg.trial_train_frac < 0.999:
        train_df = sample_train_for_trials(train_df, frac=cfg.trial_train_frac, seed=cfg.seed)
        logger.info(f"train rows after tuning subsample: {len(train_df):,}")
    pretest_df = cap_recent_pretest(pretest_df, cfg.max_recent_pretest_rows)
    logger.info(f"pretest rows for tuning: {len(pretest_df):,}")

    save_json(cfg.out_dir / "search_init.json", {
        "cfg": asdict(cfg),
        "n_train": len(train_df),
        "n_pretest": len(pretest_df),
        "n_features": len(feature_cols),
        "n_cat": len(cat_cols),
        "n_num": len(num_cols),
    })

    rng = random.Random(cfg.seed)
    stage1_results: List[dict] = []

    for i in range(cfg.stage1_trials):
        trial = sample_trial(rng)
        train_cfg = trial_to_train_cfg(cfg, trial)
        logger.info(f"[stage1] trial {i+1}/{cfg.stage1_trials}")
        try:
            res = evaluate_trial_stage1(train_df, feature_cols, cat_cols, train_cfg, logger, f"s1_{i:03d}")
            stage1_results.append(res)
            save_json(cfg.out_dir / "stage1" / f"trial_{i:03d}.json", res)
        except Exception as e:
            err = {"trial_id": f"s1_{i:03d}", "stage": "stage1", "error": str(e), "trial_cfg": asdict(train_cfg)}
            stage1_results.append(err)
            save_json(cfg.out_dir / "stage1" / f"trial_{i:03d}_error.json", err)

    stage1_ok = [x for x in stage1_results if "metrics" in x]
    stage1_ok = sorted(stage1_ok, key=lambda x: x["metrics"]["ap_blend"], reverse=True)
    save_json(cfg.out_dir / "stage1_summary.json", {"results": stage1_ok})

    seeds = stage1_ok[: cfg.topk_stage1]
    stage2_candidates: List[dict] = []
    for x in seeds:
        stage2_candidates.append(x["trial_cfg"])
    while len(stage2_candidates) < cfg.stage2_trials and seeds:
        base_cfg = random.choice(seeds)["trial_cfg"]
        # stage1 stored full TrainCFG dict; recover only sampled trial keys
        base_trial = {
            "iterations": base_cfg["iterations"],
            "learning_rate": base_cfg["learning_rate"],
            "depth": base_cfg["depth"],
            "l2_leaf_reg": base_cfg["l2_leaf_reg"],
            "random_strength": base_cfg["random_strength"],
            "border_count": base_cfg["border_count"],
            "od_wait": base_cfg["od_wait"],
            "subsample": base_cfg["subsample"],
            "main_red_weight": base_cfg["main_red_weight"],
            "main_yellow_weight": base_cfg["main_yellow_weight"],
            "main_green_weight": base_cfg["main_green_weight"],
            "susp_pos_weight": base_cfg["susp_pos_weight"],
            "susp_neg_weight": base_cfg["susp_neg_weight"],
            "rg_red_weight": base_cfg["rg_red_weight"],
            "pseudo_recent_days": base_cfg["pseudo_recent_days"],
            "pseudo_pos_quantile": base_cfg["pseudo_pos_quantile"],
            "pseudo_neg_quantile": base_cfg["pseudo_neg_quantile"],
            "pseudo_susp_pos_quantile": base_cfg["pseudo_susp_pos_quantile"],
            "pseudo_susp_neg_quantile": base_cfg["pseudo_susp_neg_quantile"],
            "pseudo_rg_pos_quantile": base_cfg["pseudo_rg_pos_quantile"],
            "pseudo_pos_min_prob": base_cfg["pseudo_pos_min_prob"],
            "pseudo_neg_max_prob": base_cfg["pseudo_neg_max_prob"],
            "pseudo_susp_pos_min_prob": base_cfg["pseudo_susp_pos_min_prob"],
            "pseudo_susp_neg_max_prob": base_cfg["pseudo_susp_neg_max_prob"],
            "pseudo_rg_pos_min_prob": base_cfg["pseudo_rg_pos_min_prob"],
            "pseudo_pos_weight": base_cfg["pseudo_pos_weight"],
            "pseudo_neg_weight": base_cfg["pseudo_neg_weight"],
            "pseudo_max_pos": base_cfg["pseudo_max_pos"],
            "pseudo_max_neg": base_cfg["pseudo_max_neg"],
            "pseudo_anomaly_min": base_cfg["pseudo_anomaly_min"],
            "pseudo_calm_min": base_cfg["pseudo_calm_min"],
            "pseudo_amt_ratio_anom_thr": base_cfg["pseudo_amt_ratio_anom_thr"],
            "pseudo_amt_ratio_calm_max": base_cfg["pseudo_amt_ratio_calm_max"],
            "blend_search_kind": base_cfg["blend_search_kind"],
        }
        stage2_candidates.append(trial_to_train_cfg(cfg, mutate_trial(base_trial, rng)))

    # ensure actual TrainCFG instances
    stage2_cfgs: List[TrainCFG] = []
    for obj in stage2_candidates[: cfg.stage2_trials]:
        if isinstance(obj, TrainCFG):
            stage2_cfgs.append(obj)
        else:
            # obj is full config dict from stage1
            t = {
                "iterations": obj["iterations"],
                "learning_rate": obj["learning_rate"],
                "depth": obj["depth"],
                "l2_leaf_reg": obj["l2_leaf_reg"],
                "random_strength": obj["random_strength"],
                "border_count": obj["border_count"],
                "od_wait": obj["od_wait"],
                "subsample": obj["subsample"],
                "main_red_weight": obj["main_red_weight"],
                "main_yellow_weight": obj["main_yellow_weight"],
                "main_green_weight": obj["main_green_weight"],
                "susp_pos_weight": obj["susp_pos_weight"],
                "susp_neg_weight": obj["susp_neg_weight"],
                "rg_red_weight": obj["rg_red_weight"],
                "pseudo_recent_days": obj["pseudo_recent_days"],
                "pseudo_pos_quantile": obj["pseudo_pos_quantile"],
                "pseudo_neg_quantile": obj["pseudo_neg_quantile"],
                "pseudo_susp_pos_quantile": obj["pseudo_susp_pos_quantile"],
                "pseudo_susp_neg_quantile": obj["pseudo_susp_neg_quantile"],
                "pseudo_rg_pos_quantile": obj["pseudo_rg_pos_quantile"],
                "pseudo_pos_min_prob": obj["pseudo_pos_min_prob"],
                "pseudo_neg_max_prob": obj["pseudo_neg_max_prob"],
                "pseudo_susp_pos_min_prob": obj["pseudo_susp_pos_min_prob"],
                "pseudo_susp_neg_max_prob": obj["pseudo_susp_neg_max_prob"],
                "pseudo_rg_pos_min_prob": obj["pseudo_rg_pos_min_prob"],
                "pseudo_pos_weight": obj["pseudo_pos_weight"],
                "pseudo_neg_weight": obj["pseudo_neg_weight"],
                "pseudo_max_pos": obj["pseudo_max_pos"],
                "pseudo_max_neg": obj["pseudo_max_neg"],
                "pseudo_anomaly_min": obj["pseudo_anomaly_min"],
                "pseudo_calm_min": obj["pseudo_calm_min"],
                "pseudo_amt_ratio_anom_thr": obj["pseudo_amt_ratio_anom_thr"],
                "pseudo_amt_ratio_calm_max": obj["pseudo_amt_ratio_calm_max"],
                "blend_search_kind": obj["blend_search_kind"],
            }
            stage2_cfgs.append(trial_to_train_cfg(cfg, t))

    stage2_results: List[dict] = []
    for i, train_cfg in enumerate(stage2_cfgs):
        logger.info(f"[stage2] trial {i+1}/{len(stage2_cfgs)}")
        try:
            res = evaluate_trial_stage2(train_df, pretest_df, feature_cols, cat_cols, train_cfg, logger, f"s2_{i:03d}")
            stage2_results.append(res)
            save_json(cfg.out_dir / "stage2" / f"trial_{i:03d}.json", res)
        except Exception as e:
            err = {"trial_id": f"s2_{i:03d}", "stage": "stage2", "error": str(e), "trial_cfg": asdict(train_cfg)}
            stage2_results.append(err)
            save_json(cfg.out_dir / "stage2" / f"trial_{i:03d}_error.json", err)

    stage2_ok = [x for x in stage2_results if "metrics_refit" in x]
    stage2_ok = sorted(stage2_ok, key=lambda x: x["metrics_refit"]["ap_blend"], reverse=True)

    save_json(cfg.out_dir / "stage2_summary.json", {"results": stage2_ok})
    if stage2_ok:
        save_json(cfg.out_dir / "best_trial.json", stage2_ok[0])

    logger.info("Top stage2 trials:")
    for row in stage2_ok[:5]:
        logger.info(
            f"{row['trial_id']} ap_blend={row['metrics_refit']['ap_blend']:.6f} "
            f"blend={row['blend_cfg_refit']} pseudo={row['pseudo_stats']}"
        )

    logger.info("done")


# =============================================================================
# CLI
# =============================================================================

def add_common_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--data-dir", type=Path, default=Path("guardian_data"))
    p.add_argument("--cache-dir", type=Path, default=Path("cache_main1_pseudo"))
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--use-gpu", action="store_true")
    p.add_argument("--devices", type=str, default="0")
    p.add_argument("--neg-sample-mod-recent", type=int, default=10)
    p.add_argument("--neg-sample-mod-old", type=int, default=30)
    p.add_argument("--neg-sample-border", type=str, default="2025-04-01 00:00:00")
    p.add_argument("--val-start", type=str, default="2025-05-01 00:00:00")
    p.add_argument("--recent-border", type=str, default="2025-02-01 00:00:00")
    p.add_argument("--force-rebuild-features", action="store_true")
    p.add_argument("--force-rebuild-priors", action="store_true")
    p.add_argument("--no-priors", action="store_true")
    p.add_argument("--save-part-features", action="store_true")
    p.add_argument("--keep-temp", action="store_true")
    p.add_argument("--pretest-tail-days", type=int, default=35)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(dest="cmd", required=True)

    tr = sp.add_parser("train")
    add_common_args(tr)
    tr.add_argument("--retrain-on-full", action="store_true")
    tr.add_argument("--submission-name", type=str, default="submission_guardian_MAIN1_PSEUDO_TUNED_v1.csv")
    tr.add_argument("--iterations", type=int, default=5000)
    tr.add_argument("--learning-rate", type=float, default=0.05)
    tr.add_argument("--depth", type=int, default=8)
    tr.add_argument("--l2-leaf-reg", type=float, default=8.0)
    tr.add_argument("--random-strength", type=float, default=0.5)
    tr.add_argument("--border-count", type=int, default=128)
    tr.add_argument("--od-wait", type=int, default=300)
    tr.add_argument("--subsample", type=float, default=0.8)

    tr.add_argument("--main-red-weight", type=float, default=10.0)
    tr.add_argument("--main-yellow-weight", type=float, default=2.5)
    tr.add_argument("--main-green-weight", type=float, default=1.0)
    tr.add_argument("--susp-pos-weight", type=float, default=6.0)
    tr.add_argument("--susp-neg-weight", type=float, default=1.2)
    tr.add_argument("--rg-red-weight", type=float, default=2.2)
    tr.add_argument("--rg-yellow-weight", type=float, default=1.0)

    tr.add_argument("--no-pseudo", action="store_true")
    tr.add_argument("--pseudo-recent-days", type=int, default=21)
    tr.add_argument("--pseudo-pos-quantile", type=float, default=0.999)
    tr.add_argument("--pseudo-neg-quantile", type=float, default=0.02)
    tr.add_argument("--pseudo-susp-pos-quantile", type=float, default=0.992)
    tr.add_argument("--pseudo-susp-neg-quantile", type=float, default=0.05)
    tr.add_argument("--pseudo-rg-pos-quantile", type=float, default=0.70)
    tr.add_argument("--pseudo-pos-min-prob", type=float, default=0.94)
    tr.add_argument("--pseudo-neg-max-prob", type=float, default=0.015)
    tr.add_argument("--pseudo-susp-pos-min-prob", type=float, default=0.78)
    tr.add_argument("--pseudo-susp-neg-max-prob", type=float, default=0.10)
    tr.add_argument("--pseudo-rg-pos-min-prob", type=float, default=0.58)
    tr.add_argument("--pseudo-pos-weight", type=float, default=0.12)
    tr.add_argument("--pseudo-neg-weight", type=float, default=0.05)
    tr.add_argument("--pseudo-max-pos", type=int, default=2000)
    tr.add_argument("--pseudo-max-neg", type=int, default=80000)
    tr.add_argument("--pseudo-anomaly-min", type=int, default=2)
    tr.add_argument("--pseudo-calm-min", type=int, default=4)
    tr.add_argument("--pseudo-amt-ratio-anom-thr", type=float, default=3.0)
    tr.add_argument("--pseudo-amt-ratio-calm-max", type=float, default=1.5)

    tr.add_argument("--blend-search-kind", choices=["3way", "4way", "both"], default="both")
    tr.add_argument("--blend-step", type=float, default=0.05)
    tr.add_argument("--blend-fine-step", type=float, default=0.01)

    tu = sp.add_parser("tune")
    add_common_args(tu)
    tu.add_argument("--stage1-trials", type=int, default=16)
    tu.add_argument("--stage2-trials", type=int, default=8)
    tu.add_argument("--topk-stage1", type=int, default=4)
    tu.add_argument("--trial-train-frac", type=float, default=1.0)
    tu.add_argument("--max-recent-pretest-rows", type=int, default=1_500_000)
    tu.add_argument("--predict-batch-size", type=int, default=200_000)
    tu.add_argument("--save-trial-preds", action="store_true")
    return p


def ns_to_common(ns) -> CommonCFG:
    return CommonCFG(
        data_dir=ns.data_dir,
        cache_dir=ns.cache_dir,
        out_dir=ns.out_dir,
        seed=ns.seed,
        use_gpu=ns.use_gpu,
        devices=ns.devices,
        neg_sample_mod_recent=ns.neg_sample_mod_recent,
        neg_sample_mod_old=ns.neg_sample_mod_old,
        neg_sample_border=ns.neg_sample_border,
        val_start=ns.val_start,
        recent_border=ns.recent_border,
        force_rebuild_features=ns.force_rebuild_features,
        force_rebuild_priors=ns.force_rebuild_priors,
        add_priors=not ns.no_priors,
        save_part_features=ns.save_part_features,
        keep_temp=ns.keep_temp,
        pretest_tail_days=ns.pretest_tail_days,
    )


def ns_to_train(ns) -> TrainCFG:
    c = ns_to_common(ns)
    return TrainCFG(
        **asdict(c),
        retrain_on_full=ns.retrain_on_full,
        submission_name=ns.submission_name,
        iterations=ns.iterations,
        learning_rate=ns.learning_rate,
        depth=ns.depth,
        l2_leaf_reg=ns.l2_leaf_reg,
        random_strength=ns.random_strength,
        border_count=ns.border_count,
        od_wait=ns.od_wait,
        subsample=ns.subsample,
        main_red_weight=ns.main_red_weight,
        main_yellow_weight=ns.main_yellow_weight,
        main_green_weight=ns.main_green_weight,
        susp_pos_weight=ns.susp_pos_weight,
        susp_neg_weight=ns.susp_neg_weight,
        rg_red_weight=ns.rg_red_weight,
        rg_yellow_weight=ns.rg_yellow_weight,
        use_pretest_pseudo=not ns.no_pseudo,
        pseudo_recent_days=ns.pseudo_recent_days,
        pseudo_pos_quantile=ns.pseudo_pos_quantile,
        pseudo_neg_quantile=ns.pseudo_neg_quantile,
        pseudo_susp_pos_quantile=ns.pseudo_susp_pos_quantile,
        pseudo_susp_neg_quantile=ns.pseudo_susp_neg_quantile,
        pseudo_rg_pos_quantile=ns.pseudo_rg_pos_quantile,
        pseudo_pos_min_prob=ns.pseudo_pos_min_prob,
        pseudo_neg_max_prob=ns.pseudo_neg_max_prob,
        pseudo_susp_pos_min_prob=ns.pseudo_susp_pos_min_prob,
        pseudo_susp_neg_max_prob=ns.pseudo_susp_neg_max_prob,
        pseudo_rg_pos_min_prob=ns.pseudo_rg_pos_min_prob,
        pseudo_pos_weight=ns.pseudo_pos_weight,
        pseudo_neg_weight=ns.pseudo_neg_weight,
        pseudo_max_pos=ns.pseudo_max_pos,
        pseudo_max_neg=ns.pseudo_max_neg,
        pseudo_anomaly_min=ns.pseudo_anomaly_min,
        pseudo_calm_min=ns.pseudo_calm_min,
        pseudo_amt_ratio_anom_thr=ns.pseudo_amt_ratio_anom_thr,
        pseudo_amt_ratio_calm_max=ns.pseudo_amt_ratio_calm_max,
        blend_search_kind=ns.blend_search_kind,
        blend_step=ns.blend_step,
        blend_fine_step=ns.blend_fine_step,
    )


def ns_to_tune(ns) -> TuneCFG:
    c = ns_to_common(ns)
    return TuneCFG(
        **asdict(c),
        stage1_trials=ns.stage1_trials,
        stage2_trials=ns.stage2_trials,
        topk_stage1=ns.topk_stage1,
        trial_train_frac=ns.trial_train_frac,
        max_recent_pretest_rows=ns.max_recent_pretest_rows,
        predict_batch_size=ns.predict_batch_size,
        save_trial_preds=ns.save_trial_preds,
    )


def main() -> None:
    parser = build_parser()
    ns = parser.parse_args()

    if ns.cmd == "train":
        cfg = ns_to_train(ns)
        run_train(cfg)
    elif ns.cmd == "tune":
        cfg = ns_to_tune(ns)
        run_tune(cfg)
    else:
        raise ValueError(ns.cmd)


if __name__ == "__main__":
    main()
