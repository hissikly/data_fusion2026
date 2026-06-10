#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Full CatBoost pipeline for Data Fusion Contest 2026 / Task 1 "Страж".

Design goals
------------
- Large-scale, time-aware feature engineering with Polars.
- Uses pretrain as long customer history.
- Uses cautious pseudo-labeling on PRETEST only (not on PRETRAIN).
- Trains 4-model CatBoost ensemble discussed in the chat:
    1) MAIN: red vs rest
    2) RECENT: recent regime + all labeled
    3) SUSPICIOUS: (red+yellow) vs green
    4) RED|SUSP: red vs yellow on labeled only
- Blends in logit space.
- Saves only what matters by default:
    * submission.csv
    * run_info.json
    * pseudo_stats.json
    * 4 final .cbm models
- Temporary feature caches can be removed automatically.

Important competition assumptions reflected here
-----------------------------------------------
- Validation is strictly time-based.
- PRETEST / TEST may contain messy boundary artifacts; we deduplicate event_id with TEST priority.
- No new clients in TEST => customer history is a primary signal.
- We keep training causal (previous-only sorted history). This is the safer default.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import os
import shutil
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import polars as pl
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import average_precision_score


# -----------------------------------------------------------------------------
# Config
# -----------------------------------------------------------------------------

@dataclass
class CFG:
    data_dir: Path = Path("guardian_data")
    cache_dir: Path = Path("cache")
    out_dir: Path = Path("out_guardian_full")
    seed: int = 42
    use_gpu: bool = True
    devices: str = "0"

    # Train sampling for green events
    neg_sample_mod_recent: int = 10
    neg_sample_mod_old: int = 30
    neg_sample_border: str = "2025-04-01 00:00:00"

    # Validation / recent regime
    val_start: str = "2025-05-01 00:00:00"
    recent_border: str = "2025-02-01 00:00:00"

    # Feature engineering
    rolling_hours: int = 48
    force_rebuild_features: bool = False
    force_rebuild_priors: bool = False
    add_priors: bool = True

    # CatBoost
    iterations: int = 14000
    learning_rate: float = 0.03
    depth: int = 10
    l2_leaf_reg: float = 8.0
    random_strength: float = 0.5
    border_count: int = 128
    od_wait: int = 600

    # Pseudo-labeling on PRETEST
    use_pretest_pseudo: bool = True
    pseudo_pos_quantile: float = 0.9995
    pseudo_neg_quantile: float = 0.02
    pseudo_susp_pos_quantile: float = 0.995
    pseudo_susp_neg_quantile: float = 0.05
    pseudo_rg_pos_quantile: float = 0.80
    pseudo_pos_min_prob: float = 0.985
    pseudo_neg_max_prob: float = 0.015
    pseudo_susp_pos_min_prob: float = 0.90
    pseudo_susp_neg_max_prob: float = 0.10
    pseudo_rg_pos_min_prob: float = 0.65
    pseudo_pos_weight: float = 0.18
    pseudo_neg_weight: float = 0.06
    pseudo_max_pos: int = 3000
    pseudo_max_neg: int = 120000

    # Housekeeping
    retrain_on_full: bool = True
    cleanup_temp: bool = True
    save_part_features: bool = False


# -----------------------------------------------------------------------------
# Schema
# -----------------------------------------------------------------------------

BASE_COLS = [
    "customer_id", "event_id", "event_dttm", "event_type_nm", "event_desc",
    "channel_indicator_type", "channel_indicator_sub_type", "operaton_amt", "currency_iso_cd",
    "mcc_code", "pos_cd", "timezone", "session_id", "operating_system_type",
    "battery", "device_system_version", "screen_size", "developer_tools",
    "phone_voip_call_state", "web_rdp_connection", "compromised",
]

FINAL_FEATURE_COLS = [
    # raw categorical / coded context
    "customer_id", "event_type_nm", "event_desc", "channel_indicator_type",
    "channel_indicator_sub_type", "currency_iso_cd", "mcc_code_i", "pos_cd", "timezone",
    "operating_system_type", "phone_voip_call_state", "web_rdp_connection",
    "developer_tools_i", "compromised_i", "session_id",
    # event numeric and parsed telemetry
    "amt", "amt_log_abs", "amt_is_negative", "hour", "weekday", "day", "month",
    "is_weekend", "event_day_number", "battery_pct", "os_ver_major", "screen_w",
    "screen_h", "screen_pixels", "screen_ratio",
    # current-row missingness / risk flags
    "is_amt_null", "is_mcc_null", "is_pos_null", "is_timezone_null", "is_session_null",
    "is_os_null", "is_battery_null", "is_screen_null", "is_devtools_null", "is_compromised_null",
    "null_fields_cnt", "is_devtools_on", "is_compromised_nonzero", "is_rdp_on", "is_voip_on",
    # long-history sequence baseline
    "cust_prev_events", "cust_prev_amt_mean", "cust_prev_amt_std", "sec_since_prev_event",
    "amt_delta_prev", "cnt_prev_same_type", "cnt_prev_same_desc", "cnt_prev_same_mcc",
    "cnt_prev_same_subtype", "cnt_prev_same_session", "sec_since_prev_same_type",
    "sec_since_prev_same_desc", "events_before_today",
    # local 48h rolling block
    "events_cnt_48h", "amt_sum_48h", "amt_mean_48h", "amt_std_48h",
    "amt_ratio_to_mean_48h", "amt_zscore_48h", "gaps_lt_5m_48h", "gaps_lt_15m_48h",
    "channel_switch_cnt_48h", "session_switch_cnt_48h",
    "risk_flags_cnt_48h", "devtools_cnt_48h", "rdp_cnt_48h", "voip_cnt_48h", "compromised_cnt_48h",
    # 48h repeat / novelty block
    "cnt_48h_same_desc", "cnt_48h_same_type", "cnt_48h_same_subtype", "cnt_48h_same_session", "cnt_48h_same_mcc",
    "is_new_desc_48h", "is_new_type_48h", "is_new_subtype_48h", "is_new_session_48h", "is_new_mcc_48h",
    # context-change block
    "channel_switch_from_prev", "session_change_from_prev", "timezone_change_from_prev",
    "screen_change_from_prev", "os_change_from_prev", "amount_spike_vs_prev",
]

CAT_COLS = [
    "customer_id", "event_type_nm", "event_desc", "channel_indicator_type",
    "channel_indicator_sub_type", "currency_iso_cd", "mcc_code_i", "pos_cd",
    "timezone", "operating_system_type", "phone_voip_call_state", "web_rdp_connection",
    "developer_tools_i", "compromised_i", "session_id",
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


# -----------------------------------------------------------------------------
# Utils
# -----------------------------------------------------------------------------


def parse_args() -> CFG:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=CFG.data_dir)
    p.add_argument("--cache-dir", type=Path, default=CFG.cache_dir)
    p.add_argument("--out-dir", type=Path, default=CFG.out_dir)
    p.add_argument("--seed", type=int, default=CFG.seed)
    p.add_argument("--use-gpu", action="store_true")
    p.add_argument("--devices", type=str, default=CFG.devices)
    p.add_argument("--neg-sample-mod-recent", type=int, default=CFG.neg_sample_mod_recent)
    p.add_argument("--neg-sample-mod-old", type=int, default=CFG.neg_sample_mod_old)
    p.add_argument("--neg-sample-border", type=str, default=CFG.neg_sample_border)
    p.add_argument("--val-start", type=str, default=CFG.val_start)
    p.add_argument("--recent-border", type=str, default=CFG.recent_border)
    p.add_argument("--rolling-hours", type=int, default=CFG.rolling_hours)
    p.add_argument("--force-rebuild-features", action="store_true")
    p.add_argument("--force-rebuild-priors", action="store_true")
    p.add_argument("--no-priors", action="store_true")
    p.add_argument("--iterations", type=int, default=CFG.iterations)
    p.add_argument("--learning-rate", type=float, default=CFG.learning_rate)
    p.add_argument("--depth", type=int, default=CFG.depth)
    p.add_argument("--l2-leaf-reg", type=float, default=CFG.l2_leaf_reg)
    p.add_argument("--random-strength", type=float, default=CFG.random_strength)
    p.add_argument("--border-count", type=int, default=CFG.border_count)
    p.add_argument("--od-wait", type=int, default=CFG.od_wait)
    p.add_argument("--no-pseudo", action="store_true")
    p.add_argument("--retrain-on-full", action="store_true")
    p.add_argument("--keep-temp", action="store_true")
    p.add_argument("--save-part-features", action="store_true")
    args = p.parse_args()

    cfg = CFG(
        data_dir=args.data_dir,
        cache_dir=args.cache_dir,
        out_dir=args.out_dir,
        seed=args.seed,
        use_gpu=args.use_gpu,
        devices=args.devices,
        neg_sample_mod_recent=args.neg_sample_mod_recent,
        neg_sample_mod_old=args.neg_sample_mod_old,
        neg_sample_border=args.neg_sample_border,
        val_start=args.val_start,
        recent_border=args.recent_border,
        rolling_hours=args.rolling_hours,
        force_rebuild_features=args.force_rebuild_features,
        force_rebuild_priors=args.force_rebuild_priors,
        add_priors=not args.no_priors,
        iterations=args.iterations,
        learning_rate=args.learning_rate,
        depth=args.depth,
        l2_leaf_reg=args.l2_leaf_reg,
        random_strength=args.random_strength,
        border_count=args.border_count,
        od_wait=args.od_wait,
        use_pretest_pseudo=not args.no_pseudo,
        retrain_on_full=args.retrain_on_full,
        cleanup_temp=not args.keep_temp,
        save_part_features=args.save_part_features,
    )
    return cfg



def setup_logging(out_dir: Path) -> logging.Logger:
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("guardian")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    fh = logging.FileHandler(out_dir / "train.log", encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    return logger



def json_default(obj):
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (np.integer, np.int64, np.int32)):
        return int(obj)
    if isinstance(obj, (np.floating, np.float32, np.float64)):
        return float(obj)
    if isinstance(obj, (pd.Timestamp,)):
        return obj.isoformat()
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")



def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(x, dtype=np.float64), -40, 40)
    return 1.0 / (1.0 + np.exp(-x))



def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-8, 1 - 1e-8)
    return np.log(p / (1 - p))



def safe_ap(y_true: np.ndarray, raw_score: np.ndarray) -> float:
    y_true = np.asarray(y_true)
    if y_true.sum() <= 0:
        return float("nan")
    return float(average_precision_score(y_true, raw_score))



def ensure_dirs(cfg: CFG) -> None:
    cfg.cache_dir.mkdir(parents=True, exist_ok=True)
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    (cfg.out_dir / "models").mkdir(parents=True, exist_ok=True)



def base_catboost_params(cfg: CFG) -> Dict[str, object]:
    params: Dict[str, object] = {
        "loss_function": "Logloss",
        "eval_metric": "PRAUC:type=Classic",
        "custom_metric": ["AUC", "Logloss"],
        "iterations": cfg.iterations,
        "learning_rate": cfg.learning_rate,
        "depth": cfg.depth,
        "l2_leaf_reg": cfg.l2_leaf_reg,
        "random_strength": cfg.random_strength,
        "border_count": cfg.border_count,
        "random_seed": cfg.seed,
        "has_time": True,
        "bootstrap_type": "Bernoulli",
        "subsample": 0.8,
        "od_type": "Iter",
        "od_wait": cfg.od_wait,
        "allow_writing_files": False,
        "verbose": 200,
        "metric_period": 100,
        "grow_policy": "SymmetricTree",
    }
    if cfg.use_gpu:
        params.update({"task_type": "GPU", "devices": cfg.devices})
    else:
        params.update({"task_type": "CPU", "thread_count": max(1, (os.cpu_count() or 8) - 1)})
    return params



def save_json(path: Path, payload: dict) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, default=json_default)


# -----------------------------------------------------------------------------
# Feature engineering
# -----------------------------------------------------------------------------


def _load_labels(cfg: CFG) -> Tuple[pl.LazyFrame, pl.DataFrame]:
    labels_path = cfg.data_dir / "train_labels.parquet"
    return pl.scan_parquet(labels_path), pl.read_parquet(labels_path)



def _prepare_pretest_test_union(cfg: CFG, custs_lf: pl.LazyFrame) -> pl.LazyFrame:
    # PRETEST / TEST boundary is messy in the competition. We deduplicate event_id and
    # explicitly give TEST priority when duplicates exist.
    pretest_lf = (
        pl.scan_parquet(cfg.data_dir / "pretest.parquet")
        .select(BASE_COLS)
        .join(custs_lf, on="customer_id", how="inner")
        .with_columns([
            pl.lit("pretest").alias("period"),
            pl.lit(0).alias("period_priority"),
        ])
    )
    test_lf = (
        pl.scan_parquet(cfg.data_dir / "test.parquet")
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



def _period_frames_for_part(cfg: CFG, part_id: int) -> pl.LazyFrame:
    custs_lf = (
        pl.scan_parquet(cfg.data_dir / f"pretrain_part_{part_id}.parquet")
        .select("customer_id")
        .unique()
    )

    pretrain_lf = (
        pl.scan_parquet(cfg.data_dir / f"pretrain_part_{part_id}.parquet")
        .select(BASE_COLS)
        .with_columns(pl.lit("pretrain").alias("period"))
    )
    train_lf = (
        pl.scan_parquet(cfg.data_dir / f"train_part_{part_id}.parquet")
        .select(BASE_COLS)
        .with_columns(pl.lit("train").alias("period"))
    )
    pretest_test_lf = _prepare_pretest_test_union(cfg, custs_lf)
    return pl.concat([pretrain_lf, train_lf, pretest_test_lf], how="vertical_relaxed")



def _attach_asof_cutoff(
    base_lf: pl.LazyFrame,
    hist_lf: pl.LazyFrame,
    *,
    left_on: str,
    right_on: str,
    by: Sequence[str] | str,
) -> pl.LazyFrame:
    return (
        base_lf.sort(list(by) + [left_on] if isinstance(by, (list, tuple)) else [by, left_on])
        .join_asof(
            hist_lf.sort(list(by) + [right_on] if isinstance(by, (list, tuple)) else [by, right_on]),
            left_on=left_on,
            right_on=right_on,
            by=by,
            strategy="backward",
        )
    )



def _add_rolling_48h_block(lf: pl.LazyFrame, cfg: CFG) -> pl.LazyFrame:
    window_start_col = "window_start_48h"
    window = pl.duration(hours=cfg.rolling_hours)

    lf = lf.with_columns((pl.col("event_ts") - window).alias(window_start_col))

    # customer cumulative stats (inclusive)
    lf = lf.with_columns([
        pl.cum_count("event_id").over("customer_id").cast(pl.Int32).alias("cust_cnt_inc"),
        pl.col("amt").cum_sum().over("customer_id").alias("cust_amt_cum_inc"),
        (pl.col("amt") * pl.col("amt")).cum_sum().over("customer_id").alias("cust_amt_sq_cum_inc"),
        pl.col("is_gap_lt_5m").cum_sum().over("customer_id").cast(pl.Int32).alias("gap5_cum_inc"),
        pl.col("is_gap_lt_15m").cum_sum().over("customer_id").cast(pl.Int32).alias("gap15_cum_inc"),
        pl.col("channel_switch_from_prev").cum_sum().over("customer_id").cast(pl.Int32).alias("channel_switch_cum_inc"),
        pl.col("session_change_from_prev").cum_sum().over("customer_id").cast(pl.Int32).alias("session_switch_cum_inc"),
        pl.col("is_devtools_on").cum_sum().over("customer_id").cast(pl.Int32).alias("devtools_cum_inc"),
        pl.col("is_rdp_on").cum_sum().over("customer_id").cast(pl.Int32).alias("rdp_cum_inc"),
        pl.col("is_voip_on").cum_sum().over("customer_id").cast(pl.Int32).alias("voip_cum_inc"),
        pl.col("is_compromised_nonzero").cum_sum().over("customer_id").cast(pl.Int32).alias("compromised_cum_inc"),
        pl.sum_horizontal([pl.col("is_devtools_on"), pl.col("is_rdp_on"), pl.col("is_voip_on"), pl.col("is_compromised_nonzero")]).cast(pl.Int8).alias("risk_flags_cur"),
    ])
    lf = lf.with_columns([
        pl.col("risk_flags_cur").cum_sum().over("customer_id").cast(pl.Int32).alias("risk_flags_cum_inc"),
    ])

    cust_hist = lf.select([
        "customer_id",
        pl.col("event_ts").alias("hist_ts"),
        pl.col("cust_cnt_inc").alias("cust_cnt_inc_cut"),
        pl.col("cust_amt_cum_inc").alias("cust_amt_cum_inc_cut"),
        pl.col("cust_amt_sq_cum_inc").alias("cust_amt_sq_cum_inc_cut"),
        pl.col("gap5_cum_inc").alias("gap5_cum_inc_cut"),
        pl.col("gap15_cum_inc").alias("gap15_cum_inc_cut"),
        pl.col("channel_switch_cum_inc").alias("channel_switch_cum_inc_cut"),
        pl.col("session_switch_cum_inc").alias("session_switch_cum_inc_cut"),
        pl.col("risk_flags_cum_inc").alias("risk_flags_cum_inc_cut"),
        pl.col("devtools_cum_inc").alias("devtools_cum_inc_cut"),
        pl.col("rdp_cum_inc").alias("rdp_cum_inc_cut"),
        pl.col("voip_cum_inc").alias("voip_cum_inc_cut"),
        pl.col("compromised_cum_inc").alias("compromised_cum_inc_cut"),
    ])

    lf = _attach_asof_cutoff(
        lf,
        cust_hist,
        left_on=window_start_col,
        right_on="hist_ts",
        by="customer_id",
    )

    lf = lf.with_columns([
        (pl.col("cust_cnt_inc") - 1 - pl.col("cust_cnt_inc_cut").fill_null(0)).clip(lower_bound=0).cast(pl.Int32).alias("events_cnt_48h"),
        ((pl.col("cust_amt_cum_inc") - pl.col("amt")) - pl.col("cust_amt_cum_inc_cut").fill_null(0.0)).cast(pl.Float32).alias("amt_sum_48h"),
        ((pl.col("cust_amt_sq_cum_inc") - pl.col("amt") * pl.col("amt")) - pl.col("cust_amt_sq_cum_inc_cut").fill_null(0.0)).cast(pl.Float32).alias("amt_sq_sum_48h"),
        (pl.col("gap5_cum_inc") - pl.col("is_gap_lt_5m") - pl.col("gap5_cum_inc_cut").fill_null(0)).clip(lower_bound=0).cast(pl.Int32).alias("gaps_lt_5m_48h"),
        (pl.col("gap15_cum_inc") - pl.col("is_gap_lt_15m") - pl.col("gap15_cum_inc_cut").fill_null(0)).clip(lower_bound=0).cast(pl.Int32).alias("gaps_lt_15m_48h"),
        (pl.col("channel_switch_cum_inc") - pl.col("channel_switch_from_prev") - pl.col("channel_switch_cum_inc_cut").fill_null(0)).clip(lower_bound=0).cast(pl.Int32).alias("channel_switch_cnt_48h"),
        (pl.col("session_switch_cum_inc") - pl.col("session_change_from_prev") - pl.col("session_switch_cum_inc_cut").fill_null(0)).clip(lower_bound=0).cast(pl.Int32).alias("session_switch_cnt_48h"),
        (pl.col("risk_flags_cum_inc") - pl.col("risk_flags_cur") - pl.col("risk_flags_cum_inc_cut").fill_null(0)).clip(lower_bound=0).cast(pl.Int32).alias("risk_flags_cnt_48h"),
        (pl.col("devtools_cum_inc") - pl.col("is_devtools_on") - pl.col("devtools_cum_inc_cut").fill_null(0)).clip(lower_bound=0).cast(pl.Int32).alias("devtools_cnt_48h"),
        (pl.col("rdp_cum_inc") - pl.col("is_rdp_on") - pl.col("rdp_cum_inc_cut").fill_null(0)).clip(lower_bound=0).cast(pl.Int32).alias("rdp_cnt_48h"),
        (pl.col("voip_cum_inc") - pl.col("is_voip_on") - pl.col("voip_cum_inc_cut").fill_null(0)).clip(lower_bound=0).cast(pl.Int32).alias("voip_cnt_48h"),
        (pl.col("compromised_cum_inc") - pl.col("is_compromised_nonzero") - pl.col("compromised_cum_inc_cut").fill_null(0)).clip(lower_bound=0).cast(pl.Int32).alias("compromised_cnt_48h"),
    ])

    lf = lf.with_columns([
        pl.when(pl.col("events_cnt_48h") > 0)
          .then(pl.col("amt_sum_48h") / pl.col("events_cnt_48h"))
          .otherwise(0.0)
          .cast(pl.Float32)
          .alias("amt_mean_48h"),
    ])
    lf = lf.with_columns([
        pl.when(pl.col("events_cnt_48h") > 1)
          .then((pl.col("amt_sq_sum_48h") / pl.col("events_cnt_48h") - pl.col("amt_mean_48h") * pl.col("amt_mean_48h")).clip(lower_bound=0).sqrt())
          .otherwise(0.0)
          .cast(pl.Float32)
          .alias("amt_std_48h"),
        pl.when(pl.col("events_cnt_48h") > 0)
          .then(pl.col("amt") / (pl.col("amt_mean_48h").abs() + 1e-3))
          .otherwise(0.0)
          .cast(pl.Float32)
          .alias("amt_ratio_to_mean_48h"),
        pl.when(pl.col("events_cnt_48h") > 1)
          .then((pl.col("amt") - pl.col("amt_mean_48h")) / (pl.col("amt_std_48h") + 1e-3))
          .otherwise(0.0)
          .cast(pl.Float32)
          .alias("amt_zscore_48h"),
    ])

    # repeated value 48h counters using cumulative counts by (customer, key)
    key_specs = [
        ("event_desc", "cnt_48h_same_desc"),
        ("event_type_nm", "cnt_48h_same_type"),
        ("channel_indicator_sub_type", "cnt_48h_same_subtype"),
        ("session_id", "cnt_48h_same_session"),
        ("mcc_code_i", "cnt_48h_same_mcc"),
    ]

    for key, out_col in key_specs:
        cum_col = f"cum_inc_{key}"
        cut_col = f"cut_{key}"
        ts_col = f"hist_ts_{key}"

        lf = lf.with_columns(pl.cum_count("event_id").over(["customer_id", key]).cast(pl.Int32).alias(cum_col))
        hist_key = lf.select([
            "customer_id",
            key,
            pl.col("event_ts").alias(ts_col),
            pl.col(cum_col).alias(cut_col),
        ])
        lf = _attach_asof_cutoff(
            lf,
            hist_key,
            left_on=window_start_col,
            right_on=ts_col,
            by=["customer_id", key],
        )
        lf = lf.with_columns(
            (pl.col(cum_col) - 1 - pl.col(cut_col).fill_null(0)).clip(lower_bound=0).cast(pl.Int32).alias(out_col)
        )

    lf = lf.with_columns([
        (pl.col("cnt_48h_same_desc") == 0).cast(pl.Int8).alias("is_new_desc_48h"),
        (pl.col("cnt_48h_same_type") == 0).cast(pl.Int8).alias("is_new_type_48h"),
        (pl.col("cnt_48h_same_subtype") == 0).cast(pl.Int8).alias("is_new_subtype_48h"),
        (pl.col("cnt_48h_same_session") == 0).cast(pl.Int8).alias("is_new_session_48h"),
        (pl.col("cnt_48h_same_mcc") == 0).cast(pl.Int8).alias("is_new_mcc_48h"),
    ])

    return lf.drop([
        window_start_col,
        "cust_cnt_inc", "cust_amt_cum_inc", "cust_amt_sq_cum_inc", "amt_sq_sum_48h",
        "gap5_cum_inc", "gap15_cum_inc", "channel_switch_cum_inc", "session_switch_cum_inc",
        "risk_flags_cum_inc", "devtools_cum_inc", "rdp_cum_inc", "voip_cum_inc", "compromised_cum_inc",
        "cust_cnt_inc_cut", "cust_amt_cum_inc_cut", "cust_amt_sq_cum_inc_cut",
        "gap5_cum_inc_cut", "gap15_cum_inc_cut", "channel_switch_cum_inc_cut", "session_switch_cum_inc_cut",
        "risk_flags_cum_inc_cut", "devtools_cum_inc_cut", "rdp_cum_inc_cut", "voip_cum_inc_cut", "compromised_cum_inc_cut",
        "risk_flags_cur",
    ] + [
        c for c in lf.collect_schema().names()
        if c.startswith("cum_inc_") or c.startswith("cut_") or c.startswith("hist_ts_")
    ])



def build_features_for_part(cfg: CFG, part_id: int, labels_lf: pl.LazyFrame, logger: logging.Logger) -> Path:
    out_path = cfg.cache_dir / f"features_part_{part_id}.parquet"
    if out_path.exists() and (not cfg.force_rebuild_features):
        try:
            cache_cols = pl.read_parquet_schema(out_path).names()
        except Exception:
            cache_cols = []
        required_cache_cols = {"period", "is_train_sample", "is_pretest", "is_test", "target_bin"}
        if required_cache_cols.issubset(set(cache_cols)):
            logger.info(f"[part {part_id}] use cache -> {out_path.name}")
            return out_path
        logger.warning(
            f"[part {part_id}] cache schema is stale -> rebuilding {out_path.name}; "
            f"missing={sorted(required_cache_cols - set(cache_cols))}"
        )

    logger.info(f"[part {part_id}] building features...")
    lf = _period_frames_for_part(cfg, part_id)

    raw_null_cols = {
        "is_amt_null": pl.col("operaton_amt").is_null().cast(pl.Int8),
        "is_mcc_null": pl.col("mcc_code").is_null().cast(pl.Int8),
        "is_pos_null": pl.col("pos_cd").is_null().cast(pl.Int8),
        "is_timezone_null": pl.col("timezone").is_null().cast(pl.Int8),
        "is_session_null": pl.col("session_id").is_null().cast(pl.Int8),
        "is_os_null": pl.col("operating_system_type").is_null().cast(pl.Int8),
        "is_battery_null": pl.col("battery").is_null().cast(pl.Int8),
        "is_screen_null": pl.col("screen_size").is_null().cast(pl.Int8),
        "is_devtools_null": pl.col("developer_tools").is_null().cast(pl.Int8),
        "is_compromised_null": pl.col("compromised").is_null().cast(pl.Int8),
    }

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
            pl.col("battery").str.extract(r"(\d{1,3})", 1).cast(pl.Int16, strict=False).fill_null(-1).alias("battery_pct"),
            pl.col("device_system_version").str.extract(r"^(\d+)", 1).cast(pl.Int16, strict=False).fill_null(-1).alias("os_ver_major"),
            pl.col("screen_size").str.extract(r"^(\d+)", 1).cast(pl.Int16, strict=False).fill_null(-1).alias("screen_w"),
            pl.col("screen_size").str.extract(r"x(\d+)$", 1).cast(pl.Int16, strict=False).fill_null(-1).alias("screen_h"),
            pl.col("developer_tools").cast(pl.Int8, strict=False).fill_null(-1).alias("developer_tools_i"),
            pl.col("compromised").cast(pl.Int8, strict=False).fill_null(-1).alias("compromised_i"),
        ] + [expr.alias(name) for name, expr in raw_null_cols.items()])
        .drop([
            "event_dttm", "operaton_amt", "mcc_code", "battery", "device_system_version",
            "screen_size", "developer_tools", "compromised",
        ])
        .sort(["customer_id", "event_ts", "event_id"])
    )

    # labels and sampled-train mask
    lf = lf.join(labels_lf, on="event_id", how="left")
    lf = lf.with_columns([
        pl.when(pl.col("period") == "train")
          .then(pl.when(pl.col("target").is_null()).then(pl.lit(-1)).otherwise(pl.col("target")))
          .otherwise(pl.lit(None))
          .alias("train_target_raw")
    ])

    border_expr = pl.lit(cfg.neg_sample_border).str.strptime(pl.Datetime, format="%Y-%m-%d %H:%M:%S", strict=False)
    lf = lf.with_columns([
        ((pl.col("period") == "train") &
         (pl.col("train_target_raw") == -1) &
         (((pl.col("event_ts") >= border_expr) & ((pl.struct(["event_id", "customer_id"]).hash(seed=cfg.seed) % cfg.neg_sample_mod_recent) == 0)) |
          ((pl.col("event_ts") < border_expr) & ((pl.struct(["event_id", "customer_id"]).hash(seed=cfg.seed + 17) % cfg.neg_sample_mod_old) == 0))))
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
        (pl.col("screen_w").cast(pl.Int32) * pl.col("screen_h").cast(pl.Int32)).cast(pl.Int32).alias("screen_pixels"),
        pl.when((pl.col("screen_h") > 0) & (pl.col("screen_w") > 0))
          .then(pl.col("screen_w").cast(pl.Float32) / pl.col("screen_h").cast(pl.Float32))
          .otherwise(0.0)
          .alias("screen_ratio"),
    ])

    # event-level flags
    null_flag_cols = [
        "is_amt_null", "is_mcc_null", "is_pos_null", "is_timezone_null", "is_session_null",
        "is_os_null", "is_battery_null", "is_screen_null", "is_devtools_null", "is_compromised_null",
    ]
    lf = lf.with_columns([
        pl.sum_horizontal([pl.col(c) for c in null_flag_cols]).cast(pl.Int16).alias("null_fields_cnt"),
        (pl.col("developer_tools_i") == 1).cast(pl.Int8).alias("is_devtools_on"),
        (pl.col("compromised_i") > 0).cast(pl.Int8).alias("is_compromised_nonzero"),
        (pl.col("web_rdp_connection") == 1).cast(pl.Int8).alias("is_rdp_on"),
        (pl.col("phone_voip_call_state") == 1).cast(pl.Int8).alias("is_voip_on"),
    ])

    # previous-event baseline
    lf = lf.with_columns([
        pl.cum_count("event_id").over("customer_id").cast(pl.Int32).alias("cust_event_idx"),
        pl.col("amt").cum_sum().over("customer_id").alias("cust_cum_amt"),
        (pl.col("amt") * pl.col("amt")).cum_sum().over("customer_id").alias("cust_cum_amt_sq"),
        pl.col("event_ts").shift(1).over("customer_id").alias("prev_event_ts"),
        pl.col("amt").shift(1).over("customer_id").alias("prev_amt"),
        pl.col("channel_indicator_type").shift(1).over("customer_id").alias("prev_channel_type"),
        pl.col("session_id").shift(1).over("customer_id").alias("prev_session_id"),
        pl.col("timezone").shift(1).over("customer_id").alias("prev_timezone"),
        pl.col("screen_pixels").shift(1).over("customer_id").alias("prev_screen_pixels"),
        pl.col("os_ver_major").shift(1).over("customer_id").alias("prev_os_ver_major"),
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
        pl.when(pl.col("prev_channel_type").is_not_null())
          .then((pl.col("channel_indicator_type") != pl.col("prev_channel_type")).cast(pl.Int8))
          .otherwise(0)
          .alias("channel_switch_from_prev"),
        pl.when(pl.col("prev_session_id").is_not_null())
          .then((pl.col("session_id") != pl.col("prev_session_id")).cast(pl.Int8))
          .otherwise(0)
          .alias("session_change_from_prev"),
        pl.when(pl.col("prev_timezone").is_not_null())
          .then((pl.col("timezone") != pl.col("prev_timezone")).cast(pl.Int8))
          .otherwise(0)
          .alias("timezone_change_from_prev"),
        pl.when(pl.col("prev_screen_pixels").is_not_null())
          .then((pl.col("screen_pixels") != pl.col("prev_screen_pixels")).cast(pl.Int8))
          .otherwise(0)
          .alias("screen_change_from_prev"),
        pl.when(pl.col("prev_os_ver_major").is_not_null())
          .then((pl.col("os_ver_major") != pl.col("prev_os_ver_major")).cast(pl.Int8))
          .otherwise(0)
          .alias("os_change_from_prev"),
        pl.when(pl.col("prev_amt").abs() > 1e-3)
          .then((pl.col("amt").abs() / (pl.col("prev_amt").abs() + 1e-3) > 3.0).cast(pl.Int8))
          .otherwise(0)
          .alias("amount_spike_vs_prev"),
        ((pl.col("sec_since_prev_event") >= 0) & (pl.col("sec_since_prev_event") <= 300)).cast(pl.Int8).alias("is_gap_lt_5m"),
        ((pl.col("sec_since_prev_event") >= 0) & (pl.col("sec_since_prev_event") <= 900)).cast(pl.Int8).alias("is_gap_lt_15m"),
    ])

    lf = lf.with_columns([
        pl.when(pl.col("cust_event_idx") > 2)
          .then(
              (((pl.col("cust_cum_amt_sq") - pl.col("amt") * pl.col("amt")) / (pl.col("cust_event_idx") - 1)) - (pl.col("cust_prev_amt_mean") * pl.col("cust_prev_amt_mean")))
              .clip(lower_bound=0)
              .sqrt()
          )
          .otherwise(0.0)
          .cast(pl.Float32)
          .alias("cust_prev_amt_std")
    ])

    # rolling 48h block
    lf = _add_rolling_48h_block(lf, cfg)

    # binary target for main model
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


# -----------------------------------------------------------------------------
# Priors
# -----------------------------------------------------------------------------


def _train_scan_with_expr(cfg: CFG, expr: pl.Expr) -> pl.LazyFrame:
    return pl.concat([
        pl.scan_parquet(cfg.data_dir / f"train_part_{i}.parquet").select([pl.col("event_id"), expr])
        for i in [1, 2, 3]
    ], how="vertical_relaxed")



def build_prior_table(
    cfg: CFG,
    labels_lf: pl.LazyFrame,
    key_name: str,
    expr: pl.Expr,
    logger: logging.Logger,
) -> pl.DataFrame:
    out_path = cfg.cache_dir / f"prior_{key_name}.parquet"
    if out_path.exists() and (not cfg.force_rebuild_priors):
        logger.info(f"use prior cache -> {out_path.name}")
        return pl.read_parquet(out_path)

    logger.info(f"building priors -> {key_name}")
    lf = _train_scan_with_expr(cfg, expr)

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


# -----------------------------------------------------------------------------
# Data prep
# -----------------------------------------------------------------------------


def load_feature_table(cfg: CFG, logger: logging.Logger) -> pl.DataFrame:
    labels_lf, labels_df = _load_labels(cfg)
    logger.info(f"labels: {labels_df.shape}")

    feature_paths = [build_features_for_part(cfg, i, labels_lf, logger) for i in [1, 2, 3]]
    features = pl.concat([pl.scan_parquet(p) for p in feature_paths], how="vertical_relaxed").collect(engine="streaming")

    # Backward-compatible schema recovery for older cached feature parts.
    # Older cache files may not contain period flags after prior versions of the script.
    missing_fix_exprs = []
    if "is_pretest" not in features.columns:
        missing_fix_exprs.append((pl.col("period") == "pretest").alias("is_pretest"))
    if "is_test" not in features.columns:
        missing_fix_exprs.append((pl.col("period") == "test").alias("is_test"))
    if "target_bin" not in features.columns and "train_target_raw" in features.columns:
        missing_fix_exprs.append(
            pl.when(pl.col("is_train_sample"))
              .then((pl.col("train_target_raw") == 1).cast(pl.Int8))
              .otherwise(pl.lit(None))
              .alias("target_bin")
        )
    if missing_fix_exprs:
        logger.warning(
            "feature cache schema is outdated; recovering missing columns from existing fields. "
            "For a clean rebuild, run once with --force-rebuild-features."
        )
        features = features.with_columns(missing_fix_exprs)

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

    if cfg.cleanup_temp and not cfg.save_part_features:
        for p in feature_paths:
            try:
                p.unlink(missing_ok=True)
            except Exception:
                pass

    return features



def to_pandas_tables(features: pl.DataFrame, cfg: CFG, logger: logging.Logger):
    train_pl = features.filter(pl.col("is_train_sample")).with_columns(pl.col("target_bin").cast(pl.Int8))
    pretest_pl = features.filter(pl.col("is_pretest"))
    test_pl = features.filter(pl.col("is_test"))

    train_df = train_pl.to_pandas()
    pretest_df = pretest_pl.to_pandas()
    test_df = test_pl.to_pandas()

    del features, train_pl, pretest_pl, test_pl
    gc.collect()

    for df in (train_df, pretest_df, test_df):
        df["event_ts"] = pd.to_datetime(df["event_ts"])

    feature_cols = [c for c in train_df.columns if c not in META_COLS]
    for bad_col in ["target", "keep_green", "event_date"]:
        if bad_col in feature_cols:
            feature_cols.remove(bad_col)

    cat_cols = [c for c in CAT_COLS if c in feature_cols]
    num_cols = [c for c in feature_cols if c not in cat_cols]

    # fill categorical and numeric consistently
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

    logger.info(f"features={len(feature_cols)}, cat={len(cat_cols)}, num={len(num_cols)}")
    return train_df, pretest_df, test_df, feature_cols, cat_cols, num_cols


# -----------------------------------------------------------------------------
# Modeling
# -----------------------------------------------------------------------------


def make_main_weights(raw_target: np.ndarray) -> np.ndarray:
    # raw_target: 1=red, 0=yellow, -1=green sampled
    return np.where(raw_target == 1, 10.0, np.where(raw_target == 0, 2.5, 1.0)).astype(np.float32)



def make_rg_weights(raw_target_labeled: np.ndarray) -> np.ndarray:
    return np.where(raw_target_labeled == 1, 2.2, 1.0).astype(np.float32)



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
) -> CatBoostClassifier:
    params = base_params.copy()
    params.pop("od_type", None)
    params.pop("od_wait", None)
    params["iterations"] = int(max(400, best_iter))
    pool = Pool(X, y, weight=w.astype(np.float32), cat_features=cat_cols)
    model = CatBoostClassifier(**params)
    model.fit(pool, verbose=200)
    return model



def val_weekly_report(df_val: pd.DataFrame, y_val: np.ndarray, raw_pred: np.ndarray, logger: logging.Logger, name: str) -> Dict[str, float]:
    tmp = df_val[["event_ts"]].copy()
    tmp["y"] = y_val
    tmp["pred"] = raw_pred
    tmp["val_week"] = ((tmp["event_ts"].dt.floor("D") - tmp["event_ts"].min().floor("D")).dt.days // 7) + 1
    out: Dict[str, float] = {}
    for wk, part in tmp.groupby("val_week", sort=True):
        if part["y"].sum() <= 0:
            continue
        ap = average_precision_score(part["y"], part["pred"])
        out[f"week_{int(wk)}"] = float(ap)
    logger.info(f"{name} weekly val PR-AUC: {out}")
    return out



def grid_search_blend(
    y_val: np.ndarray,
    pred_main: np.ndarray,
    pred_recent: np.ndarray,
    pred_prod: np.ndarray,
) -> Tuple[Tuple[float, float, float], float]:
    best_ap = -1.0
    best_w = (0.7, 0.2, 0.1)
    for w_main in np.arange(0.30, 0.91, 0.05):
        for w_recent in np.arange(0.00, 0.41, 0.05):
            w_prod = 1.0 - w_main - w_recent
            if w_prod < 0:
                continue
            blend = w_main * pred_main + w_recent * pred_recent + w_prod * pred_prod
            ap = average_precision_score(y_val, blend)
            if ap > best_ap:
                best_ap = float(ap)
                best_w = (float(w_main), float(w_recent), float(w_prod))
    return best_w, best_ap


# -----------------------------------------------------------------------------
# Pseudo-labeling on PRETEST
# -----------------------------------------------------------------------------


def select_pretest_pseudo(
    pretest_df: pd.DataFrame,
    feature_cols: List[str],
    cat_cols: List[str],
    model_main: CatBoostClassifier,
    model_recent: CatBoostClassifier,
    model_susp: CatBoostClassifier,
    model_rg: CatBoostClassifier,
    blend_weights: Tuple[float, float, float],
    cfg: CFG,
    logger: logging.Logger,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    if len(pretest_df) == 0:
        return pd.DataFrame(), {"used": False, "reason": "empty_pretest"}

    Xp = pretest_df[feature_cols]
    pool = Pool(Xp, cat_features=cat_cols)

    raw_main = model_main.predict(pool, prediction_type="RawFormulaVal")
    raw_recent = model_recent.predict(pool, prediction_type="RawFormulaVal")
    raw_susp = model_susp.predict(pool, prediction_type="RawFormulaVal")
    raw_rg = model_rg.predict(pool, prediction_type="RawFormulaVal")
    raw_prod = _logit(_sigmoid(raw_susp) * _sigmoid(raw_rg))

    w_m, w_r, w_p = blend_weights
    raw_blend = w_m * raw_main + w_r * raw_recent + w_p * raw_prod
    p_blend = _sigmoid(raw_blend)
    p_susp = _sigmoid(raw_susp)
    p_rg = _sigmoid(raw_rg)

    pos_thr = max(cfg.pseudo_pos_min_prob, float(np.quantile(p_blend, cfg.pseudo_pos_quantile)))
    neg_thr = min(cfg.pseudo_neg_max_prob, float(np.quantile(p_blend, cfg.pseudo_neg_quantile)))
    susp_pos_thr = max(cfg.pseudo_susp_pos_min_prob, float(np.quantile(p_susp, cfg.pseudo_susp_pos_quantile)))
    susp_neg_thr = min(cfg.pseudo_susp_neg_max_prob, float(np.quantile(p_susp, cfg.pseudo_susp_neg_quantile)))
    rg_pos_thr = max(cfg.pseudo_rg_pos_min_prob, float(np.quantile(p_rg, cfg.pseudo_rg_pos_quantile)))

    anomaly_gate = (
        (pretest_df["is_new_desc_48h"].values == 1)
        | (pretest_df["is_new_subtype_48h"].values == 1)
        | (pretest_df["channel_switch_from_prev"].values == 1)
        | (pretest_df["amount_spike_vs_prev"].values == 1)
        | (pretest_df["risk_flags_cnt_48h"].values > 0)
    )
    calm_gate = (
        (pretest_df["risk_flags_cnt_48h"].values == 0)
        & (pretest_df["channel_switch_from_prev"].values == 0)
        & (pretest_df["amount_spike_vs_prev"].values == 0)
    )

    pos_mask = (p_blend >= pos_thr) & (p_susp >= susp_pos_thr) & (p_rg >= rg_pos_thr) & anomaly_gate
    neg_mask = (p_blend <= neg_thr) & (p_susp <= susp_neg_thr) & calm_gate

    pos_idx = np.where(pos_mask)[0]
    neg_idx = np.where(neg_mask)[0]

    if len(pos_idx) > cfg.pseudo_max_pos:
        order = np.argsort(-p_blend[pos_idx])[: cfg.pseudo_max_pos]
        pos_idx = pos_idx[order]
    if len(neg_idx) > cfg.pseudo_max_neg:
        order = np.argsort(p_blend[neg_idx])[: cfg.pseudo_max_neg]
        neg_idx = neg_idx[order]

    pos_df = pretest_df.iloc[pos_idx].copy()
    neg_df = pretest_df.iloc[neg_idx].copy()

    pos_df["pseudo_label"] = 1
    pos_df["pseudo_weight"] = cfg.pseudo_pos_weight
    pos_df["pseudo_source"] = "pretest_pos"

    neg_df["pseudo_label"] = 0
    neg_df["pseudo_weight"] = cfg.pseudo_neg_weight
    neg_df["pseudo_source"] = "pretest_neg"

    pseudo_df = pd.concat([pos_df, neg_df], axis=0, ignore_index=True)
    pseudo_df = pseudo_df.sort_values("event_ts").reset_index(drop=True)

    stats = {
        "used": True,
        "pretest_rows": int(len(pretest_df)),
        "pseudo_pos": int(len(pos_df)),
        "pseudo_neg": int(len(neg_df)),
        "pos_thr": pos_thr,
        "neg_thr": neg_thr,
        "susp_pos_thr": susp_pos_thr,
        "susp_neg_thr": susp_neg_thr,
        "rg_pos_thr": rg_pos_thr,
        "pseudo_pos_weight": cfg.pseudo_pos_weight,
        "pseudo_neg_weight": cfg.pseudo_neg_weight,
    }
    logger.info(f"pseudo stats: {stats}")
    return pseudo_df, stats


# -----------------------------------------------------------------------------
# Train / predict orchestration
# -----------------------------------------------------------------------------


def run_pipeline(cfg: CFG) -> None:
    ensure_dirs(cfg)
    logger = setup_logging(cfg.out_dir)
    logger.info("start pipeline")
    logger.info(json.dumps(asdict(cfg), ensure_ascii=False, default=json_default, indent=2))

    features = load_feature_table(cfg, logger)
    train_df, pretest_df, test_df, feature_cols, cat_cols, num_cols = to_pandas_tables(features, cfg, logger)
    del features
    gc.collect()

    save_json(cfg.out_dir / "run_info_init.json", {
        "cfg": asdict(cfg),
        "n_train": len(train_df),
        "n_pretest": len(pretest_df),
        "n_test": len(test_df),
        "n_features": len(feature_cols),
        "n_cat": len(cat_cols),
        "n_num": len(num_cols),
    })

    val_start = pd.Timestamp(cfg.val_start)
    recent_border = pd.Timestamp(cfg.recent_border)
    val_mask = train_df["event_ts"] >= val_start

    X_all = train_df[feature_cols]
    raw_target = train_df["train_target_raw"].values
    y_main = train_df["target_bin"].astype(np.int8).values
    w_main = make_main_weights(raw_target)

    # MAIN
    logger.info("fit MAIN")
    params_main = base_catboost_params(cfg)
    model_main, best_iter_main, ap_main, used_params_main = fit_catboost_with_holdout(
        X_all.loc[~val_mask], y_main[~val_mask], w_main[~val_mask],
        X_all.loc[val_mask], y_main[val_mask], w_main[val_mask],
        cat_cols, params_main, logger,
    )

    # RECENT
    logger.info("fit RECENT")
    recent_mask = (train_df["event_ts"] >= recent_border) | (train_df["train_target_raw"] != -1)
    recent_train_mask = recent_mask & (~val_mask)
    recent_val_mask = recent_mask & val_mask
    y_recent = train_df.loc[recent_mask, "target_bin"].astype(np.int8).values
    w_recent = make_main_weights(train_df.loc[recent_mask, "train_target_raw"].values)
    params_recent = base_catboost_params(cfg)
    model_recent, best_iter_recent, ap_recent, used_params_recent = fit_catboost_with_holdout(
        train_df.loc[recent_train_mask, feature_cols], train_df.loc[recent_train_mask, "target_bin"].astype(np.int8).values, make_main_weights(train_df.loc[recent_train_mask, "train_target_raw"].values),
        train_df.loc[recent_val_mask, feature_cols], train_df.loc[recent_val_mask, "target_bin"].astype(np.int8).values, make_main_weights(train_df.loc[recent_val_mask, "train_target_raw"].values),
        cat_cols, params_recent, logger,
    )

    # SUSPICIOUS
    logger.info("fit SUSPICIOUS")
    y_susp = (raw_target != -1).astype(np.int8)
    w_susp = np.where(raw_target != -1, 6.0, 1.2).astype(np.float32)
    params_susp = base_catboost_params(cfg)
    model_susp, best_iter_susp, ap_susp, used_params_susp = fit_catboost_with_holdout(
        X_all.loc[~val_mask], y_susp[~val_mask], w_susp[~val_mask],
        X_all.loc[val_mask], y_susp[val_mask], w_susp[val_mask],
        cat_cols, params_susp, logger,
    )

    # RED|SUSPICIOUS (red vs yellow)
    logger.info("fit RED|SUSP")
    labeled_mask = train_df["train_target_raw"].values != -1
    labeled_train_mask = labeled_mask & (~val_mask)
    labeled_val_mask = labeled_mask & val_mask
    y_rg = train_df.loc[labeled_mask, "target_bin"].astype(np.int8).values
    raw_rg_target = train_df.loc[labeled_mask, "train_target_raw"].values
    w_rg = make_rg_weights(raw_rg_target)
    params_rg = base_catboost_params(cfg)
    model_rg, best_iter_rg, ap_rg, used_params_rg = fit_catboost_with_holdout(
        train_df.loc[labeled_train_mask, feature_cols], train_df.loc[labeled_train_mask, "target_bin"].astype(np.int8).values, make_rg_weights(train_df.loc[labeled_train_mask, "train_target_raw"].values),
        train_df.loc[labeled_val_mask, feature_cols], train_df.loc[labeled_val_mask, "target_bin"].astype(np.int8).values, make_rg_weights(train_df.loc[labeled_val_mask, "train_target_raw"].values),
        cat_cols, params_rg, logger,
    )

    # Validation predictions and blend search
    X_val = train_df.loc[val_mask, feature_cols]
    y_val = train_df.loc[val_mask, "target_bin"].astype(np.int8).values
    val_pool = Pool(X_val, y_val, cat_features=cat_cols)

    pred_main_val = model_main.predict(val_pool, prediction_type="RawFormulaVal")
    pred_recent_val = model_recent.predict(val_pool, prediction_type="RawFormulaVal")
    pred_susp_val = model_susp.predict(val_pool, prediction_type="RawFormulaVal")
    pred_rg_val = model_rg.predict(val_pool, prediction_type="RawFormulaVal")
    pred_prod_val = _logit(_sigmoid(pred_susp_val) * _sigmoid(pred_rg_val))

    best_w, best_ap = grid_search_blend(y_val, pred_main_val, pred_recent_val, pred_prod_val)
    w_m, w_r, w_p = best_w
    pred_blend_val = w_m * pred_main_val + w_r * pred_recent_val + w_p * pred_prod_val

    logger.info(f"MAIN   val PR-AUC = {safe_ap(y_val, pred_main_val):.6f}")
    logger.info(f"RECENT val PR-AUC = {safe_ap(y_val, pred_recent_val):.6f}")
    logger.info(f"SUSP   val PR-AUC = {safe_ap(y_val, pred_susp_val):.6f}")
    logger.info(f"RG     val PR-AUC = {safe_ap(y_val, pred_rg_val):.6f}")
    logger.info(f"PROD   val PR-AUC = {safe_ap(y_val, pred_prod_val):.6f}")
    logger.info(f"BLEND  val PR-AUC = {best_ap:.6f} weights={best_w}")

    weekly_main = val_weekly_report(train_df.loc[val_mask], y_val, pred_main_val, logger, "MAIN")
    weekly_blend = val_weekly_report(train_df.loc[val_mask], y_val, pred_blend_val, logger, "BLEND")

    # Pseudo-label PRETEST using teacher models from holdout stage.
    pseudo_df = pd.DataFrame()
    pseudo_stats: Dict[str, object] = {"used": False, "reason": "disabled"}
    if cfg.use_pretest_pseudo:
        pseudo_df, pseudo_stats = select_pretest_pseudo(
            pretest_df, feature_cols, cat_cols,
            model_main, model_recent, model_susp, model_rg,
            best_w, cfg, logger,
        )
    save_json(cfg.out_dir / "pseudo_stats.json", pseudo_stats)

    # Final refit
    if cfg.retrain_on_full:
        logger.info("refit full MAIN")
        X_main_full = train_df[feature_cols].copy()
        y_main_full = train_df["target_bin"].astype(np.int8).values.copy()
        w_main_full = make_main_weights(train_df["train_target_raw"].values)
        if len(pseudo_df) > 0:
            X_main_full = pd.concat([X_main_full, pseudo_df[feature_cols]], axis=0, ignore_index=True)
            y_main_full = np.concatenate([y_main_full, pseudo_df["pseudo_label"].astype(np.int8).values])
            w_main_full = np.concatenate([w_main_full, pseudo_df["pseudo_weight"].astype(np.float32).values])
        model_main_final = refit_full_catboost(X_main_full, y_main_full, w_main_full, cat_cols, used_params_main, best_iter_main)

        logger.info("refit full RECENT")
        X_recent_full = train_df.loc[recent_mask, feature_cols].copy()
        y_recent_full = train_df.loc[recent_mask, "target_bin"].astype(np.int8).values.copy()
        w_recent_full = make_main_weights(train_df.loc[recent_mask, "train_target_raw"].values)
        if len(pseudo_df) > 0:
            X_recent_full = pd.concat([X_recent_full, pseudo_df[feature_cols]], axis=0, ignore_index=True)
            y_recent_full = np.concatenate([y_recent_full, pseudo_df["pseudo_label"].astype(np.int8).values])
            w_recent_full = np.concatenate([w_recent_full, pseudo_df["pseudo_weight"].astype(np.float32).values])
        model_recent_final = refit_full_catboost(X_recent_full, y_recent_full, w_recent_full, cat_cols, used_params_recent, best_iter_recent)

        logger.info("refit full SUSP")
        model_susp_final = refit_full_catboost(X_all, y_susp, w_susp, cat_cols, used_params_susp, best_iter_susp)

        logger.info("refit full RG")
        model_rg_final = refit_full_catboost(train_df.loc[labeled_mask, feature_cols], y_rg, w_rg, cat_cols, used_params_rg, best_iter_rg)
    else:
        model_main_final = model_main
        model_recent_final = model_recent
        model_susp_final = model_susp
        model_rg_final = model_rg

    # Save final models only
    model_main_final.save_model(str(cfg.out_dir / "models" / "main.cbm"))
    model_recent_final.save_model(str(cfg.out_dir / "models" / "recent.cbm"))
    model_susp_final.save_model(str(cfg.out_dir / "models" / "suspicious.cbm"))
    model_rg_final.save_model(str(cfg.out_dir / "models" / "red_vs_yellow.cbm"))

    # Inference
    logger.info("predict test")
    X_test = test_df[feature_cols]
    test_pool = Pool(X_test, cat_features=cat_cols)

    test_pred_main = model_main_final.predict(test_pool, prediction_type="RawFormulaVal")
    test_pred_recent = model_recent_final.predict(test_pool, prediction_type="RawFormulaVal")
    test_pred_susp = model_susp_final.predict(test_pool, prediction_type="RawFormulaVal")
    test_pred_rg = model_rg_final.predict(test_pool, prediction_type="RawFormulaVal")
    test_pred_prod = _logit(_sigmoid(test_pred_susp) * _sigmoid(test_pred_rg))
    test_pred_blend = w_m * test_pred_main + w_r * test_pred_recent + w_p * test_pred_prod

    pred_df = pd.DataFrame({"event_id": test_df["event_id"].values, "predict": test_pred_blend})
    sample_submit = pd.read_csv(cfg.data_dir / "sample_submit.csv")
    submission = sample_submit[["event_id"]].merge(pred_df, on="event_id", how="left")
    missing = int(submission["predict"].isna().sum())
    if missing != 0:
        raise RuntimeError(f"Missing predictions for {missing} test rows")
    submission.to_csv(cfg.out_dir / "submission.csv", index=False)
    logger.info(f"saved -> {cfg.out_dir / 'submission.csv'}")

    run_info = {
        "cfg": asdict(cfg),
        "n_train": int(len(train_df)),
        "n_pretest": int(len(pretest_df)),
        "n_test": int(len(test_df)),
        "n_features": int(len(feature_cols)),
        "n_cat": int(len(cat_cols)),
        "n_num": int(len(num_cols)),
        "ap_main": float(ap_main),
        "ap_recent": float(ap_recent),
        "ap_susp": float(ap_susp),
        "ap_rg": float(ap_rg),
        "ap_blend": float(best_ap),
        "blend_weights": best_w,
        "weekly_main": weekly_main,
        "weekly_blend": weekly_blend,
        "pseudo_stats": pseudo_stats,
        "models": {
            "main": str(cfg.out_dir / "models" / "main.cbm"),
            "recent": str(cfg.out_dir / "models" / "recent.cbm"),
            "suspicious": str(cfg.out_dir / "models" / "suspicious.cbm"),
            "red_vs_yellow": str(cfg.out_dir / "models" / "red_vs_yellow.cbm"),
        },
        "submission": str(cfg.out_dir / "submission.csv"),
    }
    save_json(cfg.out_dir / "run_info.json", run_info)

    # Optional cleanup of prior tables as well
    if cfg.cleanup_temp:
        for key_name in PRIOR_COL_DEFS.keys():
            p = cfg.cache_dir / f"prior_{key_name}.parquet"
            try:
                p.unlink(missing_ok=True)
            except Exception:
                pass

    logger.info("done")


def main() -> None:
    cfg = parse_args()
    run_pipeline(cfg)


if __name__ == "__main__":
    main()
