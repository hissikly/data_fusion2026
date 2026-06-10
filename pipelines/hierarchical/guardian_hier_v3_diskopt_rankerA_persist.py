#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hierarchical CatBoost pipeline for Data Fusion Contest 2026 / Task 1 "Страж".

Pragmatic design goals
----------------------
- Keep feature engineering causal and memory-safe on 100 GiB RAM.
- Deduplicate PRETEST/TEST with TEST priority before feature building.
- Use PRETRAIN as history, TRAIN as supervised period, PRETEST only for cautious pseudo-labeling.
- Train heads sequentially and refit/save models one-by-one to avoid OOM / Killed runs.
- Save only the important artifacts under /tmp (submission, logs, model files, run_info).

Architecture
------------
MAIN_GLOBAL        : red vs rest
RECENT_SHIFT       : red vs rest, more focus on recent regime
SUSP_BEHAVIOR      : suspicious (red+yellow) vs green, behavior-centric
SUSP_DEVICE        : suspicious (red+yellow) vs green, device/telemetry-centric
RG_HIGH_SUSP       : red vs yellow on late/high-susp subset
MAIN_HARD          : red vs hard negatives
YELLOW_SUPPRESSOR  : yellow vs hard greens

Final score
-----------
MAIN      = blend(main_global, main_hard)
SUSP      = 0.65 * susp_behavior + 0.35 * susp_device
PROD      = logit(sigmoid(SUSP) * sigmoid(RG))
ANTI_YEL  = logit(sigmoid(SUSP) * (1 - sigmoid(RG)))
FINAL     = a * MAIN + b * RECENT + c * PROD - d * ANTI_YEL - e * YSUP + f * MAIN * sigmoid(SUSP)

Notes
-----
This script intentionally keeps one strict time holdout for tuning / blend search.
A fully leakage-free offline setup with fold-specific priors is possible, but is notably heavier.
For stability and runtime, this implementation keeps global priors plus late-train priors.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import polars as pl
from catboost import CatBoostClassifier, CatBoostRanker, Pool
from sklearn.metrics import average_precision_score


# =========================
# Config
# =========================

@dataclass
class CFG:
    data_dir: Path = Path("guardian_data")
    cache_dir: Path = Path("/tmp/guardian_cache_hier_v3")
    out_dir: Path = Path("/tmp/out_guardian_hier_v3")
    seed: int = 42
    use_gpu: bool = True
    devices: str = "0"

    neg_sample_mod_recent: int = 10
    neg_sample_mod_old: int = 30
    neg_sample_border: str = "2025-04-01 00:00:00"

    val_start: str = "2025-05-01 00:00:00"
    recent_border: str = "2025-02-01 00:00:00"
    late_prior_start: str = "2025-03-15 00:00:00"
    rg_recent_days: int = 75

    rolling_hours: int = 48
    feature_customer_shards: int = 12
    force_rebuild_features: bool = False
    force_rebuild_priors: bool = False
    add_priors: bool = True

    iterations: int = 14000
    learning_rate: float = 0.03
    depth: int = 10
    l2_leaf_reg: float = 8.0
    random_strength: float = 0.5
    border_count: int = 128
    od_wait: int = 600

    use_pretest_pseudo: bool = True
    pseudo_pos_quantile: float = 0.9990
    pseudo_neg_quantile: float = 0.02
    pseudo_susp_pos_quantile: float = 0.992
    pseudo_susp_neg_quantile: float = 0.05
    pseudo_rg_pos_quantile: float = 0.68
    pseudo_pos_min_prob: float = 0.94
    pseudo_neg_max_prob: float = 0.015
    pseudo_susp_pos_min_prob: float = 0.78
    pseudo_susp_neg_max_prob: float = 0.10
    pseudo_rg_pos_min_prob: float = 0.58
    pseudo_main_pos_quantile: float = 0.9985
    pseudo_main_pos_min_prob: float = 0.90
    pseudo_pos_weight: float = 0.08
    pseudo_neg_weight: float = 0.03
    pseudo_max_pos: int = 1000
    pseudo_max_neg: int = 50000
    pseudo_recent_days: int = 21

    task_ensemble_size: int = 2
    hard_green_quantile: float = 0.995
    hard_green_quantile_susp: float = 0.995
    rg_high_susp_quantile: float = 0.86
    hard_green_max_ratio: int = 10
    ysup_green_max_ratio: int = 12

    use_ranker: bool = True
    ranker_iterations: int = 2600
    ranker_learning_rate: float = 0.045
    ranker_depth: int = 6
    ranker_l2_leaf_reg: float = 8.0
    ranker_border_count: int = 32
    ranker_od_wait: int = 250
    ranker_top_frac_default: float = 0.18
    ranker_train_green_per_10_red: int = 2
    ranker_min_green: int = 2500
    ranker_pairs_per_red_yellow: int = 2
    ranker_pairs_per_red_green: int = 1
    ranker_pairs_per_yellow_green: int = 1

    retrain_on_full: bool = True
    cleanup_temp: bool = False
    save_part_features: bool = True
    predict_batch_size: int = 100_000


# =========================
# Schema / features
# =========================

BASE_COLS = [
    "customer_id", "event_id", "event_dttm", "event_type_nm", "event_desc",
    "channel_indicator_type", "channel_indicator_sub_type", "operaton_amt", "currency_iso_cd",
    "mcc_code", "pos_cd", "accept_language", "browser_language", "timezone", "session_id",
    "operating_system_type", "battery", "device_system_version", "screen_size", "developer_tools",
    "phone_voip_call_state", "web_rdp_connection", "compromised",
]

BASE_CAT_FEATURES = [
    "customer_id", "event_type_nm", "event_desc", "channel_indicator_type",
    "channel_indicator_sub_type", "currency_iso_cd", "mcc_code_i", "pos_cd",
    "timezone", "operating_system_type", "phone_voip_call_state", "web_rdp_connection",
    "developer_tools_i", "compromised_i", "session_id",
    "accept_lang_code", "browser_lang_code", "accept_browser_pair",
    "pair_desc_subtype", "pair_desc_mcc", "pair_desc_hour", "pair_subtype_tz", "pair_subtype_os",
    "pair_desc_devflag",
    "desc_transition_key", "subtype_transition_key", "device_transition_key",
    "device_signature", "hour_bucket",
]

FINAL_FEATURE_COLS = [
    *BASE_CAT_FEATURES,
    "amt", "amt_log_abs", "amt_is_negative", "hour", "weekday", "day", "month",
    "is_weekend", "event_day_number", "battery_pct", "os_ver_major", "screen_w",
    "screen_h", "screen_pixels", "screen_ratio",
    "is_amt_null", "is_mcc_null", "is_pos_null", "is_timezone_null", "is_session_null",
    "is_os_null", "is_battery_null", "is_screen_null", "is_devtools_null", "is_compromised_null",
    "is_accept_lang_null", "is_browser_lang_null",
    "null_fields_cnt", "is_devtools_on", "is_compromised_nonzero", "is_rdp_on", "is_voip_on",
    "accept_browser_match", "accept_browser_both_missing", "device_risk_flags_cur",
    "cust_prev_events", "cust_prev_amt_mean", "cust_prev_amt_std", "sec_since_prev_event",
    "amt_delta_prev", "cnt_prev_same_type", "cnt_prev_same_desc", "cnt_prev_same_mcc",
    "cnt_prev_same_subtype", "cnt_prev_same_session", "cnt_prev_same_device_signature",
    "sec_since_prev_same_type", "sec_since_prev_same_desc", "sec_since_prev_same_subtype",
    "sec_since_prev_same_session", "sec_since_prev_same_mcc", "sec_since_prev_same_device_signature",
    "events_before_today",
    "prev_desc", "prev_subtype", "prev_mcc", "prev_device_signature",
    "cnt_prev_same_desc_transition", "cnt_prev_same_subtype_transition", "cnt_prev_same_device_transition",
    "sec_since_prev_same_desc_transition", "sec_since_prev_same_subtype_transition",
    "sec_since_prev_same_device_transition",
    "channel_switch_from_prev", "session_change_from_prev", "timezone_change_from_prev",
    "screen_change_from_prev", "os_change_from_prev", "device_signature_change_from_prev",
    "amount_spike_vs_prev",
    "missing_signature", "prev_missing_signature", "missing_switch_from_prev",
    "is_missing_signature_new", "fields_became_missing_cnt", "fields_became_present_cnt",
    "events_cnt_15m", "events_cnt_2h", "events_cnt_12h", "events_cnt_48h", "events_cnt_7d", "events_cnt_30d",
    "amt_sum_15m", "amt_sum_2h", "amt_sum_12h", "amt_sum_48h", "amt_sum_7d", "amt_sum_30d",
    "amt_mean_15m", "amt_mean_2h", "amt_mean_12h", "amt_mean_48h", "amt_mean_7d", "amt_mean_30d",
    "amt_std_48h", "amt_ratio_to_mean_48h", "amt_zscore_48h", "amt_ratio_to_mean_30d",
    "gaps_lt_5m_48h", "gaps_lt_15m_48h", "channel_switch_cnt_48h", "session_switch_cnt_48h",
    "risk_flags_cnt_48h", "risk_flags_cnt_7d", "risk_flags_cnt_30d",
    "devtools_cnt_48h", "rdp_cnt_48h", "voip_cnt_48h", "compromised_cnt_48h",
    "cnt_48h_same_desc", "cnt_48h_same_type", "cnt_48h_same_subtype", "cnt_48h_same_session", "cnt_48h_same_mcc",
    "is_new_desc_48h", "is_new_type_48h", "is_new_subtype_48h", "is_new_session_48h", "is_new_mcc_48h",
    "is_new_desc_all", "is_new_subtype_all", "is_new_session_all", "is_new_mcc_all",
    "cnt_2h_to_48h_ratio", "cnt_48h_to_7d_ratio", "cnt_48h_to_30d_ratio",
    "amt_mean_12h_to_7d_ratio", "amt_mean_48h_to_prev_mean", "amt_mean_48h_to_30d_ratio",
    "risk_48h_to_7d_ratio", "risk_48h_to_30d_ratio",
]

CAT_COLS = BASE_CAT_FEATURES + [
    "missing_signature", "prev_missing_signature", "prev_desc", "prev_subtype",
    "prev_mcc", "prev_device_signature",
]

DROP_FEATURES = {
    # high-cardinality raw context that is mostly represented through priors / counts
    "pair_desc_subtype", "pair_desc_mcc", "pair_desc_hour", "pair_subtype_tz", "pair_subtype_os",
    "pair_desc_devflag", "desc_transition_key", "subtype_transition_key", "device_transition_key",
    "prev_desc", "prev_subtype", "prev_mcc", "prev_device_signature",
    # expensive raw signatures; keep deltas instead
    "missing_signature", "prev_missing_signature",
    # weaker raw sums / means where contrasts are usually stronger
    "amt_sum_2h", "amt_sum_12h", "amt_sum_7d",
    "amt_mean_2h", "amt_mean_12h", "amt_mean_7d",
    "events_cnt_2h", "events_cnt_12h",
    # redundant smaller flags
    "devtools_cnt_48h", "rdp_cnt_48h", "voip_cnt_48h", "compromised_cnt_48h",
}

DROP_PREFIXES = [
    "prior_pair_desc_mcc_full_",
    "prior_pair_desc_mcc_late_",
    "prior_pair_desc_hour_full_",
    "prior_pair_desc_hour_late_",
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
    "pair_desc_subtype": pl.struct([
        pl.col("event_desc").cast(pl.Int32, strict=False).fill_null(-1),
        pl.col("channel_indicator_sub_type").cast(pl.Int16, strict=False).fill_null(-1),
    ]).hash(seed=4242).alias("pair_desc_subtype"),
    "pair_desc_mcc": pl.struct([
        pl.col("event_desc").cast(pl.Int32, strict=False).fill_null(-1),
        pl.col("mcc_code").cast(pl.Int32, strict=False).fill_null(-1),
    ]).hash(seed=4243).alias("pair_desc_mcc"),
    "pair_desc_hour": pl.struct([
        pl.col("event_desc").cast(pl.Int32, strict=False).fill_null(-1),
        pl.col("event_dttm").str.strptime(pl.Datetime, format="%Y-%m-%d %H:%M:%S", strict=False).dt.hour().cast(pl.Int16),
    ]).hash(seed=4244).alias("pair_desc_hour"),
    "pair_subtype_tz": pl.struct([
        pl.col("channel_indicator_sub_type").cast(pl.Int16, strict=False).fill_null(-1),
        pl.col("timezone").cast(pl.Int32, strict=False).fill_null(-1),
    ]).hash(seed=4245).alias("pair_subtype_tz"),
    "pair_subtype_os": pl.struct([
        pl.col("channel_indicator_sub_type").cast(pl.Int16, strict=False).fill_null(-1),
        pl.col("operating_system_type").cast(pl.Int16, strict=False).fill_null(-1),
    ]).hash(seed=4246).alias("pair_subtype_os"),
    "pair_desc_devflag": pl.struct([
        pl.col("event_desc").cast(pl.Int32, strict=False).fill_null(-1),
        pl.col("developer_tools").cast(pl.Int8, strict=False).fill_null(-1),
        pl.col("compromised").cast(pl.Int8, strict=False).fill_null(-1),
        pl.col("web_rdp_connection").cast(pl.Int8, strict=False).fill_null(-1),
    ]).hash(seed=4247).alias("pair_desc_devflag"),
}


# =========================
# CLI / util
# =========================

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
    p.add_argument("--late-prior-start", type=str, default=CFG.late_prior_start)
    p.add_argument("--rg-recent-days", type=int, default=CFG.rg_recent_days)
    p.add_argument("--rolling-hours", type=int, default=CFG.rolling_hours)
    p.add_argument("--feature-customer-shards", type=int, default=CFG.feature_customer_shards)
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
    p.add_argument("--pseudo-recent-days", type=int, default=CFG.pseudo_recent_days)
    p.add_argument("--task-ensemble-size", type=int, default=CFG.task_ensemble_size)
    p.add_argument("--predict-batch-size", type=int, default=CFG.predict_batch_size)
    p.add_argument("--no-ranker", action="store_true")
    p.add_argument("--ranker-iterations", type=int, default=CFG.ranker_iterations)
    p.add_argument("--ranker-learning-rate", type=float, default=CFG.ranker_learning_rate)
    p.add_argument("--ranker-depth", type=int, default=CFG.ranker_depth)
    p.add_argument("--ranker-top-frac-default", type=float, default=CFG.ranker_top_frac_default)
    p.add_argument("--ranker-train-green-per-10-red", type=int, default=CFG.ranker_train_green_per_10_red)
    p.add_argument("--retrain-on-full", action="store_true")
    p.add_argument("--keep-temp", action="store_true")  # backward compat: same as default persistent cache
    p.add_argument("--cleanup-temp", action="store_true")
    p.add_argument("--save-part-features", action="store_true")  # backward compat
    p.add_argument("--drop-part-features", action="store_true")
    args = p.parse_args()

    cleanup_temp = bool(args.cleanup_temp and (not args.keep_temp))
    save_part_features = bool((not args.drop_part_features) or args.save_part_features)

    return CFG(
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
        late_prior_start=args.late_prior_start,
        rg_recent_days=args.rg_recent_days,
        rolling_hours=args.rolling_hours,
        feature_customer_shards=max(1, args.feature_customer_shards),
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
        pseudo_recent_days=args.pseudo_recent_days,
        task_ensemble_size=args.task_ensemble_size,
        predict_batch_size=args.predict_batch_size,
        use_ranker=not args.no_ranker,
        ranker_iterations=args.ranker_iterations,
        ranker_learning_rate=args.ranker_learning_rate,
        ranker_depth=args.ranker_depth,
        ranker_top_frac_default=float(args.ranker_top_frac_default),
        ranker_train_green_per_10_red=max(0, int(args.ranker_train_green_per_10_red)),
        retrain_on_full=args.retrain_on_full,
        cleanup_temp=cleanup_temp,
        save_part_features=save_part_features,
    )


def setup_logging(out_dir: Path) -> logging.Logger:
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("guardian_hier_v3")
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
    if isinstance(obj, (np.integer, np.int64, np.int32, np.int16, np.int8)):
        return int(obj)
    if isinstance(obj, (np.floating, np.float32, np.float64)):
        return float(obj)
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


def save_json(path: Path, payload: dict) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, default=json_default)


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


# =========================
# CatBoost params
# =========================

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
        params.update({
            "task_type": "GPU",
            "devices": cfg.devices,
            "boosting_type": "Plain",
            "gpu_ram_part": 0.72,
            "gpu_cat_features_storage": "CpuPinnedMemory",
        })
    else:
        params.update({
            "task_type": "CPU",
            "thread_count": max(1, (os.cpu_count() or 8) - 1),
            "used_ram_limit": "24gb",
        })
    return params


def task_catboost_params(cfg: CFG, task_name: str, variant_idx: int = 0) -> Dict[str, object]:
    p = base_catboost_params(cfg).copy()
    p["random_seed"] = int(cfg.seed) + 101 * variant_idx

    if task_name == "MAIN":
        p.update({
            "depth": 10 if variant_idx == 0 else 8,
            "learning_rate": 0.03 if variant_idx == 0 else 0.027,
            "iterations": 11000 if variant_idx == 0 else 8000,
            "od_wait": 420,
            "border_count": 96,
            "l2_leaf_reg": 8.0 if variant_idx == 0 else 12.0,
            "random_strength": 0.5 if variant_idx == 0 else 0.85,
            "subsample": 0.8 if variant_idx == 0 else 0.9,
        })
    elif task_name == "RECENT":
        p.update({
            "depth": 8 if variant_idx == 0 else 7,
            "learning_rate": 0.04 if variant_idx == 0 else 0.05,
            "iterations": 3500 if variant_idx == 0 else 2200,
            "od_wait": 180 if variant_idx == 0 else 140,
            "border_count": 64,
            "l2_leaf_reg": 10.0 if variant_idx == 0 else 14.0,
            "random_strength": 0.7 if variant_idx == 0 else 1.0,
            "subsample": 0.85 if variant_idx == 0 else 0.95,
        })
    elif task_name == "SUSP_BEHAVIOR":
        p.update({
            "depth": 7 if variant_idx == 0 else 6,
            "learning_rate": 0.05 if variant_idx == 0 else 0.06,
            "iterations": 3200 if variant_idx == 0 else 1800,
            "od_wait": 160 if variant_idx == 0 else 120,
            "border_count": 48,
            "l2_leaf_reg": 14.0 if variant_idx == 0 else 18.0,
            "random_strength": 0.9 if variant_idx == 0 else 1.2,
            "subsample": 0.85 if variant_idx == 0 else 0.95,
        })
    elif task_name == "SUSP_DEVICE":
        p.update({
            "depth": 7 if variant_idx == 0 else 6,
            "learning_rate": 0.05 if variant_idx == 0 else 0.06,
            "iterations": 2600 if variant_idx == 0 else 1600,
            "od_wait": 150 if variant_idx == 0 else 110,
            "border_count": 48,
            "l2_leaf_reg": 12.0 if variant_idx == 0 else 16.0,
            "random_strength": 0.8 if variant_idx == 0 else 1.1,
            "subsample": 0.85 if variant_idx == 0 else 0.95,
        })
    elif task_name == "RG_HIGH_SUSP":
        p.update({
            "depth": 7 if variant_idx == 0 else 6,
            "learning_rate": 0.05 if variant_idx == 0 else 0.06,
            "iterations": 1800 if variant_idx == 0 else 1200,
            "od_wait": 140 if variant_idx == 0 else 100,
            "border_count": 48,
            "l2_leaf_reg": 10.0 if variant_idx == 0 else 14.0,
            "random_strength": 0.7 if variant_idx == 0 else 1.0,
            "subsample": 0.85 if variant_idx == 0 else 0.95,
        })
    elif task_name == "MAIN_HARD":
        p.update({
            "depth": 7 if variant_idx == 0 else 6,
            "learning_rate": 0.05 if variant_idx == 0 else 0.06,
            "iterations": 1700 if variant_idx == 0 else 1100,
            "od_wait": 120 if variant_idx == 0 else 90,
            "border_count": 48,
            "l2_leaf_reg": 12.0 if variant_idx == 0 else 16.0,
            "random_strength": 0.9 if variant_idx == 0 else 1.2,
            "subsample": 0.85 if variant_idx == 0 else 0.95,
        })
    elif task_name == "YELLOW_SUPPRESSOR":
        p.update({
            "depth": 6 if variant_idx == 0 else 5,
            "learning_rate": 0.06 if variant_idx == 0 else 0.07,
            "iterations": 1200 if variant_idx == 0 else 800,
            "od_wait": 100 if variant_idx == 0 else 80,
            "border_count": 48,
            "l2_leaf_reg": 12.0 if variant_idx == 0 else 16.0,
            "random_strength": 1.0 if variant_idx == 0 else 1.3,
            "subsample": 0.9 if variant_idx == 0 else 0.95,
        })
    return p


# =========================
# Data loading / priors
# =========================

def _load_labels(cfg: CFG) -> Tuple[pl.LazyFrame, pl.DataFrame]:
    labels_path = cfg.data_dir / "train_labels.parquet"
    return pl.scan_parquet(labels_path), pl.read_parquet(labels_path)


def _prepare_pretest_test_union(cfg: CFG, custs_lf: pl.LazyFrame) -> pl.LazyFrame:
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
    # TEST priority on duplicated event_id; this matches the admin notes.
    union_lf = union_lf.sort(["event_id", "period_priority"]).unique(subset=["event_id"], keep="last")
    return union_lf.drop("period_priority")


def _period_frames_for_part(
    cfg: CFG,
    part_id: int,
    shard_id: int | None = None,
    n_shards: int | None = None,
) -> pl.LazyFrame:
    if shard_id is not None:
        if n_shards is None or n_shards < 1:
            raise ValueError("n_shards must be >= 1 when shard_id is used")
        cust_filter = (pl.col("customer_id").hash(seed=cfg.seed) % n_shards) == shard_id
    else:
        cust_filter = pl.lit(True)

    custs_lf = (
        pl.scan_parquet(cfg.data_dir / f"pretrain_part_{part_id}.parquet")
        .filter(cust_filter)
        .select("customer_id")
        .unique()
    )

    pretrain_lf = (
        pl.scan_parquet(cfg.data_dir / f"pretrain_part_{part_id}.parquet")
        .filter(cust_filter)
        .select(BASE_COLS)
        .with_columns(pl.lit("pretrain").alias("period"))
    )
    train_lf = (
        pl.scan_parquet(cfg.data_dir / f"train_part_{part_id}.parquet")
        .filter(cust_filter)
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
    sort_cols_left = list(by) + [left_on] if isinstance(by, (list, tuple)) else [by, left_on]
    sort_cols_right = list(by) + [right_on] if isinstance(by, (list, tuple)) else [by, right_on]
    return (
        base_lf.sort(sort_cols_left)
        .join_asof(
            hist_lf.sort(sort_cols_right),
            left_on=left_on,
            right_on=right_on,
            by=by,
            strategy="backward",
        )
    )


def _lang_norm_expr(col_name: str, out_name: str) -> pl.Expr:
    raw = pl.col(col_name).cast(pl.Utf8, strict=False).str.to_lowercase()
    return (
        pl.when(raw.is_null() | (raw == "") | (raw == "not available"))
          .then(pl.lit("na"))
          .when(raw.str.contains("not available") | raw.str.contains("iframed") | raw.str.contains("systemlanguage"))
          .then(pl.lit("weird"))
          .otherwise(raw.str.extract(r"([a-z]{2})", 1).fill_null("other"))
          .alias(out_name)
    )


def _add_rolling_windows_block(lf: pl.LazyFrame, cfg: CFG) -> pl.LazyFrame:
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
        pl.col("device_risk_flags_cur").cum_sum().over("customer_id").cast(pl.Int32).alias("risk_flags_cum_inc"),
    ])

    window_specs = [("15m", None, 15), ("2h", 2, None), ("12h", 12, None), ("48h", cfg.rolling_hours, None), ("7d", 24 * 7, None), ("30d", 24 * 30, None)]
    base_hist_cols = [
        "cust_cnt_inc", "cust_amt_cum_inc", "cust_amt_sq_cum_inc",
        "gap5_cum_inc", "gap15_cum_inc",
        "channel_switch_cum_inc", "session_switch_cum_inc",
        "risk_flags_cum_inc", "devtools_cum_inc", "rdp_cum_inc", "voip_cum_inc", "compromised_cum_inc",
    ]

    for suffix, hours, minutes in window_specs:
        start_col = f"window_start_{suffix}"
        hist_ts_col = f"hist_ts_{suffix}"

        if minutes is not None:
            lf = lf.with_columns((pl.col("event_ts") - pl.duration(minutes=minutes)).alias(start_col))
        else:
            lf = lf.with_columns((pl.col("event_ts") - pl.duration(hours=hours)).alias(start_col))

        hist = lf.select(
            ["customer_id", pl.col("event_ts").alias(hist_ts_col)]
            + [pl.col(c).alias(f"{c}_cut_{suffix}") for c in base_hist_cols]
        )
        lf = _attach_asof_cutoff(lf, hist, left_on=start_col, right_on=hist_ts_col, by="customer_id")

        lf = lf.with_columns([
            (pl.col("cust_cnt_inc") - 1 - pl.col(f"cust_cnt_inc_cut_{suffix}").fill_null(0)).clip(lower_bound=0).cast(pl.Int32).alias(f"events_cnt_{suffix}"),
            ((pl.col("cust_amt_cum_inc") - pl.col("amt")) - pl.col(f"cust_amt_cum_inc_cut_{suffix}").fill_null(0.0)).cast(pl.Float32).alias(f"amt_sum_{suffix}"),
            (pl.col("risk_flags_cum_inc") - pl.col("device_risk_flags_cur") - pl.col(f"risk_flags_cum_inc_cut_{suffix}").fill_null(0)).clip(lower_bound=0).cast(pl.Int32).alias(f"risk_flags_cnt_{suffix}"),
        ])
        lf = lf.with_columns([
            pl.when(pl.col(f"events_cnt_{suffix}") > 0)
              .then(pl.col(f"amt_sum_{suffix}") / pl.col(f"events_cnt_{suffix}"))
              .otherwise(0.0)
              .cast(pl.Float32)
              .alias(f"amt_mean_{suffix}"),
        ])

        if suffix == "48h":
            lf = lf.with_columns([
                ((pl.col("cust_amt_sq_cum_inc") - pl.col("amt") * pl.col("amt")) - pl.col(f"cust_amt_sq_cum_inc_cut_{suffix}").fill_null(0.0)).cast(pl.Float32).alias("amt_sq_sum_48h"),
                (pl.col("gap5_cum_inc") - pl.col("is_gap_lt_5m") - pl.col(f"gap5_cum_inc_cut_{suffix}").fill_null(0)).clip(lower_bound=0).cast(pl.Int32).alias("gaps_lt_5m_48h"),
                (pl.col("gap15_cum_inc") - pl.col("is_gap_lt_15m") - pl.col(f"gap15_cum_inc_cut_{suffix}").fill_null(0)).clip(lower_bound=0).cast(pl.Int32).alias("gaps_lt_15m_48h"),
                (pl.col("channel_switch_cum_inc") - pl.col("channel_switch_from_prev") - pl.col(f"channel_switch_cum_inc_cut_{suffix}").fill_null(0)).clip(lower_bound=0).cast(pl.Int32).alias("channel_switch_cnt_48h"),
                (pl.col("session_switch_cum_inc") - pl.col("session_change_from_prev") - pl.col(f"session_switch_cum_inc_cut_{suffix}").fill_null(0)).clip(lower_bound=0).cast(pl.Int32).alias("session_switch_cnt_48h"),
                (pl.col("devtools_cum_inc") - pl.col("is_devtools_on") - pl.col(f"devtools_cum_inc_cut_{suffix}").fill_null(0)).clip(lower_bound=0).cast(pl.Int32).alias("devtools_cnt_48h"),
                (pl.col("rdp_cum_inc") - pl.col("is_rdp_on") - pl.col(f"rdp_cum_inc_cut_{suffix}").fill_null(0)).clip(lower_bound=0).cast(pl.Int32).alias("rdp_cnt_48h"),
                (pl.col("voip_cum_inc") - pl.col("is_voip_on") - pl.col(f"voip_cum_inc_cut_{suffix}").fill_null(0)).clip(lower_bound=0).cast(pl.Int32).alias("voip_cnt_48h"),
                (pl.col("compromised_cum_inc") - pl.col("is_compromised_nonzero") - pl.col(f"compromised_cum_inc_cut_{suffix}").fill_null(0)).clip(lower_bound=0).cast(pl.Int32).alias("compromised_cnt_48h"),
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
        pl.when(pl.col("events_cnt_30d") > 0)
          .then(pl.col("amt") / (pl.col("amt_mean_30d").abs() + 1e-3))
          .otherwise(0.0)
          .cast(pl.Float32)
          .alias("amt_ratio_to_mean_30d"),
    ])
    lf = lf.with_columns([
        pl.when(pl.col("events_cnt_48h") > 1)
          .then((pl.col("amt") - pl.col("amt_mean_48h")) / (pl.col("amt_std_48h") + 1e-3))
          .otherwise(0.0)
          .cast(pl.Float32)
          .alias("amt_zscore_48h"),
        (pl.col("events_cnt_2h").cast(pl.Float32) / (pl.col("events_cnt_48h").cast(pl.Float32) + 1.0)).cast(pl.Float32).alias("cnt_2h_to_48h_ratio"),
        (pl.col("events_cnt_48h").cast(pl.Float32) / (pl.col("events_cnt_7d").cast(pl.Float32) + 1.0)).cast(pl.Float32).alias("cnt_48h_to_7d_ratio"),
        (pl.col("events_cnt_48h").cast(pl.Float32) / (pl.col("events_cnt_30d").cast(pl.Float32) + 1.0)).cast(pl.Float32).alias("cnt_48h_to_30d_ratio"),
        (pl.col("amt_mean_12h") / (pl.col("amt_mean_7d").abs() + 1e-3)).cast(pl.Float32).alias("amt_mean_12h_to_7d_ratio"),
        (pl.col("amt_mean_48h") / (pl.col("cust_prev_amt_mean").abs() + 1e-3)).cast(pl.Float32).alias("amt_mean_48h_to_prev_mean"),
        (pl.col("amt_mean_48h") / (pl.col("amt_mean_30d").abs() + 1e-3)).cast(pl.Float32).alias("amt_mean_48h_to_30d_ratio"),
        (pl.col("risk_flags_cnt_48h").cast(pl.Float32) / (pl.col("risk_flags_cnt_7d").cast(pl.Float32) + 1.0)).cast(pl.Float32).alias("risk_48h_to_7d_ratio"),
        (pl.col("risk_flags_cnt_48h").cast(pl.Float32) / (pl.col("risk_flags_cnt_30d").cast(pl.Float32) + 1.0)).cast(pl.Float32).alias("risk_48h_to_30d_ratio"),
    ])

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
            left_on="window_start_48h",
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
    return lf


def build_features_for_part(cfg: CFG, part_id: int, labels_lf: pl.LazyFrame, logger: logging.Logger) -> List[Path]:
    shard_dir = cfg.cache_dir / f"features_part_{part_id}_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    n_shards = max(1, int(cfg.feature_customer_shards))
    out_paths = [shard_dir / f"features_part_{part_id}_shard_{i:02d}.parquet" for i in range(n_shards)]
    if all(p.exists() for p in out_paths) and (not cfg.force_rebuild_features):
        logger.info(f"[part {part_id}] use shard cache -> {shard_dir.name} ({n_shards} shards)")
        return out_paths

    for shard_idx, out_path in enumerate(out_paths):
        if out_path.exists() and (not cfg.force_rebuild_features):
            logger.info(f"[part {part_id}] shard {shard_idx + 1}/{n_shards} use cache -> {out_path.name}")
            continue

        logger.info(f"[part {part_id}] building features shard {shard_idx + 1}/{n_shards}...")
        lf = _period_frames_for_part(cfg, part_id, shard_id=shard_idx, n_shards=n_shards)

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
            "is_accept_lang_null": pl.col("accept_language").is_null().cast(pl.Int8),
            "is_browser_lang_null": pl.col("browser_language").is_null().cast(pl.Int8),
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
                _lang_norm_expr("accept_language", "accept_lang_norm"),
                _lang_norm_expr("browser_language", "browser_lang_norm"),
            ] + [expr.alias(name) for name, expr in raw_null_cols.items()])
            .drop([
                "event_dttm", "operaton_amt", "mcc_code", "battery", "device_system_version",
                "screen_size", "developer_tools", "compromised", "accept_language", "browser_language",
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
            pl.when(pl.col("event_ts").dt.hour() < 6).then(0)
              .when(pl.col("event_ts").dt.hour() < 12).then(1)
              .when(pl.col("event_ts").dt.hour() < 18).then(2)
              .otherwise(3)
              .cast(pl.Int8).alias("hour_bucket"),
            pl.col("event_ts").dt.weekday().cast(pl.Int8).alias("weekday"),
            pl.col("event_ts").dt.day().cast(pl.Int8).alias("day"),
            pl.col("event_ts").dt.month().cast(pl.Int8).alias("month"),
            (pl.col("event_ts").dt.weekday() >= 5).cast(pl.Int8).alias("is_weekend"),
            (pl.col("event_ts").dt.epoch("s") // 86400).cast(pl.Int32).alias("event_day_number"),
            pl.col("amt").abs().log1p().cast(pl.Float32).alias("amt_log_abs"),
            (pl.col("amt") < 0).cast(pl.Int8).alias("amt_is_negative"),
            (pl.col("screen_w").cast(pl.Int32) * pl.col("screen_h").cast(pl.Int32)).cast(pl.Int32).alias("screen_pixels"),
            pl.when((pl.col("screen_h") > 0) & (pl.col("screen_w") > 0))
              .then(pl.col("screen_w").cast(pl.Float32) / pl.col("screen_h").cast(pl.Float32))
              .otherwise(0.0)
              .alias("screen_ratio"),
            pl.struct([pl.col("event_desc"), pl.col("channel_indicator_sub_type")]).hash(seed=4242).alias("pair_desc_subtype"),
            pl.struct([pl.col("event_desc"), pl.col("mcc_code_i")]).hash(seed=4243).alias("pair_desc_mcc"),
            pl.struct([pl.col("channel_indicator_sub_type"), pl.col("timezone")]).hash(seed=4245).alias("pair_subtype_tz"),
            pl.struct([pl.col("channel_indicator_sub_type"), pl.col("operating_system_type")]).hash(seed=4246).alias("pair_subtype_os"),
            pl.struct([
                pl.col("event_desc"),
                (pl.col("developer_tools_i") == 1).cast(pl.Int8),
                (pl.col("compromised_i") > 0).cast(pl.Int8),
                (pl.col("web_rdp_connection") == 1).cast(pl.Int8),
            ]).hash(seed=4247).alias("pair_desc_devflag"),
        ])
        lf = lf.with_columns([
            pl.struct([pl.col("event_desc"), pl.col("hour_bucket")]).hash(seed=4244).alias("pair_desc_hour"),
        ])

        null_flag_cols = [
            "is_amt_null", "is_mcc_null", "is_pos_null", "is_timezone_null", "is_session_null",
            "is_os_null", "is_battery_null", "is_screen_null", "is_devtools_null", "is_compromised_null",
            "is_accept_lang_null", "is_browser_lang_null",
        ]
        lf = lf.with_columns([
            pl.sum_horizontal([pl.col(c) for c in null_flag_cols]).cast(pl.Int16).alias("null_fields_cnt"),
            (pl.col("developer_tools_i") == 1).cast(pl.Int8).alias("is_devtools_on"),
            (pl.col("compromised_i") > 0).cast(pl.Int8).alias("is_compromised_nonzero"),
            (pl.col("web_rdp_connection") == 1).cast(pl.Int8).alias("is_rdp_on"),
            (pl.col("phone_voip_call_state") == 1).cast(pl.Int8).alias("is_voip_on"),
            (pl.col("accept_lang_norm").hash(seed=4248) % pl.lit(2_147_483_647, dtype=pl.UInt64)).cast(pl.Int32).alias("accept_lang_code"),
            (pl.col("browser_lang_norm").hash(seed=4249) % pl.lit(2_147_483_647, dtype=pl.UInt64)).cast(pl.Int32).alias("browser_lang_code"),
            (pl.col("accept_lang_norm") == pl.col("browser_lang_norm")).cast(pl.Int8).alias("accept_browser_match"),
            ((pl.col("accept_lang_norm") == "na") & (pl.col("browser_lang_norm") == "na")).cast(pl.Int8).alias("accept_browser_both_missing"),
            pl.struct([pl.col("accept_lang_norm"), pl.col("browser_lang_norm")]).hash(seed=4250).alias("accept_browser_pair"),
        ])
        lf = lf.with_columns([
            pl.sum_horizontal([
                pl.col("is_devtools_on"), pl.col("is_rdp_on"), pl.col("is_voip_on"), pl.col("is_compromised_nonzero")
            ]).cast(pl.Int8).alias("device_risk_flags_cur"),
            pl.struct([
                pl.col("operating_system_type"), pl.col("os_ver_major"), pl.col("screen_pixels"),
                pl.col("developer_tools_i"), pl.col("compromised_i"), pl.col("accept_lang_norm"), pl.col("browser_lang_norm")
            ]).hash(seed=4251).alias("device_signature"),
        ])

        lf = lf.with_columns([
            (
                pl.col("is_amt_null").cast(pl.Int32)
                + pl.col("is_mcc_null").cast(pl.Int32) * 2
                + pl.col("is_pos_null").cast(pl.Int32) * 4
                + pl.col("is_timezone_null").cast(pl.Int32) * 8
                + pl.col("is_session_null").cast(pl.Int32) * 16
                + pl.col("is_os_null").cast(pl.Int32) * 32
                + pl.col("is_battery_null").cast(pl.Int32) * 64
                + pl.col("is_screen_null").cast(pl.Int32) * 128
                + pl.col("is_devtools_null").cast(pl.Int32) * 256
                + pl.col("is_compromised_null").cast(pl.Int32) * 512
                + pl.col("is_accept_lang_null").cast(pl.Int32) * 1024
                + pl.col("is_browser_lang_null").cast(pl.Int32) * 2048
            ).cast(pl.Int32).alias("missing_signature"),
        ])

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
            pl.col("device_signature").shift(1).over("customer_id").fill_null(-1).cast(pl.Int64).alias("prev_device_signature"),
            pl.col("event_desc").shift(1).over("customer_id").fill_null(-1).cast(pl.Int32).alias("prev_desc"),
            pl.col("channel_indicator_sub_type").shift(1).over("customer_id").fill_null(-1).cast(pl.Int16).alias("prev_subtype"),
            pl.col("mcc_code_i").shift(1).over("customer_id").fill_null(-1).cast(pl.Int32).alias("prev_mcc"),
            pl.col("missing_signature").shift(1).over("customer_id").fill_null(-1).cast(pl.Int32).alias("prev_missing_signature"),
            pl.col("is_session_null").shift(1).over("customer_id").fill_null(0).cast(pl.Int8).alias("prev_is_session_null"),
            pl.col("is_timezone_null").shift(1).over("customer_id").fill_null(0).cast(pl.Int8).alias("prev_is_timezone_null"),
            pl.col("is_battery_null").shift(1).over("customer_id").fill_null(0).cast(pl.Int8).alias("prev_is_battery_null"),
            pl.col("is_screen_null").shift(1).over("customer_id").fill_null(0).cast(pl.Int8).alias("prev_is_screen_null"),
            pl.col("is_os_null").shift(1).over("customer_id").fill_null(0).cast(pl.Int8).alias("prev_is_os_null"),
            (pl.cum_count("event_id").over(["customer_id", "event_type_nm"]) - 1).cast(pl.Int32).alias("cnt_prev_same_type"),
            (pl.cum_count("event_id").over(["customer_id", "event_desc"]) - 1).cast(pl.Int32).alias("cnt_prev_same_desc"),
            (pl.cum_count("event_id").over(["customer_id", "mcc_code_i"]) - 1).cast(pl.Int32).alias("cnt_prev_same_mcc"),
            (pl.cum_count("event_id").over(["customer_id", "channel_indicator_sub_type"]) - 1).cast(pl.Int32).alias("cnt_prev_same_subtype"),
            (pl.cum_count("event_id").over(["customer_id", "session_id"]) - 1).cast(pl.Int32).alias("cnt_prev_same_session"),
            (pl.cum_count("event_id").over(["customer_id", "device_signature"]) - 1).cast(pl.Int32).alias("cnt_prev_same_device_signature"),
            (pl.cum_count("event_id").over(["customer_id", "missing_signature"]) - 1).cast(pl.Int32).alias("cnt_prev_same_missing_signature"),
            pl.col("event_ts").shift(1).over(["customer_id", "event_type_nm"]).alias("prev_same_type_ts"),
            pl.col("event_ts").shift(1).over(["customer_id", "event_desc"]).alias("prev_same_desc_ts"),
            pl.col("event_ts").shift(1).over(["customer_id", "channel_indicator_sub_type"]).alias("prev_same_subtype_ts"),
            pl.col("event_ts").shift(1).over(["customer_id", "session_id"]).alias("prev_same_session_ts"),
            pl.col("event_ts").shift(1).over(["customer_id", "mcc_code_i"]).alias("prev_same_mcc_ts"),
            pl.col("event_ts").shift(1).over(["customer_id", "device_signature"]).alias("prev_same_device_signature_ts"),
        ])

        lf = lf.with_columns([
            pl.struct(["prev_desc", "event_desc"]).hash(seed=4342).alias("desc_transition_key"),
            pl.struct(["prev_subtype", "channel_indicator_sub_type"]).hash(seed=4343).alias("subtype_transition_key"),
            pl.struct(["prev_device_signature", "device_signature"]).hash(seed=4344).alias("device_transition_key"),
        ])

        lf = lf.with_columns([
            (pl.cum_count("event_id").over(["customer_id", "prev_desc", "event_desc"]) - 1).cast(pl.Int32).alias("cnt_prev_same_desc_transition"),
            (pl.cum_count("event_id").over(["customer_id", "prev_subtype", "channel_indicator_sub_type"]) - 1).cast(pl.Int32).alias("cnt_prev_same_subtype_transition"),
            (pl.cum_count("event_id").over(["customer_id", "prev_device_signature", "device_signature"]) - 1).cast(pl.Int32).alias("cnt_prev_same_device_transition"),
            pl.col("event_ts").shift(1).over(["customer_id", "prev_desc", "event_desc"]).alias("prev_same_desc_transition_ts"),
            pl.col("event_ts").shift(1).over(["customer_id", "prev_subtype", "channel_indicator_sub_type"]).alias("prev_same_subtype_transition_ts"),
            pl.col("event_ts").shift(1).over(["customer_id", "prev_device_signature", "device_signature"]).alias("prev_same_device_transition_ts"),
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
            pl.when(pl.col("prev_same_subtype_ts").is_not_null())
              .then((pl.col("event_ts") - pl.col("prev_same_subtype_ts")).dt.total_seconds())
              .otherwise(-1)
              .cast(pl.Int32)
              .alias("sec_since_prev_same_subtype"),
            pl.when(pl.col("prev_same_session_ts").is_not_null())
              .then((pl.col("event_ts") - pl.col("prev_same_session_ts")).dt.total_seconds())
              .otherwise(-1)
              .cast(pl.Int32)
              .alias("sec_since_prev_same_session"),
            pl.when(pl.col("prev_same_mcc_ts").is_not_null())
              .then((pl.col("event_ts") - pl.col("prev_same_mcc_ts")).dt.total_seconds())
              .otherwise(-1)
              .cast(pl.Int32)
              .alias("sec_since_prev_same_mcc"),
            pl.when(pl.col("prev_same_device_signature_ts").is_not_null())
              .then((pl.col("event_ts") - pl.col("prev_same_device_signature_ts")).dt.total_seconds())
              .otherwise(-1)
              .cast(pl.Int32)
              .alias("sec_since_prev_same_device_signature"),
            pl.when(pl.col("prev_same_desc_transition_ts").is_not_null())
              .then((pl.col("event_ts") - pl.col("prev_same_desc_transition_ts")).dt.total_seconds())
              .otherwise(-1)
              .cast(pl.Int32)
              .alias("sec_since_prev_same_desc_transition"),
            pl.when(pl.col("prev_same_subtype_transition_ts").is_not_null())
              .then((pl.col("event_ts") - pl.col("prev_same_subtype_transition_ts")).dt.total_seconds())
              .otherwise(-1)
              .cast(pl.Int32)
              .alias("sec_since_prev_same_subtype_transition"),
            pl.when(pl.col("prev_same_device_transition_ts").is_not_null())
              .then((pl.col("event_ts") - pl.col("prev_same_device_transition_ts")).dt.total_seconds())
              .otherwise(-1)
              .cast(pl.Int32)
              .alias("sec_since_prev_same_device_transition"),
            (pl.cum_count("event_id").over(["customer_id", "event_day_number"]) - 1).cast(pl.Int32).alias("events_before_today"),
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
            pl.when(pl.col("prev_device_signature") != -1)
              .then((pl.col("device_signature") != pl.col("prev_device_signature")).cast(pl.Int8))
              .otherwise(0)
              .alias("device_signature_change_from_prev"),
            pl.when(pl.col("prev_amt").abs() > 1e-3)
              .then((pl.col("amt").abs() / (pl.col("prev_amt").abs() + 1e-3) > 3.0).cast(pl.Int8))
              .otherwise(0)
              .alias("amount_spike_vs_prev"),
            (pl.col("missing_signature") != pl.col("prev_missing_signature")).cast(pl.Int8).alias("missing_switch_from_prev"),
            (pl.col("cnt_prev_same_missing_signature") == 0).cast(pl.Int8).alias("is_missing_signature_new"),
            ((pl.col("cnt_prev_same_desc") == 0)).cast(pl.Int8).alias("is_new_desc_all"),
            ((pl.col("cnt_prev_same_subtype") == 0)).cast(pl.Int8).alias("is_new_subtype_all"),
            ((pl.col("cnt_prev_same_session") == 0)).cast(pl.Int8).alias("is_new_session_all"),
            ((pl.col("cnt_prev_same_mcc") == 0)).cast(pl.Int8).alias("is_new_mcc_all"),
            (
                ((pl.col("is_session_null") == 1) & (pl.col("prev_is_session_null") == 0)).cast(pl.Int8)
                + ((pl.col("is_timezone_null") == 1) & (pl.col("prev_is_timezone_null") == 0)).cast(pl.Int8)
                + ((pl.col("is_battery_null") == 1) & (pl.col("prev_is_battery_null") == 0)).cast(pl.Int8)
                + ((pl.col("is_screen_null") == 1) & (pl.col("prev_is_screen_null") == 0)).cast(pl.Int8)
                + ((pl.col("is_os_null") == 1) & (pl.col("prev_is_os_null") == 0)).cast(pl.Int8)
            ).cast(pl.Int16).alias("fields_became_missing_cnt"),
            (
                ((pl.col("is_session_null") == 0) & (pl.col("prev_is_session_null") == 1)).cast(pl.Int8)
                + ((pl.col("is_timezone_null") == 0) & (pl.col("prev_is_timezone_null") == 1)).cast(pl.Int8)
                + ((pl.col("is_battery_null") == 0) & (pl.col("prev_is_battery_null") == 1)).cast(pl.Int8)
                + ((pl.col("is_screen_null") == 0) & (pl.col("prev_is_screen_null") == 1)).cast(pl.Int8)
                + ((pl.col("is_os_null") == 0) & (pl.col("prev_is_os_null") == 1)).cast(pl.Int8)
            ).cast(pl.Int16).alias("fields_became_present_cnt"),
        ])
        lf = lf.with_columns([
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

        lf = _add_rolling_windows_block(lf, cfg)

        lf = lf.with_columns([
            pl.when(pl.col("is_train_sample"))
              .then((pl.col("train_target_raw") == 1).cast(pl.Int8))
              .otherwise(pl.lit(None))
              .alias("target_bin")
        ])

        select_cols = META_COLS + FINAL_FEATURE_COLS
        final_lf = (
            lf.filter(pl.col("is_train_sample") | pl.col("is_pretest") | pl.col("is_test"))
              .select(select_cols)
        )
        try:
            final_lf.sink_parquet(out_path, compression="zstd")
        except Exception:
            out_df = final_lf.collect(engine="streaming")
            out_df.write_parquet(out_path, compression="zstd")
            del out_df
            gc.collect()

        rows = int(pl.scan_parquet(out_path).select(pl.len()).collect().item())
        logger.info(f"[part {part_id}] shard {shard_idx + 1}/{n_shards} done -> {out_path.name}, rows={rows:,}")
        gc.collect()

    return out_paths


def _train_scan_with_expr(cfg: CFG, expr: pl.Expr, late_only: bool = False) -> pl.LazyFrame:
    late_border = pd.Timestamp(cfg.late_prior_start)
    parts = []
    for i in [1, 2, 3]:
        lf = pl.scan_parquet(cfg.data_dir / f"train_part_{i}.parquet")
        if late_only:
            lf = lf.with_columns(
                pl.col("event_dttm").str.strptime(pl.Datetime, format="%Y-%m-%d %H:%M:%S", strict=False).alias("event_ts")
            ).filter(pl.col("event_ts") >= pl.lit(late_border)).drop("event_ts")
        parts.append(lf.select([pl.col("event_id"), expr]))
    return pl.concat(parts, how="vertical_relaxed")


def build_prior_table(
    cfg: CFG,
    labels_lf: pl.LazyFrame,
    key_name: str,
    expr: pl.Expr,
    logger: logging.Logger,
    late_only: bool,
) -> pl.DataFrame:
    suffix = "late" if late_only else "full"
    out_path = cfg.cache_dir / f"prior_{suffix}_{key_name}.parquet"
    if out_path.exists() and (not cfg.force_rebuild_priors):
        logger.info(f"use prior cache -> {out_path.name}")
        return pl.read_parquet(out_path)

    logger.info(f"building priors -> {suffix}:{key_name}")
    lf = _train_scan_with_expr(cfg, expr, late_only=late_only)

    cnt_col = f"prior_{key_name}_{suffix}_cnt"
    lbl_cnt_col = f"prior_{key_name}_{suffix}_lbl_cnt"
    red_cnt_col = f"prior_{key_name}_{suffix}_red_cnt"
    yellow_cnt_col = f"prior_{key_name}_{suffix}_yellow_cnt"

    total = lf.group_by(key_name).len().rename({"len": cnt_col})
    labeled = (
        lf.join(labels_lf, on="event_id", how="inner")
          .group_by(key_name)
          .agg([
              pl.len().alias(lbl_cnt_col),
              ((pl.col("target") == 1).cast(pl.Float64)).sum().alias(red_cnt_col),
              ((pl.col("target") == 0).cast(pl.Float64)).sum().alias(yellow_cnt_col),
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
                 ((pl.col(red_cnt_col) + 1.0) / (pl.col(cnt_col) + 200.0)).cast(pl.Float32).alias(f"prior_{key_name}_{suffix}_red_rate_all"),
                 ((pl.col(yellow_cnt_col) + 1.0) / (pl.col(cnt_col) + 200.0)).cast(pl.Float32).alias(f"prior_{key_name}_{suffix}_yellow_rate_all"),
                 ((pl.col(lbl_cnt_col) + 1.0) / (pl.col(cnt_col) + 200.0)).cast(pl.Float32).alias(f"prior_{key_name}_{suffix}_labeled_rate_all"),
                 ((pl.col(red_cnt_col) + 1.0) / (pl.col(lbl_cnt_col) + 2.0)).cast(pl.Float32).alias(f"prior_{key_name}_{suffix}_red_share_labeled"),
                 ((pl.col(yellow_cnt_col) + 1.0) / (pl.col(lbl_cnt_col) + 2.0)).cast(pl.Float32).alias(f"prior_{key_name}_{suffix}_yellow_share_labeled"),
                 ((pl.col(red_cnt_col) + 1.0) / (pl.col(yellow_cnt_col) + 1.0)).cast(pl.Float32).alias(f"prior_{key_name}_{suffix}_red_to_yellow_ratio"),
                 (((pl.col(red_cnt_col) + 1.0) / (pl.col(lbl_cnt_col) + 2.0)) - ((pl.col(yellow_cnt_col) + 1.0) / (pl.col(lbl_cnt_col) + 2.0))).cast(pl.Float32).alias(f"prior_{key_name}_{suffix}_red_minus_yellow_share"),
             ])
             .select([
                 key_name,
                 cnt_col,
                 f"prior_{key_name}_{suffix}_red_rate_all",
                 f"prior_{key_name}_{suffix}_yellow_rate_all",
                 f"prior_{key_name}_{suffix}_labeled_rate_all",
                 f"prior_{key_name}_{suffix}_red_share_labeled",
                 f"prior_{key_name}_{suffix}_yellow_share_labeled",
                 f"prior_{key_name}_{suffix}_red_to_yellow_ratio",
                 f"prior_{key_name}_{suffix}_red_minus_yellow_share",
             ])
             .collect(engine="streaming")
    )

    prior.write_parquet(out_path, compression="zstd")
    return prior


def _split_shard_dir(cfg: CFG) -> Path:
    return cfg.cache_dir / "split_shards"


def _split_meta_path(cfg: CFG) -> Path:
    return _split_shard_dir(cfg) / "split_meta.json"


def _feature_cache_signature(cfg: CFG) -> Dict[str, object]:
    return {
        "version": "rankerA_persist_fix1",
        "data_dir": str(cfg.data_dir),
        "seed": int(cfg.seed),
        "neg_sample_mod_recent": int(cfg.neg_sample_mod_recent),
        "neg_sample_mod_old": int(cfg.neg_sample_mod_old),
        "neg_sample_border": str(cfg.neg_sample_border),
        "rolling_hours": int(cfg.rolling_hours),
        "feature_customer_shards": int(cfg.feature_customer_shards),
        "add_priors": bool(cfg.add_priors),
        "late_prior_start": str(cfg.late_prior_start),
    }


def _split_cache_is_reusable(meta: Dict[str, object], cfg: CFG) -> bool:
    saved = meta.get("cache_signature")
    current = _feature_cache_signature(cfg)
    if saved != current:
        return False
    split_dir = _split_shard_dir(cfg)
    needed = [
        bool(list(split_dir.glob("train_part_*.parquet"))),
        bool(list(split_dir.glob("pretest_part_*.parquet"))),
        bool(list(split_dir.glob("test_part_*.parquet"))),
    ]
    return all(needed)


def build_split_shards(cfg: CFG, logger: logging.Logger) -> Dict[str, object]:
    split_dir = _split_shard_dir(cfg)
    split_dir.mkdir(parents=True, exist_ok=True)
    meta_path = _split_meta_path(cfg)

    if meta_path.exists() and (not cfg.force_rebuild_features) and (not cfg.force_rebuild_priors):
        with meta_path.open("r", encoding="utf-8") as f:
            cached_meta = json.load(f)
        if _split_cache_is_reusable(cached_meta, cfg):
            logger.info(f"use split shard cache -> {meta_path}")
            return cached_meta
        logger.info("split shard cache signature changed or shard files missing -> rebuild")

    labels_lf, labels_df = _load_labels(cfg)
    logger.info(f"labels: {labels_df.shape}")

    feature_path_groups = [build_features_for_part(cfg, i, labels_lf, logger) for i in [1, 2, 3]]
    feature_paths = [p for group in feature_path_groups for p in group]

    prior_tables: List[Tuple[str, pl.DataFrame]] = []
    prior_fill_values: Dict[str, float] = {}
    if cfg.add_priors:
        for late_only in [False, True]:
            for key_name, expr in PRIOR_COL_DEFS.items():
                prior_df = build_prior_table(cfg, labels_lf, key_name, expr, logger, late_only=late_only)
                prior_tables.append((key_name, prior_df))
                for c in prior_df.columns:
                    if c == key_name:
                        continue
                    mean_val = prior_df[c].mean()
                    prior_fill_values[c] = 0.0 if mean_val is None else float(mean_val)

    counts = {"train": 0, "pretest": 0, "test": 0}
    schema_columns = None

    split_specs = [
        ("train", pl.col("is_train_sample")),
        ("pretest", pl.col("is_pretest")),
        ("test", pl.col("is_test")),
    ]

    for feature_path in feature_paths:
        logger.info(f"materialize split shard from {feature_path.name}")
        base_lf = pl.scan_parquet(feature_path)
        if cfg.add_priors:
            for key_name, prior_df in prior_tables:
                base_lf = base_lf.join(prior_df.lazy(), on=key_name, how="left")
            if prior_fill_values:
                base_lf = base_lf.with_columns([
                    pl.col(c).fill_null(v).alias(c) for c, v in prior_fill_values.items()
                ])

        suffix = feature_path.stem.replace("features_", "")
        for split_name, split_expr in split_specs:
            out_path = split_dir / f"{split_name}_{suffix}.parquet"
            try:
                base_lf.filter(split_expr).sink_parquet(out_path, compression="zstd")
            except Exception:
                df_split = base_lf.filter(split_expr).collect(engine="streaming")
                df_split.write_parquet(out_path, compression="zstd")
                del df_split
                gc.collect()
            row_count = int(pl.scan_parquet(out_path).select(pl.len()).collect().item())
            if schema_columns is None and split_name == "train" and row_count > 0:
                schema_columns = list(pl.scan_parquet(out_path).collect_schema().names())
            counts[split_name] += row_count
            gc.collect()

    if schema_columns is None:
        raise RuntimeError("failed to infer schema columns from split shards")

    feature_cols = [c for c in schema_columns if c not in META_COLS]
    feature_cols = [c for c in feature_cols if c not in DROP_FEATURES and not any(c.startswith(pref) for pref in DROP_PREFIXES)]
    cat_cols = [c for c in CAT_COLS if c in feature_cols]
    num_cols = [c for c in feature_cols if c not in cat_cols]

    meta = {
        "cache_signature": _feature_cache_signature(cfg),
        "counts": counts,
        "schema_columns": schema_columns,
        "feature_cols": feature_cols,
        "cat_cols": cat_cols,
        "num_cols": num_cols,
        "n_features": len(feature_cols),
        "n_cat": len(cat_cols),
        "n_num": len(num_cols),
    }
    save_json(meta_path, meta)

    if cfg.cleanup_temp and not cfg.save_part_features:
        for p in feature_paths:
            try:
                p.unlink(missing_ok=True)
            except Exception:
                pass
        for part_id in [1, 2, 3]:
            try:
                (cfg.cache_dir / f"features_part_{part_id}_shards").rmdir()
            except Exception:
                pass

    return meta


def _load_split_lazy(cfg: CFG, split_name: str) -> pl.LazyFrame:
    split_dir = _split_shard_dir(cfg)
    paths = sorted(split_dir.glob(f"{split_name}_part_*.parquet"))
    if not paths:
        raise FileNotFoundError(f"missing split shard(s) for {split_name} under {split_dir}")
    return pl.concat([pl.scan_parquet(p) for p in paths], how="vertical_relaxed")



def _postprocess_pandas_split(
    df: pd.DataFrame,
    feature_cols: List[str],
    cat_cols: List[str],
    num_cols: List[str],
    medians: pd.Series | None,
) -> Tuple[pd.DataFrame, pd.Series]:
    if "event_ts" in df.columns:
        df["event_ts"] = pd.to_datetime(df["event_ts"])
        df = df.sort_values("event_ts").reset_index(drop=True)

    for c in cat_cols:
        if c in df.columns:
            df[c] = df[c].fillna(-1).astype(np.int32, copy=False)

    if medians is None:
        medians = df[num_cols].median(numeric_only=True)

    for c in num_cols:
        if c in df.columns:
            fill_val = medians[c] if c in medians.index else 0.0
            df[c] = df[c].fillna(fill_val).astype(np.float32, copy=False)

    if "train_target_raw" in df.columns:
        df["train_target_raw"] = df["train_target_raw"].fillna(-9).astype(np.int8, copy=False)
    if "target_bin" in df.columns:
        df["target_bin"] = df["target_bin"].fillna(0).astype(np.int8, copy=False)
    if "is_train_sample" in df.columns:
        df["is_train_sample"] = df["is_train_sample"].astype(bool, copy=False)
    if "is_pretest" in df.columns:
        df["is_pretest"] = df["is_pretest"].astype(bool, copy=False)
    if "is_test" in df.columns:
        df["is_test"] = df["is_test"].astype(bool, copy=False)

    return df, medians


def load_split_to_pandas(
    cfg: CFG,
    split_name: str,
    feature_cols: List[str],
    cat_cols: List[str],
    num_cols: List[str],
    medians: pd.Series | None,
    logger: logging.Logger,
) -> Tuple[pd.DataFrame, pd.Series]:
    select_cols = [c for c in META_COLS + feature_cols if c in (META_COLS + feature_cols)]
    df_pl = _load_split_lazy(cfg, split_name).select(select_cols).collect(engine="streaming")
    logger.info(f"loaded split={split_name} rows={df_pl.height:,} cols={len(df_pl.columns)}")
    df = df_pl.to_pandas()
    del df_pl
    gc.collect()
    df, medians = _postprocess_pandas_split(df, feature_cols, cat_cols, num_cols, medians)
    return df, medians


def load_train_only(cfg: CFG, logger: logging.Logger):
    split_meta = build_split_shards(cfg, logger)
    feature_cols = list(split_meta["feature_cols"])
    cat_cols = list(split_meta["cat_cols"])
    num_cols = list(split_meta["num_cols"])

    train_df, medians = load_split_to_pandas(cfg, "train", feature_cols, cat_cols, num_cols, None, logger)
    logger.info(f"features={len(feature_cols)}, cat={len(cat_cols)}, num={len(num_cols)}")
    return train_df, feature_cols, cat_cols, num_cols, medians, split_meta


# =========================
# Pandas conversion / feature subsets
# =========================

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
    feature_cols = [c for c in feature_cols if c not in DROP_FEATURES and not any(c.startswith(pref) for pref in DROP_PREFIXES)]

    keep_cols = META_COLS + feature_cols
    train_df = train_df[keep_cols].copy()
    pretest_df = pretest_df[keep_cols].copy()
    test_df = test_df[keep_cols].copy()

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

    logger.info(f"features={len(feature_cols)}, cat={len(cat_cols)}, num={len(num_cols)}")
    return train_df, pretest_df, test_df, feature_cols, cat_cols, num_cols


def _feature_subset(feature_cols: List[str], cat_cols: List[str], mode: str) -> Tuple[List[str], List[str]]:
    if mode == "all":
        return list(feature_cols), [c for c in cat_cols if c in feature_cols]

    device_tokens = [
        "battery", "os_", "screen", "developer", "compromised", "rdp", "voip", "lang", "accept_browser",
        "missing", "device_signature", "timezone", "pair_desc_devflag", "pair_subtype_os",
    ]
    behavior_tokens = [
        "amt", "cnt_", "events_cnt", "sec_since", "transition", "switch", "risk_", "event_", "hour", "weekday",
        "day", "month", "weekend", "channel", "session", "mcc", "desc", "subtype", "pair_desc", "pair_subtype_tz",
    ]
    always_keep = {
        "customer_id", "event_type_nm", "event_desc", "channel_indicator_type", "channel_indicator_sub_type",
        "currency_iso_cd", "session_id", "timezone", "amt", "amt_log_abs", "hour", "weekday", "day", "month",
        "is_weekend", "event_day_number", "null_fields_cnt",
    }

    if mode == "susp_behavior":
        subset = []
        for c in feature_cols:
            if c in always_keep:
                subset.append(c)
                continue
            if any(tok in c for tok in behavior_tokens) and not any(tok in c for tok in ["developer", "compromised", "rdp", "voip", "accept_browser", "browser_lang", "accept_lang", "device_signature"]):
                subset.append(c)
        subset = sorted(set(subset))
    elif mode == "susp_device":
        subset = []
        for c in feature_cols:
            if c in always_keep:
                subset.append(c)
                continue
            if any(tok in c for tok in device_tokens):
                subset.append(c)
        subset = sorted(set(subset))
    else:
        raise ValueError(mode)

    subset_cat = [c for c in cat_cols if c in subset]
    return subset, subset_cat


# =========================
# Weights / model helpers
# =========================

def make_main_weights(raw_target: np.ndarray) -> np.ndarray:
    return np.where(raw_target == 1, 10.0, np.where(raw_target == 0, 2.5, 1.0)).astype(np.float32)


def make_rg_weights(raw_target_labeled: np.ndarray) -> np.ndarray:
    return np.where(raw_target_labeled == 1, 2.3, 1.1).astype(np.float32)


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


def predict_raw_ensemble(models: List[CatBoostClassifier], pool: Pool) -> np.ndarray:
    preds = [m.predict(pool, prediction_type="RawFormulaVal") for m in models]
    return np.mean(np.vstack(preds), axis=0)


def predict_raw_ensemble_df(
    models: List[CatBoostClassifier],
    df: pd.DataFrame,
    feature_cols: List[str],
    cat_cols: List[str],
    batch_size: int = 400_000,
) -> np.ndarray:
    n = len(df)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    out = np.empty(n, dtype=np.float64)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        pool = Pool(df.iloc[start:end][feature_cols], cat_features=cat_cols)
        out[start:end] = predict_raw_ensemble(models, pool)
        del pool
    gc.collect()
    return out


def fit_task_ensemble_with_holdout(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    w_val: np.ndarray,
    cat_cols: List[str],
    cfg: CFG,
    logger: logging.Logger,
    task_name: str,
    ensemble_size: int,
) -> Tuple[List[CatBoostClassifier], List[int], List[Dict[str, object]], np.ndarray, float]:
    models: List[CatBoostClassifier] = []
    best_iters: List[int] = []
    used_params_list: List[Dict[str, object]] = []
    val_preds: List[np.ndarray] = []

    for vidx in range(ensemble_size):
        params = task_catboost_params(cfg, task_name, vidx)
        logger.info(f"fit {task_name} variant {vidx + 1}/{ensemble_size}")
        model, best_iter, _, used_params = fit_catboost_with_holdout(
            X_tr, y_tr, w_tr, X_val, y_val, w_val, cat_cols, params, logger
        )
        val_pool = Pool(X_val, y_val, weight=w_val, cat_features=cat_cols)
        raw = model.predict(val_pool, prediction_type="RawFormulaVal")
        models.append(model)
        best_iters.append(best_iter)
        used_params_list.append(used_params)
        val_preds.append(raw)

    val_pred_avg = np.mean(np.vstack(val_preds), axis=0)
    val_ap = safe_ap(y_val, val_pred_avg)
    logger.info(f"{task_name} ensemble val_pr_auc={val_ap:.6f}")
    return models, best_iters, used_params_list, val_pred_avg, float(val_ap)


def refit_save_ensemble(
    X: pd.DataFrame,
    y: np.ndarray,
    w: np.ndarray,
    cat_cols: List[str],
    used_params_list: List[Dict[str, object]],
    best_iters: List[int],
    logger: logging.Logger,
    task_name: str,
    out_dir: Path,
    file_prefix: str,
) -> List[str]:
    paths: List[str] = []
    for vidx, (params, best_iter) in enumerate(zip(used_params_list, best_iters)):
        logger.info(f"refit full {task_name} variant {vidx + 1}/{len(best_iters)}")
        model = refit_full_catboost(X, y, w, cat_cols, params, best_iter)
        path = out_dir / "models" / f"{file_prefix}_v{vidx}.cbm"
        model.save_model(str(path))
        paths.append(str(path))
        del model
        gc.collect()
    return paths


def load_models_from_paths(paths: List[str]) -> List[CatBoostClassifier]:
    models: List[CatBoostClassifier] = []
    for p in paths:
        m = CatBoostClassifier()
        m.load_model(p)
        models.append(m)
    return models


# =========================
# Validation / subsets / blending
# =========================

def val_weekly_report(df_val: pd.DataFrame, y_val: np.ndarray, raw_pred: np.ndarray, logger: logging.Logger, name: str) -> Dict[str, float]:
    tmp = df_val[["event_ts"]].copy()
    tmp["y"] = y_val
    tmp["pred"] = raw_pred
    tmp["val_week"] = ((tmp["event_ts"].dt.floor("D") - tmp["event_ts"].min().floor("D")).dt.days // 7) + 1
    out: Dict[str, float] = {}
    for wk, part in tmp.groupby("val_week", sort=True):
        if part["y"].sum() <= 0:
            continue
        out[f"week_{int(wk)}"] = float(average_precision_score(part["y"], part["pred"]))
    logger.info(f"{name} weekly val PR-AUC: {out}")
    return out


def val_public_private_like_report(df_val: pd.DataFrame, y_val: np.ndarray, raw_pred: np.ndarray, logger: logging.Logger, name: str) -> Dict[str, float]:
    tmp = df_val[["event_ts"]].copy()
    tmp["y"] = y_val
    tmp["pred"] = raw_pred
    tmp["val_week"] = ((tmp["event_ts"].dt.floor("D") - tmp["event_ts"].min().floor("D")).dt.days // 7) + 1
    public_like = tmp[tmp["val_week"].isin([1, 3, 5])]
    private_like = tmp[~tmp["val_week"].isin([1, 3, 5])]
    out: Dict[str, float] = {}
    if public_like["y"].sum() > 0:
        out["public_like"] = float(average_precision_score(public_like["y"], public_like["pred"]))
    if private_like["y"].sum() > 0:
        out["private_like"] = float(average_precision_score(private_like["y"], private_like["pred"]))
    logger.info(f"{name} public/private-like val PR-AUC: {out}")
    return out


def build_row_anomaly_score(df: pd.DataFrame) -> np.ndarray:
    return (
        (df["is_new_desc_48h"].values == 1).astype(np.int16)
        + (df["is_new_subtype_48h"].values == 1).astype(np.int16)
        + (df["is_new_session_48h"].values == 1).astype(np.int16)
        + (df["channel_switch_from_prev"].values == 1).astype(np.int16)
        + (df["timezone_change_from_prev"].values == 1).astype(np.int16)
        + (df["device_signature_change_from_prev"].values == 1).astype(np.int16)
        + (df["amount_spike_vs_prev"].values == 1).astype(np.int16)
        + (df["risk_flags_cnt_48h"].values > 0).astype(np.int16)
        + ((df["sec_since_prev_event"].values >= 0) & (df["sec_since_prev_event"].values < 300)).astype(np.int16)
        + (df["gaps_lt_5m_48h"].values > 0).astype(np.int16)
        + (df["missing_switch_from_prev"].values == 1).astype(np.int16)
    )


def _top_mask_by_score(base_mask: np.ndarray, score: np.ndarray, max_count: int) -> np.ndarray:
    idx = np.where(base_mask)[0]
    if len(idx) <= max_count:
        return base_mask
    keep = np.zeros_like(base_mask, dtype=bool)
    order = np.argsort(-score[idx])[:max_count]
    keep[idx[order]] = True
    return keep


def build_main_hard_subset(
    df: pd.DataFrame,
    raw_target: np.ndarray,
    raw_main: np.ndarray,
    raw_susp: np.ndarray,
    anomaly_score: np.ndarray,
    cfg: CFG,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    red = raw_target == 1
    yellow = raw_target == 0
    green = raw_target == -1

    green_main_thr = float(np.quantile(raw_main[green], cfg.hard_green_quantile)) if green.sum() > 0 else np.inf
    green_susp_thr = float(np.quantile(raw_susp[green], cfg.hard_green_quantile_susp)) if green.sum() > 0 else np.inf

    hard_green = green & (
        (raw_main >= green_main_thr)
        | (raw_susp >= green_susp_thr)
        | (anomaly_score >= 2)
        | ((df["is_new_desc_48h"].values == 1) & (df["amount_spike_vs_prev"].values == 1))
    )
    max_hard_green = max(1000, int(cfg.hard_green_max_ratio * max(1, red.sum())))
    hard_score = raw_main + 0.7 * raw_susp + 0.2 * anomaly_score
    hard_green = _top_mask_by_score(hard_green, hard_score, max_hard_green)

    keep = red | yellow | hard_green
    y = red[keep].astype(np.int8)
    w = np.where(raw_target[keep] == 1, 12.0, np.where(raw_target[keep] == 0, 3.5, 2.0)).astype(np.float32)
    return keep, y, w


def build_yellow_suppressor_subset(
    df: pd.DataFrame,
    raw_target: np.ndarray,
    raw_main: np.ndarray,
    raw_susp: np.ndarray,
    anomaly_score: np.ndarray,
    cfg: CFG,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    yellow = raw_target == 0
    green = raw_target == -1

    green_main_thr = float(np.quantile(raw_main[green], cfg.hard_green_quantile)) if green.sum() > 0 else np.inf
    green_susp_thr = float(np.quantile(raw_susp[green], cfg.hard_green_quantile_susp)) if green.sum() > 0 else np.inf

    hard_green = green & (
        (raw_main >= green_main_thr)
        | (raw_susp >= green_susp_thr)
        | (anomaly_score >= 2)
        | (df["is_new_desc_48h"].values == 1)
        | (df["device_signature_change_from_prev"].values == 1)
    )

    max_hard_green = max(1000, int(cfg.ysup_green_max_ratio * max(1, yellow.sum())))
    hard_score = 0.6 * raw_main + raw_susp + 0.2 * anomaly_score
    hard_green = _top_mask_by_score(hard_green, hard_score, max_hard_green)

    keep = yellow | hard_green
    y = yellow[keep].astype(np.int8)
    w = np.where(y == 1, 6.0, 2.2).astype(np.float32)
    return keep, y, w


def build_rg_high_susp_subset(
    df: pd.DataFrame,
    raw_target: np.ndarray,
    raw_susp: np.ndarray,
    anomaly_score: np.ndarray,
    cfg: CFG,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    labeled = raw_target != -1
    if labeled.sum() == 0:
        return np.zeros(len(df), dtype=bool), np.zeros(0, dtype=np.int8), np.zeros(0, dtype=np.float32)

    susp_prob = _sigmoid(raw_susp)
    late_cut = max(df["event_ts"].max() - pd.Timedelta(days=cfg.rg_recent_days), pd.Timestamp(cfg.recent_border))
    late = df["event_ts"].values >= np.datetime64(late_cut)

    susp_thr = float(np.quantile(susp_prob[labeled], cfg.rg_high_susp_quantile)) if labeled.sum() > 0 else 1.0
    red = raw_target == 1
    yellow = raw_target == 0

    keep = labeled & (
        ((susp_prob >= susp_thr) & late)
        | red
        | (yellow & ((susp_prob >= max(0.45, susp_thr - 0.12)) | (anomaly_score >= 2)))
    )

    keep_idx = np.where(keep)[0]
    if len(keep_idx) == 0:
        return keep, np.zeros(0, dtype=np.int8), np.zeros(0, dtype=np.float32)

    y = (raw_target[keep] == 1).astype(np.int8)
    w = np.where(y == 1, 2.6, 1.25).astype(np.float32)
    w += 0.35 * (anomaly_score[keep] >= 2).astype(np.float32)
    return keep, y, w


def grid_search_blend_hier(
    y_val: np.ndarray,
    pred_main: np.ndarray,
    pred_main_hard: np.ndarray,
    pred_recent: np.ndarray,
    pred_susp: np.ndarray,
    pred_rg: np.ndarray,
    pred_ysup: np.ndarray,
) -> Tuple[Dict[str, float], float, np.ndarray]:
    best_ap = -1.0
    best_cfg = {
        "main_hard_mix": 0.25,
        "w_main": 0.25,
        "w_recent": 0.05,
        "w_prod": 0.55,
        "w_anti_yellow": 0.08,
        "w_ysup": 0.02,
        "w_interaction": 0.10,
    }
    best_pred = None

    prod = _logit(_sigmoid(pred_susp) * _sigmoid(pred_rg))
    anti_yellow = _logit(_sigmoid(pred_susp) * (1.0 - _sigmoid(pred_rg)))

    for main_hard_mix in [0.15, 0.25, 0.35, 0.50]:
        main_combo = (1.0 - main_hard_mix) * pred_main + main_hard_mix * pred_main_hard
        interaction = main_combo * _sigmoid(pred_susp)
        for w_main in [0.15, 0.20, 0.25, 0.30, 0.35]:
            for w_recent in [0.00, 0.05, 0.10]:
                for w_prod in [0.45, 0.55, 0.65, 0.75]:
                    for w_anti in [0.03, 0.08, 0.12, 0.18]:
                        for w_ys in [0.00, 0.02, 0.05]:
                            for w_int in [0.00, 0.05, 0.10, 0.15]:
                                pred = (
                                    w_main * main_combo
                                    + w_recent * pred_recent
                                    + w_prod * prod
                                    - w_anti * anti_yellow
                                    - w_ys * pred_ysup
                                    + w_int * interaction
                                )
                                ap = average_precision_score(y_val, pred)
                                if ap > best_ap:
                                    best_ap = float(ap)
                                    best_cfg = {
                                        "main_hard_mix": float(main_hard_mix),
                                        "w_main": float(w_main),
                                        "w_recent": float(w_recent),
                                        "w_prod": float(w_prod),
                                        "w_anti_yellow": float(w_anti),
                                        "w_ysup": float(w_ys),
                                        "w_interaction": float(w_int),
                                    }
                                    best_pred = pred
    return best_cfg, best_ap, best_pred


def apply_blend_hier(
    blend_cfg: Dict[str, float],
    raw_main: np.ndarray,
    raw_main_hard: np.ndarray,
    raw_recent: np.ndarray,
    raw_susp: np.ndarray,
    raw_rg: np.ndarray,
    raw_ysup: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    main_combo = (1.0 - blend_cfg["main_hard_mix"]) * raw_main + blend_cfg["main_hard_mix"] * raw_main_hard
    prod = _logit(_sigmoid(raw_susp) * _sigmoid(raw_rg))
    anti_yellow = _logit(_sigmoid(raw_susp) * (1.0 - _sigmoid(raw_rg)))
    interaction = main_combo * _sigmoid(raw_susp)
    final = (
        blend_cfg["w_main"] * main_combo
        + blend_cfg["w_recent"] * raw_recent
        + blend_cfg["w_prod"] * prod
        - blend_cfg["w_anti_yellow"] * anti_yellow
        - blend_cfg["w_ysup"] * raw_ysup
        + blend_cfg["w_interaction"] * interaction
    )
    return final, main_combo, prod, anti_yellow


# =========================
# Pseudo-labeling
# =========================

def select_pretest_pseudo(
    pretest_df: pd.DataFrame,
    feature_cols_main: List[str],
    cat_cols_main: List[str],
    feature_cols_recent: List[str],
    cat_cols_recent: List[str],
    feature_cols_susp_b: List[str],
    cat_cols_susp_b: List[str],
    feature_cols_susp_d: List[str],
    cat_cols_susp_d: List[str],
    feature_cols_rg: List[str],
    cat_cols_rg: List[str],
    feature_cols_ysup: List[str],
    cat_cols_ysup: List[str],
    models_main: List[CatBoostClassifier],
    models_main_hard: List[CatBoostClassifier],
    models_recent: List[CatBoostClassifier],
    models_susp_b: List[CatBoostClassifier],
    models_susp_d: List[CatBoostClassifier],
    models_rg: List[CatBoostClassifier],
    models_ysup: List[CatBoostClassifier],
    blend_cfg: Dict[str, float],
    cfg: CFG,
    logger: logging.Logger,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    if len(pretest_df) == 0:
        return pd.DataFrame(), {"used": False, "reason": "empty_pretest"}

    max_ts = pretest_df["event_ts"].max()
    late_cutoff = max_ts - pd.Timedelta(days=cfg.pseudo_recent_days)
    late_mask = pretest_df["event_ts"] >= late_cutoff
    work_df = pretest_df.loc[late_mask].reset_index(drop=True)
    if len(work_df) == 0:
        return pd.DataFrame(), {"used": False, "reason": "empty_late_pretest", "pretest_rows": int(len(pretest_df))}

    logger.info(f"pseudo-labeling on late PRETEST only: rows={len(work_df):,} / total={len(pretest_df):,}")

    raw_main = predict_raw_ensemble_df(models_main, work_df, feature_cols_main, cat_cols_main, batch_size=cfg.predict_batch_size)
    raw_main_hard = predict_raw_ensemble_df(models_main_hard, work_df, feature_cols_main, cat_cols_main, batch_size=cfg.predict_batch_size)
    raw_recent = predict_raw_ensemble_df(models_recent, work_df, feature_cols_recent, cat_cols_recent, batch_size=cfg.predict_batch_size)
    raw_susp_b = predict_raw_ensemble_df(models_susp_b, work_df, feature_cols_susp_b, cat_cols_susp_b, batch_size=cfg.predict_batch_size)
    raw_susp_d = predict_raw_ensemble_df(models_susp_d, work_df, feature_cols_susp_d, cat_cols_susp_d, batch_size=cfg.predict_batch_size)
    raw_susp = 0.65 * raw_susp_b + 0.35 * raw_susp_d
    raw_rg = predict_raw_ensemble_df(models_rg, work_df, feature_cols_rg, cat_cols_rg, batch_size=cfg.predict_batch_size)
    raw_ysup = predict_raw_ensemble_df(models_ysup, work_df, feature_cols_ysup, cat_cols_ysup, batch_size=cfg.predict_batch_size)

    raw_blend, raw_main_combo, _, _ = apply_blend_hier(
        blend_cfg, raw_main, raw_main_hard, raw_recent, raw_susp, raw_rg, raw_ysup
    )
    p_blend = _sigmoid(raw_blend)
    p_main_combo = _sigmoid(raw_main_combo)
    p_susp = _sigmoid(raw_susp)
    p_rg = _sigmoid(raw_rg)

    pos_thr = max(cfg.pseudo_pos_min_prob, float(np.quantile(p_blend, cfg.pseudo_pos_quantile)))
    main_pos_thr = max(cfg.pseudo_main_pos_min_prob, float(np.quantile(p_main_combo, cfg.pseudo_main_pos_quantile)))
    neg_thr = min(cfg.pseudo_neg_max_prob, float(np.quantile(p_blend, cfg.pseudo_neg_quantile)))
    susp_pos_thr = max(cfg.pseudo_susp_pos_min_prob, float(np.quantile(p_susp, cfg.pseudo_susp_pos_quantile)))
    susp_neg_thr = min(cfg.pseudo_susp_neg_max_prob, float(np.quantile(p_susp, cfg.pseudo_susp_neg_quantile)))
    rg_pos_thr = max(cfg.pseudo_rg_pos_min_prob, float(np.quantile(p_rg, cfg.pseudo_rg_pos_quantile)))

    anomaly_score = build_row_anomaly_score(work_df)
    calm_score = (
        (work_df["risk_flags_cnt_48h"].values == 0).astype(np.int16)
        + (work_df["channel_switch_from_prev"].values == 0).astype(np.int16)
        + (work_df["amount_spike_vs_prev"].values == 0).astype(np.int16)
        + (work_df["gaps_lt_5m_48h"].values == 0).astype(np.int16)
        + (work_df["device_signature_change_from_prev"].values == 0).astype(np.int16)
    )

    strong_blend = p_blend >= pos_thr
    strong_main = p_main_combo >= main_pos_thr
    strong_susp = p_susp >= susp_pos_thr
    strong_rg = p_rg >= rg_pos_thr

    pos_mask_t1 = strong_blend & strong_main & (strong_susp | strong_rg) & (anomaly_score >= 1)
    pos_mask_t2 = strong_main & (p_susp >= max(0.70, susp_pos_thr - 0.06)) & (anomaly_score >= 2)
    pos_mask = pos_mask_t1 | pos_mask_t2

    neg_mask = (p_blend <= neg_thr) & (p_susp <= susp_neg_thr) & (calm_score >= 4)

    pos_idx = np.where(pos_mask)[0]
    neg_idx = np.where(neg_mask)[0]
    if len(pos_idx) > cfg.pseudo_max_pos:
        rank = raw_blend[pos_idx] + 0.20 * raw_susp[pos_idx] + 0.10 * anomaly_score[pos_idx]
        pos_idx = pos_idx[np.argsort(-rank)[: cfg.pseudo_max_pos]]
    if len(neg_idx) > cfg.pseudo_max_neg:
        rank = raw_blend[neg_idx] + 0.2 * raw_susp[neg_idx]
        neg_idx = neg_idx[np.argsort(rank)[: cfg.pseudo_max_neg]]

    pos_df = work_df.iloc[pos_idx].copy()
    neg_df = work_df.iloc[neg_idx].copy()
    pos_df["pseudo_label"] = 1
    pos_df["pseudo_weight"] = np.where(anomaly_score[pos_idx] >= 2, cfg.pseudo_pos_weight, cfg.pseudo_pos_weight * 0.75).astype(np.float32)
    pos_df["pseudo_source"] = np.where(anomaly_score[pos_idx] >= 2, "pretest_pos_t1", "pretest_pos_t2")
    neg_df["pseudo_label"] = 0
    neg_df["pseudo_weight"] = cfg.pseudo_neg_weight
    neg_df["pseudo_source"] = "pretest_neg"

    pseudo_df = pd.concat([pos_df, neg_df], axis=0, ignore_index=True)
    if len(pseudo_df) > 0:
        pseudo_df = pseudo_df.sort_values("event_ts").reset_index(drop=True)

    stats = {
        "used": True,
        "pretest_rows": int(len(pretest_df)),
        "pretest_late_rows": int(len(work_df)),
        "pseudo_pos": int(len(pos_df)),
        "pseudo_neg": int(len(neg_df)),
        "pos_thr": pos_thr,
        "main_pos_thr": main_pos_thr,
        "neg_thr": neg_thr,
        "susp_pos_thr": susp_pos_thr,
        "susp_neg_thr": susp_neg_thr,
        "rg_pos_thr": rg_pos_thr,
        "pseudo_pos_weight": cfg.pseudo_pos_weight,
        "pseudo_neg_weight": cfg.pseudo_neg_weight,
        "late_cutoff": str(late_cutoff),
    }
    logger.info(f"pseudo stats: {stats}")
    return pseudo_df, stats



# =========================
# Ranker stage (two-stage rerank)
# =========================

RANKER_EXTRA_COLS = [
    "s1_main", "s1_recent", "s1_susp", "s1_rg", "s1_main_hard", "s1_ysup",
    "s1_blend", "s1_main_combo", "s1_prod", "s1_anti_yellow",
    "p_main", "p_recent", "p_susp", "p_rg", "p_main_hard", "p_ysup", "p_blend",
    "anomaly_score", "calm_score",
]


def ranker_catboost_params(cfg: CFG) -> Dict[str, object]:
    params: Dict[str, object] = {
        "loss_function": "PairLogitPairwise",
        "eval_metric": "AUC",
        "custom_metric": ["AUC"],
        "iterations": cfg.ranker_iterations,
        "learning_rate": cfg.ranker_learning_rate,
        "depth": cfg.ranker_depth,
        "l2_leaf_reg": cfg.ranker_l2_leaf_reg,
        "border_count": min(128, max(16, int(cfg.ranker_border_count))),
        "random_seed": int(cfg.seed) + 9001,
        "bootstrap_type": "Bernoulli",
        "subsample": 0.85,
        "has_time": True,
        "od_type": "Iter",
        "od_wait": cfg.ranker_od_wait,
        "one_hot_max_size": 10,
        "max_ctr_complexity": 2,
        "leaf_estimation_iterations": 1,
        "allow_writing_files": False,
        "verbose": 200,
        "metric_period": 100,
        "grow_policy": "SymmetricTree",
    }
    if cfg.use_gpu:
        params.update({
            "task_type": "GPU",
            "devices": cfg.devices,
            "gpu_ram_part": 0.72,
            "gpu_cat_features_storage": "CpuPinnedMemory",
        })
    else:
        params.update({"task_type": "CPU", "thread_count": max(1, (os.cpu_count() or 8) - 1)})
    return params


def build_stage1_component_frame(
    raw_main: np.ndarray,
    raw_recent: np.ndarray,
    raw_susp: np.ndarray,
    raw_rg: np.ndarray,
    raw_main_hard: np.ndarray,
    raw_ysup: np.ndarray,
    raw_blend: np.ndarray,
    raw_main_combo: np.ndarray,
    raw_prod: np.ndarray,
    raw_anti_yellow: np.ndarray,
    anomaly_score: np.ndarray,
    calm_score: np.ndarray,
) -> pd.DataFrame:
    return pd.DataFrame({
        "s1_main": np.asarray(raw_main, dtype=np.float32),
        "s1_recent": np.asarray(raw_recent, dtype=np.float32),
        "s1_susp": np.asarray(raw_susp, dtype=np.float32),
        "s1_rg": np.asarray(raw_rg, dtype=np.float32),
        "s1_main_hard": np.asarray(raw_main_hard, dtype=np.float32),
        "s1_ysup": np.asarray(raw_ysup, dtype=np.float32),
        "s1_blend": np.asarray(raw_blend, dtype=np.float32),
        "s1_main_combo": np.asarray(raw_main_combo, dtype=np.float32),
        "s1_prod": np.asarray(raw_prod, dtype=np.float32),
        "s1_anti_yellow": np.asarray(raw_anti_yellow, dtype=np.float32),
        "p_main": np.asarray(_sigmoid(raw_main), dtype=np.float32),
        "p_recent": np.asarray(_sigmoid(raw_recent), dtype=np.float32),
        "p_susp": np.asarray(_sigmoid(raw_susp), dtype=np.float32),
        "p_rg": np.asarray(_sigmoid(raw_rg), dtype=np.float32),
        "p_main_hard": np.asarray(_sigmoid(raw_main_hard), dtype=np.float32),
        "p_ysup": np.asarray(_sigmoid(raw_ysup), dtype=np.float32),
        "p_blend": np.asarray(_sigmoid(raw_blend), dtype=np.float32),
        "anomaly_score": np.asarray(anomaly_score, dtype=np.float32),
        "calm_score": np.asarray(calm_score, dtype=np.float32),
    })


def _ranker_calm_score(df: pd.DataFrame) -> np.ndarray:
    return (
        (df["risk_flags_cnt_48h"].values == 0).astype(np.int16)
        + (df["channel_switch_from_prev"].values == 0).astype(np.int16)
        + (df["amount_spike_vs_prev"].values == 0).astype(np.int16)
        + (df["gaps_lt_5m_48h"].values == 0).astype(np.int16)
        + (df["device_signature_change_from_prev"].values == 0).astype(np.int16)
    )


def build_ranker_training_mask(
    raw_target: np.ndarray,
    raw_blend: np.ndarray,
    raw_susp: np.ndarray,
    anomaly_score: np.ndarray,
    cfg: CFG,
) -> np.ndarray:
    raw_target = np.asarray(raw_target)
    red = raw_target == 1
    yellow = raw_target == 0
    green = raw_target == -1
    if red.sum() == 0:
        return red | yellow

    hard_score = raw_blend + 0.35 * raw_susp + 0.10 * anomaly_score
    green_limit = max(int(cfg.ranker_min_green), int(np.ceil(red.sum() * cfg.ranker_train_green_per_10_red / 10.0)))
    green_idx = np.where(green)[0]
    chosen_green = np.zeros(len(raw_target), dtype=bool)
    if len(green_idx) > 0 and green_limit > 0:
        green_limit = min(green_limit, len(green_idx))
        top_idx = green_idx[np.argsort(-hard_score[green_idx])[:green_limit]]
        chosen_green[top_idx] = True
    return red | yellow | chosen_green


def _sample_from_candidates(cands: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    if cands.size == 0 or k <= 0:
        return np.empty(0, dtype=np.int32)
    if cands.size <= k:
        return cands.astype(np.int32, copy=False)
    return rng.choice(cands, size=k, replace=False).astype(np.int32)


def build_ranker_pairs(
    df_rank: pd.DataFrame,
    raw_target_rank: np.ndarray,
    cfg: CFG,
    seed_offset: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    if len(df_rank) == 0:
        return np.zeros((0, 2), dtype=np.int32), np.zeros(0, dtype=np.float32)

    raw_target_rank = np.asarray(raw_target_rank)
    rng = np.random.default_rng(int(cfg.seed) + 17 + seed_offset)

    week_id = (((pd.to_datetime(df_rank["event_ts"]).dt.floor("D") - pd.to_datetime(df_rank["event_ts"]).dt.floor("D").min()).dt.days) // 7).astype(int).values
    red_idx = np.where(raw_target_rank == 1)[0].astype(np.int32)
    yellow_idx = np.where(raw_target_rank == 0)[0].astype(np.int32)
    green_idx = np.where(raw_target_rank == -1)[0].astype(np.int32)

    by_week_red: Dict[int, np.ndarray] = {}
    by_week_yellow: Dict[int, np.ndarray] = {}
    by_week_green: Dict[int, np.ndarray] = {}
    for wk in np.unique(week_id):
        mask_w = week_id == wk
        by_week_red[int(wk)] = np.where(mask_w & (raw_target_rank == 1))[0].astype(np.int32)
        by_week_yellow[int(wk)] = np.where(mask_w & (raw_target_rank == 0))[0].astype(np.int32)
        by_week_green[int(wk)] = np.where(mask_w & (raw_target_rank == -1))[0].astype(np.int32)

    def around(bucket_map: Dict[int, np.ndarray], wk: int, fallback: np.ndarray) -> np.ndarray:
        chunks = [bucket_map.get(wk, np.empty(0, dtype=np.int32))]
        chunks.append(bucket_map.get(wk - 1, np.empty(0, dtype=np.int32)))
        chunks.append(bucket_map.get(wk + 1, np.empty(0, dtype=np.int32)))
        arr = np.concatenate([c for c in chunks if c.size > 0], axis=0) if any(c.size > 0 for c in chunks) else np.empty(0, dtype=np.int32)
        if arr.size == 0:
            return fallback
        return arr

    pairs: List[Tuple[int, int]] = []
    pair_weights: List[float] = []

    for idx in red_idx:
        wk = int(week_id[idx])
        y_cands = around(by_week_yellow, wk, yellow_idx)
        g_cands = around(by_week_green, wk, green_idx)
        for j in _sample_from_candidates(y_cands, int(cfg.ranker_pairs_per_red_yellow), rng):
            if idx != j:
                pairs.append((int(idx), int(j)))
                pair_weights.append(2.3)
        for j in _sample_from_candidates(g_cands, int(cfg.ranker_pairs_per_red_green), rng):
            if idx != j:
                pairs.append((int(idx), int(j)))
                pair_weights.append(1.6)

    for idx in yellow_idx:
        wk = int(week_id[idx])
        g_cands = around(by_week_green, wk, green_idx)
        for j in _sample_from_candidates(g_cands, int(cfg.ranker_pairs_per_yellow_green), rng):
            if idx != j:
                pairs.append((int(idx), int(j)))
                pair_weights.append(1.0)

    if not pairs:
        return np.zeros((0, 2), dtype=np.int32), np.zeros(0, dtype=np.float32)

    pair_arr = np.asarray(pairs, dtype=np.int32)
    pw = np.asarray(pair_weights, dtype=np.float32)
    return pair_arr, pw


def build_ranker_feature_frame(
    df: pd.DataFrame,
    base_feature_cols: List[str],
    component_df: pd.DataFrame,
    row_idx: np.ndarray | None = None,
) -> pd.DataFrame:
    if row_idx is None:
        X = df[base_feature_cols].copy()
        meta = component_df.reset_index(drop=True)
    else:
        X = df.iloc[row_idx][base_feature_cols].copy()
        meta = component_df.iloc[row_idx].reset_index(drop=True)
    for col in RANKER_EXTRA_COLS:
        X[col] = meta[col].astype(np.float32).values
    return X


def fit_ranker_with_holdout(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    sample_weight_tr: np.ndarray,
    pairs_tr: np.ndarray,
    pairs_weight_tr: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    cat_cols: List[str],
    cfg: CFG,
    logger: logging.Logger,
) -> Tuple[CatBoostRanker, int]:
    params = ranker_catboost_params(cfg)
    model = CatBoostRanker(**params)
    try:
        model.fit(
            X_tr,
            y_tr,
            cat_features=cat_cols,
            pairs=pairs_tr,
            pairs_weight=pairs_weight_tr if len(pairs_weight_tr) else None,
            sample_weight=sample_weight_tr,
            eval_set=(X_val, y_val),
            use_best_model=True,
        )
    except Exception as e:
        logger.warning(f"ranker GPU fit failed, fallback to CPU: {e}")
        params.pop("devices", None)
        params.pop("gpu_ram_part", None)
        params.pop("gpu_cat_features_storage", None)
        params["task_type"] = "CPU"
        params["thread_count"] = max(1, (os.cpu_count() or 8) - 1)
        model = CatBoostRanker(**params)
        model.fit(
            X_tr,
            y_tr,
            cat_features=cat_cols,
            pairs=pairs_tr,
            pairs_weight=pairs_weight_tr if len(pairs_weight_tr) else None,
            sample_weight=sample_weight_tr,
            eval_set=(X_val, y_val),
            use_best_model=True,
        )
    best_iter = model.get_best_iteration()
    if best_iter is None or best_iter <= 0:
        best_iter = int(params.get("iterations", cfg.ranker_iterations))
    logger.info(f"ranker best_iter={best_iter}")
    return model, int(best_iter)


def refit_full_ranker(
    X: pd.DataFrame,
    y: np.ndarray,
    sample_weight: np.ndarray,
    pairs: np.ndarray,
    pairs_weight: np.ndarray,
    cat_cols: List[str],
    cfg: CFG,
    best_iter: int,
) -> CatBoostRanker:
    params = ranker_catboost_params(cfg)
    params.pop("od_type", None)
    params.pop("od_wait", None)
    params["iterations"] = int(max(300, best_iter))
    model = CatBoostRanker(**params)
    model.fit(
        X,
        y,
        cat_features=cat_cols,
        pairs=pairs,
        pairs_weight=pairs_weight if len(pairs_weight) else None,
        sample_weight=sample_weight,
    )
    return model


def predict_ranker_df(
    model: CatBoostRanker,
    df: pd.DataFrame,
    feature_cols: List[str],
    cat_cols: List[str],
    batch_size: int,
    row_idx: np.ndarray | None = None,
) -> np.ndarray:
    if row_idx is None:
        n = len(df)
        if n == 0:
            return np.zeros(0, dtype=np.float64)
        out = np.empty(n, dtype=np.float64)
        work_idx = np.arange(n, dtype=np.int64)
    else:
        work_idx = np.asarray(row_idx, dtype=np.int64)
        out = np.empty(len(work_idx), dtype=np.float64)
    for start in range(0, len(work_idx), batch_size):
        end = min(start + batch_size, len(work_idx))
        batch_idx = work_idx[start:end]
        pool = Pool(df.iloc[batch_idx][feature_cols], cat_features=cat_cols)
        out[start:end] = model.predict(pool)
        del pool
    gc.collect()
    return out


def tune_ranker_merge(
    y_val: np.ndarray,
    raw_blend_val: np.ndarray,
    ranker_raw_val: np.ndarray,
    cfg: CFG,
) -> Tuple[Dict[str, float], np.ndarray, float]:
    best_ap = safe_ap(y_val, raw_blend_val)
    best_cfg = {"top_frac": 0.0, "alpha": 0.0}
    best_pred = np.asarray(raw_blend_val, dtype=np.float64).copy()

    ranker_z = (ranker_raw_val - np.median(ranker_raw_val)) / (np.std(ranker_raw_val) + 1e-6)
    for top_frac in [0.10, 0.15, 0.18, 0.22, 0.28]:
        q = float(np.quantile(raw_blend_val, 1.0 - top_frac))
        mask = raw_blend_val >= q
        for alpha in [0.15, 0.25, 0.35, 0.50, 0.75, 1.00]:
            pred = np.asarray(raw_blend_val, dtype=np.float64).copy()
            pred[mask] = pred[mask] + alpha * ranker_z[mask]
            ap = safe_ap(y_val, pred)
            if ap > best_ap:
                best_ap = float(ap)
                best_cfg = {"top_frac": float(top_frac), "alpha": float(alpha)}
                best_pred = pred
    return best_cfg, best_pred, float(best_ap)


def apply_ranker_merge(
    raw_blend: np.ndarray,
    ranker_raw: np.ndarray,
    cfg_ranker: Dict[str, float],
) -> np.ndarray:
    raw_blend = np.asarray(raw_blend, dtype=np.float64)
    if cfg_ranker.get("alpha", 0.0) <= 0.0 or cfg_ranker.get("top_frac", 0.0) <= 0.0:
        return raw_blend.copy()
    q = float(np.quantile(raw_blend, 1.0 - float(cfg_ranker["top_frac"])))
    mask = raw_blend >= q
    ranker_z = (np.asarray(ranker_raw, dtype=np.float64) - np.median(ranker_raw)) / (np.std(ranker_raw) + 1e-6)
    out = raw_blend.copy()
    out[mask] = out[mask] + float(cfg_ranker["alpha"]) * ranker_z[mask]
    return out


def load_ranker_model(path: str) -> CatBoostRanker:
    model = CatBoostRanker()
    model.load_model(path)
    return model

# =========================
# Pipeline
# =========================


def run_pipeline(cfg: CFG) -> None:
    ensure_dirs(cfg)
    logger = setup_logging(cfg.out_dir)
    logger.info("start pipeline")
    logger.info(json.dumps(asdict(cfg), ensure_ascii=False, default=json_default, indent=2))

    train_df, feature_cols, cat_cols, num_cols, medians, split_meta = load_train_only(cfg, logger)

    feat_all, cat_all = _feature_subset(feature_cols, cat_cols, "all")
    feat_susp_b, cat_susp_b = _feature_subset(feature_cols, cat_cols, "susp_behavior")
    feat_susp_d, cat_susp_d = _feature_subset(feature_cols, cat_cols, "susp_device")
    feat_ranker = list(feat_all) + RANKER_EXTRA_COLS
    cat_ranker = list(cat_all)

    save_json(cfg.out_dir / "run_info_init.json", {
        "cfg": asdict(cfg),
        "n_train": int(split_meta["counts"]["train"]),
        "n_pretest": int(split_meta["counts"]["pretest"]),
        "n_test": int(split_meta["counts"]["test"]),
        "n_features": len(feature_cols),
        "n_cat": len(cat_cols),
        "n_num": len(num_cols),
        "n_feat_susp_behavior": len(feat_susp_b),
        "n_feat_susp_device": len(feat_susp_d),
        "n_feat_ranker": len(feat_ranker),
    })

    val_start = pd.Timestamp(cfg.val_start)
    recent_border = pd.Timestamp(cfg.recent_border)
    val_mask_full = train_df["event_ts"] >= val_start

    train_part = train_df.loc[~val_mask_full].reset_index(drop=True)
    val_part = train_df.loc[val_mask_full].reset_index(drop=True)

    X_train = train_part[feat_all]
    X_val = val_part[feat_all]
    raw_target_train = train_part["train_target_raw"].values
    raw_target_val = val_part["train_target_raw"].values
    y_main_train = train_part["target_bin"].astype(np.int8).values
    y_main_val = val_part["target_bin"].astype(np.int8).values
    w_main_train = make_main_weights(raw_target_train)
    w_main_val = make_main_weights(raw_target_val)

    logger.info("fit MAIN ensemble")
    models_main, best_iters_main, used_params_main, pred_main_val, ap_main = fit_task_ensemble_with_holdout(
        X_train, y_main_train, w_main_train,
        X_val, y_main_val, w_main_val,
        cat_all, cfg, logger, "MAIN", cfg.task_ensemble_size,
    )

    logger.info("fit RECENT ensemble")
    recent_train_mask = (train_part["event_ts"] >= recent_border) | (train_part["train_target_raw"] != -1)
    recent_val_mask = (val_part["event_ts"] >= recent_border) | (val_part["train_target_raw"] != -1)
    models_recent, best_iters_recent, used_params_recent, _, ap_recent = fit_task_ensemble_with_holdout(
        train_part.loc[recent_train_mask, feat_all],
        train_part.loc[recent_train_mask, "target_bin"].astype(np.int8).values,
        make_main_weights(train_part.loc[recent_train_mask, "train_target_raw"].values),
        val_part.loc[recent_val_mask, feat_all],
        val_part.loc[recent_val_mask, "target_bin"].astype(np.int8).values,
        make_main_weights(val_part.loc[recent_val_mask, "train_target_raw"].values),
        cat_all, cfg, logger, "RECENT", cfg.task_ensemble_size,
    )
    val_pool_all = Pool(X_val, y_main_val, weight=w_main_val, cat_features=cat_all)
    pred_recent_val = predict_raw_ensemble(models_recent, val_pool_all)
    gc.collect()

    logger.info("fit SUSP_BEHAVIOR ensemble")
    y_susp_train = (raw_target_train != -1).astype(np.int8)
    y_susp_val = (raw_target_val != -1).astype(np.int8)
    w_susp_train = np.where(raw_target_train != -1, 6.0, 1.2).astype(np.float32)
    w_susp_val = np.where(raw_target_val != -1, 6.0, 1.2).astype(np.float32)
    models_susp_b, best_iters_susp_b, used_params_susp_b, pred_susp_b_val, ap_susp_b = fit_task_ensemble_with_holdout(
        train_part[feat_susp_b], y_susp_train, w_susp_train,
        val_part[feat_susp_b], y_susp_val, w_susp_val,
        cat_susp_b, cfg, logger, "SUSP_BEHAVIOR", cfg.task_ensemble_size,
    )

    logger.info("fit SUSP_DEVICE ensemble")
    models_susp_d, best_iters_susp_d, used_params_susp_d, pred_susp_d_val, ap_susp_d = fit_task_ensemble_with_holdout(
        train_part[feat_susp_d], y_susp_train, w_susp_train,
        val_part[feat_susp_d], y_susp_val, w_susp_val,
        cat_susp_d, cfg, logger, "SUSP_DEVICE", cfg.task_ensemble_size,
    )
    pred_susp_val = 0.65 * pred_susp_b_val + 0.35 * pred_susp_d_val
    logger.info(f"SUSP combined val_pr_auc={safe_ap(y_main_val, pred_susp_val):.6f}")
    gc.collect()

    train_pool_all = Pool(X_train, cat_features=cat_all)
    raw_main_train = predict_raw_ensemble(models_main, train_pool_all)
    raw_recent_train = predict_raw_ensemble(models_recent, train_pool_all)
    raw_susp_b_train = predict_raw_ensemble_df(models_susp_b, train_part, feat_susp_b, cat_susp_b, batch_size=cfg.predict_batch_size)
    raw_susp_d_train = predict_raw_ensemble_df(models_susp_d, train_part, feat_susp_d, cat_susp_d, batch_size=cfg.predict_batch_size)
    raw_susp_train = 0.65 * raw_susp_b_train + 0.35 * raw_susp_d_train

    anomaly_all = build_row_anomaly_score(train_df)
    anomaly_train = anomaly_all[:len(train_part)]
    anomaly_val = anomaly_all[len(train_part):]

    logger.info("fit RG_HIGH_SUSP ensemble")
    keep_train_rg, y_train_rg, w_train_rg = build_rg_high_susp_subset(train_part, raw_target_train, raw_susp_train, anomaly_train, cfg)
    keep_val_rg, y_val_rg_task, w_val_rg = build_rg_high_susp_subset(val_part, raw_target_val, pred_susp_val, anomaly_val, cfg)
    models_rg, best_iters_rg, used_params_rg, _, ap_rg_task = fit_task_ensemble_with_holdout(
        train_part.loc[keep_train_rg, feat_all], y_train_rg, w_train_rg,
        val_part.loc[keep_val_rg, feat_all], y_val_rg_task, w_val_rg,
        cat_all, cfg, logger, "RG_HIGH_SUSP", cfg.task_ensemble_size,
    )
    pred_rg_val = predict_raw_ensemble(models_rg, val_pool_all)
    raw_rg_train = predict_raw_ensemble(models_rg, train_pool_all)
    gc.collect()

    logger.info("fit MAIN_HARD expert")
    keep_train_hard, y_train_hard, w_train_hard = build_main_hard_subset(
        train_part, raw_target_train, raw_main_train, raw_susp_train, anomaly_train, cfg
    )
    keep_val_hard, y_val_hard_task, w_val_hard = build_main_hard_subset(
        val_part, raw_target_val, pred_main_val, pred_susp_val, anomaly_val, cfg
    )
    models_main_hard, best_iters_main_hard, used_params_main_hard, _, ap_main_hard_task = fit_task_ensemble_with_holdout(
        train_part.loc[keep_train_hard, feat_all], y_train_hard, w_train_hard,
        val_part.loc[keep_val_hard, feat_all], y_val_hard_task, w_val_hard,
        cat_all, cfg, logger, "MAIN_HARD", cfg.task_ensemble_size,
    )
    pred_main_hard_val = predict_raw_ensemble(models_main_hard, val_pool_all)
    raw_main_hard_train = predict_raw_ensemble(models_main_hard, train_pool_all)
    gc.collect()

    logger.info("fit YELLOW_SUPPRESSOR expert")
    keep_train_ys, y_train_ys, w_train_ys = build_yellow_suppressor_subset(
        train_part, raw_target_train, raw_main_train, raw_susp_train, anomaly_train, cfg
    )
    keep_val_ys, y_val_ys_task, w_val_ys = build_yellow_suppressor_subset(
        val_part, raw_target_val, pred_main_val, pred_susp_val, anomaly_val, cfg
    )
    models_ysup, best_iters_ysup, used_params_ysup, _, ap_ysup_task = fit_task_ensemble_with_holdout(
        train_part.loc[keep_train_ys, feat_all], y_train_ys, w_train_ys,
        val_part.loc[keep_val_ys, feat_all], y_val_ys_task, w_val_ys,
        cat_all, cfg, logger, "YELLOW_SUPPRESSOR", cfg.task_ensemble_size,
    )
    pred_ysup_val = predict_raw_ensemble(models_ysup, val_pool_all)
    raw_ysup_train = predict_raw_ensemble(models_ysup, train_pool_all)
    gc.collect()

    y_val = y_main_val
    blend_cfg, best_ap, _ = grid_search_blend_hier(
        y_val, pred_main_val, pred_main_hard_val, pred_recent_val, pred_susp_val, pred_rg_val, pred_ysup_val
    )
    pred_blend_val, pred_main_combo_val, pred_prod_val, pred_anti_yellow_val = apply_blend_hier(
        blend_cfg, pred_main_val, pred_main_hard_val, pred_recent_val, pred_susp_val, pred_rg_val, pred_ysup_val
    )
    raw_blend_train, raw_main_combo_train, raw_prod_train, raw_anti_yellow_train = apply_blend_hier(
        blend_cfg, raw_main_train, raw_main_hard_train, raw_recent_train, raw_susp_train, raw_rg_train, raw_ysup_train
    )

    logger.info(f"MAIN_GLOBAL      val PR-AUC = {safe_ap(y_val, pred_main_val):.6f}")
    logger.info(f"MAIN_HARD        val PR-AUC = {safe_ap(y_val, pred_main_hard_val):.6f}")
    logger.info(f"MAIN_COMBO       val PR-AUC = {safe_ap(y_val, pred_main_combo_val):.6f}")
    logger.info(f"RECENT_SHIFT     val PR-AUC = {safe_ap(y_val, pred_recent_val):.6f}")
    logger.info(f"SUSP_BEHAVIOR    val PR-AUC = {safe_ap(y_val, pred_susp_b_val):.6f}")
    logger.info(f"SUSP_DEVICE      val PR-AUC = {safe_ap(y_val, pred_susp_d_val):.6f}")
    logger.info(f"SUSP_COMBINED    val PR-AUC = {safe_ap(y_val, pred_susp_val):.6f}")
    logger.info(f"RG_HIGH_SUSP     val PR-AUC = {safe_ap(y_val, pred_rg_val):.6f}")
    logger.info(f"YELLOW_SUPPRESS  val PR-AUC = {safe_ap(y_val, pred_ysup_val):.6f}")
    logger.info(f"PROD             val PR-AUC = {safe_ap(y_val, pred_prod_val):.6f}")
    logger.info(f"ANTI_YELLOW      val PR-AUC = {safe_ap(y_val, pred_anti_yellow_val):.6f}")
    logger.info(f"BLEND            val PR-AUC = {best_ap:.6f} cfg={blend_cfg}")

    weekly_main = val_weekly_report(val_part, y_val, pred_main_combo_val, logger, "MAIN_COMBO")
    weekly_blend = val_weekly_report(val_part, y_val, pred_blend_val, logger, "BLEND")
    pp_main = val_public_private_like_report(val_part, y_val, pred_main_combo_val, logger, "MAIN_COMBO")
    pp_blend = val_public_private_like_report(val_part, y_val, pred_blend_val, logger, "BLEND")

    raw_main_all_hold = np.concatenate([raw_main_train, pred_main_val])
    raw_susp_all_hold = np.concatenate([raw_susp_train, pred_susp_val])

    ranker_cfg = {"top_frac": 0.0, "alpha": 0.0}
    ap_ranker = float("nan")
    ranker_best_iter = 0
    ranker_path = ""
    if cfg.use_ranker:
        logger.info("fit stage-2 CatBoostRanker")
        calm_train = _ranker_calm_score(train_part)
        calm_val = _ranker_calm_score(val_part)
        comp_train = build_stage1_component_frame(
            raw_main_train, raw_recent_train, raw_susp_train, raw_rg_train, raw_main_hard_train, raw_ysup_train,
            raw_blend_train, raw_main_combo_train, raw_prod_train, raw_anti_yellow_train,
            anomaly_train, calm_train,
        )
        comp_val = build_stage1_component_frame(
            pred_main_val, pred_recent_val, pred_susp_val, pred_rg_val, pred_main_hard_val, pred_ysup_val,
            pred_blend_val, pred_main_combo_val, pred_prod_val, pred_anti_yellow_val,
            anomaly_val, calm_val,
        )

        train_rank_mask = build_ranker_training_mask(raw_target_train, raw_blend_train, raw_susp_train, anomaly_train, cfg)
        val_rank_mask = build_ranker_training_mask(raw_target_val, pred_blend_val, pred_susp_val, anomaly_val, cfg)

        X_rank_train = build_ranker_feature_frame(train_part, feat_all, comp_train, np.where(train_rank_mask)[0])
        X_rank_val = build_ranker_feature_frame(val_part, feat_all, comp_val, np.where(val_rank_mask)[0])
        y_rank_train_bin = (raw_target_train[train_rank_mask] == 1).astype(np.int8)
        y_rank_val_bin = (raw_target_val[val_rank_mask] == 1).astype(np.int8)
        sample_weight_rank_train = np.where(raw_target_train[train_rank_mask] == 1, 3.5, np.where(raw_target_train[train_rank_mask] == 0, 1.7, 1.0)).astype(np.float32)
        pairs_train, pairs_weight_train = build_ranker_pairs(train_part.loc[train_rank_mask].reset_index(drop=True), raw_target_train[train_rank_mask], cfg, seed_offset=0)
        pairs_val, _ = build_ranker_pairs(val_part.loc[val_rank_mask].reset_index(drop=True), raw_target_val[val_rank_mask], cfg, seed_offset=1)
        logger.info(f"ranker train rows={len(X_rank_train):,} val rows={len(X_rank_val):,} pairs={len(pairs_train):,} val_pairs={len(pairs_val):,}")

        ranker_model, ranker_best_iter = fit_ranker_with_holdout(
            X_rank_train, y_rank_train_bin, sample_weight_rank_train, pairs_train, pairs_weight_train,
            X_rank_val, y_rank_val_bin, cat_ranker, cfg, logger,
        )

        X_rank_val_all = build_ranker_feature_frame(val_part, feat_all, comp_val, None)
        ranker_raw_val = predict_ranker_df(ranker_model, X_rank_val_all, feat_ranker, cat_ranker, cfg.predict_batch_size)
        ranker_cfg, pred_ranked_val, ap_ranker = tune_ranker_merge(y_val, pred_blend_val, ranker_raw_val, cfg)
        logger.info(f"RANKER_MERGED     val PR-AUC = {ap_ranker:.6f} cfg={ranker_cfg}")

        ranker_weekly = val_weekly_report(val_part, y_val, pred_ranked_val, logger, "RANKER_MERGED")
        ranker_pp = val_public_private_like_report(val_part, y_val, pred_ranked_val, logger, "RANKER_MERGED")
        del X_rank_train, X_rank_val, X_rank_val_all, ranker_raw_val, pred_ranked_val, comp_train, comp_val
        gc.collect()
    else:
        ranker_weekly = {}
        ranker_pp = {}
        ranker_model = None

    del X_train, X_val, train_pool_all, val_pool_all, recent_train_mask, recent_val_mask
    gc.collect()

    pseudo_df = pd.DataFrame()
    pseudo_stats: Dict[str, object] = {"used": False, "reason": "disabled"}
    if cfg.use_pretest_pseudo:
        pretest_df, _ = load_split_to_pandas(cfg, "pretest", feature_cols, cat_cols, num_cols, medians, logger)
        pseudo_df, pseudo_stats = select_pretest_pseudo(
            pretest_df,
            feat_all, cat_all,
            feat_all, cat_all,
            feat_susp_b, cat_susp_b,
            feat_susp_d, cat_susp_d,
            feat_all, cat_all,
            feat_all, cat_all,
            models_main, models_main_hard, models_recent, models_susp_b, models_susp_d, models_rg, models_ysup,
            blend_cfg, cfg, logger,
        )
        del pretest_df
        gc.collect()
    save_json(cfg.out_dir / "pseudo_stats.json", pseudo_stats)

    main_paths: List[str] = []
    recent_paths: List[str] = []
    susp_b_paths: List[str] = []
    susp_d_paths: List[str] = []
    rg_paths: List[str] = []
    main_hard_paths: List[str] = []
    ysup_paths: List[str] = []

    if cfg.retrain_on_full:
        del models_main, models_recent, models_susp_b, models_susp_d, models_rg, models_main_hard, models_ysup
        gc.collect()

        X_all = train_df[feat_all]
        raw_target_all = train_df["train_target_raw"].values
        y_main_all = train_df["target_bin"].astype(np.int8).values
        w_main_all = make_main_weights(raw_target_all)

        X_main_full = X_all
        y_main_full = y_main_all
        w_main_full = w_main_all
        if len(pseudo_df) > 0:
            X_main_full = pd.concat([X_all, pseudo_df[feat_all]], axis=0, ignore_index=True)
            y_main_full = np.concatenate([y_main_all, pseudo_df["pseudo_label"].astype(np.int8).values])
            w_main_full = np.concatenate([w_main_all, pseudo_df["pseudo_weight"].astype(np.float32).values])
        main_paths = refit_save_ensemble(X_main_full, y_main_full, w_main_full, cat_all, used_params_main, best_iters_main, logger, "MAIN", cfg.out_dir, "main")
        del X_main_full, y_main_full, w_main_full
        gc.collect()

        recent_mask_full = (train_df["event_ts"] >= recent_border) | (train_df["train_target_raw"] != -1)
        X_recent_base = train_df.loc[recent_mask_full, feat_all]
        y_recent_base = train_df.loc[recent_mask_full, "target_bin"].astype(np.int8).values
        w_recent_base = make_main_weights(train_df.loc[recent_mask_full, "train_target_raw"].values)
        X_recent_full = X_recent_base
        y_recent_full = y_recent_base
        w_recent_full = w_recent_base
        if len(pseudo_df) > 0:
            X_recent_full = pd.concat([X_recent_base, pseudo_df[feat_all]], axis=0, ignore_index=True)
            y_recent_full = np.concatenate([y_recent_base, pseudo_df["pseudo_label"].astype(np.int8).values])
            w_recent_full = np.concatenate([w_recent_base, pseudo_df["pseudo_weight"].astype(np.float32).values])
        recent_paths = refit_save_ensemble(X_recent_full, y_recent_full, w_recent_full, cat_all, used_params_recent, best_iters_recent, logger, "RECENT", cfg.out_dir, "recent")
        del X_recent_base, y_recent_base, w_recent_base, X_recent_full, y_recent_full, w_recent_full
        gc.collect()

        y_susp_all = (raw_target_all != -1).astype(np.int8)
        w_susp_all = np.where(raw_target_all != -1, 6.0, 1.2).astype(np.float32)
        susp_b_paths = refit_save_ensemble(train_df[feat_susp_b], y_susp_all, w_susp_all, cat_susp_b, used_params_susp_b, best_iters_susp_b, logger, "SUSP_BEHAVIOR", cfg.out_dir, "susp_behavior")
        susp_d_paths = refit_save_ensemble(train_df[feat_susp_d], y_susp_all, w_susp_all, cat_susp_d, used_params_susp_d, best_iters_susp_d, logger, "SUSP_DEVICE", cfg.out_dir, "susp_device")
        del y_susp_all, w_susp_all
        gc.collect()

        keep_all_rg, y_all_rg, w_all_rg = build_rg_high_susp_subset(train_df, raw_target_all, raw_susp_all_hold, anomaly_all, cfg)
        rg_paths = refit_save_ensemble(train_df.loc[keep_all_rg, feat_all], y_all_rg, w_all_rg, cat_all, used_params_rg, best_iters_rg, logger, "RG_HIGH_SUSP", cfg.out_dir, "red_vs_yellow_highsusp")
        del y_all_rg, w_all_rg
        gc.collect()

        keep_all_hard, y_all_hard, w_all_hard = build_main_hard_subset(train_df, raw_target_all, raw_main_all_hold, raw_susp_all_hold, anomaly_all, cfg)
        main_hard_paths = refit_save_ensemble(train_df.loc[keep_all_hard, feat_all], y_all_hard, w_all_hard, cat_all, used_params_main_hard, best_iters_main_hard, logger, "MAIN_HARD", cfg.out_dir, "main_hard")
        del y_all_hard, w_all_hard
        gc.collect()

        keep_all_ys, y_all_ys, w_all_ys = build_yellow_suppressor_subset(train_df, raw_target_all, raw_main_all_hold, raw_susp_all_hold, anomaly_all, cfg)
        ysup_paths = refit_save_ensemble(train_df.loc[keep_all_ys, feat_all], y_all_ys, w_all_ys, cat_all, used_params_ysup, best_iters_ysup, logger, "YELLOW_SUPPRESSOR", cfg.out_dir, "yellow_suppressor")
        del y_all_ys, w_all_ys
        gc.collect()

        if cfg.use_ranker:
            logger.info("refit stage-2 CatBoostRanker on full train using final stage-1 scores")
            models_main_final = load_models_from_paths(main_paths)
            models_recent_final = load_models_from_paths(recent_paths)
            models_susp_b_final = load_models_from_paths(susp_b_paths)
            models_susp_d_final = load_models_from_paths(susp_d_paths)
            models_rg_final = load_models_from_paths(rg_paths)
            models_main_hard_final = load_models_from_paths(main_hard_paths)
            models_ysup_final = load_models_from_paths(ysup_paths)

            train_full_pool = Pool(train_df[feat_all], cat_features=cat_all)
            raw_main_full = predict_raw_ensemble(models_main_final, train_full_pool)
            raw_recent_full = predict_raw_ensemble(models_recent_final, train_full_pool)
            raw_susp_b_full = predict_raw_ensemble_df(models_susp_b_final, train_df, feat_susp_b, cat_susp_b, batch_size=cfg.predict_batch_size)
            raw_susp_d_full = predict_raw_ensemble_df(models_susp_d_final, train_df, feat_susp_d, cat_susp_d, batch_size=cfg.predict_batch_size)
            raw_susp_full = 0.65 * raw_susp_b_full + 0.35 * raw_susp_d_full
            raw_rg_full = predict_raw_ensemble(models_rg_final, train_full_pool)
            raw_main_hard_full = predict_raw_ensemble(models_main_hard_final, train_full_pool)
            raw_ysup_full = predict_raw_ensemble(models_ysup_final, train_full_pool)
            raw_blend_full, raw_main_combo_full, raw_prod_full, raw_anti_yellow_full = apply_blend_hier(
                blend_cfg, raw_main_full, raw_main_hard_full, raw_recent_full, raw_susp_full, raw_rg_full, raw_ysup_full
            )
            calm_full = _ranker_calm_score(train_df)
            comp_full = build_stage1_component_frame(
                raw_main_full, raw_recent_full, raw_susp_full, raw_rg_full, raw_main_hard_full, raw_ysup_full,
                raw_blend_full, raw_main_combo_full, raw_prod_full, raw_anti_yellow_full,
                anomaly_all, calm_full,
            )
            rank_mask_full = build_ranker_training_mask(raw_target_all, raw_blend_full, raw_susp_full, anomaly_all, cfg)
            X_rank_full = build_ranker_feature_frame(train_df, feat_all, comp_full, np.where(rank_mask_full)[0])
            y_rank_full_bin = (raw_target_all[rank_mask_full] == 1).astype(np.int8)
            sw_rank_full = np.where(raw_target_all[rank_mask_full] == 1, 3.5, np.where(raw_target_all[rank_mask_full] == 0, 1.7, 1.0)).astype(np.float32)
            pairs_full, pairs_weight_full = build_ranker_pairs(train_df.loc[rank_mask_full].reset_index(drop=True), raw_target_all[rank_mask_full], cfg, seed_offset=2)
            ranker_full = refit_full_ranker(X_rank_full, y_rank_full_bin, sw_rank_full, pairs_full, pairs_weight_full, cat_ranker, cfg, ranker_best_iter)
            ranker_path = str(cfg.out_dir / "models" / "stage2_ranker.cbm")
            ranker_full.save_model(ranker_path)
            del train_full_pool, raw_main_full, raw_recent_full, raw_susp_b_full, raw_susp_d_full, raw_susp_full, raw_rg_full, raw_main_hard_full, raw_ysup_full
            del raw_blend_full, raw_main_combo_full, raw_prod_full, raw_anti_yellow_full, calm_full, comp_full, X_rank_full, y_rank_full_bin, sw_rank_full, pairs_full, pairs_weight_full, ranker_full
            del models_main_final, models_recent_final, models_susp_b_final, models_susp_d_final, models_rg_final, models_main_hard_final, models_ysup_final
            gc.collect()

        del raw_target_all, y_main_all, w_main_all, X_all
        del raw_main_all_hold, raw_susp_all_hold, anomaly_all, pseudo_df
        gc.collect()
    else:
        for i, m in enumerate(models_main):
            p = cfg.out_dir / "models" / f"main_v{i}.cbm"
            m.save_model(str(p))
            main_paths.append(str(p))
        for i, m in enumerate(models_recent):
            p = cfg.out_dir / "models" / f"recent_v{i}.cbm"
            m.save_model(str(p))
            recent_paths.append(str(p))
        for i, m in enumerate(models_susp_b):
            p = cfg.out_dir / "models" / f"susp_behavior_v{i}.cbm"
            m.save_model(str(p))
            susp_b_paths.append(str(p))
        for i, m in enumerate(models_susp_d):
            p = cfg.out_dir / "models" / f"susp_device_v{i}.cbm"
            m.save_model(str(p))
            susp_d_paths.append(str(p))
        for i, m in enumerate(models_rg):
            p = cfg.out_dir / "models" / f"red_vs_yellow_highsusp_v{i}.cbm"
            m.save_model(str(p))
            rg_paths.append(str(p))
        for i, m in enumerate(models_main_hard):
            p = cfg.out_dir / "models" / f"main_hard_v{i}.cbm"
            m.save_model(str(p))
            main_hard_paths.append(str(p))
        for i, m in enumerate(models_ysup):
            p = cfg.out_dir / "models" / f"yellow_suppressor_v{i}.cbm"
            m.save_model(str(p))
            ysup_paths.append(str(p))
        if cfg.use_ranker and ranker_model is not None:
            ranker_path = str(cfg.out_dir / "models" / "stage2_ranker.cbm")
            ranker_model.save_model(ranker_path)
        del pseudo_df
        gc.collect()

    del train_df, train_part, val_part
    gc.collect()

    logger.info("predict test")
    test_df, _ = load_split_to_pandas(cfg, "test", feature_cols, cat_cols, num_cols, medians, logger)
    test_pool_all = Pool(test_df[feat_all], cat_features=cat_all)

    models_main_final = load_models_from_paths(main_paths)
    test_raw_main = predict_raw_ensemble(models_main_final, test_pool_all)
    del models_main_final
    gc.collect()

    models_recent_final = load_models_from_paths(recent_paths)
    test_raw_recent = predict_raw_ensemble(models_recent_final, test_pool_all)
    del models_recent_final
    gc.collect()

    models_susp_b_final = load_models_from_paths(susp_b_paths)
    test_raw_susp_b = predict_raw_ensemble_df(models_susp_b_final, test_df, feat_susp_b, cat_susp_b, batch_size=cfg.predict_batch_size)
    del models_susp_b_final
    gc.collect()

    models_susp_d_final = load_models_from_paths(susp_d_paths)
    test_raw_susp_d = predict_raw_ensemble_df(models_susp_d_final, test_df, feat_susp_d, cat_susp_d, batch_size=cfg.predict_batch_size)
    del models_susp_d_final
    gc.collect()

    test_raw_susp = 0.65 * test_raw_susp_b + 0.35 * test_raw_susp_d
    del test_raw_susp_b, test_raw_susp_d
    gc.collect()

    models_rg_final = load_models_from_paths(rg_paths)
    test_raw_rg = predict_raw_ensemble(models_rg_final, test_pool_all)
    del models_rg_final
    gc.collect()

    models_main_hard_final = load_models_from_paths(main_hard_paths)
    test_raw_main_hard = predict_raw_ensemble(models_main_hard_final, test_pool_all)
    del models_main_hard_final
    gc.collect()

    models_ysup_final = load_models_from_paths(ysup_paths)
    test_raw_ysup = predict_raw_ensemble(models_ysup_final, test_pool_all)
    del models_ysup_final
    gc.collect()

    test_pred_blend, test_raw_main_combo, test_raw_prod, test_raw_anti_yellow = apply_blend_hier(
        blend_cfg,
        test_raw_main,
        test_raw_main_hard,
        test_raw_recent,
        test_raw_susp,
        test_raw_rg,
        test_raw_ysup,
    )
    test_pred_final = test_pred_blend

    if cfg.use_ranker and ranker_path:
        logger.info("apply stage-2 ranker to test")
        ranker_model_final = load_ranker_model(ranker_path)
        anomaly_test = build_row_anomaly_score(test_df)
        calm_test = _ranker_calm_score(test_df)
        comp_test = build_stage1_component_frame(
            test_raw_main, test_raw_recent, test_raw_susp, test_raw_rg, test_raw_main_hard, test_raw_ysup,
            test_pred_blend, test_raw_main_combo, test_raw_prod, test_raw_anti_yellow,
            anomaly_test, calm_test,
        )
        X_rank_test = build_ranker_feature_frame(test_df, feat_all, comp_test, None)
        ranker_raw_test = predict_ranker_df(ranker_model_final, X_rank_test, feat_ranker, cat_ranker, cfg.predict_batch_size)
        test_pred_final = apply_ranker_merge(test_pred_blend, ranker_raw_test, ranker_cfg)
        del ranker_model_final, anomaly_test, calm_test, comp_test, X_rank_test, ranker_raw_test
        gc.collect()

    pred_df = pd.DataFrame({"event_id": test_df["event_id"].values, "predict": test_pred_final})
    sample_submit = pd.read_csv(cfg.data_dir / "sample_submit.csv")
    submission = sample_submit[["event_id"]].merge(pred_df, on="event_id", how="left")
    missing = int(submission["predict"].isna().sum())
    if missing != 0:
        raise RuntimeError(f"Missing predictions for {missing} test rows")
    submission.to_csv(cfg.out_dir / "submission.csv", index=False)
    logger.info(f"saved -> {cfg.out_dir / 'submission.csv'}")

    run_info = {
        "cfg": asdict(cfg),
        "n_train": int(split_meta["counts"]["train"]),
        "n_pretest": int(split_meta["counts"]["pretest"]),
        "n_test": int(split_meta["counts"]["test"]),
        "n_features": int(len(feature_cols)),
        "n_cat": int(len(cat_cols)),
        "n_num": int(len(num_cols)),
        "n_feat_susp_behavior": int(len(feat_susp_b)),
        "n_feat_susp_device": int(len(feat_susp_d)),
        "n_feat_ranker": int(len(feat_ranker)),
        "ap_main": float(ap_main),
        "ap_recent": float(ap_recent),
        "ap_susp_behavior": float(ap_susp_b),
        "ap_susp_device": float(ap_susp_d),
        "ap_rg_task": float(ap_rg_task),
        "ap_main_hard_task": float(ap_main_hard_task),
        "ap_ysup_task": float(ap_ysup_task),
        "ap_blend": float(best_ap),
        "ap_ranker_merged": float(ap_ranker) if not np.isnan(ap_ranker) else None,
        "blend_cfg": blend_cfg,
        "ranker_cfg": ranker_cfg,
        "weekly_main_combo": weekly_main,
        "weekly_blend": weekly_blend,
        "weekly_ranker_merged": ranker_weekly,
        "public_private_like_main_combo": pp_main,
        "public_private_like_blend": pp_blend,
        "public_private_like_ranker_merged": ranker_pp,
        "pseudo_stats": pseudo_stats,
        "models": {
            "main": main_paths,
            "main_hard": main_hard_paths,
            "recent": recent_paths,
            "susp_behavior": susp_b_paths,
            "susp_device": susp_d_paths,
            "red_vs_yellow_highsusp": rg_paths,
            "yellow_suppressor": ysup_paths,
            "stage2_ranker": ranker_path,
        },
        "submission": str(cfg.out_dir / "submission.csv"),
    }
    save_json(cfg.out_dir / "run_info.json", run_info)

    if cfg.cleanup_temp:
        for late_only in [False, True]:
            suffix = "late" if late_only else "full"
            for key_name in PRIOR_COL_DEFS.keys():
                p = cfg.cache_dir / f"prior_{suffix}_{key_name}.parquet"
                try:
                    p.unlink(missing_ok=True)
                except Exception:
                    pass

    if not cfg.cleanup_temp:
        logger.info(f"cache kept under {cfg.cache_dir} (features/splits can be reused on next run)")
    logger.info("done")


def main() -> None:
    cfg = parse_args()
    run_pipeline(cfg)


if __name__ == "__main__":
    main()
