#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hyperparameter and blend-weight search for the user's full CatBoost pipeline
for Data Fusion Contest 2026 / Task 1 "Страж".

What this script does
---------------------
1) Reuses cached feature parts from the main pipeline if they already exist.
2) Rebuilds / reuses prior tables exactly in the same spirit as the base code.
3) Trains the 4 holdout experts on the TRAIN split only:
      - MAIN: red vs rest
      - RECENT: recent regime + all labeled
      - SUSPICIOUS: (red+yellow) vs green
      - RED|SUSP: red vs yellow among labeled
4) Searches class weights, CatBoost params, recent border and blend weights.
5) Optionally runs a second stage with pseudo-label selection on late PRETEST,
   then refits MAIN and RECENT and re-searches blend weights.
6) Saves all trial metrics and the best config patch for the original script.

This is intentionally a tuner, not a final submitter.
It avoids full test inference on every trial.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import os
import random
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
# Shared schema copied from the user's base pipeline
# -----------------------------------------------------------------------------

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
    "developer_tools_i", "compromised_i", "session_id",
    "amt", "amt_log_abs", "amt_is_negative", "hour", "weekday", "day", "month",
    "is_weekend", "event_day_number", "battery_pct", "os_ver_major", "screen_w",
    "screen_h", "screen_pixels", "screen_ratio",
    "is_amt_null", "is_mcc_null", "is_pos_null", "is_timezone_null", "is_session_null",
    "is_os_null", "is_battery_null", "is_screen_null", "is_devtools_null", "is_compromised_null",
    "null_fields_cnt", "is_devtools_on", "is_compromised_nonzero", "is_rdp_on", "is_voip_on",
    "cust_prev_events", "cust_prev_amt_mean", "cust_prev_amt_std", "sec_since_prev_event",
    "amt_delta_prev", "cnt_prev_same_type", "cnt_prev_same_desc", "cnt_prev_same_mcc",
    "cnt_prev_same_subtype", "cnt_prev_same_session", "sec_since_prev_same_type",
    "sec_since_prev_same_desc", "events_before_today",
    "events_cnt_48h", "amt_sum_48h", "amt_mean_48h", "amt_std_48h",
    "amt_ratio_to_mean_48h", "amt_zscore_48h", "gaps_lt_5m_48h", "gaps_lt_15m_48h",
    "channel_switch_cnt_48h", "session_switch_cnt_48h",
    "risk_flags_cnt_48h", "devtools_cnt_48h", "rdp_cnt_48h", "voip_cnt_48h", "compromised_cnt_48h",
    "cnt_48h_same_desc", "cnt_48h_same_type", "cnt_48h_same_subtype", "cnt_48h_same_session", "cnt_48h_same_mcc",
    "is_new_desc_48h", "is_new_type_48h", "is_new_subtype_48h", "is_new_session_48h", "is_new_mcc_48h",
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
# Search config
# -----------------------------------------------------------------------------

@dataclass
class SearchCFG:
    data_dir: Path = Path("guardian_data")
    cache_dir: Path = Path("cache")
    out_dir: Path = Path("out_guardian_hparam_search")
    seed: int = 42
    use_gpu: bool = True
    devices: str = "0"

    val_start: str = "2025-05-01 00:00:00"
    stage1_trials: int = 16
    stage2_trials: int = 8
    topk_stage1: int = 4
    pseudo_recent_days: int = 21
    pretest_rows_cap: int = 1_500_000

    save_trial_preds: bool = False


def parse_args() -> SearchCFG:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=SearchCFG.data_dir)
    p.add_argument("--cache-dir", type=Path, default=SearchCFG.cache_dir)
    p.add_argument("--out-dir", type=Path, default=SearchCFG.out_dir)
    p.add_argument("--seed", type=int, default=SearchCFG.seed)
    p.add_argument("--use-gpu", action="store_true")
    p.add_argument("--devices", type=str, default=SearchCFG.devices)
    p.add_argument("--val-start", type=str, default=SearchCFG.val_start)
    p.add_argument("--stage1-trials", type=int, default=SearchCFG.stage1_trials)
    p.add_argument("--stage2-trials", type=int, default=SearchCFG.stage2_trials)
    p.add_argument("--topk-stage1", type=int, default=SearchCFG.topk_stage1)
    p.add_argument("--pseudo-recent-days", type=int, default=SearchCFG.pseudo_recent_days)
    p.add_argument("--pretest-rows-cap", type=int, default=SearchCFG.pretest_rows_cap)
    p.add_argument("--save-trial-preds", action="store_true")
    args = p.parse_args()

    return SearchCFG(
        data_dir=args.data_dir,
        cache_dir=args.cache_dir,
        out_dir=args.out_dir,
        seed=args.seed,
        use_gpu=args.use_gpu,
        devices=args.devices,
        val_start=args.val_start,
        stage1_trials=args.stage1_trials,
        stage2_trials=args.stage2_trials,
        topk_stage1=args.topk_stage1,
        pseudo_recent_days=args.pseudo_recent_days,
        pretest_rows_cap=args.pretest_rows_cap,
        save_trial_preds=args.save_trial_preds,
    )


# -----------------------------------------------------------------------------
# Utils
# -----------------------------------------------------------------------------


def setup_logging(out_dir: Path) -> logging.Logger:
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("guardian_hparam_search")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    fh = logging.FileHandler(out_dir / "search.log", encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    return logger


def json_default(obj):
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (np.integer, np.int64, np.int32, np.int16, np.int8)):
        return int(obj)
    if isinstance(obj, (np.floating, np.float16, np.float32, np.float64)):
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
    if np.asarray(y_true).sum() <= 0:
        return float("nan")
    return float(average_precision_score(y_true, raw_score))


def sample_choice(rng: random.Random, vals: Sequence):
    return vals[rng.randrange(len(vals))]


# -----------------------------------------------------------------------------
# Priors and cached feature loading
# -----------------------------------------------------------------------------


def _load_labels(data_dir: Path) -> Tuple[pl.LazyFrame, pl.DataFrame]:
    labels_path = data_dir / "train_labels.parquet"
    return pl.scan_parquet(labels_path), pl.read_parquet(labels_path)


def _train_scan_with_expr(data_dir: Path, expr: pl.Expr) -> pl.LazyFrame:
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
    logger: logging.Logger,
) -> pl.DataFrame:
    out_path = cache_dir / f"prior_{key_name}.parquet"
    if out_path.exists():
        logger.info(f"use prior cache -> {out_path.name}")
        return pl.read_parquet(out_path)

    logger.info(f"building prior -> {key_name}")
    lf = _train_scan_with_expr(data_dir, expr)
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


def load_cached_features_for_search(cfg: SearchCFG, logger: logging.Logger) -> Tuple[pd.DataFrame, pd.DataFrame, List[str], List[str], List[str]]:
    labels_lf, labels_df = _load_labels(cfg.data_dir)
    logger.info(f"labels shape: {labels_df.shape}")

    part_paths = [cfg.cache_dir / f"features_part_{i}.parquet" for i in [1, 2, 3]]
    missing = [str(p) for p in part_paths if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing cached feature parts. First run the main pipeline once so it builds:\n" + "\n".join(missing)
        )

    features = pl.concat([pl.scan_parquet(p) for p in part_paths], how="vertical_relaxed").collect(engine="streaming")

    prior_feature_cols: List[str] = []
    for key_name, expr in PRIOR_COL_DEFS.items():
        prior_df = build_prior_table(cfg.data_dir, cfg.cache_dir, labels_lf, key_name, expr, logger)
        features = features.join(prior_df, on=key_name, how="left")
        prior_feature_cols.extend([c for c in prior_df.columns if c != key_name])

    if prior_feature_cols:
        features = features.with_columns([pl.col(c).fill_null(pl.col(c).mean()).alias(c) for c in prior_feature_cols])

    logger.info(f"joined feature table shape: {features.shape}")

    # keep train rows and only late pretest rows for pseudo stage
    max_pretest_ts = features.filter(pl.col("is_pretest")).select(pl.col("event_ts").max()).item()
    late_cutoff = pd.Timestamp(max_pretest_ts) - pd.Timedelta(days=cfg.pseudo_recent_days)

    train_pl = features.filter(pl.col("is_train_sample")).with_columns(pl.col("target_bin").cast(pl.Int8))
    pretest_pl = features.filter(pl.col("is_pretest") & (pl.col("event_ts") >= pl.lit(late_cutoff.to_pydatetime())))

    if cfg.pretest_rows_cap > 0:
        pretest_pl = pretest_pl.sort(["event_ts", "event_id"]).tail(cfg.pretest_rows_cap)

    train_df = train_pl.to_pandas()
    pretest_df = pretest_pl.to_pandas()
    del features, train_pl, pretest_pl
    gc.collect()

    train_df["event_ts"] = pd.to_datetime(train_df["event_ts"])
    pretest_df["event_ts"] = pd.to_datetime(pretest_df["event_ts"])

    feature_cols = [c for c in train_df.columns if c not in META_COLS]
    cat_cols = [c for c in CAT_COLS if c in feature_cols]
    num_cols = [c for c in feature_cols if c not in cat_cols]

    for c in cat_cols:
        train_df[c] = train_df[c].fillna(-1).astype(np.int64)
        if len(pretest_df):
            pretest_df[c] = pretest_df[c].fillna(-1).astype(np.int64)

    medians = train_df[num_cols].median(numeric_only=True)
    train_df[num_cols] = train_df[num_cols].fillna(medians)
    if len(pretest_df):
        pretest_df[num_cols] = pretest_df[num_cols].fillna(medians)

    train_df = train_df.sort_values("event_ts").reset_index(drop=True)
    pretest_df = pretest_df.sort_values("event_ts").reset_index(drop=True)

    logger.info(
        f"prepared data: train_rows={len(train_df):,}, late_pretest_rows={len(pretest_df):,}, "
        f"features={len(feature_cols)}, cat={len(cat_cols)}, num={len(num_cols)}"
    )
    return train_df, pretest_df, feature_cols, cat_cols, num_cols


# -----------------------------------------------------------------------------
# Parameter sampling
# -----------------------------------------------------------------------------


def base_catboost_params(cfg: SearchCFG, trial_cfg: dict) -> Dict[str, object]:
    params: Dict[str, object] = {
        "loss_function": "Logloss",
        "eval_metric": "PRAUC:type=Classic",
        "custom_metric": ["AUC", "Logloss"],
        "iterations": int(trial_cfg["iterations"]),
        "learning_rate": float(trial_cfg["learning_rate"]),
        "depth": int(trial_cfg["depth"]),
        "l2_leaf_reg": float(trial_cfg["l2_leaf_reg"]),
        "random_strength": float(trial_cfg["random_strength"]),
        "border_count": int(trial_cfg["border_count"]),
        "random_seed": int(trial_cfg["seed"]),
        "has_time": True,
        "bootstrap_type": "Bernoulli",
        "subsample": float(trial_cfg["subsample"]),
        "od_type": "Iter",
        "od_wait": int(trial_cfg["od_wait"]),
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


def sample_stage1_cfg(rng: random.Random, seed: int) -> dict:
    return {
        "seed": seed,
        "iterations": sample_choice(rng, [3000, 4500, 6000, 9000, 12000]),
        "learning_rate": sample_choice(rng, [0.02, 0.03, 0.04, 0.05]),
        "depth": sample_choice(rng, [8, 9, 10]),
        "l2_leaf_reg": sample_choice(rng, [4.0, 6.0, 8.0, 12.0, 16.0]),
        "random_strength": sample_choice(rng, [0.0, 0.25, 0.5, 0.75, 1.0]),
        "border_count": sample_choice(rng, [64, 128, 254]),
        "subsample": sample_choice(rng, [0.7, 0.8, 0.9]),
        "od_wait": sample_choice(rng, [300, 450, 600]),
        "recent_border": sample_choice(rng, [
            "2025-01-01 00:00:00",
            "2025-02-01 00:00:00",
            "2025-03-01 00:00:00",
        ]),
        "main_red_weight": sample_choice(rng, [8.0, 10.0, 12.0, 14.0]),
        "main_yellow_weight": sample_choice(rng, [2.0, 2.5, 3.0, 4.0]),
        "susp_labeled_weight": sample_choice(rng, [5.0, 6.0, 7.0, 8.0]),
        "susp_green_weight": sample_choice(rng, [1.0, 1.2, 1.5]),
        "rg_red_weight": sample_choice(rng, [1.8, 2.2, 2.6, 3.0]),
    }


def sample_stage2_cfg(rng: random.Random, base: dict, seed: int) -> dict:
    cfg = dict(base)
    cfg["seed"] = seed

    def jitter_choice(base_val, grid):
        arr = list(grid)
        if base_val not in arr:
            arr.append(base_val)
            arr = sorted(arr)
        idx = arr.index(base_val)
        lo = max(0, idx - 1)
        hi = min(len(arr) - 1, idx + 1)
        return arr[rng.randint(lo, hi)]

    cfg["iterations"] = jitter_choice(base["iterations"], [3000, 4500, 6000, 9000, 12000])
    cfg["learning_rate"] = jitter_choice(base["learning_rate"], [0.02, 0.03, 0.04, 0.05])
    cfg["depth"] = jitter_choice(base["depth"], [8, 9, 10])
    cfg["l2_leaf_reg"] = jitter_choice(base["l2_leaf_reg"], [4.0, 6.0, 8.0, 12.0, 16.0])
    cfg["random_strength"] = jitter_choice(base["random_strength"], [0.0, 0.25, 0.5, 0.75, 1.0])
    cfg["border_count"] = jitter_choice(base["border_count"], [64, 128, 254])
    cfg["subsample"] = jitter_choice(base["subsample"], [0.7, 0.8, 0.9])
    cfg["od_wait"] = jitter_choice(base["od_wait"], [300, 450, 600])
    cfg["recent_border"] = jitter_choice(base["recent_border"], [
        "2025-01-01 00:00:00",
        "2025-02-01 00:00:00",
        "2025-03-01 00:00:00",
    ])
    cfg["main_red_weight"] = jitter_choice(base["main_red_weight"], [8.0, 10.0, 12.0, 14.0])
    cfg["main_yellow_weight"] = jitter_choice(base["main_yellow_weight"], [2.0, 2.5, 3.0, 4.0])
    cfg["susp_labeled_weight"] = jitter_choice(base["susp_labeled_weight"], [5.0, 6.0, 7.0, 8.0])
    cfg["susp_green_weight"] = jitter_choice(base["susp_green_weight"], [1.0, 1.2, 1.5])
    cfg["rg_red_weight"] = jitter_choice(base["rg_red_weight"], [1.8, 2.2, 2.6, 3.0])

    cfg.update({
        "pseudo_pos_quantile": sample_choice(rng, [0.998, 0.999, 0.9995]),
        "pseudo_neg_quantile": sample_choice(rng, [0.01, 0.02, 0.03]),
        "pseudo_susp_pos_quantile": sample_choice(rng, [0.99, 0.992, 0.995]),
        "pseudo_susp_neg_quantile": sample_choice(rng, [0.03, 0.05, 0.08]),
        "pseudo_rg_pos_quantile": sample_choice(rng, [0.65, 0.75, 0.80]),
        "pseudo_pos_min_prob": sample_choice(rng, [0.94, 0.96, 0.985]),
        "pseudo_neg_max_prob": sample_choice(rng, [0.01, 0.015, 0.02]),
        "pseudo_susp_pos_min_prob": sample_choice(rng, [0.78, 0.85, 0.90]),
        "pseudo_susp_neg_max_prob": sample_choice(rng, [0.08, 0.10, 0.12]),
        "pseudo_rg_pos_min_prob": sample_choice(rng, [0.58, 0.65, 0.72]),
        "pseudo_pos_weight": sample_choice(rng, [0.08, 0.12, 0.18]),
        "pseudo_neg_weight": sample_choice(rng, [0.03, 0.05, 0.06]),
        "pseudo_max_pos": sample_choice(rng, [1000, 1500, 3000]),
        "pseudo_max_neg": sample_choice(rng, [40000, 80000, 120000]),
    })
    return cfg


# -----------------------------------------------------------------------------
# Weight helpers
# -----------------------------------------------------------------------------


def make_main_weights(raw_target: np.ndarray, red_w: float, yellow_w: float) -> np.ndarray:
    return np.where(raw_target == 1, red_w, np.where(raw_target == 0, yellow_w, 1.0)).astype(np.float32)


def make_susp_weights(raw_target: np.ndarray, labeled_w: float, green_w: float) -> np.ndarray:
    return np.where(raw_target != -1, labeled_w, green_w).astype(np.float32)


def make_rg_weights(raw_target_labeled: np.ndarray, red_w: float) -> np.ndarray:
    return np.where(raw_target_labeled == 1, red_w, 1.0).astype(np.float32)


# -----------------------------------------------------------------------------
# Model fit / predict
# -----------------------------------------------------------------------------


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
    model_name: str,
) -> Tuple[CatBoostClassifier, int, np.ndarray]:
    train_pool = Pool(X_tr, y_tr, weight=w_tr, cat_features=cat_cols)
    val_pool = Pool(X_val, y_val, weight=w_val, cat_features=cat_cols)

    params_local = dict(params)
    try:
        model = CatBoostClassifier(**params_local)
        model.fit(train_pool, eval_set=val_pool, use_best_model=True)
    except Exception as e:
        logger.warning(f"{model_name}: GPU fit failed, fallback to CPU: {e}")
        params_local.pop("devices", None)
        params_local["task_type"] = "CPU"
        params_local["thread_count"] = max(1, (os.cpu_count() or 8) - 1)
        model = CatBoostClassifier(**params_local)
        model.fit(train_pool, eval_set=val_pool, use_best_model=True)

    val_raw = model.predict(val_pool, prediction_type="RawFormulaVal")
    best_iter = model.get_best_iteration()
    if best_iter is None or best_iter <= 0:
        best_iter = int(params_local.get("iterations", 1000))
    return model, int(best_iter), np.asarray(val_raw, dtype=np.float64)


def refit_full_catboost(
    X: pd.DataFrame,
    y: np.ndarray,
    w: np.ndarray,
    cat_cols: List[str],
    params: Dict[str, object],
    best_iter: int,
) -> CatBoostClassifier:
    params = dict(params)
    params.pop("od_type", None)
    params.pop("od_wait", None)
    params["iterations"] = int(max(300, best_iter))
    pool = Pool(X, y, weight=w.astype(np.float32), cat_features=cat_cols)
    model = CatBoostClassifier(**params)
    model.fit(pool, verbose=False)
    return model


# -----------------------------------------------------------------------------
# Metrics / blend search
# -----------------------------------------------------------------------------


def weekly_scores(df_val: pd.DataFrame, y_val: np.ndarray, raw_pred: np.ndarray) -> Dict[str, float]:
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


def split_pub_priv_like(df_val: pd.DataFrame, y_val: np.ndarray, raw_pred: np.ndarray) -> Tuple[float, float]:
    tmp = df_val[["event_ts"]].copy()
    tmp["y"] = y_val
    tmp["pred"] = raw_pred
    tmp["val_week"] = ((tmp["event_ts"].dt.floor("D") - tmp["event_ts"].min().floor("D")).dt.days // 7) + 1
    pub_mask = tmp["val_week"].isin([1, 3, 5])
    priv_mask = tmp["val_week"].isin([2, 4])
    pub_ap = float(average_precision_score(tmp.loc[pub_mask, "y"], tmp.loc[pub_mask, "pred"])) if tmp.loc[pub_mask, "y"].sum() > 0 else float("nan")
    priv_ap = float(average_precision_score(tmp.loc[priv_mask, "y"], tmp.loc[priv_mask, "pred"])) if tmp.loc[priv_mask, "y"].sum() > 0 else float("nan")
    return pub_ap, priv_ap


def search_blend_weights(
    y_val: np.ndarray,
    pred_main: np.ndarray,
    pred_recent: np.ndarray,
    pred_prod: np.ndarray,
) -> Tuple[Dict[str, float], float]:
    best = {"blend_main": 0.7, "blend_recent": 0.2, "blend_prod": 0.1}
    best_ap = -1.0

    coarse = np.arange(0.0, 1.0001, 0.05)
    for wm in coarse:
        for wr in coarse:
            wp = 1.0 - wm - wr
            if wp < -1e-12 or wp > 1.0:
                continue
            s = wm * pred_main + wr * pred_recent + wp * pred_prod
            ap = average_precision_score(y_val, s)
            if ap > best_ap:
                best_ap = float(ap)
                best = {"blend_main": float(wm), "blend_recent": float(wr), "blend_prod": float(wp)}

    fine = np.arange(-0.08, 0.0801, 0.01)
    wm0, wr0 = best["blend_main"], best["blend_recent"]
    for dm in fine:
        for dr in fine:
            wm = wm0 + dm
            wr = wr0 + dr
            wp = 1.0 - wm - wr
            if wm < 0 or wr < 0 or wp < 0:
                continue
            s = wm * pred_main + wr * pred_recent + wp * pred_prod
            ap = average_precision_score(y_val, s)
            if ap > best_ap:
                best_ap = float(ap)
                best = {"blend_main": float(wm), "blend_recent": float(wr), "blend_prod": float(wp)}

    return best, float(best_ap)


def selection_score(overall_ap: float, pub_ap: float, priv_ap: float) -> float:
    if math.isnan(pub_ap):
        pub_ap = overall_ap
    if math.isnan(priv_ap):
        priv_ap = overall_ap
    gap = abs(pub_ap - priv_ap)
    return 0.70 * overall_ap + 0.20 * priv_ap + 0.10 * min(pub_ap, priv_ap) - 0.05 * gap


# -----------------------------------------------------------------------------
# Pseudo selection
# -----------------------------------------------------------------------------


def select_pretest_pseudo(
    pretest_df: pd.DataFrame,
    feature_cols: List[str],
    cat_cols: List[str],
    model_main: CatBoostClassifier,
    model_recent: CatBoostClassifier,
    model_susp: CatBoostClassifier,
    model_rg: CatBoostClassifier,
    blend_weights: Dict[str, float],
    trial_cfg: dict,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    if len(pretest_df) == 0:
        return pd.DataFrame(), {"used": False, "reason": "empty_pretest"}

    pool = Pool(pretest_df[feature_cols], cat_features=cat_cols)
    raw_main = model_main.predict(pool, prediction_type="RawFormulaVal")
    raw_recent = model_recent.predict(pool, prediction_type="RawFormulaVal")
    raw_susp = model_susp.predict(pool, prediction_type="RawFormulaVal")
    raw_rg = model_rg.predict(pool, prediction_type="RawFormulaVal")
    raw_prod = _logit(_sigmoid(raw_susp) * _sigmoid(raw_rg))

    raw_blend = (
        blend_weights["blend_main"] * raw_main
        + blend_weights["blend_recent"] * raw_recent
        + blend_weights["blend_prod"] * raw_prod
    )

    p_blend = _sigmoid(raw_blend)
    p_susp = _sigmoid(raw_susp)
    p_rg = _sigmoid(raw_rg)

    pos_thr = max(trial_cfg["pseudo_pos_min_prob"], float(np.quantile(p_blend, trial_cfg["pseudo_pos_quantile"])))
    neg_thr = min(trial_cfg["pseudo_neg_max_prob"], float(np.quantile(p_blend, trial_cfg["pseudo_neg_quantile"])))
    susp_pos_thr = max(trial_cfg["pseudo_susp_pos_min_prob"], float(np.quantile(p_susp, trial_cfg["pseudo_susp_pos_quantile"])))
    susp_neg_thr = min(trial_cfg["pseudo_susp_neg_max_prob"], float(np.quantile(p_susp, trial_cfg["pseudo_susp_neg_quantile"])))
    rg_pos_thr = max(trial_cfg["pseudo_rg_pos_min_prob"], float(np.quantile(p_rg, trial_cfg["pseudo_rg_pos_quantile"])))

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

    if len(pos_idx) > trial_cfg["pseudo_max_pos"]:
        order = np.argsort(-p_blend[pos_idx])[: int(trial_cfg["pseudo_max_pos"])]
        pos_idx = pos_idx[order]
    if len(neg_idx) > trial_cfg["pseudo_max_neg"]:
        order = np.argsort(p_blend[neg_idx])[: int(trial_cfg["pseudo_max_neg"])]
        neg_idx = neg_idx[order]

    pos_df = pretest_df.iloc[pos_idx].copy()
    neg_df = pretest_df.iloc[neg_idx].copy()

    pos_df["pseudo_label"] = 1
    pos_df["pseudo_weight"] = float(trial_cfg["pseudo_pos_weight"])
    neg_df["pseudo_label"] = 0
    neg_df["pseudo_weight"] = float(trial_cfg["pseudo_neg_weight"])

    pseudo_df = pd.concat([pos_df, neg_df], axis=0, ignore_index=True)
    if len(pseudo_df):
        pseudo_df = pseudo_df.sort_values("event_ts").reset_index(drop=True)

    stats = {
        "used": True,
        "pretest_rows": int(len(pretest_df)),
        "pseudo_pos": int(len(pos_df)),
        "pseudo_neg": int(len(neg_df)),
        "pos_thr": float(pos_thr),
        "neg_thr": float(neg_thr),
        "susp_pos_thr": float(susp_pos_thr),
        "susp_neg_thr": float(susp_neg_thr),
        "rg_pos_thr": float(rg_pos_thr),
    }
    return pseudo_df, stats


# -----------------------------------------------------------------------------
# Trial execution
# -----------------------------------------------------------------------------


def run_single_trial(
    trial_id: str,
    trial_cfg: dict,
    train_df: pd.DataFrame,
    pretest_df: pd.DataFrame,
    feature_cols: List[str],
    cat_cols: List[str],
    val_start: pd.Timestamp,
    logger: logging.Logger,
    use_pseudo_stage: bool,
    out_dir: Path,
    save_trial_preds: bool,
) -> dict:
    recent_border = pd.Timestamp(trial_cfg["recent_border"])

    val_mask = train_df["event_ts"] >= val_start
    if val_mask.sum() == 0 or (~val_mask).sum() == 0:
        raise RuntimeError("Bad val split: empty train or val fold")

    X_all = train_df[feature_cols]
    raw_target = train_df["train_target_raw"].values
    y_main = train_df["target_bin"].astype(np.int8).values
    base_params = base_catboost_params(
        SearchCFG(use_gpu=False) if False else SearchCFG(use_gpu=False),  # dead placeholder to satisfy type checker idea
        trial_cfg,
    )
    # overwrite device flags from the real run below
    base_params = {k: v for k, v in base_params.items() if k not in ["task_type", "thread_count", "devices"]}

    # rebuild params with the real run mode, while keeping the sampled fields
    params = {
        **base_params,
        "task_type": "GPU" if logger.name and True else base_params.get("task_type", "CPU"),
    }
    # cleaner explicit build:
    params = {
        "loss_function": "Logloss",
        "eval_metric": "PRAUC:type=Classic",
        "custom_metric": ["AUC", "Logloss"],
        "iterations": int(trial_cfg["iterations"]),
        "learning_rate": float(trial_cfg["learning_rate"]),
        "depth": int(trial_cfg["depth"]),
        "l2_leaf_reg": float(trial_cfg["l2_leaf_reg"]),
        "random_strength": float(trial_cfg["random_strength"]),
        "border_count": int(trial_cfg["border_count"]),
        "random_seed": int(trial_cfg["seed"]),
        "has_time": True,
        "bootstrap_type": "Bernoulli",
        "subsample": float(trial_cfg["subsample"]),
        "od_type": "Iter",
        "od_wait": int(trial_cfg["od_wait"]),
        "allow_writing_files": False,
        "verbose": 200,
        "metric_period": 100,
        "grow_policy": "SymmetricTree",
    }
    # runtime will patch GPU/CPU below from env stored on logger object
    runtime_use_gpu = getattr(logger, "_runtime_use_gpu", False)
    runtime_devices = getattr(logger, "_runtime_devices", "0")
    if runtime_use_gpu:
        params.update({"task_type": "GPU", "devices": runtime_devices})
    else:
        params.update({"task_type": "CPU", "thread_count": max(1, (os.cpu_count() or 8) - 1)})

    # MAIN
    w_main = make_main_weights(raw_target, trial_cfg["main_red_weight"], trial_cfg["main_yellow_weight"])
    model_main, best_iter_main, pred_main_val = fit_catboost_with_holdout(
        X_all.loc[~val_mask], y_main[~val_mask], w_main[~val_mask],
        X_all.loc[val_mask], y_main[val_mask], w_main[val_mask],
        cat_cols, params, logger, f"{trial_id} MAIN"
    )

    # RECENT
    recent_mask = (train_df["event_ts"] >= recent_border) | (train_df["train_target_raw"] != -1)
    recent_train_mask = recent_mask & (~val_mask)
    recent_val_mask = recent_mask & val_mask
    w_recent = make_main_weights(
        train_df.loc[recent_mask, "train_target_raw"].values,
        trial_cfg["main_red_weight"],
        trial_cfg["main_yellow_weight"],
    )
    model_recent, best_iter_recent, _ = fit_catboost_with_holdout(
        train_df.loc[recent_train_mask, feature_cols],
        train_df.loc[recent_train_mask, "target_bin"].astype(np.int8).values,
        make_main_weights(train_df.loc[recent_train_mask, "train_target_raw"].values, trial_cfg["main_red_weight"], trial_cfg["main_yellow_weight"]),
        train_df.loc[recent_val_mask, feature_cols],
        train_df.loc[recent_val_mask, "target_bin"].astype(np.int8).values,
        make_main_weights(train_df.loc[recent_val_mask, "train_target_raw"].values, trial_cfg["main_red_weight"], trial_cfg["main_yellow_weight"]),
        cat_cols, params, logger, f"{trial_id} RECENT"
    )

    # SUSP
    y_susp = (raw_target != -1).astype(np.int8)
    w_susp = make_susp_weights(raw_target, trial_cfg["susp_labeled_weight"], trial_cfg["susp_green_weight"])
    model_susp, best_iter_susp, pred_susp_val = fit_catboost_with_holdout(
        X_all.loc[~val_mask], y_susp[~val_mask], w_susp[~val_mask],
        X_all.loc[val_mask], y_susp[val_mask], w_susp[val_mask],
        cat_cols, params, logger, f"{trial_id} SUSP"
    )

    # RG
    labeled_mask = train_df["train_target_raw"].values != -1
    labeled_train_mask = labeled_mask & (~val_mask)
    labeled_val_mask = labeled_mask & val_mask
    y_rg_all = train_df.loc[labeled_mask, "target_bin"].astype(np.int8).values
    w_rg_all = make_rg_weights(train_df.loc[labeled_mask, "train_target_raw"].values, trial_cfg["rg_red_weight"])
    model_rg, best_iter_rg, _ = fit_catboost_with_holdout(
        train_df.loc[labeled_train_mask, feature_cols],
        train_df.loc[labeled_train_mask, "target_bin"].astype(np.int8).values,
        make_rg_weights(train_df.loc[labeled_train_mask, "train_target_raw"].values, trial_cfg["rg_red_weight"]),
        train_df.loc[labeled_val_mask, feature_cols],
        train_df.loc[labeled_val_mask, "target_bin"].astype(np.int8).values,
        make_rg_weights(train_df.loc[labeled_val_mask, "train_target_raw"].values, trial_cfg["rg_red_weight"]),
        cat_cols, params, logger, f"{trial_id} RG"
    )

    val_pool = Pool(train_df.loc[val_mask, feature_cols], train_df.loc[val_mask, "target_bin"].astype(np.int8).values, cat_features=cat_cols)
    pred_recent_val = model_recent.predict(val_pool, prediction_type="RawFormulaVal")
    pred_rg_val = model_rg.predict(val_pool, prediction_type="RawFormulaVal")
    pred_prod_val = _logit(_sigmoid(pred_susp_val) * _sigmoid(pred_rg_val))

    y_val = train_df.loc[val_mask, "target_bin"].astype(np.int8).values
    blend_w, blend_ap = search_blend_weights(y_val, pred_main_val, pred_recent_val, pred_prod_val)
    pred_blend_val = (
        blend_w["blend_main"] * pred_main_val
        + blend_w["blend_recent"] * pred_recent_val
        + blend_w["blend_prod"] * pred_prod_val
    )

    pub_ap, priv_ap = split_pub_priv_like(train_df.loc[val_mask], y_val, pred_blend_val)
    sel_score = selection_score(blend_ap, pub_ap, priv_ap)

    weekly = weekly_scores(train_df.loc[val_mask], y_val, pred_blend_val)
    result = {
        "trial_id": trial_id,
        "stage": "stage1" if not use_pseudo_stage else "stage2",
        "cfg": dict(trial_cfg),
        "best_iter_main": int(best_iter_main),
        "best_iter_recent": int(best_iter_recent),
        "best_iter_susp": int(best_iter_susp),
        "best_iter_rg": int(best_iter_rg),
        "ap_main": safe_ap(y_val, pred_main_val),
        "ap_recent": safe_ap(y_val, pred_recent_val),
        "ap_susp": safe_ap(y_val, pred_susp_val),
        "ap_rg": safe_ap(y_val, pred_rg_val),
        "ap_prod": safe_ap(y_val, pred_prod_val),
        "ap_blend": float(blend_ap),
        "blend_weights": dict(blend_w),
        "weekly": weekly,
        "pub_like_ap": float(pub_ap),
        "priv_like_ap": float(priv_ap),
        "selection_score": float(sel_score),
    }

    if save_trial_preds:
        pred_path = out_dir / f"{trial_id}_val_preds.parquet"
        pd.DataFrame({
            "event_id": train_df.loc[val_mask, "event_id"].values,
            "target": y_val,
            "pred_main": pred_main_val,
            "pred_recent": pred_recent_val,
            "pred_susp": pred_susp_val,
            "pred_rg": pred_rg_val,
            "pred_prod": pred_prod_val,
            "pred_blend": pred_blend_val,
        }).to_parquet(pred_path, index=False)
        result["val_pred_path"] = str(pred_path)

    if not use_pseudo_stage:
        return result

    pseudo_df, pseudo_stats = select_pretest_pseudo(
        pretest_df=pretest_df,
        feature_cols=feature_cols,
        cat_cols=cat_cols,
        model_main=model_main,
        model_recent=model_recent,
        model_susp=model_susp,
        model_rg=model_rg,
        blend_weights=blend_w,
        trial_cfg=trial_cfg,
    )
    result["pseudo_stats"] = pseudo_stats

    # Refit MAIN and RECENT only. SUSP and RG are left as teachers.
    if len(pseudo_df) > 0:
        X_main_full = pd.concat([train_df[feature_cols], pseudo_df[feature_cols]], axis=0, ignore_index=True)
        y_main_full = np.concatenate([train_df["target_bin"].astype(np.int8).values, pseudo_df["pseudo_label"].astype(np.int8).values])
        w_main_full = np.concatenate([
            make_main_weights(train_df["train_target_raw"].values, trial_cfg["main_red_weight"], trial_cfg["main_yellow_weight"]),
            pseudo_df["pseudo_weight"].astype(np.float32).values,
        ])
        model_main_refit = refit_full_catboost(X_main_full, y_main_full, w_main_full, cat_cols, params, best_iter_main)

        X_recent_full = train_df.loc[recent_mask, feature_cols].copy()
        y_recent_full = train_df.loc[recent_mask, "target_bin"].astype(np.int8).values.copy()
        w_recent_full = make_main_weights(train_df.loc[recent_mask, "train_target_raw"].values, trial_cfg["main_red_weight"], trial_cfg["main_yellow_weight"])
        X_recent_full = pd.concat([X_recent_full, pseudo_df[feature_cols]], axis=0, ignore_index=True)
        y_recent_full = np.concatenate([y_recent_full, pseudo_df["pseudo_label"].astype(np.int8).values])
        w_recent_full = np.concatenate([w_recent_full, pseudo_df["pseudo_weight"].astype(np.float32).values])
        model_recent_refit = refit_full_catboost(X_recent_full, y_recent_full, w_recent_full, cat_cols, params, best_iter_recent)

        pred_main_val_refit = model_main_refit.predict(val_pool, prediction_type="RawFormulaVal")
        pred_recent_val_refit = model_recent_refit.predict(val_pool, prediction_type="RawFormulaVal")
        blend_w2, blend_ap2 = search_blend_weights(y_val, pred_main_val_refit, pred_recent_val_refit, pred_prod_val)
        pred_blend_val_refit = (
            blend_w2["blend_main"] * pred_main_val_refit
            + blend_w2["blend_recent"] * pred_recent_val_refit
            + blend_w2["blend_prod"] * pred_prod_val
        )
        pub_ap2, priv_ap2 = split_pub_priv_like(train_df.loc[val_mask], y_val, pred_blend_val_refit)
        sel_score2 = selection_score(blend_ap2, pub_ap2, priv_ap2)

        result.update({
            "ap_main_refit": safe_ap(y_val, pred_main_val_refit),
            "ap_recent_refit": safe_ap(y_val, pred_recent_val_refit),
            "ap_blend_refit": float(blend_ap2),
            "blend_weights_refit": dict(blend_w2),
            "pub_like_ap_refit": float(pub_ap2),
            "priv_like_ap_refit": float(priv_ap2),
            "selection_score_refit": float(sel_score2),
        })
    else:
        result.update({
            "ap_main_refit": result["ap_main"],
            "ap_recent_refit": result["ap_recent"],
            "ap_blend_refit": result["ap_blend"],
            "blend_weights_refit": result["blend_weights"],
            "pub_like_ap_refit": result["pub_like_ap"],
            "priv_like_ap_refit": result["priv_like_ap"],
            "selection_score_refit": result["selection_score"],
        })

    gc.collect()
    return result


# -----------------------------------------------------------------------------
# Main search
# -----------------------------------------------------------------------------


def flatten_result(res: dict) -> dict:
    row = {
        "trial_id": res["trial_id"],
        "stage": res["stage"],
        "ap_main": res.get("ap_main"),
        "ap_recent": res.get("ap_recent"),
        "ap_susp": res.get("ap_susp"),
        "ap_rg": res.get("ap_rg"),
        "ap_prod": res.get("ap_prod"),
        "ap_blend": res.get("ap_blend"),
        "pub_like_ap": res.get("pub_like_ap"),
        "priv_like_ap": res.get("priv_like_ap"),
        "selection_score": res.get("selection_score"),
        "ap_main_refit": res.get("ap_main_refit"),
        "ap_recent_refit": res.get("ap_recent_refit"),
        "ap_blend_refit": res.get("ap_blend_refit"),
        "pub_like_ap_refit": res.get("pub_like_ap_refit"),
        "priv_like_ap_refit": res.get("priv_like_ap_refit"),
        "selection_score_refit": res.get("selection_score_refit"),
        "pseudo_pos": (res.get("pseudo_stats") or {}).get("pseudo_pos"),
        "pseudo_neg": (res.get("pseudo_stats") or {}).get("pseudo_neg"),
    }
    for k, v in res.get("cfg", {}).items():
        row[f"cfg__{k}"] = v
    for k, v in res.get("blend_weights", {}).items():
        row[f"blend__{k}"] = v
    for k, v in res.get("blend_weights_refit", {}).items():
        row[f"blend_refit__{k}"] = v
    return row


def best_score_from_result(res: dict) -> float:
    if res["stage"] == "stage2":
        return float(res.get("selection_score_refit", res.get("selection_score", -1.0)))
    return float(res.get("selection_score", -1.0))


def make_best_cfg_patch(best: dict) -> dict:
    cfg = dict(best["cfg"])
    patch = {
        "iterations": cfg["iterations"],
        "learning_rate": cfg["learning_rate"],
        "depth": cfg["depth"],
        "l2_leaf_reg": cfg["l2_leaf_reg"],
        "random_strength": cfg["random_strength"],
        "border_count": cfg["border_count"],
        "od_wait": cfg["od_wait"],
        "recent_border": cfg["recent_border"],
        "main_red_weight": cfg["main_red_weight"],
        "main_yellow_weight": cfg["main_yellow_weight"],
        "susp_labeled_weight": cfg["susp_labeled_weight"],
        "susp_green_weight": cfg["susp_green_weight"],
        "rg_red_weight": cfg["rg_red_weight"],
    }
    if best["stage"] == "stage2":
        for k in [
            "pseudo_pos_quantile", "pseudo_neg_quantile",
            "pseudo_susp_pos_quantile", "pseudo_susp_neg_quantile",
            "pseudo_rg_pos_quantile", "pseudo_pos_min_prob",
            "pseudo_neg_max_prob", "pseudo_susp_pos_min_prob",
            "pseudo_susp_neg_max_prob", "pseudo_rg_pos_min_prob",
            "pseudo_pos_weight", "pseudo_neg_weight",
            "pseudo_max_pos", "pseudo_max_neg",
        ]:
            patch[k] = cfg[k]
        patch["blend_weights"] = best.get("blend_weights_refit", best.get("blend_weights", {}))
    else:
        patch["blend_weights"] = best.get("blend_weights", {})
    return patch


def main() -> None:
    cfg = parse_args()
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(cfg.out_dir)
    setattr(logger, "_runtime_use_gpu", cfg.use_gpu)
    setattr(logger, "_runtime_devices", cfg.devices)

    logger.info("start hparam search")
    logger.info(json.dumps(asdict(cfg), ensure_ascii=False, indent=2, default=json_default))

    rng = random.Random(cfg.seed)
    np.random.seed(cfg.seed)

    train_df, pretest_df, feature_cols, cat_cols, num_cols = load_cached_features_for_search(cfg, logger)
    val_start = pd.Timestamp(cfg.val_start)

    all_results: List[dict] = []

    # Stage 1
    logger.info("stage1 search start")
    for t in range(cfg.stage1_trials):
        trial_seed = cfg.seed + 1000 + t
        trial_cfg = sample_stage1_cfg(rng, trial_seed)
        trial_id = f"stage1_{t:03d}"
        logger.info(f"run {trial_id}")
        res = run_single_trial(
            trial_id=trial_id,
            trial_cfg=trial_cfg,
            train_df=train_df,
            pretest_df=pretest_df,
            feature_cols=feature_cols,
            cat_cols=cat_cols,
            val_start=val_start,
            logger=logger,
            use_pseudo_stage=False,
            out_dir=cfg.out_dir,
            save_trial_preds=cfg.save_trial_preds,
        )
        all_results.append(res)
        save_json(cfg.out_dir / "last_trial.json", res)
        pd.DataFrame([flatten_result(x) for x in all_results]).to_csv(cfg.out_dir / "trial_table.csv", index=False)
        logger.info(
            f"{trial_id} done: ap_blend={res['ap_blend']:.6f}, pub_like={res['pub_like_ap']:.6f}, "
            f"priv_like={res['priv_like_ap']:.6f}, selection={res['selection_score']:.6f}"
        )

    stage1_sorted = sorted(all_results, key=best_score_from_result, reverse=True)
    top_stage1 = stage1_sorted[: max(1, cfg.topk_stage1)]
    save_json(cfg.out_dir / "top_stage1.json", {"results": top_stage1})

    # Stage 2
    logger.info("stage2 search start")
    for t in range(cfg.stage2_trials):
        base = top_stage1[t % len(top_stage1)]["cfg"]
        trial_seed = cfg.seed + 5000 + t
        trial_cfg = sample_stage2_cfg(rng, base, trial_seed)
        trial_id = f"stage2_{t:03d}"
        logger.info(f"run {trial_id}")
        res = run_single_trial(
            trial_id=trial_id,
            trial_cfg=trial_cfg,
            train_df=train_df,
            pretest_df=pretest_df,
            feature_cols=feature_cols,
            cat_cols=cat_cols,
            val_start=val_start,
            logger=logger,
            use_pseudo_stage=True,
            out_dir=cfg.out_dir,
            save_trial_preds=cfg.save_trial_preds,
        )
        all_results.append(res)
        save_json(cfg.out_dir / "last_trial.json", res)
        pd.DataFrame([flatten_result(x) for x in all_results]).to_csv(cfg.out_dir / "trial_table.csv", index=False)
        logger.info(
            f"{trial_id} done: ap_blend_refit={res.get('ap_blend_refit', float('nan')):.6f}, "
            f"pub_like_refit={res.get('pub_like_ap_refit', float('nan')):.6f}, "
            f"priv_like_refit={res.get('priv_like_ap_refit', float('nan')):.6f}, "
            f"selection_refit={res.get('selection_score_refit', float('nan')):.6f}"
        )

    best = sorted(all_results, key=best_score_from_result, reverse=True)[0]
    best_patch = make_best_cfg_patch(best)

    save_json(cfg.out_dir / "best_result.json", best)
    save_json(cfg.out_dir / "best_cfg_patch.json", best_patch)

    summary = {
        "best_trial_id": best["trial_id"],
        "best_stage": best["stage"],
        "best_score": best_score_from_result(best),
        "best_ap_blend": best.get("ap_blend_refit", best.get("ap_blend")),
        "best_pub_like_ap": best.get("pub_like_ap_refit", best.get("pub_like_ap")),
        "best_priv_like_ap": best.get("priv_like_ap_refit", best.get("priv_like_ap")),
        "best_cfg_patch_path": str(cfg.out_dir / "best_cfg_patch.json"),
        "trial_table_path": str(cfg.out_dir / "trial_table.csv"),
    }
    save_json(cfg.out_dir / "search_summary.json", summary)

    with (cfg.out_dir / "best_cli.txt").open("w", encoding="utf-8") as f:
        f.write(
            "# перенеси эти параметры в основной CFG / CLI\n"
            + json.dumps(best_patch, ensure_ascii=False, indent=2, default=json_default)
            + "\n"
        )

    logger.info("search done")
    logger.info(json.dumps(summary, ensure_ascii=False, indent=2, default=json_default))


if __name__ == "__main__":
    main()
