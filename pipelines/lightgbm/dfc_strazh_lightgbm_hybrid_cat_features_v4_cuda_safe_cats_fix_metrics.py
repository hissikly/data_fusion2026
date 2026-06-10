#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import logging
import os
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
from sklearn.metrics import average_precision_score


# =========================
# Dynamic module loading
# =========================

def _load_module(module_name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import module from {file_path}")
    module = importlib.util.module_from_spec(spec)
    # Important for Python 3.12 + dataclasses in dynamically loaded modules:
    # the module must be visible in sys.modules before exec_module().
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(module_name, None)
        raise
    return module


# =========================
# Config
# =========================

@dataclass
class RunConfig:
    data_dir: Path
    cache_dir: Path
    output_dir: Path
    cat_features_source: Path
    lgb_source: Path

    neg_sample_mod_recent: int = 10
    neg_sample_mod_old: int = 30
    neg_sample_border: str = "2025-04-01 00:00:00"

    val_start: str = "2025-05-01 00:00:00"
    recent_border: str = "2025-02-01 00:00:00"

    random_seed: int = 42
    force_rebuild_features: bool = False
    force_rebuild_priors: bool = False
    add_category_priors: bool = True
    use_gpu: bool = True
    retrain_on_full: bool = True
    use_pseudolabeling: bool = True

    pseudo_red_min: float = 0.995
    pseudo_susp_red_min: float = 0.98
    pseudo_rg_red_min: float = 0.90
    pseudo_green_max: float = 0.005
    pseudo_susp_green_max: float = 0.02
    pseudo_yellow_susp_min: float = 0.98
    pseudo_rg_yellow_max: float = 0.08
    pseudo_blend_yellow_max: float = 0.25
    pseudo_max_red: int = 15000
    pseudo_max_yellow: int = 25000
    pseudo_max_green: int = 120000
    pseudo_weight_red: float = 0.80
    pseudo_weight_yellow: float = 0.60
    pseudo_weight_green: float = 0.35

    parts: Tuple[int, ...] = (1, 2, 3)
    log_every: int = 200
    feature_customer_buckets: int = 16
    high_card_hash_buckets: int = 4096
    cuda_max_bin: int = 31
    cuda_min_data_in_bin: int = 20
    cuda_bin_construct_sample_cnt: int = 200000
    cuda_max_cat_threshold: int = 16
    cuda_max_cat_to_onehot: int = 1
    cuda_max_native_cat_card: int = 64

    def val_start_ts(self) -> pd.Timestamp:
        return pd.Timestamp(self.val_start)

    def recent_border_ts(self) -> pd.Timestamp:
        return pd.Timestamp(self.recent_border)

    def neg_sample_border_ts(self) -> pd.Timestamp:
        return pd.Timestamp(self.neg_sample_border)


def parse_args() -> RunConfig:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--cache-dir", type=Path, default=Path("cache_lgb_hybrid_cat"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs_lgb_hybrid_cat"))
    parser.add_argument(
        "--cat-features-source",
        type=Path,
        default=Path("dfc_strazh_catboost_pipeline_pseudolabel_honest_v5_diskbacked_full_fixed3_pseudobugfix_0.1401.py"),
    )
    parser.add_argument(
        "--lgb-source",
        type=Path,
        default=Path("dfc_strazh_lightgbm_pipeline_pseudolabel_honest_v3_ars_0.1382.py"),
    )

    parser.add_argument("--neg-sample-mod-recent", type=int, default=10)
    parser.add_argument("--neg-sample-mod-old", type=int, default=30)
    parser.add_argument("--neg-sample-border", type=str, default="2025-04-01 00:00:00")

    parser.add_argument("--val-start", type=str, default="2025-05-01 00:00:00")
    parser.add_argument("--recent-border", type=str, default="2025-02-01 00:00:00")

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force-rebuild-features", action="store_true")
    parser.add_argument("--force-rebuild-priors", action="store_true")
    parser.add_argument("--no-category-priors", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--no-retrain-on-full", action="store_true")
    parser.add_argument("--no-pseudolabeling", action="store_true")
    parser.add_argument("--feature-customer-buckets", type=int, default=16)
    parser.add_argument("--high-card-hash-buckets", type=int, default=4096)
    parser.add_argument("--cuda-max-bin", type=int, default=31)
    parser.add_argument("--cuda-min-data-in-bin", type=int, default=20)
    parser.add_argument("--cuda-bin-construct-sample-cnt", type=int, default=200000)
    parser.add_argument("--cuda-max-cat-threshold", type=int, default=16)
    parser.add_argument("--cuda-max-cat-to-onehot", type=int, default=1)
    parser.add_argument("--cuda-max-native-cat-card", type=int, default=64)

    parser.add_argument("--pseudo-red-min", type=float, default=0.995)
    parser.add_argument("--pseudo-susp-red-min", type=float, default=0.98)
    parser.add_argument("--pseudo-rg-red-min", type=float, default=0.90)
    parser.add_argument("--pseudo-green-max", type=float, default=0.005)
    parser.add_argument("--pseudo-susp-green-max", type=float, default=0.02)
    parser.add_argument("--pseudo-yellow-susp-min", type=float, default=0.98)
    parser.add_argument("--pseudo-rg-yellow-max", type=float, default=0.08)
    parser.add_argument("--pseudo-blend-yellow-max", type=float, default=0.25)
    parser.add_argument("--pseudo-max-red", type=int, default=15000)
    parser.add_argument("--pseudo-max-yellow", type=int, default=25000)
    parser.add_argument("--pseudo-max-green", type=int, default=120000)
    parser.add_argument("--pseudo-weight-red", type=float, default=0.80)
    parser.add_argument("--pseudo-weight-yellow", type=float, default=0.60)
    parser.add_argument("--pseudo-weight-green", type=float, default=0.35)

    args = parser.parse_args()
    return RunConfig(
        data_dir=args.data_dir,
        cache_dir=args.cache_dir,
        output_dir=args.output_dir,
        cat_features_source=args.cat_features_source,
        lgb_source=args.lgb_source,
        neg_sample_mod_recent=args.neg_sample_mod_recent,
        neg_sample_mod_old=args.neg_sample_mod_old,
        neg_sample_border=args.neg_sample_border,
        val_start=args.val_start,
        recent_border=args.recent_border,
        random_seed=args.seed,
        force_rebuild_features=args.force_rebuild_features,
        force_rebuild_priors=args.force_rebuild_priors,
        add_category_priors=not args.no_category_priors,
        use_gpu=not args.cpu,
        retrain_on_full=not args.no_retrain_on_full,
        use_pseudolabeling=not args.no_pseudolabeling,
        pseudo_red_min=args.pseudo_red_min,
        pseudo_susp_red_min=args.pseudo_susp_red_min,
        pseudo_rg_red_min=args.pseudo_rg_red_min,
        pseudo_green_max=args.pseudo_green_max,
        pseudo_susp_green_max=args.pseudo_susp_green_max,
        pseudo_yellow_susp_min=args.pseudo_yellow_susp_min,
        pseudo_rg_yellow_max=args.pseudo_rg_yellow_max,
        pseudo_blend_yellow_max=args.pseudo_blend_yellow_max,
        pseudo_max_red=args.pseudo_max_red,
        pseudo_max_yellow=args.pseudo_max_yellow,
        pseudo_max_green=args.pseudo_max_green,
        pseudo_weight_red=args.pseudo_weight_red,
        pseudo_weight_yellow=args.pseudo_weight_yellow,
        pseudo_weight_green=args.pseudo_weight_green,
        feature_customer_buckets=max(1, args.feature_customer_buckets),
        high_card_hash_buckets=max(128, args.high_card_hash_buckets),
    )


# =========================
# Logging / utils
# =========================

def setup_logging(output_dir: Path) -> logging.Logger:
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("dfc_strazh_lgb_hybrid_cat")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    ts = time.strftime("%Y%m%d_%H%M%S")
    log_path = output_dir / f"run_{ts}.log"
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    logger.info("Log file: %s", log_path)
    return logger


def save_metrics(output_dir: Path, payload: Dict[str, object]) -> None:
    with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, default=str)


def save_blend_search(output_dir: Path, blend_df: pd.DataFrame) -> None:
    blend_df.to_csv(output_dir / "blend_grid.csv", index=False)


# =========================
# LightGBM-specific helpers
# =========================

LGBM_DROP_COLS = [
    "customer_id",
    "device_fp",
    "pair_event_type_subtype",
    "pair_event_desc_mcc",
    "pair_timezone_os",
    "pair_mcc_pos",
    "session_id",
    "transition_desc_prev_to_curr",
    "transition_mcc_prev_to_curr",
    "transition_subtype_prev_to_curr",
    "transition_device_prev_to_curr",
    "transition_type_subtype_prev_to_curr",
]

LGBM_NATIVE_CAT_COLS = [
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
]


def _preferred_device_sequence(use_gpu: bool) -> List[str]:
    if not use_gpu:
        return ["cpu"]
    return ["cuda"]


def _task_lgbm_params(task_name: str, seed: int, device_type: str, cfg: RunConfig) -> Tuple[Dict[str, object], int, int]:
    num_threads = max(4, min(32, (os.cpu_count() or 16)))
    max_bin = cfg.cuda_max_bin if device_type == "cuda" else (127 if device_type == "gpu" else 255)

    base: Dict[str, object] = {
        "objective": "binary",
        "metric": "average_precision",
        "boosting_type": "gbdt",
        "learning_rate": 0.03,
        "num_leaves": 191,
        "max_depth": -1,
        "min_data_in_leaf": 768,
        "min_sum_hessian_in_leaf": 1e-2,
        "feature_fraction": 0.72,
        "bagging_fraction": 0.82,
        "bagging_freq": 1,
        "lambda_l1": 0.0,
        "lambda_l2": 18.0,
        "min_gain_to_split": 0.0,
        "max_bin": max_bin,
        "min_data_in_bin": 10,
        "bin_construct_sample_cnt": 400_000,
        "max_cat_threshold": 64,
        "max_cat_to_onehot": 8,
        "cat_l2": 25.0,
        "cat_smooth": 25.0,
        "feature_fraction_seed": seed + 11,
        "bagging_seed": seed + 17,
        "data_random_seed": seed + 23,
        "seed": seed,
        "verbosity": -1,
        "num_threads": num_threads,
        "device_type": device_type,
        "feature_pre_filter": True,
        "is_enable_sparse": True,
        "enable_bundle": True,
    }
    num_boost_round = 7000
    early_stopping_rounds = 350

    if task_name == "main":
        base.update({
            "learning_rate": 0.028,
            "num_leaves": 191,
            "min_data_in_leaf": 896,
            "feature_fraction": 0.70,
            "bagging_fraction": 0.82,
            "lambda_l2": 20.0,
        })
    elif task_name == "recent":
        base.update({
            "learning_rate": 0.030,
            "num_leaves": 223,
            "min_data_in_leaf": 640,
            "feature_fraction": 0.74,
            "bagging_fraction": 0.86,
            "lambda_l2": 16.0,
        })
    elif task_name == "susp":
        base.update({
            "learning_rate": 0.034,
            "num_leaves": 127,
            "min_data_in_leaf": 1280,
            "feature_fraction": 0.68,
            "bagging_fraction": 0.82,
            "lambda_l2": 24.0,
        })
    elif task_name == "rg":
        base.update({
            "learning_rate": 0.035,
            "num_leaves": 95,
            "min_data_in_leaf": 192,
            "feature_fraction": 0.78,
            "bagging_fraction": 0.90,
            "lambda_l2": 26.0,
        })
    else:
        raise ValueError(f"Unknown task: {task_name}")

    if device_type == "cpu":
        base.update({"deterministic": True, "force_col_wise": True})
    elif device_type == "cuda":
        base.update({
            "max_bin": int(cfg.cuda_max_bin),
            "min_data_in_bin": int(cfg.cuda_min_data_in_bin),
            "bin_construct_sample_cnt": int(cfg.cuda_bin_construct_sample_cnt),
            "max_cat_threshold": int(cfg.cuda_max_cat_threshold),
            "max_cat_to_onehot": int(cfg.cuda_max_cat_to_onehot),
            "cat_l2": 40.0,
            "cat_smooth": 40.0,
            "min_data_per_group": 200,
        })
    else:
        base["max_bin"] = min(int(base["max_bin"]), 127)

    return base, num_boost_round, early_stopping_rounds


def _compact_nonnegative_int_series(series: pd.Series) -> pd.Series:
    arr = pd.to_numeric(series, errors="coerce").fillna(0).to_numpy(dtype=np.int64, copy=False)
    if arr.size:
        arr = np.where(arr < 0, 0, arr)
        maxv = int(arr.max())
    else:
        maxv = 0
    if maxv <= np.iinfo(np.uint8).max:
        arr2 = arr.astype(np.uint8, copy=False)
    elif maxv <= np.iinfo(np.uint16).max:
        arr2 = arr.astype(np.uint16, copy=False)
    elif maxv <= np.iinfo(np.uint32).max:
        arr2 = arr.astype(np.uint32, copy=False)
    else:
        arr2 = arr.astype(np.int64, copy=False)
    return pd.Series(arr2, index=series.index, copy=False)


def _compact_float32_series(series: pd.Series) -> pd.Series:
    arr = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float32, copy=True)
    if arr.size:
        arr[~np.isfinite(arr)] = 0.0
    return pd.Series(arr, index=series.index, copy=False)


def _select_cuda_safe_cat_cols(df: pd.DataFrame, cat_cols: List[str], cfg: RunConfig) -> List[str]:
    """Keep only low-cardinality native categoricals for CUDA.

    High-cardinality categorical features are better treated as numeric in LightGBM for stability,
    and the docs note this often works better for high-cardinality categories.
    """
    if df.empty:
        return []
    safe: List[str] = []
    max_card = int(cfg.cuda_max_native_cat_card)
    for c in cat_cols:
        if c not in df.columns:
            continue
        # Extra hash-bucket columns are intentionally treated as numeric on CUDA.
        if c.endswith('__hb'):
            continue
        try:
            nuniq = int(pd.Series(df[c]).nunique(dropna=True))
        except Exception:
            continue
        if nuniq <= max_card:
            safe.append(c)
    return safe


def _ensure_lgbm_frame(df: pd.DataFrame, feature_cols: List[str], cat_cols: List[str]) -> pd.DataFrame:
    cat_set = set(cat_cols)
    cols: Dict[str, pd.Series] = {}
    for c in feature_cols:
        s = df[c]
        cols[c] = _compact_nonnegative_int_series(s) if c in cat_set else _compact_float32_series(s)
    out = pd.DataFrame(cols, copy=False)
    return out


def fit_lightgbm_with_holdout(
    logger: logging.Logger,
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    feature_cols: List[str],
    cat_cols: List[str],
    random_seed: int,
    use_gpu: bool,
    log_every: int,
    model_name: str,
    cfg: RunConfig,
) -> Tuple[lgb.Booster, int, float, Dict[str, object]]:
    X_tr_lgb = _ensure_lgbm_frame(X_tr, feature_cols, cat_cols)
    X_val_lgb = _ensure_lgbm_frame(X_val, feature_cols, cat_cols)

    last_err: Optional[Exception] = None
    for device_type in _preferred_device_sequence(use_gpu):
        params, num_boost_round, early_stopping_rounds = _task_lgbm_params(model_name, seed=random_seed, device_type=device_type, cfg=cfg)
        try:
            logger.info(
                "[%s] preparing datasets on device=%s | train_rows=%s val_rows=%s n_features=%s max_bin=%s bin_construct_sample_cnt=%s max_cat_threshold=%s max_cat_to_onehot=%s",
                model_name, device_type, len(X_tr_lgb), len(X_val_lgb), len(feature_cols),
                params.get("max_bin"), params.get("bin_construct_sample_cnt"), params.get("max_cat_threshold"), params.get("max_cat_to_onehot"),
            )
            train_set = lgb.Dataset(
                X_tr_lgb,
                label=y_tr,
                weight=w_tr,
                feature_name=feature_cols,
                categorical_feature=cat_cols,
                free_raw_data=True,
                params=params,
            )
            valid_set = lgb.Dataset(
                X_val_lgb,
                label=y_val,
                feature_name=feature_cols,
                categorical_feature=cat_cols,
                reference=train_set,
                free_raw_data=True,
                params=params,
            )
            train_set.construct()
            valid_set.construct()
            del X_tr_lgb
            gc.collect()

            booster = lgb.train(
                params=params,
                train_set=train_set,
                num_boost_round=num_boost_round,
                valid_sets=[valid_set],
                valid_names=["valid"],
                callbacks=[
                    lgb.early_stopping(stopping_rounds=early_stopping_rounds, first_metric_only=True, verbose=True),
                    lgb.log_evaluation(period=log_every),
                ],
            )
            best_iter = int(booster.best_iteration or num_boost_round)
            val_raw = booster.predict(X_val_lgb, num_iteration=best_iter, raw_score=True)
            val_ap = average_precision_score(y_val, val_raw)
            logger.info("[%s] device=%s best_iter=%s val_pr_auc=%.6f", model_name, device_type, best_iter, val_ap)
            used_params = dict(params)
            used_params["best_iteration"] = best_iter
            used_params["num_boost_round"] = num_boost_round
            used_params["early_stopping_rounds"] = early_stopping_rounds
            del train_set, valid_set, X_val_lgb
            gc.collect()
            return booster, best_iter, float(val_ap), used_params
        except Exception as e:
            last_err = e
            logger.warning("[%s] fit failed on device=%s: %s", model_name, device_type, e)
    assert last_err is not None
    raise last_err


def refit_full_lightgbm(
    X: pd.DataFrame,
    y: np.ndarray,
    w: np.ndarray,
    feature_cols: List[str],
    cat_cols: List[str],
    used_params: Dict[str, object],
    best_iter: int,
    logger: Optional[logging.Logger] = None,
) -> lgb.Booster:
    params = dict(used_params)
    params.pop("best_iteration", None)
    params.pop("num_boost_round", None)
    params.pop("early_stopping_rounds", None)
    num_boost_round = int(max(500, best_iter))

    X_lgb = _ensure_lgbm_frame(X, feature_cols, cat_cols)
    if logger is not None:
        logger.info(
            "[refit] device=%s train_rows=%s n_features=%s max_bin=%s bin_construct_sample_cnt=%s",
            params.get("device_type"), len(X_lgb), len(feature_cols), params.get("max_bin"), params.get("bin_construct_sample_cnt"),
        )
    train_set = lgb.Dataset(
        X_lgb,
        label=y,
        weight=w,
        feature_name=feature_cols,
        categorical_feature=cat_cols,
        free_raw_data=True,
        params=params,
    )
    train_set.construct()
    del X_lgb
    gc.collect()
    booster = lgb.train(params=params, train_set=train_set, num_boost_round=num_boost_round, callbacks=[])
    del train_set
    gc.collect()
    return booster


def save_feature_importance(output_dir: Path, feature_cols: List[str], boosters: Dict[str, lgb.Booster]) -> None:
    for name, booster in boosters.items():
        gain = booster.feature_importance(importance_type="gain")
        split = booster.feature_importance(importance_type="split")
        imp = pd.DataFrame({"feature": feature_cols, "importance_gain": gain, "importance_split": split})
        imp.sort_values("importance_gain", ascending=False).to_csv(output_dir / f"feature_importance_{name}.csv", index=False)


EXTRA_HASH_PRIOR_SOURCE_COLS = [
    "pair_event_type_subtype",
    "pair_event_desc_mcc",
    "pair_timezone_os",
    "pair_mcc_pos",
    "transition_desc_prev_to_curr",
    "transition_device_prev_to_curr",
    "transition_type_subtype_prev_to_curr",
    "device_fp",
]


def _safe_num(series: pd.Series, fill: float = 0.0) -> pd.Series:
    out = pd.to_numeric(series, errors="coerce")
    out = out.replace([np.inf, -np.inf], np.nan).fillna(fill)
    return out.astype(np.float32)


def _safe_bucket(series: pd.Series, n_buckets: int) -> np.ndarray:
    raw = pd.to_numeric(series, errors="coerce").fillna(-1).astype(np.int64).values
    out = np.zeros(len(raw), dtype=np.int32)
    mask = raw >= 0
    if mask.any():
        out[mask] = (np.mod(raw[mask], n_buckets) + 1).astype(np.int32)
    return out


def build_extra_feature_state(train_df: pd.DataFrame, hash_buckets: int) -> Dict[str, object]:
    state: Dict[str, object] = {
        "hash_buckets": int(hash_buckets),
        "bucket_priors": {},
    }
    if train_df.empty:
        return state

    raw_target = pd.to_numeric(train_df.get("train_target_raw", pd.Series([-1] * len(train_df))), errors="coerce").fillna(-1).astype(np.int8).values
    labeled = (raw_target != -1).astype(np.float32)
    red = (raw_target == 1).astype(np.float32)

    for col in EXTRA_HASH_PRIOR_SOURCE_COLS:
        if col not in train_df.columns:
            continue
        bucket_ids = _safe_bucket(train_df[col], hash_buckets)
        if bucket_ids.size == 0:
            continue
        cnt = np.bincount(bucket_ids, minlength=hash_buckets + 1).astype(np.float32)
        labeled_sum = np.bincount(bucket_ids, weights=labeled, minlength=hash_buckets + 1).astype(np.float32)
        red_sum = np.bincount(bucket_ids, weights=red, minlength=hash_buckets + 1).astype(np.float32)
        labeled_rate = np.divide(labeled_sum, np.maximum(cnt, 1.0), dtype=np.float32)
        red_share = np.divide(red_sum, np.maximum(labeled_sum, 1.0), dtype=np.float32)
        state["bucket_priors"][col] = {
            "cnt": np.log1p(cnt).astype(np.float32),
            "labeled_rate": labeled_rate.astype(np.float32),
            "red_share": red_share.astype(np.float32),
        }
    return state


def add_selected_lgb_features(
    df: pd.DataFrame,
    extra_state: Optional[Dict[str, object]],
) -> Tuple[pd.DataFrame, List[str], List[str]]:
    if df.empty:
        return df, [], []

    out = df.copy()
    extra_num_cols: List[str] = []
    extra_cat_cols: List[str] = []

    hash_buckets = int((extra_state or {}).get("hash_buckets", 4096))
    bucket_priors: Dict[str, Dict[str, np.ndarray]] = dict((extra_state or {}).get("bucket_priors", {}))

    for col in EXTRA_HASH_PRIOR_SOURCE_COLS:
        if col not in out.columns:
            continue
        bucket_col = f"{col}__hb"
        bucket_ids = _safe_bucket(out[col], hash_buckets)
        out[bucket_col] = bucket_ids.astype(np.int32)
        extra_cat_cols.append(bucket_col)

        pri = bucket_priors.get(col)
        if pri is None:
            continue
        cnt_col = f"{col}__hb_cnt"
        lbl_col = f"{col}__hb_labeled_rate"
        red_col = f"{col}__hb_red_share"
        clipped = np.clip(bucket_ids, 0, len(pri["cnt"]) - 1)
        out[cnt_col] = pri["cnt"][clipped]
        out[lbl_col] = pri["labeled_rate"][clipped]
        out[red_col] = pri["red_share"][clipped]
        extra_num_cols.extend([cnt_col, lbl_col, red_col])

    def add_num(name: str, value: pd.Series | np.ndarray | float) -> None:
        out[name] = _safe_num(pd.Series(value, index=out.index) if not isinstance(value, pd.Series) else value)
        extra_num_cols.append(name)

    if {"cnt_last_1h", "cnt_last_24h"}.issubset(out.columns):
        add_num("lgbx_cnt_1h_to_24h", _safe_num(out["cnt_last_1h"]) / (1.0 + _safe_num(out["cnt_last_24h"])))
    if {"amt_sum_last_1h", "amt_sum_last_24h"}.issubset(out.columns):
        add_num("lgbx_amt_1h_to_24h", _safe_num(out["amt_sum_last_1h"]) / (1.0 + _safe_num(out["amt_sum_last_24h"])))
    if {"operaton_amt", "cust_prev_amt_mean"}.issubset(out.columns):
        add_num("lgbx_amt_over_personal_mean", _safe_num(out["operaton_amt"]) / (1.0 + np.abs(_safe_num(out["cust_prev_amt_mean"]))))
    if {"operaton_amt", "cust_prev_amt_std", "cust_prev_amt_mean"}.issubset(out.columns):
        add_num("lgbx_amt_personal_z_robust", (_safe_num(out["operaton_amt"]) - _safe_num(out["cust_prev_amt_mean"])) / (50.0 + _safe_num(out["cust_prev_amt_std"])))
    if {"operaton_amt", "cust_prev_max_amt"}.issubset(out.columns):
        add_num("lgbx_amt_over_personal_max", _safe_num(out["operaton_amt"]) / (1.0 + np.abs(_safe_num(out["cust_prev_max_amt"]))))
    if {"amt_delta_prev", "cust_prev_amt_std"}.issubset(out.columns):
        add_num("lgbx_amt_delta_over_std", _safe_num(out["amt_delta_prev"]) / (50.0 + _safe_num(out["cust_prev_amt_std"])))
    if {"operaton_amt", "sec_since_prev_event"}.issubset(out.columns):
        add_num("lgbx_amt_per_prev_gap", _safe_num(out["operaton_amt"]) / (60.0 + _safe_num(out["sec_since_prev_event"])))
    if "sec_since_prev_same_desc" in out.columns:
        add_num("lgbx_same_desc_recency", 1.0 / (60.0 + _safe_num(out["sec_since_prev_same_desc"])))
    if "sec_since_prev_same_type" in out.columns:
        add_num("lgbx_same_type_recency", 1.0 / (60.0 + _safe_num(out["sec_since_prev_same_type"])))
    if {"cust_prev_red_lbl_rate", "cust_prev_yellow_lbl_rate"}.issubset(out.columns):
        add_num("lgbx_red_minus_yellow_rate", _safe_num(out["cust_prev_red_lbl_rate"]) - _safe_num(out["cust_prev_yellow_lbl_rate"]))
    if {"cust_prev_red_lbl_rate", "cust_prev_labeled_cnt"}.issubset(out.columns):
        add_num("lgbx_red_hist_strength", _safe_num(out["cust_prev_red_lbl_rate"]) * np.log1p(_safe_num(out["cust_prev_labeled_cnt"])))
    if {"is_new_event_desc", "cust_prev_events"}.issubset(out.columns):
        add_num("lgbx_new_desc_old_customer", _safe_num(out["is_new_event_desc"]) * np.log1p(_safe_num(out["cust_prev_events"])))
    if {"is_new_device_fp", "cust_prev_events"}.issubset(out.columns):
        add_num("lgbx_new_device_old_customer", _safe_num(out["is_new_device_fp"]) * np.log1p(_safe_num(out["cust_prev_events"])))
    if {"is_new_mcc", "cust_prev_events"}.issubset(out.columns):
        add_num("lgbx_new_mcc_old_customer", _safe_num(out["is_new_mcc"]) * np.log1p(_safe_num(out["cust_prev_events"])))
    if {"is_new_event_desc", "cnt_last_1h"}.issubset(out.columns):
        add_num("lgbx_new_desc_burst", _safe_num(out["is_new_event_desc"]) * np.log1p(_safe_num(out["cnt_last_1h"])))
    if {"is_new_device_fp", "cnt_last_1h"}.issubset(out.columns):
        add_num("lgbx_new_device_burst", _safe_num(out["is_new_device_fp"]) * np.log1p(_safe_num(out["cnt_last_1h"])))
    if {"red_rate_prev_same_desc_lbl", "red_rate_prev_same_channel"}.issubset(out.columns):
        add_num("lgbx_desc_channel_red_gap", _safe_num(out["red_rate_prev_same_desc_lbl"]) - _safe_num(out["red_rate_prev_same_channel"]))
    if {"red_rate_prev_same_type", "red_rate_prev_same_channel"}.issubset(out.columns):
        add_num("lgbx_type_channel_red_gap", _safe_num(out["red_rate_prev_same_type"]) - _safe_num(out["red_rate_prev_same_channel"]))
    if {"accept_language_i", "browser_language_i"}.issubset(out.columns):
        out["lgbx_accept_browser_lang_match"] = ((_safe_num(out["accept_language_i"]) == _safe_num(out["browser_language_i"])).astype(np.int8))
        extra_num_cols.append("lgbx_accept_browser_lang_match")
    if {"is_new_timezone", "is_new_device_fp"}.issubset(out.columns):
        add_num("lgbx_new_tz_old_device", _safe_num(out["is_new_timezone"]) * (1.0 - _safe_num(out["is_new_device_fp"])))
        add_num("lgbx_new_device_old_tz", _safe_num(out["is_new_device_fp"]) * (1.0 - _safe_num(out["is_new_timezone"])))

    device_risk_parts = [c for c in ["compromised_i", "developer_tools_i", "web_rdp_connection", "phone_voip_call_state"] if c in out.columns]
    if device_risk_parts:
        device_risk = sum(_safe_num(out[c]) for c in device_risk_parts)
        add_num("lgbx_device_risk_combo", device_risk)
        if "cnt_last_1h" in out.columns:
            add_num("lgbx_burst_x_device_risk", device_risk * np.log1p(_safe_num(out["cnt_last_1h"])))

    extra_num_cols = [c for c in dict.fromkeys(extra_num_cols) if c in out.columns]
    extra_cat_cols = [c for c in dict.fromkeys(extra_cat_cols) if c in out.columns]
    return out, extra_num_cols, extra_cat_cols


# =========================
# Ranking / blending helpers
# =========================

def refine_blend_weights(
    y_true: np.ndarray,
    pred_main: np.ndarray,
    pred_recent: np.ndarray,
    pred_prod: np.ndarray,
) -> Tuple[Tuple[float, float, float], float, pd.DataFrame]:
    best_ap = -1.0
    best_w = (0.6, 0.2, 0.2)
    rows: List[Dict[str, float]] = []

    coarse = np.round(np.arange(0.0, 1.0001, 0.02), 2)
    for w_main in coarse:
        for w_recent in coarse:
            w_prod = 1.0 - w_main - w_recent
            if w_prod < 0:
                continue
            blend = w_main * pred_main + w_recent * pred_recent + w_prod * pred_prod
            ap = float(average_precision_score(y_true, blend))
            rows.append({"stage": "coarse", "w_main": float(w_main), "w_recent": float(w_recent), "w_prod": float(w_prod), "ap": ap})
            if ap > best_ap:
                best_ap = ap
                best_w = (float(w_main), float(w_recent), float(w_prod))

    c_main, c_recent, _ = best_w
    main_grid = np.round(np.arange(max(0.0, c_main - 0.06), min(1.0, c_main + 0.0601), 0.005), 3)
    recent_grid = np.round(np.arange(max(0.0, c_recent - 0.06), min(1.0, c_recent + 0.0601), 0.005), 3)
    for w_main in main_grid:
        for w_recent in recent_grid:
            w_prod = 1.0 - w_main - w_recent
            if w_prod < 0 or w_prod > 1:
                continue
            blend = w_main * pred_main + w_recent * pred_recent + w_prod * pred_prod
            ap = float(average_precision_score(y_true, blend))
            rows.append({"stage": "refine", "w_main": float(w_main), "w_recent": float(w_recent), "w_prod": float(w_prod), "ap": ap})
            if ap > best_ap:
                best_ap = ap
                best_w = (float(w_main), float(w_recent), float(w_prod))

    blend_df = pd.DataFrame(rows).sort_values("ap", ascending=False).reset_index(drop=True)
    return best_w, best_ap, blend_df


# =========================
# Bucket-wise LGBM pretest scoring
# =========================

def _finalize_top_candidates(candidates: pd.DataFrame, top_n: int, sort_cols: List[str], ascending: List[bool], oversample_factor: int = 3) -> pd.DataFrame:
    if candidates.empty:
        return candidates
    keep_n = max(top_n, min(len(candidates), max(top_n * oversample_factor, top_n + 2048)))
    return candidates.sort_values(sort_cols, ascending=ascending).head(keep_n).reset_index(drop=True)


def _score_pretest_bucketwise_lgbm(
    cfg: RunConfig,
    logger: logging.Logger,
    cat_mod,
    full_bucket_dirs: Sequence[Path],
    base_feature_cols: List[str],
    model_feature_cols: List[str],
    cat_cols: List[str],
    medians: pd.Series,
    extra_state: Dict[str, object],
    model_main: lgb.Booster,
    model_recent: lgb.Booster,
    model_susp: lgb.Booster,
    model_rg: lgb.Booster,
    best_iter_main: int,
    best_iter_recent: int,
    best_iter_susp: int,
    best_iter_rg: int,
    blend_weights: Tuple[float, float, float],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    pred_chunks_dir = cfg.output_dir / "pretest_prediction_chunks"
    if pred_chunks_dir.exists():
        import shutil
        shutil.rmtree(pred_chunks_dir, ignore_errors=True)
    pred_chunks_dir.mkdir(parents=True, exist_ok=True)

    keep_cols = [
        "event_id", "customer_id", "event_ts",
        "raw_main", "raw_recent", "raw_susp", "raw_rg", "raw_prod", "raw_blend",
        "p_main", "p_recent", "p_susp", "p_rg", "p_blend", "pseudo_conf",
    ]

    def _empty_keep_df() -> pd.DataFrame:
        return pd.DataFrame({c: pd.Series(dtype="float64") for c in keep_cols}).astype({"event_id": "int64", "customer_id": "int64"}, errors="ignore")

    def _event_id_set(df: pd.DataFrame) -> set[int]:
        return set(df["event_id"].tolist()) if (not df.empty and "event_id" in df.columns) else set()

    red_keep = _empty_keep_df()
    yellow_keep = _empty_keep_df()
    green_keep = _empty_keep_df()

    bucket_files = cat_mod._iter_bucket_files(full_bucket_dirs)
    w_m, w_r, w_p = blend_weights
    logger.info("Scoring pretest bucket-wise over %s enriched bucket files...", len(bucket_files))

    for i, bucket_file in enumerate(bucket_files, start=1):
        pre_pl = cat_mod._collect_compat(pl.scan_parquet(bucket_file).filter(pl.col("is_pretest")))
        if pre_pl.height == 0:
            continue

        pre_df = pre_pl.to_pandas()
        del pre_pl
        gc.collect()

        pre_df["event_ts"] = pd.to_datetime(pre_df["event_ts"])
        pre_df = cat_mod.preprocess_extra_frame(pre_df, feature_cols=base_feature_cols, cat_cols=cat_cols, medians=medians)
        pre_df, _, _ = add_selected_lgb_features(pre_df, extra_state=extra_state)
        X_pre = _ensure_lgbm_frame(pre_df, model_feature_cols, cat_cols)

        raw_main = model_main.predict(X_pre, num_iteration=best_iter_main, raw_score=True)
        raw_recent = model_recent.predict(X_pre, num_iteration=best_iter_recent, raw_score=True)
        raw_susp = model_susp.predict(X_pre, num_iteration=best_iter_susp, raw_score=True)
        raw_rg = model_rg.predict(X_pre, num_iteration=best_iter_rg, raw_score=True)
        raw_prod = cat_mod._logit(cat_mod._sigmoid(raw_susp) * cat_mod._sigmoid(raw_rg))
        raw_blend = w_m * raw_main + w_r * raw_recent + w_p * raw_prod

        pred_df = pd.DataFrame({
            "event_id": pre_df["event_id"].values,
            "customer_id": pre_df["customer_id"].values,
            "event_ts": pre_df["event_ts"].values,
            "raw_main": raw_main,
            "raw_recent": raw_recent,
            "raw_susp": raw_susp,
            "raw_rg": raw_rg,
            "raw_prod": raw_prod,
            "raw_blend": raw_blend,
        })
        pred_df["p_main"] = cat_mod._sigmoid(pred_df["raw_main"].values)
        pred_df["p_recent"] = cat_mod._sigmoid(pred_df["raw_recent"].values)
        pred_df["p_susp"] = cat_mod._sigmoid(pred_df["raw_susp"].values)
        pred_df["p_rg"] = cat_mod._sigmoid(pred_df["raw_rg"].values)
        pred_df["p_blend"] = cat_mod._sigmoid(pred_df["raw_blend"].values)
        pred_df.to_parquet(pred_chunks_dir / f"{bucket_file.stem}.parquet", index=False)

        red_mask = (pred_df["p_blend"] >= cfg.pseudo_red_min) & (pred_df["p_susp"] >= cfg.pseudo_susp_red_min) & (pred_df["p_rg"] >= cfg.pseudo_rg_red_min)
        if red_mask.any():
            red_chunk = pred_df.loc[red_mask].copy()
            red_chunk["pseudo_conf"] = red_chunk["p_blend"] * red_chunk["p_susp"] * red_chunk["p_rg"]
            red_keep = pd.concat([red_keep, red_chunk], ignore_index=True)
            red_keep = _finalize_top_candidates(red_keep, cfg.pseudo_max_red, ["pseudo_conf", "p_blend"], [False, False])

        taken_red = _event_id_set(red_keep)
        yellow_mask = (
            (pred_df["p_susp"] >= cfg.pseudo_yellow_susp_min)
            & (pred_df["p_rg"] <= cfg.pseudo_rg_yellow_max)
            & (pred_df["p_blend"] <= cfg.pseudo_blend_yellow_max)
            & (~pred_df["event_id"].isin(taken_red))
        )
        if yellow_mask.any():
            yellow_chunk = pred_df.loc[yellow_mask].copy()
            yellow_chunk["pseudo_conf"] = yellow_chunk["p_susp"] * (1.0 - yellow_chunk["p_rg"]) * (1.0 - yellow_chunk["p_blend"])
            yellow_keep = pd.concat([yellow_keep, yellow_chunk], ignore_index=True)
            yellow_keep = _finalize_top_candidates(yellow_keep, cfg.pseudo_max_yellow, ["pseudo_conf", "p_susp"], [False, False])

        taken_y = _event_id_set(red_keep) | _event_id_set(yellow_keep)
        green_mask = (
            (pred_df["p_blend"] <= cfg.pseudo_green_max)
            & (pred_df["p_susp"] <= cfg.pseudo_susp_green_max)
            & (~pred_df["event_id"].isin(taken_y))
        )
        if green_mask.any():
            green_chunk = pred_df.loc[green_mask].copy()
            green_chunk["pseudo_conf"] = (1.0 - green_chunk["p_blend"]) * (1.0 - green_chunk["p_susp"])
            green_keep = pd.concat([green_keep, green_chunk], ignore_index=True)
            green_keep = _finalize_top_candidates(green_keep, cfg.pseudo_max_green, ["p_susp", "p_blend"], [True, True])

        logger.info("Pretest score bucket %s/%s -> rows=%s | red_cand=%s | yellow_cand=%s | green_cand=%s", i, len(bucket_files), len(pre_df), len(red_keep), len(yellow_keep), len(green_keep))
        del pre_df, X_pre, pred_df
        gc.collect()

    red_keep = red_keep.sort_values(["pseudo_conf", "p_blend"], ascending=False).head(cfg.pseudo_max_red).copy() if not red_keep.empty else red_keep
    red_keep["pseudo_target_raw"] = 1
    if not red_keep.empty:
        red_keep["sample_weight_mult"] = cfg.pseudo_weight_red * (
            0.5 + 0.5 * ((red_keep["p_blend"] - cfg.pseudo_red_min) / max(1e-6, 1.0 - cfg.pseudo_red_min)).clip(lower=0, upper=1)
        )

    taken_ids = _event_id_set(red_keep)
    if not yellow_keep.empty:
        yellow_keep = yellow_keep.loc[~yellow_keep["event_id"].isin(taken_ids)].sort_values(["pseudo_conf", "p_susp"], ascending=False).head(cfg.pseudo_max_yellow).copy()
        yellow_keep["pseudo_target_raw"] = 0
        yellow_keep["sample_weight_mult"] = cfg.pseudo_weight_yellow * (
            0.5 + 0.5 * ((yellow_keep["p_susp"] - cfg.pseudo_yellow_susp_min) / max(1e-6, 1.0 - cfg.pseudo_yellow_susp_min)).clip(lower=0, upper=1)
        )
        taken_ids.update(yellow_keep["event_id"].tolist())

    if not green_keep.empty:
        green_keep = green_keep.loc[~green_keep["event_id"].isin(taken_ids)].sort_values(["p_susp", "p_blend"], ascending=True).head(cfg.pseudo_max_green).copy()
        green_keep["pseudo_target_raw"] = -1
        green_keep["sample_weight_mult"] = cfg.pseudo_weight_green * (
            0.5 + 0.5 * ((cfg.pseudo_green_max - green_keep["p_blend"]) / max(1e-6, cfg.pseudo_green_max)).clip(lower=0, upper=1)
        )

    pseudo_pred_df = pd.concat([red_keep, yellow_keep, green_keep], ignore_index=True)
    if not pseudo_pred_df.empty:
        pseudo_pred_df["sample_weight_mult"] = pseudo_pred_df["sample_weight_mult"].clip(lower=0.05).astype(np.float32)
        pseudo_pred_df = pseudo_pred_df.sort_values(["event_ts", "event_id"]).reset_index(drop=True)

    manifest = {
        "format": "bucket_parquet",
        "dir": str(pred_chunks_dir),
        "n_chunk_files": len(list(pred_chunks_dir.glob("*.parquet"))),
        "selected_total": int(len(pseudo_pred_df)),
    }
    with open(cfg.output_dir / "pretest_predictions_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    return pseudo_pred_df, pd.DataFrame(manifest, index=[0])


# =========================
# Main pipeline
# =========================

def train_and_validate(cfg: RunConfig, logger: logging.Logger) -> None:
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    cfg.cache_dir.mkdir(parents=True, exist_ok=True)

    cat_mod = _load_module("strazh_cat_features", cfg.cat_features_source)
    _ = _load_module("strazh_lgb_base", cfg.lgb_source)

    logger.info("DATA_DIR: %s", cfg.data_dir.resolve())
    logger.info("CACHE_DIR: %s", cfg.cache_dir.resolve())
    logger.info("OUTPUT_DIR: %s", cfg.output_dir.resolve())
    logger.info("CAT_FEATURES_SOURCE: %s", cfg.cat_features_source.resolve())
    logger.info("LGB_SOURCE: %s", cfg.lgb_source.resolve())
    logger.info("Run config:\n%s", json.dumps(asdict(cfg), ensure_ascii=False, indent=2, default=str))

    labels_lf = pl.scan_parquet(cfg.data_dir / "train_labels.parquet")
    labels_df = pl.read_parquet(cfg.data_dir / "train_labels.parquet")
    logger.info("Labels: %s", labels_df.shape)

    val_start = cfg.val_start_ts()
    recent_border = cfg.recent_border_ts()

    logger.info("Building val_honest enriched feature shards with CatBoost feature logic...")
    val_dirs, _, _ = cat_mod._prepare_enriched_feature_bucket_dirs(cfg=cfg, logger=logger, labels_lf=labels_lf, mode="val_honest", val_cutoff=val_start)
    train_val_pl = cat_mod._collect_subset_from_bucket_dirs(val_dirs, pl.col("is_train_sample"))
    logger.info("[val_honest][train] collected shape: %s", train_val_pl.shape)
    train_val_df = train_val_pl.to_pandas()
    del train_val_pl
    gc.collect()

    train_val_df["event_ts"] = pd.to_datetime(train_val_df["event_ts"])
    train_val_df["is_pseudo"] = False
    train_val_df["sample_weight_mult"] = 1.0

    raw_feature_cols = [c for c in train_val_df.columns if c not in cat_mod.META_COLS]
    if cfg.add_category_priors:
        raw_feature_cols = [c for c in raw_feature_cols if c != "target"]

    dropped_for_lgbm = [c for c in LGBM_DROP_COLS if c in raw_feature_cols]
    base_feature_cols = [c for c in raw_feature_cols if c not in LGBM_DROP_COLS]
    cat_cols = [c for c in LGBM_NATIVE_CAT_COLS if c in base_feature_cols]

    train_val_df, cat_cols_val, num_cols_val, medians_val = cat_mod.preprocess_honest_train_df(
        train_df=train_val_df,
        feature_cols=base_feature_cols,
        cat_cols=cat_cols,
        val_start=val_start,
    )

    val_mask = train_val_df["event_ts"] >= val_start
    extra_state_val = build_extra_feature_state(train_val_df.loc[~val_mask].copy(), hash_buckets=cfg.high_card_hash_buckets)
    train_val_df, extra_num_cols_val, extra_cat_cols_val = add_selected_lgb_features(train_val_df, extra_state=extra_state_val)
    cat_cols = [c for c in dict.fromkeys(cat_cols + extra_cat_cols_val) if c in train_val_df.columns]
    feature_cols = [c for c in dict.fromkeys(base_feature_cols + extra_num_cols_val + extra_cat_cols_val) if c in train_val_df.columns]
    active_cat_cols = _select_cuda_safe_cat_cols(train_val_df, cat_cols, cfg) if cfg.use_gpu else cat_cols

    logger.info("Base features after CatBoost->LightGBM pruning: %s", len(base_feature_cols))
    logger.info("Extra engineered LGB features: %s", len(extra_num_cols_val) + len(extra_cat_cols_val))
    logger.info("Features after extra engineering: %s", len(feature_cols))
    logger.info("Dropped high-card raw/hash cols for LGBM: %s", dropped_for_lgbm)
    logger.info("Categorical features (preprocess): %s", len(cat_cols_val))
    logger.info("Categorical features used by LightGBM on CUDA: %s -> %s", len(active_cat_cols), active_cat_cols)
    logger.info("Numerical features: %s", len(num_cols_val))
    logger.info("Train sample(val-honest): %s", train_val_df.shape)
    train_val_honest_shape = list(train_val_df.shape)

    y_main_val_all = train_val_df["target_bin"].astype(np.int8).values

    X_main_tr = train_val_df.loc[~val_mask, feature_cols]
    y_main_tr = y_main_val_all[~val_mask]
    w_main_tr = cat_mod.make_weights(train_val_df.loc[~val_mask, "train_target_raw"].values, train_val_df.loc[~val_mask, "event_ts"].values, neg_sample_border=cfg.neg_sample_border, sample_weight_mult=train_val_df.loc[~val_mask, "sample_weight_mult"].values)
    X_main_val = train_val_df.loc[val_mask, feature_cols]
    y_main_val = y_main_val_all[val_mask]

    main_val_booster, best_iter_main, ap_main, used_params_main = fit_lightgbm_with_holdout(
        logger=logger, X_tr=X_main_tr, y_tr=y_main_tr, w_tr=w_main_tr,
        X_val=X_main_val, y_val=y_main_val,
        feature_cols=feature_cols, cat_cols=active_cat_cols, random_seed=cfg.random_seed,
        use_gpu=cfg.use_gpu, log_every=cfg.log_every, model_name="main", cfg=cfg,
    )
    del X_main_tr, X_main_val, y_main_tr, y_main_val, w_main_tr
    gc.collect()

    recent_mask_all = (train_val_df["event_ts"] >= recent_border) | (train_val_df["train_target_raw"] != -1)
    recent_train_mask = recent_mask_all & (~val_mask)
    recent_val_mask = recent_mask_all & val_mask

    X_recent_tr = train_val_df.loc[recent_train_mask, feature_cols]
    y_recent_tr = train_val_df.loc[recent_train_mask, "target_bin"].astype(np.int8).values
    w_recent_tr = cat_mod.make_weights(train_val_df.loc[recent_train_mask, "train_target_raw"].values, train_val_df.loc[recent_train_mask, "event_ts"].values, neg_sample_border=cfg.neg_sample_border, sample_weight_mult=train_val_df.loc[recent_train_mask, "sample_weight_mult"].values)
    X_recent_val = train_val_df.loc[recent_val_mask, feature_cols]
    y_recent_val = train_val_df.loc[recent_val_mask, "target_bin"].astype(np.int8).values

    recent_val_booster, best_iter_recent, ap_recent_recentmask, used_params_recent = fit_lightgbm_with_holdout(
        logger=logger, X_tr=X_recent_tr, y_tr=y_recent_tr, w_tr=w_recent_tr,
        X_val=X_recent_val, y_val=y_recent_val,
        feature_cols=feature_cols, cat_cols=active_cat_cols, random_seed=cfg.random_seed,
        use_gpu=cfg.use_gpu, log_every=cfg.log_every, model_name="recent", cfg=cfg,
    )
    del X_recent_tr, X_recent_val, y_recent_tr, y_recent_val, w_recent_tr
    gc.collect()

    raw_target = train_val_df["train_target_raw"].values
    y_susp = (raw_target != -1).astype(np.int8)
    w_susp = np.where(raw_target != -1, 6.0, 1.2).astype(np.float32) * train_val_df["sample_weight_mult"].values.astype(np.float32)
    susp_val_booster, best_iter_susp, ap_susp_holdout, used_params_susp = fit_lightgbm_with_holdout(
        logger=logger,
        X_tr=train_val_df.loc[~val_mask, feature_cols], y_tr=y_susp[~val_mask], w_tr=w_susp[~val_mask],
        X_val=train_val_df.loc[val_mask, feature_cols], y_val=y_susp[val_mask],
        feature_cols=feature_cols, cat_cols=active_cat_cols, random_seed=cfg.random_seed,
        use_gpu=cfg.use_gpu, log_every=cfg.log_every, model_name="susp", cfg=cfg,
    )

    labeled_mask = train_val_df["train_target_raw"].values != -1
    labeled_train_mask = labeled_mask & (~val_mask)
    labeled_val_mask = labeled_mask & val_mask
    w_rg_tr = np.where(train_val_df.loc[labeled_train_mask, "train_target_raw"].values == 1, 2.2, 1.0).astype(np.float32) * train_val_df.loc[labeled_train_mask, "sample_weight_mult"].values.astype(np.float32)
    rg_val_booster, best_iter_rg, ap_rg_labeled, used_params_rg = fit_lightgbm_with_holdout(
        logger=logger,
        X_tr=train_val_df.loc[labeled_train_mask, feature_cols],
        y_tr=train_val_df.loc[labeled_train_mask, "target_bin"].astype(np.int8).values,
        w_tr=w_rg_tr,
        X_val=train_val_df.loc[labeled_val_mask, feature_cols],
        y_val=train_val_df.loc[labeled_val_mask, "target_bin"].astype(np.int8).values,
        feature_cols=feature_cols, cat_cols=active_cat_cols, random_seed=cfg.random_seed,
        use_gpu=cfg.use_gpu, log_every=cfg.log_every, model_name="rg", cfg=cfg,
    )

    val_event_ids = train_val_df.loc[val_mask, "event_id"].values.copy()
    X_val_global = _ensure_lgbm_frame(train_val_df.loc[val_mask, feature_cols], feature_cols, active_cat_cols)
    y_val_global = train_val_df.loc[val_mask, "target_bin"].astype(np.int8).values
    pred_main_val = main_val_booster.predict(X_val_global, num_iteration=best_iter_main, raw_score=True)
    pred_recent_val = recent_val_booster.predict(X_val_global, num_iteration=best_iter_recent, raw_score=True)
    pred_susp_val = susp_val_booster.predict(X_val_global, num_iteration=best_iter_susp, raw_score=True)
    pred_rg_val = rg_val_booster.predict(X_val_global, num_iteration=best_iter_rg, raw_score=True)
    pred_prod_val = cat_mod._logit(cat_mod._sigmoid(pred_susp_val) * cat_mod._sigmoid(pred_rg_val))

    ap_main_global = average_precision_score(y_val_global, pred_main_val)
    ap_recent_global = average_precision_score(y_val_global, pred_recent_val)
    ap_susp_global = average_precision_score(y_val_global, pred_susp_val)
    ap_rg_global = average_precision_score(y_val_global, pred_rg_val)
    ap_prod_global = average_precision_score(y_val_global, pred_prod_val)

    best_w, best_ap, blend_df = refine_blend_weights(y_val_global, pred_main_val, pred_recent_val, pred_prod_val)
    save_blend_search(cfg.output_dir, blend_df)

    logger.info("Main val PR-AUC:   %.6f", ap_main_global)
    logger.info("Recent val PR-AUC: %.6f", ap_recent_global)
    logger.info("Prod val PR-AUC:   %.6f", ap_prod_global)
    logger.info("Best blend weights (main,recent,prod): %s", best_w)
    logger.info("Best blended val PR-AUC: %.6f", best_ap)

    del X_val_global
    gc.collect()
    del train_val_df
    gc.collect()

    logger.info("Building full enriched feature shards...")
    full_dirs, _, _ = cat_mod._prepare_enriched_feature_bucket_dirs(cfg=cfg, logger=logger, labels_lf=labels_lf, mode="full", val_cutoff=None)

    logger.info("Collecting full train subset from enriched bucket shards...")
    train_full_pl = cat_mod._collect_subset_from_bucket_dirs(full_dirs, pl.col("is_train_sample"))
    test_pl = cat_mod._collect_subset_from_bucket_dirs(full_dirs, pl.col("is_test"))
    train_full_df = train_full_pl.to_pandas()
    test_df = test_pl.to_pandas()
    del train_full_pl, test_pl
    gc.collect()

    for df in (train_full_df, test_df):
        df["event_ts"] = pd.to_datetime(df["event_ts"])
        df["is_pseudo"] = False
        df["sample_weight_mult"] = 1.0

    train_full_df, test_df, cat_cols_full, num_cols_full, medians_full = cat_mod.preprocess_full_frames(
        train_df=train_full_df,
        test_df=test_df,
        feature_cols=base_feature_cols,
        cat_cols=[c for c in LGBM_NATIVE_CAT_COLS if c in base_feature_cols],
    )

    extra_state_full = build_extra_feature_state(train_full_df.copy(), hash_buckets=cfg.high_card_hash_buckets)
    train_full_df, extra_num_cols_full, extra_cat_cols_full = add_selected_lgb_features(train_full_df, extra_state=extra_state_full)
    test_df, _, _ = add_selected_lgb_features(test_df, extra_state=extra_state_full)
    cat_cols_full = [c for c in dict.fromkeys(cat_cols_full + extra_cat_cols_full) if c in train_full_df.columns]
    feature_cols = [c for c in dict.fromkeys(base_feature_cols + extra_num_cols_full + extra_cat_cols_full) if c in train_full_df.columns]
    cat_cols = cat_cols_full
    active_cat_cols_full = _select_cuda_safe_cat_cols(train_full_df, cat_cols, cfg) if cfg.use_gpu else cat_cols

    logger.info("Train sample(full): %s", train_full_df.shape)
    logger.info("Test rows: %s", test_df.shape)
    assert set(cat_cols_full) == set(cat_cols)
    logger.info("Categorical features used by full LightGBM on CUDA: %s -> %s", len(active_cat_cols_full), active_cat_cols_full)

    X_main_full = train_full_df[feature_cols]
    y_main_full = train_full_df["target_bin"].astype(np.int8).values
    w_main_full = cat_mod.make_weights(train_full_df["train_target_raw"].values, train_full_df["event_ts"].values, neg_sample_border=cfg.neg_sample_border, sample_weight_mult=train_full_df["sample_weight_mult"].values)

    recent_mask_full = (train_full_df["event_ts"] >= recent_border) | (train_full_df["train_target_raw"] != -1)
    X_recent_full = train_full_df.loc[recent_mask_full, feature_cols]
    y_recent_full = train_full_df.loc[recent_mask_full, "target_bin"].astype(np.int8).values
    w_recent_full = cat_mod.make_weights(train_full_df.loc[recent_mask_full, "train_target_raw"].values, train_full_df.loc[recent_mask_full, "event_ts"].values, neg_sample_border=cfg.neg_sample_border, sample_weight_mult=train_full_df.loc[recent_mask_full, "sample_weight_mult"].values)

    raw_target_full = train_full_df["train_target_raw"].values
    y_susp_full = (raw_target_full != -1).astype(np.int8)
    w_susp_full = np.where(raw_target_full != -1, 6.0, 1.2).astype(np.float32) * train_full_df["sample_weight_mult"].values.astype(np.float32)

    labeled_mask_full = train_full_df["train_target_raw"].values != -1
    X_rg_full = train_full_df.loc[labeled_mask_full, feature_cols]
    y_rg_full = train_full_df.loc[labeled_mask_full, "target_bin"].astype(np.int8).values
    w_rg_full = np.where(train_full_df.loc[labeled_mask_full, "train_target_raw"].values == 1, 2.2, 1.0).astype(np.float32) * train_full_df.loc[labeled_mask_full, "sample_weight_mult"].values.astype(np.float32)

    logger.info("Refit full models on true train sample...")
    model_main_base = refit_full_lightgbm(X_main_full, y_main_full, w_main_full, feature_cols, active_cat_cols_full, used_params_main, best_iter_main, logger=logger)
    model_recent_base = refit_full_lightgbm(X_recent_full, y_recent_full, w_recent_full, feature_cols, active_cat_cols_full, used_params_recent, best_iter_recent, logger=logger)
    model_susp_base = refit_full_lightgbm(train_full_df[feature_cols], y_susp_full, w_susp_full, feature_cols, active_cat_cols_full, used_params_susp, best_iter_susp, logger=logger)
    model_rg_base = refit_full_lightgbm(X_rg_full, y_rg_full, w_rg_full, feature_cols, active_cat_cols_full, used_params_rg, best_iter_rg, logger=logger)
    del X_main_full, y_main_full, w_main_full, X_recent_full, y_recent_full, w_recent_full, X_rg_full, y_rg_full, w_rg_full, y_susp_full, w_susp_full
    gc.collect()

    pseudo_selected_df = pd.DataFrame()
    pretest_manifest_df = pd.DataFrame()

    if cfg.use_pseudolabeling:
        logger.info("Scoring pretest in bucket-wise disk-backed mode...")
        pseudo_pred_df, pretest_manifest_df = _score_pretest_bucketwise_lgbm(
            cfg=cfg,
            logger=logger,
            cat_mod=cat_mod,
            full_bucket_dirs=full_dirs,
            base_feature_cols=base_feature_cols,
            model_feature_cols=feature_cols,
            cat_cols=active_cat_cols_full,
            medians=medians_full,
            extra_state=extra_state_full,
            model_main=model_main_base,
            model_recent=model_recent_base,
            model_susp=model_susp_base,
            model_rg=model_rg_base,
            best_iter_main=best_iter_main,
            best_iter_recent=best_iter_recent,
            best_iter_susp=best_iter_susp,
            best_iter_rg=best_iter_rg,
            blend_weights=best_w,
        )
        if not pseudo_pred_df.empty:
            pseudo_selected_df = cat_mod._materialize_pseudo_feature_rows(
                cfg=cfg,
                logger=logger,
                full_bucket_dirs=full_dirs,
                pseudo_pred_df=pseudo_pred_df,
                feature_cols=base_feature_cols,
                cat_cols=[c for c in LGBM_NATIVE_CAT_COLS if c in base_feature_cols],
                medians=medians_full,
            )
            pseudo_selected_df, _, _ = add_selected_lgb_features(pseudo_selected_df, extra_state=extra_state_full)
            pseudo_pred_df.to_parquet(cfg.output_dir / "pretest_pseudolabel_scores.parquet", index=False)
            pseudo_selected_df.to_parquet(cfg.output_dir / "pretest_pseudolabels.parquet", index=False)
            logger.info(
                "Pseudo-labels selected on pretest -> total=%s | red=%s | yellow=%s | green=%s",
                len(pseudo_selected_df),
                int((pseudo_selected_df["train_target_raw"] == 1).sum()) if not pseudo_selected_df.empty else 0,
                int((pseudo_selected_df["train_target_raw"] == 0).sum()) if not pseudo_selected_df.empty else 0,
                int((pseudo_selected_df["train_target_raw"] == -1).sum()) if not pseudo_selected_df.empty else 0,
            )

    train_aug_df = train_full_df.copy()
    if cfg.use_pseudolabeling and (not pseudo_selected_df.empty):
        keep_cols = list(dict.fromkeys(train_full_df.columns.tolist() + ["pseudo_target_raw", "p_blend", "p_susp", "p_rg", "pseudo_conf"]))
        for col in keep_cols:
            if col not in pseudo_selected_df.columns:
                if col == "is_pseudo":
                    pseudo_selected_df[col] = True
                elif col == "sample_weight_mult":
                    pseudo_selected_df[col] = 1.0
                else:
                    pseudo_selected_df[col] = np.nan
        pseudo_selected_df["is_pseudo"] = True
        pseudo_selected_df["sample_weight_mult"] = pseudo_selected_df["sample_weight_mult"].astype(np.float32)
        train_aug_df = pd.concat([train_full_df, pseudo_selected_df[keep_cols]], ignore_index=True).sort_values(["event_ts", "event_id"]).reset_index(drop=True)

    if cfg.use_pseudolabeling and (not pseudo_selected_df.empty):
        logger.info("Retrain full models with pseudo-labeled pretest rows...")
        X_main_aug = train_aug_df[feature_cols]
        y_main_aug = train_aug_df["target_bin"].astype(np.int8).values
        w_main_aug = cat_mod.make_weights(train_aug_df["train_target_raw"].values, train_aug_df["event_ts"].values, neg_sample_border=cfg.neg_sample_border, sample_weight_mult=train_aug_df["sample_weight_mult"].values)

        recent_mask_aug = (train_aug_df["event_ts"] >= recent_border) | (train_aug_df["train_target_raw"] != -1)
        X_recent_aug = train_aug_df.loc[recent_mask_aug, feature_cols]
        y_recent_aug = train_aug_df.loc[recent_mask_aug, "target_bin"].astype(np.int8).values
        w_recent_aug = cat_mod.make_weights(train_aug_df.loc[recent_mask_aug, "train_target_raw"].values, train_aug_df.loc[recent_mask_aug, "event_ts"].values, neg_sample_border=cfg.neg_sample_border, sample_weight_mult=train_aug_df.loc[recent_mask_aug, "sample_weight_mult"].values)

        raw_target_aug = train_aug_df["train_target_raw"].values
        y_susp_aug = (raw_target_aug != -1).astype(np.int8)
        w_susp_aug = np.where(raw_target_aug != -1, 6.0, 1.2).astype(np.float32) * train_aug_df["sample_weight_mult"].values.astype(np.float32)

        labeled_mask_aug = train_aug_df["train_target_raw"].values != -1
        X_rg_aug = train_aug_df.loc[labeled_mask_aug, feature_cols]
        y_rg_aug = train_aug_df.loc[labeled_mask_aug, "target_bin"].astype(np.int8).values
        w_rg_aug = np.where(train_aug_df.loc[labeled_mask_aug, "train_target_raw"].values == 1, 2.2, 1.0).astype(np.float32) * train_aug_df.loc[labeled_mask_aug, "sample_weight_mult"].values.astype(np.float32)

        model_main_final = refit_full_lightgbm(X_main_aug, y_main_aug, w_main_aug, feature_cols, active_cat_cols_full, used_params_main, best_iter_main, logger=logger)
        model_recent_final = refit_full_lightgbm(X_recent_aug, y_recent_aug, w_recent_aug, feature_cols, active_cat_cols_full, used_params_recent, best_iter_recent, logger=logger)
        model_susp_final = refit_full_lightgbm(train_aug_df[feature_cols], y_susp_aug, w_susp_aug, feature_cols, active_cat_cols_full, used_params_susp, best_iter_susp, logger=logger)
        model_rg_final = refit_full_lightgbm(X_rg_aug, y_rg_aug, w_rg_aug, feature_cols, active_cat_cols_full, used_params_rg, best_iter_rg, logger=logger)
    else:
        model_main_final = model_main_base
        model_recent_final = model_recent_base
        model_susp_final = model_susp_base
        model_rg_final = model_rg_base

    model_dir = cfg.output_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    model_main_final.save_model(str(model_dir / "main_lightgbm.txt"), num_iteration=best_iter_main)
    model_recent_final.save_model(str(model_dir / "recent_lightgbm.txt"), num_iteration=best_iter_recent)
    model_susp_final.save_model(str(model_dir / "susp_lightgbm.txt"), num_iteration=best_iter_susp)
    model_rg_final.save_model(str(model_dir / "rg_lightgbm.txt"), num_iteration=best_iter_rg)

    X_test = _ensure_lgbm_frame(test_df, feature_cols, active_cat_cols_full)
    test_pred_main = model_main_final.predict(X_test, num_iteration=best_iter_main, raw_score=True)
    test_pred_recent = model_recent_final.predict(X_test, num_iteration=best_iter_recent, raw_score=True)
    test_pred_susp = model_susp_final.predict(X_test, num_iteration=best_iter_susp, raw_score=True)
    test_pred_rg = model_rg_final.predict(X_test, num_iteration=best_iter_rg, raw_score=True)
    test_pred_prod = cat_mod._logit(cat_mod._sigmoid(test_pred_susp) * cat_mod._sigmoid(test_pred_rg))

    w_m, w_r, w_p = best_w
    test_pred_blend = w_m * test_pred_main + w_r * test_pred_recent + w_p * test_pred_prod

    pred_df = pd.DataFrame({"event_id": test_df["event_id"].values, "predict": test_pred_blend})
    sample_submit = pd.read_csv(cfg.data_dir / "sample_submit.csv")
    submission = sample_submit[["event_id"]].merge(pred_df, on="event_id", how="left")
    missing = int(submission["predict"].isna().sum())
    logger.info("Submission rows: %s | Missing predictions: %s", len(submission), missing)
    if missing != 0:
        raise RuntimeError("Some test event_id are missing in predictions")

    submission_path = cfg.output_dir / "submission.csv"
    submission.to_csv(submission_path, index=False)
    logger.info("Saved submission -> %s", submission_path)

    val_pred_df = pd.DataFrame({
        "event_id": val_event_ids,
        "target": y_val_global,
        "pred_main": pred_main_val,
        "pred_recent": pred_recent_val,
        "pred_prod": pred_prod_val,
        "pred_blend": w_m * pred_main_val + w_r * pred_recent_val + w_p * pred_prod_val,
    })
    val_pred_df.to_parquet(cfg.output_dir / "val_predictions.parquet", index=False)

    save_feature_importance(cfg.output_dir, feature_cols, {
        "main": model_main_final,
        "recent": model_recent_final,
        "susp": model_susp_final,
        "rg": model_rg_final,
    })

    metrics_payload = {
        "val_start": str(val_start),
        "recent_border": str(recent_border),
        "n_features": len(feature_cols),
        "n_base_features": len(base_feature_cols),
        "n_extra_features": int(len(feature_cols) - len(base_feature_cols)),
        "n_cat_features": len(active_cat_cols_full),
        "n_num_features": int(len(feature_cols) - len(cat_cols)),
        "dropped_for_lightgbm": dropped_for_lgbm,
        "cuda_active_cat_cols": active_cat_cols_full,
        "extra_hash_prior_cols": [c for c in EXTRA_HASH_PRIOR_SOURCE_COLS if c in train_full_df.columns],
        "train_full_shape": list(train_full_df.shape),
        "train_full_aug_shape": list(train_aug_df.shape),
        "train_val_honest_shape": train_val_honest_shape,
        "test_shape": list(test_df.shape),
        "main_val_pr_auc": float(ap_main_global),
        "recent_val_pr_auc_recent_subset": float(ap_recent_recentmask),
        "recent_val_pr_auc_global": float(ap_recent_global),
        "susp_val_pr_auc_binary": float(ap_susp_holdout),
        "rg_val_pr_auc_labeled_only": float(ap_rg_labeled),
        "susp_val_pr_auc_global": float(ap_susp_global),
        "rg_val_pr_auc_global": float(ap_rg_global),
        "prod_val_pr_auc_global": float(ap_prod_global),
        "best_blended_val_pr_auc": float(best_ap),
        "best_blend_weights": {"main": float(w_m), "recent": float(w_r), "prod": float(w_p)},
        "best_iterations": {"main": int(best_iter_main), "recent": int(best_iter_recent), "susp": int(best_iter_susp), "rg": int(best_iter_rg)},
        "used_params": {"main": used_params_main, "recent": used_params_recent, "susp": used_params_susp, "rg": used_params_rg},
        "pseudolabeling": {
            "enabled": bool(cfg.use_pseudolabeling),
            "selected_total": int(len(pseudo_selected_df)),
            "selected_red": int((pseudo_selected_df["train_target_raw"] == 1).sum()) if not pseudo_selected_df.empty else 0,
            "selected_yellow": int((pseudo_selected_df["train_target_raw"] == 0).sum()) if not pseudo_selected_df.empty else 0,
            "selected_green": int((pseudo_selected_df["train_target_raw"] == -1).sum()) if not pseudo_selected_df.empty else 0,
        },
        "feature_source": str(cfg.cat_features_source),
        "lgb_base_source": str(cfg.lgb_source),
    }
    save_metrics(cfg.output_dir, metrics_payload)

    with open(cfg.output_dir / "feature_cols.json", "w", encoding="utf-8") as f:
        json.dump({"feature_cols": feature_cols, "base_feature_cols": base_feature_cols, "cat_cols": cat_cols, "num_cols": [c for c in feature_cols if c not in cat_cols]}, f, ensure_ascii=False, indent=2)

    logger.info("Done.")


def main() -> None:
    cfg = parse_args()
    logger = setup_logging(cfg.output_dir)
    train_and_validate(cfg, logger)


if __name__ == "__main__":
    main()
