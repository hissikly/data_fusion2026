#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Guardian reference from cached rich features + OOF meta ensemble
===============================================================

This pipeline assumes you already have a rich feature cache with split shards,
for example one produced by the rollback/hierarchical pipeline.

Recommended cache example:
    tmp/guardian_cache_ranker_rollback_v4

What it does
------------
1) Loads cached train/pretest/test split shards from an existing rich feature cache.
2) Applies the union of SHAP-selected MAIN and SUSP feature lists when provided.
3) Trains several complementary CatBoost experts:
   - MAIN_GLOBAL
   - RECENT_SHIFT
   - SUSP_BEHAVIOR
   - RG_SIMPLE
   - DEVICE_SPECIALIST
4) Builds out-of-fold predictions on time folds and trains a lightweight stage-2
   logistic meta model on expert scores + stable anomaly/context features.
5) Uses PRETEST pseudo-labeling cautiously, then refits the base experts.
6) Produces a distinctive submission file:
       submission_guardian_REFERENCE_CACHE_META_OOF_v1.csv

Honesty note
------------
No code can guarantee the highest leaderboard score. This is a strong reference
pipeline based on the evidence from your previous runs: rich causal features,
specialist experts, low-correlation ensemble behavior, and a lighter meta layer
instead of an overaggressive ranker.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import pickle
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
import polars as pl
from catboost import CatBoostClassifier, Pool
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# =========================
# Config
# =========================


@dataclass
class CFG:
    cache_dir: Path = Path("tmp/guardian_cache_ranker_rollback_v4")
    out_dir: Path = Path("out_guardian_REFERENCE_CACHE_META_OOF_v1")
    labels_path: Path = Path("guardian_data/train_labels.parquet")
    sample_submit_path: Path = Path("guardian_data/sample_submit.csv")
    seed: int = 42
    use_gpu: bool = True
    devices: str = "0"

    main_shap_json: Optional[Path] = None
    susp_shap_json: Optional[Path] = None
    use_union_shap_subset: bool = True

    recent_border: str = "2025-02-01 00:00:00"
    oof_ensemble_size: int = 1
    full_ensemble_size: int = 2
    use_device_expert: bool = True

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
    pseudo_pos_weight: float = 0.08
    pseudo_neg_weight: float = 0.03
    pseudo_max_pos: int = 1200
    pseudo_max_neg: int = 50000
    pseudo_recent_days: int = 21

    iterations: int = 9000
    learning_rate: float = 0.03
    depth: int = 9
    l2_leaf_reg: float = 8.0
    random_strength: float = 0.5
    border_count: int = 128
    od_wait: int = 450
    predict_batch_size: int = 120_000

    meta_c_main: float = 0.35
    meta_c_alt: float = 0.75

    save_models: bool = False
    submission_name: str = "submission_guardian_REFERENCE_CACHE_META_OOF_v1.csv"


# =========================
# Constants / util
# =========================


META_COLS = [
    "event_id", "period", "event_ts", "is_train_sample", "is_pretest", "is_test",
    "train_target_raw", "target_bin",
]

CAT_COLS_CANDIDATES = [
    "customer_id", "event_type_nm", "event_desc", "channel_indicator_type",
    "channel_indicator_sub_type", "currency_iso_cd", "mcc_code_i", "pos_cd",
    "timezone", "operating_system_type", "phone_voip_call_state", "web_rdp_connection",
    "developer_tools_i", "compromised_i", "session_id",
    "accept_lang_code", "browser_lang_code", "accept_browser_pair",
    "pair_desc_subtype", "pair_desc_mcc", "pair_desc_hour", "pair_subtype_tz", "pair_subtype_os",
    "pair_desc_devflag", "desc_transition_key", "subtype_transition_key", "device_transition_key",
    "device_signature", "hour_bucket",
    "missing_signature", "prev_missing_signature", "prev_desc", "prev_subtype",
    "prev_mcc", "prev_device_signature",
]

DROP_FEATURES = {
    "pair_desc_subtype", "pair_desc_mcc", "pair_desc_hour", "pair_subtype_tz", "pair_subtype_os",
    "pair_desc_devflag", "desc_transition_key", "subtype_transition_key", "device_transition_key",
    "prev_desc", "prev_subtype", "prev_mcc", "prev_device_signature",
    "missing_signature", "prev_missing_signature",
    "amt_sum_2h", "amt_sum_12h", "amt_sum_7d",
    "amt_mean_2h", "amt_mean_12h", "amt_mean_7d",
    "events_cnt_2h", "events_cnt_12h",
    "devtools_cnt_48h", "rdp_cnt_48h", "voip_cnt_48h", "compromised_cnt_48h",
}

DROP_PREFIXES = [
    "prior_pair_desc_mcc_full_",
    "prior_pair_desc_mcc_late_",
    "prior_pair_desc_hour_full_",
    "prior_pair_desc_hour_late_",
]


def parse_args() -> CFG:
    p = argparse.ArgumentParser()
    p.add_argument("--cache-dir", type=Path, default=CFG.cache_dir)
    p.add_argument("--out-dir", type=Path, default=CFG.out_dir)
    p.add_argument("--labels-path", type=Path, default=CFG.labels_path)
    p.add_argument("--sample-submit-path", type=Path, default=CFG.sample_submit_path)
    p.add_argument("--seed", type=int, default=CFG.seed)
    p.add_argument("--use-gpu", dest="use_gpu", action="store_true")
    p.add_argument("--no-gpu", dest="use_gpu", action="store_false")
    p.set_defaults(use_gpu=CFG.use_gpu)
    p.add_argument("--devices", type=str, default=CFG.devices)
    p.add_argument("--main-shap-json", type=Path, default=None)
    p.add_argument("--susp-shap-json", type=Path, default=None)
    p.add_argument("--no-union-shap-subset", action="store_true")
    p.add_argument("--no-pseudo", action="store_true")
    p.add_argument("--save-models", action="store_true")
    p.add_argument("--submission-name", type=str, default=CFG.submission_name)
    args = p.parse_args()
    return CFG(
        cache_dir=args.cache_dir,
        out_dir=args.out_dir,
        labels_path=args.labels_path,
        sample_submit_path=args.sample_submit_path,
        seed=args.seed,
        use_gpu=args.use_gpu,
        devices=args.devices,
        main_shap_json=args.main_shap_json,
        susp_shap_json=args.susp_shap_json,
        use_union_shap_subset=not args.no_union_shap_subset,
        use_pretest_pseudo=not args.no_pseudo,
        save_models=args.save_models,
        submission_name=args.submission_name,
    )


def setup_logging(out_dir: Path) -> logging.Logger:
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("guardian_reference_cache_meta_oof_v1")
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
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    (cfg.out_dir / "models").mkdir(parents=True, exist_ok=True)


def _parse_feature_json_payload(payload) -> List[str]:
    if payload is None:
        return []
    if isinstance(payload, list):
        out = []
        for item in payload:
            if isinstance(item, str):
                out.append(item)
            elif isinstance(item, dict):
                if "feature" in item:
                    out.append(str(item["feature"]))
                elif "name" in item:
                    out.append(str(item["name"]))
        return out
    if isinstance(payload, dict):
        for key in ["features", "selected_features", "top_features", "items"]:
            if key in payload:
                return _parse_feature_json_payload(payload[key])
        out = []
        for v in payload.values():
            out.extend(_parse_feature_json_payload(v))
        return out
    return []


def load_union_shap_features(cfg: CFG, logger: logging.Logger) -> Set[str]:
    paths = [p for p in [cfg.main_shap_json, cfg.susp_shap_json] if p is not None]
    if (not cfg.use_union_shap_subset) or len(paths) == 0:
        logger.info("union SHAP subset disabled or jsons not provided -> use all available features")
        return set()
    union_set: Set[str] = set()
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"SHAP json not found: {path}")
        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        feats = [x for x in _parse_feature_json_payload(payload) if isinstance(x, str) and x]
        logger.info(f"loaded SHAP feature list from {path}: {len(feats)} entries")
        union_set.update(feats)
    logger.info(f"union SHAP feature count={len(union_set)}")
    return union_set


# =========================
# Cached split loading
# =========================


def _split_meta_path(cfg: CFG) -> Path:
    return cfg.cache_dir / "split_shards" / "split_meta.json"


def _load_split_lazy(cfg: CFG, split_name: str) -> pl.LazyFrame:
    split_dir = cfg.cache_dir / "split_shards"
    paths = sorted(split_dir.glob(f"{split_name}_part_*.parquet"))
    if not paths:
        raise FileNotFoundError(f"missing split shard(s) for {split_name} under {split_dir}")
    return pl.concat([pl.scan_parquet(p) for p in paths], how="vertical_relaxed")


def read_split_meta(cfg: CFG) -> Dict[str, object]:
    meta_path = _split_meta_path(cfg)
    if not meta_path.exists():
        raise FileNotFoundError(f"split meta not found: {meta_path}")
    with meta_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def apply_union_subset(feature_cols: List[str], cat_cols: List[str], union_shap_features: Set[str], logger: logging.Logger, out_dir: Path) -> Tuple[List[str], List[str], Dict[str, object]]:
    if len(union_shap_features) == 0:
        info = {
            "subset_active": False,
            "available_feature_count": len(feature_cols),
            "used_feature_count": len(feature_cols),
            "used_feature_cols": feature_cols,
            "missing_union_features": [],
        }
        save_json(out_dir / "used_feature_subset.json", info)
        save_json(out_dir / "missing_union_features.json", {"missing_union_features": []})
        return feature_cols, cat_cols, info
    available = set(feature_cols)
    selected = [c for c in feature_cols if c in union_shap_features]
    missing = sorted(union_shap_features - available)
    selected_cat = [c for c in cat_cols if c in selected]
    if len(selected) == 0:
        raise RuntimeError("Union SHAP subset produced 0 usable features in this cached pipeline")
    logger.info(f"apply union SHAP subset: requested={len(union_shap_features)}, usable={len(selected)}, missing={len(missing)}")
    if missing:
        logger.info(f"example missing union features: {missing[:20]}")
    info = {
        "subset_active": True,
        "requested_union_feature_count": len(union_shap_features),
        "available_feature_count": len(feature_cols),
        "used_feature_count": len(selected),
        "used_cat_feature_count": len(selected_cat),
        "used_feature_cols": selected,
        "used_cat_cols": selected_cat,
        "missing_union_features_count": len(missing),
        "missing_union_features_sample": missing[:200],
    }
    save_json(out_dir / "used_feature_subset.json", info)
    save_json(out_dir / "missing_union_features.json", {"missing_union_features": missing})
    return selected, selected_cat, info


def _postprocess_pandas_split(df: pd.DataFrame, feature_cols: List[str], cat_cols: List[str], num_cols: List[str], medians: pd.Series | None) -> Tuple[pd.DataFrame, pd.Series]:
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


def load_split_to_pandas(cfg: CFG, split_name: str, feature_cols: List[str], cat_cols: List[str], num_cols: List[str], medians: pd.Series | None, logger: logging.Logger) -> Tuple[pd.DataFrame, pd.Series]:
    select_cols = META_COLS + feature_cols
    df_pl = _load_split_lazy(cfg, split_name).select(select_cols).collect(engine="streaming")
    logger.info(f"loaded split={split_name} rows={df_pl.height:,} cols={len(df_pl.columns)}")
    df = df_pl.to_pandas()
    del df_pl
    gc.collect()
    df, medians = _postprocess_pandas_split(df, feature_cols, cat_cols, num_cols, medians)
    return df, medians


def prepare_feature_lists(cfg: CFG, logger: logging.Logger, union_shap_features: Set[str]) -> Tuple[List[str], List[str], List[str], Dict[str, object]]:
    split_meta = read_split_meta(cfg)
    feature_cols = list(split_meta["feature_cols"])
    feature_cols = [c for c in feature_cols if c not in DROP_FEATURES and not any(c.startswith(pref) for pref in DROP_PREFIXES)]
    cat_cols = [c for c in CAT_COLS_CANDIDATES if c in feature_cols]
    feature_cols, cat_cols, subset_info = apply_union_subset(feature_cols, cat_cols, union_shap_features, logger, cfg.out_dir)
    num_cols = [c for c in feature_cols if c not in cat_cols]
    return feature_cols, cat_cols, num_cols, subset_info


# =========================
# Feature subsets
# =========================


def _feature_subset(feature_cols: List[str], cat_cols: List[str], mode: str) -> Tuple[List[str], List[str]]:
    if mode == "all":
        return list(feature_cols), [c for c in cat_cols if c in feature_cols]
    if mode == "susp_behavior":
        behavior_tokens = [
            "amt", "cnt_", "events_cnt", "sec_since", "transition", "switch", "risk_", "event_", "hour", "weekday",
            "day", "month", "weekend", "channel", "session", "mcc", "desc", "subtype", "pair_desc", "pair_subtype_tz",
        ]
        ban_tokens = ["accept_browser", "browser_lang", "accept_lang", "device_signature", "developer", "compromised", "rdp", "voip"]
        always_keep = {
            "customer_id", "event_type_nm", "event_desc", "channel_indicator_type", "channel_indicator_sub_type",
            "currency_iso_cd", "session_id", "timezone", "amt", "amt_log_abs", "hour", "weekday", "day", "month",
            "is_weekend", "event_day_number", "null_fields_cnt",
        }
        subset = []
        for c in feature_cols:
            if c in always_keep:
                subset.append(c)
            elif any(tok in c for tok in behavior_tokens) and not any(tok in c for tok in ban_tokens):
                subset.append(c)
        subset = sorted(set(subset))
        return subset, [c for c in cat_cols if c in subset]
    if mode == "device":
        keep_tokens = [
            "device", "accept_", "browser_", "missing", "screen", "os_", "battery", "rdp", "voip", "compromised", "devtools", "risk_",
            "timezone", "session", "channel_switch", "amount_spike", "sec_since_prev_event", "events_before_today", "cust_prev_events", "amt", "hour",
        ]
        always_keep = {"customer_id", "event_desc", "event_type_nm", "channel_indicator_sub_type", "mcc_code_i", "currency_iso_cd", "day", "month", "weekday"}
        subset = []
        for c in feature_cols:
            if c in always_keep or any(tok in c for tok in keep_tokens):
                subset.append(c)
        subset = sorted(set(subset))
        return subset, [c for c in cat_cols if c in subset]
    raise ValueError(mode)


# =========================
# Modeling helpers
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
        p.update({"depth": 10 if variant_idx == 0 else 8, "learning_rate": 0.03 if variant_idx == 0 else 0.027, "iterations": 8000 if variant_idx == 0 else 6000, "od_wait": 350, "border_count": 96, "l2_leaf_reg": 8.0 if variant_idx == 0 else 12.0, "random_strength": 0.5 if variant_idx == 0 else 0.85, "subsample": 0.8 if variant_idx == 0 else 0.9})
    elif task_name == "RECENT":
        p.update({"depth": 8 if variant_idx == 0 else 7, "learning_rate": 0.04 if variant_idx == 0 else 0.05, "iterations": 3000 if variant_idx == 0 else 1800, "od_wait": 180, "border_count": 64, "l2_leaf_reg": 10.0 if variant_idx == 0 else 14.0, "random_strength": 0.7 if variant_idx == 0 else 1.0, "subsample": 0.85 if variant_idx == 0 else 0.95})
    elif task_name == "SUSP":
        p.update({"depth": 7 if variant_idx == 0 else 6, "learning_rate": 0.05 if variant_idx == 0 else 0.06, "iterations": 3200 if variant_idx == 0 else 2200, "od_wait": 160, "border_count": 48, "l2_leaf_reg": 14.0 if variant_idx == 0 else 18.0, "random_strength": 0.9 if variant_idx == 0 else 1.2, "subsample": 0.85 if variant_idx == 0 else 0.95})
    elif task_name == "RG":
        p.update({"depth": 7, "learning_rate": 0.05, "iterations": 1800, "od_wait": 140, "border_count": 48, "l2_leaf_reg": 10.0, "random_strength": 0.7, "subsample": 0.85})
    elif task_name == "DEVICE":
        p.update({"depth": 8 if variant_idx == 0 else 7, "learning_rate": 0.04 if variant_idx == 0 else 0.05, "iterations": 3600 if variant_idx == 0 else 2400, "od_wait": 180, "border_count": 64, "l2_leaf_reg": 10.0 if variant_idx == 0 else 14.0, "random_strength": 0.8 if variant_idx == 0 else 1.1, "subsample": 0.85 if variant_idx == 0 else 0.95})
    else:
        raise ValueError(task_name)
    return p


def make_main_weights(raw_target: np.ndarray) -> np.ndarray:
    return np.where(raw_target == 1, 10.0, np.where(raw_target == 0, 2.5, 1.0)).astype(np.float32)


def make_rg_weights(raw_target_labeled: np.ndarray) -> np.ndarray:
    return np.where(raw_target_labeled == 1, 2.2, 1.0).astype(np.float32)


def make_device_weights(df: pd.DataFrame, raw_target: np.ndarray) -> np.ndarray:
    base = np.where(raw_target == 1, 9.0, np.where(raw_target == 0, 2.8, 1.0)).astype(np.float32)
    extra = (
        (df["device_risk_flags_cur"].values > 0).astype(np.float32) * 0.8
        + (df["device_signature_change_from_prev"].values == 1).astype(np.float32) * 0.6
        + (df["missing_switch_from_prev"].values == 1).astype(np.float32) * 0.4
    )
    return base + extra


def fit_catboost_with_holdout(X_tr: pd.DataFrame, y_tr: np.ndarray, w_tr: np.ndarray, X_val: pd.DataFrame, y_val: np.ndarray, w_val: np.ndarray, cat_cols: List[str], params: Dict[str, object], logger: logging.Logger) -> Tuple[CatBoostClassifier, int, float, Dict[str, object]]:
    params = params.copy()
    train_pool = Pool(X_tr, y_tr, weight=w_tr, cat_features=cat_cols)
    val_pool = Pool(X_val, y_val, weight=w_val, cat_features=cat_cols)
    try:
        model = CatBoostClassifier(**params)
        model.fit(train_pool, eval_set=val_pool, use_best_model=True)
    except Exception as e:
        logger.warning(f"GPU fit failed, fallback to CPU: {e}")
        params.pop("devices", None)
        params.pop("gpu_ram_part", None)
        params.pop("gpu_cat_features_storage", None)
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


def refit_full_catboost(X: pd.DataFrame, y: np.ndarray, w: np.ndarray, cat_cols: List[str], base_params: Dict[str, object], best_iter: int) -> CatBoostClassifier:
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


def predict_raw_ensemble_df(models: List[CatBoostClassifier], df: pd.DataFrame, feature_cols: List[str], cat_cols: List[str], batch_size: int = 400_000) -> np.ndarray:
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


def fit_task_ensemble_with_holdout(X_tr: pd.DataFrame, y_tr: np.ndarray, w_tr: np.ndarray, X_val: pd.DataFrame, y_val: np.ndarray, w_val: np.ndarray, cat_cols: List[str], cfg: CFG, logger: logging.Logger, task_name: str, ensemble_size: int) -> Tuple[List[CatBoostClassifier], List[int], List[Dict[str, object]], np.ndarray, float]:
    models: List[CatBoostClassifier] = []
    best_iters: List[int] = []
    used_params_list: List[Dict[str, object]] = []
    val_preds: List[np.ndarray] = []
    for vidx in range(ensemble_size):
        params = task_catboost_params(cfg, task_name, vidx)
        logger.info(f"fit {task_name} variant {vidx + 1}/{ensemble_size}")
        model, best_iter, _, used_params = fit_catboost_with_holdout(X_tr, y_tr, w_tr, X_val, y_val, w_val, cat_cols, params, logger)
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


def refit_save_full_ensemble(X: pd.DataFrame, y: np.ndarray, w: np.ndarray, cat_cols: List[str], used_params_list: List[Dict[str, object]], best_iters: List[int], logger: logging.Logger, task_name: str, model_dir: Path, file_prefix: str, save_models: bool) -> Tuple[List[str], List[CatBoostClassifier]]:
    paths: List[str] = []
    models: List[CatBoostClassifier] = []
    for vidx, (params, best_iter) in enumerate(zip(used_params_list, best_iters)):
        logger.info(f"refit full {task_name} variant {vidx + 1}/{len(best_iters)}")
        model = refit_full_catboost(X, y, w, cat_cols, params, best_iter)
        if save_models:
            model_path = model_dir / f"{file_prefix}_v{vidx}.cbm"
            model.save_model(str(model_path))
            paths.append(str(model_path))
        models.append(model)
    return paths, models


# =========================
# Blend / meta helpers
# =========================


def _safe_series_values(df: pd.DataFrame, col: str, default: float = 0.0, dtype=np.float32) -> np.ndarray:
    if col in df.columns:
        return df[col].fillna(default).to_numpy(dtype=dtype, copy=False)
    return np.full(len(df), default, dtype=dtype)


def build_row_anomaly_score(df: pd.DataFrame) -> np.ndarray:
    return (
        (_safe_series_values(df, "is_new_desc_48h", 0, np.int16) == 1).astype(np.int16)
        + (_safe_series_values(df, "is_new_subtype_48h", 0, np.int16) == 1).astype(np.int16)
        + (_safe_series_values(df, "is_new_session_48h", 0, np.int16) == 1).astype(np.int16)
        + (_safe_series_values(df, "channel_switch_from_prev", 0, np.int16) == 1).astype(np.int16)
        + (_safe_series_values(df, "timezone_change_from_prev", 0, np.int16) == 1).astype(np.int16)
        + (_safe_series_values(df, "device_signature_change_from_prev", 0, np.int16) == 1).astype(np.int16)
        + (_safe_series_values(df, "amount_spike_vs_prev", 0, np.int16) == 1).astype(np.int16)
        + (_safe_series_values(df, "risk_flags_cnt_48h", 0, np.float32) > 0).astype(np.int16)
        + ((_safe_series_values(df, "sec_since_prev_event", -1, np.float32) >= 0) & (_safe_series_values(df, "sec_since_prev_event", -1, np.float32) < 300)).astype(np.int16)
        + (_safe_series_values(df, "gaps_lt_5m_48h", 0, np.float32) > 0).astype(np.int16)
        + (_safe_series_values(df, "missing_switch_from_prev", 0, np.int16) == 1).astype(np.int16)
    )


def build_calm_score(df: pd.DataFrame) -> np.ndarray:
    return (
        (_safe_series_values(df, "risk_flags_cnt_48h", 0, np.float32) == 0).astype(np.int16)
        + (_safe_series_values(df, "channel_switch_from_prev", 0, np.int16) == 0).astype(np.int16)
        + (_safe_series_values(df, "amount_spike_vs_prev", 0, np.int16) == 0).astype(np.int16)
        + (_safe_series_values(df, "gaps_lt_5m_48h", 0, np.float32) == 0).astype(np.int16)
        + (_safe_series_values(df, "device_signature_change_from_prev", 0, np.int16) == 0).astype(np.int16)
    )


def build_manual_blend(raw_main: np.ndarray, raw_recent: np.ndarray, raw_susp: np.ndarray, raw_rg: np.ndarray, raw_device: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    raw_prod = _logit(_sigmoid(raw_susp) * _sigmoid(raw_rg))
    blend = 0.15 * raw_main + 0.15 * raw_recent + 0.45 * raw_susp + 0.15 * raw_prod + 0.10 * raw_device
    return blend, raw_prod


def build_meta_frame(df: pd.DataFrame, raw_main: np.ndarray, raw_recent: np.ndarray, raw_susp: np.ndarray, raw_rg: np.ndarray, raw_device: np.ndarray) -> pd.DataFrame:
    raw_blend, raw_prod = build_manual_blend(raw_main, raw_recent, raw_susp, raw_rg, raw_device)
    anomaly = build_row_anomaly_score(df)
    calm = build_calm_score(df)
    return pd.DataFrame({
        "s_main": np.asarray(raw_main, dtype=np.float32),
        "s_recent": np.asarray(raw_recent, dtype=np.float32),
        "s_susp": np.asarray(raw_susp, dtype=np.float32),
        "s_rg": np.asarray(raw_rg, dtype=np.float32),
        "s_device": np.asarray(raw_device, dtype=np.float32),
        "s_prod": np.asarray(raw_prod, dtype=np.float32),
        "s_blend_manual": np.asarray(raw_blend, dtype=np.float32),
        "p_main": np.asarray(_sigmoid(raw_main), dtype=np.float32),
        "p_recent": np.asarray(_sigmoid(raw_recent), dtype=np.float32),
        "p_susp": np.asarray(_sigmoid(raw_susp), dtype=np.float32),
        "p_rg": np.asarray(_sigmoid(raw_rg), dtype=np.float32),
        "p_device": np.asarray(_sigmoid(raw_device), dtype=np.float32),
        "anomaly_score": np.asarray(anomaly, dtype=np.float32),
        "calm_score": np.asarray(calm, dtype=np.float32),
        "events_before_today": _safe_series_values(df, "events_before_today", 0, np.float32),
        "event_day_number": _safe_series_values(df, "event_day_number", 0, np.float32),
        "cust_prev_events": _safe_series_values(df, "cust_prev_events", 0, np.float32),
        "risk_flags_cnt_48h": _safe_series_values(df, "risk_flags_cnt_48h", 0, np.float32),
        "device_risk_flags_cur": _safe_series_values(df, "device_risk_flags_cur", 0, np.float32),
        "cnt_48h_same_desc": _safe_series_values(df, "cnt_48h_same_desc", 0, np.float32),
        "cnt_prev_same_mcc": _safe_series_values(df, "cnt_prev_same_mcc", 0, np.float32),
    })


def fit_meta_models(meta_df: pd.DataFrame, y: np.ndarray, cfg: CFG, logger: logging.Logger) -> Dict[str, Pipeline]:
    y = np.asarray(y, dtype=np.int8)
    pos_weight = float(max(1.0, (len(y) - y.sum()) / max(1, y.sum())))
    models: Dict[str, Pipeline] = {}
    pipe_main = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=cfg.meta_c_main, class_weight={0: 1.0, 1: pos_weight}, max_iter=1000, random_state=cfg.seed)),
    ])
    pipe_alt = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=cfg.meta_c_alt, class_weight={0: 1.0, 1: pos_weight}, max_iter=1000, random_state=cfg.seed + 17)),
    ])
    pipe_main.fit(meta_df, y)
    pipe_alt.fit(meta_df, y)
    logger.info(f"META_MAIN  oof PR-AUC = {safe_ap(y, pipe_main.decision_function(meta_df)):.6f}")
    logger.info(f"META_ALT   oof PR-AUC = {safe_ap(y, pipe_alt.decision_function(meta_df)):.6f}")
    models["meta_main"] = pipe_main
    models["meta_alt"] = pipe_alt
    return models


def predict_meta_ensemble(meta_models: Dict[str, Pipeline], meta_df: pd.DataFrame) -> np.ndarray:
    preds = []
    for m in meta_models.values():
        preds.append(np.asarray(m.decision_function(meta_df), dtype=np.float64))
    return np.mean(np.vstack(preds), axis=0)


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


def make_time_meta_folds(train_df: pd.DataFrame) -> List[Tuple[str, np.ndarray, np.ndarray]]:
    folds: List[Tuple[str, np.ndarray, np.ndarray]] = []
    ts = pd.to_datetime(train_df["event_ts"])
    specs = [
        ("fold_mar", pd.Timestamp("2025-03-01 00:00:00"), pd.Timestamp("2025-04-01 00:00:00")),
        ("fold_apr", pd.Timestamp("2025-04-01 00:00:00"), pd.Timestamp("2025-05-01 00:00:00")),
        ("fold_may", pd.Timestamp("2025-05-01 00:00:00"), None),
    ]
    for name, start, end in specs:
        tr_mask = ts < start
        if end is None:
            va_mask = ts >= start
        else:
            va_mask = (ts >= start) & (ts < end)
        folds.append((name, tr_mask.values, va_mask.values))
    return folds


# =========================
# Pseudo-labeling
# =========================


def select_pretest_pseudo(pretest_df: pd.DataFrame, feat_all: List[str], cat_all: List[str], feat_susp: List[str], cat_susp: List[str], feat_device: List[str], cat_device: List[str], models_main: List[CatBoostClassifier], models_recent: List[CatBoostClassifier], models_susp: List[CatBoostClassifier], models_rg: List[CatBoostClassifier], models_device: List[CatBoostClassifier], cfg: CFG, logger: logging.Logger) -> Tuple[pd.DataFrame, Dict[str, object]]:
    if len(pretest_df) == 0:
        return pd.DataFrame(), {"used": False, "reason": "empty_pretest"}
    max_ts = pretest_df["event_ts"].max()
    late_cutoff = max_ts - pd.Timedelta(days=cfg.pseudo_recent_days)
    work_df = pretest_df.loc[pretest_df["event_ts"] >= late_cutoff].reset_index(drop=True)
    if len(work_df) == 0:
        return pd.DataFrame(), {"used": False, "reason": "empty_late_pretest", "pretest_rows": int(len(pretest_df))}
    logger.info(f"pseudo-labeling on late PRETEST only: rows={len(work_df):,} / total={len(pretest_df):,}")
    raw_main = predict_raw_ensemble_df(models_main, work_df, feat_all, cat_all, batch_size=cfg.predict_batch_size)
    raw_recent = predict_raw_ensemble_df(models_recent, work_df, feat_all, cat_all, batch_size=cfg.predict_batch_size)
    raw_susp = predict_raw_ensemble_df(models_susp, work_df, feat_susp, cat_susp, batch_size=cfg.predict_batch_size)
    raw_rg = predict_raw_ensemble_df(models_rg, work_df, feat_all, cat_all, batch_size=cfg.predict_batch_size)
    raw_device = predict_raw_ensemble_df(models_device, work_df, feat_device, cat_device, batch_size=cfg.predict_batch_size) if models_device else np.zeros_like(raw_susp)
    raw_blend, _ = build_manual_blend(raw_main, raw_recent, raw_susp, raw_rg, raw_device)
    p_blend = _sigmoid(raw_blend)
    p_susp = _sigmoid(raw_susp)
    p_rg = _sigmoid(raw_rg)
    p_main = _sigmoid(raw_main)
    pos_thr = max(cfg.pseudo_pos_min_prob, float(np.quantile(p_blend, cfg.pseudo_pos_quantile)))
    neg_thr = min(cfg.pseudo_neg_max_prob, float(np.quantile(p_blend, cfg.pseudo_neg_quantile)))
    susp_pos_thr = max(cfg.pseudo_susp_pos_min_prob, float(np.quantile(p_susp, cfg.pseudo_susp_pos_quantile)))
    susp_neg_thr = min(cfg.pseudo_susp_neg_max_prob, float(np.quantile(p_susp, cfg.pseudo_susp_neg_quantile)))
    rg_pos_thr = max(cfg.pseudo_rg_pos_min_prob, float(np.quantile(p_rg, cfg.pseudo_rg_pos_quantile)))
    anomaly_score = build_row_anomaly_score(work_df)
    calm_score = build_calm_score(work_df)
    pos_mask = (p_blend >= pos_thr) & ((p_susp >= susp_pos_thr) | (p_rg >= rg_pos_thr) | (p_main >= max(0.88, pos_thr - 0.04))) & (anomaly_score >= 1)
    neg_mask = (p_blend <= neg_thr) & (p_susp <= susp_neg_thr) & (calm_score >= 4)
    pos_idx = np.where(pos_mask)[0]
    neg_idx = np.where(neg_mask)[0]
    if len(pos_idx) > cfg.pseudo_max_pos:
        rank = raw_blend[pos_idx] + 0.2 * raw_susp[pos_idx] + 0.1 * anomaly_score[pos_idx]
        pos_idx = pos_idx[np.argsort(-rank)[: cfg.pseudo_max_pos]]
    if len(neg_idx) > cfg.pseudo_max_neg:
        rank = raw_blend[neg_idx] + 0.2 * raw_susp[neg_idx]
        neg_idx = neg_idx[np.argsort(rank)[: cfg.pseudo_max_neg]]
    pos_df = work_df.iloc[pos_idx].copy()
    neg_df = work_df.iloc[neg_idx].copy()
    pos_df["pseudo_label"] = 1
    pos_df["pseudo_weight"] = np.where(anomaly_score[pos_idx] >= 2, cfg.pseudo_pos_weight, cfg.pseudo_pos_weight * 0.75).astype(np.float32)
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
        "pretest_late_rows": int(len(work_df)),
        "pseudo_pos": int(len(pos_df)),
        "pseudo_neg": int(len(neg_df)),
        "pos_thr": pos_thr,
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
# Expert train wrappers
# =========================


def fit_experts_on_split(train_part: pd.DataFrame, val_part: pd.DataFrame, feat_all: List[str], cat_all: List[str], feat_susp: List[str], cat_susp: List[str], feat_device: List[str], cat_device: List[str], cfg: CFG, logger: logging.Logger, ensemble_size: int) -> Dict[str, object]:
    raw_target_train = train_part["train_target_raw"].values
    raw_target_val = val_part["train_target_raw"].values
    y_main_train = train_part["target_bin"].astype(np.int8).values
    y_main_val = val_part["target_bin"].astype(np.int8).values

    models_main, best_iters_main, used_params_main, pred_main_val, ap_main = fit_task_ensemble_with_holdout(
        train_part[feat_all], y_main_train, make_main_weights(raw_target_train),
        val_part[feat_all], y_main_val, make_main_weights(raw_target_val),
        cat_all, cfg, logger, "MAIN", ensemble_size,
    )

    recent_border = pd.Timestamp(cfg.recent_border)
    recent_train_mask = (train_part["event_ts"] >= recent_border) | (train_part["train_target_raw"] != -1)
    recent_val_mask = (val_part["event_ts"] >= recent_border) | (val_part["train_target_raw"] != -1)
    models_recent, best_iters_recent, used_params_recent, _, ap_recent = fit_task_ensemble_with_holdout(
        train_part.loc[recent_train_mask, feat_all], train_part.loc[recent_train_mask, "target_bin"].astype(np.int8).values, make_main_weights(train_part.loc[recent_train_mask, "train_target_raw"].values),
        val_part.loc[recent_val_mask, feat_all], val_part.loc[recent_val_mask, "target_bin"].astype(np.int8).values, make_main_weights(val_part.loc[recent_val_mask, "train_target_raw"].values),
        cat_all, cfg, logger, "RECENT", ensemble_size,
    )
    pred_recent_val = predict_raw_ensemble_df(models_recent, val_part, feat_all, cat_all, batch_size=cfg.predict_batch_size)

    y_susp_train = (raw_target_train != -1).astype(np.int8)
    y_susp_val = (raw_target_val != -1).astype(np.int8)
    w_susp_train = np.where(raw_target_train != -1, 6.0, 1.2).astype(np.float32)
    w_susp_val = np.where(raw_target_val != -1, 6.0, 1.2).astype(np.float32)
    models_susp, best_iters_susp, used_params_susp, pred_susp_val, ap_susp = fit_task_ensemble_with_holdout(
        train_part[feat_susp], y_susp_train, w_susp_train,
        val_part[feat_susp], y_susp_val, w_susp_val,
        cat_susp, cfg, logger, "SUSP", ensemble_size,
    )

    labeled_train_mask = train_part["train_target_raw"].values != -1
    labeled_val_mask = val_part["train_target_raw"].values != -1
    models_rg, best_iters_rg, used_params_rg, _, ap_rg = fit_task_ensemble_with_holdout(
        train_part.loc[labeled_train_mask, feat_all], train_part.loc[labeled_train_mask, "target_bin"].astype(np.int8).values, make_rg_weights(train_part.loc[labeled_train_mask, "train_target_raw"].values),
        val_part.loc[labeled_val_mask, feat_all], val_part.loc[labeled_val_mask, "target_bin"].astype(np.int8).values, make_rg_weights(val_part.loc[labeled_val_mask, "train_target_raw"].values),
        cat_all, cfg, logger, "RG", 1,
    )
    pred_rg_val = predict_raw_ensemble_df(models_rg, val_part, feat_all, cat_all, batch_size=cfg.predict_batch_size)

    if cfg.use_device_expert:
        models_device, best_iters_device, used_params_device, pred_device_val, ap_device = fit_task_ensemble_with_holdout(
            train_part[feat_device], y_main_train, make_device_weights(train_part, raw_target_train),
            val_part[feat_device], y_main_val, make_device_weights(val_part, raw_target_val),
            cat_device, cfg, logger, "DEVICE", max(1, min(ensemble_size, 2)),
        )
    else:
        models_device, best_iters_device, used_params_device = [], [], []
        pred_device_val = np.zeros(len(val_part), dtype=np.float64)
        ap_device = float("nan")

    return {
        "models_main": models_main, "best_iters_main": best_iters_main, "used_params_main": used_params_main, "pred_main_val": pred_main_val, "ap_main": ap_main,
        "models_recent": models_recent, "best_iters_recent": best_iters_recent, "used_params_recent": used_params_recent, "pred_recent_val": pred_recent_val, "ap_recent": ap_recent,
        "models_susp": models_susp, "best_iters_susp": best_iters_susp, "used_params_susp": used_params_susp, "pred_susp_val": pred_susp_val, "ap_susp": ap_susp,
        "models_rg": models_rg, "best_iters_rg": best_iters_rg, "used_params_rg": used_params_rg, "pred_rg_val": pred_rg_val, "ap_rg": ap_rg,
        "models_device": models_device, "best_iters_device": best_iters_device, "used_params_device": used_params_device, "pred_device_val": pred_device_val, "ap_device": ap_device,
    }


# =========================
# Main pipeline
# =========================


def run_pipeline(cfg: CFG) -> None:
    ensure_dirs(cfg)
    logger = setup_logging(cfg.out_dir)
    logger.info("start pipeline")
    logger.info(json.dumps(asdict(cfg), ensure_ascii=False, indent=2, default=json_default))

    union_shap_features = load_union_shap_features(cfg, logger)
    feature_cols, cat_cols, num_cols, subset_info = prepare_feature_lists(cfg, logger, union_shap_features)
    feat_all, cat_all = _feature_subset(feature_cols, cat_cols, "all")
    feat_susp, cat_susp = _feature_subset(feature_cols, cat_cols, "susp_behavior")
    feat_device, cat_device = _feature_subset(feature_cols, cat_cols, "device")

    train_df, medians = load_split_to_pandas(cfg, "train", feature_cols, cat_cols, num_cols, None, logger)
    save_json(cfg.out_dir / "run_info_init.json", {
        "cfg": asdict(cfg),
        "n_train": int(len(train_df)),
        "n_features": int(len(feature_cols)),
        "n_cat": int(len(cat_cols)),
        "n_num": int(len(num_cols)),
        "n_feat_all": int(len(feat_all)),
        "n_feat_susp": int(len(feat_susp)),
        "n_feat_device": int(len(feat_device)),
        "subset_info": subset_info,
    })

    # -------- OOF meta --------
    folds = make_time_meta_folds(train_df)
    oof_meta_parts: List[pd.DataFrame] = []
    oof_y_parts: List[np.ndarray] = []
    oof_event_parts: List[pd.Series] = []

    for fold_name, tr_mask, va_mask in folds:
        fold_train = train_df.loc[tr_mask].reset_index(drop=True)
        fold_val = train_df.loc[va_mask].reset_index(drop=True)
        if len(fold_val) == 0 or fold_val["target_bin"].sum() == 0:
            logger.info(f"skip {fold_name}: empty or no positives in validation")
            continue
        logger.info(f"OOF {fold_name}: train={len(fold_train):,} val={len(fold_val):,}")
        expert_res = fit_experts_on_split(fold_train, fold_val, feat_all, cat_all, feat_susp, cat_susp, feat_device, cat_device, cfg, logger, cfg.oof_ensemble_size)
        meta_fold = build_meta_frame(
            fold_val,
            expert_res["pred_main_val"],
            expert_res["pred_recent_val"],
            expert_res["pred_susp_val"],
            expert_res["pred_rg_val"],
            expert_res["pred_device_val"],
        )
        oof_meta_parts.append(meta_fold)
        oof_y_parts.append(fold_val["target_bin"].astype(np.int8).values)
        oof_event_parts.append(fold_val["event_id"])
        # free fold models immediately
        for k, v in expert_res.items():
            if k.startswith("models_"):
                del v
        gc.collect()

    if len(oof_meta_parts) == 0:
        raise RuntimeError("No valid OOF folds were produced")

    meta_train = pd.concat(oof_meta_parts, axis=0, ignore_index=True)
    meta_y = np.concatenate(oof_y_parts)
    meta_event_ids = pd.concat(oof_event_parts, axis=0, ignore_index=True)
    meta_models = fit_meta_models(meta_train, meta_y, cfg, logger)
    meta_oof_pred = predict_meta_ensemble(meta_models, meta_train)
    manual_oof_pred = meta_train["s_blend_manual"].values.astype(np.float64)
    logger.info(f"MANUAL_OOF PR-AUC = {safe_ap(meta_y, manual_oof_pred):.6f}")
    logger.info(f"META_OOF   PR-AUC = {safe_ap(meta_y, meta_oof_pred):.6f}")

    meta_oof_df = pd.DataFrame({"event_id": meta_event_ids.values, "target": meta_y, "manual_blend": manual_oof_pred, "meta_pred": meta_oof_pred})
    meta_oof_df.to_csv(cfg.out_dir / "oof_meta_predictions.csv", index=False)
    with (cfg.out_dir / "meta_models.pkl").open("wb") as f:
        pickle.dump(meta_models, f)

    # -------- final base models on full train --------
    logger.info("fit full-train experts for pseudo selection")
    full_res = fit_experts_on_split(train_df, train_df.iloc[: min(5000, len(train_df))].copy(), feat_all, cat_all, feat_susp, cat_susp, feat_device, cat_device, cfg, logger, cfg.full_ensemble_size)
    # We do not use the fake val predictions above; only the fitted models/params/best_iters matter.
    models_main_init = full_res["models_main"]
    models_recent_init = full_res["models_recent"]
    models_susp_init = full_res["models_susp"]
    models_rg_init = full_res["models_rg"]
    models_device_init = full_res["models_device"]
    used_params_main = full_res["used_params_main"]
    best_iters_main = full_res["best_iters_main"]
    used_params_recent = full_res["used_params_recent"]
    best_iters_recent = full_res["best_iters_recent"]
    used_params_susp = full_res["used_params_susp"]
    best_iters_susp = full_res["best_iters_susp"]
    used_params_rg = full_res["used_params_rg"]
    best_iters_rg = full_res["best_iters_rg"]
    used_params_device = full_res["used_params_device"]
    best_iters_device = full_res["best_iters_device"]

    # -------- pseudo --------
    pseudo_df = pd.DataFrame()
    pseudo_stats: Dict[str, object] = {"used": False, "reason": "disabled"}
    if cfg.use_pretest_pseudo:
        pretest_df, _ = load_split_to_pandas(cfg, "pretest", feature_cols, cat_cols, num_cols, medians, logger)
        pseudo_df, pseudo_stats = select_pretest_pseudo(
            pretest_df, feat_all, cat_all, feat_susp, cat_susp, feat_device, cat_device,
            models_main_init, models_recent_init, models_susp_init, models_rg_init, models_device_init,
            cfg, logger,
        )
        del pretest_df
        gc.collect()
    save_json(cfg.out_dir / "pseudo_stats.json", pseudo_stats)

    # free init models before refit
    del models_main_init, models_recent_init, models_susp_init, models_rg_init, models_device_init
    gc.collect()

    # -------- refit with pseudo --------
    raw_target_all = train_df["train_target_raw"].values
    y_main_all = train_df["target_bin"].astype(np.int8).values
    X_all_base = train_df[feat_all]
    X_susp_base = train_df[feat_susp]
    X_device_base = train_df[feat_device]

    X_main_full = X_all_base.copy()
    y_main_full = y_main_all.copy()
    w_main_full = make_main_weights(raw_target_all)
    if len(pseudo_df) > 0:
        X_main_full = pd.concat([X_main_full, pseudo_df[feat_all]], axis=0, ignore_index=True)
        y_main_full = np.concatenate([y_main_full, pseudo_df["pseudo_label"].astype(np.int8).values])
        w_main_full = np.concatenate([w_main_full, pseudo_df["pseudo_weight"].astype(np.float32).values])
    _, models_main_final = refit_save_full_ensemble(X_main_full, y_main_full, w_main_full, cat_all, used_params_main, best_iters_main, logger, "MAIN", cfg.out_dir / "models", "main", cfg.save_models)

    recent_mask_full = (train_df["event_ts"] >= pd.Timestamp(cfg.recent_border)) | (train_df["train_target_raw"] != -1)
    X_recent_full = train_df.loc[recent_mask_full, feat_all].copy()
    y_recent_full = train_df.loc[recent_mask_full, "target_bin"].astype(np.int8).values.copy()
    w_recent_full = make_main_weights(train_df.loc[recent_mask_full, "train_target_raw"].values)
    if len(pseudo_df) > 0:
        X_recent_full = pd.concat([X_recent_full, pseudo_df[feat_all]], axis=0, ignore_index=True)
        y_recent_full = np.concatenate([y_recent_full, pseudo_df["pseudo_label"].astype(np.int8).values])
        w_recent_full = np.concatenate([w_recent_full, pseudo_df["pseudo_weight"].astype(np.float32).values])
    _, models_recent_final = refit_save_full_ensemble(X_recent_full, y_recent_full, w_recent_full, cat_all, used_params_recent, best_iters_recent, logger, "RECENT", cfg.out_dir / "models", "recent", cfg.save_models)

    y_susp_all = (raw_target_all != -1).astype(np.int8)
    w_susp_all = np.where(raw_target_all != -1, 6.0, 1.2).astype(np.float32)
    X_susp_full = X_susp_base.copy()
    y_susp_full = y_susp_all.copy()
    w_susp_full = w_susp_all.copy()
    if len(pseudo_df) > 0:
        X_susp_full = pd.concat([X_susp_full, pseudo_df[feat_susp]], axis=0, ignore_index=True)
        y_susp_full = np.concatenate([y_susp_full, pseudo_df["pseudo_label"].astype(np.int8).values])
        w_susp_full = np.concatenate([w_susp_full, pseudo_df["pseudo_weight"].astype(np.float32).values])
    _, models_susp_final = refit_save_full_ensemble(X_susp_full, y_susp_full, w_susp_full, cat_susp, used_params_susp, best_iters_susp, logger, "SUSP", cfg.out_dir / "models", "suspicious", cfg.save_models)

    labeled_mask = train_df["train_target_raw"].values != -1
    _, models_rg_final = refit_save_full_ensemble(
        train_df.loc[labeled_mask, feat_all],
        train_df.loc[labeled_mask, "target_bin"].astype(np.int8).values,
        make_rg_weights(train_df.loc[labeled_mask, "train_target_raw"].values),
        cat_all, used_params_rg, best_iters_rg, logger, "RG", cfg.out_dir / "models", "red_vs_yellow", cfg.save_models,
    )

    if cfg.use_device_expert:
        X_device_full = X_device_base.copy()
        y_device_full = y_main_all.copy()
        w_device_full = make_device_weights(train_df, raw_target_all)
        if len(pseudo_df) > 0:
            X_device_full = pd.concat([X_device_full, pseudo_df[feat_device]], axis=0, ignore_index=True)
            y_device_full = np.concatenate([y_device_full, pseudo_df["pseudo_label"].astype(np.int8).values])
            w_device_full = np.concatenate([w_device_full, pseudo_df["pseudo_weight"].astype(np.float32).values])
        _, models_device_final = refit_save_full_ensemble(X_device_full, y_device_full, w_device_full, cat_device, used_params_device, best_iters_device, logger, "DEVICE", cfg.out_dir / "models", "device_specialist", cfg.save_models)
    else:
        models_device_final = []

    del X_main_full, y_main_full, w_main_full, X_recent_full, y_recent_full, w_recent_full
    del X_susp_full, y_susp_full, w_susp_full, train_df, raw_target_all, y_main_all, y_susp_all, w_susp_all, pseudo_df
    gc.collect()

    # -------- predict test --------
    test_df, _ = load_split_to_pandas(cfg, "test", feature_cols, cat_cols, num_cols, medians, logger)
    raw_main_test = predict_raw_ensemble_df(models_main_final, test_df, feat_all, cat_all, batch_size=cfg.predict_batch_size)
    raw_recent_test = predict_raw_ensemble_df(models_recent_final, test_df, feat_all, cat_all, batch_size=cfg.predict_batch_size)
    raw_susp_test = predict_raw_ensemble_df(models_susp_final, test_df, feat_susp, cat_susp, batch_size=cfg.predict_batch_size)
    raw_rg_test = predict_raw_ensemble_df(models_rg_final, test_df, feat_all, cat_all, batch_size=cfg.predict_batch_size)
    if models_device_final:
        raw_device_test = predict_raw_ensemble_df(models_device_final, test_df, feat_device, cat_device, batch_size=cfg.predict_batch_size)
    else:
        raw_device_test = np.zeros(len(test_df), dtype=np.float64)

    meta_test = build_meta_frame(test_df, raw_main_test, raw_recent_test, raw_susp_test, raw_rg_test, raw_device_test)
    test_meta_pred = predict_meta_ensemble(meta_models, meta_test)
    test_manual_pred = meta_test["s_blend_manual"].values.astype(np.float64)
    test_final_pred = 0.65 * test_meta_pred + 0.35 * test_manual_pred

    pred_df = pd.DataFrame({"event_id": test_df["event_id"].values, "predict": test_final_pred})
    sample_submit = pd.read_csv(cfg.sample_submit_path)
    submission = sample_submit[["event_id"]].merge(pred_df, on="event_id", how="left")
    missing = int(submission["predict"].isna().sum())
    if missing != 0:
        raise RuntimeError(f"Missing predictions for {missing} test rows")
    submission_path = cfg.out_dir / cfg.submission_name
    submission.to_csv(submission_path, index=False)
    logger.info(f"saved -> {submission_path}")

    if cfg.save_models:
        with (cfg.out_dir / "meta_models.pkl").open("wb") as f:
            pickle.dump(meta_models, f)

    run_info = {
        "cfg": asdict(cfg),
        "submission": str(submission_path),
        "subset_info": subset_info,
        "n_features": int(len(feature_cols)),
        "n_feat_all": int(len(feat_all)),
        "n_feat_susp": int(len(feat_susp)),
        "n_feat_device": int(len(feat_device)),
        "oof_meta_ap": float(safe_ap(meta_y, meta_oof_pred)),
        "oof_manual_ap": float(safe_ap(meta_y, manual_oof_pred)),
        "pseudo_stats": pseudo_stats,
        "submission_name": cfg.submission_name,
    }
    save_json(cfg.out_dir / "run_info.json", run_info)
    logger.info("done")


def main() -> None:
    cfg = parse_args()
    run_pipeline(cfg)


if __name__ == "__main__":
    main()
