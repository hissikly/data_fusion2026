#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Guardian reference pipeline: memory-optimized cache/meta OOF version.

Goals
-----
1) Reuse split shards from rollback cache (tmp/guardian_cache_ranker_rollback_v4).
2) Use feature subset = union(SHAP-selected features, strong baseline CatBoost-0.11 features).
3) Avoid Killed / OOM by:
   - never loading full pretest and test together with train when not needed
   - using late-pretest only for pseudo selection
   - fitting full experts sequentially and predicting sequentially
   - not saving .cbm models by default
4) Keep the same general architecture:
   - MAIN
   - RECENT
   - SUSP
   - RG (red vs yellow)
   - optional DEVICE specialist
   - manual OOF-tuned blend
   - cautious pseudo-labeling on late PRETEST
   - final full refit and test prediction

Default output submission name:
    submission_guardian_REFERENCE_MEMOPT_UNIONPLUS_v2.csv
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
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
import polars as pl
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import average_precision_score

# ---------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------

@dataclass
class CFG:
    cache_dir: Path = Path("tmp/guardian_cache_ranker_rollback_v4")
    out_dir: Path = Path("out_guardian_REFERENCE_MEMOPT_UNIONPLUS_v2")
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

    pseudo_pos_quantile: float = 0.999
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

    predict_batch_size: int = 120000

    meta_c_main: float = 0.35
    meta_c_alt: float = 0.75

    save_models: bool = False
    submission_name: str = "submission_guardian_REFERENCE_MEMOPT_UNIONPLUS_v2.csv"


BEST_CB11_EXTRA_FEATURES: Set[str] = {
    "customer_id", "event_type_nm", "event_desc", "channel_indicator_type",
    "channel_indicator_sub_type", "currency_iso_cd", "mcc_code_i", "pos_cd",
    "timezone", "operating_system_type", "phone_voip_call_state",
    "web_rdp_connection", "developer_tools_i", "compromised_i", "session_id",
    "amt", "amt_log_abs", "amt_is_negative", "hour", "weekday", "day", "month",
    "is_weekend", "event_day_number", "battery_pct", "os_ver_major",
    "screen_w", "screen_h", "screen_pixels", "screen_ratio",
    "is_amt_null", "is_mcc_null", "is_pos_null", "is_timezone_null",
    "is_session_null", "is_os_null", "is_battery_null", "is_screen_null",
    "is_devtools_null", "is_compromised_null", "null_fields_cnt",
    "is_devtools_on", "is_compromised_nonzero", "is_rdp_on", "is_voip_on",
    "cust_prev_events", "cust_prev_amt_mean", "cust_prev_amt_std",
    "sec_since_prev_event", "amt_delta_prev",
    "cnt_prev_same_type", "cnt_prev_same_desc", "cnt_prev_same_mcc",
    "cnt_prev_same_subtype", "cnt_prev_same_session",
    "sec_since_prev_same_type", "sec_since_prev_same_desc",
    "events_before_today",
    "events_cnt_48h", "amt_sum_48h", "amt_mean_48h", "amt_std_48h",
    "amt_ratio_to_mean_48h", "amt_zscore_48h", "gaps_lt_5m_48h",
    "gaps_lt_15m_48h", "channel_switch_cnt_48h", "session_switch_cnt_48h",
    "risk_flags_cnt_48h", "devtools_cnt_48h", "rdp_cnt_48h",
    "voip_cnt_48h", "compromised_cnt_48h",
    "cnt_48h_same_desc", "cnt_48h_same_type", "cnt_48h_same_subtype",
    "cnt_48h_same_session", "cnt_48h_same_mcc",
    "is_new_desc_48h", "is_new_type_48h", "is_new_subtype_48h",
    "is_new_session_48h", "is_new_mcc_48h",
    "channel_switch_from_prev", "session_change_from_prev",
    "timezone_change_from_prev", "screen_change_from_prev",
    "os_change_from_prev", "device_signature_change_from_prev",
    "amount_spike_vs_prev", "missing_switch_from_prev",
    "prior_event_desc_full_cnt", "prior_event_desc_full_red_rate_all",
    "prior_event_desc_full_yellow_rate_all", "prior_event_desc_full_labeled_rate_all",
    "prior_event_desc_full_red_share_labeled", "prior_event_desc_full_yellow_share_labeled",
    "prior_event_desc_full_red_to_yellow_ratio",
    "prior_event_desc_full_red_minus_yellow_share",
    "prior_mcc_code_i_full_red_rate_all", "prior_timezone_full_red_rate_all",
    "prior_channel_indicator_sub_type_full_red_rate_all",
    "prior_event_type_nm_full_red_rate_all", "prior_pos_cd_full_red_rate_all",
    "device_signature", "device_risk_flags_cur",
    "cnt_prev_same_device_signature", "cnt_prev_same_device_transition",
    "sec_since_prev_same_mcc", "sec_since_prev_same_device_transition",
    "sec_since_prev_same_desc_transition",
    "cnt_prev_same_desc_transition", "cnt_prev_same_subtype_transition",
    "events_cnt_15m", "events_cnt_7d", "events_cnt_30d",
    "amt_sum_15m", "amt_ratio_to_mean_30d", "amt_mean_48h_to_prev_mean",
    "amt_mean_48h_to_30d_ratio", "cnt_2h_to_48h_ratio",
    "cnt_48h_to_7d_ratio", "cnt_48h_to_30d_ratio",
    "risk_48h_to_7d_ratio", "risk_48h_to_30d_ratio",
}

ANOMALY_COLS = [
    "is_new_desc_48h", "is_new_subtype_48h", "is_new_session_48h",
    "channel_switch_from_prev", "timezone_change_from_prev",
    "device_signature_change_from_prev", "amount_spike_vs_prev",
    "risk_flags_cnt_48h", "sec_since_prev_event", "gaps_lt_5m_48h",
    "missing_switch_from_prev"
]

META_MIN_COLS = [
    "event_id", "event_ts", "train_target_raw", "target_bin",
    "is_train_sample", "is_pretest", "is_test"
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
    p.add_argument("--recent-border", type=str, default=CFG.recent_border)
    p.add_argument("--oof-ensemble-size", type=int, default=CFG.oof_ensemble_size)
    p.add_argument("--full-ensemble-size", type=int, default=CFG.full_ensemble_size)
    p.add_argument("--no-device-expert", action="store_true")
    p.add_argument("--no-pseudo", action="store_true")
    p.add_argument("--iterations", type=int, default=CFG.iterations)
    p.add_argument("--learning-rate", type=float, default=CFG.learning_rate)
    p.add_argument("--depth", type=int, default=CFG.depth)
    p.add_argument("--l2-leaf-reg", type=float, default=CFG.l2_leaf_reg)
    p.add_argument("--random-strength", type=float, default=CFG.random_strength)
    p.add_argument("--border-count", type=int, default=CFG.border_count)
    p.add_argument("--od-wait", type=int, default=CFG.od_wait)
    p.add_argument("--predict-batch-size", type=int, default=CFG.predict_batch_size)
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
        recent_border=args.recent_border,
        oof_ensemble_size=max(1, int(args.oof_ensemble_size)),
        full_ensemble_size=max(1, int(args.full_ensemble_size)),
        use_device_expert=not args.no_device_expert,
        use_pretest_pseudo=not args.no_pseudo,
        iterations=args.iterations,
        learning_rate=args.learning_rate,
        depth=args.depth,
        l2_leaf_reg=args.l2_leaf_reg,
        random_strength=args.random_strength,
        border_count=args.border_count,
        od_wait=args.od_wait,
        predict_batch_size=int(args.predict_batch_size),
        save_models=bool(args.save_models),
        submission_name=args.submission_name,
    )


def setup_logging(out_dir: Path) -> logging.Logger:
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("guardian_reference_memopt_unionplus_v2")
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
    if isinstance(obj, (np.floating, np.float64, np.float32)):
        return float(obj)
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


def save_json(path: Path, payload: dict) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, default=json_default)


def ensure_dirs(cfg: CFG) -> None:
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    (cfg.out_dir / "tmp").mkdir(parents=True, exist_ok=True)
    if cfg.save_models:
        (cfg.out_dir / "models").mkdir(parents=True, exist_ok=True)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(x, dtype=np.float64), -40, 40)
    return 1.0 / (1.0 + np.exp(-x))


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-8, 1 - 1e-8)
    return np.log(p / (1.0 - p))


def safe_ap(y_true: np.ndarray, raw_score: np.ndarray) -> float:
    y_true = np.asarray(y_true)
    if y_true.sum() <= 0:
        return float("nan")
    return float(average_precision_score(y_true, raw_score))


def _parse_feature_json_payload(payload) -> List[str]:
    if payload is None:
        return []
    if isinstance(payload, list):
        out: List[str] = []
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
        out: List[str] = []
        for value in payload.values():
            out.extend(_parse_feature_json_payload(value))
        return out
    return []


def load_union_shap_features(cfg: CFG, logger: logging.Logger) -> Set[str]:
    paths = [p for p in [cfg.main_shap_json, cfg.susp_shap_json] if p is not None]
    if (not cfg.use_union_shap_subset) or len(paths) == 0:
        logger.info("union SHAP subset disabled or JSONs not provided")
        return set()
    union_set: Set[str] = set()
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"SHAP json not found: {path}")
        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        feats = _parse_feature_json_payload(payload)
        feats = [x for x in feats if isinstance(x, str) and len(x) > 0]
        logger.info(f"loaded SHAP feature list from {path}: {len(feats)} entries")
        union_set.update(feats)
    logger.info(f"union SHAP feature count={len(union_set)}")
    return union_set


def load_split_meta(cache_dir: Path) -> Dict[str, object]:
    meta_path = cache_dir / "split_shards" / "split_meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"split_meta.json not found under {meta_path}")
    with meta_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def choose_feature_subset(split_meta: Dict[str, object], shap_union: Set[str], logger: logging.Logger, out_dir: Path) -> Tuple[List[str], List[str], List[str], dict]:
    feature_cols = list(split_meta["feature_cols"])
    cat_cols = list(split_meta["cat_cols"])
    num_cols = list(split_meta["num_cols"])
    available = set(feature_cols)

    requested = set(BEST_CB11_EXTRA_FEATURES)
    if len(shap_union) > 0:
        requested |= set(shap_union)

    if len(requested) == 0:
        selected = list(feature_cols)
    else:
        selected = [c for c in feature_cols if c in requested]

    for c in ANOMALY_COLS:
        if c in available and c not in selected:
            selected.append(c)

    selected = [c for c in feature_cols if c in set(selected)]
    selected_cat = [c for c in cat_cols if c in selected]
    selected_num = [c for c in num_cols if c in selected]
    missing = sorted(requested - available)

    logger.info(
        f"apply union feature subset: requested={len(requested)}, usable={len(selected)}, missing={len(missing)}"
    )
    info = {
        "requested_union_count": len(requested),
        "usable_feature_count": len(selected),
        "usable_cat_count": len(selected_cat),
        "usable_num_count": len(selected_num),
        "missing_requested_count": len(missing),
        "missing_requested_sample": missing[:200],
        "feature_cols": selected,
        "cat_cols": selected_cat,
        "num_cols": selected_num,
    }
    save_json(out_dir / "used_feature_subset.json", info)
    return selected, selected_cat, selected_num, info


def _split_paths(cache_dir: Path, split_name: str) -> List[Path]:
    paths = sorted((cache_dir / "split_shards").glob(f"{split_name}_part_*.parquet"))
    if not paths:
        raise FileNotFoundError(f"missing split shard(s) for {split_name} under {cache_dir / 'split_shards'}")
    return paths


def _load_split_lazy(cache_dir: Path, split_name: str) -> pl.LazyFrame:
    return pl.concat([pl.scan_parquet(p) for p in _split_paths(cache_dir, split_name)], how="vertical_relaxed")


def load_split_to_pandas(
    cache_dir: Path,
    split_name: str,
    feature_cols: List[str],
    cat_cols: List[str],
    num_cols: List[str],
    logger: logging.Logger,
    extra_cols: Optional[Sequence[str]] = None,
    filter_expr: Optional[pl.Expr] = None,
    medians: Optional[pd.Series] = None,
) -> Tuple[pd.DataFrame, pd.Series]:
    select_cols = list(dict.fromkeys(META_MIN_COLS + list(feature_cols) + list(extra_cols or [])))
    lf = _load_split_lazy(cache_dir, split_name).select([c for c in select_cols if c is not None])
    if filter_expr is not None:
        lf = lf.filter(filter_expr)
    df_pl = lf.collect(engine="streaming")
    logger.info(f"loaded split={split_name} rows={df_pl.height:,} cols={len(df_pl.columns)}")
    df = df_pl.to_pandas()
    del df_pl
    gc.collect()

    if "event_ts" in df.columns:
        df["event_ts"] = pd.to_datetime(df["event_ts"])

    for c in cat_cols:
        if c in df.columns:
            df[c] = df[c].fillna(-1).astype(np.int32, copy=False)

    if medians is None:
        work_num_cols = [c for c in num_cols if c in df.columns]
        medians = df[work_num_cols].median(numeric_only=True)

    for c in num_cols:
        if c in df.columns:
            fill_val = medians[c] if c in medians.index else 0.0
            df[c] = df[c].fillna(fill_val).astype(np.float32, copy=False)

    if "train_target_raw" in df.columns:
        df["train_target_raw"] = df["train_target_raw"].fillna(-9).astype(np.int8, copy=False)
    if "target_bin" in df.columns:
        df["target_bin"] = df["target_bin"].fillna(0).astype(np.int8, copy=False)
    for bcol in ["is_train_sample", "is_pretest", "is_test"]:
        if bcol in df.columns:
            df[bcol] = df[bcol].astype(bool, copy=False)
    return df, medians


def get_pretest_late_cutoff(cache_dir: Path, recent_days: int) -> pd.Timestamp:
    max_ts = _load_split_lazy(cache_dir, "pretest").select(pl.max("event_ts").alias("mx")).collect().item()
    return pd.Timestamp(max_ts) - pd.Timedelta(days=int(recent_days))


def base_params(cfg: CFG) -> Dict[str, object]:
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
        })
    return params


def task_params(cfg: CFG, task: str, variant_idx: int = 0) -> Dict[str, object]:
    p = base_params(cfg).copy()
    p["random_seed"] = int(cfg.seed) + 137 * variant_idx

    if task == "MAIN":
        p.update({
            "depth": 9 if variant_idx == 0 else 8,
            "learning_rate": 0.03 if variant_idx == 0 else 0.027,
            "iterations": 9000 if variant_idx == 0 else 6500,
            "od_wait": 450,
            "border_count": 128,
            "l2_leaf_reg": 8.0 if variant_idx == 0 else 12.0,
            "random_strength": 0.5 if variant_idx == 0 else 0.85,
            "subsample": 0.80 if variant_idx == 0 else 0.90,
        })
    elif task == "RECENT":
        p.update({
            "depth": 8 if variant_idx == 0 else 7,
            "learning_rate": 0.04 if variant_idx == 0 else 0.05,
            "iterations": 3200 if variant_idx == 0 else 2200,
            "od_wait": 220 if variant_idx == 0 else 160,
            "border_count": 96,
            "l2_leaf_reg": 10.0 if variant_idx == 0 else 14.0,
            "random_strength": 0.7 if variant_idx == 0 else 1.0,
            "subsample": 0.85 if variant_idx == 0 else 0.95,
        })
    elif task == "SUSP":
        p.update({
            "depth": 7 if variant_idx == 0 else 6,
            "learning_rate": 0.05 if variant_idx == 0 else 0.06,
            "iterations": 3600 if variant_idx == 0 else 2400,
            "od_wait": 220 if variant_idx == 0 else 160,
            "border_count": 64,
            "l2_leaf_reg": 14.0 if variant_idx == 0 else 18.0,
            "random_strength": 0.9 if variant_idx == 0 else 1.2,
            "subsample": 0.85 if variant_idx == 0 else 0.95,
        })
    elif task == "RG":
        p.update({
            "depth": 7 if variant_idx == 0 else 6,
            "learning_rate": 0.05 if variant_idx == 0 else 0.06,
            "iterations": 2200 if variant_idx == 0 else 1500,
            "od_wait": 160 if variant_idx == 0 else 120,
            "border_count": 64,
            "l2_leaf_reg": 10.0 if variant_idx == 0 else 14.0,
            "random_strength": 0.7 if variant_idx == 0 else 1.0,
            "subsample": 0.85 if variant_idx == 0 else 0.95,
        })
    elif task == "DEVICE":
        p.update({
            "depth": 7 if variant_idx == 0 else 6,
            "learning_rate": 0.05 if variant_idx == 0 else 0.06,
            "iterations": 2600 if variant_idx == 0 else 1800,
            "od_wait": 180 if variant_idx == 0 else 130,
            "border_count": 64,
            "l2_leaf_reg": 12.0 if variant_idx == 0 else 16.0,
            "random_strength": 0.9 if variant_idx == 0 else 1.2,
            "subsample": 0.85 if variant_idx == 0 else 0.95,
        })
    else:
        raise ValueError(task)
    return p


def make_main_weights(raw_target: np.ndarray) -> np.ndarray:
    return np.where(raw_target == 1, 10.0, np.where(raw_target == 0, 2.5, 1.0)).astype(np.float32)


def make_susp_weights(raw_target: np.ndarray) -> np.ndarray:
    return np.where(raw_target != -1, 6.0, 1.2).astype(np.float32)


def make_rg_weights(raw_target_labeled: np.ndarray) -> np.ndarray:
    return np.where(raw_target_labeled == 1, 2.2, 1.0).astype(np.float32)


def make_device_weights(raw_target: np.ndarray) -> np.ndarray:
    return np.where(raw_target == 1, 9.0, np.where(raw_target == 0, 2.0, 1.4)).astype(np.float32)


def fit_cb_holdout(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    w_val: np.ndarray,
    cat_cols: List[str],
    params: Dict[str, object],
    logger: logging.Logger,
) -> Tuple[CatBoostClassifier, int, float]:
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

    raw_val = model.predict(val_pool, prediction_type="RawFormulaVal")
    ap = safe_ap(y_val, raw_val)
    best_iter = model.get_best_iteration()
    if best_iter is None or best_iter <= 0:
        best_iter = int(params.get("iterations", 1000))
    logger.info(f"best_iter={best_iter} val_pr_auc={ap:.6f}")
    del train_pool, val_pool
    gc.collect()
    return model, int(best_iter), float(ap)


def fit_task_single_fold(
    task: str,
    X_tr: pd.DataFrame,
    raw_target_tr: np.ndarray,
    y_bin_tr: np.ndarray,
    X_val: pd.DataFrame,
    raw_target_val: np.ndarray,
    y_bin_val: np.ndarray,
    cat_cols: List[str],
    cfg: CFG,
    logger: logging.Logger,
    ensemble_size: int,
) -> Tuple[np.ndarray, float]:
    preds: List[np.ndarray] = []
    aps: List[float] = []
    for vidx in range(ensemble_size):
        params = task_params(cfg, task, vidx)
        if task == "MAIN":
            y_tr, y_val = y_bin_tr, y_bin_val
            w_tr, w_val = make_main_weights(raw_target_tr), make_main_weights(raw_target_val)
        elif task == "RECENT":
            y_tr, y_val = y_bin_tr, y_bin_val
            w_tr, w_val = make_main_weights(raw_target_tr), make_main_weights(raw_target_val)
        elif task == "SUSP":
            y_tr, y_val = (raw_target_tr != -1).astype(np.int8), (raw_target_val != -1).astype(np.int8)
            w_tr, w_val = make_susp_weights(raw_target_tr), make_susp_weights(raw_target_val)
        elif task == "RG":
            y_tr, y_val = (raw_target_tr == 1).astype(np.int8), (raw_target_val == 1).astype(np.int8)
            w_tr, w_val = make_rg_weights(raw_target_tr), make_rg_weights(raw_target_val)
        elif task == "DEVICE":
            y_tr, y_val = y_bin_tr, y_bin_val
            w_tr, w_val = make_device_weights(raw_target_tr), make_device_weights(raw_target_val)
        else:
            raise ValueError(task)

        logger.info(f"fit {task} variant {vidx + 1}/{ensemble_size}")
        model, _, ap_task = fit_cb_holdout(
            X_tr, y_tr, w_tr, X_val, y_val, w_val, cat_cols, params, logger
        )
        val_pool = Pool(X_val, cat_features=cat_cols)
        raw = model.predict(val_pool, prediction_type="RawFormulaVal")
        preds.append(raw)
        aps.append(ap_task)
        del model, val_pool
        gc.collect()
    pred = np.mean(np.vstack(preds), axis=0)
    ap = safe_ap(y_bin_val, pred)
    logger.info(f"{task} ensemble val_pr_auc={ap:.6f}")
    return pred, float(ap)


def fit_full_task_predict(
    task: str,
    train_df: pd.DataFrame,
    feature_cols: List[str],
    cat_cols: List[str],
    cfg: CFG,
    logger: logging.Logger,
    score_df: pd.DataFrame,
    pseudo_df: Optional[pd.DataFrame] = None,
) -> np.ndarray:
    preds = np.zeros(len(score_df), dtype=np.float64)

    base_train = train_df
    if task == "RECENT":
        recent_border = pd.Timestamp(cfg.recent_border)
        mask = (train_df["event_ts"] >= recent_border) | (train_df["train_target_raw"] != -1)
        base_train = train_df.loc[mask]
    elif task == "RG":
        base_train = train_df.loc[train_df["train_target_raw"] != -1]

    for vidx in range(cfg.full_ensemble_size):
        params = task_params(cfg, task, vidx)
        logger.info(f"refit full {task} variant {vidx + 1}/{cfg.full_ensemble_size}")

        if task == "MAIN":
            X = base_train[feature_cols]
            y = base_train["target_bin"].astype(np.int8).values
            w = make_main_weights(base_train["train_target_raw"].values)
            if pseudo_df is not None and len(pseudo_df) > 0:
                X = pd.concat([X, pseudo_df[feature_cols]], axis=0, ignore_index=True, copy=False)
                y = np.concatenate([y, pseudo_df["pseudo_label"].astype(np.int8).values])
                w = np.concatenate([w, pseudo_df["pseudo_weight"].astype(np.float32).values])
        elif task == "RECENT":
            X = base_train[feature_cols]
            y = base_train["target_bin"].astype(np.int8).values
            w = make_main_weights(base_train["train_target_raw"].values)
            if pseudo_df is not None and len(pseudo_df) > 0:
                X = pd.concat([X, pseudo_df[feature_cols]], axis=0, ignore_index=True, copy=False)
                y = np.concatenate([y, pseudo_df["pseudo_label"].astype(np.int8).values])
                w = np.concatenate([w, pseudo_df["pseudo_weight"].astype(np.float32).values])
        elif task == "SUSP":
            X = base_train[feature_cols]
            raw_target = base_train["train_target_raw"].values
            y = (raw_target != -1).astype(np.int8)
            w = make_susp_weights(raw_target)
        elif task == "RG":
            X = base_train[feature_cols]
            raw_target = base_train["train_target_raw"].values
            y = (raw_target == 1).astype(np.int8)
            w = make_rg_weights(raw_target)
        elif task == "DEVICE":
            X = base_train[feature_cols]
            raw_target = base_train["train_target_raw"].values
            y = base_train["target_bin"].astype(np.int8).values
            w = make_device_weights(raw_target)
        else:
            raise ValueError(task)

        params.pop("od_type", None)
        params.pop("od_wait", None)
        pool = Pool(X, y, weight=w.astype(np.float32), cat_features=cat_cols)
        try:
            model = CatBoostClassifier(**params)
            model.fit(pool, verbose=200)
        except Exception as e:
            logger.warning(f"full {task} GPU fit failed, fallback CPU: {e}")
            params.pop("devices", None)
            params.pop("gpu_ram_part", None)
            params.pop("gpu_cat_features_storage", None)
            params["task_type"] = "CPU"
            params["thread_count"] = max(1, (os.cpu_count() or 8) - 1)
            model = CatBoostClassifier(**params)
            model.fit(pool, verbose=200)

        if cfg.save_models:
            model_path = cfg.out_dir / "models" / f"{task.lower()}_v{vidx}.cbm"
            model.save_model(str(model_path))

        for start in range(0, len(score_df), cfg.predict_batch_size):
            end = min(start + cfg.predict_batch_size, len(score_df))
            score_pool = Pool(score_df.iloc[start:end][feature_cols], cat_features=cat_cols)
            preds[start:end] += model.predict(score_pool, prediction_type="RawFormulaVal") / float(cfg.full_ensemble_size)
            del score_pool
        del pool, model, X, y, w
        gc.collect()

    return preds


def safe_col(df: pd.DataFrame, col: str, fill_value: float = 0.0) -> np.ndarray:
    if col in df.columns:
        return df[col].fillna(fill_value).values
    return np.full(len(df), fill_value, dtype=np.float32)


def build_row_anomaly_score(df: pd.DataFrame) -> np.ndarray:
    return (
        (safe_col(df, "is_new_desc_48h", 0) == 1).astype(np.int16)
        + (safe_col(df, "is_new_subtype_48h", 0) == 1).astype(np.int16)
        + (safe_col(df, "is_new_session_48h", 0) == 1).astype(np.int16)
        + (safe_col(df, "channel_switch_from_prev", 0) == 1).astype(np.int16)
        + (safe_col(df, "timezone_change_from_prev", 0) == 1).astype(np.int16)
        + (safe_col(df, "device_signature_change_from_prev", 0) == 1).astype(np.int16)
        + (safe_col(df, "amount_spike_vs_prev", 0) == 1).astype(np.int16)
        + (safe_col(df, "risk_flags_cnt_48h", 0) > 0).astype(np.int16)
        + (((safe_col(df, "sec_since_prev_event", -1) >= 0) & (safe_col(df, "sec_since_prev_event", -1) < 300))).astype(np.int16)
        + (safe_col(df, "gaps_lt_5m_48h", 0) > 0).astype(np.int16)
        + (safe_col(df, "missing_switch_from_prev", 0) == 1).astype(np.int16)
    )


def build_calm_score(df: pd.DataFrame) -> np.ndarray:
    return (
        (safe_col(df, "risk_flags_cnt_48h", 0) == 0).astype(np.int16)
        + (safe_col(df, "channel_switch_from_prev", 0) == 0).astype(np.int16)
        + (safe_col(df, "amount_spike_vs_prev", 0) == 0).astype(np.int16)
        + (safe_col(df, "gaps_lt_5m_48h", 0) == 0).astype(np.int16)
        + (safe_col(df, "device_signature_change_from_prev", 0) == 0).astype(np.int16)
    )


def manual_blend_search(
    y: np.ndarray,
    raw_main: np.ndarray,
    raw_recent: np.ndarray,
    raw_susp: np.ndarray,
    raw_rg: np.ndarray,
    raw_device: Optional[np.ndarray],
) -> Tuple[Dict[str, float], float]:
    raw_prod = _logit(_sigmoid(raw_susp) * _sigmoid(raw_rg))
    best_ap = -1.0
    best_cfg = {"w_main": 0.20, "w_recent": 0.10, "w_prod": 0.20, "w_susp": 0.45, "w_device": 0.05}

    device_grid = [0.0, 0.02, 0.05, 0.08] if raw_device is not None else [0.0]
    for w_device in device_grid:
        for w_main in [0.10, 0.15, 0.20, 0.25, 0.30, 0.35]:
            for w_recent in [0.0, 0.05, 0.10, 0.15]:
                for w_prod in [0.10, 0.15, 0.20, 0.25, 0.30, 0.35]:
                    w_susp = 1.0 - w_device - w_main - w_recent - w_prod
                    if w_susp < 0.0 or w_susp > 0.75:
                        continue
                    pred = w_main * raw_main + w_recent * raw_recent + w_prod * raw_prod + w_susp * raw_susp
                    if raw_device is not None and w_device > 0:
                        pred = pred + w_device * raw_device
                    ap = average_precision_score(y, pred)
                    if ap > best_ap:
                        best_ap = float(ap)
                        best_cfg = {
                            "w_main": float(w_main),
                            "w_recent": float(w_recent),
                            "w_prod": float(w_prod),
                            "w_susp": float(w_susp),
                            "w_device": float(w_device),
                        }
    return best_cfg, best_ap


def apply_manual_blend(
    cfg_blend: Dict[str, float],
    raw_main: np.ndarray,
    raw_recent: np.ndarray,
    raw_susp: np.ndarray,
    raw_rg: np.ndarray,
    raw_device: Optional[np.ndarray],
) -> np.ndarray:
    raw_prod = _logit(_sigmoid(raw_susp) * _sigmoid(raw_rg))
    pred = (
        cfg_blend["w_main"] * raw_main
        + cfg_blend["w_recent"] * raw_recent
        + cfg_blend["w_prod"] * raw_prod
        + cfg_blend["w_susp"] * raw_susp
    )
    if raw_device is not None and cfg_blend.get("w_device", 0.0) > 0:
        pred = pred + cfg_blend["w_device"] * raw_device
    return pred


def select_pretest_pseudo(
    late_pretest_df: pd.DataFrame,
    raw_main: np.ndarray,
    raw_recent: np.ndarray,
    raw_susp: np.ndarray,
    raw_rg: np.ndarray,
    raw_device: Optional[np.ndarray],
    blend_cfg: Dict[str, float],
    cfg: CFG,
    logger: logging.Logger,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    if len(late_pretest_df) == 0:
        return pd.DataFrame(), {"used": False, "reason": "empty_late_pretest"}

    raw_blend = apply_manual_blend(blend_cfg, raw_main, raw_recent, raw_susp, raw_rg, raw_device)
    p_blend = _sigmoid(raw_blend)
    p_susp = _sigmoid(raw_susp)
    p_rg = _sigmoid(raw_rg)

    pos_thr = max(cfg.pseudo_pos_min_prob, float(np.quantile(p_blend, cfg.pseudo_pos_quantile)))
    neg_thr = min(cfg.pseudo_neg_max_prob, float(np.quantile(p_blend, cfg.pseudo_neg_quantile)))
    susp_pos_thr = max(cfg.pseudo_susp_pos_min_prob, float(np.quantile(p_susp, cfg.pseudo_susp_pos_quantile)))
    susp_neg_thr = min(cfg.pseudo_susp_neg_max_prob, float(np.quantile(p_susp, cfg.pseudo_susp_neg_quantile)))
    rg_pos_thr = max(cfg.pseudo_rg_pos_min_prob, float(np.quantile(p_rg, cfg.pseudo_rg_pos_quantile)))

    anomaly = build_row_anomaly_score(late_pretest_df)
    calm = build_calm_score(late_pretest_df)

    strong_blend = p_blend >= pos_thr
    strong_susp = p_susp >= susp_pos_thr
    strong_rg = p_rg >= rg_pos_thr

    pos_mask = strong_blend & (strong_susp | strong_rg) & (anomaly >= 2)
    neg_mask = (p_blend <= neg_thr) & (p_susp <= susp_neg_thr) & (calm >= 4)

    pos_idx = np.where(pos_mask)[0]
    neg_idx = np.where(neg_mask)[0]

    if len(pos_idx) > cfg.pseudo_max_pos:
        rank = raw_blend[pos_idx] + 0.2 * raw_susp[pos_idx] + 0.1 * anomaly[pos_idx]
        pos_idx = pos_idx[np.argsort(-rank)[: cfg.pseudo_max_pos]]
    if len(neg_idx) > cfg.pseudo_max_neg:
        rank = raw_blend[neg_idx] + 0.2 * raw_susp[neg_idx]
        neg_idx = neg_idx[np.argsort(rank)[: cfg.pseudo_max_neg]]

    pos_df = late_pretest_df.iloc[pos_idx].copy()
    neg_df = late_pretest_df.iloc[neg_idx].copy()

    pos_df["pseudo_label"] = 1
    pos_df["pseudo_weight"] = np.where(anomaly[pos_idx] >= 3, cfg.pseudo_pos_weight, cfg.pseudo_pos_weight * 0.75).astype(np.float32)
    pos_df["pseudo_source"] = "late_pretest_pos"

    neg_df["pseudo_label"] = 0
    neg_df["pseudo_weight"] = cfg.pseudo_neg_weight
    neg_df["pseudo_source"] = "late_pretest_neg"

    pseudo_df = pd.concat([pos_df, neg_df], axis=0, ignore_index=True)
    if len(pseudo_df) > 0:
        pseudo_df = pseudo_df.sort_values("event_ts").reset_index(drop=True)

    stats = {
        "used": True,
        "late_pretest_rows": int(len(late_pretest_df)),
        "pseudo_pos": int(len(pos_df)),
        "pseudo_neg": int(len(neg_df)),
        "pos_thr": float(pos_thr),
        "neg_thr": float(neg_thr),
        "susp_pos_thr": float(susp_pos_thr),
        "susp_neg_thr": float(susp_neg_thr),
        "rg_pos_thr": float(rg_pos_thr),
        "pseudo_pos_weight": float(cfg.pseudo_pos_weight),
        "pseudo_neg_weight": float(cfg.pseudo_neg_weight),
    }
    logger.info(f"pseudo stats: {stats}")
    return pseudo_df, stats


def run_pipeline(cfg: CFG) -> None:
    ensure_dirs(cfg)
    logger = setup_logging(cfg.out_dir)
    logger.info("start pipeline")
    logger.info(json.dumps(asdict(cfg), ensure_ascii=False, default=json_default, indent=2))

    split_meta = load_split_meta(cfg.cache_dir)
    shap_union = load_union_shap_features(cfg, logger)
    feature_cols, cat_cols, num_cols, subset_info = choose_feature_subset(split_meta, shap_union, logger, cfg.out_dir)

    train_df, medians = load_split_to_pandas(
        cfg.cache_dir,
        "train",
        feature_cols=feature_cols,
        cat_cols=cat_cols,
        num_cols=num_cols,
        logger=logger,
        extra_cols=ANOMALY_COLS,
        medians=None,
    )

    save_json(cfg.out_dir / "run_info_init.json", {
        "cfg": asdict(cfg),
        "n_train": int(len(train_df)),
        "feature_subset": subset_info,
    })

    folds = [
        ("fold_mar", pd.Timestamp("2025-03-01"), pd.Timestamp("2025-04-01")),
        ("fold_apr", pd.Timestamp("2025-04-01"), pd.Timestamp("2025-05-01")),
        ("fold_may", pd.Timestamp("2025-05-01"), None),
    ]

    n = len(train_df)
    oof_main = np.full(n, np.nan, dtype=np.float64)
    oof_recent = np.full(n, np.nan, dtype=np.float64)
    oof_susp = np.full(n, np.nan, dtype=np.float64)
    oof_rg = np.full(n, np.nan, dtype=np.float64)
    oof_device = np.full(n, np.nan, dtype=np.float64) if cfg.use_device_expert else None

    recent_border = pd.Timestamp(cfg.recent_border)
    y_main_all = train_df["target_bin"].astype(np.int8).values
    raw_target_all = train_df["train_target_raw"].values

    for fold_name, val_start, val_end in folds:
        if val_end is None:
            val_mask = train_df["event_ts"] >= val_start
        else:
            val_mask = (train_df["event_ts"] >= val_start) & (train_df["event_ts"] < val_end)
        tr_mask = train_df["event_ts"] < val_start

        idx_tr = np.where(tr_mask.values)[0]
        idx_val = np.where(val_mask.values)[0]
        if len(idx_val) == 0 or len(idx_tr) == 0:
            continue

        logger.info(f"OOF {fold_name}: train={len(idx_tr):,} val={len(idx_val):,}")

        pred, _ = fit_task_single_fold(
            "MAIN",
            train_df.iloc[idx_tr][feature_cols], raw_target_all[idx_tr], y_main_all[idx_tr],
            train_df.iloc[idx_val][feature_cols], raw_target_all[idx_val], y_main_all[idx_val],
            cat_cols, cfg, logger, cfg.oof_ensemble_size,
        )
        oof_main[idx_val] = pred

        recent_tr_mask = tr_mask & ((train_df["event_ts"] >= recent_border) | (train_df["train_target_raw"] != -1))
        pred, _ = fit_task_single_fold(
            "RECENT",
            train_df.loc[recent_tr_mask, feature_cols], train_df.loc[recent_tr_mask, "train_target_raw"].values, train_df.loc[recent_tr_mask, "target_bin"].astype(np.int8).values,
            train_df.iloc[idx_val][feature_cols], raw_target_all[idx_val], y_main_all[idx_val],
            cat_cols, cfg, logger, cfg.oof_ensemble_size,
        )
        oof_recent[idx_val] = pred

        pred, _ = fit_task_single_fold(
            "SUSP",
            train_df.iloc[idx_tr][feature_cols], raw_target_all[idx_tr], y_main_all[idx_tr],
            train_df.iloc[idx_val][feature_cols], raw_target_all[idx_val], y_main_all[idx_val],
            cat_cols, cfg, logger, cfg.oof_ensemble_size,
        )
        oof_susp[idx_val] = pred

        tr_rg_mask = tr_mask & (train_df["train_target_raw"] != -1)
        val_rg_mask = val_mask & (train_df["train_target_raw"] != -1)
        if val_rg_mask.sum() > 0 and tr_rg_mask.sum() > 0:
            pred_rg_fold, _ = fit_task_single_fold(
                "RG",
                train_df.loc[tr_rg_mask, feature_cols], train_df.loc[tr_rg_mask, "train_target_raw"].values, train_df.loc[tr_rg_mask, "target_bin"].astype(np.int8).values,
                train_df.loc[val_rg_mask, feature_cols], train_df.loc[val_rg_mask, "train_target_raw"].values, train_df.loc[val_rg_mask, "target_bin"].astype(np.int8).values,
                cat_cols, cfg, logger, cfg.oof_ensemble_size,
            )
            oof_rg[np.where(val_rg_mask.values)[0]] = pred_rg_fold

        if cfg.use_device_expert and oof_device is not None:
            pred_dev, _ = fit_task_single_fold(
                "DEVICE",
                train_df.iloc[idx_tr][feature_cols], raw_target_all[idx_tr], y_main_all[idx_tr],
                train_df.iloc[idx_val][feature_cols], raw_target_all[idx_val], y_main_all[idx_val],
                cat_cols, cfg, logger, cfg.oof_ensemble_size,
            )
            oof_device[idx_val] = pred_dev

        gc.collect()

    valid_oof_mask = ~np.isnan(oof_main) & ~np.isnan(oof_recent) & ~np.isnan(oof_susp) & ~np.isnan(oof_rg)
    if cfg.use_device_expert and oof_device is not None:
        valid_oof_mask &= ~np.isnan(oof_device)

    y_oof = train_df.loc[valid_oof_mask, "target_bin"].astype(np.int8).values
    raw_main_oof = oof_main[valid_oof_mask]
    raw_recent_oof = oof_recent[valid_oof_mask]
    raw_susp_oof = oof_susp[valid_oof_mask]
    raw_rg_oof = oof_rg[valid_oof_mask]
    raw_device_oof = oof_device[valid_oof_mask] if oof_device is not None else None

    manual_cfg, manual_ap = manual_blend_search(
        y_oof, raw_main_oof, raw_recent_oof, raw_susp_oof, raw_rg_oof, raw_device_oof
    )
    manual_pred = apply_manual_blend(manual_cfg, raw_main_oof, raw_recent_oof, raw_susp_oof, raw_rg_oof, raw_device_oof)
    logger.info(f"MANUAL_OOF PR-AUC = {safe_ap(y_oof, manual_pred):.6f} cfg={manual_cfg}")

    save_json(cfg.out_dir / "oof_blend_info.json", {
        "manual_cfg": manual_cfg,
        "manual_ap": manual_ap,
        "n_oof_rows": int(valid_oof_mask.sum()),
    })

    pseudo_df = pd.DataFrame()
    pseudo_stats = {"used": False, "reason": "disabled"}
    if cfg.use_pretest_pseudo:
        late_cutoff = get_pretest_late_cutoff(cfg.cache_dir, cfg.pseudo_recent_days)
        logger.info(f"late pretest cutoff = {late_cutoff}")
        late_pretest_df, _ = load_split_to_pandas(
            cfg.cache_dir,
            "pretest",
            feature_cols=feature_cols,
            cat_cols=cat_cols,
            num_cols=num_cols,
            logger=logger,
            extra_cols=ANOMALY_COLS,
            filter_expr=pl.col("event_ts") >= pl.lit(late_cutoff.to_pydatetime()),
            medians=medians,
        )
        logger.info(f"pseudo-labeling on late PRETEST only: rows={len(late_pretest_df):,}")

        raw_main_pre = fit_full_task_predict("MAIN", train_df, feature_cols, cat_cols, cfg, logger, late_pretest_df, pseudo_df=None)
        raw_recent_pre = fit_full_task_predict("RECENT", train_df, feature_cols, cat_cols, cfg, logger, late_pretest_df, pseudo_df=None)
        raw_susp_pre = fit_full_task_predict("SUSP", train_df, feature_cols, cat_cols, cfg, logger, late_pretest_df, pseudo_df=None)
        raw_rg_pre = fit_full_task_predict("RG", train_df, feature_cols, cat_cols, cfg, logger, late_pretest_df, pseudo_df=None)
        raw_device_pre = fit_full_task_predict("DEVICE", train_df, feature_cols, cat_cols, cfg, logger, late_pretest_df, pseudo_df=None) if cfg.use_device_expert else None

        pseudo_df, pseudo_stats = select_pretest_pseudo(
            late_pretest_df,
            raw_main_pre, raw_recent_pre, raw_susp_pre, raw_rg_pre, raw_device_pre,
            manual_cfg, cfg, logger
        )
        pseudo_stats["late_cutoff"] = str(late_cutoff)
        del late_pretest_df, raw_main_pre, raw_recent_pre, raw_susp_pre, raw_rg_pre, raw_device_pre
        gc.collect()

    save_json(cfg.out_dir / "pseudo_stats.json", pseudo_stats)

    test_df, _ = load_split_to_pandas(
        cfg.cache_dir,
        "test",
        feature_cols=feature_cols,
        cat_cols=cat_cols,
        num_cols=num_cols,
        logger=logger,
        extra_cols=ANOMALY_COLS,
        medians=medians,
    )

    logger.info("final full training and test prediction")
    test_raw_main = fit_full_task_predict("MAIN", train_df, feature_cols, cat_cols, cfg, logger, test_df, pseudo_df=pseudo_df)
    test_raw_recent = fit_full_task_predict("RECENT", train_df, feature_cols, cat_cols, cfg, logger, test_df, pseudo_df=pseudo_df)
    test_raw_susp = fit_full_task_predict("SUSP", train_df, feature_cols, cat_cols, cfg, logger, test_df, pseudo_df=None)
    test_raw_rg = fit_full_task_predict("RG", train_df, feature_cols, cat_cols, cfg, logger, test_df, pseudo_df=None)
    test_raw_device = fit_full_task_predict("DEVICE", train_df, feature_cols, cat_cols, cfg, logger, test_df, pseudo_df=None) if cfg.use_device_expert else None

    test_pred = apply_manual_blend(
        manual_cfg,
        test_raw_main, test_raw_recent, test_raw_susp, test_raw_rg, test_raw_device
    )

    pred_df = pd.DataFrame({"event_id": test_df["event_id"].values, "predict": test_pred})
    sample_submit = pd.read_csv(cfg.sample_submit_path)
    submission = sample_submit[["event_id"]].merge(pred_df, on="event_id", how="left")
    missing = int(submission["predict"].isna().sum())
    if missing != 0:
        raise RuntimeError(f"Missing predictions for {missing} test rows")
    submission_path = cfg.out_dir / cfg.submission_name
    submission.to_csv(submission_path, index=False)
    logger.info(f"saved -> {submission_path}")

    run_info = {
        "cfg": asdict(cfg),
        "feature_subset": subset_info,
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "manual_cfg": manual_cfg,
        "manual_ap": float(manual_ap),
        "pseudo_stats": pseudo_stats,
        "submission": str(submission_path),
    }
    save_json(cfg.out_dir / "run_info.json", run_info)
    logger.info("done")


def main() -> None:
    cfg = parse_args()
    run_pipeline(cfg)


if __name__ == "__main__":
    main()
