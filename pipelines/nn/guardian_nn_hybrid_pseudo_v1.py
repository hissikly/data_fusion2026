#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Guardian / Data Fusion Contest 2026
Hybrid neural sequence pipeline with:
- richer event features than the original NN baseline
- causal customer-profile / novelty / transition features
- category priors from visible train history only
- teacher distillation from a strong tabular model
- pretest pseudolabeling
- main + recent neural models and validation-time blending

This script is intentionally written as a single-file training pipeline so it is easy
to edit on Kaggle / Jupyter / local machines.

Expected input format:
  directory with parquet shards produced by prepare_data_original_memsafe_v1.py
  (pretrain_part_1..3.parquet, train_part_1..3.parquet, pretest.parquet, test.parquet)

Optional teacher predictions format:
  parquet/csv with columns: event_id, predict

Notes:
- This is a stronger, more practical NN baseline, not a guaranteed leaderboard topper.
- The code is designed to be causally correct for train/validation.
- For pseudolabeling, teacher scores are used on pretest only.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import logging
import math
import os
import random
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from dateutil.relativedelta import relativedelta
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader, Dataset


# ============================================================
# Constants
# ============================================================

PRETRAIN_DATASET_ID = 0
TRAIN_DATASET_ID = 1
PRETEST_DATASET_ID = 2
TEST_DATASET_ID = 3

TRAIN_START = datetime(2024, 10, 1)
VALIDATION_START = datetime(2025, 1, 1)
TRAIN_END_EXCLUSIVE = datetime(2025, 6, 1)

TARGET_GREEN = 1  # in converted shards: unlabeled train rows
TARGET_YELLOW = 2
TARGET_RED = 3

DEFAULT_HISTORY_WINDOWS = "3,10,30,100,300"
DEFAULT_LAST_N = 192
DEFAULT_MAX_PRED_SEQ_LEN = 256
DEFAULT_MAX_EPOCHS = 10
DEFAULT_PATIENCE = 3
DEFAULT_LR = 8e-4
DEFAULT_WEIGHT_DECAY = 1e-4
DEFAULT_DROPOUT = 0.20
DEFAULT_HIDDEN_DIM = 192
DEFAULT_EVENT_DIM = 64
DEFAULT_BATCH_SIZE_CPU = 12
DEFAULT_BATCH_SIZE_GPU = 48
DEFAULT_GRAD_CLIP = 1.0
DEFAULT_SLIDING_TRAIN_MONTHS = 3
DEFAULT_DISTILL_WEIGHT = 0.20
DEFAULT_RANK_LOSS_WEIGHT = 0.05
DEFAULT_TRAIN_AP_EVERY_N_EPOCHS = 2
DEFAULT_PSEUDO_MAX_RED = 15000
DEFAULT_PSEUDO_MAX_YELLOW = 25000
DEFAULT_PSEUDO_MAX_GREEN = 100000

# simple base columns already present in converted shards
RAW_EVENT_COLS = [
    "customer_id",
    "event_id",
    "event_dttm",
    "dataset",
    "target",
    "event_desc",
    "event_type_nm",
    "channel_indicator_type",
    "channel_indicator_sub_type",
    "currency_iso_cd",
    "mcc_code",
    "pos_cd",
    "accept_language",
    "browser_language",
    "timezone",
    "session_id",
    "operating_system_type",
    "battery",
    "device_system_version",
    "device_system_version_parts",
    "screen_size_1",
    "screen_size_2",
    "developer_tools",
    "phone_voip_call_state",
    "web_rdp_connection",
    "compromised",
]

BASE_CAT_COLS = [
    "event_desc",
    "event_type_nm",
    "channel_indicator_type",
    "channel_indicator_sub_type",
    "currency_iso_cd",
    "mcc_code",
    "pos_cd",
    "timezone_bucket",
    "operating_system_type",
    "browser_language_code",
    "accept_lang_primary_code",
    "developer_tools",
    "phone_voip_call_state",
    "web_rdp_connection",
    "compromised",
    "device_fp_proxy",
    "pair_event_desc_mcc",
    "pair_type_subtype",
]

BASE_NUM_COLS = [
    "amount_log",
    "amount_missing",
    "battery_value",
    "battery_missing",
    "battery_low",
    "device_version_norm",
    "device_parts_norm",
    "screen1_norm",
    "screen2_norm",
    "screen_area_log",
    "screen_aspect",
    "session_present",
    "delta_time_log",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "is_weekend",
    "accept_lang_missing",
    "browser_language_missing",
    "telemetry_available_any",
    "customer_seen_count_log",
    "customer_event_rate_1d_log",
    "customer_prev_red_count_log",
    "customer_prev_yellow_count_log",
    "customer_prev_susp_count_log",
    "customer_since_last_red_log",
    "customer_since_last_yellow_log",
    "customer_since_last_susp_log",
    "same_desc_seen_before",
    "same_mcc_seen_before",
    "same_device_seen_before",
    "same_desc_count_log",
    "same_mcc_count_log",
    "same_device_count_log",
    "same_desc_since_last_log",
    "same_mcc_since_last_log",
    "same_device_since_last_log",
    "is_new_desc",
    "is_new_mcc",
    "is_new_timezone",
    "is_new_device",
    "transition_desc_changed",
    "transition_mcc_changed",
    "transition_device_changed",
    "transition_time_same_session",
    "amount_over_customer_mean",
    "amount_over_customer_median_proxy",
    "amount_z_proxy",
    "prior_red_event_desc",
    "prior_red_event_type",
    "prior_red_mcc",
    "prior_red_channel_subtype",
    "prior_susp_event_desc",
    "prior_susp_mcc",
    "prior_red_pair_desc_mcc",
    "prior_red_pair_type_subtype",
    "teacher_score",
]

STABLE_CAT_COLS = [
    "event_desc",
    "event_type_nm",
    "channel_indicator_type",
    "channel_indicator_sub_type",
    "currency_iso_cd",
    "mcc_code",
    "pos_cd",
    "timezone_bucket",
    "pair_event_desc_mcc",
    "pair_type_subtype",
]

TELEMETRY_CAT_COLS = [
    "operating_system_type",
    "browser_language_code",
    "accept_lang_primary_code",
    "developer_tools",
    "phone_voip_call_state",
    "web_rdp_connection",
    "compromised",
    "device_fp_proxy",
]

STABLE_NUM_COLS = [
    "amount_log",
    "amount_missing",
    "delta_time_log",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "is_weekend",
    "customer_seen_count_log",
    "customer_event_rate_1d_log",
    "customer_prev_red_count_log",
    "customer_prev_yellow_count_log",
    "customer_prev_susp_count_log",
    "customer_since_last_red_log",
    "customer_since_last_yellow_log",
    "customer_since_last_susp_log",
    "same_desc_seen_before",
    "same_mcc_seen_before",
    "same_desc_count_log",
    "same_mcc_count_log",
    "same_desc_since_last_log",
    "same_mcc_since_last_log",
    "is_new_desc",
    "is_new_mcc",
    "is_new_timezone",
    "transition_desc_changed",
    "transition_mcc_changed",
    "amount_over_customer_mean",
    "amount_over_customer_median_proxy",
    "amount_z_proxy",
    "prior_red_event_desc",
    "prior_red_event_type",
    "prior_red_mcc",
    "prior_red_channel_subtype",
    "prior_susp_event_desc",
    "prior_susp_mcc",
    "prior_red_pair_desc_mcc",
    "prior_red_pair_type_subtype",
    "teacher_score",
]

TELEMETRY_NUM_COLS = [
    "battery_value",
    "battery_missing",
    "battery_low",
    "device_version_norm",
    "device_parts_norm",
    "screen1_norm",
    "screen2_norm",
    "screen_area_log",
    "screen_aspect",
    "session_present",
    "telemetry_available_any",
    "same_device_seen_before",
    "same_device_count_log",
    "same_device_since_last_log",
    "is_new_device",
    "transition_device_changed",
    "transition_time_same_session",
]


# ============================================================
# Dataclasses
# ============================================================

@dataclass
class ModelConfig:
    history_windows: List[int]
    hidden_dim: int
    event_dim: int
    dropout: float
    stable_cat_cols: List[str]
    telemetry_cat_cols: List[str]
    stable_num_cols: List[str]
    telemetry_num_cols: List[str]
    all_num_cols: List[str]
    distill_weight: float
    rank_loss_weight: float
    multitask_inference_blend: float
    teacher_input_enabled: bool
    use_max_pool: bool = True
    use_last_pool: bool = True


@dataclass
class SequenceStore:
    event_id: np.ndarray
    customer_id: np.ndarray
    event_dttm: np.ndarray
    dataset_id: np.ndarray
    target_raw: np.ndarray
    session_id_value: np.ndarray
    telemetry_hist_available: np.ndarray
    teacher_score: np.ndarray
    active_cat_cols: List[str]
    active_num_cols: List[str]
    raw_cat_arrays: Dict[str, np.ndarray]
    num_matrix: np.ndarray


@dataclass
class EncodedSequenceStore:
    event_id: np.ndarray
    customer_id: np.ndarray
    event_dttm: np.ndarray
    dataset_id: np.ndarray
    target_raw: np.ndarray
    session_id_value: np.ndarray
    telemetry_hist_available: np.ndarray
    teacher_score: np.ndarray
    active_cat_cols: List[str]
    active_num_cols: List[str]
    cat_matrix: np.ndarray
    num_matrix: np.ndarray


# ============================================================
# Utils
# ============================================================

def parse_int_list(x: str) -> List[int]:
    vals = sorted({int(v.strip()) for v in x.split(",") if v.strip()})
    if not vals or min(vals) <= 0:
        raise ValueError("history windows must be positive ints")
    return vals


def dt64(x: datetime) -> np.datetime64:
    return np.datetime64(x)


def safe_average_precision(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if len(y_true) == 0 or int(np.sum(y_true)) == 0:
        return float("nan")
    return float(average_precision_score(y_true, y_score))


def mean_ignore_none(xs: Sequence[Optional[float]]) -> Optional[float]:
    vals = [float(x) for x in xs if x is not None and not np.isnan(x)]
    return None if not vals else float(np.mean(vals))


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    try:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        pass


def embedding_dim(cardinality_with_padding: int) -> int:
    return int(min(64, max(4, round(1.6 * (cardinality_with_padding ** 0.35)))))


def json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, datetime):
        return obj.isoformat()
    if isinstance(obj, np.datetime64):
        return str(obj)
    return str(obj)


def save_json(path: Path, payload: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, default=json_default)


def resolve_output_dir(pattern: str) -> Path:
    now = datetime.now()
    resolved = pattern.format(date=now.strftime("%Y-%m-%d"), time=now.strftime("%H-%M-%S"))
    p = Path(resolved)
    p.mkdir(parents=True, exist_ok=True)
    return p


def setup_logging(output_dir: Path) -> logging.Logger:
    logger = logging.getLogger("guardian_nn_hybrid_pseudo_v1")
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(output_dir / "debug.log", mode="w", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setLevel(logging.INFO)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def hash_series_u64(x: pl.Expr) -> pl.Expr:
    return x.hash().cast(pl.UInt64)


def hash_bucket_mod(x: pl.Expr, mod: int) -> pl.Expr:
    return (x.hash().cast(pl.UInt64) % mod).cast(pl.UInt32)


def encode_with_unk(values: np.ndarray, fit_values: np.ndarray) -> Tuple[np.ndarray, int, int, float, np.ndarray]:
    codes = np.ones(len(values), dtype=np.int64)
    uniq = np.unique(fit_values)
    if len(uniq) == 0:
        return codes, 2, 1, 1.0, uniq
    pos = np.searchsorted(uniq, values)
    valid = pos < len(uniq)
    known = np.zeros(len(values), dtype=np.bool_)
    if np.any(valid):
        valid_idx = np.flatnonzero(valid)
        known_valid = uniq[pos[valid]] == values[valid]
        known[valid_idx] = known_valid
    codes[known] = pos[known].astype(np.int64) + 2
    total_card = int(len(uniq) + 2)
    real_card = int(len(uniq) + 1)
    unk_rate = float(np.mean(codes == 1))
    return codes, total_card, real_card, unk_rate, uniq


def encode_with_existing_vocab(values: np.ndarray, vocab_values: np.ndarray) -> Tuple[np.ndarray, int, int, float]:
    codes = np.ones(len(values), dtype=np.int64)
    uniq = np.asarray(vocab_values)
    if len(uniq) == 0:
        return codes, 2, 1, 1.0
    pos = np.searchsorted(uniq, values)
    valid = pos < len(uniq)
    known = np.zeros(len(values), dtype=np.bool_)
    if np.any(valid):
        valid_idx = np.flatnonzero(valid)
        known_valid = uniq[pos[valid]] == values[valid]
        known[valid_idx] = known_valid
    codes[known] = pos[known].astype(np.int64) + 2
    total_card = int(len(uniq) + 2)
    real_card = int(len(uniq) + 1)
    unk_rate = float(np.mean(codes == 1))
    return codes, total_card, real_card, unk_rate


def build_cat_mode_info(cat_cols: List[str], cat_real_cardinalities: Dict[str, int], one_hot_max_cardinality: int) -> Dict[str, str]:
    modes = {}
    for c in cat_cols:
        real_card = cat_real_cardinalities[c]
        modes[c] = "one_hot" if one_hot_max_cardinality > 0 and real_card <= one_hot_max_cardinality else "embedding"
    return modes


def map_positions(sorted_index: np.ndarray, query_index: np.ndarray) -> np.ndarray:
    pos = np.searchsorted(sorted_index, query_index)
    if np.any(pos >= len(sorted_index)) or np.any(sorted_index[pos] != query_index):
        raise ValueError("Index mapping failed")
    return pos


def save_event_prediction_files(event_id: np.ndarray, predict: np.ndarray, parquet_path: Path, csv_path: Optional[Path] = None) -> None:
    df = pl.DataFrame({"event_id": event_id, "predict": predict})
    df.write_parquet(parquet_path)
    if csv_path is not None:
        df.write_csv(csv_path)


def make_monthly_folds(cv_mode: str, sliding_train_months: int) -> List[dict]:
    folds = []
    valid_start = VALIDATION_START
    fold_idx = 0
    while valid_start < TRAIN_END_EXCLUSIVE:
        valid_end = valid_start + relativedelta(months=1)
        valid_end = min(valid_end, TRAIN_END_EXCLUSIVE)
        train_end_exclusive = valid_start
        if cv_mode == "expanding":
            train_start = TRAIN_START
        else:
            train_start = max(TRAIN_START, train_end_exclusive - relativedelta(months=sliding_train_months))
        if train_end_exclusive > train_start:
            folds.append({
                "fold_idx": fold_idx,
                "train_start": train_start,
                "train_end_exclusive": train_end_exclusive,
                "valid_start": valid_start,
                "valid_end_exclusive": valid_end,
            })
            fold_idx += 1
        valid_start = valid_end
    return folds


# ============================================================
# Args
# ============================================================

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Hybrid richer-feature neural sequence pipeline with pseudolabeling")
    p.add_argument("--input-path", required=True, help="directory with converted parquet shards")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--cv-mode", choices=["expanding", "sliding"], default="sliding")
    p.add_argument("--train-final-model", action="store_true")
    p.add_argument("--random-state", type=int, default=42)
    p.add_argument("--threads", type=int, default=max(1, os.cpu_count() or 1))
    p.add_argument("--gpu", action="store_true")

    p.add_argument("--history-windows", type=str, default=DEFAULT_HISTORY_WINDOWS)
    p.add_argument("--last-n", type=int, default=DEFAULT_LAST_N)
    p.add_argument("--max-pred-seq-len", type=int, default=DEFAULT_MAX_PRED_SEQ_LEN)
    p.add_argument("--max-epochs", type=int, default=DEFAULT_MAX_EPOCHS)
    p.add_argument("--patience", type=int, default=DEFAULT_PATIENCE)
    p.add_argument("--lr", type=float, default=DEFAULT_LR)
    p.add_argument("--weight-decay", type=float, default=DEFAULT_WEIGHT_DECAY)
    p.add_argument("--dropout", type=float, default=DEFAULT_DROPOUT)
    p.add_argument("--hidden-dim", type=int, default=DEFAULT_HIDDEN_DIM)
    p.add_argument("--event-dim", type=int, default=DEFAULT_EVENT_DIM)
    p.add_argument("--batch-size-cpu", type=int, default=DEFAULT_BATCH_SIZE_CPU)
    p.add_argument("--batch-size-gpu", type=int, default=DEFAULT_BATCH_SIZE_GPU)
    p.add_argument("--grad-clip", type=float, default=DEFAULT_GRAD_CLIP)
    p.add_argument("--sliding-train-months", type=int, default=DEFAULT_SLIDING_TRAIN_MONTHS)
    p.add_argument("--train-ap-every-n-epochs", type=int, default=DEFAULT_TRAIN_AP_EVERY_N_EPOCHS)

    p.add_argument("--use-teacher-distill", action="store_true")
    p.add_argument("--teacher-preds", type=str, default=None, help="parquet/csv with event_id,predict for train+pretest/test if available")
    p.add_argument("--teacher-distill-weight", type=float, default=DEFAULT_DISTILL_WEIGHT)
    p.add_argument("--rank-loss-weight", type=float, default=DEFAULT_RANK_LOSS_WEIGHT)
    p.add_argument("--multitask-inference-blend", type=float, default=0.40)

    p.add_argument("--use-pseudolabeling", action="store_true")
    p.add_argument("--pseudo-max-red", type=int, default=DEFAULT_PSEUDO_MAX_RED)
    p.add_argument("--pseudo-max-yellow", type=int, default=DEFAULT_PSEUDO_MAX_YELLOW)
    p.add_argument("--pseudo-max-green", type=int, default=DEFAULT_PSEUDO_MAX_GREEN)
    p.add_argument("--pseudo-red-min", type=float, default=0.995)
    p.add_argument("--pseudo-yellow-max", type=float, default=0.10)
    p.add_argument("--pseudo-green-max", type=float, default=0.005)
    p.add_argument("--pseudo-weight-red", type=float, default=0.80)
    p.add_argument("--pseudo-weight-yellow", type=float, default=0.60)
    p.add_argument("--pseudo-weight-green", type=float, default=0.35)

    p.add_argument("--use-recent-model", action="store_true")
    p.add_argument("--recent-border", type=str, default="2025-02-01 00:00:00")
    p.add_argument("--recent-blend-weight", type=float, default=0.25)
    p.add_argument("--teacher-blend-weight", type=float, default=0.15)

    p.add_argument("--one-hot-max-cardinality", type=int, default=0)
    p.add_argument("--target1-sample-frac", type=float, default=1.0)
    p.add_argument("--num-matrix-dtype", choices=["float16", "float32"], default="float16")

    args = p.parse_args()
    args.history_windows = parse_int_list(args.history_windows)
    if args.last_n < max(args.history_windows):
        raise ValueError("--last-n must be >= max(history_windows)")
    return args


# ============================================================
# Teacher loading and pseudolabel selection
# ============================================================

def load_teacher_scores(path: Optional[str], logger: logging.Logger) -> pd.DataFrame:
    if path is None:
        logger.info("No teacher predictions provided.")
        return pd.DataFrame(columns=["event_id", "predict"])
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"teacher predictions not found: {p}")
    if p.suffix.lower() == ".csv":
        df = pd.read_csv(p)
    else:
        df = pd.read_parquet(p)
    if "event_id" not in df.columns or "predict" not in df.columns:
        raise ValueError("teacher predictions must contain event_id and predict")
    out = df[["event_id", "predict"]].copy()
    out["event_id"] = out["event_id"].astype(np.int64)
    out["predict"] = out["predict"].astype(np.float32)
    logger.info("Loaded teacher predictions: %s rows", len(out))
    return out.drop_duplicates("event_id", keep="last")


def select_pseudolabels_pretest(
    event_id: np.ndarray,
    dataset_id: np.ndarray,
    teacher_score: np.ndarray,
    args: argparse.Namespace,
    logger: logging.Logger,
) -> pd.DataFrame:
    if teacher_score is None or len(teacher_score) == 0:
        return pd.DataFrame(columns=["event_id", "pseudo_target_raw", "sample_weight_mult"])

    mask = dataset_id == PRETEST_DATASET_ID
    if not np.any(mask):
        return pd.DataFrame(columns=["event_id", "pseudo_target_raw", "sample_weight_mult"])

    df = pd.DataFrame({
        "event_id": event_id[mask].astype(np.int64),
        "teacher_score": teacher_score[mask].astype(np.float32),
    })
    df["teacher_prob"] = 1.0 / (1.0 + np.exp(-df["teacher_score"].clip(-30, 30)))

    red = df.loc[df["teacher_prob"] >= args.pseudo_red_min].sort_values("teacher_prob", ascending=False).head(args.pseudo_max_red).copy()
    red["pseudo_target_raw"] = TARGET_RED
    red["sample_weight_mult"] = args.pseudo_weight_red * (0.5 + 0.5 * ((red["teacher_prob"] - args.pseudo_red_min) / max(1e-6, 1.0 - args.pseudo_red_min)).clip(0, 1))

    taken = set(red["event_id"].tolist())
    yellow = df.loc[(df["teacher_prob"] <= args.pseudo_yellow_max) & (~df["event_id"].isin(taken))].sort_values("teacher_prob", ascending=True).head(args.pseudo_max_yellow).copy()
    yellow["pseudo_target_raw"] = TARGET_YELLOW
    yellow["sample_weight_mult"] = args.pseudo_weight_yellow * (0.5 + 0.5 * ((args.pseudo_yellow_max - yellow["teacher_prob"]) / max(1e-6, args.pseudo_yellow_max)).clip(0, 1))

    taken.update(yellow["event_id"].tolist())
    green = df.loc[(df["teacher_prob"] <= args.pseudo_green_max) & (~df["event_id"].isin(taken))].sort_values("teacher_prob", ascending=True).head(args.pseudo_max_green).copy()
    green["pseudo_target_raw"] = TARGET_GREEN
    green["sample_weight_mult"] = args.pseudo_weight_green * (0.5 + 0.5 * ((args.pseudo_green_max - green["teacher_prob"]) / max(1e-6, args.pseudo_green_max)).clip(0, 1))

    out = pd.concat([red, yellow, green], ignore_index=True)
    out["sample_weight_mult"] = out["sample_weight_mult"].clip(lower=0.05).astype(np.float32)
    logger.info(
        "Pseudo-labels selected on pretest: total=%d red=%d yellow=%d green=%d",
        len(out), int((out["pseudo_target_raw"] == TARGET_RED).sum()), int((out["pseudo_target_raw"] == TARGET_YELLOW).sum()), int((out["pseudo_target_raw"] == TARGET_GREEN).sum())
    )
    return out[["event_id", "pseudo_target_raw", "sample_weight_mult"]]


# ============================================================
# Feature engineering
# ============================================================

def build_stage_lazyframe(input_path: str, raw_cols: List[str], dataset_filter: List[int]) -> pl.LazyFrame:
    p = Path(input_path)
    scan_target = str(p / "*.parquet") if p.is_dir() else str(p)
    base = pl.scan_parquet(scan_target).select(raw_cols)
    return base.filter(pl.col("dataset").is_in(dataset_filter)).sort(["customer_id", "event_dttm", "dataset"])


def build_static_features_lf(base: pl.LazyFrame, teacher_df: pd.DataFrame) -> pl.LazyFrame:
    teacher_lf = pl.from_pandas(teacher_df) if len(teacher_df) > 0 else pl.DataFrame({"event_id": [], "predict": []}, schema={"event_id": pl.Int64, "predict": pl.Float32})
    teacher_lf = teacher_lf.lazy()

    accept_lang = pl.col("accept_language").cast(pl.Utf8).fill_null("")
    accept_primary = (
        accept_lang.str.to_lowercase()
        .str.split(",").list.get(0).fill_null("")
        .str.split(";").list.get(0).fill_null("")
        .str.split("-").list.get(0).fill_null("")
    )

    browser_lang_raw = pl.col("browser_language").cast(pl.UInt32).fill_null(0)
    # original prepare code collapses browser_language to 0/1/2; keep as code but separate missing flag
    browser_language_code = browser_lang_raw.cast(pl.UInt32).alias("browser_language_code")

    timezone_bucket = (pl.col("timezone").fill_null(0).cast(pl.UInt32) // 60).cast(pl.UInt32).alias("timezone_bucket")
    device_fp_proxy = hash_bucket_mod(
        pl.concat_str([
            pl.col("operating_system_type").cast(pl.Utf8),
            pl.lit("|"),
            pl.col("device_system_version").cast(pl.Utf8),
            pl.lit("|"),
            pl.col("screen_size_1").cast(pl.Utf8),
            pl.lit("x"),
            pl.col("screen_size_2").cast(pl.Utf8),
            pl.lit("|"),
            pl.col("developer_tools").cast(pl.Utf8),
            pl.lit("|"),
            pl.col("phone_voip_call_state").cast(pl.Utf8),
            pl.lit("|"),
            pl.col("web_rdp_connection").cast(pl.Utf8),
            pl.lit("|"),
            pl.col("compromised").cast(pl.Utf8),
            pl.lit("|"),
            timezone_bucket.cast(pl.Utf8),
        ]),
        2_000_003,
    ).alias("device_fp_proxy")

    pair_event_desc_mcc = ((pl.col("event_desc").cast(pl.UInt32) * pl.lit(257, dtype=pl.UInt32)) + pl.col("mcc_code").cast(pl.UInt32)).alias("pair_event_desc_mcc")
    pair_type_subtype = ((pl.col("event_type_nm").cast(pl.UInt32) * pl.lit(257, dtype=pl.UInt32)) + pl.col("channel_indicator_sub_type").cast(pl.UInt32)).alias("pair_type_subtype")

    dt_ns = pl.col("event_dttm").dt.cast_time_unit("ns").cast(pl.Int64)
    delta_sec = dt_ns.diff().over("customer_id") / 1_000_000_000.0
    hour = pl.col("event_dttm").dt.hour().cast(pl.Float32)
    dow = (pl.col("event_dttm").dt.weekday().cast(pl.Float32) - 1.0)

    amount = pl.when(pl.col("operaton_amt").is_null() | (pl.col("operaton_amt") < 0)).then(0.0).otherwise(pl.col("operaton_amt"))
    battery = pl.col("battery").cast(pl.Float32).fill_null(float("nan"))
    battery_available = battery.is_finite() & (battery >= 0)

    lf = (
        base
        .join(teacher_lf, on="event_id", how="left")
        .with_columns([
            accept_primary.alias("__accept_lang_primary_raw"),
            hash_bucket_mod(accept_primary, 65_537).alias("accept_lang_primary_code"),
            browser_language_code,
            timezone_bucket,
            device_fp_proxy,
            pair_event_desc_mcc,
            pair_type_subtype,

            amount.log1p().cast(pl.Float32).alias("amount_log"),
            pl.col("operaton_amt").is_null().cast(pl.Float32).alias("amount_missing"),
            pl.when(battery_available).then((battery.clip(0, 100) / 100.0)).otherwise(0.0).cast(pl.Float32).alias("battery_value"),
            (~battery_available).cast(pl.Float32).alias("battery_missing"),
            pl.when(battery_available & (battery <= 0.15)).then(1.0).otherwise(0.0).cast(pl.Float32).alias("battery_low"),
            (pl.col("device_system_version").fill_null(0).cast(pl.Float32) / 100000.0).alias("device_version_norm"),
            (pl.col("device_system_version_parts").fill_null(0).cast(pl.Float32) / 4.0).alias("device_parts_norm"),
            (pl.col("screen_size_1").fill_null(0).cast(pl.Float32) / 4000.0).alias("screen1_norm"),
            (pl.col("screen_size_2").fill_null(0).cast(pl.Float32) / 4000.0).alias("screen2_norm"),
            (((pl.col("screen_size_1").fill_null(0).cast(pl.Float32) * pl.col("screen_size_2").fill_null(0).cast(pl.Float32)).clip(lower_bound=0.0) + 1.0).log()).cast(pl.Float32).alias("screen_area_log"),
            (pl.col("screen_size_1").fill_null(0).cast(pl.Float32) / (pl.col("screen_size_2").fill_null(1).cast(pl.Float32))).clip(lower_bound=0.0, upper_bound=5.0).alias("screen_aspect"),
            pl.col("session_id").fill_null(0).cast(pl.Int64).gt(0).cast(pl.Float32).alias("session_present"),
            pl.when(delta_sec.is_null() | (delta_sec < 0))
              .then(30.0 * 24 * 3600)
              .otherwise(delta_sec.clip(lower_bound=0.0, upper_bound=365.0 * 24 * 3600))
              .log1p().cast(pl.Float32).alias("delta_time_log"),
            (hour * (2.0 * math.pi / 24.0)).sin().cast(pl.Float32).alias("hour_sin"),
            (hour * (2.0 * math.pi / 24.0)).cos().cast(pl.Float32).alias("hour_cos"),
            (dow * (2.0 * math.pi / 7.0)).sin().cast(pl.Float32).alias("dow_sin"),
            (dow * (2.0 * math.pi / 7.0)).cos().cast(pl.Float32).alias("dow_cos"),
            (dow >= 5.0).cast(pl.Float32).alias("is_weekend"),
            (accept_lang == "").cast(pl.Float32).alias("accept_lang_missing"),
            (browser_lang_raw == 0).cast(pl.Float32).alias("browser_language_missing"),
            (
                pl.col("session_id").fill_null(0).cast(pl.Int64).gt(0)
                | pl.col("browser_language").fill_null(0).cast(pl.UInt32).gt(0)
                | pl.col("operating_system_type").fill_null(0).cast(pl.UInt32).gt(0)
                | pl.col("developer_tools").fill_null(0).cast(pl.UInt32).gt(0)
                | pl.col("phone_voip_call_state").fill_null(0).cast(pl.UInt32).gt(0)
                | pl.col("web_rdp_connection").fill_null(0).cast(pl.UInt32).gt(0)
                | pl.col("compromised").fill_null(0).cast(pl.UInt32).gt(0)
                | battery_available
                | pl.col("device_system_version").fill_null(0).cast(pl.UInt32).gt(0)
                | pl.col("screen_size_1").fill_null(0).cast(pl.UInt32).gt(0)
                | pl.col("screen_size_2").fill_null(0).cast(pl.UInt32).gt(0)
                | (accept_lang != "")
            ).cast(pl.Float32).alias("telemetry_available_any"),
            pl.col("predict").fill_null(0.0).cast(pl.Float32).alias("teacher_score"),
        ])
    )
    return lf


def build_running_count_time_features(df: pd.DataFrame, logger: logging.Logger) -> pd.DataFrame:
    logger.info("Building causal customer/profile/novelty features in pandas ...")
    df = df.sort_values(["customer_id", "event_dttm", "dataset", "event_id"]).reset_index(drop=True)

    n = len(df)
    # outputs
    cust_seen = np.zeros(n, dtype=np.float32)
    cust_rate_1d = np.zeros(n, dtype=np.float32)
    prev_red = np.zeros(n, dtype=np.float32)
    prev_yellow = np.zeros(n, dtype=np.float32)
    prev_susp = np.zeros(n, dtype=np.float32)
    since_red = np.zeros(n, dtype=np.float32)
    since_yellow = np.zeros(n, dtype=np.float32)
    since_susp = np.zeros(n, dtype=np.float32)

    same_desc_seen_before = np.zeros(n, dtype=np.float32)
    same_mcc_seen_before = np.zeros(n, dtype=np.float32)
    same_device_seen_before = np.zeros(n, dtype=np.float32)
    same_desc_count_log = np.zeros(n, dtype=np.float32)
    same_mcc_count_log = np.zeros(n, dtype=np.float32)
    same_device_count_log = np.zeros(n, dtype=np.float32)
    same_desc_since_last_log = np.zeros(n, dtype=np.float32)
    same_mcc_since_last_log = np.zeros(n, dtype=np.float32)
    same_device_since_last_log = np.zeros(n, dtype=np.float32)

    is_new_desc = np.zeros(n, dtype=np.float32)
    is_new_mcc = np.zeros(n, dtype=np.float32)
    is_new_timezone = np.zeros(n, dtype=np.float32)
    is_new_device = np.zeros(n, dtype=np.float32)

    tr_desc_changed = np.zeros(n, dtype=np.float32)
    tr_mcc_changed = np.zeros(n, dtype=np.float32)
    tr_device_changed = np.zeros(n, dtype=np.float32)
    tr_same_session = np.zeros(n, dtype=np.float32)

    amount_over_mean = np.zeros(n, dtype=np.float32)
    amount_over_med = np.zeros(n, dtype=np.float32)
    amount_z = np.zeros(n, dtype=np.float32)

    # per customer state
    last_event_ts: Dict[int, pd.Timestamp] = {}
    last_red_ts: Dict[int, pd.Timestamp] = {}
    last_yellow_ts: Dict[int, pd.Timestamp] = {}
    last_susp_ts: Dict[int, pd.Timestamp] = {}
    cnt_red: Dict[int, int] = {}
    cnt_yellow: Dict[int, int] = {}
    cnt_susp: Dict[int, int] = {}
    cnt_all: Dict[int, int] = {}

    last_desc_ts: Dict[Tuple[int, int], pd.Timestamp] = {}
    last_mcc_ts: Dict[Tuple[int, int], pd.Timestamp] = {}
    last_device_ts: Dict[Tuple[int, int], pd.Timestamp] = {}
    cnt_desc: Dict[Tuple[int, int], int] = {}
    cnt_mcc: Dict[Tuple[int, int], int] = {}
    cnt_device: Dict[Tuple[int, int], int] = {}
    seen_timezone: Dict[Tuple[int, int], bool] = {}

    last_desc_val: Dict[int, int] = {}
    last_mcc_val: Dict[int, int] = {}
    last_dev_val: Dict[int, int] = {}
    last_sess_val: Dict[int, int] = {}

    # amount running stats
    amt_count: Dict[int, int] = {}
    amt_sum: Dict[int, float] = {}
    amt_sumsq: Dict[int, float] = {}

    one_day_ns = 24 * 3600 * 1_000_000_000
    # simple deque substitute via last timestamps list per customer
    recent_ts_by_customer: Dict[int, List[int]] = {}

    ts_ns = df["event_dttm"].astype("datetime64[ns]").astype(np.int64).values
    target = df["target"].astype(np.int16).values
    customer = df["customer_id"].astype(np.int64).values
    event_desc = df["event_desc"].astype(np.int64).values
    mcc = df["mcc_code"].astype(np.int64).values
    device = df["device_fp_proxy"].astype(np.int64).values
    timezone = df["timezone_bucket"].astype(np.int64).values
    session = df["session_id_value"].astype(np.int64).values
    amount_log = df["amount_log"].astype(np.float32).values

    default_time = np.log1p(365.0 * 24.0 * 3600.0)

    for i in range(n):
        c = int(customer[i])
        tns = int(ts_ns[i])
        t = pd.Timestamp(tns)

        seen_n = cnt_all.get(c, 0)
        cust_seen[i] = np.log1p(seen_n)
        prev_red[i] = np.log1p(cnt_red.get(c, 0))
        prev_yellow[i] = np.log1p(cnt_yellow.get(c, 0))
        prev_susp[i] = np.log1p(cnt_susp.get(c, 0))

        if c in last_red_ts:
            since_red[i] = np.log1p(max(0.0, (t - last_red_ts[c]).total_seconds()))
        else:
            since_red[i] = default_time
        if c in last_yellow_ts:
            since_yellow[i] = np.log1p(max(0.0, (t - last_yellow_ts[c]).total_seconds()))
        else:
            since_yellow[i] = default_time
        if c in last_susp_ts:
            since_susp[i] = np.log1p(max(0.0, (t - last_susp_ts[c]).total_seconds()))
        else:
            since_susp[i] = default_time

        kd = (c, int(event_desc[i]))
        km = (c, int(mcc[i]))
        kv = (c, int(device[i]))
        ktz = (c, int(timezone[i]))

        desc_cnt = cnt_desc.get(kd, 0)
        mcc_cnt = cnt_mcc.get(km, 0)
        dev_cnt = cnt_device.get(kv, 0)

        same_desc_seen_before[i] = 1.0 if desc_cnt > 0 else 0.0
        same_mcc_seen_before[i] = 1.0 if mcc_cnt > 0 else 0.0
        same_device_seen_before[i] = 1.0 if dev_cnt > 0 else 0.0
        same_desc_count_log[i] = np.log1p(desc_cnt)
        same_mcc_count_log[i] = np.log1p(mcc_cnt)
        same_device_count_log[i] = np.log1p(dev_cnt)
        is_new_desc[i] = 1.0 if desc_cnt == 0 else 0.0
        is_new_mcc[i] = 1.0 if mcc_cnt == 0 else 0.0
        is_new_device[i] = 1.0 if dev_cnt == 0 else 0.0
        is_new_timezone[i] = 0.0 if ktz in seen_timezone else 1.0

        if kd in last_desc_ts:
            same_desc_since_last_log[i] = np.log1p(max(0.0, (t - last_desc_ts[kd]).total_seconds()))
        else:
            same_desc_since_last_log[i] = default_time
        if km in last_mcc_ts:
            same_mcc_since_last_log[i] = np.log1p(max(0.0, (t - last_mcc_ts[km]).total_seconds()))
        else:
            same_mcc_since_last_log[i] = default_time
        if kv in last_device_ts:
            same_device_since_last_log[i] = np.log1p(max(0.0, (t - last_device_ts[kv]).total_seconds()))
        else:
            same_device_since_last_log[i] = default_time

        tr_desc_changed[i] = 1.0 if (c in last_desc_val and last_desc_val[c] != int(event_desc[i])) else 0.0
        tr_mcc_changed[i] = 1.0 if (c in last_mcc_val and last_mcc_val[c] != int(mcc[i])) else 0.0
        tr_device_changed[i] = 1.0 if (c in last_dev_val and last_dev_val[c] != int(device[i])) else 0.0
        tr_same_session[i] = 1.0 if (session[i] > 0 and c in last_sess_val and last_sess_val[c] == int(session[i])) else 0.0

        acnt = amt_count.get(c, 0)
        if acnt > 0:
            mu = amt_sum[c] / acnt
            var = max(0.0, amt_sumsq[c] / acnt - mu * mu)
            sd = math.sqrt(var + 1e-6)
            amount_over_mean[i] = float(amount_log[i] - mu)
            amount_over_med[i] = float(amount_log[i] - mu)  # cheap median proxy
            amount_z[i] = float((amount_log[i] - mu) / sd)
        else:
            amount_over_mean[i] = 0.0
            amount_over_med[i] = 0.0
            amount_z[i] = 0.0

        lst = recent_ts_by_customer.setdefault(c, [])
        cutoff = tns - one_day_ns
        # keep only last 24h timestamps
        j = 0
        while j < len(lst) and lst[j] < cutoff:
            j += 1
        if j > 0:
            del lst[:j]
        cust_rate_1d[i] = np.log1p(len(lst))

        # update visible state after feature extraction
        cnt_all[c] = seen_n + 1
        lst.append(tns)
        last_event_ts[c] = t
        last_desc_ts[kd] = t
        last_mcc_ts[km] = t
        last_device_ts[kv] = t
        cnt_desc[kd] = desc_cnt + 1
        cnt_mcc[km] = mcc_cnt + 1
        cnt_device[kv] = dev_cnt + 1
        seen_timezone[ktz] = True
        last_desc_val[c] = int(event_desc[i])
        last_mcc_val[c] = int(mcc[i])
        last_dev_val[c] = int(device[i])
        last_sess_val[c] = int(session[i])
        amt_count[c] = acnt + 1
        amt_sum[c] = amt_sum.get(c, 0.0) + float(amount_log[i])
        amt_sumsq[c] = amt_sumsq.get(c, 0.0) + float(amount_log[i]) * float(amount_log[i])

        if target[i] == TARGET_RED:
            cnt_red[c] = cnt_red.get(c, 0) + 1
            cnt_susp[c] = cnt_susp.get(c, 0) + 1
            last_red_ts[c] = t
            last_susp_ts[c] = t
        elif target[i] == TARGET_YELLOW:
            cnt_yellow[c] = cnt_yellow.get(c, 0) + 1
            cnt_susp[c] = cnt_susp.get(c, 0) + 1
            last_yellow_ts[c] = t
            last_susp_ts[c] = t

        if i > 0 and i % 2_000_000 == 0:
            logger.info("running causal features progress: %d / %d", i, n)

    df["customer_seen_count_log"] = cust_seen
    df["customer_event_rate_1d_log"] = cust_rate_1d
    df["customer_prev_red_count_log"] = prev_red
    df["customer_prev_yellow_count_log"] = prev_yellow
    df["customer_prev_susp_count_log"] = prev_susp
    df["customer_since_last_red_log"] = since_red
    df["customer_since_last_yellow_log"] = since_yellow
    df["customer_since_last_susp_log"] = since_susp

    df["same_desc_seen_before"] = same_desc_seen_before
    df["same_mcc_seen_before"] = same_mcc_seen_before
    df["same_device_seen_before"] = same_device_seen_before
    df["same_desc_count_log"] = same_desc_count_log
    df["same_mcc_count_log"] = same_mcc_count_log
    df["same_device_count_log"] = same_device_count_log
    df["same_desc_since_last_log"] = same_desc_since_last_log
    df["same_mcc_since_last_log"] = same_mcc_since_last_log
    df["same_device_since_last_log"] = same_device_since_last_log

    df["is_new_desc"] = is_new_desc
    df["is_new_mcc"] = is_new_mcc
    df["is_new_timezone"] = is_new_timezone
    df["is_new_device"] = is_new_device
    df["transition_desc_changed"] = tr_desc_changed
    df["transition_mcc_changed"] = tr_mcc_changed
    df["transition_device_changed"] = tr_device_changed
    df["transition_time_same_session"] = tr_same_session
    df["amount_over_customer_mean"] = amount_over_mean
    df["amount_over_customer_median_proxy"] = amount_over_med
    df["amount_z_proxy"] = amount_z
    return df


def build_global_priors(df: pd.DataFrame, logger: logging.Logger) -> pd.DataFrame:
    logger.info("Building priors from train-visible labeled rows only ...")
    # only train labeled history contributes
    fit = df.loc[(df["dataset"] == TRAIN_DATASET_ID) & (df["target"].isin([TARGET_YELLOW, TARGET_RED]))].copy()
    if fit.empty:
        for c in [
            "prior_red_event_desc", "prior_red_event_type", "prior_red_mcc", "prior_red_channel_subtype",
            "prior_susp_event_desc", "prior_susp_mcc", "prior_red_pair_desc_mcc", "prior_red_pair_type_subtype",
        ]:
            df[c] = 0.0
        return df

    fit["is_red"] = (fit["target"] == TARGET_RED).astype(np.float32)
    fit["is_susp"] = fit["target"].isin([TARGET_YELLOW, TARGET_RED]).astype(np.float32)

    def add_prior(key: str, out_red: Optional[str] = None, out_susp: Optional[str] = None) -> None:
        grp = fit.groupby(key).agg(red_sum=("is_red", "sum"), susp_sum=("is_susp", "sum"), cnt=("is_red", "size")).reset_index()
        if out_red is not None:
            grp[out_red] = (grp["red_sum"] + 3.0) / (grp["cnt"] + 60.0)
        if out_susp is not None:
            grp[out_susp] = (grp["susp_sum"] + 6.0) / (grp["cnt"] + 30.0)
        keep = [key] + [c for c in [out_red, out_susp] if c is not None]
        merged = df[[key]].merge(grp[keep], on=key, how="left")
        for c in keep[1:]:
            df[c] = merged[c].fillna(0.0).astype(np.float32)

    add_prior("event_desc", out_red="prior_red_event_desc", out_susp="prior_susp_event_desc")
    add_prior("event_type_nm", out_red="prior_red_event_type")
    add_prior("mcc_code", out_red="prior_red_mcc", out_susp="prior_susp_mcc")
    add_prior("channel_indicator_sub_type", out_red="prior_red_channel_subtype")
    add_prior("pair_event_desc_mcc", out_red="prior_red_pair_desc_mcc")
    add_prior("pair_type_subtype", out_red="prior_red_pair_type_subtype")
    return df


def load_and_engineer_dataset(
    input_path: str,
    dataset_filter: List[int],
    teacher_df: pd.DataFrame,
    pseudolabel_df: Optional[pd.DataFrame],
    logger: logging.Logger,
    num_matrix_dtype: str,
) -> SequenceStore:
    logger.info("Loading datasets=%s", dataset_filter)
    base = build_stage_lazyframe(input_path, RAW_EVENT_COLS, dataset_filter)
    lf = build_static_features_lf(base, teacher_df)

    collect_cols = list(dict.fromkeys(
        [
            "customer_id", "event_id", "event_dttm", "dataset", "target", "session_id",
            "teacher_score",
            "event_desc", "event_type_nm", "channel_indicator_type", "channel_indicator_sub_type",
            "currency_iso_cd", "mcc_code", "pos_cd", "timezone_bucket", "operating_system_type",
            "browser_language_code", "accept_lang_primary_code", "developer_tools", "phone_voip_call_state",
            "web_rdp_connection", "compromised", "device_fp_proxy", "pair_event_desc_mcc", "pair_type_subtype",
        ] + BASE_NUM_COLS
    ))

    df = lf.select(collect_cols).collect().to_pandas()
    df["event_dttm"] = pd.to_datetime(df["event_dttm"])

    if pseudolabel_df is not None and len(pseudolabel_df) > 0:
        m = df.merge(pseudolabel_df, on="event_id", how="left")
        pseudo_mask = m["pseudo_target_raw"].notna()
        # only overwrite pretest targets
        overwrite_mask = pseudo_mask & (m["dataset"] == PRETEST_DATASET_ID)
        df.loc[overwrite_mask, "target"] = m.loc[overwrite_mask, "pseudo_target_raw"].astype(np.int16).values
        logger.info("Applied pseudo labels to %d pretest rows", int(overwrite_mask.sum()))

    df["session_id_value"] = pd.to_numeric(df["session_id"], errors="coerce").fillna(0).astype(np.int64)
    df["telemetry_available_any"] = df["telemetry_available_any"].astype(np.float32)

    df = build_running_count_time_features(df, logger)
    df = build_global_priors(df, logger)

    df = df.sort_values(["customer_id", "event_dttm", "dataset", "event_id"]).reset_index(drop=True)

    active_cat_cols = list(BASE_CAT_COLS)
    active_num_cols = list(BASE_NUM_COLS)

    raw_cat_arrays = {c: df[c].to_numpy() for c in active_cat_cols}
    matrix_dtype = np.float16 if num_matrix_dtype == "float16" else np.float32
    num_matrix = np.zeros((len(df), len(active_num_cols)), dtype=matrix_dtype)
    for i, c in enumerate(active_num_cols):
        num_matrix[:, i] = pd.to_numeric(df[c], errors="coerce").fillna(0.0).astype(matrix_dtype, copy=False)

    store = SequenceStore(
        event_id=df["event_id"].astype(np.int64).values,
        customer_id=df["customer_id"].astype(np.int64).values,
        event_dttm=df["event_dttm"].values.astype("datetime64[ns]"),
        dataset_id=df["dataset"].astype(np.uint8).values,
        target_raw=df["target"].astype(np.uint8).values,
        session_id_value=df["session_id_value"].astype(np.int64).values,
        telemetry_hist_available=(df["telemetry_available_any"].astype(np.float32).values > 0),
        teacher_score=df["teacher_score"].astype(np.float32).values,
        active_cat_cols=active_cat_cols,
        active_num_cols=active_num_cols,
        raw_cat_arrays=raw_cat_arrays,
        num_matrix=num_matrix,
    )
    del df
    gc.collect()
    return store


# ============================================================
# Encoding
# ============================================================

def build_encoded_store(
    store: SequenceStore,
    vocab_fit_mask: np.ndarray,
    one_hot_max_cardinality: int,
    logger: Optional[logging.Logger] = None,
    tag: str = "",
) -> Tuple[EncodedSequenceStore, Dict[str, int], Dict[str, int], Dict[str, str], Dict[str, dict], Dict[str, np.ndarray]]:
    n_rows = len(store.event_id)
    n_cat = len(store.active_cat_cols)
    cat_matrix = np.empty((n_rows, n_cat), dtype=np.int32)
    cat_cardinalities_total: Dict[str, int] = {}
    cat_real_cardinalities: Dict[str, int] = {}
    cat_vocab_values: Dict[str, np.ndarray] = {}
    cat_encoding_stats: Dict[str, dict] = {}

    for i, c in enumerate(store.active_cat_cols):
        values = store.raw_cat_arrays[c]
        fit_values = values[vocab_fit_mask]
        codes, total_card, real_card, unk_rate, uniq = encode_with_unk(values, fit_values)
        cat_matrix[:, i] = codes.astype(np.int32, copy=False)
        cat_cardinalities_total[c] = total_card
        cat_real_cardinalities[c] = real_card
        cat_vocab_values[c] = uniq.copy()
        cat_encoding_stats[c] = {
            "fit_unique_values": int(len(uniq)),
            "non_padding_cardinality_including_unk": int(real_card),
            "total_cardinality_with_padding": int(total_card),
            "unk_rate_all_rows": float(unk_rate),
            "raw_dtype": str(values.dtype),
        }

    cat_mode_info = build_cat_mode_info(store.active_cat_cols, cat_real_cardinalities, one_hot_max_cardinality)
    if logger is not None:
        logger.info("%s encoded categories on visible rows=%d", tag, int(np.sum(vocab_fit_mask)))

    encoded_store = EncodedSequenceStore(
        event_id=store.event_id,
        customer_id=store.customer_id,
        event_dttm=store.event_dttm,
        dataset_id=store.dataset_id,
        target_raw=store.target_raw,
        session_id_value=store.session_id_value,
        telemetry_hist_available=store.telemetry_hist_available,
        teacher_score=store.teacher_score,
        active_cat_cols=list(store.active_cat_cols),
        active_num_cols=list(store.active_num_cols),
        cat_matrix=cat_matrix,
        num_matrix=store.num_matrix,
    )
    return encoded_store, cat_cardinalities_total, cat_real_cardinalities, cat_mode_info, cat_encoding_stats, cat_vocab_values


def build_encoded_store_from_vocab(
    store: SequenceStore,
    cat_vocab_values: Dict[str, np.ndarray],
    cat_mode_info: Dict[str, str],
) -> Tuple[EncodedSequenceStore, Dict[str, int], Dict[str, int], Dict[str, dict]]:
    n_rows = len(store.event_id)
    n_cat = len(store.active_cat_cols)
    cat_matrix = np.empty((n_rows, n_cat), dtype=np.int32)
    cat_cardinalities_total: Dict[str, int] = {}
    cat_real_cardinalities: Dict[str, int] = {}
    cat_encoding_stats: Dict[str, dict] = {}

    for i, c in enumerate(store.active_cat_cols):
        values = store.raw_cat_arrays[c]
        codes, total_card, real_card, unk_rate = encode_with_existing_vocab(values, cat_vocab_values[c])
        cat_matrix[:, i] = codes.astype(np.int32, copy=False)
        cat_cardinalities_total[c] = total_card
        cat_real_cardinalities[c] = real_card
        cat_encoding_stats[c] = {
            "fit_unique_values": int(len(cat_vocab_values[c])),
            "non_padding_cardinality_including_unk": int(real_card),
            "total_cardinality_with_padding": int(total_card),
            "unk_rate_all_rows": float(unk_rate),
            "source": "existing_vocab",
        }

    encoded_store = EncodedSequenceStore(
        event_id=store.event_id,
        customer_id=store.customer_id,
        event_dttm=store.event_dttm,
        dataset_id=store.dataset_id,
        target_raw=store.target_raw,
        session_id_value=store.session_id_value,
        telemetry_hist_available=store.telemetry_hist_available,
        teacher_score=store.teacher_score,
        active_cat_cols=list(store.active_cat_cols),
        active_num_cols=list(store.active_num_cols),
        cat_matrix=cat_matrix,
        num_matrix=store.num_matrix,
    )
    return encoded_store, cat_cardinalities_total, cat_real_cardinalities, cat_encoding_stats


# ============================================================
# Segments / datasets
# ============================================================

def build_segments(customer_id: np.ndarray, event_dttm: np.ndarray, last_n: int, max_pred_seq_len: int) -> np.ndarray:
    boundaries = np.concatenate([
        np.array([0], dtype=np.int64),
        np.flatnonzero(customer_id[1:] != customer_id[:-1]).astype(np.int64) + 1,
        np.array([len(customer_id)], dtype=np.int64),
    ])

    segments = []
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        pos = start
        while pos < end:
            pred_end = min(pos + max_pred_seq_len, end)
            ctx_start = max(start, pos - last_n)
            segments.append((ctx_start, pos, pred_end, pred_end))
            pos = pred_end
    return np.asarray(segments, dtype=np.int64)


def filter_segments_by_target_mask(segments: np.ndarray, row_mask: np.ndarray) -> np.ndarray:
    prefix = np.concatenate([[0], np.cumsum(row_mask.astype(np.int64))])
    keep = (prefix[segments[:, 2]] - prefix[segments[:, 1]]) > 0
    return segments[keep]


class SequenceSegmentDataset(Dataset):
    def __init__(
        self,
        store: EncodedSequenceStore,
        segments: np.ndarray,
        row_train_mask: np.ndarray,
        row_pred_mask: np.ndarray,
        row_weight: Optional[np.ndarray] = None,
    ):
        self.store = store
        self.segments = segments
        self.row_train_mask = row_train_mask
        self.row_pred_mask = row_pred_mask
        self.row_weight = row_weight if row_weight is not None else np.ones(len(store.event_id), dtype=np.float32)

    def __len__(self) -> int:
        return len(self.segments)

    def __getitem__(self, idx: int) -> dict:
        ctx_start, pred_start, pred_end, ctx_end = self.segments[idx]
        sl = slice(ctx_start, ctx_end)
        seq_len = ctx_end - ctx_start
        pred_offset_start = pred_start - ctx_start
        pred_offset_end = pred_end - ctx_start

        valid_mask = np.ones(seq_len, dtype=np.bool_)
        train_mask = self.row_train_mask[sl].copy()
        pred_mask = self.row_pred_mask[sl].copy()
        sample_weight = self.row_weight[sl].copy()
        train_mask[:pred_offset_start] = False
        train_mask[pred_offset_end:] = False
        pred_mask[:pred_offset_start] = False
        pred_mask[pred_offset_end:] = False

        return {
            "cats": self.store.cat_matrix[sl],
            "nums": self.store.num_matrix[sl],
            "labels_red": (self.store.target_raw[sl] == TARGET_RED).astype(np.float32),
            "labels_susp": np.isin(self.store.target_raw[sl], [TARGET_YELLOW, TARGET_RED]).astype(np.float32),
            "labels_ry": (self.store.target_raw[sl] == TARGET_RED).astype(np.float32),
            "target_raw": self.store.target_raw[sl].astype(np.int64),
            "teacher_score": self.store.teacher_score[sl].astype(np.float32),
            "session_ids": self.store.session_id_value[sl].astype(np.int64),
            "telemetry_hist_available": self.store.telemetry_hist_available[sl].astype(np.bool_),
            "valid_mask": valid_mask,
            "train_mask": train_mask,
            "pred_mask": pred_mask,
            "sample_weight": sample_weight,
            "row_idx": np.arange(ctx_start, ctx_end, dtype=np.int64),
        }


def collate_segments(batch: List[dict]) -> dict:
    B = len(batch)
    T = max(x["cats"].shape[0] for x in batch)
    C = batch[0]["cats"].shape[1]
    N = batch[0]["nums"].shape[1]

    def z(shape, dtype):
        return torch.zeros(shape, dtype=dtype)

    out = {
        "cats": z((B, T, C), torch.long),
        "nums": z((B, T, N), torch.float32),
        "labels_red": z((B, T), torch.float32),
        "labels_susp": z((B, T), torch.float32),
        "labels_ry": z((B, T), torch.float32),
        "target_raw": z((B, T), torch.long),
        "teacher_score": z((B, T), torch.float32),
        "session_ids": z((B, T), torch.long),
        "telemetry_hist_available": z((B, T), torch.bool),
        "valid_mask": z((B, T), torch.bool),
        "train_mask": z((B, T), torch.bool),
        "pred_mask": z((B, T), torch.bool),
        "sample_weight": z((B, T), torch.float32),
        "row_idx": torch.full((B, T), -1, dtype=torch.long),
    }
    for i, item in enumerate(batch):
        L = item["cats"].shape[0]
        for k in out.keys():
            out[k][i, :L] = torch.as_tensor(item[k])
    return out


# ============================================================
# Model
# ============================================================

class HybridSequenceModel(nn.Module):
    def __init__(
        self,
        all_cat_cols: List[str],
        cat_cardinalities_total: Dict[str, int],
        cat_real_cardinalities: Dict[str, int],
        model_config: ModelConfig,
        one_hot_max_cardinality: int,
    ):
        super().__init__()
        self.model_config = model_config
        self.all_cat_cols = all_cat_cols
        self.all_num_cols = model_config.all_num_cols
        self.cat_col_index = {c: i for i, c in enumerate(all_cat_cols)}
        self.num_col_index = {c: i for i, c in enumerate(self.all_num_cols)}
        self.cat_cardinalities_total = cat_cardinalities_total
        self.cat_real_cardinalities = cat_real_cardinalities
        self.one_hot_max_cardinality = one_hot_max_cardinality

        self.cat_modes: Dict[str, str] = {}
        self.embeddings = nn.ModuleDict()
        for c in all_cat_cols:
            real_card = cat_real_cardinalities[c]
            total_card = cat_cardinalities_total[c]
            if one_hot_max_cardinality > 0 and real_card <= one_hot_max_cardinality:
                self.cat_modes[c] = "one_hot"
            else:
                self.cat_modes[c] = "embedding"
                self.embeddings[c] = nn.Embedding(total_card, embedding_dim(total_card), padding_idx=0)

        stable_input_dim = self._cat_dim(model_config.stable_cat_cols) + len(model_config.stable_num_cols)
        tele_input_dim = self._cat_dim(model_config.telemetry_cat_cols) + len(model_config.telemetry_num_cols)

        self.stable_encoder = nn.Sequential(
            nn.Linear(stable_input_dim, model_config.hidden_dim),
            nn.GELU(),
            nn.Dropout(model_config.dropout),
            nn.Linear(model_config.hidden_dim, model_config.event_dim),
            nn.GELU(),
        )
        self.telemetry_encoder = nn.Sequential(
            nn.Linear(tele_input_dim, model_config.hidden_dim),
            nn.GELU(),
            nn.Dropout(model_config.dropout),
            nn.Linear(model_config.hidden_dim, model_config.event_dim),
            nn.GELU(),
        )

        pool_mult = 1  # mean
        if model_config.use_max_pool:
            pool_mult += 1
        if model_config.use_last_pool:
            pool_mult += 1

        per_branch = model_config.event_dim + len(model_config.history_windows) * (pool_mult * model_config.event_dim + 1 + model_config.event_dim)
        head_in = per_branch * 2
        if model_config.teacher_input_enabled:
            head_in += 1

        self.head_red = nn.Sequential(
            nn.Linear(head_in, model_config.hidden_dim),
            nn.GELU(),
            nn.Dropout(model_config.dropout),
            nn.Linear(model_config.hidden_dim, model_config.hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(model_config.dropout),
            nn.Linear(model_config.hidden_dim // 2, 1),
        )
        self.head_susp = nn.Sequential(
            nn.Linear(head_in, model_config.hidden_dim),
            nn.GELU(),
            nn.Dropout(model_config.dropout),
            nn.Linear(model_config.hidden_dim, model_config.hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(model_config.dropout),
            nn.Linear(model_config.hidden_dim // 2, 1),
        )
        self.head_ry = nn.Sequential(
            nn.Linear(head_in, model_config.hidden_dim),
            nn.GELU(),
            nn.Dropout(model_config.dropout),
            nn.Linear(model_config.hidden_dim, model_config.hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(model_config.dropout),
            nn.Linear(model_config.hidden_dim // 2, 1),
        )

    def _cat_dim(self, cols: List[str]) -> int:
        s = 0
        for c in cols:
            if self.cat_modes.get(c) == "one_hot":
                s += self.cat_real_cardinalities[c]
            else:
                s += embedding_dim(self.cat_cardinalities_total[c])
        return s

    def _encode_selected_cats(self, cats: torch.Tensor, selected_cols: List[str]) -> torch.Tensor:
        if not selected_cols:
            return torch.zeros((cats.shape[0], cats.shape[1], 0), dtype=torch.float32, device=cats.device)
        parts = []
        for c in selected_cols:
            idx = self.cat_col_index[c]
            x = cats[:, :, idx]
            if self.cat_modes[c] == "one_hot":
                total_card = self.cat_cardinalities_total[c]
                oh = F.one_hot(x, num_classes=total_card).float()[:, :, 1:]
                parts.append(oh)
            else:
                parts.append(self.embeddings[c](x))
        return torch.cat(parts, dim=-1)

    def _select_num_block(self, nums: torch.Tensor, cols: List[str]) -> torch.Tensor:
        idx = [self.num_col_index[c] for c in cols]
        return nums[:, :, idx] if idx else torch.zeros((nums.shape[0], nums.shape[1], 0), dtype=nums.dtype, device=nums.device)

    def _encode_branch(self, cats: torch.Tensor, nums: torch.Tensor, valid_mask: torch.Tensor, cat_cols: List[str], num_cols: List[str], encoder: nn.Module) -> torch.Tensor:
        x = torch.cat([self._encode_selected_cats(cats, cat_cols), self._select_num_block(nums, num_cols)], dim=-1)
        out = encoder(x)
        return out * valid_mask.unsqueeze(-1).float()

    def _history_pair_mask(self, valid_mask: torch.Tensor, window: int) -> torch.Tensor:
        B, T = valid_mask.shape
        ti = torch.arange(T, device=valid_mask.device).view(T, 1)
        tj = torch.arange(T, device=valid_mask.device).view(1, T)
        m = (tj < ti) & (tj >= (ti - window))
        return m.unsqueeze(0).expand(B, T, T) & valid_mask.unsqueeze(1)

    def _pool_window(self, event_emb: torch.Tensor, valid_mask: torch.Tensor, window: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        pair = self._history_pair_mask(valid_mask, window)
        w = pair.float()
        count = w.sum(dim=-1)
        mean = torch.bmm(w, event_emb) / count.clamp_min(1e-8).unsqueeze(-1)

        masked = event_emb.unsqueeze(1).expand(-1, event_emb.shape[1], -1, -1)
        big_neg = torch.full_like(masked, -1e9)
        max_pool = torch.where(pair.unsqueeze(-1), masked, big_neg).amax(dim=2)
        max_pool = torch.where(count.unsqueeze(-1) > 0, max_pool, torch.zeros_like(max_pool))

        # last pool = nearest historical event in the window
        B, T, D = event_emb.shape
        idx = torch.arange(T, device=event_emb.device)
        last_idx = idx.view(1, 1, T).expand(B, T, T)
        last_idx = torch.where(pair, last_idx, torch.full_like(last_idx, -1))
        last_idx = last_idx.max(dim=-1).values
        gather_idx = last_idx.clamp(min=0).unsqueeze(-1).expand(B, T, D)
        last_pool = torch.gather(event_emb, 1, gather_idx)
        last_pool = torch.where((last_idx >= 0).unsqueeze(-1), last_pool, torch.zeros_like(last_pool))

        frac = (count / float(window)).clamp(0.0, 1.0)
        return mean, max_pool, last_pool, frac

    def _build_branch_features(self, ref: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        feats = [ref]
        for w in self.model_config.history_windows:
            mean_pool, max_pool, last_pool, frac = self._pool_window(ref, valid_mask, w)
            window_feats = [mean_pool, (ref - mean_pool), frac.unsqueeze(-1)]
            if self.model_config.use_max_pool:
                window_feats.append(max_pool)
            if self.model_config.use_last_pool:
                window_feats.append(last_pool)
            feats.append(torch.cat(window_feats, dim=-1))
        x = torch.cat(feats, dim=-1)
        return x * valid_mask.unsqueeze(-1).float()

    def forward(self, cats: torch.Tensor, nums: torch.Tensor, valid_mask: torch.Tensor, telemetry_hist_available: torch.Tensor, teacher_score: torch.Tensor) -> Dict[str, torch.Tensor]:
        stable = self._encode_branch(cats, nums, valid_mask, self.model_config.stable_cat_cols, self.model_config.stable_num_cols, self.stable_encoder)
        telemetry = self._encode_branch(cats, nums, valid_mask & telemetry_hist_available, self.model_config.telemetry_cat_cols, self.model_config.telemetry_num_cols, self.telemetry_encoder)
        stable_feat = self._build_branch_features(stable, valid_mask)
        tele_feat = self._build_branch_features(telemetry, valid_mask & telemetry_hist_available)

        parts = [stable_feat, tele_feat]
        if self.model_config.teacher_input_enabled:
            parts.append(teacher_score.unsqueeze(-1))
        fused = torch.cat(parts, dim=-1)

        red_logits = self.head_red(fused).squeeze(-1)
        susp_logits = self.head_susp(fused).squeeze(-1)
        ry_logits = self.head_ry(fused).squeeze(-1)

        p_red_main = torch.sigmoid(red_logits)
        p_susp = torch.sigmoid(susp_logits)
        p_ry = torch.sigmoid(ry_logits)
        p_red_aux = p_susp * p_ry
        final = (1.0 - self.model_config.multitask_inference_blend) * p_red_main + self.model_config.multitask_inference_blend * p_red_aux
        return {
            "red_logits": red_logits,
            "susp_logits": susp_logits,
            "ry_logits": ry_logits,
            "p_red_main": p_red_main,
            "p_susp": p_susp,
            "p_ry": p_ry,
            "final_score": final,
        }


# ============================================================
# Train / predict
# ============================================================

def make_loader(dataset: Dataset, batch_size: int, shuffle: bool, device: torch.device) -> DataLoader:
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0, pin_memory=(device.type == "cuda"), collate_fn=collate_segments, drop_last=False)


def compute_pos_weight_from_binary(y: np.ndarray, max_cap: float = 100.0) -> float:
    pos = float(np.sum(y == 1))
    neg = float(np.sum(y == 0))
    if pos <= 0:
        return 1.0
    return float(min(max_cap, max(1.0, neg / pos)))


def pairwise_rank_loss(scores: torch.Tensor, labels_red: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    # simple within-batch ranking red > non-red under train mask
    s = scores[mask]
    y = labels_red[mask]
    pos = s[y > 0.5]
    neg = s[y < 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return torch.tensor(0.0, device=scores.device)
    pos = pos[:512]
    neg = neg[:512]
    diff = pos.unsqueeze(1) - neg.unsqueeze(0)
    return F.softplus(-diff).mean()


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    pos_weight_red: float,
    pos_weight_susp: float,
    pos_weight_ry: float,
    distill_weight: float,
    rank_loss_weight: float,
    grad_clip: float,
    device: torch.device,
) -> dict:
    model.train()
    crit_red = nn.BCEWithLogitsLoss(reduction="none", pos_weight=torch.tensor(pos_weight_red, dtype=torch.float32, device=device))
    crit_susp = nn.BCEWithLogitsLoss(reduction="none", pos_weight=torch.tensor(pos_weight_susp, dtype=torch.float32, device=device))
    crit_ry = nn.BCEWithLogitsLoss(reduction="none", pos_weight=torch.tensor(pos_weight_ry, dtype=torch.float32, device=device))

    total_loss_sum = 0.0
    total_count = 0
    for batch in loader:
        cats = batch["cats"].to(device, non_blocking=True)
        nums = batch["nums"].to(device, non_blocking=True)
        labels_red = batch["labels_red"].to(device, non_blocking=True)
        labels_susp = batch["labels_susp"].to(device, non_blocking=True)
        labels_ry = batch["labels_ry"].to(device, non_blocking=True)
        target_raw = batch["target_raw"].to(device, non_blocking=True)
        teacher_score = batch["teacher_score"].to(device, non_blocking=True)
        telemetry = batch["telemetry_hist_available"].to(device, non_blocking=True)
        valid_mask = batch["valid_mask"].to(device, non_blocking=True)
        train_mask = batch["train_mask"].to(device, non_blocking=True)
        sample_weight = batch["sample_weight"].to(device, non_blocking=True)

        labeled_mask = train_mask & (target_raw > 0)
        ry_mask = train_mask & ((target_raw == TARGET_YELLOW) | (target_raw == TARGET_RED))
        if int(labeled_mask.sum().item()) == 0:
            continue

        optimizer.zero_grad(set_to_none=True)
        out = model(cats, nums, valid_mask, telemetry, teacher_score)

        loss_red_all = crit_red(out["red_logits"], labels_red) * sample_weight
        loss_red = (loss_red_all * labeled_mask.float()).sum() / labeled_mask.float().sum().clamp_min(1.0)

        loss_susp_all = crit_susp(out["susp_logits"], labels_susp) * sample_weight
        loss_susp = (loss_susp_all * labeled_mask.float()).sum() / labeled_mask.float().sum().clamp_min(1.0)

        loss = loss_red + 0.5 * loss_susp
        if int(ry_mask.sum().item()) > 0:
            loss_ry_all = crit_ry(out["ry_logits"], labels_ry) * sample_weight
            loss_ry = (loss_ry_all * ry_mask.float()).sum() / ry_mask.float().sum().clamp_min(1.0)
            loss = loss + 0.5 * loss_ry

        if distill_weight > 0:
            distill_loss = F.smooth_l1_loss(out["red_logits"][train_mask], teacher_score[train_mask], reduction="mean")
            loss = loss + distill_weight * distill_loss

        if rank_loss_weight > 0:
            rloss = pairwise_rank_loss(out["final_score"], labels_red, labeled_mask)
            loss = loss + rank_loss_weight * rloss

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        n = int(labeled_mask.sum().item())
        total_loss_sum += float(loss.item()) * n
        total_count += n
    return {"total_loss": total_loss_sum / total_count if total_count > 0 else float("nan")}


@torch.no_grad()
def predict_loader_all(model: nn.Module, loader: DataLoader, device: torch.device, use_pred_mask: bool = True) -> dict:
    model.eval()
    all_idx, all_final, all_red, all_susp, all_ry, all_target = [], [], [], [], [], []
    for batch in loader:
        cats = batch["cats"].to(device, non_blocking=True)
        nums = batch["nums"].to(device, non_blocking=True)
        teacher_score = batch["teacher_score"].to(device, non_blocking=True)
        telemetry = batch["telemetry_hist_available"].to(device, non_blocking=True)
        valid_mask = batch["valid_mask"].to(device, non_blocking=True)
        out = model(cats, nums, valid_mask, telemetry, teacher_score)
        mask = batch["pred_mask"] if use_pred_mask else batch["train_mask"]
        all_idx.append(batch["row_idx"][mask].numpy())
        all_final.append(out["final_score"].cpu()[mask].numpy())
        all_red.append(out["p_red_main"].cpu()[mask].numpy())
        all_susp.append(out["p_susp"].cpu()[mask].numpy())
        all_ry.append(out["p_ry"].cpu()[mask].numpy())
        all_target.append(batch["target_raw"][mask].numpy())
    if not all_idx:
        return {k: np.empty(0) for k in ["idx", "final_score", "red_score", "suspicious_score", "ry_score", "target_raw"]}
    return {
        "idx": np.concatenate(all_idx).astype(np.int64),
        "final_score": np.concatenate(all_final).astype(np.float32),
        "red_score": np.concatenate(all_red).astype(np.float32),
        "suspicious_score": np.concatenate(all_susp).astype(np.float32),
        "ry_score": np.concatenate(all_ry).astype(np.float32),
        "target_raw": np.concatenate(all_target).astype(np.int64),
    }


def compute_ap_metrics(target_raw: np.ndarray, final_score: np.ndarray, red_score: np.ndarray, suspicious_score: np.ndarray, ry_score: np.ndarray) -> dict:
    labeled_mask = target_raw > 0
    if np.any(labeled_mask):
        y_red = (target_raw[labeled_mask] == TARGET_RED).astype(np.float32)
        y_susp = np.isin(target_raw[labeled_mask], [TARGET_YELLOW, TARGET_RED]).astype(np.float32)
        final_ap = safe_average_precision(y_red, final_score[labeled_mask])
        red_ap = safe_average_precision(y_red, red_score[labeled_mask])
        susp_ap = safe_average_precision(y_susp, suspicious_score[labeled_mask])
    else:
        final_ap = red_ap = susp_ap = float("nan")
    ry_mask = np.isin(target_raw, [TARGET_YELLOW, TARGET_RED])
    ry_ap = safe_average_precision((target_raw[ry_mask] == TARGET_RED).astype(np.float32), ry_score[ry_mask]) if np.any(ry_mask) else float("nan")
    return {
        "final_ap": None if np.isnan(final_ap) else float(final_ap),
        "red_ap": None if np.isnan(red_ap) else float(red_ap),
        "suspicious_ap": None if np.isnan(susp_ap) else float(susp_ap),
        "ry_ap": None if np.isnan(ry_ap) else float(ry_ap),
    }


def build_model(cat_cols: List[str], cat_cardinalities_total: Dict[str, int], cat_real_cardinalities: Dict[str, int], model_config: ModelConfig, one_hot_max_cardinality: int, device: torch.device) -> nn.Module:
    return HybridSequenceModel(cat_cols, cat_cardinalities_total, cat_real_cardinalities, model_config, one_hot_max_cardinality).to(device)


def run_training_job(
    job_name: str,
    store: EncodedSequenceStore,
    segments: np.ndarray,
    train_mask: np.ndarray,
    eval_mask: np.ndarray,
    row_weight: np.ndarray,
    model_config: ModelConfig,
    cat_cardinalities_total: Dict[str, int],
    cat_real_cardinalities: Dict[str, int],
    args: argparse.Namespace,
    device: torch.device,
    batch_size: int,
    logger: logging.Logger,
) -> Tuple[nn.Module, dict, dict]:
    train_segments = filter_segments_by_target_mask(segments, train_mask)
    eval_segments = filter_segments_by_target_mask(segments, eval_mask)

    train_ds = SequenceSegmentDataset(store, train_segments, train_mask, np.zeros_like(train_mask, dtype=bool), row_weight)
    eval_ds = SequenceSegmentDataset(store, eval_segments, np.zeros_like(eval_mask, dtype=bool), eval_mask, row_weight)
    train_loader = make_loader(train_ds, batch_size=batch_size, shuffle=True, device=device)
    train_eval_loader = make_loader(train_ds, batch_size=batch_size, shuffle=False, device=device)
    eval_loader = make_loader(eval_ds, batch_size=batch_size, shuffle=False, device=device)

    train_target = store.target_raw[train_mask]
    pos_weight_red = compute_pos_weight_from_binary((train_target == TARGET_RED).astype(np.int64))
    pos_weight_susp = compute_pos_weight_from_binary(np.isin(train_target, [TARGET_YELLOW, TARGET_RED]).astype(np.int64))
    ry_subset = train_target[np.isin(train_target, [TARGET_YELLOW, TARGET_RED])]
    pos_weight_ry = compute_pos_weight_from_binary((ry_subset == TARGET_RED).astype(np.int64)) if len(ry_subset) > 0 else 1.0

    model = build_model(store.active_cat_cols, cat_cardinalities_total, cat_real_cardinalities, model_config, args.one_hot_max_cardinality, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    logger.info("%s | train_rows=%d eval_rows=%d", job_name, int(train_mask.sum()), int(eval_mask.sum()))

    best_state = None
    best_monitor = -1.0
    best_epoch = 0
    no_improve = 0
    history = []

    for epoch in range(1, args.max_epochs + 1):
        train_stats = train_one_epoch(
            model, train_loader, optimizer,
            pos_weight_red=pos_weight_red,
            pos_weight_susp=pos_weight_susp,
            pos_weight_ry=pos_weight_ry,
            distill_weight=model_config.distill_weight,
            rank_loss_weight=model_config.rank_loss_weight,
            grad_clip=args.grad_clip,
            device=device,
        )

        train_metrics = None
        if epoch % args.train_ap_every_n_epochs == 0:
            tr_pred = predict_loader_all(model, train_eval_loader, device, use_pred_mask=False)
            train_metrics = compute_ap_metrics(tr_pred["target_raw"], tr_pred["final_score"], tr_pred["red_score"], tr_pred["suspicious_score"], tr_pred["ry_score"])
        ev_pred = predict_loader_all(model, eval_loader, device, use_pred_mask=True)
        ev_metrics = compute_ap_metrics(ev_pred["target_raw"], ev_pred["final_score"], ev_pred["red_score"], ev_pred["suspicious_score"], ev_pred["ry_score"])

        history.append({
            "epoch": epoch,
            "train_total_loss": None if np.isnan(train_stats["total_loss"]) else float(train_stats["total_loss"]),
            "train_metrics": train_metrics,
            "eval_metrics": ev_metrics,
        })
        logger.info("%s | epoch=%d | loss=%.6f | eval_final_ap=%s", job_name, epoch, float(train_stats["total_loss"]), ev_metrics["final_ap"])

        monitor = -1.0 if ev_metrics["final_ap"] is None else float(ev_metrics["final_ap"])
        if monitor > best_monitor:
            best_monitor = monitor
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= args.patience:
                logger.info("%s early stop at epoch %d", job_name, epoch)
                break

    if best_state is None:
        best_state = copy.deepcopy(model.state_dict())
        best_epoch = len(history)
    model.load_state_dict(best_state)

    train_pred = predict_loader_all(model, train_eval_loader, device, use_pred_mask=False)
    eval_pred = predict_loader_all(model, eval_loader, device, use_pred_mask=True)
    train_metrics = compute_ap_metrics(train_pred["target_raw"], train_pred["final_score"], train_pred["red_score"], train_pred["suspicious_score"], train_pred["ry_score"])
    eval_metrics = compute_ap_metrics(eval_pred["target_raw"], eval_pred["final_score"], eval_pred["red_score"], eval_pred["suspicious_score"], eval_pred["ry_score"])

    job_info = {
        "best_epoch": int(best_epoch),
        "best_monitor_value": None if np.isnan(best_monitor) else float(best_monitor),
        "train_metrics": train_metrics,
        "eval_metrics": eval_metrics,
        "epoch_history": history,
    }
    return model, job_info, eval_pred


# ============================================================
# Main
# ============================================================

def main() -> None:
    args = parse_args()
    output_dir = resolve_output_dir(args.output_dir)
    logger = setup_logging(output_dir)
    save_json(output_dir / "run_options.json", vars(args))

    set_seed(args.random_state)
    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if args.gpu and torch.cuda.is_available() else "cpu")
    batch_size = args.batch_size_gpu if device.type == "cuda" else args.batch_size_cpu

    teacher_df = load_teacher_scores(args.teacher_preds, logger)

    # Step 1: lightweight pretest store only to select pseudolabels using teacher
    pseudo_df = None
    if args.use_pseudolabeling:
        tmp_store = load_and_engineer_dataset(
            input_path=args.input_path,
            dataset_filter=[PRETEST_DATASET_ID],
            teacher_df=teacher_df,
            pseudolabel_df=None,
            logger=logger,
            num_matrix_dtype=args.num_matrix_dtype,
        )
        pseudo_df = select_pseudolabels_pretest(tmp_store.event_id, tmp_store.dataset_id, tmp_store.teacher_score, args, logger)
        if len(pseudo_df) > 0:
            pseudo_df.to_parquet(output_dir / "pretest_pseudolabels.parquet", index=False)
        del tmp_store
        gc.collect()

    logger.info("Loading CV store ...")
    cv_store = load_and_engineer_dataset(
        input_path=args.input_path,
        dataset_filter=[TRAIN_DATASET_ID],
        teacher_df=teacher_df,
        pseudolabel_df=None,
        logger=logger,
        num_matrix_dtype=args.num_matrix_dtype,
    )

    logger.info("Building inference store (pretest+test) ...")
    infer_store = load_and_engineer_dataset(
        input_path=args.input_path,
        dataset_filter=[PRETEST_DATASET_ID, TEST_DATASET_ID],
        teacher_df=teacher_df,
        pseudolabel_df=pseudo_df if args.use_pseudolabeling else None,
        logger=logger,
        num_matrix_dtype=args.num_matrix_dtype,
    )

    cv_segments = build_segments(cv_store.customer_id, cv_store.event_dttm, args.last_n, args.max_pred_seq_len)
    infer_segments = build_segments(infer_store.customer_id, infer_store.event_dttm, args.last_n, args.max_pred_seq_len)

    model_config = ModelConfig(
        history_windows=list(args.history_windows),
        hidden_dim=args.hidden_dim,
        event_dim=args.event_dim,
        dropout=args.dropout,
        stable_cat_cols=list(STABLE_CAT_COLS),
        telemetry_cat_cols=list(TELEMETRY_CAT_COLS),
        stable_num_cols=list(STABLE_NUM_COLS),
        telemetry_num_cols=list(TELEMETRY_NUM_COLS),
        all_num_cols=list(BASE_NUM_COLS),
        distill_weight=args.teacher_distill_weight if args.use_teacher_distill else 0.0,
        rank_loss_weight=args.rank_loss_weight,
        multitask_inference_blend=args.multitask_inference_blend,
        teacher_input_enabled=bool(args.use_teacher_distill or args.teacher_blend_weight > 0),
    )

    folds = make_monthly_folds(args.cv_mode, args.sliding_train_months)
    logger.info("CV folds: %d", len(folds))

    train_global_index = np.flatnonzero(cv_store.dataset_id == TRAIN_DATASET_ID)
    train_event_id = cv_store.event_id[train_global_index]
    train_target = cv_store.target_raw[train_global_index]

    oof_pred_main = np.full(len(train_global_index), np.nan, dtype=np.float32)
    oof_pred_recent = np.full(len(train_global_index), np.nan, dtype=np.float32)
    oof_pred_final = np.full(len(train_global_index), np.nan, dtype=np.float32)
    oof_fold = np.full(len(train_global_index), -1, dtype=np.int16)

    test_global_index = np.flatnonzero(infer_store.dataset_id == TEST_DATASET_ID)
    test_event_id = infer_store.event_id[test_global_index]
    fold_test_preds = []
    fold_job_infos = []

    for fold in folds:
        fold_idx = fold["fold_idx"]
        logger.info("========== Fold %d =========", fold_idx)
        vocab_mask = cv_store.event_dttm < dt64(fold["valid_start"])
        cv_encoded, cat_total, cat_real, cat_mode_info, cat_encoding_stats, cat_vocab_values = build_encoded_store(
            cv_store, vocab_mask, args.one_hot_max_cardinality, logger=logger, tag=f"fold {fold_idx}"
        )

        train_base_mask = (
            (cv_encoded.dataset_id == TRAIN_DATASET_ID)
            & (cv_encoded.event_dttm >= dt64(fold["train_start"]))
            & (cv_encoded.event_dttm < dt64(fold["train_end_exclusive"]))
        )
        valid_mask = (
            (cv_encoded.dataset_id == TRAIN_DATASET_ID)
            & (cv_encoded.event_dttm >= dt64(fold["valid_start"]))
            & (cv_encoded.event_dttm < dt64(fold["valid_end_exclusive"]))
        )

        # optional downsampling of green only
        train_mask = train_base_mask.copy()
        if args.target1_sample_frac < 1.0:
            rng = np.random.default_rng(args.random_state + 997 * fold_idx)
            green_mask = train_mask & (cv_encoded.target_raw == TARGET_GREEN)
            idx = np.flatnonzero(green_mask)
            keep = rng.random(len(idx)) < args.target1_sample_frac
            train_mask[idx] = keep

        row_weight = np.ones(len(cv_encoded.event_id), dtype=np.float32)
        model_main, job_info_main, valid_pred_main = run_training_job(
            job_name=f"fold_{fold_idx}_main",
            store=cv_encoded,
            segments=cv_segments,
            train_mask=train_mask,
            eval_mask=valid_mask,
            row_weight=row_weight,
            model_config=model_config,
            cat_cardinalities_total=cat_total,
            cat_real_cardinalities=cat_real,
            args=args,
            device=device,
            batch_size=batch_size,
            logger=logger,
        )

        valid_pos = map_positions(train_global_index, valid_pred_main["idx"])
        oof_pred_main[valid_pos] = valid_pred_main["final_score"]

        pred_for_fold = valid_pred_main["final_score"].copy()
        recent_job = None
        if args.use_recent_model:
            recent_border = np.datetime64(pd.Timestamp(args.recent_border))
            train_recent_mask = train_mask & ((cv_encoded.event_dttm >= recent_border) | np.isin(cv_encoded.target_raw, [TARGET_YELLOW, TARGET_RED]))
            model_recent, recent_job, valid_pred_recent = run_training_job(
                job_name=f"fold_{fold_idx}_recent",
                store=cv_encoded,
                segments=cv_segments,
                train_mask=train_recent_mask,
                eval_mask=valid_mask,
                row_weight=row_weight,
                model_config=model_config,
                cat_cardinalities_total=cat_total,
                cat_real_cardinalities=cat_real,
                args=args,
                device=device,
                batch_size=batch_size,
                logger=logger,
            )
            oof_pred_recent[valid_pos] = valid_pred_recent["final_score"]
            pred_for_fold = (1.0 - args.recent_blend_weight) * valid_pred_main["final_score"] + args.recent_blend_weight * valid_pred_recent["final_score"]
        else:
            model_recent = None

        if args.teacher_preds is not None and args.teacher_blend_weight > 0:
            teacher_valid = cv_encoded.teacher_score[valid_pred_main["idx"]]
            teacher_prob = 1.0 / (1.0 + np.exp(-np.clip(teacher_valid, -30, 30)))
            pred_for_fold = (1.0 - args.teacher_blend_weight) * pred_for_fold + args.teacher_blend_weight * teacher_prob.astype(np.float32)

        oof_pred_final[valid_pos] = pred_for_fold
        oof_fold[valid_pos] = fold_idx

        # Inference on test with same vocab
        infer_encoded, _, _, _ = build_encoded_store_from_vocab(infer_store, cat_vocab_values, cat_mode_info)
        test_mask = infer_encoded.dataset_id == TEST_DATASET_ID
        test_segments = filter_segments_by_target_mask(infer_segments, test_mask)
        test_ds = SequenceSegmentDataset(infer_encoded, test_segments, np.zeros_like(test_mask, dtype=bool), test_mask)
        test_loader = make_loader(test_ds, batch_size=batch_size, shuffle=False, device=device)
        pred_test_main = predict_loader_all(model_main, test_loader, device, use_pred_mask=True)

        test_pred = pred_test_main["final_score"].copy()
        if args.use_recent_model and model_recent is not None:
            pred_test_recent = predict_loader_all(model_recent, test_loader, device, use_pred_mask=True)
            test_pred = (1.0 - args.recent_blend_weight) * test_pred + args.recent_blend_weight * pred_test_recent["final_score"]
        if args.teacher_preds is not None and args.teacher_blend_weight > 0:
            teacher_test = infer_encoded.teacher_score[pred_test_main["idx"]]
            teacher_prob_test = 1.0 / (1.0 + np.exp(-np.clip(teacher_test, -30, 30)))
            test_pred = (1.0 - args.teacher_blend_weight) * test_pred + args.teacher_blend_weight * teacher_prob_test.astype(np.float32)

        fold_pred_full = np.full(len(test_global_index), np.nan, dtype=np.float32)
        test_pos = map_positions(test_global_index, pred_test_main["idx"])
        fold_pred_full[test_pos] = test_pred.astype(np.float32)
        fold_test_preds.append(fold_pred_full)

        fold_job_infos.append({
            "fold_idx": fold_idx,
            "fold": fold,
            "main": job_info_main,
            "recent": recent_job,
            "cat_mode_info": cat_mode_info,
            "cat_encoding_stats": cat_encoding_stats,
        })

        del cv_encoded, infer_encoded, model_main, model_recent
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # OOF metrics
    oof_mask = np.isfinite(oof_pred_final)
    oof_metrics = compute_ap_metrics(train_target[oof_mask], oof_pred_final[oof_mask], oof_pred_main[oof_mask], oof_pred_main[oof_mask], oof_pred_main[oof_mask])

    # Ensemble test
    stack = np.vstack(fold_test_preds)
    test_pred_ensemble = np.nanmean(stack, axis=0).astype(np.float32)
    save_event_prediction_files(test_event_id, test_pred_ensemble, output_dir / "test_predictions_cv_ensemble.parquet", output_dir / "submission_cv_ensemble.csv")

    oof_df = pl.DataFrame({
        "event_id": train_event_id,
        "target": train_target,
        "predict_main": oof_pred_main,
        "predict_recent": oof_pred_recent,
        "predict_final": oof_pred_final,
        "fold_idx": oof_fold,
        "oof_available": oof_mask,
    })
    oof_df.write_parquet(output_dir / "oof_predictions.parquet")

    results = {
        "status": "ok",
        "device": str(device),
        "model_config": asdict(model_config),
        "n_folds": len(folds),
        "oof_metrics": oof_metrics,
        "mean_fold_final_ap": mean_ignore_none([x["main"]["eval_metrics"]["final_ap"] for x in fold_job_infos]),
        "use_recent_model": bool(args.use_recent_model),
        "use_teacher_distill": bool(args.use_teacher_distill),
        "teacher_blend_weight": float(args.teacher_blend_weight),
        "use_pseudolabeling": bool(args.use_pseudolabeling),
        "pseudo_selected_total": int(len(pseudo_df)) if pseudo_df is not None else 0,
        "files": {
            "submission_cv_ensemble_csv": str(output_dir / "submission_cv_ensemble.csv"),
            "test_predictions_cv_ensemble": str(output_dir / "test_predictions_cv_ensemble.parquet"),
            "oof_predictions": str(output_dir / "oof_predictions.parquet"),
            "debug_log": str(output_dir / "debug.log"),
        },
        "folds": fold_job_infos,
    }
    save_json(output_dir / "results.json", results)
    save_json(output_dir / "fold_metrics_detailed.json", {"folds": fold_job_infos})

    logger.info("Finished.")
    logger.info("OOF final AP: %s", oof_metrics["final_ap"])
    logger.info("Saved submission to %s", output_dir / "submission_cv_ensemble.csv")


if __name__ == "__main__":
    main()
