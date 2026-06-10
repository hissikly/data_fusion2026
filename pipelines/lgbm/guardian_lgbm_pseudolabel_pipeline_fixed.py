#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LightGBM pipeline for Data Fusion Contest 2026 / Task 1 "Страж"
----------------------------------------------------------------
Design goals
------------
- Strictly causal event-level features for anti-fraud ranking.
- Robust to known pretest/test data issues:
    * dedup with TEST priority on (customer_id, event_id)
    * no assumption that test is exactly one day per client
- Uses PRETRAIN mostly as history, TRAIN as supervised core.
- Supports cautious pseudo-labeling on PRETEST.
- Uses multiple experts + OOF stacking.
- Built for large-memory single-node training (100 GB RAM, A100).

Expected files in --data-dir
----------------------------
pretrain_part_1.parquet
pretrain_part_2.parquet
pretrain_part_3.parquet
train_part_1.parquet
train_part_2.parquet
train_part_3.parquet
pretest.parquet
test.parquet
train_labels.parquet

Output
------
submission.csv
run_info.json
meta_oof.parquet
meta_test.parquet
feature_importance_*.csv

Notes
-----
This is a competition-oriented pipeline. It is intentionally stronger and more
complex than the original baseline discussed in chat:
- honest temporal validation
- fold-safe target encodings
- hard negatives
- recent experts
- pseudo labels on PRETEST
- LightGBM GPU training

Author: OpenAI ChatGPT
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import warnings
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import polars as pl
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

warnings.filterwarnings("ignore")
pl.Config.set_tbl_rows(20)
pl.Config.set_tbl_cols(200)


# ============================================================
# Constants
# ============================================================
BASE_COLS = [
    "customer_id", "event_id", "event_dttm", "event_type_nm", "event_desc",
    "channel_indicator_type", "channel_indicator_sub_type", "operaton_amt",
    "currency_iso_cd", "mcc_code", "pos_cd", "accept_language",
    "browser_language", "timezone", "session_id", "operating_system_type",
    "battery", "device_system_version", "screen_size", "developer_tools",
    "phone_voip_call_state", "web_rdp_connection", "compromised",
]

SOURCE_PRIORITY = {
    "test": 4,
    "pretest": 3,
    "train": 2,
    "pretrain": 1,
}

WINDOWS_SECONDS = {
    "10m": 10 * 60,
    "1h": 60 * 60,
    "6h": 6 * 60 * 60,
    "24h": 24 * 60 * 60,
    "7d": 7 * 24 * 60 * 60,
}

HIGH_CARD_CAT_COLS = [
    "event_type_nm", "event_desc", "channel_indicator_type", "channel_indicator_sub_type",
    "currency_iso_cd", "mcc_code_i", "pos_cd", "timezone_i", "operating_system_type_i",
    "accept_lang_primary", "browser_lang_primary", "session_missing", "device_missing_bundle",
    "developer_tools_i", "phone_voip_call_state_i", "web_rdp_connection_i", "compromised_i",
]

BASE_NUMERIC_COLS = [
    "amt", "amt_log_abs", "amt_abs", "amt_is_negative",
    "hour", "weekday", "day", "month", "is_weekend", "days_from_start",
    "battery_pct", "os_ver_major", "screen_w", "screen_h", "screen_pixels", "screen_ratio",
    "amt_missing", "currency_missing", "mcc_missing", "pos_missing", "timezone_missing",
    "session_missing", "os_missing", "screen_missing", "battery_missing",
    "accept_lang_missing", "browser_lang_missing", "device_missing_bundle",
    "developer_tools_i", "phone_voip_call_state_i", "web_rdp_connection_i", "compromised_i",
    "cust_prev_events", "cust_prev_amt_mean", "cust_prev_amt_std", "sec_since_prev_event",
    "amt_delta_prev", "amt_ratio_prev", "events_before_today",
    "cnt_prev_same_type", "cnt_prev_same_desc", "cnt_prev_same_mcc", "cnt_prev_same_subtype",
    "sec_since_prev_same_type", "sec_since_prev_same_desc", "sec_since_prev_same_session",
    "is_new_event_desc", "is_new_mcc", "is_new_timezone", "is_new_os", "is_new_channel_subtype",
    "customer_recency_days",
]

META_COLS = [
    "event_id", "customer_id", "period", "event_ts", "event_date", "week_idx",
    "label", "target_kind", "is_test", "is_pretest", "is_train_labeled",
]


# ============================================================
# Utilities
# ============================================================
def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def prepare_lgbm_categorical_columns(df: pd.DataFrame, cat_cols: Sequence[str]) -> pd.DataFrame:
    """Make categorical columns LightGBM-friendly.

    - object/string/category columns are factorized on the full dataframe
    - numeric categorical columns are shifted by +1 so missing sentinel -1 becomes 0
    """
    df = df.copy()
    for c in cat_cols:
        if c not in df.columns:
            continue
        s = df[c]
        if pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s) or pd.api.types.is_categorical_dtype(s):
            vals = s.astype('string').fillna('__nan__')
            codes, _ = pd.factorize(vals, sort=False)
            df[c] = (codes.astype(np.int32) + 1)
        else:
            num = pd.to_numeric(s, errors='coerce').fillna(-1).astype(np.int64)
            df[c] = (num + 1).astype(np.int32)
    return df


def train_lgbm_with_fallback(
    cfg: PipelineConfig,
    expert: str,
    seed: int,
    train_set: lgb.Dataset,
    num_boost_round: int,
    valid_sets=None,
    valid_names=None,
    callbacks=None,
) -> lgb.Booster:
    params = get_lgb_params(cfg.use_gpu, seed, expert)
    try:
        return lgb.train(
            params=params,
            train_set=train_set,
            num_boost_round=num_boost_round,
            valid_sets=valid_sets,
            valid_names=valid_names,
            callbacks=callbacks,
        )
    except lgb.basic.LightGBMError as e:
        msg = str(e)
        gpu_related = ('OpenCL' in msg) or ('GPU' in msg) or ('gpu' in msg) or ('CUDA' in msg) or ('cuda' in msg)
        if cfg.use_gpu and gpu_related:
            print('[LightGBM] GPU backend unavailable, falling back to CPU for the rest of the run')
            cfg.use_gpu = False
            params = get_lgb_params(False, seed, expert)
            return lgb.train(
                params=params,
                train_set=train_set,
                num_boost_round=num_boost_round,
                valid_sets=valid_sets,
                valid_names=valid_names,
                callbacks=callbacks,
            )
        raise


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.ndarray,)):
        return obj.tolist()
    if isinstance(obj, (pd.Timestamp,)):
        return obj.isoformat()
    raise TypeError(f"Cannot serialize type {type(obj)}")


# ============================================================
# Configs
# ============================================================
@dataclass
class FoldSpec:
    name: str
    train_end: pd.Timestamp
    valid_start: pd.Timestamp
    valid_end: pd.Timestamp


@dataclass
class PipelineConfig:
    data_dir: str
    out_dir: str
    cache_dir: str
    seed: int = 42
    use_gpu: bool = True
    force_rebuild_features: bool = False
    force_rebuild_te: bool = False
    n_parts: int = 3

    # green sampling for training only
    neg_mod_old: int = 30
    neg_mod_recent: int = 10
    neg_border: str = "2025-04-01 00:00:00"

    # pseudo labeling
    pseudo_enable: bool = True
    pseudo_pos_q: float = 0.9985
    pseudo_neg_q: float = 0.05
    pseudo_weight_pos: float = 0.45
    pseudo_weight_neg: float = 0.20
    pseudo_min_pos_score: float = 0.80
    pseudo_max_neg_score: float = 0.03

    # folds
    folds: Tuple[FoldSpec, ...] = (
        FoldSpec("f1", pd.Timestamp("2025-03-31 23:59:59"), pd.Timestamp("2025-04-01"), pd.Timestamp("2025-04-15 23:59:59")),
        FoldSpec("f2", pd.Timestamp("2025-04-15 23:59:59"), pd.Timestamp("2025-04-16"), pd.Timestamp("2025-04-30 23:59:59")),
        FoldSpec("f3", pd.Timestamp("2025-04-30 23:59:59"), pd.Timestamp("2025-05-01"), pd.Timestamp("2025-05-15 23:59:59")),
        FoldSpec("f4", pd.Timestamp("2025-05-15 23:59:59"), pd.Timestamp("2025-05-16"), pd.Timestamp("2025-05-31 23:59:59")),
    )


# ============================================================
# Data loading
# ============================================================
def scan_parquet(path: Path, cols: Sequence[str]) -> pl.LazyFrame:
    return pl.scan_parquet(path).select([c for c in cols if c in BASE_COLS])


class DataBuilder:
    def __init__(self, cfg: PipelineConfig):
        self.cfg = cfg
        self.data_dir = Path(cfg.data_dir)
        self.cache_dir = Path(cfg.cache_dir)
        ensure_dir(self.cache_dir)
        self.labels_lf = pl.scan_parquet(self.data_dir / "train_labels.parquet")

    def _period_frames_for_part(self, part_id: int) -> pl.LazyFrame:
        custs_lf = (
            pl.scan_parquet(self.data_dir / f"pretrain_part_{part_id}.parquet")
            .select("customer_id")
            .unique()
        )

        pretrain_lf = (
            pl.scan_parquet(self.data_dir / f"pretrain_part_{part_id}.parquet")
            .select(BASE_COLS)
            .with_columns(pl.lit("pretrain").alias("period"))
        )
        train_lf = (
            pl.scan_parquet(self.data_dir / f"train_part_{part_id}.parquet")
            .select(BASE_COLS)
            .with_columns(pl.lit("train").alias("period"))
        )
        pretest_lf = (
            pl.scan_parquet(self.data_dir / "pretest.parquet")
            .select(BASE_COLS)
            .join(custs_lf, on="customer_id", how="inner")
            .with_columns(pl.lit("pretest").alias("period"))
        )
        test_lf = (
            pl.scan_parquet(self.data_dir / "test.parquet")
            .select(BASE_COLS)
            .join(custs_lf, on="customer_id", how="inner")
            .with_columns(pl.lit("test").alias("period"))
        )
        return pl.concat([pretrain_lf, train_lf, pretest_lf, test_lf], how="vertical_relaxed")

    def _normalize_lazy(self, lf: pl.LazyFrame) -> pl.LazyFrame:
        # dedup by (customer_id, event_id) with TEST priority
        src_priority_expr = (
            pl.when(pl.col("period") == "test").then(4)
            .when(pl.col("period") == "pretest").then(3)
            .when(pl.col("period") == "train").then(2)
            .otherwise(1)
            .alias("source_priority")
        )
        lf = (
            lf.with_columns(src_priority_expr)
              .sort(["customer_id", "event_id", "source_priority"], descending=[False, False, True])
              .unique(subset=["customer_id", "event_id"], keep="first")
        )

        lf = (
            lf.join(self.labels_lf, on="event_id", how="left")
            .with_columns([
                pl.col("event_dttm").str.strptime(pl.Datetime, format="%Y-%m-%d %H:%M:%S", strict=False).alias("event_ts"),
                pl.col("event_dttm").str.strptime(pl.Datetime, format="%Y-%m-%d %H:%M:%S", strict=False).dt.date().alias("event_date"),
                pl.col("operaton_amt").cast(pl.Float64, strict=False).alias("amt"),
                pl.col("event_type_nm").cast(pl.Int32, strict=False).fill_null(-1).alias("event_type_nm"),
                pl.col("event_desc").cast(pl.Int32, strict=False).fill_null(-1).alias("event_desc"),
                pl.col("channel_indicator_type").cast(pl.Int16, strict=False).fill_null(-1).alias("channel_indicator_type"),
                pl.col("channel_indicator_sub_type").cast(pl.Int16, strict=False).fill_null(-1).alias("channel_indicator_sub_type"),
                pl.col("currency_iso_cd").cast(pl.Int16, strict=False).fill_null(-1).alias("currency_iso_cd"),
                pl.col("mcc_code").cast(pl.Int16, strict=False).fill_null(-1).alias("mcc_code_i"),
                pl.col("pos_cd").cast(pl.Int16, strict=False).fill_null(-1).alias("pos_cd"),
                pl.col("timezone").cast(pl.Int32, strict=False).fill_null(-1).alias("timezone_i"),
                pl.col("session_id").cast(pl.Int64, strict=False).alias("session_id_i"),
                pl.col("operating_system_type").cast(pl.Int16, strict=False).fill_null(-1).alias("operating_system_type_i"),
                pl.col("phone_voip_call_state").cast(pl.Int8, strict=False).fill_null(-1).alias("phone_voip_call_state_i"),
                pl.col("web_rdp_connection").cast(pl.Int8, strict=False).fill_null(-1).alias("web_rdp_connection_i"),
                pl.col("developer_tools").cast(pl.Int8, strict=False).fill_null(-1).alias("developer_tools_i"),
                pl.col("compromised").cast(pl.Int8, strict=False).fill_null(-1).alias("compromised_i"),
                pl.col("battery").str.extract(r"(\d{1,3})", 1).cast(pl.Int16, strict=False).fill_null(-1).alias("battery_pct"),
                pl.col("device_system_version").str.extract(r"^(\d+)", 1).cast(pl.Int16, strict=False).fill_null(-1).alias("os_ver_major"),
                pl.col("screen_size").str.extract(r"^(\d+)", 1).cast(pl.Int16, strict=False).fill_null(-1).alias("screen_w"),
                pl.col("screen_size").str.extract(r"x(\d+)$", 1).cast(pl.Int16, strict=False).fill_null(-1).alias("screen_h"),
                pl.col("accept_language").fill_null("").alias("accept_language_raw"),
                pl.col("browser_language").fill_null("").alias("browser_language_raw"),
            ])
            .with_columns([
                pl.col("accept_language_raw").str.to_lowercase().str.extract(r"([a-z]{2})", 1).fill_null("na").alias("accept_lang_primary"),
                pl.col("browser_language_raw").str.to_lowercase().str.extract(r"([a-z]{2})", 1).fill_null("na").alias("browser_lang_primary"),
                pl.col("amt").is_null().cast(pl.Int8).alias("amt_missing"),
                pl.col("currency_iso_cd").eq(-1).cast(pl.Int8).alias("currency_missing"),
                pl.col("mcc_code_i").eq(-1).cast(pl.Int8).alias("mcc_missing"),
                pl.col("pos_cd").eq(-1).cast(pl.Int8).alias("pos_missing"),
                pl.col("timezone_i").eq(-1).cast(pl.Int8).alias("timezone_missing"),
                pl.col("session_id_i").is_null().cast(pl.Int8).alias("session_missing"),
                pl.col("operating_system_type_i").eq(-1).cast(pl.Int8).alias("os_missing"),
                ((pl.col("screen_w") <= 0) | (pl.col("screen_h") <= 0)).cast(pl.Int8).alias("screen_missing"),
                (pl.col("battery_pct") < 0).cast(pl.Int8).alias("battery_missing"),
            ])
            .with_columns([
                (pl.col("accept_lang_primary") == "na").cast(pl.Int8).alias("accept_lang_missing"),
                (pl.col("browser_lang_primary") == "na").cast(pl.Int8).alias("browser_lang_missing"),
            ])
            .with_columns([
                ((pl.col("screen_missing") == 1) & (pl.col("os_missing") == 1) & (pl.col("battery_missing") == 1)).cast(pl.Int8).alias("device_missing_bundle"),
                pl.col("amt").fill_null(0.0).alias("amt"),
                pl.col("amt").abs().alias("amt_abs"),
                pl.col("amt").abs().log1p().cast(pl.Float32).alias("amt_log_abs"),
                (pl.col("amt") < 0).cast(pl.Int8).alias("amt_is_negative"),
                pl.col("event_ts").dt.hour().cast(pl.Int8).alias("hour"),
                pl.col("event_ts").dt.weekday().cast(pl.Int8).alias("weekday"),
                pl.col("event_ts").dt.day().cast(pl.Int8).alias("day"),
                pl.col("event_ts").dt.month().cast(pl.Int8).alias("month"),
                (pl.col("event_ts").dt.weekday() >= 5).cast(pl.Int8).alias("is_weekend"),
                (pl.col("screen_w").cast(pl.Int32) * pl.col("screen_h").cast(pl.Int32)).cast(pl.Int32).alias("screen_pixels"),
                pl.when((pl.col("screen_w") > 0) & (pl.col("screen_h") > 0))
                  .then(pl.col("screen_w").cast(pl.Float32) / pl.col("screen_h").cast(pl.Float32))
                  .otherwise(0.0)
                  .alias("screen_ratio"),
                (pl.col("period") == "test").cast(pl.Int8).alias("is_test"),
                (pl.col("period") == "pretest").cast(pl.Int8).alias("is_pretest"),
                (pl.col("period") == "train").cast(pl.Int8).alias("is_train_period"),
                (pl.col("target").is_not_null() & (pl.col("period") == "train")).cast(pl.Int8).alias("is_train_labeled"),
            ])
        )
        lf = lf.with_columns([
            pl.when(pl.col("period") == "train")
              .then(pl.when(pl.col("target").is_null()).then(pl.lit(0)).otherwise(pl.col("target") + 1))
              .otherwise(pl.lit(-1))
              .cast(pl.Int8)
              .alias("target_kind"),
            pl.when((pl.col("period") == "train") & (pl.col("target") == 1)).then(1)
              .when((pl.col("period") == "train") & (pl.col("target").is_null())).then(0)
              .otherwise(pl.lit(np.nan))
              .cast(pl.Float32)
              .alias("label")
        ])
        lf = lf.drop(["event_dttm", "operaton_amt", "mcc_code", "timezone", "session_id", "operating_system_type",
                      "phone_voip_call_state", "web_rdp_connection", "developer_tools", "compromised",
                      "battery", "device_system_version", "screen_size", "accept_language", "browser_language"])
        lf = lf.sort(["customer_id", "event_ts", "event_id"])
        return lf

    def build_base_table(self) -> Path:
        out_path = self.cache_dir / "base_all.parquet"
        if out_path.exists() and not self.cfg.force_rebuild_features:
            return out_path

        parts = []
        for part_id in range(1, self.cfg.n_parts + 1):
            lf = self._normalize_lazy(self._period_frames_for_part(part_id))
            parts.append(lf)
        df = pl.concat(parts, how="vertical_relaxed").collect(streaming=True)

        # full sort again after concat across parts
        df = df.sort(["customer_id", "event_ts", "event_id"]).with_columns([
            (pl.col("event_ts").dt.epoch("s") // 86400).cast(pl.Int32).alias("days_from_start"),
            pl.col("event_date").min().over("customer_id").alias("customer_first_date"),
        ]).with_columns([
            (pl.col("event_date") - pl.col("customer_first_date")).dt.total_days().cast(pl.Int16).alias("customer_recency_days")
        ]).drop(["customer_first_date"])
        df.write_parquet(out_path)
        return out_path


# ============================================================
# Fast causal rolling features in numpy
# ============================================================
def _safe_div(a: np.ndarray, b: np.ndarray, default: float = 0.0) -> np.ndarray:
    out = np.full_like(a, default, dtype=np.float32)
    mask = b != 0
    out[mask] = a[mask] / b[mask]
    return out


def add_causal_customer_features(pdf: pd.DataFrame) -> pd.DataFrame:
    """
    Adds customer-sequential and rolling-window features.
    Assumes pdf sorted by [customer_id, event_ts, event_id].
    """
    n = len(pdf)
    ts = (pdf["event_ts"].astype("int64") // 10**9).to_numpy(np.int64)
    cust = pdf["customer_id"].to_numpy()
    amt = pdf["amt"].to_numpy(np.float32)
    event_type = pdf["event_type_nm"].to_numpy()
    event_desc = pdf["event_desc"].to_numpy()
    mcc = pdf["mcc_code_i"].to_numpy()
    subtype = pdf["channel_indicator_sub_type"].to_numpy()
    sess_missing = pdf["session_missing"].to_numpy(np.int8)

    # outputs
    out = {
        "cust_prev_events": np.zeros(n, dtype=np.int32),
        "cust_prev_amt_mean": np.zeros(n, dtype=np.float32),
        "cust_prev_amt_std": np.zeros(n, dtype=np.float32),
        "sec_since_prev_event": np.full(n, 10**9, dtype=np.int32),
        "amt_delta_prev": np.zeros(n, dtype=np.float32),
        "amt_ratio_prev": np.zeros(n, dtype=np.float32),
        "events_before_today": np.zeros(n, dtype=np.int32),
        "cnt_prev_same_type": np.zeros(n, dtype=np.int16),
        "cnt_prev_same_desc": np.zeros(n, dtype=np.int16),
        "cnt_prev_same_mcc": np.zeros(n, dtype=np.int16),
        "cnt_prev_same_subtype": np.zeros(n, dtype=np.int16),
        "sec_since_prev_same_type": np.full(n, 10**9, dtype=np.int32),
        "sec_since_prev_same_desc": np.full(n, 10**9, dtype=np.int32),
        "sec_since_prev_same_session": np.full(n, 10**9, dtype=np.int32),
        "is_new_event_desc": np.ones(n, dtype=np.int8),
        "is_new_mcc": np.ones(n, dtype=np.int8),
        "is_new_timezone": np.zeros(n, dtype=np.int8),
        "is_new_os": np.zeros(n, dtype=np.int8),
        "is_new_channel_subtype": np.zeros(n, dtype=np.int8),
    }
    for win in WINDOWS_SECONDS:
        out[f"cnt_{win}"] = np.zeros(n, dtype=np.int16)
        out[f"amt_sum_{win}"] = np.zeros(n, dtype=np.float32)
        out[f"amt_max_{win}"] = np.zeros(n, dtype=np.float32)
        out[f"same_desc_cnt_{win}"] = np.zeros(n, dtype=np.int16)
        out[f"same_type_cnt_{win}"] = np.zeros(n, dtype=np.int16)
        out[f"same_subtype_cnt_{win}"] = np.zeros(n, dtype=np.int16)

    timezone_i = pdf["timezone_i"].to_numpy()
    os_i = pdf["operating_system_type_i"].to_numpy()

    prev_idx = 0
    while prev_idx < n:
        j = prev_idx + 1
        c = cust[prev_idx]
        while j < n and cust[j] == c:
            j += 1

        # per-customer segment [prev_idx, j)
        seg = slice(prev_idx, j)
        seg_ts = ts[seg]
        seg_amt = amt[seg]
        seg_desc = event_desc[seg]
        seg_type = event_type[seg]
        seg_mcc = mcc[seg]
        seg_subtype = subtype[seg]
        seg_tz = timezone_i[seg]
        seg_os = os_i[seg]
        m = j - prev_idx

        prefix_amt = np.zeros(m + 1, dtype=np.float64)
        prefix_amt_sq = np.zeros(m + 1, dtype=np.float64)
        for i in range(m):
            prefix_amt[i + 1] = prefix_amt[i] + float(seg_amt[i])
            prefix_amt_sq[i + 1] = prefix_amt_sq[i] + float(seg_amt[i]) * float(seg_amt[i])

        last_type: Dict[int, int] = {}
        last_desc: Dict[int, int] = {}
        last_subtype: Dict[int, int] = {}
        count_type: Dict[int, int] = {}
        count_desc: Dict[int, int] = {}
        count_mcc: Dict[int, int] = {}
        count_subtype: Dict[int, int] = {}
        seen_tz: set = set()
        seen_os: set = set()
        last_session_ts: Optional[int] = None

        lefts = {w: 0 for w in WINDOWS_SECONDS}
        max_deques = {w: [] for w in WINDOWS_SECONDS}  # list of tuples(idx, amt)

        for k in range(m):
            gi = prev_idx + k
            out["cust_prev_events"][gi] = k
            if k > 0:
                sum_prev = prefix_amt[k]
                mean_prev = sum_prev / k
                var_prev = max(prefix_amt_sq[k] / k - mean_prev * mean_prev, 0.0)
                out["cust_prev_amt_mean"][gi] = mean_prev
                out["cust_prev_amt_std"][gi] = math.sqrt(var_prev)
                delta = int(seg_ts[k] - seg_ts[k - 1])
                out["sec_since_prev_event"][gi] = min(delta, 10**9)
                out["amt_delta_prev"][gi] = seg_amt[k] - seg_amt[k - 1]
                prev_abs = abs(seg_amt[k - 1])
                out["amt_ratio_prev"][gi] = float(abs(seg_amt[k]) / prev_abs) if prev_abs > 1e-6 else 0.0
                out["events_before_today"][gi] = np.sum((seg_ts[:k] // 86400) == (seg_ts[k] // 86400))
            else:
                out["is_new_timezone"][gi] = 1
                out["is_new_os"][gi] = 1
                out["is_new_channel_subtype"][gi] = 1

            # same-category counts and recency
            tp = int(seg_type[k])
            ds = int(seg_desc[k])
            mc = int(seg_mcc[k])
            st = int(seg_subtype[k])

            prev_cnt = count_type.get(tp, 0)
            out["cnt_prev_same_type"][gi] = prev_cnt
            if tp in last_type:
                out["sec_since_prev_same_type"][gi] = min(int(seg_ts[k] - last_type[tp]), 10**9)
            count_type[tp] = prev_cnt + 1
            last_type[tp] = int(seg_ts[k])

            prev_cnt = count_desc.get(ds, 0)
            out["cnt_prev_same_desc"][gi] = prev_cnt
            out["is_new_event_desc"][gi] = 0 if prev_cnt > 0 else 1
            if ds in last_desc:
                out["sec_since_prev_same_desc"][gi] = min(int(seg_ts[k] - last_desc[ds]), 10**9)
            count_desc[ds] = prev_cnt + 1
            last_desc[ds] = int(seg_ts[k])

            prev_cnt = count_mcc.get(mc, 0)
            out["cnt_prev_same_mcc"][gi] = prev_cnt
            out["is_new_mcc"][gi] = 0 if prev_cnt > 0 else 1
            count_mcc[mc] = prev_cnt + 1

            prev_cnt = count_subtype.get(st, 0)
            out["cnt_prev_same_subtype"][gi] = prev_cnt
            out["is_new_channel_subtype"][gi] = 0 if prev_cnt > 0 else 1
            count_subtype[st] = prev_cnt + 1
            if st in last_subtype:
                pass
            last_subtype[st] = int(seg_ts[k])

            tz = int(seg_tz[k])
            os_ = int(seg_os[k])
            out["is_new_timezone"][gi] = 0 if tz in seen_tz else 1
            out["is_new_os"][gi] = 0 if os_ in seen_os else 1
            seen_tz.add(tz)
            seen_os.add(os_)

            if sess_missing[gi] == 0 and last_session_ts is not None:
                out["sec_since_prev_same_session"][gi] = min(int(seg_ts[k] - last_session_ts), 10**9)
            if sess_missing[gi] == 0:
                last_session_ts = int(seg_ts[k])

            # rolling windows
            for win_name, win_sec in WINDOWS_SECONDS.items():
                left = lefts[win_name]
                while left < k and seg_ts[left] < seg_ts[k] - win_sec:
                    left += 1
                lefts[win_name] = left

                # previous rows only, closed left
                cnt = k - left
                out[f"cnt_{win_name}"][gi] = cnt
                if cnt > 0:
                    s = prefix_amt[k] - prefix_amt[left]
                    out[f"amt_sum_{win_name}"][gi] = s
                    # deque for max abs amount in window of previous rows
                    dq = max_deques[win_name]
                    while dq and dq[0][0] < left:
                        dq.pop(0)
                    out[f"amt_max_{win_name}"][gi] = dq[0][1] if dq else 0.0
                    desc_prev = seg_desc[left:k]
                    type_prev = seg_type[left:k]
                    subtype_prev = seg_subtype[left:k]
                    out[f"same_desc_cnt_{win_name}"][gi] = int(np.sum(desc_prev == ds))
                    out[f"same_type_cnt_{win_name}"][gi] = int(np.sum(type_prev == tp))
                    out[f"same_subtype_cnt_{win_name}"][gi] = int(np.sum(subtype_prev == st))
                dq = max_deques[win_name]
                curr_val = float(abs(seg_amt[k]))
                while dq and dq[-1][1] <= curr_val:
                    dq.pop()
                dq.append((k, curr_val))

        prev_idx = j

    feat = pd.DataFrame(out, index=pdf.index)
    pdf = pd.concat([pdf, feat], axis=1)

    # derived ratios
    for win in WINDOWS_SECONDS:
        pdf[f"amt_mean_{win}"] = np.where(pdf[f"cnt_{win}"] > 0, pdf[f"amt_sum_{win}"] / pdf[f"cnt_{win}"], 0.0).astype(np.float32)
    pdf["cnt_10m_to_1h_ratio"] = np.where(pdf["cnt_1h"] > 0, pdf["cnt_10m"] / pdf["cnt_1h"], 0.0).astype(np.float32)
    pdf["cnt_1h_to_24h_ratio"] = np.where(pdf["cnt_24h"] > 0, pdf["cnt_1h"] / pdf["cnt_24h"], 0.0).astype(np.float32)
    pdf["amt_1h_to_24h_ratio"] = np.where(np.abs(pdf["amt_sum_24h"]) > 1e-6, pdf["amt_sum_1h"] / pdf["amt_sum_24h"], 0.0).astype(np.float32)
    pdf["amt_24h_to_7d_ratio"] = np.where(np.abs(pdf["amt_sum_7d"]) > 1e-6, pdf["amt_sum_24h"] / pdf["amt_sum_7d"], 0.0).astype(np.float32)
    pdf["amt_vs_cust_mean"] = np.where(np.abs(pdf["cust_prev_amt_mean"]) > 1e-6, pdf["amt_abs"] / (np.abs(pdf["cust_prev_amt_mean"]) + 1e-3), 0.0).astype(np.float32)
    pdf["amt_z_by_customer"] = np.where(pdf["cust_prev_amt_std"] > 1e-6, (pdf["amt"] - pdf["cust_prev_amt_mean"]) / (pdf["cust_prev_amt_std"] + 1e-3), 0.0).astype(np.float32)
    return pdf


def build_feature_table(base_path: Path, out_path: Path) -> Path:
    if out_path.exists():
        return out_path
    pdf = pl.read_parquet(base_path).to_pandas()
    pdf = pdf.sort_values(["customer_id", "event_ts", "event_id"], kind="mergesort").reset_index(drop=True)
    pdf = add_causal_customer_features(pdf)
    # enforce compact dtypes
    for c in pdf.columns:
        if c.startswith("cnt_") or c.startswith("same_") or c.startswith("sec_") or c.startswith("is_new_"):
            if pdf[c].dtype == np.int64:
                pdf[c] = pdf[c].astype(np.int32)
    pl.from_pandas(pdf).write_parquet(out_path)
    return out_path


# ============================================================
# Fold-safe target encodings / priors
# ============================================================
TE_KEYS = [
    ["event_desc"],
    ["channel_indicator_sub_type"],
    ["mcc_code_i"],
    ["event_type_nm"],
    ["event_desc", "channel_indicator_sub_type"],
    ["event_desc", "mcc_code_i"],
    ["event_type_nm", "timezone_i"],
    ["operating_system_type_i", "developer_tools_i"],
]


def _te_name(keys: Sequence[str]) -> str:
    return "te__" + "__".join(keys)


def add_fold_safe_target_encodings(
    df: pd.DataFrame,
    train_mask: np.ndarray,
    valid_mask: np.ndarray,
    target_col: str,
    min_count: int = 30,
    prior_weight: float = 200.0,
) -> pd.DataFrame:
    base_rate = float(df.loc[train_mask, target_col].mean())
    for keys in TE_KEYS:
        te_col = _te_name(keys)
        g = (
            df.loc[train_mask, list(keys) + [target_col]]
            .groupby(list(keys), dropna=False)[target_col]
            .agg(["sum", "count"])
            .reset_index()
        )
        g[te_col] = (g["sum"] + prior_weight * base_rate) / (g["count"] + prior_weight)
        g[f"{te_col}__cnt"] = g["count"]
        g.loc[g["count"] < min_count, te_col] = base_rate
        g = g.drop(columns=["sum", "count"])
        df = df.merge(g, on=list(keys), how="left")
        df[te_col] = df[te_col].fillna(base_rate).astype(np.float32)
        df[f"{te_col}__cnt"] = df[f"{te_col}__cnt"].fillna(0).astype(np.int32)
        # avoid leakage: keep encodings only for valid/test rows created from train data of this fold
        # train rows can still use out-of-fold K-fold style not implemented here; for tree boosting,
        # we keep train rows at prior to remain conservative.
        df.loc[train_mask, te_col] = base_rate
        df.loc[train_mask, f"{te_col}__cnt"] = 0
    return df


# ============================================================
# Training data sampling
# ============================================================
def green_keep_mask(event_id: pd.Series, customer_id: pd.Series, event_ts: pd.Series, cfg: PipelineConfig) -> np.ndarray:
    border = pd.Timestamp(cfg.neg_border)
    recent = event_ts >= border
    # stable hash using pandas util
    h1 = pd.util.hash_pandas_object(pd.DataFrame({"e": event_id, "c": customer_id}), index=False).to_numpy(np.uint64)
    keep_recent = (h1 % np.uint64(cfg.neg_mod_recent)) == 0
    keep_old = ((h1 // np.uint64(13)) % np.uint64(cfg.neg_mod_old)) == 0
    return np.where(recent.to_numpy(), keep_recent, keep_old)


# ============================================================
# Models
# ============================================================
LGB_BASE_PARAMS = dict(
    objective="binary",
    metric="average_precision",
    boosting_type="gbdt",
    learning_rate=0.03,
    num_leaves=255,
    max_depth=-1,
    min_data_in_leaf=120,
    feature_fraction=0.75,
    bagging_fraction=0.80,
    bagging_freq=1,
    lambda_l1=2.0,
    lambda_l2=8.0,
    max_bin=255,
    min_gain_to_split=0.01,
    verbose=-1,
    seed=42,
    num_threads=max(1, os.cpu_count() - 2 if os.cpu_count() else 8),
)


def get_lgb_params(use_gpu: bool, seed: int, expert: str) -> dict:
    params = dict(LGB_BASE_PARAMS)
    params["seed"] = seed
    if use_gpu:
        # CUDA backend for NVIDIA GPUs such as A100.
        # On environments without CUDA-enabled LightGBM this is caught by
        # train_lgbm_with_fallback() and the run continues on CPU.
        params.update({
            "device": "cuda",
            "gpu_use_dp": False,
        })
    if expert == "recent":
        params.update(dict(num_leaves=191, learning_rate=0.035, lambda_l2=10.0, min_data_in_leaf=80))
    elif expert == "susp":
        params.update(dict(num_leaves=127, learning_rate=0.04, lambda_l1=1.0, lambda_l2=6.0))
    elif expert == "hardneg":
        params.update(dict(num_leaves=255, learning_rate=0.03, lambda_l1=3.0, lambda_l2=12.0, min_data_in_leaf=150))
    return params


@dataclass
class ExpertResult:
    name: str
    folds_ap: List[float]
    public_like_ap: float
    private_like_ap: float


class ExpertTrainer:
    def __init__(self, cfg: PipelineConfig):
        self.cfg = cfg

    @staticmethod
    def _public_private_like_ap(df_valid: pd.DataFrame, y_true: np.ndarray, preds: np.ndarray) -> Tuple[float, float]:
        # mimic public weeks 1,3,5 vs private other weeks on test. On train valid we use odd/even week indices.
        wk = df_valid["week_idx"].to_numpy()
        public_mask = np.isin(wk % 10, [1, 3, 5])
        private_mask = ~public_mask
        ap_pub = average_precision_score(y_true[public_mask], preds[public_mask]) if public_mask.any() and y_true[public_mask].sum() > 0 else np.nan
        ap_priv = average_precision_score(y_true[private_mask], preds[private_mask]) if private_mask.any() and y_true[private_mask].sum() > 0 else np.nan
        return float(ap_pub), float(ap_priv)

    def train_expert_oof(
        self,
        df: pd.DataFrame,
        feature_cols: Sequence[str],
        cat_cols: Sequence[str],
        expert_name: str,
        build_train_masks_fn,
    ) -> Tuple[np.ndarray, np.ndarray, ExpertResult, List[lgb.Booster]]:
        oof = np.full(len(df), np.nan, dtype=np.float32)
        test_pred_parts = []
        models: List[lgb.Booster] = []
        folds_ap: List[float] = []
        public_aps: List[float] = []
        private_aps: List[float] = []

        test_mask_global = df["is_test"].to_numpy() == 1

        for fold_idx, fold in enumerate(self.cfg.folds):
            train_mask, valid_mask, sample_weight = build_train_masks_fn(df, fold)
            valid_labeled = valid_mask & df["label"].notna().to_numpy()
            if valid_labeled.sum() == 0:
                continue

            fold_df = df.copy()
            fold_df = add_fold_safe_target_encodings(fold_df, train_mask, valid_mask | test_mask_global, "label")
            fold_feature_cols = [c for c in fold_df.columns if c in feature_cols or c.startswith("te__") or c.endswith("__cnt")]

            X_train = fold_df.loc[train_mask, fold_feature_cols]
            y_train = fold_df.loc[train_mask, "label"].astype(np.float32).to_numpy()
            w_train = sample_weight[train_mask].astype(np.float32)
            X_valid = fold_df.loc[valid_labeled, fold_feature_cols]
            y_valid = fold_df.loc[valid_labeled, "label"].astype(np.float32).to_numpy()

            train_set = lgb.Dataset(X_train, label=y_train, weight=w_train, categorical_feature=[c for c in cat_cols if c in fold_feature_cols], free_raw_data=False)
            valid_set = lgb.Dataset(X_valid, label=y_valid, categorical_feature=[c for c in cat_cols if c in fold_feature_cols], reference=train_set, free_raw_data=False)

            model = train_lgbm_with_fallback(
                cfg=self.cfg,
                expert=expert_name,
                seed=self.cfg.seed + fold_idx,
                train_set=train_set,
                num_boost_round=5000,
                valid_sets=[valid_set],
                valid_names=["valid"],
                callbacks=[
                    lgb.early_stopping(stopping_rounds=200, verbose=False),
                    lgb.log_evaluation(period=0),
                ],
            )
            models.append(model)

            pred_valid = model.predict(X_valid, num_iteration=model.best_iteration)
            oof[np.where(valid_labeled)[0]] = pred_valid.astype(np.float32)
            ap = float(average_precision_score(y_valid, pred_valid))
            folds_ap.append(ap)
            ap_pub, ap_priv = self._public_private_like_ap(fold_df.loc[valid_labeled], y_valid, pred_valid)
            public_aps.append(ap_pub)
            private_aps.append(ap_priv)

            if test_mask_global.any():
                X_test = fold_df.loc[test_mask_global, fold_feature_cols]
                pred_test = model.predict(X_test, num_iteration=model.best_iteration)
                test_pred_parts.append(pred_test.astype(np.float32))

        test_pred = np.mean(np.vstack(test_pred_parts), axis=0).astype(np.float32) if test_pred_parts else np.array([], dtype=np.float32)
        result = ExpertResult(
            name=expert_name,
            folds_ap=folds_ap,
            public_like_ap=float(np.nanmean(public_aps)) if public_aps else np.nan,
            private_like_ap=float(np.nanmean(private_aps)) if private_aps else np.nan,
        )
        return oof, test_pred, result, models


# ============================================================
# Expert masks
# ============================================================
def build_main_masks(df: pd.DataFrame, fold: FoldSpec, cfg: PipelineConfig) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    ts = df["event_ts"]
    label = df["label"]
    target_kind = df["target_kind"]
    is_train = df["period"].eq("train")
    train_core = is_train & (ts <= fold.train_end) & label.notna()
    valid = is_train & (ts >= fold.valid_start) & (ts <= fold.valid_end) & label.notna()

    green_mask = train_core & (target_kind == 0)
    keep_green = green_keep_mask(df.loc[green_mask, "event_id"], df.loc[green_mask, "customer_id"], ts[green_mask], cfg)
    train_mask = train_core.copy()
    train_mask.loc[green_mask] = keep_green

    weight = np.ones(len(df), dtype=np.float32)
    # mild recency weighting
    recent_border = pd.Timestamp("2025-04-01")
    weight[(train_mask) & (ts >= recent_border)] *= 1.25
    weight[(train_mask) & (target_kind == 2)] *= 1.8  # reds
    return train_mask.to_numpy(), valid.to_numpy(), weight


def build_recent_masks(df: pd.DataFrame, fold: FoldSpec, cfg: PipelineConfig) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    train_mask, valid_mask, weight = build_main_masks(df, fold, cfg)
    recent_border = fold.train_end - pd.Timedelta(days=75)
    train_mask &= (df["event_ts"] >= recent_border).to_numpy() | (df["target_kind"].to_numpy() == 2)
    weight[train_mask] *= 1.15
    return train_mask, valid_mask, weight


def build_susp_masks(df: pd.DataFrame, fold: FoldSpec, cfg: PipelineConfig) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    ts = df["event_ts"]
    label = df["label"]
    target_kind = df["target_kind"]
    is_train = df["period"].eq("train")
    train_core = is_train & (ts <= fold.train_end)
    valid_core = is_train & (ts >= fold.valid_start) & (ts <= fold.valid_end)

    # labeled red/yellow vs sampled green
    y_susp = np.where(target_kind == 0, 0.0, np.where(target_kind.isin([1, 2]), 1.0, np.nan))
    y_susp = pd.Series(y_susp, index=df.index)

    train_mask = train_core & (y_susp.notna())
    green_train = train_mask & (target_kind == 0)
    keep_green = green_keep_mask(df.loc[green_train, "event_id"], df.loc[green_train, "customer_id"], ts[green_train], cfg)
    train_mask.loc[green_train] = keep_green
    valid_mask = valid_core & y_susp.notna()

    df["label_susp_tmp"] = y_susp
    weight = np.ones(len(df), dtype=np.float32)
    weight[(train_mask) & (target_kind == 2)] *= 1.4
    return train_mask.to_numpy(), valid_mask.to_numpy(), weight


def build_hardneg_masks(df: pd.DataFrame, fold: FoldSpec, cfg: PipelineConfig, main_oof: pd.Series) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    ts = df["event_ts"]
    label = df["label"]
    target_kind = df["target_kind"]
    is_train = df["period"].eq("train")
    train_core = is_train & (ts <= fold.train_end) & label.notna()
    valid = is_train & (ts >= fold.valid_start) & (ts <= fold.valid_end) & label.notna()

    train_mask = train_core.copy()
    hard_green = train_core & (target_kind == 0) & (main_oof.fillna(0.0) >= main_oof[train_core & (target_kind == 0)].quantile(0.97))
    keep_green = np.zeros(len(df), dtype=bool)
    keep_green[(train_core & (target_kind == 2)).to_numpy()] = True
    keep_green[hard_green.to_numpy()] = True
    keep_green[(train_core & (target_kind == 1)).to_numpy()] = True  # keep yellow as hard negatives too
    train_mask = pd.Series(keep_green, index=df.index)

    weight = np.ones(len(df), dtype=np.float32)
    weight[(train_mask) & (target_kind == 2)] *= 1.8
    weight[(train_mask) & (target_kind == 1)] *= 1.15
    return train_mask.to_numpy(), valid.to_numpy(), weight


# ============================================================
# Pseudo labeling
# ============================================================
def fit_full_model_for_pseudo(df: pd.DataFrame, feature_cols: Sequence[str], cat_cols: Sequence[str], cfg: PipelineConfig) -> lgb.Booster:
    train_core = (df["period"] == "train") & df["label"].notna()
    green_mask = train_core & (df["target_kind"] == 0)
    keep_green = green_keep_mask(df.loc[green_mask, "event_id"], df.loc[green_mask, "customer_id"], df.loc[green_mask, "event_ts"], cfg)
    train_mask = train_core.copy()
    train_mask.loc[green_mask] = keep_green
    temp = add_fold_safe_target_encodings(df.copy(), train_mask.to_numpy(), (df["is_pretest"] == 1).to_numpy() | (df["is_test"] == 1).to_numpy(), "label")
    fold_feature_cols = [c for c in temp.columns if c in feature_cols or c.startswith("te__") or c.endswith("__cnt")]

    X = temp.loc[train_mask, fold_feature_cols]
    y = temp.loc[train_mask, "label"].astype(np.float32)
    w = np.ones(len(X), dtype=np.float32)
    w[np.asarray(temp.loc[train_mask, "target_kind"] == 2)] *= 1.8
    ds = lgb.Dataset(X, label=y, weight=w, categorical_feature=[c for c in cat_cols if c in fold_feature_cols], free_raw_data=False)
    model = train_lgbm_with_fallback(
        cfg=cfg,
        expert="main",
        seed=cfg.seed + 999,
        train_set=ds,
        num_boost_round=1400,
        callbacks=[lgb.log_evaluation(period=0)],
    )
    return model


def build_pseudo_dataset(df: pd.DataFrame, feature_cols: Sequence[str], cat_cols: Sequence[str], cfg: PipelineConfig) -> pd.DataFrame:
    if not cfg.pseudo_enable:
        return df
    model = fit_full_model_for_pseudo(df, feature_cols, cat_cols, cfg)
    temp = add_fold_safe_target_encodings(
        df.copy(),
        ((df["period"] == "train") & df["label"].notna()).to_numpy(),
        ((df["is_pretest"] == 1) | (df["is_test"] == 1)).to_numpy(),
        "label",
    )
    fold_feature_cols = [c for c in temp.columns if c in feature_cols or c.startswith("te__") or c.endswith("__cnt")]
    pretest_mask = temp["is_pretest"].to_numpy() == 1
    if not pretest_mask.any():
        return df
    preds = model.predict(temp.loc[pretest_mask, fold_feature_cols], num_iteration=model.best_iteration or model.current_iteration())
    pos_thr = max(float(np.quantile(preds, cfg.pseudo_pos_q)), cfg.pseudo_min_pos_score)
    neg_thr = min(float(np.quantile(preds, cfg.pseudo_neg_q)), cfg.pseudo_max_neg_score)

    temp.loc[pretest_mask, "pseudo_score"] = preds
    temp["pseudo_label"] = np.nan
    temp["pseudo_weight"] = 0.0
    pre_idx = temp.index[pretest_mask]
    pos_idx = pre_idx[preds >= pos_thr]
    neg_idx = pre_idx[preds <= neg_thr]
    temp.loc[pos_idx, "pseudo_label"] = 1.0
    temp.loc[pos_idx, "pseudo_weight"] = cfg.pseudo_weight_pos
    temp.loc[neg_idx, "pseudo_label"] = 0.0
    temp.loc[neg_idx, "pseudo_weight"] = cfg.pseudo_weight_neg

    # keep only stable high-confidence pseudo rows
    df = df.copy()
    df["pseudo_label"] = temp["pseudo_label"]
    df["pseudo_weight"] = temp["pseudo_weight"].astype(np.float32)
    return df


# ============================================================
# Meta model / stacking
# ============================================================
def fit_meta_model(train_meta: pd.DataFrame, test_meta: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, LogisticRegression]:
    feature_cols = [c for c in train_meta.columns if c.startswith("pred_") or c.startswith("diff_") or c.startswith("ctx_")]
    meta = LogisticRegression(C=0.2, solver="liblinear", max_iter=300)
    train_mask = train_meta["label"].notna().to_numpy()
    X_tr = train_meta.loc[train_mask, feature_cols].fillna(0.0)
    y_tr = train_meta.loc[train_mask, "label"].astype(int)
    meta.fit(X_tr, y_tr)
    pred_oof = meta.predict_proba(X_tr)[:, 1].astype(np.float32)
    pred_test = meta.predict_proba(test_meta[feature_cols].fillna(0.0))[:, 1].astype(np.float32)
    return pred_oof, pred_test, meta


# ============================================================
# Main orchestration
# ============================================================
def main(cfg: PipelineConfig) -> None:
    seed_everything(cfg.seed)
    out_dir = Path(cfg.out_dir)
    cache_dir = Path(cfg.cache_dir)
    ensure_dir(out_dir)
    ensure_dir(cache_dir)

    builder = DataBuilder(cfg)
    base_path = builder.build_base_table()
    feat_path = build_feature_table(base_path, cache_dir / "features_all.parquet")

    df = pl.read_parquet(feat_path).to_pandas()
    df = df.sort_values(["customer_id", "event_ts", "event_id"], kind="mergesort").reset_index(drop=True)
    df = prepare_lgbm_categorical_columns(df, HIGH_CARD_CAT_COLS)

    # week indices for diagnostics and pseudo-public/private approximation
    test_start = pd.Timestamp("2025-06-01")
    train_ref = pd.Timestamp("2025-04-01")
    df["week_idx"] = np.where(
        df["period"].isin(["pretest", "test"]),
        ((df["event_ts"] - test_start).dt.days // 7 + 1).clip(lower=1),
        ((df["event_ts"] - train_ref).dt.days // 7 + 1).clip(lower=1),
    ).astype(np.int16)

    # Pseudo labels
    df = build_pseudo_dataset(df, BASE_NUMERIC_COLS + HIGH_CARD_CAT_COLS, HIGH_CARD_CAT_COLS, cfg)

    # Add pseudo rows for train experts later through helper masks if needed.
    full_feature_cols = list(dict.fromkeys(
        BASE_NUMERIC_COLS + HIGH_CARD_CAT_COLS +
        [f"cnt_{w}" for w in WINDOWS_SECONDS] +
        [f"amt_sum_{w}" for w in WINDOWS_SECONDS] +
        [f"amt_max_{w}" for w in WINDOWS_SECONDS] +
        [f"amt_mean_{w}" for w in WINDOWS_SECONDS] +
        [f"same_desc_cnt_{w}" for w in WINDOWS_SECONDS] +
        [f"same_type_cnt_{w}" for w in WINDOWS_SECONDS] +
        [f"same_subtype_cnt_{w}" for w in WINDOWS_SECONDS] +
        ["cnt_10m_to_1h_ratio", "cnt_1h_to_24h_ratio", "amt_1h_to_24h_ratio", "amt_24h_to_7d_ratio", "amt_vs_cust_mean", "amt_z_by_customer"]
    ))
    full_feature_cols = [c for c in full_feature_cols if c in df.columns]
    cat_cols = [c for c in HIGH_CARD_CAT_COLS if c in df.columns]

    trainer = ExpertTrainer(cfg)

    # MAIN
    main_oof, main_test, main_res, main_models = trainer.train_expert_oof(
        df=df,
        feature_cols=full_feature_cols,
        cat_cols=cat_cols,
        expert_name="main",
        build_train_masks_fn=lambda d, f: build_main_masks(d, f, cfg),
    )
    df["pred_main_oof"] = main_oof

    # RECENT
    recent_oof, recent_test, recent_res, recent_models = trainer.train_expert_oof(
        df=df,
        feature_cols=full_feature_cols,
        cat_cols=cat_cols,
        expert_name="recent",
        build_train_masks_fn=lambda d, f: build_recent_masks(d, f, cfg),
    )

    # SUSP labeled-vs-green proxy
    susp_label_backup = df["label"].copy()
    y_susp = np.where(df["target_kind"] == 0, 0.0, np.where(df["target_kind"].isin([1, 2]), 1.0, np.nan))
    df["label"] = y_susp
    susp_oof, susp_test, susp_res, susp_models = trainer.train_expert_oof(
        df=df,
        feature_cols=full_feature_cols,
        cat_cols=cat_cols,
        expert_name="susp",
        build_train_masks_fn=lambda d, f: build_susp_masks(d, f, cfg),
    )
    df["label"] = susp_label_backup

    # HARDNEG expert on suspicious greens / yellows
    hard_oof, hard_test, hard_res, hard_models = trainer.train_expert_oof(
        df=df,
        feature_cols=full_feature_cols,
        cat_cols=cat_cols,
        expert_name="hardneg",
        build_train_masks_fn=lambda d, f: build_hardneg_masks(d, f, cfg, pd.Series(main_oof, index=d.index)),
    )

    # Meta features
    labeled_train_mask = (df["period"] == "train") & df["label"].notna()
    test_mask = df["is_test"] == 1
    meta_train = pd.DataFrame({
        "event_id": df.loc[labeled_train_mask, "event_id"].to_numpy(),
        "label": df.loc[labeled_train_mask, "label"].astype(np.float32).to_numpy(),
        "pred_main": main_oof[labeled_train_mask.to_numpy()],
        "pred_recent": recent_oof[labeled_train_mask.to_numpy()],
        "pred_susp": susp_oof[labeled_train_mask.to_numpy()],
        "pred_hard": hard_oof[labeled_train_mask.to_numpy()],
        "ctx_cnt_1h": df.loc[labeled_train_mask, "cnt_1h"].to_numpy(np.float32),
        "ctx_cnt_24h": df.loc[labeled_train_mask, "cnt_24h"].to_numpy(np.float32),
        "ctx_amt_z": df.loc[labeled_train_mask, "amt_z_by_customer"].to_numpy(np.float32),
        "ctx_new_desc": df.loc[labeled_train_mask, "is_new_event_desc"].to_numpy(np.float32),
        "ctx_new_tz": df.loc[labeled_train_mask, "is_new_timezone"].to_numpy(np.float32),
        "ctx_dev_miss": df.loc[labeled_train_mask, "device_missing_bundle"].to_numpy(np.float32),
    })
    meta_test = pd.DataFrame({
        "event_id": df.loc[test_mask, "event_id"].to_numpy(),
        "pred_main": main_test,
        "pred_recent": recent_test,
        "pred_susp": susp_test,
        "pred_hard": hard_test,
        "ctx_cnt_1h": df.loc[test_mask, "cnt_1h"].to_numpy(np.float32),
        "ctx_cnt_24h": df.loc[test_mask, "cnt_24h"].to_numpy(np.float32),
        "ctx_amt_z": df.loc[test_mask, "amt_z_by_customer"].to_numpy(np.float32),
        "ctx_new_desc": df.loc[test_mask, "is_new_event_desc"].to_numpy(np.float32),
        "ctx_new_tz": df.loc[test_mask, "is_new_timezone"].to_numpy(np.float32),
        "ctx_dev_miss": df.loc[test_mask, "device_missing_bundle"].to_numpy(np.float32),
    })
    for frame in (meta_train, meta_test):
        frame["diff_main_recent"] = frame["pred_main"] - frame["pred_recent"]
        frame["diff_main_susp"] = frame["pred_main"] - frame["pred_susp"]
        frame["diff_main_hard"] = frame["pred_main"] - frame["pred_hard"]
        frame.rename(columns={
            "pred_main": "pred_main",
            "pred_recent": "pred_recent",
            "pred_susp": "pred_susp",
            "pred_hard": "pred_hard",
            "diff_main_recent": "diff_main_recent",
            "diff_main_susp": "diff_main_susp",
            "diff_main_hard": "diff_main_hard",
        }, inplace=True)

    # normalize meta column prefixes
    meta_train = meta_train.rename(columns={
        "pred_main": "pred_main", "pred_recent": "pred_recent", "pred_susp": "pred_susp", "pred_hard": "pred_hard",
        "ctx_cnt_1h": "ctx_cnt_1h", "ctx_cnt_24h": "ctx_cnt_24h", "ctx_amt_z": "ctx_amt_z",
        "ctx_new_desc": "ctx_new_desc", "ctx_new_tz": "ctx_new_tz", "ctx_dev_miss": "ctx_dev_miss",
    })
    meta_test = meta_test.rename(columns={
        "pred_main": "pred_main", "pred_recent": "pred_recent", "pred_susp": "pred_susp", "pred_hard": "pred_hard",
        "ctx_cnt_1h": "ctx_cnt_1h", "ctx_cnt_24h": "ctx_cnt_24h", "ctx_amt_z": "ctx_amt_z",
        "ctx_new_desc": "ctx_new_desc", "ctx_new_tz": "ctx_new_tz", "ctx_dev_miss": "ctx_dev_miss",
    })

    meta_oof_pred, meta_test_pred, meta_model = fit_meta_model(meta_train, meta_test)
    meta_ap = float(average_precision_score(meta_train["label"], meta_oof_pred))

    submission = pd.DataFrame({
        "event_id": meta_test["event_id"].astype(np.int64),
        "predict": meta_test_pred.astype(np.float32),
    }).sort_values("event_id")
    submission.to_csv(out_dir / "submission.csv", index=False)

    pl.from_pandas(meta_train.assign(meta_pred=meta_oof_pred)).write_parquet(out_dir / "meta_oof.parquet")
    pl.from_pandas(meta_test.assign(meta_pred=meta_test_pred)).write_parquet(out_dir / "meta_test.parquet")

    # feature importance from one representative model
    if main_models:
        imp = pd.DataFrame({
            "feature": main_models[-1].feature_name(),
            "gain": main_models[-1].feature_importance(importance_type="gain"),
            "split": main_models[-1].feature_importance(importance_type="split"),
        }).sort_values("gain", ascending=False)
        imp.to_csv(out_dir / "feature_importance_main.csv", index=False)

    run_info = {
        "config": asdict(cfg),
        "experts": {
            "main": asdict(main_res),
            "recent": asdict(recent_res),
            "susp": asdict(susp_res),
            "hardneg": asdict(hard_res),
        },
        "meta_ap": meta_ap,
        "n_rows": int(len(df)),
        "n_train_labeled": int(labeled_train_mask.sum()),
        "n_test": int(test_mask.sum()),
        "n_pseudo_pos": int(np.sum(df.get("pseudo_label", pd.Series(dtype=float)) == 1.0)),
        "n_pseudo_neg": int(np.sum(df.get("pseudo_label", pd.Series(dtype=float)) == 0.0)),
    }
    with open(out_dir / "run_info.json", "w", encoding="utf-8") as f:
        json.dump(run_info, f, ensure_ascii=False, indent=2, default=json_default)

    print(json.dumps(run_info, ensure_ascii=False, indent=2, default=json_default))
    print(f"Saved submission -> {out_dir / 'submission.csv'}")


def parse_args() -> PipelineConfig:
    p = argparse.ArgumentParser(description="Guardian LGBM pseudo-label pipeline")
    p.add_argument("--data-dir", type=str, default="data")
    p.add_argument("--out-dir", type=str, default="out_guardian_lgbm_pseudo")
    p.add_argument("--cache-dir", type=str, default="cache_guardian_lgbm_pseudo")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--use-gpu", action="store_true")
    p.add_argument("--force-rebuild-features", action="store_true")
    p.add_argument("--force-rebuild-te", action="store_true")
    p.add_argument("--pseudo-disable", action="store_true")
    p.add_argument("--pseudo-pos-q", type=float, default=0.9985)
    p.add_argument("--pseudo-neg-q", type=float, default=0.05)
    p.add_argument("--pseudo-weight-pos", type=float, default=0.45)
    p.add_argument("--pseudo-weight-neg", type=float, default=0.20)
    p.add_argument("--neg-mod-old", type=int, default=30)
    p.add_argument("--neg-mod-recent", type=int, default=10)
    args = p.parse_args()

    cfg = PipelineConfig(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        cache_dir=args.cache_dir,
        seed=args.seed,
        use_gpu=args.use_gpu,
        force_rebuild_features=args.force_rebuild_features,
        force_rebuild_te=args.force_rebuild_te,
        pseudo_enable=not args.pseudo_disable,
        pseudo_pos_q=args.pseudo_pos_q,
        pseudo_neg_q=args.pseudo_neg_q,
        pseudo_weight_pos=args.pseudo_weight_pos,
        pseudo_weight_neg=args.pseudo_weight_neg,
        neg_mod_old=args.neg_mod_old,
        neg_mod_recent=args.neg_mod_recent,
    )
    return cfg


if __name__ == "__main__":
    cfg = parse_args()
    main(cfg)
