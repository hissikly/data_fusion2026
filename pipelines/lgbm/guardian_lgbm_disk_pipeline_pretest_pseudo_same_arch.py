#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Disk-optimized LightGBM pipeline for Data Fusion Contest 2026 / Task 1 "Страж".

Key design choices
------------------
- never materializes all parts into one giant in-memory base table
- builds normalized base parquet per shard/part
- builds causal feature parquet per shard/part
- writes reduced modeling parquet per shard/part (drops PRETRAIN, samples old greens)
- loads only the reduced modeling pool into RAM for pseudo-labeling / OOF / stacking
- keeps the original stronger architecture: experts + pseudo-labeling + OOF meta model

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
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import random
import warnings
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

warnings.filterwarnings("ignore")
pl.Config.set_tbl_rows(20)
pl.Config.set_tbl_cols(200)

BASE_COLS = [
    "customer_id", "event_id", "event_dttm", "event_type_nm", "event_desc",
    "channel_indicator_type", "channel_indicator_sub_type", "operaton_amt",
    "currency_iso_cd", "mcc_code", "pos_cd", "accept_language",
    "browser_language", "timezone", "session_id", "operating_system_type",
    "battery", "device_system_version", "screen_size", "developer_tools",
    "phone_voip_call_state", "web_rdp_connection", "compromised",
]

WINDOWS_SECONDS = {
    "10m": 10 * 60,
    "1h": 60 * 60,
    "6h": 6 * 60 * 60,
    "24h": 24 * 60 * 60,
    "7d": 7 * 24 * 60 * 60,
}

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

HIGH_CARD_CAT_COLS = [
    "event_type_nm", "event_desc", "channel_indicator_type", "channel_indicator_sub_type",
    "currency_iso_cd", "mcc_code_i", "pos_cd", "timezone_i", "operating_system_type_i",
    "accept_lang_primary", "browser_lang_primary", "session_missing", "device_missing_bundle",
    "developer_tools_i", "phone_voip_call_state_i", "web_rdp_connection_i", "compromised_i",
]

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


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def atomic_write_parquet(df_or_lf, out_path: Path) -> None:
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    if tmp.exists():
        tmp.unlink()
    if isinstance(df_or_lf, pl.LazyFrame):
        try:
            df_or_lf.sink_parquet(tmp)
        except Exception:
            df_or_lf.collect(streaming=True).write_parquet(tmp)
    elif isinstance(df_or_lf, pl.DataFrame):
        df_or_lf.write_parquet(tmp)
    else:
        pl.from_pandas(df_or_lf).write_parquet(tmp)
    tmp.replace(out_path)


def json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.ndarray,)):
        return obj.tolist()
    if isinstance(obj, (pd.Timestamp,)):
        return obj.isoformat()
    raise TypeError(f"Cannot serialize {type(obj)}")


def green_keep_mask(event_id: pd.Series, customer_id: pd.Series, event_ts: pd.Series, neg_mod_old: int, neg_mod_recent: int, neg_border: pd.Timestamp) -> np.ndarray:
    recent = event_ts >= neg_border
    h = pd.util.hash_pandas_object(pd.DataFrame({"e": event_id, "c": customer_id}), index=False).to_numpy(np.uint64)
    keep_recent = (h % np.uint64(neg_mod_recent)) == 0
    keep_old = ((h // np.uint64(13)) % np.uint64(neg_mod_old)) == 0
    return np.where(recent.to_numpy(), keep_recent, keep_old)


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
    n_parts: int = 3
    force_rebuild: bool = False
    neg_mod_old: int = 30
    neg_mod_recent: int = 10
    neg_border: str = "2025-04-01 00:00:00"
    pseudo_enable: bool = True
    pseudo_pos_q: float = 0.9985
    pseudo_neg_q: float = 0.05
    pseudo_weight_pos: float = 0.45
    pseudo_weight_neg: float = 0.20
    pseudo_min_pos_score: float = 0.80
    pseudo_max_neg_score: float = 0.03
    folds: Tuple[FoldSpec, ...] = (
        FoldSpec("f1", pd.Timestamp("2025-03-31 23:59:59"), pd.Timestamp("2025-04-01"), pd.Timestamp("2025-04-15 23:59:59")),
        FoldSpec("f2", pd.Timestamp("2025-04-15 23:59:59"), pd.Timestamp("2025-04-16"), pd.Timestamp("2025-04-30 23:59:59")),
        FoldSpec("f3", pd.Timestamp("2025-04-30 23:59:59"), pd.Timestamp("2025-05-01"), pd.Timestamp("2025-05-15 23:59:59")),
        FoldSpec("f4", pd.Timestamp("2025-05-15 23:59:59"), pd.Timestamp("2025-05-16"), pd.Timestamp("2025-05-31 23:59:59")),
    )


class DataBuilder:
    def __init__(self, cfg: PipelineConfig):
        self.cfg = cfg
        self.data_dir = Path(cfg.data_dir)
        self.cache_dir = Path(cfg.cache_dir)
        ensure_dir(self.cache_dir)
        self.labels_lf = pl.scan_parquet(self.data_dir / "train_labels.parquet")
        self.base_dir = self.cache_dir / "base_parts"
        self.feat_dir = self.cache_dir / "feat_parts"
        self.model_dir = self.cache_dir / "model_parts"
        ensure_dir(self.base_dir)
        ensure_dir(self.feat_dir)
        ensure_dir(self.model_dir)

    def _period_frames_for_part(self, part_id: int) -> pl.LazyFrame:
        custs_lf = pl.scan_parquet(self.data_dir / f"pretrain_part_{part_id}.parquet").select("customer_id").unique()
        pretrain_lf = pl.scan_parquet(self.data_dir / f"pretrain_part_{part_id}.parquet").select(BASE_COLS).with_columns(pl.lit("pretrain").alias("period"))
        train_lf = pl.scan_parquet(self.data_dir / f"train_part_{part_id}.parquet").select(BASE_COLS).with_columns(pl.lit("train").alias("period"))
        pretest_lf = pl.scan_parquet(self.data_dir / "pretest.parquet").select(BASE_COLS).join(custs_lf, on="customer_id", how="inner").with_columns(pl.lit("pretest").alias("period"))
        test_lf = pl.scan_parquet(self.data_dir / "test.parquet").select(BASE_COLS).join(custs_lf, on="customer_id", how="inner").with_columns(pl.lit("test").alias("period"))
        return pl.concat([pretrain_lf, train_lf, pretest_lf, test_lf], how="vertical_relaxed")

    def _normalize_lazy(self, lf: pl.LazyFrame) -> pl.LazyFrame:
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
            .join(self.labels_lf, on="event_id", how="left")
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
                pl.col("accept_language_raw").str.to_lowercase().str.extract(r"([a-z]{2})", 1).fill_null("na").eq("na").cast(pl.Int8).alias("accept_lang_missing"),
                pl.col("browser_language_raw").str.to_lowercase().str.extract(r"([a-z]{2})", 1).fill_null("na").eq("na").cast(pl.Int8).alias("browser_lang_missing"),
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
                pl.when((pl.col("screen_w") > 0) & (pl.col("screen_h") > 0)).then(pl.col("screen_w").cast(pl.Float32) / pl.col("screen_h").cast(pl.Float32)).otherwise(0.0).alias("screen_ratio"),
                (pl.col("period") == "test").cast(pl.Int8).alias("is_test"),
                (pl.col("period") == "pretest").cast(pl.Int8).alias("is_pretest"),
                (pl.col("period") == "train").cast(pl.Int8).alias("is_train_period"),
                (pl.col("target").is_not_null() & (pl.col("period") == "train")).cast(pl.Int8).alias("is_train_labeled"),
            ])
            .with_columns([
                (pl.col("event_ts").dt.epoch("s") // 86400).cast(pl.Int32).alias("days_from_start"),
                pl.col("event_date").min().over("customer_id").alias("customer_first_date"),
            ])
            .with_columns([
                (pl.col("event_date") - pl.col("customer_first_date")).dt.total_days().cast(pl.Int16).alias("customer_recency_days"),
                pl.when(pl.col("period") == "train").then(pl.when(pl.col("target").is_null()).then(pl.lit(0)).otherwise(pl.col("target") + 1)).otherwise(pl.lit(-1)).cast(pl.Int8).alias("target_kind"),
                pl.when((pl.col("period") == "train") & (pl.col("target") == 1)).then(1)
                  .when((pl.col("period") == "train") & (pl.col("target").is_null())).then(0)
                  .otherwise(pl.lit(np.nan)).cast(pl.Float32).alias("label"),
            ])
            .drop(["customer_first_date", "event_dttm", "operaton_amt", "mcc_code", "timezone", "session_id", "operating_system_type",
                   "phone_voip_call_state", "web_rdp_connection", "developer_tools", "compromised",
                   "battery", "device_system_version", "screen_size", "accept_language", "browser_language"])
            .sort(["customer_id", "event_ts", "event_id"])
        )
        return lf

    def build_base_part(self, part_id: int) -> Path:
        out_path = self.base_dir / f"base_part_{part_id}.parquet"
        if out_path.exists() and not self.cfg.force_rebuild:
            return out_path
        print(f"[build] part {part_id}: base", flush=True)
        lf = self._normalize_lazy(self._period_frames_for_part(part_id))
        atomic_write_parquet(lf, out_path)
        return out_path


def add_causal_customer_features(pdf: pd.DataFrame) -> pd.DataFrame:
    n = len(pdf)
    ts = (pdf["event_ts"].astype("int64") // 10 ** 9).to_numpy(np.int64)
    cust = pdf["customer_id"].to_numpy()
    amt = pdf["amt"].to_numpy(np.float32)
    event_type = pdf["event_type_nm"].to_numpy()
    event_desc = pdf["event_desc"].to_numpy()
    mcc = pdf["mcc_code_i"].to_numpy()
    subtype = pdf["channel_indicator_sub_type"].to_numpy()
    timezone = pdf["timezone_i"].to_numpy()
    os_t = pdf["operating_system_type_i"].to_numpy()
    session_missing = pdf["session_missing"].to_numpy(np.int8)

    out = {
        "cust_prev_events": np.zeros(n, dtype=np.int32),
        "cust_prev_amt_mean": np.zeros(n, dtype=np.float32),
        "cust_prev_amt_std": np.zeros(n, dtype=np.float32),
        "sec_since_prev_event": np.full(n, 10 ** 9, dtype=np.int32),
        "amt_delta_prev": np.zeros(n, dtype=np.float32),
        "amt_ratio_prev": np.zeros(n, dtype=np.float32),
        "events_before_today": np.zeros(n, dtype=np.int32),
        "cnt_prev_same_type": np.zeros(n, dtype=np.int16),
        "cnt_prev_same_desc": np.zeros(n, dtype=np.int16),
        "cnt_prev_same_mcc": np.zeros(n, dtype=np.int16),
        "cnt_prev_same_subtype": np.zeros(n, dtype=np.int16),
        "sec_since_prev_same_type": np.full(n, 10 ** 9, dtype=np.int32),
        "sec_since_prev_same_desc": np.full(n, 10 ** 9, dtype=np.int32),
        "sec_since_prev_same_session": np.full(n, 10 ** 9, dtype=np.int32),
        "is_new_event_desc": np.ones(n, dtype=np.int8),
        "is_new_mcc": np.ones(n, dtype=np.int8),
        "is_new_timezone": np.ones(n, dtype=np.int8),
        "is_new_os": np.ones(n, dtype=np.int8),
        "is_new_channel_subtype": np.ones(n, dtype=np.int8),
    }
    for wn in WINDOWS_SECONDS:
        out[f"cnt_{wn}"] = np.zeros(n, dtype=np.int32)
        out[f"amt_sum_{wn}"] = np.zeros(n, dtype=np.float32)
        out[f"amt_max_{wn}"] = np.zeros(n, dtype=np.float32)
        out[f"same_desc_cnt_{wn}"] = np.zeros(n, dtype=np.int16)
        out[f"same_type_cnt_{wn}"] = np.zeros(n, dtype=np.int16)
        out[f"same_subtype_cnt_{wn}"] = np.zeros(n, dtype=np.int16)

    start = 0
    while start < n:
        end = start + 1
        cid = cust[start]
        while end < n and cust[end] == cid:
            end += 1
        idx = slice(start, end)
        seg_ts = ts[idx]
        seg_amt = amt[idx]
        seg_day = (seg_ts // 86400).astype(np.int64)
        seg_type = event_type[idx]
        seg_desc = event_desc[idx]
        seg_mcc = mcc[idx]
        seg_sub = subtype[idx]
        seg_tz = timezone[idx]
        seg_os = os_t[idx]
        seg_smiss = session_missing[idx]

        cum_sum = 0.0
        cum_sq = 0.0
        type_cnt: Dict[int, int] = {}
        desc_cnt: Dict[int, int] = {}
        mcc_cnt: Dict[int, int] = {}
        sub_cnt: Dict[int, int] = {}
        type_last: Dict[int, int] = {}
        desc_last: Dict[int, int] = {}
        seen_desc: set = set()
        seen_mcc: set = set()
        seen_tz: set = set()
        seen_os: set = set()
        seen_sub: set = set()
        last_non_missing_session_ts: Optional[int] = None
        win_left = {k: 0 for k in WINDOWS_SECONDS}

        for local_i in range(end - start):
            g = start + local_i
            t = int(seg_ts[local_i])
            a = float(seg_amt[local_i])
            out["cust_prev_events"][g] = local_i
            if local_i > 0:
                mean = cum_sum / local_i
                var = max(cum_sq / local_i - mean * mean, 0.0)
                out["cust_prev_amt_mean"][g] = mean
                out["cust_prev_amt_std"][g] = np.sqrt(var)
                out["sec_since_prev_event"][g] = int(min(t - int(seg_ts[local_i - 1]), 10 ** 9))
                prev_amt = float(seg_amt[local_i - 1])
                out["amt_delta_prev"][g] = a - prev_amt
                out["amt_ratio_prev"][g] = a / (prev_amt + 1e-3)
                out["events_before_today"][g] = int(np.sum(seg_day[:local_i] == seg_day[local_i]))
            tp = int(seg_type[local_i]); ds = int(seg_desc[local_i]); mc = int(seg_mcc[local_i]); sb = int(seg_sub[local_i])
            out["cnt_prev_same_type"][g] = int(type_cnt.get(tp, 0))
            out["cnt_prev_same_desc"][g] = int(desc_cnt.get(ds, 0))
            out["cnt_prev_same_mcc"][g] = int(mcc_cnt.get(mc, 0))
            out["cnt_prev_same_subtype"][g] = int(sub_cnt.get(sb, 0))
            if tp in type_last:
                out["sec_since_prev_same_type"][g] = int(min(t - type_last[tp], 10 ** 9))
            if ds in desc_last:
                out["sec_since_prev_same_desc"][g] = int(min(t - desc_last[ds], 10 ** 9))
            if seg_smiss[local_i] == 0 and last_non_missing_session_ts is not None:
                out["sec_since_prev_same_session"][g] = int(min(t - last_non_missing_session_ts, 10 ** 9))
            out["is_new_event_desc"][g] = 0 if ds in seen_desc else 1
            out["is_new_mcc"][g] = 0 if mc in seen_mcc else 1
            out["is_new_timezone"][g] = 0 if int(seg_tz[local_i]) in seen_tz else 1
            out["is_new_os"][g] = 0 if int(seg_os[local_i]) in seen_os else 1
            out["is_new_channel_subtype"][g] = 0 if sb in seen_sub else 1

            for wn, sec in WINDOWS_SECONDS.items():
                left = win_left[wn]
                while left < local_i and seg_ts[left] < t - sec:
                    left += 1
                win_left[wn] = left
                if left < local_i:
                    prev_amt = seg_amt[left:local_i]
                    out[f"cnt_{wn}"][g] = local_i - left
                    out[f"amt_sum_{wn}"][g] = float(prev_amt.sum())
                    out[f"amt_max_{wn}"][g] = float(np.max(np.abs(prev_amt)))
                    prev_desc = seg_desc[left:local_i]
                    prev_type = seg_type[left:local_i]
                    prev_sub = seg_sub[left:local_i]
                    out[f"same_desc_cnt_{wn}"][g] = int(np.sum(prev_desc == ds))
                    out[f"same_type_cnt_{wn}"][g] = int(np.sum(prev_type == tp))
                    out[f"same_subtype_cnt_{wn}"][g] = int(np.sum(prev_sub == sb))

            cum_sum += a
            cum_sq += a * a
            type_cnt[tp] = type_cnt.get(tp, 0) + 1
            desc_cnt[ds] = desc_cnt.get(ds, 0) + 1
            mcc_cnt[mc] = mcc_cnt.get(mc, 0) + 1
            sub_cnt[sb] = sub_cnt.get(sb, 0) + 1
            type_last[tp] = t
            desc_last[ds] = t
            seen_desc.add(ds); seen_mcc.add(mc); seen_tz.add(int(seg_tz[local_i])); seen_os.add(int(seg_os[local_i])); seen_sub.add(sb)
            if seg_smiss[local_i] == 0:
                last_non_missing_session_ts = t

        start = end

    feat = pd.DataFrame(out, index=pdf.index)
    pdf = pd.concat([pdf, feat], axis=1)
    for wn in WINDOWS_SECONDS:
        pdf[f"amt_mean_{wn}"] = np.where(pdf[f"cnt_{wn}"] > 0, pdf[f"amt_sum_{wn}"] / pdf[f"cnt_{wn}"], 0.0).astype(np.float32)
    pdf["cnt_10m_to_1h_ratio"] = np.where(pdf["cnt_1h"] > 0, pdf["cnt_10m"] / pdf["cnt_1h"], 0.0).astype(np.float32)
    pdf["cnt_1h_to_24h_ratio"] = np.where(pdf["cnt_24h"] > 0, pdf["cnt_1h"] / pdf["cnt_24h"], 0.0).astype(np.float32)
    pdf["amt_1h_to_24h_ratio"] = np.where(np.abs(pdf["amt_sum_24h"]) > 1e-6, pdf["amt_sum_1h"] / pdf["amt_sum_24h"], 0.0).astype(np.float32)
    pdf["amt_24h_to_7d_ratio"] = np.where(np.abs(pdf["amt_sum_7d"]) > 1e-6, pdf["amt_sum_24h"] / pdf["amt_sum_7d"], 0.0).astype(np.float32)
    pdf["amt_vs_cust_mean"] = np.where(np.abs(pdf["cust_prev_amt_mean"]) > 1e-6, pdf["amt_abs"] / (np.abs(pdf["cust_prev_amt_mean"]) + 1e-3), 0.0).astype(np.float32)
    pdf["amt_z_by_customer"] = np.where(pdf["cust_prev_amt_std"] > 1e-6, (pdf["amt"] - pdf["cust_prev_amt_mean"]) / (pdf["cust_prev_amt_std"] + 1e-3), 0.0).astype(np.float32)
    return pdf


def build_feature_part(base_part_path: Path, out_path: Path, part_id: int, force_rebuild: bool) -> Path:
    if out_path.exists() and not force_rebuild:
        return out_path
    print(f"[build] part {part_id}: features", flush=True)
    pdf = pl.read_parquet(base_part_path).to_pandas()
    pdf = pdf.sort_values(["customer_id", "event_ts", "event_id"], kind="mergesort").reset_index(drop=True)
    pdf = add_causal_customer_features(pdf)
    # compact dtypes
    for c in pdf.columns:
        if pd.api.types.is_float_dtype(pdf[c]):
            pdf[c] = pdf[c].astype(np.float32)
        elif pd.api.types.is_integer_dtype(pdf[c]):
            if pdf[c].dtype == np.int64:
                pdf[c] = pd.to_numeric(pdf[c], downcast="integer")
    atomic_write_parquet(pdf, out_path)
    del pdf
    gc.collect()
    return out_path


def build_model_part(feat_part_path: Path, out_path: Path, part_id: int, cfg: PipelineConfig) -> Path:
    if out_path.exists() and not cfg.force_rebuild:
        return out_path
    print(f"[build] part {part_id}: modeling pool", flush=True)
    pdf = pl.read_parquet(feat_part_path).to_pandas()
    pdf = pdf[pdf["period"] != "pretrain"].copy()

    earliest_valid = min(f.valid_start for f in cfg.folds)
    is_train = pdf["period"].eq("train")
    old_train = is_train & (pdf["event_ts"] < earliest_valid)
    green_old = old_train & (pdf["target_kind"] == 0)
    keep_green_old = green_keep_mask(
        pdf.loc[green_old, "event_id"],
        pdf.loc[green_old, "customer_id"],
        pdf.loc[green_old, "event_ts"],
        neg_mod_old=cfg.neg_mod_old,
        neg_mod_recent=cfg.neg_mod_recent,
        neg_border=pd.Timestamp(cfg.neg_border),
    )
    keep = np.ones(len(pdf), dtype=bool)
    keep[np.where(green_old)[0]] = keep_green_old
    pdf = pdf.loc[keep].copy()

    atomic_write_parquet(pdf, out_path)
    del pdf
    gc.collect()
    return out_path


def load_modeling_dataframe(part_paths: Sequence[Path]) -> pd.DataFrame:
    frames = []
    for p in part_paths:
        frames.append(pl.read_parquet(p).to_pandas())
    df = pd.concat(frames, axis=0, ignore_index=True)
    del frames
    gc.collect()
    df = df.sort_values(["customer_id", "event_ts", "event_id"], kind="mergesort").reset_index(drop=True)
    return df


def encode_categoricals_inplace(df: pd.DataFrame, cat_cols: Sequence[str]) -> Dict[str, np.ndarray]:
    encoders = {}
    for c in cat_cols:
        if c not in df.columns:
            continue
        s = df[c]
        if s.dtype == object or str(s.dtype).startswith("string"):
            codes, uniques = pd.factorize(s.fillna("__NA__"), sort=False)
            df[c] = (codes.astype(np.int32) + 1)
            encoders[c] = uniques
        else:
            s = pd.to_numeric(s, errors="coerce").fillna(-1).astype(np.int32)
            df[c] = s + 1
    return encoders


def _te_name(keys: Sequence[str]) -> str:
    return "te__" + "__".join(keys)


def add_te_to_subsets(
    df: pd.DataFrame,
    train_idx: np.ndarray,
    pred_idx_sets: Sequence[np.ndarray],
    target_col: str,
    min_count: int = 30,
    prior_weight: float = 200.0,
) -> Tuple[pd.DataFrame, List[pd.DataFrame], List[str]]:
    train_df = df.loc[train_idx]
    base_rate = float(train_df[target_col].mean())
    x_train_te = pd.DataFrame(index=train_df.index)
    pred_te_list = [pd.DataFrame(index=df.loc[idx].index) for idx in pred_idx_sets]
    added_cols: List[str] = []

    for keys in TE_KEYS:
        te_col = _te_name(keys)
        g = train_df.groupby(list(keys), dropna=False)[target_col].agg(["sum", "count"]).reset_index()
        g[te_col] = (g["sum"] + prior_weight * base_rate) / (g["count"] + prior_weight)
        g[f"{te_col}__cnt"] = g["count"]
        g.loc[g["count"] < min_count, te_col] = base_rate
        g = g.drop(columns=["sum", "count"])

        x_train_te[te_col] = np.float32(base_rate)
        x_train_te[f"{te_col}__cnt"] = np.int32(0)
        added_cols.extend([te_col, f"{te_col}__cnt"])
        for i, idx in enumerate(pred_idx_sets):
            part = df.loc[idx, list(keys)].merge(g, on=list(keys), how="left")
            pred_te_list[i][te_col] = part[te_col].fillna(base_rate).astype(np.float32).to_numpy()
            pred_te_list[i][f"{te_col}__cnt"] = part[f"{te_col}__cnt"].fillna(0).astype(np.int32).to_numpy()
    return x_train_te, pred_te_list, added_cols


LGB_BASE_PARAMS = dict(
    objective="binary",
    metric="None",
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
        params["device"] = "cuda"
    if expert == "recent":
        params.update(dict(num_leaves=191, learning_rate=0.035, lambda_l2=10.0, min_data_in_leaf=80))
    elif expert == "susp":
        params.update(dict(num_leaves=127, learning_rate=0.04, lambda_l1=1.0, lambda_l2=6.0))
    elif expert == "hardneg":
        params.update(dict(num_leaves=255, learning_rate=0.03, lambda_l1=3.0, lambda_l2=12.0, min_data_in_leaf=150))
    return params


def train_lgbm_with_fallback(params: dict, train_set: lgb.Dataset, valid_set: Optional[lgb.Dataset], num_boost_round: int, callbacks: list) -> lgb.Booster:
    fit_params = dict(params)
    if valid_set is not None and str(fit_params.get("metric", "None")).lower() in {"none", ""}:
        fit_params["metric"] = "binary_logloss"

    try:
        if valid_set is None:
            return lgb.train(params=fit_params, train_set=train_set, num_boost_round=num_boost_round, callbacks=callbacks)
        return lgb.train(
            params=fit_params,
            train_set=train_set,
            valid_sets=[valid_set],
            valid_names=["valid"],
            num_boost_round=num_boost_round,
            callbacks=callbacks,
        )
    except lgb.basic.LightGBMError as e:
        if "cuda" in str(fit_params.get("device", "")).lower() or "opencl" in str(e).lower() or "cuda" in str(e).lower():
            fallback = dict(fit_params)
            fallback.pop("device", None)
            print("[warn] GPU backend unavailable during this fit, fallback to CPU", flush=True)
            if valid_set is None:
                return lgb.train(params=fallback, train_set=train_set, num_boost_round=num_boost_round, callbacks=callbacks)
            return lgb.train(
                params=fallback,
                train_set=train_set,
                valid_sets=[valid_set],
                valid_names=["valid"],
                num_boost_round=num_boost_round,
                callbacks=callbacks,
            )
        raise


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
    ) -> Tuple[np.ndarray, ExpertResult, List[lgb.Booster]]:
        oof = np.full(len(df), np.nan, dtype=np.float32)
        folds_ap: List[float] = []
        public_aps: List[float] = []
        private_aps: List[float] = []
        models: List[lgb.Booster] = []

        for fold_idx, fold in enumerate(self.cfg.folds):
            train_mask, valid_mask, sample_weight = build_train_masks_fn(df, fold)
            valid_mask = valid_mask & df["label"].notna().to_numpy()
            if train_mask.sum() == 0 or valid_mask.sum() == 0:
                continue
            train_idx = np.flatnonzero(train_mask)
            valid_idx = np.flatnonzero(valid_mask)
            X_train = df.loc[train_idx, feature_cols].copy()
            X_valid = df.loc[valid_idx, feature_cols].copy()
            y_train = df.loc[train_idx, "label"].astype(np.float32).to_numpy()
            y_valid = df.loc[valid_idx, "label"].astype(np.float32).to_numpy()
            w_train = sample_weight[train_idx].astype(np.float32)

            train_te, [valid_te], te_cols = add_te_to_subsets(df, train_idx, [valid_idx], "label")
            X_train = pd.concat([X_train, train_te], axis=1)
            X_valid = pd.concat([X_valid, valid_te], axis=1)
            fold_cats = [c for c in cat_cols if c in X_train.columns]

            dtrain = lgb.Dataset(X_train, label=y_train, weight=w_train, categorical_feature=fold_cats, free_raw_data=False)
            dvalid = lgb.Dataset(X_valid, label=y_valid, categorical_feature=fold_cats, reference=dtrain, free_raw_data=False)
            model = train_lgbm_with_fallback(
                get_lgb_params(self.cfg.use_gpu, self.cfg.seed + fold_idx, expert_name),
                dtrain,
                dvalid,
                num_boost_round=5000,
                callbacks=[lgb.early_stopping(200, verbose=False), lgb.log_evaluation(period=0)],
            )
            models.append(model)
            pred_valid = model.predict(X_valid, num_iteration=model.best_iteration)
            oof[valid_idx] = pred_valid.astype(np.float32)
            ap = float(average_precision_score(y_valid, pred_valid))
            folds_ap.append(ap)
            pub, priv = self._public_private_like_ap(df.loc[valid_idx], y_valid, pred_valid)
            public_aps.append(pub)
            private_aps.append(priv)
            del X_train, X_valid, y_train, y_valid, dtrain, dvalid, train_te, valid_te
            gc.collect()

        result = ExpertResult(
            name=expert_name,
            folds_ap=folds_ap,
            public_like_ap=float(np.nanmean(public_aps)) if public_aps else np.nan,
            private_like_ap=float(np.nanmean(private_aps)) if private_aps else np.nan,
        )
        return oof, result, models


def build_main_masks(df: pd.DataFrame, fold: FoldSpec, cfg: PipelineConfig) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    ts = df["event_ts"]
    label = df["label"]
    target_kind = df["target_kind"]
    is_train = df["period"].eq("train")
    train_core = is_train & (ts <= fold.train_end) & label.notna()
    valid = is_train & (ts >= fold.valid_start) & (ts <= fold.valid_end) & label.notna()
    green_mask = train_core & (target_kind == 0)
    keep_green = green_keep_mask(df.loc[green_mask, "event_id"], df.loc[green_mask, "customer_id"], ts[green_mask], cfg.neg_mod_old, cfg.neg_mod_recent, pd.Timestamp(cfg.neg_border))
    train_mask = train_core.to_numpy().copy()
    train_mask[np.flatnonzero(green_mask)] = keep_green
    weight = np.ones(len(df), dtype=np.float32)
    weight[train_mask & (ts >= pd.Timestamp("2025-04-01")).to_numpy()] *= 1.25
    weight[train_mask & (target_kind.to_numpy() == 2)] *= 1.8
    return train_mask, valid.to_numpy(), weight


def build_recent_masks(df: pd.DataFrame, fold: FoldSpec, cfg: PipelineConfig) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    train_mask, valid_mask, weight = build_main_masks(df, fold, cfg)
    recent_border = fold.train_end - pd.Timedelta(days=75)
    train_mask &= ((df["event_ts"] >= recent_border).to_numpy() | (df["target_kind"].to_numpy() == 2))
    weight[train_mask] *= 1.15
    return train_mask, valid_mask, weight


def build_susp_masks(df: pd.DataFrame, fold: FoldSpec, cfg: PipelineConfig) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    ts = df["event_ts"]
    target_kind = df["target_kind"]
    is_train = df["period"].eq("train")
    y_susp = pd.Series(np.where(target_kind == 0, 0.0, np.where(target_kind.isin([1, 2]), 1.0, np.nan)), index=df.index)
    train_core = is_train & (ts <= fold.train_end) & y_susp.notna()
    valid = is_train & (ts >= fold.valid_start) & (ts <= fold.valid_end) & y_susp.notna()
    green_train = train_core & (target_kind == 0)
    keep_green = green_keep_mask(df.loc[green_train, "event_id"], df.loc[green_train, "customer_id"], ts[green_train], cfg.neg_mod_old, cfg.neg_mod_recent, pd.Timestamp(cfg.neg_border))
    train_mask = train_core.to_numpy().copy()
    train_mask[np.flatnonzero(green_train)] = keep_green
    weight = np.ones(len(df), dtype=np.float32)
    weight[train_mask & (target_kind.to_numpy() == 2)] *= 1.4
    return train_mask, valid.to_numpy(), weight


def build_hardneg_masks(df: pd.DataFrame, fold: FoldSpec, cfg: PipelineConfig, main_oof: pd.Series) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    ts = df["event_ts"]
    label = df["label"]
    target_kind = df["target_kind"]
    is_train = df["period"].eq("train")
    train_core = is_train & (ts <= fold.train_end) & label.notna()
    valid = is_train & (ts >= fold.valid_start) & (ts <= fold.valid_end) & label.notna()
    green_scores = main_oof[train_core & (target_kind == 0)].fillna(0.0)
    thr = float(green_scores.quantile(0.97)) if len(green_scores) else 1.0
    keep = np.zeros(len(df), dtype=bool)
    keep[train_core.to_numpy() & (target_kind.to_numpy() == 2)] = True
    keep[train_core.to_numpy() & (target_kind.to_numpy() == 1)] = True
    hard_green = (train_core & (target_kind == 0) & (main_oof.fillna(0.0) >= thr)).to_numpy()
    keep[hard_green] = True
    weight = np.ones(len(df), dtype=np.float32)
    weight[keep & (target_kind.to_numpy() == 2)] *= 1.8
    weight[keep & (target_kind.to_numpy() == 1)] *= 1.15
    return keep, valid.to_numpy(), weight


def fit_full_model_for_pseudo(df: pd.DataFrame, feature_cols: Sequence[str], cat_cols: Sequence[str], cfg: PipelineConfig) -> lgb.Booster:
    train_core = (df["period"] == "train") & df["label"].notna()
    green_mask = train_core & (df["target_kind"] == 0)
    keep_green = green_keep_mask(df.loc[green_mask, "event_id"], df.loc[green_mask, "customer_id"], df.loc[green_mask, "event_ts"], cfg.neg_mod_old, cfg.neg_mod_recent, pd.Timestamp(cfg.neg_border))
    train_mask = train_core.to_numpy().copy()
    train_mask[np.flatnonzero(green_mask)] = keep_green
    pre_mask = (df["period"] == "pretest").to_numpy()
    train_idx = np.flatnonzero(train_mask)
    pre_idx = np.flatnonzero(pre_mask)
    X_train = df.loc[train_idx, feature_cols].copy()
    X_pre = df.loc[pre_idx, feature_cols].copy()
    train_te, [pre_te], _ = add_te_to_subsets(df, train_idx, [pre_idx], "label")
    X_train = pd.concat([X_train, train_te], axis=1)
    X_pre = pd.concat([X_pre, pre_te], axis=1)
    y = df.loc[train_idx, "label"].astype(np.float32).to_numpy()
    w = np.ones(len(train_idx), dtype=np.float32)
    w[df.loc[train_idx, "target_kind"].to_numpy() == 2] *= 1.8
    dtrain = lgb.Dataset(X_train, label=y, weight=w, categorical_feature=[c for c in cat_cols if c in X_train.columns], free_raw_data=False)
    model = train_lgbm_with_fallback(get_lgb_params(cfg.use_gpu, cfg.seed + 999, "main"), dtrain, None, 1400, [lgb.log_evaluation(period=0)])
    model._pseudo_pre_X = X_pre  # type: ignore[attr-defined]
    return model


def build_pseudo_dataset(df: pd.DataFrame, feature_cols: Sequence[str], cat_cols: Sequence[str], cfg: PipelineConfig) -> pd.DataFrame:
    if not cfg.pseudo_enable or not (df["period"] == "pretest").any():
        df = df.copy()
        df["pseudo_label"] = np.nan
        df["pseudo_weight"] = 0.0
        return df
    print("[pseudo] scoring pretest", flush=True)
    model = fit_full_model_for_pseudo(df, feature_cols, cat_cols, cfg)
    pre_mask = (df["period"] == "pretest").to_numpy()
    pre_idx = np.flatnonzero(pre_mask)
    preds = model.predict(model._pseudo_pre_X, num_iteration=model.best_iteration or model.current_iteration())  # type: ignore[attr-defined]
    pos_thr = max(float(np.quantile(preds, cfg.pseudo_pos_q)), cfg.pseudo_min_pos_score)
    neg_thr = min(float(np.quantile(preds, cfg.pseudo_neg_q)), cfg.pseudo_max_neg_score)
    df = df.copy()
    df["pseudo_label"] = np.nan
    df["pseudo_weight"] = 0.0
    pos_local = np.where(preds >= pos_thr)[0]
    neg_local = np.where(preds <= neg_thr)[0]
    df.loc[pre_idx[pos_local], "pseudo_label"] = 1.0
    df.loc[pre_idx[pos_local], "pseudo_weight"] = cfg.pseudo_weight_pos
    df.loc[pre_idx[neg_local], "pseudo_label"] = 0.0
    df.loc[pre_idx[neg_local], "pseudo_weight"] = cfg.pseudo_weight_neg
    return df


def build_full_train_with_pseudo(df: pd.DataFrame, expert_name: str, feature_cols: Sequence[str], cat_cols: Sequence[str], cfg: PipelineConfig, main_oof: Optional[np.ndarray] = None) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    is_train = df["period"].eq("train")
    if expert_name == "susp":
        labels = np.where(df["target_kind"] == 0, 0.0, np.where(df["target_kind"].isin([1, 2]), 1.0, np.nan))
        train_core = is_train & pd.Series(labels, index=df.index).notna()
        y_all = labels.astype(np.float32)
        green = train_core & (df["target_kind"] == 0)
        keep_green = green_keep_mask(df.loc[green, "event_id"], df.loc[green, "customer_id"], df.loc[green, "event_ts"], cfg.neg_mod_old, cfg.neg_mod_recent, pd.Timestamp(cfg.neg_border))
        keep = train_core.to_numpy().copy()
        keep[np.flatnonzero(green)] = keep_green
        weight = np.ones(len(df), dtype=np.float32)
        weight[keep & (df["target_kind"].to_numpy() == 2)] *= 1.4
    elif expert_name == "recent":
        train_core = is_train & df["label"].notna() & (df["event_ts"] >= pd.Timestamp("2025-03-15"))
        train_core |= is_train & (df["target_kind"] == 2)
        green = train_core & (df["target_kind"] == 0)
        keep_green = green_keep_mask(df.loc[green, "event_id"], df.loc[green, "customer_id"], df.loc[green, "event_ts"], cfg.neg_mod_old, cfg.neg_mod_recent, pd.Timestamp(cfg.neg_border))
        keep = train_core.to_numpy().copy()
        keep[np.flatnonzero(green)] = keep_green
        y_all = df["label"].to_numpy(np.float32)
        weight = np.ones(len(df), dtype=np.float32)
        weight[keep & (df["target_kind"].to_numpy() == 2)] *= 1.8
        weight[keep] *= 1.15
    elif expert_name == "hardneg":
        train_core = is_train & df["label"].notna()
        keep = np.zeros(len(df), dtype=bool)
        keep[train_core.to_numpy() & (df["target_kind"].to_numpy() == 2)] = True
        keep[train_core.to_numpy() & (df["target_kind"].to_numpy() == 1)] = True
        if main_oof is None:
            raise ValueError("main_oof is required for hardneg full train")
        green_scores = pd.Series(main_oof, index=df.index)[train_core & (df["target_kind"] == 0)].fillna(0.0)
        thr = float(green_scores.quantile(0.97)) if len(green_scores) else 1.0
        hard_green = (train_core & (df["target_kind"] == 0) & (pd.Series(main_oof, index=df.index).fillna(0.0) >= thr)).to_numpy()
        keep[hard_green] = True
        y_all = df["label"].to_numpy(np.float32)
        weight = np.ones(len(df), dtype=np.float32)
        weight[keep & (df["target_kind"].to_numpy() == 2)] *= 1.8
        weight[keep & (df["target_kind"].to_numpy() == 1)] *= 1.15
    else:  # main
        train_core = is_train & df["label"].notna()
        green = train_core & (df["target_kind"] == 0)
        keep_green = green_keep_mask(df.loc[green, "event_id"], df.loc[green, "customer_id"], df.loc[green, "event_ts"], cfg.neg_mod_old, cfg.neg_mod_recent, pd.Timestamp(cfg.neg_border))
        keep = train_core.to_numpy().copy()
        keep[np.flatnonzero(green)] = keep_green
        y_all = df["label"].to_numpy(np.float32)
        weight = np.ones(len(df), dtype=np.float32)
        weight[keep & (df["target_kind"].to_numpy() == 2)] *= 1.8
        weight[keep & ((df["event_ts"] >= pd.Timestamp("2025-04-01")).to_numpy())] *= 1.25

    # add pseudo pretest rows only for final test models
    pseudo_keep = (df["period"].eq("pretest") & df["pseudo_label"].notna()).to_numpy()
    pseudo_weight = df.get("pseudo_weight", pd.Series(0.0, index=df.index)).to_numpy(np.float32)
    keep = keep | pseudo_keep
    y_all = np.where(pseudo_keep, df["pseudo_label"].to_numpy(np.float32), y_all)
    weight[pseudo_keep] = pseudo_weight[pseudo_keep]

    train_idx = np.flatnonzero(keep)
    test_idx = np.flatnonzero(df["period"].eq("test").to_numpy())
    X_train = df.loc[train_idx, feature_cols].copy()
    X_test = df.loc[test_idx, feature_cols].copy()
    train_te, [test_te], te_cols = add_te_to_subsets(df.assign(label=y_all), train_idx, [test_idx], "label")
    X_train = pd.concat([X_train, train_te], axis=1)
    X_test = pd.concat([X_test, test_te], axis=1)
    return X_train, y_all[train_idx].astype(np.float32), weight[train_idx].astype(np.float32), test_idx, [c for c in cat_cols if c in X_train.columns], X_test


def fit_meta_model(train_meta: pd.DataFrame, test_meta: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, LogisticRegression]:
    feature_cols = [c for c in train_meta.columns if c.startswith("pred_") or c.startswith("diff_") or c.startswith("ctx_")]
    meta = LogisticRegression(C=0.2, solver="liblinear", max_iter=300)
    X_tr = train_meta[feature_cols].fillna(0.0)
    y_tr = train_meta["label"].astype(int)
    meta.fit(X_tr, y_tr)
    pred_oof = meta.predict_proba(X_tr)[:, 1].astype(np.float32)
    pred_test = meta.predict_proba(test_meta[feature_cols].fillna(0.0))[:, 1].astype(np.float32)
    return pred_oof, pred_test, meta


def main(cfg: PipelineConfig) -> None:
    seed_everything(cfg.seed)
    out_dir = Path(cfg.out_dir)
    cache_dir = Path(cfg.cache_dir)
    ensure_dir(out_dir)
    ensure_dir(cache_dir)

    builder = DataBuilder(cfg)
    model_part_paths: List[Path] = []
    for part_id in range(1, cfg.n_parts + 1):
        base_part = builder.build_base_part(part_id)
        feat_part = build_feature_part(base_part, builder.feat_dir / f"feat_part_{part_id}.parquet", part_id, cfg.force_rebuild)
        model_part = build_model_part(feat_part, builder.model_dir / f"model_part_{part_id}.parquet", part_id, cfg)
        model_part_paths.append(model_part)
        gc.collect()

    print("[load] reduced modeling pool", flush=True)
    df = load_modeling_dataframe(model_part_paths)
    test_start = pd.Timestamp("2025-06-01")
    train_ref = pd.Timestamp("2025-04-01")
    df["week_idx"] = np.where(
        df["period"].isin(["pretest", "test"]),
        ((df["event_ts"] - test_start).dt.days // 7 + 1).clip(lower=1),
        ((df["event_ts"] - train_ref).dt.days // 7 + 1).clip(lower=1),
    ).astype(np.int16)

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
    encode_categoricals_inplace(df, cat_cols)
    for c in full_feature_cols:
        if c in cat_cols:
            df[c] = df[c].astype(np.int32)
        else:
            if pd.api.types.is_float_dtype(df[c]):
                df[c] = df[c].astype(np.float32)
            elif pd.api.types.is_integer_dtype(df[c]) and df[c].dtype == np.int64:
                df[c] = pd.to_numeric(df[c], downcast="integer")

    df = build_pseudo_dataset(df, full_feature_cols, cat_cols, cfg)
    trainer = ExpertTrainer(cfg)

    print("[fit] OOF main", flush=True)
    main_oof, main_res, _ = trainer.train_expert_oof(df, full_feature_cols, cat_cols, "main", lambda d, f: build_main_masks(d, f, cfg))
    print("[fit] OOF recent", flush=True)
    recent_oof, recent_res, _ = trainer.train_expert_oof(df, full_feature_cols, cat_cols, "recent", lambda d, f: build_recent_masks(d, f, cfg))
    print("[fit] OOF susp", flush=True)
    susp_backup = df["label"].copy()
    df["label"] = np.where(df["target_kind"] == 0, 0.0, np.where(df["target_kind"].isin([1, 2]), 1.0, np.nan))
    susp_oof, susp_res, _ = trainer.train_expert_oof(df, full_feature_cols, cat_cols, "susp", lambda d, f: build_susp_masks(d, f, cfg))
    df["label"] = susp_backup
    print("[fit] OOF hardneg", flush=True)
    hard_oof, hard_res, _ = trainer.train_expert_oof(df, full_feature_cols, cat_cols, "hardneg", lambda d, f: build_hardneg_masks(d, f, cfg, pd.Series(main_oof, index=d.index)))

    # final full models for test prediction using pseudo labels
    print("[fit] full main for test", flush=True)
    X_train, y_train, w_train, test_idx, fold_cats, X_test = build_full_train_with_pseudo(df, "main", full_feature_cols, cat_cols, cfg)
    dtrain = lgb.Dataset(X_train, label=y_train, weight=w_train, categorical_feature=fold_cats, free_raw_data=False)
    main_full = train_lgbm_with_fallback(get_lgb_params(cfg.use_gpu, cfg.seed + 100, "main"), dtrain, None, 2200, [lgb.log_evaluation(period=0)])
    main_test = main_full.predict(X_test, num_iteration=main_full.best_iteration or main_full.current_iteration()).astype(np.float32)
    del X_train, y_train, w_train, dtrain, X_test
    gc.collect()

    print("[fit] full recent for test", flush=True)
    X_train, y_train, w_train, test_idx, fold_cats, X_test = build_full_train_with_pseudo(df, "recent", full_feature_cols, cat_cols, cfg)
    dtrain = lgb.Dataset(X_train, label=y_train, weight=w_train, categorical_feature=fold_cats, free_raw_data=False)
    recent_full = train_lgbm_with_fallback(get_lgb_params(cfg.use_gpu, cfg.seed + 101, "recent"), dtrain, None, 1800, [lgb.log_evaluation(period=0)])
    recent_test = recent_full.predict(X_test, num_iteration=recent_full.best_iteration or recent_full.current_iteration()).astype(np.float32)
    del X_train, y_train, w_train, dtrain, X_test
    gc.collect()

    print("[fit] full susp for test", flush=True)
    X_train, y_train, w_train, test_idx, fold_cats, X_test = build_full_train_with_pseudo(df, "susp", full_feature_cols, cat_cols, cfg)
    dtrain = lgb.Dataset(X_train, label=y_train, weight=w_train, categorical_feature=fold_cats, free_raw_data=False)
    susp_full = train_lgbm_with_fallback(get_lgb_params(cfg.use_gpu, cfg.seed + 102, "susp"), dtrain, None, 1800, [lgb.log_evaluation(period=0)])
    susp_test = susp_full.predict(X_test, num_iteration=susp_full.best_iteration or susp_full.current_iteration()).astype(np.float32)
    del X_train, y_train, w_train, dtrain, X_test
    gc.collect()

    print("[fit] full hardneg for test", flush=True)
    X_train, y_train, w_train, test_idx, fold_cats, X_test = build_full_train_with_pseudo(df, "hardneg", full_feature_cols, cat_cols, cfg, main_oof=main_oof)
    dtrain = lgb.Dataset(X_train, label=y_train, weight=w_train, categorical_feature=fold_cats, free_raw_data=False)
    hard_full = train_lgbm_with_fallback(get_lgb_params(cfg.use_gpu, cfg.seed + 103, "hardneg"), dtrain, None, 2200, [lgb.log_evaluation(period=0)])
    hard_test = hard_full.predict(X_test, num_iteration=hard_full.best_iteration or hard_full.current_iteration()).astype(np.float32)
    del X_train, y_train, w_train, dtrain, X_test
    gc.collect()

    labeled_train_mask = (df["period"] == "train") & pd.Series(main_oof, index=df.index).notna() & df["label"].notna()
    test_mask = df["period"] == "test"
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

    meta_oof_pred, meta_test_pred, _ = fit_meta_model(meta_train, meta_test)
    meta_ap = float(average_precision_score(meta_train["label"], meta_oof_pred))

    submission = pd.DataFrame({"event_id": meta_test["event_id"].astype(np.int64), "predict": meta_test_pred.astype(np.float32)}).sort_values("event_id")
    submission.to_csv(out_dir / "submission.csv", index=False)
    atomic_write_parquet(pl.from_pandas(meta_train.assign(meta_pred=meta_oof_pred)), out_dir / "meta_oof.parquet")
    atomic_write_parquet(pl.from_pandas(meta_test.assign(meta_pred=meta_test_pred)), out_dir / "meta_test.parquet")

    run_info = {
        "config": asdict(cfg),
        "experts": {
            "main": asdict(main_res),
            "recent": asdict(recent_res),
            "susp": asdict(susp_res),
            "hardneg": asdict(hard_res),
        },
        "meta_ap": meta_ap,
        "n_rows_model_pool": int(len(df)),
        "n_train_labeled_oof": int(labeled_train_mask.sum()),
        "n_test": int(test_mask.sum()),
        "n_pseudo_pos": int(np.sum(df["pseudo_label"] == 1.0)),
        "n_pseudo_neg": int(np.sum(df["pseudo_label"] == 0.0)),
    }
    with open(out_dir / "run_info.json", "w", encoding="utf-8") as f:
        json.dump(run_info, f, ensure_ascii=False, indent=2, default=json_default)
    print(json.dumps(run_info, ensure_ascii=False, indent=2, default=json_default), flush=True)
    print(f"Saved submission -> {out_dir / 'submission.csv'}", flush=True)


def parse_args() -> PipelineConfig:
    p = argparse.ArgumentParser(description="Guardian disk-optimized LGBM pseudo pipeline")
    p.add_argument("--data-dir", type=str, default="guardian_data")
    p.add_argument("--out-dir", type=str, default="out_guardian_lgbm_disk")
    p.add_argument("--cache-dir", type=str, default="cache_guardian_lgbm_disk")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--use-gpu", action="store_true")
    p.add_argument("--force-rebuild", action="store_true")
    p.add_argument("--pseudo-disable", action="store_true")
    p.add_argument("--pseudo-pos-q", type=float, default=0.9985)
    p.add_argument("--pseudo-neg-q", type=float, default=0.05)
    p.add_argument("--pseudo-weight-pos", type=float, default=0.45)
    p.add_argument("--pseudo-weight-neg", type=float, default=0.20)
    p.add_argument("--neg-mod-old", type=int, default=30)
    p.add_argument("--neg-mod-recent", type=int, default=10)
    a = p.parse_args()
    return PipelineConfig(
        data_dir=a.data_dir,
        out_dir=a.out_dir,
        cache_dir=a.cache_dir,
        seed=a.seed,
        use_gpu=a.use_gpu,
        force_rebuild=a.force_rebuild,
        pseudo_enable=not a.pseudo_disable,
        pseudo_pos_q=a.pseudo_pos_q,
        pseudo_neg_q=a.pseudo_neg_q,
        pseudo_weight_pos=a.pseudo_weight_pos,
        pseudo_weight_neg=a.pseudo_weight_neg,
        neg_mod_old=a.neg_mod_old,
        neg_mod_recent=a.neg_mod_recent,
    )


if __name__ == "__main__":
    cfg = parse_args()
    main(cfg)
