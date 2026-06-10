#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Memory-safer LightGBM pipeline for Data Fusion Contest 2026 / Task 1 "Страж".

Key ideas implemented:
- causal customer history features
- TEST-priority dedup for pretest/test overlaps
- per-part shard processing to avoid loading all history at once
- honest temporal OOF folds on TRAIN
- recent / susp / hardneg experts
- cautious pseudo-labeling on PRETEST
- stacking meta-model on OOF expert scores

Expected files in --data-dir:
  pretrain_part_1.parquet ... pretrain_part_3.parquet
  train_part_1.parquet    ... train_part_3.parquet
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
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

warnings.filterwarnings("ignore")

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
    "24h": 24 * 60 * 60,
    "7d": 7 * 24 * 60 * 60,
}

TE_KEYS = [
    ["event_desc"],
    ["channel_indicator_sub_type"],
    ["mcc_code_i"],
    ["event_type_nm"],
    ["event_desc", "channel_indicator_sub_type"],
]

HIGH_CARD_CAT_COLS = [
    "event_type_nm", "event_desc", "channel_indicator_type", "channel_indicator_sub_type",
    "currency_iso_cd", "mcc_code_i", "pos_cd", "timezone_i", "operating_system_type_i",
    "accept_lang_primary", "browser_lang_primary", "developer_tools_i",
    "phone_voip_call_state_i", "web_rdp_connection_i", "compromised_i",
]

BASE_NUMERIC_COLS = [
    "amt", "amt_abs", "amt_log_abs", "amt_is_negative",
    "hour", "weekday", "day", "month", "is_weekend", "days_from_start",
    "battery_pct", "os_ver_major", "screen_w", "screen_h", "screen_pixels", "screen_ratio",
    "amt_missing", "currency_missing", "mcc_missing", "pos_missing", "timezone_missing",
    "session_missing", "os_missing", "screen_missing", "battery_missing",
    "accept_lang_missing", "browser_lang_missing", "device_missing_bundle",
    "cust_prev_events", "cust_prev_amt_mean", "cust_prev_amt_std",
    "sec_since_prev_event", "amt_delta_prev", "amt_ratio_prev", "events_before_today",
    "cnt_prev_same_type", "cnt_prev_same_desc", "cnt_prev_same_mcc", "cnt_prev_same_subtype",
    "sec_since_prev_same_type", "sec_since_prev_same_desc", "sec_since_prev_same_session",
    "is_new_event_desc", "is_new_mcc", "is_new_timezone", "is_new_os", "is_new_channel_subtype",
    "customer_recency_days",
    "cnt_10m", "cnt_1h", "cnt_24h", "cnt_7d",
    "amt_sum_10m", "amt_sum_1h", "amt_sum_24h", "amt_sum_7d",
    "amt_max_10m", "amt_max_1h", "amt_max_24h", "amt_max_7d",
    "amt_mean_10m", "amt_mean_1h", "amt_mean_24h", "amt_mean_7d",
    "cnt_10m_to_1h_ratio", "cnt_1h_to_24h_ratio", "amt_1h_to_24h_ratio", "amt_24h_to_7d_ratio",
    "amt_vs_cust_mean", "amt_z_by_customer",
]

LGB_BASE_PARAMS = dict(
    objective="binary",
    metric="None",
    boosting_type="gbdt",
    learning_rate=0.04,
    num_leaves=127,
    feature_fraction=0.85,
    bagging_fraction=0.85,
    bagging_freq=1,
    min_data_in_leaf=100,
    lambda_l1=0.0,
    lambda_l2=5.0,
    max_bin=255,
    verbosity=-1,
    num_threads=max(1, os.cpu_count() or 8),
)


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
    use_gpu: bool = False
    n_parts: int = 3
    force_rebuild_features: bool = False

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


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    raise TypeError(f"Cannot serialize {type(obj)}")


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
        pretrain_lf = pl.scan_parquet(self.data_dir / f"pretrain_part_{part_id}.parquet").select(BASE_COLS).with_columns(pl.lit("pretrain").alias("period"))
        train_lf = pl.scan_parquet(self.data_dir / f"train_part_{part_id}.parquet").select(BASE_COLS).with_columns(pl.lit("train").alias("period"))
        pretest_lf = pl.scan_parquet(self.data_dir / "pretest.parquet").select(BASE_COLS).join(custs_lf, on="customer_id", how="inner").with_columns(pl.lit("pretest").alias("period"))
        test_lf = pl.scan_parquet(self.data_dir / "test.parquet").select(BASE_COLS).join(custs_lf, on="customer_id", how="inner").with_columns(pl.lit("test").alias("period"))
        return pl.concat([pretrain_lf, train_lf, pretest_lf, test_lf], how="vertical_relaxed")

    def _normalize_lazy(self, lf: pl.LazyFrame) -> pl.LazyFrame:
        lf = (
            lf.with_columns([
                pl.when(pl.col("period") == "test").then(4)
                  .when(pl.col("period") == "pretest").then(3)
                  .when(pl.col("period") == "train").then(2)
                  .otherwise(1)
                  .alias("source_priority")
            ])
            .sort(["customer_id", "event_id", "source_priority"], descending=[False, False, True])
            .unique(subset=["customer_id", "event_id"], keep="first")
            .join(self.labels_lf, on="event_id", how="left")
            .with_columns([
                pl.col("event_dttm").str.strptime(pl.Datetime, strict=False).alias("event_ts"),
                pl.col("operaton_amt").cast(pl.Float32).alias("amt"),
                pl.col("event_type_nm").cast(pl.Int16).fill_null(-1),
                pl.col("event_desc").cast(pl.Int32).fill_null(-1),
                pl.col("channel_indicator_type").cast(pl.Int16).fill_null(-1),
                pl.col("channel_indicator_sub_type").cast(pl.Int16).fill_null(-1),
                pl.col("currency_iso_cd").cast(pl.Int16).fill_null(-1),
                pl.col("mcc_code").cast(pl.Int16).fill_null(-1).alias("mcc_code_i"),
                pl.col("pos_cd").cast(pl.Int16).fill_null(-1),
                pl.col("timezone").cast(pl.Int32).fill_null(-1).alias("timezone_i"),
                pl.col("session_id").cast(pl.Int64).alias("session_id_i"),
                pl.col("operating_system_type").cast(pl.Int16).fill_null(-1).alias("operating_system_type_i"),
                pl.col("developer_tools").cast(pl.Int8).fill_null(-1).alias("developer_tools_i"),
                pl.col("phone_voip_call_state").cast(pl.Int8).fill_null(-1).alias("phone_voip_call_state_i"),
                pl.col("web_rdp_connection").cast(pl.Int8).fill_null(-1).alias("web_rdp_connection_i"),
                pl.col("compromised").cast(pl.Int8).fill_null(-1).alias("compromised_i"),
                pl.col("battery").fill_null("").alias("battery_raw"),
                pl.col("device_system_version").fill_null("").alias("os_ver_raw"),
                pl.col("screen_size").fill_null("").alias("screen_raw"),
                pl.col("accept_language").fill_null("").str.to_lowercase().alias("accept_language_raw"),
                pl.col("browser_language").fill_null("").str.to_lowercase().alias("browser_language_raw"),
            ])
            .with_columns([
                pl.col("event_ts").dt.date().alias("event_date"),
                pl.col("battery_raw").str.extract(r"(\d{1,3})", 1).cast(pl.Int16, strict=False).fill_null(-1).alias("battery_pct"),
                pl.col("os_ver_raw").str.extract(r"^(\d+)", 1).cast(pl.Int16, strict=False).fill_null(-1).alias("os_ver_major"),
                pl.col("screen_raw").str.extract(r"^(\d+)", 1).cast(pl.Int16, strict=False).fill_null(-1).alias("screen_w"),
                pl.col("screen_raw").str.extract(r"x(\d+)$", 1).cast(pl.Int16, strict=False).fill_null(-1).alias("screen_h"),
                pl.col("accept_language_raw").str.extract(r"([a-z]{2})", 1).fill_null("na").alias("accept_lang_primary_raw"),
                pl.col("browser_language_raw").str.extract(r"([a-z]{2})", 1).fill_null("na").alias("browser_lang_primary_raw"),
            ])
            .with_columns([
                pl.col("accept_lang_primary_raw").cast(pl.Categorical).to_physical().cast(pl.Int32).alias("accept_lang_primary"),
                pl.col("browser_lang_primary_raw").cast(pl.Categorical).to_physical().cast(pl.Int32).alias("browser_lang_primary"),
                (pl.col("amt").is_null() | ~pl.col("amt").is_finite()).cast(pl.Int8).alias("amt_missing"),
                (pl.col("currency_iso_cd") < 0).cast(pl.Int8).alias("currency_missing"),
                (pl.col("mcc_code_i") < 0).cast(pl.Int8).alias("mcc_missing"),
                (pl.col("pos_cd") < 0).cast(pl.Int8).alias("pos_missing"),
                (pl.col("timezone_i") < 0).cast(pl.Int8).alias("timezone_missing"),
                pl.col("session_id_i").is_null().cast(pl.Int8).alias("session_missing"),
                (pl.col("operating_system_type_i") < 0).cast(pl.Int8).alias("os_missing"),
                ((pl.col("screen_w") < 0) | (pl.col("screen_h") < 0)).cast(pl.Int8).alias("screen_missing"),
                (pl.col("battery_pct") < 0).cast(pl.Int8).alias("battery_missing"),
                (pl.col("accept_language_raw") == "").cast(pl.Int8).alias("accept_lang_missing"),
                (pl.col("browser_language_raw") == "").cast(pl.Int8).alias("browser_lang_missing"),
            ])
            .with_columns([
                ((pl.col("os_missing") == 1) & (pl.col("screen_missing") == 1) & (pl.col("battery_missing") == 1)).cast(pl.Int8).alias("device_missing_bundle"),
                pl.col("amt").fill_null(0.0).abs().cast(pl.Float32).alias("amt_abs"),
                pl.col("amt").fill_null(0.0).sign().lt(0).cast(pl.Int8).alias("amt_is_negative"),
                pl.when(pl.col("amt").fill_null(0.0).abs() > 0)
                  .then(pl.col("amt").fill_null(0.0).abs().log1p())
                  .otherwise(0.0)
                  .cast(pl.Float32)
                  .alias("amt_log_abs"),
                pl.col("event_ts").dt.hour().cast(pl.Int8).alias("hour"),
                pl.col("event_ts").dt.weekday().cast(pl.Int8).alias("weekday"),
                pl.col("event_ts").dt.day().cast(pl.Int8).alias("day"),
                pl.col("event_ts").dt.month().cast(pl.Int8).alias("month"),
                pl.col("event_ts").dt.weekday().is_in([5, 6]).cast(pl.Int8).alias("is_weekend"),
                ((pl.col("event_ts").dt.epoch("s") - pl.lit(pd.Timestamp("2023-10-01").value // 10**9)) // 86400).cast(pl.Int32).alias("days_from_start"),
                (pl.col("screen_w").cast(pl.Int32) * pl.col("screen_h").cast(pl.Int32)).cast(pl.Int32).alias("screen_pixels"),
                pl.when((pl.col("screen_h") > 0) & (pl.col("screen_w") > 0))
                  .then((pl.col("screen_w").cast(pl.Float32) / pl.col("screen_h").cast(pl.Float32)).cast(pl.Float32))
                  .otherwise(0.0)
                  .alias("screen_ratio"),
                (pl.col("period") == "test").cast(pl.Int8).alias("is_test"),
                (pl.col("period") == "pretest").cast(pl.Int8).alias("is_pretest"),
                ((pl.col("period") == "train") & pl.col("target").is_not_null()).cast(pl.Int8).alias("is_train_labeled"),
                pl.when((pl.col("period") == "train") & (pl.col("target") == 1)).then(2)
                  .when((pl.col("period") == "train") & (pl.col("target") == 0)).then(1)
                  .when((pl.col("period") == "train") & pl.col("target").is_null()).then(0)
                  .otherwise(-1)
                  .cast(pl.Int8)
                  .alias("target_kind"),
                pl.when((pl.col("period") == "train") & (pl.col("target") == 1)).then(1.0)
                  .when((pl.col("period") == "train")).then(0.0)
                  .otherwise(None)
                  .cast(pl.Float32)
                  .alias("label"),
            ])
            .sort(["customer_id", "event_ts", "event_id"])
            .with_columns([
                pl.col("event_date").min().over("customer_id").alias("customer_first_date"),
            ])
            .with_columns([
                (pl.col("event_date") - pl.col("customer_first_date")).dt.total_days().cast(pl.Int16).alias("customer_recency_days")
            ])
            .drop(["event_dttm", "operaton_amt", "mcc_code", "timezone", "session_id", "operating_system_type",
                   "developer_tools", "phone_voip_call_state", "web_rdp_connection", "compromised", "battery",
                   "device_system_version", "screen_size", "accept_language", "browser_language", "battery_raw",
                   "os_ver_raw", "screen_raw", "accept_lang_primary_raw", "browser_lang_primary_raw", "customer_first_date"])
        )
        return lf

    def build_base_shard(self, part_id: int) -> Path:
        out_path = self.cache_dir / f"base_part_{part_id}.parquet"
        if out_path.exists() and not self.cfg.force_rebuild_features:
            return out_path
        lf = self._normalize_lazy(self._period_frames_for_part(part_id))
        df = lf.collect(streaming=True)
        df.write_parquet(out_path)
        del df
        gc.collect()
        return out_path


def add_causal_customer_features(pdf: pd.DataFrame) -> pd.DataFrame:
    n = len(pdf)
    ts = (pdf["event_ts"].astype("int64") // 10**9).to_numpy(np.int64)
    cust = pdf["customer_id"].to_numpy()
    amt = pdf["amt"].to_numpy(np.float32)
    event_type = pdf["event_type_nm"].to_numpy(np.int32)
    event_desc = pdf["event_desc"].to_numpy(np.int64)
    mcc = pdf["mcc_code_i"].to_numpy(np.int32)
    subtype = pdf["channel_indicator_sub_type"].to_numpy(np.int32)
    timezone_i = pdf["timezone_i"].to_numpy(np.int32)
    os_i = pdf["operating_system_type_i"].to_numpy(np.int32)
    session_missing = pdf["session_missing"].to_numpy(np.int8)
    session_id = pdf["session_id_i"].fillna(-1).to_numpy(np.int64)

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
        "is_new_timezone": np.ones(n, dtype=np.int8),
        "is_new_os": np.ones(n, dtype=np.int8),
        "is_new_channel_subtype": np.ones(n, dtype=np.int8),
    }
    for win in WINDOWS_SECONDS:
        out[f"cnt_{win}"] = np.zeros(n, dtype=np.int16)
        out[f"amt_sum_{win}"] = np.zeros(n, dtype=np.float32)
        out[f"amt_max_{win}"] = np.zeros(n, dtype=np.float32)

    i = 0
    while i < n:
        j = i + 1
        c = cust[i]
        while j < n and cust[j] == c:
            j += 1

        seg_ts = ts[i:j]
        seg_amt = amt[i:j]
        seg_type = event_type[i:j]
        seg_desc = event_desc[i:j]
        seg_mcc = mcc[i:j]
        seg_subtype = subtype[i:j]
        seg_tz = timezone_i[i:j]
        seg_os = os_i[i:j]
        seg_sess_missing = session_missing[i:j]
        seg_sess = session_id[i:j]

        lefts = {w: 0 for w in WINDOWS_SECONDS}
        prefix_amt = np.zeros(len(seg_amt) + 1, dtype=np.float64)
        prefix_amt[1:] = np.cumsum(seg_amt, dtype=np.float64)
        max_deques = {w: deque() for w in WINDOWS_SECONDS}

        sum_amt = 0.0
        sum_sq = 0.0
        prev_ts = None
        prev_amt = None
        last_by_type: Dict[int, int] = {}
        last_by_desc: Dict[int, int] = {}
        last_by_session: Dict[int, int] = {}
        cnt_type: Dict[int, int] = {}
        cnt_desc: Dict[int, int] = {}
        cnt_mcc: Dict[int, int] = {}
        cnt_subtype: Dict[int, int] = {}
        seen_desc = set()
        seen_mcc = set()
        seen_tz = set()
        seen_os = set()
        seen_subtype = set()
        current_day = None
        day_count = 0

        for k in range(len(seg_ts)):
            gi = i + k
            t = int(seg_ts[k])
            a = float(seg_amt[k])
            tp = int(seg_type[k])
            ds = int(seg_desc[k])
            mc = int(seg_mcc[k])
            st = int(seg_subtype[k])
            tz = int(seg_tz[k])
            os_ = int(seg_os[k])
            sess = int(seg_sess[k])

            out["cust_prev_events"][gi] = k
            if k > 0:
                mean = sum_amt / k
                var = max(sum_sq / k - mean * mean, 0.0)
                out["cust_prev_amt_mean"][gi] = np.float32(mean)
                out["cust_prev_amt_std"][gi] = np.float32(np.sqrt(var))
                out["sec_since_prev_event"][gi] = min(int(t - prev_ts), 10**9)
                out["amt_delta_prev"][gi] = np.float32(a - prev_amt)
                out["amt_ratio_prev"][gi] = np.float32(a / (abs(prev_amt) + 1e-3))

            day = t // 86400
            if current_day is None:
                current_day = day
                day_count = 0
            elif day != current_day:
                current_day = day
                day_count = k
            out["events_before_today"][gi] = day_count

            out["cnt_prev_same_type"][gi] = min(cnt_type.get(tp, 0), 32767)
            out["cnt_prev_same_desc"][gi] = min(cnt_desc.get(ds, 0), 32767)
            out["cnt_prev_same_mcc"][gi] = min(cnt_mcc.get(mc, 0), 32767)
            out["cnt_prev_same_subtype"][gi] = min(cnt_subtype.get(st, 0), 32767)
            if tp in last_by_type:
                out["sec_since_prev_same_type"][gi] = min(t - last_by_type[tp], 10**9)
            if ds in last_by_desc:
                out["sec_since_prev_same_desc"][gi] = min(t - last_by_desc[ds], 10**9)
            if seg_sess_missing[k] == 0 and sess in last_by_session:
                out["sec_since_prev_same_session"][gi] = min(t - last_by_session[sess], 10**9)

            out["is_new_event_desc"][gi] = 0 if ds in seen_desc else 1
            out["is_new_mcc"][gi] = 0 if mc in seen_mcc else 1
            out["is_new_timezone"][gi] = 0 if tz in seen_tz else 1
            out["is_new_os"][gi] = 0 if os_ in seen_os else 1
            out["is_new_channel_subtype"][gi] = 0 if st in seen_subtype else 1

            for win_name, win_sec in WINDOWS_SECONDS.items():
                left = lefts[win_name]
                while left < k and seg_ts[left] < t - win_sec:
                    left += 1
                lefts[win_name] = left
                cnt = k - left
                out[f"cnt_{win_name}"][gi] = min(cnt, 32767)
                if cnt > 0:
                    out[f"amt_sum_{win_name}"][gi] = np.float32(prefix_amt[k] - prefix_amt[left])
                dq = max_deques[win_name]
                while dq and dq[0][0] < left:
                    dq.popleft()
                out[f"amt_max_{win_name}"][gi] = np.float32(dq[0][1] if dq else 0.0)
                curr_abs = abs(a)
                while dq and dq[-1][1] <= curr_abs:
                    dq.pop()
                dq.append((k, curr_abs))

            sum_amt += a
            sum_sq += a * a
            prev_ts = t
            prev_amt = a
            last_by_type[tp] = t
            last_by_desc[ds] = t
            if seg_sess_missing[k] == 0:
                last_by_session[sess] = t
            cnt_type[tp] = cnt_type.get(tp, 0) + 1
            cnt_desc[ds] = cnt_desc.get(ds, 0) + 1
            cnt_mcc[mc] = cnt_mcc.get(mc, 0) + 1
            cnt_subtype[st] = cnt_subtype.get(st, 0) + 1
            seen_desc.add(ds)
            seen_mcc.add(mc)
            seen_tz.add(tz)
            seen_os.add(os_)
            seen_subtype.add(st)

        i = j

    feat = pd.DataFrame(out, index=pdf.index)
    pdf = pd.concat([pdf, feat], axis=1)
    for win in WINDOWS_SECONDS:
        pdf[f"amt_mean_{win}"] = np.where(pdf[f"cnt_{win}"] > 0, pdf[f"amt_sum_{win}"] / pdf[f"cnt_{win}"], 0.0).astype(np.float32)
    pdf["cnt_10m_to_1h_ratio"] = np.where(pdf["cnt_1h"] > 0, pdf["cnt_10m"] / pdf["cnt_1h"], 0.0).astype(np.float32)
    pdf["cnt_1h_to_24h_ratio"] = np.where(pdf["cnt_24h"] > 0, pdf["cnt_1h"] / pdf["cnt_24h"], 0.0).astype(np.float32)
    pdf["amt_1h_to_24h_ratio"] = np.where(np.abs(pdf["amt_sum_24h"]) > 1e-6, pdf["amt_sum_1h"] / pdf["amt_sum_24h"], 0.0).astype(np.float32)
    pdf["amt_24h_to_7d_ratio"] = np.where(np.abs(pdf["amt_sum_7d"]) > 1e-6, pdf["amt_sum_24h"] / pdf["amt_sum_7d"], 0.0).astype(np.float32)
    pdf["amt_vs_cust_mean"] = np.where(np.abs(pdf["cust_prev_amt_mean"]) > 1e-6, pdf["amt_abs"] / (np.abs(pdf["cust_prev_amt_mean"]) + 1e-3), 0.0).astype(np.float32)
    pdf["amt_z_by_customer"] = np.where(pdf["cust_prev_amt_std"] > 1e-6, (pdf["amt"] - pdf["cust_prev_amt_mean"]) / (pdf["cust_prev_amt_std"] + 1e-3), 0.0).astype(np.float32)
    return pdf


def compact_dtypes(pdf: pd.DataFrame) -> pd.DataFrame:
    for c in pdf.columns:
        if pd.api.types.is_float_dtype(pdf[c]):
            if pdf[c].dtype != np.float32:
                pdf[c] = pdf[c].astype(np.float32)
        elif pd.api.types.is_integer_dtype(pdf[c]):
            mn = pdf[c].min()
            mx = pdf[c].max()
            if mn >= -128 and mx <= 127:
                pdf[c] = pdf[c].astype(np.int8)
            elif mn >= -32768 and mx <= 32767:
                pdf[c] = pdf[c].astype(np.int16)
            elif mn >= -2147483648 and mx <= 2147483647:
                pdf[c] = pdf[c].astype(np.int32)
    return pdf


def build_feature_shard(base_path: Path, out_path: Path) -> Path:
    if out_path.exists():
        return out_path
    pdf = pl.read_parquet(base_path).to_pandas()
    pdf = pdf.sort_values(["customer_id", "event_ts", "event_id"], kind="mergesort").reset_index(drop=True)
    pdf = add_causal_customer_features(pdf)
    pdf = pdf.loc[pdf["period"] != "pretrain"].copy().reset_index(drop=True)
    pdf = compact_dtypes(pdf)
    pl.from_pandas(pdf).write_parquet(out_path)
    del pdf
    gc.collect()
    return out_path


def combine_feature_shards(shard_paths: Sequence[Path], out_path: Path) -> Path:
    if out_path.exists():
        return out_path
    frames = [pl.scan_parquet(str(p)) for p in shard_paths]
    pl.concat(frames, how="vertical_relaxed").sink_parquet(str(out_path))
    return out_path


def green_keep_mask(event_id: pd.Series, customer_id: pd.Series, event_ts: pd.Series, cfg: PipelineConfig) -> np.ndarray:
    border = pd.Timestamp(cfg.neg_border)
    recent = event_ts >= border
    h = pd.util.hash_pandas_object(pd.DataFrame({"e": event_id, "c": customer_id}), index=False).to_numpy(np.uint64)
    keep_recent = (h % np.uint64(cfg.neg_mod_recent)) == 0
    keep_old = ((h // np.uint64(13)) % np.uint64(cfg.neg_mod_old)) == 0
    return np.where(recent.to_numpy(), keep_recent, keep_old)


def te_name(keys: Sequence[str]) -> str:
    return "te__" + "__".join(keys)


def apply_target_encodings(train_df: pd.DataFrame, apply_df: pd.DataFrame, target_col: str, *, min_count: int = 30, prior_weight: float = 200.0, encode_train: bool = False) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    base_rate = float(train_df[target_col].mean()) if len(train_df) else 0.0
    train_df = train_df.copy()
    apply_df = apply_df.copy()
    te_cols: List[str] = []
    for keys in TE_KEYS:
        col = te_name(keys)
        cnt_col = f"{col}__cnt"
        stats = train_df.groupby(list(keys), dropna=False)[target_col].agg(["sum", "count"]).reset_index()
        stats[col] = (stats["sum"] + prior_weight * base_rate) / (stats["count"] + prior_weight)
        stats.loc[stats["count"] < min_count, col] = base_rate
        stats[cnt_col] = stats["count"].astype(np.int32)
        stats = stats.drop(columns=["sum", "count"])
        apply_df = apply_df.merge(stats, on=list(keys), how="left")
        apply_df[col] = apply_df[col].fillna(base_rate).astype(np.float32)
        apply_df[cnt_col] = apply_df[cnt_col].fillna(0).astype(np.int32)
        if encode_train:
            train_df = train_df.merge(stats, on=list(keys), how="left")
            train_df[col] = train_df[col].fillna(base_rate).astype(np.float32)
            train_df[cnt_col] = train_df[cnt_col].fillna(0).astype(np.int32)
        else:
            train_df[col] = np.float32(base_rate)
            train_df[cnt_col] = np.int32(0)
        te_cols.extend([col, cnt_col])
    return train_df, apply_df, te_cols


def get_lgb_params(use_gpu: bool, seed: int, expert: str) -> dict:
    params = dict(LGB_BASE_PARAMS)
    params["seed"] = seed
    if use_gpu:
        params.update({"device_type": "gpu", "gpu_platform_id": 0, "gpu_device_id": 0})
    if expert == "recent":
        params.update(dict(num_leaves=191, learning_rate=0.035, lambda_l2=10.0, min_data_in_leaf=80))
    elif expert == "susp":
        params.update(dict(num_leaves=127, learning_rate=0.04, lambda_l1=1.0, lambda_l2=6.0))
    elif expert == "hardneg":
        params.update(dict(num_leaves=255, learning_rate=0.03, lambda_l1=3.0, lambda_l2=12.0, min_data_in_leaf=150))
    return params


def build_base_masks(df: pd.DataFrame, fold: FoldSpec, cfg: PipelineConfig) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    is_train = df["period"].eq("train").to_numpy()
    ts = df["event_ts"]
    train_core = is_train & (ts <= fold.train_end).to_numpy()
    valid = is_train & (ts >= fold.valid_start).to_numpy() & (ts <= fold.valid_end).to_numpy()
    target_kind = df["target_kind"].to_numpy()
    green_train = train_core & (target_kind == 0)
    keep_green = np.zeros(len(df), dtype=bool)
    if green_train.any():
        keep_green[green_train] = green_keep_mask(df.loc[green_train, "event_id"], df.loc[green_train, "customer_id"], df.loc[green_train, "event_ts"], cfg)
    train_mask = train_core & (target_kind != 0)
    train_mask |= keep_green
    weight = np.ones(len(df), dtype=np.float32)
    weight[train_mask & (ts >= pd.Timestamp("2025-04-01")).to_numpy()] *= 1.25
    weight[train_mask & (target_kind == 2)] *= 1.8
    return train_mask, valid, weight


def build_recent_masks(df: pd.DataFrame, fold: FoldSpec, cfg: PipelineConfig) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    train_mask, valid, weight = build_base_masks(df, fold, cfg)
    recent_border = fold.train_end - pd.Timedelta(days=75)
    keep = (df["event_ts"] >= recent_border).to_numpy() | (df["target_kind"].to_numpy() == 2)
    train_mask &= keep
    weight[train_mask] *= 1.1
    return train_mask, valid, weight


def build_susp_labels(df: pd.DataFrame) -> pd.Series:
    tk = df["target_kind"]
    return pd.Series(np.where(tk == 0, 0.0, np.where(tk.isin([1, 2]), 1.0, np.nan)), index=df.index, dtype=np.float32)


def build_susp_masks(df: pd.DataFrame, fold: FoldSpec, cfg: PipelineConfig) -> Tuple[np.ndarray, np.ndarray, np.ndarray, pd.Series]:
    y = build_susp_labels(df)
    is_train = df["period"].eq("train").to_numpy()
    ts = df["event_ts"]
    train_core = is_train & (ts <= fold.train_end).to_numpy() & y.notna().to_numpy()
    valid = is_train & (ts >= fold.valid_start).to_numpy() & (ts <= fold.valid_end).to_numpy() & y.notna().to_numpy()
    target_kind = df["target_kind"].to_numpy()
    green_train = train_core & (target_kind == 0)
    keep_green = np.zeros(len(df), dtype=bool)
    if green_train.any():
        keep_green[green_train] = green_keep_mask(df.loc[green_train, "event_id"], df.loc[green_train, "customer_id"], df.loc[green_train, "event_ts"], cfg)
    train_mask = train_core & (target_kind != 0)
    train_mask |= keep_green
    weight = np.ones(len(df), dtype=np.float32)
    weight[train_mask & (target_kind == 2)] *= 1.4
    return train_mask, valid, weight, y


def build_hardneg_masks(df: pd.DataFrame, fold: FoldSpec, main_oof: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    is_train = df["period"].eq("train").to_numpy()
    ts = df["event_ts"]
    target_kind = df["target_kind"].to_numpy()
    train_core = is_train & (ts <= fold.train_end).to_numpy()
    valid = is_train & (ts >= fold.valid_start).to_numpy() & (ts <= fold.valid_end).to_numpy()
    green_core = train_core & (target_kind == 0)
    thr = np.nanquantile(main_oof[green_core], 0.97) if np.any(np.isfinite(main_oof[green_core])) else 1.1
    hard_green = green_core & np.nan_to_num(main_oof, nan=0.0) >= thr
    train_mask = (train_core & (target_kind == 2)) | (train_core & (target_kind == 1)) | hard_green
    weight = np.ones(len(df), dtype=np.float32)
    weight[train_mask & (target_kind == 2)] *= 1.8
    weight[train_mask & (target_kind == 1)] *= 1.15
    return train_mask, valid, weight


def train_oof_expert(df: pd.DataFrame, feature_cols: Sequence[str], cat_cols: Sequence[str], cfg: PipelineConfig, expert_name: str, *, mode: str, main_oof: np.ndarray | None = None) -> Tuple[np.ndarray, Dict[str, float]]:
    oof = np.full(len(df), np.nan, dtype=np.float32)
    fold_aps: List[float] = []
    for fold_idx, fold in enumerate(cfg.folds):
        if mode == "main":
            train_mask, valid_mask, weight = build_base_masks(df, fold, cfg)
            y_all = df["label"]
        elif mode == "recent":
            train_mask, valid_mask, weight = build_recent_masks(df, fold, cfg)
            y_all = df["label"]
        elif mode == "susp":
            train_mask, valid_mask, weight, y_all = build_susp_masks(df, fold, cfg)
        elif mode == "hardneg":
            assert main_oof is not None
            train_mask, valid_mask, weight = build_hardneg_masks(df, fold, main_oof)
            y_all = pd.Series(np.where(df["target_kind"] == 2, 1.0, np.where(df["target_kind"].isin([0, 1]), 0.0, np.nan)), index=df.index, dtype=np.float32)
        else:
            raise ValueError(mode)

        valid_mask = valid_mask & y_all.notna().to_numpy()
        if not valid_mask.any() or not train_mask.any():
            continue
        train_cols = list(dict.fromkeys(list(feature_cols) + [target_col for keys in TE_KEYS for target_col in keys]))
        train_df = df.loc[train_mask, train_cols].copy()
        train_df["y"] = y_all.loc[train_mask].astype(np.float32).to_numpy()
        valid_df = df.loc[valid_mask, train_cols].copy()
        train_df, valid_df, te_cols = apply_target_encodings(train_df, valid_df, "y", encode_train=False)
        feat_cols = list(feature_cols) + te_cols

        X_train = train_df[feat_cols]
        y_train = train_df["y"].to_numpy(np.float32)
        w_train = weight[train_mask].astype(np.float32)
        X_valid = valid_df[feat_cols]
        y_valid = y_all.loc[valid_mask].astype(np.float32).to_numpy()

        dtrain = lgb.Dataset(X_train, label=y_train, weight=w_train, categorical_feature=[c for c in cat_cols if c in feat_cols], free_raw_data=False)
        dvalid = lgb.Dataset(X_valid, label=y_valid, categorical_feature=[c for c in cat_cols if c in feat_cols], reference=dtrain, free_raw_data=False)
        model = lgb.train(
            params=get_lgb_params(cfg.use_gpu, cfg.seed + fold_idx, expert_name),
            train_set=dtrain,
            num_boost_round=5000,
            valid_sets=[dvalid],
            valid_names=["valid"],
            callbacks=[lgb.early_stopping(200, verbose=False), lgb.log_evaluation(period=0)],
        )
        pred_valid = model.predict(X_valid, num_iteration=model.best_iteration)
        oof[np.where(valid_mask)[0]] = pred_valid.astype(np.float32)
        fold_aps.append(float(average_precision_score(y_valid, pred_valid)))
        del train_df, valid_df, X_train, X_valid, dtrain, dvalid, model
        gc.collect()
    return oof, {"folds_ap": fold_aps, "mean_ap": float(np.nanmean(fold_aps)) if fold_aps else np.nan}


def fit_full_main_for_pseudo(df: pd.DataFrame, feature_cols: Sequence[str], cat_cols: Sequence[str], cfg: PipelineConfig) -> lgb.Booster:
    train_mask = (df["period"] == "train").to_numpy()
    target_kind = df["target_kind"].to_numpy()
    green = train_mask & (target_kind == 0)
    keep_green = np.zeros(len(df), dtype=bool)
    if green.any():
        keep_green[green] = green_keep_mask(df.loc[green, "event_id"], df.loc[green, "customer_id"], df.loc[green, "event_ts"], cfg)
    train_mask = (train_mask & (target_kind != 0)) | keep_green
    pretest_mask = df["is_pretest"].to_numpy() == 1
    cols = list(dict.fromkeys(list(feature_cols) + [k for keys in TE_KEYS for k in keys]))
    train_df = df.loc[train_mask, cols].copy()
    train_df["y"] = df.loc[train_mask, "label"].astype(np.float32).to_numpy()
    apply_df = df.loc[pretest_mask, cols].copy()
    train_df, _, te_cols = apply_target_encodings(train_df, apply_df, "y", encode_train=True)
    feat_cols = list(feature_cols) + te_cols
    w = np.ones(len(train_df), dtype=np.float32)
    w[df.loc[train_mask, "target_kind"].to_numpy() == 2] *= 1.8
    dtrain = lgb.Dataset(train_df[feat_cols], label=train_df["y"].to_numpy(), weight=w, categorical_feature=[c for c in cat_cols if c in feat_cols], free_raw_data=False)
    model = lgb.train(params=get_lgb_params(cfg.use_gpu, cfg.seed + 777, "main"), train_set=dtrain, num_boost_round=1400, callbacks=[lgb.log_evaluation(period=0)])
    del train_df, apply_df, dtrain
    gc.collect()
    return model


def build_pseudo_labels(df: pd.DataFrame, feature_cols: Sequence[str], cat_cols: Sequence[str], cfg: PipelineConfig) -> pd.DataFrame:
    df = df.copy()
    df["pseudo_label"] = np.nan
    df["pseudo_weight"] = np.float32(0.0)
    df["pseudo_score"] = np.float32(np.nan)
    if not cfg.pseudo_enable or not (df["is_pretest"].to_numpy() == 1).any():
        return df
    model = fit_full_main_for_pseudo(df, feature_cols, cat_cols, cfg)
    train_mask = (df["period"] == "train").to_numpy()
    pretest_mask = df["is_pretest"].to_numpy() == 1
    cols = list(dict.fromkeys(list(feature_cols) + [k for keys in TE_KEYS for k in keys]))
    train_df = df.loc[train_mask, cols].copy()
    train_df["y"] = df.loc[train_mask, "label"].astype(np.float32).to_numpy()
    apply_df = df.loc[pretest_mask, cols].copy()
    _, apply_df, te_cols = apply_target_encodings(train_df, apply_df, "y", encode_train=False)
    feat_cols = list(feature_cols) + te_cols
    preds = model.predict(apply_df[feat_cols], num_iteration=model.best_iteration or model.current_iteration())
    pos_thr = max(float(np.quantile(preds, cfg.pseudo_pos_q)), cfg.pseudo_min_pos_score)
    neg_thr = min(float(np.quantile(preds, cfg.pseudo_neg_q)), cfg.pseudo_max_neg_score)
    idx = df.index[pretest_mask]
    pos_idx = idx[preds >= pos_thr]
    neg_idx = idx[preds <= neg_thr]
    df.loc[idx, "pseudo_score"] = preds.astype(np.float32)
    df.loc[pos_idx, "pseudo_label"] = 1.0
    df.loc[pos_idx, "pseudo_weight"] = np.float32(cfg.pseudo_weight_pos)
    df.loc[neg_idx, "pseudo_label"] = 0.0
    df.loc[neg_idx, "pseudo_weight"] = np.float32(cfg.pseudo_weight_neg)
    del train_df, apply_df, model
    gc.collect()
    return df


def fit_full_expert_and_predict_test(df: pd.DataFrame, feature_cols: Sequence[str], cat_cols: Sequence[str], cfg: PipelineConfig, expert_name: str, *, mode: str, main_oof: np.ndarray | None = None) -> np.ndarray:
    test_mask = df["is_test"].to_numpy() == 1
    cols = list(dict.fromkeys(list(feature_cols) + [k for keys in TE_KEYS for k in keys]))

    if mode == "main":
        is_train = (df["period"] == "train").to_numpy()
        target_kind = df["target_kind"].to_numpy()
        green = is_train & (target_kind == 0)
        keep_green = np.zeros(len(df), dtype=bool)
        if green.any():
            keep_green[green] = green_keep_mask(df.loc[green, "event_id"], df.loc[green, "customer_id"], df.loc[green, "event_ts"], cfg)
        train_mask = (is_train & (target_kind != 0)) | keep_green
        y = df["label"].copy()
        w = np.ones(len(df), dtype=np.float32)
        w[train_mask & (target_kind == 2)] *= 1.8
        pseudo_use = df["pseudo_label"].notna().to_numpy()
        train_mask |= pseudo_use
        y.loc[pseudo_use] = df.loc[pseudo_use, "pseudo_label"].astype(np.float32)
        w[pseudo_use] = df.loc[pseudo_use, "pseudo_weight"].to_numpy(np.float32)
    elif mode == "recent":
        is_train = (df["period"] == "train").to_numpy()
        target_kind = df["target_kind"].to_numpy()
        green = is_train & (target_kind == 0)
        keep_green = np.zeros(len(df), dtype=bool)
        if green.any():
            keep_green[green] = green_keep_mask(df.loc[green, "event_id"], df.loc[green, "customer_id"], df.loc[green, "event_ts"], cfg)
        train_mask = (is_train & (target_kind != 0)) | keep_green
        recent_border = pd.Timestamp("2025-03-15")
        train_mask &= ((df["event_ts"] >= recent_border).to_numpy() | (target_kind == 2))
        y = df["label"].copy()
        w = np.ones(len(df), dtype=np.float32)
        w[train_mask & (target_kind == 2)] *= 1.8
        pseudo_use = df["pseudo_label"].notna().to_numpy()
        train_mask |= pseudo_use
        y.loc[pseudo_use] = df.loc[pseudo_use, "pseudo_label"].astype(np.float32)
        w[pseudo_use] = df.loc[pseudo_use, "pseudo_weight"].to_numpy(np.float32)
    elif mode == "susp":
        y = build_susp_labels(df)
        is_train = (df["period"] == "train").to_numpy()
        target_kind = df["target_kind"].to_numpy()
        green = is_train & (target_kind == 0)
        keep_green = np.zeros(len(df), dtype=bool)
        if green.any():
            keep_green[green] = green_keep_mask(df.loc[green, "event_id"], df.loc[green, "customer_id"], df.loc[green, "event_ts"], cfg)
        train_mask = ((is_train & (target_kind != 0)) | keep_green) & y.notna().to_numpy()
        w = np.ones(len(df), dtype=np.float32)
        w[train_mask & (target_kind == 2)] *= 1.4
        pseudo_use = df["pseudo_label"].notna().to_numpy()
        train_mask |= pseudo_use
        y.loc[pseudo_use] = np.where(df.loc[pseudo_use, "pseudo_label"].to_numpy() > 0.5, 1.0, 0.0).astype(np.float32)
        w[pseudo_use] = df.loc[pseudo_use, "pseudo_weight"].to_numpy(np.float32)
    elif mode == "hardneg":
        assert main_oof is not None
        y = pd.Series(np.where(df["target_kind"] == 2, 1.0, np.where(df["target_kind"].isin([0, 1]), 0.0, np.nan)), index=df.index, dtype=np.float32)
        is_train = (df["period"] == "train").to_numpy()
        target_kind = df["target_kind"].to_numpy()
        green = is_train & (target_kind == 0)
        thr = np.nanquantile(main_oof[green], 0.97) if np.any(np.isfinite(main_oof[green])) else 1.1
        hard_green = green & (np.nan_to_num(main_oof, nan=0.0) >= thr)
        train_mask = (is_train & (target_kind == 2)) | (is_train & (target_kind == 1)) | hard_green
        w = np.ones(len(df), dtype=np.float32)
        w[train_mask & (target_kind == 2)] *= 1.8
        w[train_mask & (target_kind == 1)] *= 1.15
        pseudo_use = df["pseudo_label"].notna().to_numpy()
        train_mask |= pseudo_use
        y.loc[pseudo_use] = df.loc[pseudo_use, "pseudo_label"].astype(np.float32)
        w[pseudo_use] = df.loc[pseudo_use, "pseudo_weight"].to_numpy(np.float32)
    else:
        raise ValueError(mode)

    train_df = df.loc[train_mask, cols].copy()
    train_df["y"] = y.loc[train_mask].astype(np.float32).to_numpy()
    test_df = df.loc[test_mask, cols].copy()
    train_df, test_df, te_cols = apply_target_encodings(train_df, test_df, "y", encode_train=True)
    feat_cols = list(feature_cols) + te_cols

    dtrain = lgb.Dataset(train_df[feat_cols], label=train_df["y"].to_numpy(np.float32), weight=w[train_mask].astype(np.float32), categorical_feature=[c for c in cat_cols if c in feat_cols], free_raw_data=False)
    model = lgb.train(params=get_lgb_params(cfg.use_gpu, cfg.seed + 1000, expert_name), train_set=dtrain, num_boost_round=1800, callbacks=[lgb.log_evaluation(period=0)])
    pred_test = model.predict(test_df[feat_cols], num_iteration=model.best_iteration or model.current_iteration()).astype(np.float32)
    del train_df, test_df, dtrain, model
    gc.collect()
    return pred_test


def fit_meta_model(meta_train: pd.DataFrame, meta_test: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, LogisticRegression]:
    feat_cols = [c for c in meta_train.columns if c.startswith("pred_") or c.startswith("ctx_") or c.startswith("diff_")]
    model = LogisticRegression(C=0.2, solver="liblinear", max_iter=300)
    X = meta_train[feat_cols].fillna(0.0)
    y = meta_train["label"].astype(int)
    model.fit(X, y)
    pred_oof = model.predict_proba(X)[:, 1].astype(np.float32)
    pred_test = model.predict_proba(meta_test[feat_cols].fillna(0.0))[:, 1].astype(np.float32)
    return pred_oof, pred_test, model


def main(cfg: PipelineConfig) -> None:
    seed_everything(cfg.seed)
    out_dir = Path(cfg.out_dir)
    cache_dir = Path(cfg.cache_dir)
    ensure_dir(out_dir)
    ensure_dir(cache_dir)

    builder = DataBuilder(cfg)
    feat_shards: List[Path] = []
    for part_id in range(1, cfg.n_parts + 1):
        print(f"[build] part {part_id}: base")
        base_path = builder.build_base_shard(part_id)
        print(f"[build] part {part_id}: features")
        feat_path = build_feature_shard(base_path, cache_dir / f"features_part_{part_id}.parquet")
        feat_shards.append(feat_path)

    combined_path = combine_feature_shards(feat_shards, cache_dir / "features_modeling_all.parquet")
    print("[load] combined modeling table")
    df = pl.read_parquet(combined_path).to_pandas()
    df = df.sort_values(["customer_id", "event_ts", "event_id"], kind="mergesort").reset_index(drop=True)
    df["week_idx"] = np.where(
        df["period"].isin(["pretest", "test"]),
        ((df["event_ts"] - pd.Timestamp("2025-06-01")).dt.days // 7 + 1).clip(lower=1),
        ((df["event_ts"] - pd.Timestamp("2025-04-01")).dt.days // 7 + 1).clip(lower=1),
    ).astype(np.int16)
    df = compact_dtypes(df)

    feature_cols = [c for c in list(dict.fromkeys(BASE_NUMERIC_COLS + HIGH_CARD_CAT_COLS)) if c in df.columns]
    cat_cols = [c for c in HIGH_CARD_CAT_COLS if c in feature_cols]

    print("[pseudo] scoring pretest")
    df = build_pseudo_labels(df, feature_cols, cat_cols, cfg)

    print("[train] OOF main")
    main_oof, main_info = train_oof_expert(df, feature_cols, cat_cols, cfg, "main", mode="main")
    print("[train] OOF recent")
    recent_oof, recent_info = train_oof_expert(df, feature_cols, cat_cols, cfg, "recent", mode="recent")
    print("[train] OOF susp")
    susp_oof, susp_info = train_oof_expert(df, feature_cols, cat_cols, cfg, "susp", mode="susp")
    print("[train] OOF hardneg")
    hard_oof, hard_info = train_oof_expert(df, feature_cols, cat_cols, cfg, "hardneg", mode="hardneg", main_oof=main_oof)

    print("[train] final main -> test")
    main_test = fit_full_expert_and_predict_test(df, feature_cols, cat_cols, cfg, "main", mode="main")
    print("[train] final recent -> test")
    recent_test = fit_full_expert_and_predict_test(df, feature_cols, cat_cols, cfg, "recent", mode="recent")
    print("[train] final susp -> test")
    susp_test = fit_full_expert_and_predict_test(df, feature_cols, cat_cols, cfg, "susp", mode="susp")
    print("[train] final hardneg -> test")
    hard_test = fit_full_expert_and_predict_test(df, feature_cols, cat_cols, cfg, "hardneg", mode="hardneg", main_oof=main_oof)

    labeled_train_mask = ((df["period"] == "train") & df["label"].notna()).to_numpy()
    test_mask = (df["is_test"] == 1).to_numpy()
    meta_train = pd.DataFrame({
        "event_id": df.loc[labeled_train_mask, "event_id"].astype(np.int64).to_numpy(),
        "label": df.loc[labeled_train_mask, "label"].astype(np.float32).to_numpy(),
        "pred_main": main_oof[labeled_train_mask],
        "pred_recent": recent_oof[labeled_train_mask],
        "pred_susp": susp_oof[labeled_train_mask],
        "pred_hard": hard_oof[labeled_train_mask],
        "ctx_cnt_1h": df.loc[labeled_train_mask, "cnt_1h"].to_numpy(np.float32),
        "ctx_cnt_24h": df.loc[labeled_train_mask, "cnt_24h"].to_numpy(np.float32),
        "ctx_amt_z": df.loc[labeled_train_mask, "amt_z_by_customer"].to_numpy(np.float32),
        "ctx_new_desc": df.loc[labeled_train_mask, "is_new_event_desc"].to_numpy(np.float32),
        "ctx_new_tz": df.loc[labeled_train_mask, "is_new_timezone"].to_numpy(np.float32),
        "ctx_dev_miss": df.loc[labeled_train_mask, "device_missing_bundle"].to_numpy(np.float32),
    })
    meta_test = pd.DataFrame({
        "event_id": df.loc[test_mask, "event_id"].astype(np.int64).to_numpy(),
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

    submission = pd.DataFrame({"event_id": meta_test["event_id"], "predict": meta_test_pred.astype(np.float32)}).sort_values("event_id")
    submission.to_csv(out_dir / "submission.csv", index=False)
    pl.from_pandas(meta_train.assign(meta_pred=meta_oof_pred)).write_parquet(out_dir / "meta_oof.parquet")
    pl.from_pandas(meta_test.assign(meta_pred=meta_test_pred)).write_parquet(out_dir / "meta_test.parquet")

    run_info = {
        "config": asdict(cfg),
        "n_rows": int(len(df)),
        "n_test": int(test_mask.sum()),
        "n_pseudo_pos": int(np.sum(df["pseudo_label"] == 1.0)),
        "n_pseudo_neg": int(np.sum(df["pseudo_label"] == 0.0)),
        "main": main_info,
        "recent": recent_info,
        "susp": susp_info,
        "hardneg": hard_info,
        "meta_ap": meta_ap,
    }
    with open(out_dir / "run_info.json", "w", encoding="utf-8") as f:
        json.dump(run_info, f, ensure_ascii=False, indent=2, default=json_default)
    print(json.dumps(run_info, ensure_ascii=False, indent=2, default=json_default))
    print(f"Saved submission -> {out_dir / 'submission.csv'}")


def parse_args() -> PipelineConfig:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=str, default="guardian_data")
    p.add_argument("--out-dir", type=str, default="out_guardian_lgbm_pseudo")
    p.add_argument("--cache-dir", type=str, default="cache_guardian_lgbm_pseudo")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--use-gpu", action="store_true")
    p.add_argument("--force-rebuild-features", action="store_true")
    p.add_argument("--pseudo-disable", action="store_true")
    p.add_argument("--pseudo-pos-q", type=float, default=0.9985)
    p.add_argument("--pseudo-neg-q", type=float, default=0.05)
    p.add_argument("--pseudo-weight-pos", type=float, default=0.45)
    p.add_argument("--pseudo-weight-neg", type=float, default=0.20)
    p.add_argument("--neg-mod-old", type=int, default=30)
    p.add_argument("--neg-mod-recent", type=int, default=10)
    args = p.parse_args()
    return PipelineConfig(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        cache_dir=args.cache_dir,
        seed=args.seed,
        use_gpu=args.use_gpu,
        force_rebuild_features=args.force_rebuild_features,
        pseudo_enable=not args.pseudo_disable,
        pseudo_pos_q=args.pseudo_pos_q,
        pseudo_neg_q=args.pseudo_neg_q,
        pseudo_weight_pos=args.pseudo_weight_pos,
        pseudo_weight_neg=args.pseudo_weight_neg,
        neg_mod_old=args.neg_mod_old,
        neg_mod_recent=args.neg_mod_recent,
    )


if __name__ == "__main__":
    cfg = parse_args()
    main(cfg)
