
#!/usr/bin/env python3
"""
Data Fusion Contest 2026 / Task 1 "Страж"
CatBoost pipeline rewritten in the same workflow style as the strong LightGBM pipeline.

What is preserved from the notebook:
- same feature logic
- same negative sampling
- same 4-model scheme:
    1) main: red vs all sampled
    2) recent: red vs all on recent regime + all labeled
    3) susp: (red + yellow) vs green
    4) rg: red vs yellow on labeled only
- same product-combiner and blend search
- same feature/priors caching in parquet

What is aligned with the LightGBM pipeline:
- honest OOT validation via a dedicated val_honest feature table
- validation feature tables are rebuilt with label-history truncated at VAL_START
- category priors for validation are rebuilt only on history before VAL_START
- numeric imputers for validation are fit only on train-before-VAL_START rows
- pseudo-labeled rows use a single sample_weight_mult that multiplies task-specific base weights

Final inference keeps full-train history and full-train priors, as in the original notebook.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import sys
import time
import warnings
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import polars as pl
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import average_precision_score

warnings.filterwarnings("ignore")

pl.Config.set_tbl_rows(12)
pl.Config.set_tbl_cols(200)

BASE_COLS = [
    "customer_id", "event_id", "event_dttm", "event_type_nm", "event_desc",
    "channel_indicator_type", "channel_indicator_sub_type", "operaton_amt", "currency_iso_cd",
    "mcc_code", "pos_cd", "timezone", "session_id", "operating_system_type",
    "battery", "device_system_version", "screen_size", "developer_tools",
    "phone_voip_call_state", "web_rdp_connection", "compromised",
]


FINAL_FEATURE_COLS = [
    # raw / categorical
    "customer_id", "event_type_nm", "event_desc", "channel_indicator_type",
    "channel_indicator_sub_type", "currency_iso_cd", "mcc_code_i", "pos_cd", "timezone",
    "operating_system_type", "phone_voip_call_state", "web_rdp_connection",
    "developer_tools_i", "compromised_i", "device_fp",
    "pair_event_type_subtype", "pair_event_desc_mcc", "pair_timezone_os", "pair_mcc_pos",
    # prior-support categorical keys (dropped after prior joins)
    "pair_timezone_subtype", "pair_os_subtype", "pair_daypart_subtype",
    "pair_daypart_timezone", "pair_type_mcc",
    # event numeric
    "amt", "amt_log_abs", "amt_is_negative", "hour", "weekday", "day", "month",
    "is_weekend", "is_night", "is_work_hours", "daypart", "event_day_number", "battery_pct",
    "os_ver_major", "screen_w", "screen_h", "screen_pixels", "screen_ratio", "session_id",
    # user history / sequence
    "cust_prev_events", "cust_prev_amt_mean", "cust_prev_amt_std", "cust_prev_amt_max",
    "sec_since_prev_event", "amt_delta_prev", "amt_delta_user_mean", "amt_abs_ratio_prev",
    "amt_abs_to_user_mean", "amt_abs_to_user_max", "amt_zscore_user",
    "cnt_prev_same_type", "cnt_prev_same_desc", "cnt_prev_same_mcc", "cnt_prev_same_subtype",
    "cnt_prev_same_session", "cnt_prev_same_timezone", "cnt_prev_same_os", "cnt_prev_same_device",
    "cnt_prev_same_daypart",
    "share_prev_same_type", "share_prev_same_desc", "share_prev_same_mcc", "share_prev_same_subtype",
    "share_prev_same_session", "share_prev_same_timezone", "share_prev_same_os", "share_prev_same_device",
    "share_prev_same_daypart",
    "sec_since_prev_same_type", "sec_since_prev_same_desc", "sec_since_prev_same_mcc",
    "sec_since_prev_same_subtype", "sec_since_prev_same_session", "sec_since_prev_same_timezone",
    "sec_since_prev_same_os", "sec_since_prev_same_device", "sec_since_prev_same_daypart",
    "is_new_desc_for_user", "is_new_mcc_for_user", "is_new_subtype_for_user",
    "is_new_timezone_for_user", "is_new_os_for_user", "is_new_device_for_user",
    "changed_desc_from_prev", "changed_mcc_from_prev", "changed_subtype_from_prev",
    "changed_timezone_from_prev", "changed_os_from_prev", "changed_session_from_prev",
    "changed_device_from_prev",
    "events_before_today", "day_prev_amt_sum",
    # session dynamics
    "session_prev_amt_sum", "session_prev_amt_mean", "sec_since_session_start", "is_first_event_in_session",
    # short-term user windows
    "cust_prev_cnt_last_5", "cust_prev_amt_sum_last_5", "cust_prev_amt_mean_last_5",
    "cust_prev_amt_std_last_5", "cust_prev_neg_share_last_5", "cust_prev_night_share_last_5",
    "cust_prev_weekend_share_last_5", "cust_prev_red_lbl_cnt_last_5", "cust_prev_yellow_lbl_cnt_last_5",
    "cust_prev_red_lbl_rate_last_5",
    "cust_prev_cnt_last_20", "cust_prev_amt_sum_last_20", "cust_prev_amt_mean_last_20",
    "cust_prev_amt_std_last_20", "cust_prev_neg_share_last_20", "cust_prev_night_share_last_20",
    "cust_prev_weekend_share_last_20", "cust_prev_red_lbl_cnt_last_20", "cust_prev_yellow_lbl_cnt_last_20",
    "cust_prev_red_lbl_rate_last_20",
    "cust_prev_cnt_last_100", "cust_prev_amt_sum_last_100", "cust_prev_amt_mean_last_100",
    "cust_prev_amt_std_last_100", "cust_prev_neg_share_last_100", "cust_prev_night_share_last_100",
    "cust_prev_weekend_share_last_100", "cust_prev_red_lbl_cnt_last_100", "cust_prev_yellow_lbl_cnt_last_100",
    "cust_prev_red_lbl_rate_last_100",
    # dynamic feedback history (strictly from previous labeled events)
    "cust_prev_red_lbl_cnt", "cust_prev_yellow_lbl_cnt", "cust_prev_labeled_cnt",
    "cust_prev_red_lbl_rate", "cust_prev_yellow_lbl_rate", "cust_prev_susp_lbl_rate",
    "cust_prev_any_red_flag", "cust_prev_any_yellow_flag",
    "sec_since_prev_red_lbl", "sec_since_prev_yellow_lbl",
    "cnt_prev_labeled_same_desc", "cnt_prev_red_same_desc_lbl", "cnt_prev_yellow_same_desc_lbl",
    "red_rate_prev_same_desc_lbl",
    "cnt_prev_labeled_same_mcc", "cnt_prev_red_same_mcc_lbl", "cnt_prev_yellow_same_mcc_lbl",
    "red_rate_prev_same_mcc_lbl",
    "cnt_prev_labeled_same_subtype", "cnt_prev_red_same_subtype_lbl", "cnt_prev_yellow_same_subtype_lbl",
    "red_rate_prev_same_subtype_lbl",
    "cnt_prev_labeled_same_type", "cnt_prev_red_same_type_lbl", "cnt_prev_yellow_same_type_lbl",
    "red_rate_prev_same_type_lbl",
    "cnt_prev_labeled_same_device", "cnt_prev_red_same_device_lbl", "cnt_prev_yellow_same_device_lbl",
    "red_rate_prev_same_device_lbl",
    "cnt_prev_labeled_same_pair_ts", "cnt_prev_red_same_pair_ts_lbl", "cnt_prev_yellow_same_pair_ts_lbl",
    "red_rate_prev_same_pair_ts_lbl",
]

CAT_COLS = [
    "customer_id", "event_type_nm", "event_desc", "channel_indicator_type",
    "channel_indicator_sub_type", "currency_iso_cd", "mcc_code_i", "pos_cd",
    "timezone", "operating_system_type", "phone_voip_call_state", "web_rdp_connection",
    "developer_tools_i", "compromised_i", "device_fp",
    "pair_event_type_subtype", "pair_event_desc_mcc", "pair_timezone_os", "pair_mcc_pos",
]

META_COLS = [
    "event_id", "period", "event_ts", "is_train_sample", "is_test", "is_pretest",
    "train_target_raw", "target_bin", "is_pseudo", "sample_weight_mult",
]

PRIOR_SUPPORT_ONLY_COLS = [
    "pair_timezone_subtype", "pair_os_subtype", "pair_daypart_subtype",
    "pair_daypart_timezone", "pair_type_mcc",
]

PRIOR_COL_DEFS = {
    "pair_event_type_subtype": (
        (pl.struct([
            pl.col("event_type_nm").cast(pl.Int32, strict=False).fill_null(-1),
            pl.col("channel_indicator_sub_type").cast(pl.Int16, strict=False).fill_null(-1),
        ]).hash(seed=11) % pl.lit(2_147_483_647)).cast(pl.Int64).alias("pair_event_type_subtype")
    ),
    "pair_event_desc_mcc": (
        (pl.struct([
            pl.col("event_desc").cast(pl.Int32, strict=False).fill_null(-1),
            pl.col("mcc_code").cast(pl.Int32, strict=False).fill_null(-1),
        ]).hash(seed=13) % pl.lit(2_147_483_647)).cast(pl.Int64).alias("pair_event_desc_mcc")
    ),
    "pair_timezone_os": (
        (pl.struct([
            pl.col("timezone").cast(pl.Int32, strict=False).fill_null(-1),
            pl.col("operating_system_type").cast(pl.Int16, strict=False).fill_null(-1),
        ]).hash(seed=17) % pl.lit(2_147_483_647)).cast(pl.Int64).alias("pair_timezone_os")
    ),
    "pair_mcc_pos": (
        (pl.struct([
            pl.col("mcc_code").cast(pl.Int32, strict=False).fill_null(-1),
            pl.col("pos_cd").cast(pl.Int16, strict=False).fill_null(-1),
        ]).hash(seed=19) % pl.lit(2_147_483_647)).cast(pl.Int64).alias("pair_mcc_pos")
    ),
    "pair_timezone_subtype": (
        (pl.struct([
            pl.col("timezone").cast(pl.Int32, strict=False).fill_null(-1),
            pl.col("channel_indicator_sub_type").cast(pl.Int16, strict=False).fill_null(-1),
        ]).hash(seed=29) % pl.lit(2_147_483_647)).cast(pl.Int64).alias("pair_timezone_subtype")
    ),
    "pair_os_subtype": (
        (pl.struct([
            pl.col("operating_system_type").cast(pl.Int16, strict=False).fill_null(-1),
            pl.col("channel_indicator_sub_type").cast(pl.Int16, strict=False).fill_null(-1),
        ]).hash(seed=31) % pl.lit(2_147_483_647)).cast(pl.Int64).alias("pair_os_subtype")
    ),
    "pair_daypart_subtype": (
        (pl.struct([
            pl.col("daypart").cast(pl.Int8, strict=False).fill_null(-1),
            pl.col("channel_indicator_sub_type").cast(pl.Int16, strict=False).fill_null(-1),
        ]).hash(seed=37) % pl.lit(2_147_483_647)).cast(pl.Int64).alias("pair_daypart_subtype")
    ),
    "pair_daypart_timezone": (
        (pl.struct([
            pl.col("daypart").cast(pl.Int8, strict=False).fill_null(-1),
            pl.col("timezone").cast(pl.Int32, strict=False).fill_null(-1),
        ]).hash(seed=41) % pl.lit(2_147_483_647)).cast(pl.Int64).alias("pair_daypart_timezone")
    ),
    "pair_type_mcc": (
        (pl.struct([
            pl.col("event_type_nm").cast(pl.Int32, strict=False).fill_null(-1),
            pl.col("mcc_code").cast(pl.Int32, strict=False).fill_null(-1),
        ]).hash(seed=43) % pl.lit(2_147_483_647)).cast(pl.Int64).alias("pair_type_mcc")
    ),
}



@dataclass
class RunConfig:
    data_dir: Path
    cache_dir: Path
    output_dir: Path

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

    def val_start_ts(self) -> pd.Timestamp:
        return pd.Timestamp(self.val_start)

    def recent_border_ts(self) -> pd.Timestamp:
        return pd.Timestamp(self.recent_border)

    def neg_sample_border_ts(self) -> pd.Timestamp:
        return pd.Timestamp(self.neg_sample_border)


def parse_args() -> RunConfig:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--cache-dir", type=Path, default=Path("cache"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs_catboost_honest"))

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
    )


def setup_logging(output_dir: Path) -> logging.Logger:
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("dfc_strazh_catboost_honest")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    ts = time.strftime("%Y%m%d_%H%M%S")
    log_path = output_dir / f"run_{ts}.log"

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(formatter)
    logger.addHandler(sh)

    logger.info("Log file: %s", log_path)
    return logger


def ensure_dirs(cfg: RunConfig) -> None:
    cfg.cache_dir.mkdir(parents=True, exist_ok=True)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)


def _timestamp_slug(ts: pd.Timestamp) -> str:
    return ts.strftime("%Y%m%d_%H%M%S")


def _feature_cache_name(mode: str, part_id: int, val_cutoff: Optional[pd.Timestamp]) -> str:
    if mode == "full":
        return f"features_v5_full_part_{part_id}.parquet"
    if mode == "val_honest":
        assert val_cutoff is not None
        return f"features_v5_valhonest_{_timestamp_slug(val_cutoff)}_part_{part_id}.parquet"
    raise ValueError(f"Unknown feature mode: {mode}")


def _prior_cache_name(key_name: str, mode: str, val_cutoff: Optional[pd.Timestamp]) -> str:
    if mode == "full":
        return f"prior_v4_full_{key_name}.parquet"
    if mode == "val_honest":
        assert val_cutoff is not None
        return f"prior_v4_valhonest_{_timestamp_slug(val_cutoff)}_{key_name}.parquet"
    raise ValueError(f"Unknown prior mode: {mode}")


def _period_frames_for_part(data_dir: Path, part_id: int) -> pl.LazyFrame:
    custs_lf = (
        pl.scan_parquet(data_dir / f"pretrain_part_{part_id}.parquet")
        .select("customer_id")
        .unique()
    )

    pretrain_lf = (
        pl.scan_parquet(data_dir / f"pretrain_part_{part_id}.parquet")
        .select(BASE_COLS)
        .with_columns(pl.lit("pretrain").alias("period"))
    )
    train_lf = (
        pl.scan_parquet(data_dir / f"train_part_{part_id}.parquet")
        .select(BASE_COLS)
        .with_columns(pl.lit("train").alias("period"))
    )
    pretest_lf = (
        pl.scan_parquet(data_dir / "pretest.parquet")
        .select(BASE_COLS)
        .join(custs_lf, on="customer_id", how="inner")
        .with_columns(pl.lit("pretest").alias("period"))
    )
    test_lf = (
        pl.scan_parquet(data_dir / "test.parquet")
        .select(BASE_COLS)
        .join(custs_lf, on="customer_id", how="inner")
        .with_columns(pl.lit("test").alias("period"))
    )

    return pl.concat([pretrain_lf, train_lf, pretest_lf, test_lf], how="vertical_relaxed")


def build_features_for_part(
    cfg: RunConfig,
    logger: logging.Logger,
    labels_lf: pl.LazyFrame,
    part_id: int,
    mode: str,
    val_cutoff: Optional[pd.Timestamp] = None,
    force: bool = False,
) -> Path:
    out_path = cfg.cache_dir / _feature_cache_name(mode=mode, part_id=part_id, val_cutoff=val_cutoff)
    if out_path.exists() and (not force):
        logger.info("[part %s][%s] use cache -> %s", part_id, mode, out_path.name)
        return out_path

    logger.info("[part %s][%s] building features...", part_id, mode)

    pretrain_df = pl.read_parquet(cfg.data_dir / f"pretrain_part_{part_id}.parquet", columns=BASE_COLS)
    custs_df = pretrain_df.select("customer_id").unique()
    train_df = pl.read_parquet(cfg.data_dir / f"train_part_{part_id}.parquet", columns=BASE_COLS)

    concat_parts = [
        pretrain_df.with_columns(pl.lit("pretrain").alias("period")),
        train_df.with_columns(pl.lit("train").alias("period")),
    ]

    pretest_df = None
    test_df = None
    if mode == "full":
        pretest_df = pl.read_parquet(cfg.data_dir / "pretest.parquet", columns=BASE_COLS).join(custs_df, on="customer_id", how="inner")
        test_df = pl.read_parquet(cfg.data_dir / "test.parquet", columns=BASE_COLS).join(custs_df, on="customer_id", how="inner")
        concat_parts.extend([
            pretest_df.with_columns(pl.lit("pretest").alias("period")),
            test_df.with_columns(pl.lit("test").alias("period")),
        ])

    df = pl.concat(concat_parts, how="vertical_relaxed")

    labels_df = labels_lf.collect() if isinstance(labels_lf, pl.LazyFrame) else labels_lf

    df = (
        df.with_columns([
            pl.col("event_dttm").str.strptime(pl.Datetime, format="%Y-%m-%d %H:%M:%S", strict=False).alias("event_ts"),
            pl.col("operaton_amt").cast(pl.Float64).alias("amt"),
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
        ])
        .drop([
            "event_dttm", "operaton_amt", "mcc_code", "battery", "device_system_version",
            "screen_size", "developer_tools", "compromised",
        ])
    )

    df = df.with_columns([
        pl.col("event_ts").dt.hour().cast(pl.Int8).alias("hour"),
        pl.col("event_ts").dt.weekday().cast(pl.Int8).alias("weekday"),
        pl.col("event_ts").dt.day().cast(pl.Int8).alias("day"),
        pl.col("event_ts").dt.month().cast(pl.Int8).alias("month"),
        (pl.col("event_ts").dt.weekday() >= 5).cast(pl.Int8).alias("is_weekend"),
        ((pl.col("event_ts").dt.hour() <= 5) | (pl.col("event_ts").dt.hour() >= 23)).cast(pl.Int8).alias("is_night"),
        ((pl.col("event_ts").dt.hour() >= 9) & (pl.col("event_ts").dt.hour() <= 18)).cast(pl.Int8).alias("is_work_hours"),
        (
            pl.when(pl.col("event_ts").dt.hour() <= 5).then(pl.lit(0))
            .when(pl.col("event_ts").dt.hour() <= 11).then(pl.lit(1))
            .when(pl.col("event_ts").dt.hour() <= 17).then(pl.lit(2))
            .otherwise(pl.lit(3))
        ).cast(pl.Int8).alias("daypart"),
        (pl.col("event_ts").dt.epoch("s") // 86400).cast(pl.Int32).alias("event_day_number"),
        pl.col("event_ts").dt.date().alias("event_date"),
        pl.col("event_ts").dt.epoch("s").cast(pl.Int64).alias("event_epoch"),
        pl.col("amt").abs().log1p().cast(pl.Float32).alias("amt_log_abs"),
        (pl.col("amt") < 0).cast(pl.Int8).alias("amt_is_negative"),
        (pl.col("screen_w").cast(pl.Int32) * pl.col("screen_h").cast(pl.Int32)).alias("screen_pixels"),
        pl.when((pl.col("screen_h") > 0) & (pl.col("screen_w") > 0))
        .then(pl.col("screen_w").cast(pl.Float32) / pl.col("screen_h").cast(pl.Float32))
        .otherwise(0.0)
        .alias("screen_ratio"),
    ])

    hash_mod = pl.lit(2_147_483_647)
    df = df.with_columns([
        (pl.struct([
            pl.col("operating_system_type"), pl.col("os_ver_major"), pl.col("screen_w"), pl.col("screen_h"),
            pl.col("timezone"), pl.col("developer_tools_i"), pl.col("compromised_i"),
        ]).hash(seed=23) % hash_mod).cast(pl.Int64).alias("device_fp"),
        (pl.struct([pl.col("event_type_nm"), pl.col("channel_indicator_sub_type")]).hash(seed=11) % hash_mod).cast(pl.Int64).alias("pair_event_type_subtype"),
        (pl.struct([pl.col("event_desc"), pl.col("mcc_code_i")]).hash(seed=13) % hash_mod).cast(pl.Int64).alias("pair_event_desc_mcc"),
        (pl.struct([pl.col("timezone"), pl.col("operating_system_type")]).hash(seed=17) % hash_mod).cast(pl.Int64).alias("pair_timezone_os"),
        (pl.struct([pl.col("mcc_code_i"), pl.col("pos_cd")]).hash(seed=19) % hash_mod).cast(pl.Int64).alias("pair_mcc_pos"),
        (pl.struct([pl.col("timezone"), pl.col("channel_indicator_sub_type")]).hash(seed=29) % hash_mod).cast(pl.Int64).alias("pair_timezone_subtype"),
        (pl.struct([pl.col("operating_system_type"), pl.col("channel_indicator_sub_type")]).hash(seed=31) % hash_mod).cast(pl.Int64).alias("pair_os_subtype"),
        (pl.struct([pl.col("daypart"), pl.col("channel_indicator_sub_type")]).hash(seed=37) % hash_mod).cast(pl.Int64).alias("pair_daypart_subtype"),
        (pl.struct([pl.col("daypart"), pl.col("timezone")]).hash(seed=41) % hash_mod).cast(pl.Int64).alias("pair_daypart_timezone"),
        (pl.struct([pl.col("event_type_nm"), pl.col("mcc_code_i")]).hash(seed=43) % hash_mod).cast(pl.Int64).alias("pair_type_mcc"),
    ]).sort(["customer_id", "event_ts", "event_id"])

    df = df.join(labels_df, on="event_id", how="left")

    df = df.with_columns([
        pl.when(pl.col("period") == "train")
        .then(pl.when(pl.col("target").is_null()).then(pl.lit(-1)).otherwise(pl.col("target")))
        .otherwise(pl.lit(None))
        .alias("train_target_raw")
    ])

    border_expr = pl.lit(cfg.neg_sample_border_ts().to_pydatetime()).cast(pl.Datetime)
    df = df.with_columns([
        (
            (pl.col("period") == "train")
            & (pl.col("train_target_raw") == -1)
            & (
                (
                    (pl.col("event_ts") >= border_expr)
                    & ((pl.struct(["event_id", "customer_id"]).hash(seed=cfg.random_seed) % cfg.neg_sample_mod_recent) == 0)
                )
                | (
                    (pl.col("event_ts") < border_expr)
                    & ((pl.struct(["event_id", "customer_id"]).hash(seed=cfg.random_seed + 17) % cfg.neg_sample_mod_old) == 0)
                )
            )
        ).alias("keep_green")
    ])

    df = df.with_columns([
        ((pl.col("period") == "train") & ((pl.col("train_target_raw") != -1) | pl.col("keep_green"))).alias("is_train_sample"),
        (pl.col("period") == "test").alias("is_test"),
        (pl.col("period") == "pretest").alias("is_pretest"),
    ])

    known_label_expr = (
        (pl.col("period") == "train")
        & pl.col("train_target_raw").is_not_null()
        & (pl.col("train_target_raw") != -1)
    )
    if mode == "val_honest":
        assert val_cutoff is not None
        cutoff_expr = pl.lit(val_cutoff.to_pydatetime()).cast(pl.Datetime)
        known_label_expr = known_label_expr & (pl.col("event_ts") < cutoff_expr)

    df = df.with_columns([
        pl.when(known_label_expr & (pl.col("train_target_raw") == 1)).then(pl.lit(1)).otherwise(pl.lit(0)).cast(pl.Int8).alias("is_red_lbl"),
        pl.when(known_label_expr & (pl.col("train_target_raw") == 0)).then(pl.lit(1)).otherwise(pl.lit(0)).cast(pl.Int8).alias("is_yellow_lbl"),
    ])
    df = df.with_columns([
        (pl.col("is_red_lbl") + pl.col("is_yellow_lbl")).cast(pl.Int8).alias("is_labeled_fb"),
        pl.when(pl.col("is_red_lbl") == 1).then(pl.col("event_epoch")).otherwise(pl.lit(0)).cast(pl.Int64).alias("red_lbl_epoch"),
        pl.when(pl.col("is_yellow_lbl") == 1).then(pl.col("event_epoch")).otherwise(pl.lit(0)).cast(pl.Int64).alias("yellow_lbl_epoch"),
    ])

    df = df.with_columns([
        pl.col("event_id").cum_count().over("customer_id").cast(pl.Int32).alias("cust_event_idx"),
        pl.col("amt").cum_sum().over("customer_id").alias("cust_cum_amt"),
        (pl.col("amt") * pl.col("amt")).cum_sum().over("customer_id").alias("cust_cum_amt_sq"),
        pl.col("amt").cum_max().over("customer_id").alias("cust_amt_cummax"),
        pl.col("event_epoch").shift(1).over("customer_id").alias("prev_event_epoch"),
        pl.col("amt").shift(1).over("customer_id").alias("prev_amt"),
        pl.col("event_desc").shift(1).over("customer_id").alias("prev_desc"),
        pl.col("mcc_code_i").shift(1).over("customer_id").alias("prev_mcc"),
        pl.col("channel_indicator_sub_type").shift(1).over("customer_id").alias("prev_subtype"),
        pl.col("timezone").shift(1).over("customer_id").alias("prev_timezone"),
        pl.col("operating_system_type").shift(1).over("customer_id").alias("prev_os"),
        pl.col("session_id").shift(1).over("customer_id").alias("prev_session"),
        pl.col("device_fp").shift(1).over("customer_id").alias("prev_device_fp"),
        (pl.col("event_id").cum_count().over(["customer_id", "event_type_nm"]) - 1).cast(pl.Int32).alias("cnt_prev_same_type"),
        (pl.col("event_id").cum_count().over(["customer_id", "event_desc"]) - 1).cast(pl.Int32).alias("cnt_prev_same_desc"),
        (pl.col("event_id").cum_count().over(["customer_id", "mcc_code_i"]) - 1).cast(pl.Int32).alias("cnt_prev_same_mcc"),
        (pl.col("event_id").cum_count().over(["customer_id", "channel_indicator_sub_type"]) - 1).cast(pl.Int32).alias("cnt_prev_same_subtype"),
        (pl.col("event_id").cum_count().over(["customer_id", "session_id"]) - 1).cast(pl.Int32).alias("cnt_prev_same_session"),
        (pl.col("event_id").cum_count().over(["customer_id", "timezone"]) - 1).cast(pl.Int32).alias("cnt_prev_same_timezone"),
        (pl.col("event_id").cum_count().over(["customer_id", "operating_system_type"]) - 1).cast(pl.Int32).alias("cnt_prev_same_os"),
        (pl.col("event_id").cum_count().over(["customer_id", "device_fp"]) - 1).cast(pl.Int32).alias("cnt_prev_same_device"),
        (pl.col("event_id").cum_count().over(["customer_id", "daypart"]) - 1).cast(pl.Int32).alias("cnt_prev_same_daypart"),
        pl.col("event_epoch").shift(1).over(["customer_id", "event_type_nm"]).alias("prev_same_type_epoch"),
        pl.col("event_epoch").shift(1).over(["customer_id", "event_desc"]).alias("prev_same_desc_epoch"),
        pl.col("event_epoch").shift(1).over(["customer_id", "mcc_code_i"]).alias("prev_same_mcc_epoch"),
        pl.col("event_epoch").shift(1).over(["customer_id", "channel_indicator_sub_type"]).alias("prev_same_subtype_epoch"),
        pl.col("event_epoch").shift(1).over(["customer_id", "session_id"]).alias("prev_same_session_epoch"),
        pl.col("event_epoch").shift(1).over(["customer_id", "timezone"]).alias("prev_same_timezone_epoch"),
        pl.col("event_epoch").shift(1).over(["customer_id", "operating_system_type"]).alias("prev_same_os_epoch"),
        pl.col("event_epoch").shift(1).over(["customer_id", "device_fp"]).alias("prev_same_device_epoch"),
        pl.col("event_epoch").shift(1).over(["customer_id", "daypart"]).alias("prev_same_daypart_epoch"),
        pl.col("is_red_lbl").cum_sum().over("customer_id").cast(pl.Int32).alias("cust_red_lbl_cum"),
        pl.col("is_yellow_lbl").cum_sum().over("customer_id").cast(pl.Int32).alias("cust_yellow_lbl_cum"),
        pl.col("is_labeled_fb").cum_sum().over("customer_id").cast(pl.Int32).alias("cust_labeled_fb_cum"),
        pl.col("amt_is_negative").cum_sum().over("customer_id").cast(pl.Int32).alias("cust_neg_cum"),
        pl.col("is_night").cum_sum().over("customer_id").cast(pl.Int32).alias("cust_night_cum"),
        pl.col("is_weekend").cum_sum().over("customer_id").cast(pl.Int32).alias("cust_weekend_cum"),
        pl.col("is_red_lbl").cum_sum().over(["customer_id", "event_desc"]).cast(pl.Int32).alias("desc_red_lbl_cum"),
        pl.col("is_yellow_lbl").cum_sum().over(["customer_id", "event_desc"]).cast(pl.Int32).alias("desc_yellow_lbl_cum"),
        pl.col("is_labeled_fb").cum_sum().over(["customer_id", "event_desc"]).cast(pl.Int32).alias("desc_labeled_fb_cum"),
        pl.col("is_red_lbl").cum_sum().over(["customer_id", "mcc_code_i"]).cast(pl.Int32).alias("mcc_red_lbl_cum"),
        pl.col("is_yellow_lbl").cum_sum().over(["customer_id", "mcc_code_i"]).cast(pl.Int32).alias("mcc_yellow_lbl_cum"),
        pl.col("is_labeled_fb").cum_sum().over(["customer_id", "mcc_code_i"]).cast(pl.Int32).alias("mcc_labeled_fb_cum"),
        pl.col("is_red_lbl").cum_sum().over(["customer_id", "channel_indicator_sub_type"]).cast(pl.Int32).alias("subtype_red_lbl_cum"),
        pl.col("is_yellow_lbl").cum_sum().over(["customer_id", "channel_indicator_sub_type"]).cast(pl.Int32).alias("subtype_yellow_lbl_cum"),
        pl.col("is_labeled_fb").cum_sum().over(["customer_id", "channel_indicator_sub_type"]).cast(pl.Int32).alias("subtype_labeled_fb_cum"),
        pl.col("is_red_lbl").cum_sum().over(["customer_id", "event_type_nm"]).cast(pl.Int32).alias("type_red_lbl_cum"),
        pl.col("is_yellow_lbl").cum_sum().over(["customer_id", "event_type_nm"]).cast(pl.Int32).alias("type_yellow_lbl_cum"),
        pl.col("is_labeled_fb").cum_sum().over(["customer_id", "event_type_nm"]).cast(pl.Int32).alias("type_labeled_fb_cum"),
        pl.col("is_red_lbl").cum_sum().over(["customer_id", "device_fp"]).cast(pl.Int32).alias("device_red_lbl_cum"),
        pl.col("is_yellow_lbl").cum_sum().over(["customer_id", "device_fp"]).cast(pl.Int32).alias("device_yellow_lbl_cum"),
        pl.col("is_labeled_fb").cum_sum().over(["customer_id", "device_fp"]).cast(pl.Int32).alias("device_labeled_fb_cum"),
        pl.col("is_red_lbl").cum_sum().over(["customer_id", "pair_event_type_subtype"]).cast(pl.Int32).alias("pairts_red_lbl_cum"),
        pl.col("is_yellow_lbl").cum_sum().over(["customer_id", "pair_event_type_subtype"]).cast(pl.Int32).alias("pairts_yellow_lbl_cum"),
        pl.col("is_labeled_fb").cum_sum().over(["customer_id", "pair_event_type_subtype"]).cast(pl.Int32).alias("pairts_labeled_fb_cum"),
        (pl.col("event_id").cum_count().over(["customer_id", "event_date"]) - 1).cast(pl.Int32).alias("events_before_today"),
        pl.col("amt").cum_sum().over(["customer_id", "event_date"]).alias("day_cum_amt"),
        pl.col("amt").cum_sum().over(["customer_id", "session_id"]).alias("session_cum_amt"),
        pl.col("event_epoch").cum_min().over(["customer_id", "session_id"]).cast(pl.Int64).alias("session_first_epoch"),
        pl.col("red_lbl_epoch").cum_max().over("customer_id").cast(pl.Int64).alias("red_cummax_epoch"),
        pl.col("yellow_lbl_epoch").cum_max().over("customer_id").cast(pl.Int64).alias("yellow_cummax_epoch"),
    ])

    df = df.with_columns([
        pl.col("red_cummax_epoch").shift(1).over("customer_id").fill_null(0).cast(pl.Int64).alias("prev_red_lbl_epoch"),
        pl.col("yellow_cummax_epoch").shift(1).over("customer_id").fill_null(0).cast(pl.Int64).alias("prev_yellow_lbl_epoch"),
        pl.col("cust_amt_cummax").shift(1).over("customer_id").fill_null(0.0).cast(pl.Float32).alias("cust_prev_amt_max"),
    ])

    df = df.with_columns([
        (pl.col("cust_event_idx") - 1).cast(pl.Int32).alias("cust_prev_events"),
        pl.when(pl.col("cust_event_idx") > 1)
        .then((pl.col("cust_cum_amt") - pl.col("amt")) / (pl.col("cust_event_idx") - 1))
        .otherwise(0.0)
        .cast(pl.Float32)
        .alias("cust_prev_amt_mean"),
        pl.when(pl.col("prev_event_epoch").is_not_null())
        .then(pl.col("event_epoch") - pl.col("prev_event_epoch"))
        .otherwise(-1)
        .cast(pl.Int32)
        .alias("sec_since_prev_event"),
        (pl.col("amt") - pl.col("prev_amt").fill_null(0.0)).cast(pl.Float32).alias("amt_delta_prev"),
        pl.when(pl.col("prev_same_type_epoch").is_not_null())
        .then(pl.col("event_epoch") - pl.col("prev_same_type_epoch"))
        .otherwise(-1)
        .cast(pl.Int32)
        .alias("sec_since_prev_same_type"),
        pl.when(pl.col("prev_same_desc_epoch").is_not_null())
        .then(pl.col("event_epoch") - pl.col("prev_same_desc_epoch"))
        .otherwise(-1)
        .cast(pl.Int32)
        .alias("sec_since_prev_same_desc"),
        pl.when(pl.col("prev_same_mcc_epoch").is_not_null())
        .then(pl.col("event_epoch") - pl.col("prev_same_mcc_epoch"))
        .otherwise(-1)
        .cast(pl.Int32)
        .alias("sec_since_prev_same_mcc"),
        pl.when(pl.col("prev_same_subtype_epoch").is_not_null())
        .then(pl.col("event_epoch") - pl.col("prev_same_subtype_epoch"))
        .otherwise(-1)
        .cast(pl.Int32)
        .alias("sec_since_prev_same_subtype"),
        pl.when(pl.col("prev_same_session_epoch").is_not_null())
        .then(pl.col("event_epoch") - pl.col("prev_same_session_epoch"))
        .otherwise(-1)
        .cast(pl.Int32)
        .alias("sec_since_prev_same_session"),
        pl.when(pl.col("prev_same_timezone_epoch").is_not_null())
        .then(pl.col("event_epoch") - pl.col("prev_same_timezone_epoch"))
        .otherwise(-1)
        .cast(pl.Int32)
        .alias("sec_since_prev_same_timezone"),
        pl.when(pl.col("prev_same_os_epoch").is_not_null())
        .then(pl.col("event_epoch") - pl.col("prev_same_os_epoch"))
        .otherwise(-1)
        .cast(pl.Int32)
        .alias("sec_since_prev_same_os"),
        pl.when(pl.col("prev_same_device_epoch").is_not_null())
        .then(pl.col("event_epoch") - pl.col("prev_same_device_epoch"))
        .otherwise(-1)
        .cast(pl.Int32)
        .alias("sec_since_prev_same_device"),
        pl.when(pl.col("prev_same_daypart_epoch").is_not_null())
        .then(pl.col("event_epoch") - pl.col("prev_same_daypart_epoch"))
        .otherwise(-1)
        .cast(pl.Int32)
        .alias("sec_since_prev_same_daypart"),
        (pl.col("cust_red_lbl_cum") - pl.col("is_red_lbl")).cast(pl.Int32).alias("cust_prev_red_lbl_cnt"),
        (pl.col("cust_yellow_lbl_cum") - pl.col("is_yellow_lbl")).cast(pl.Int32).alias("cust_prev_yellow_lbl_cnt"),
        (pl.col("cust_labeled_fb_cum") - pl.col("is_labeled_fb")).cast(pl.Int32).alias("cust_prev_labeled_cnt"),
        (pl.col("desc_labeled_fb_cum") - pl.col("is_labeled_fb")).cast(pl.Int32).alias("cnt_prev_labeled_same_desc"),
        (pl.col("desc_red_lbl_cum") - pl.col("is_red_lbl")).cast(pl.Int32).alias("cnt_prev_red_same_desc_lbl"),
        (pl.col("desc_yellow_lbl_cum") - pl.col("is_yellow_lbl")).cast(pl.Int32).alias("cnt_prev_yellow_same_desc_lbl"),
        (pl.col("mcc_labeled_fb_cum") - pl.col("is_labeled_fb")).cast(pl.Int32).alias("cnt_prev_labeled_same_mcc"),
        (pl.col("mcc_red_lbl_cum") - pl.col("is_red_lbl")).cast(pl.Int32).alias("cnt_prev_red_same_mcc_lbl"),
        (pl.col("mcc_yellow_lbl_cum") - pl.col("is_yellow_lbl")).cast(pl.Int32).alias("cnt_prev_yellow_same_mcc_lbl"),
        (pl.col("subtype_labeled_fb_cum") - pl.col("is_labeled_fb")).cast(pl.Int32).alias("cnt_prev_labeled_same_subtype"),
        (pl.col("subtype_red_lbl_cum") - pl.col("is_red_lbl")).cast(pl.Int32).alias("cnt_prev_red_same_subtype_lbl"),
        (pl.col("subtype_yellow_lbl_cum") - pl.col("is_yellow_lbl")).cast(pl.Int32).alias("cnt_prev_yellow_same_subtype_lbl"),
        (pl.col("type_labeled_fb_cum") - pl.col("is_labeled_fb")).cast(pl.Int32).alias("cnt_prev_labeled_same_type"),
        (pl.col("type_red_lbl_cum") - pl.col("is_red_lbl")).cast(pl.Int32).alias("cnt_prev_red_same_type_lbl"),
        (pl.col("type_yellow_lbl_cum") - pl.col("is_yellow_lbl")).cast(pl.Int32).alias("cnt_prev_yellow_same_type_lbl"),
        (pl.col("device_labeled_fb_cum") - pl.col("is_labeled_fb")).cast(pl.Int32).alias("cnt_prev_labeled_same_device"),
        (pl.col("device_red_lbl_cum") - pl.col("is_red_lbl")).cast(pl.Int32).alias("cnt_prev_red_same_device_lbl"),
        (pl.col("device_yellow_lbl_cum") - pl.col("is_yellow_lbl")).cast(pl.Int32).alias("cnt_prev_yellow_same_device_lbl"),
        (pl.col("pairts_labeled_fb_cum") - pl.col("is_labeled_fb")).cast(pl.Int32).alias("cnt_prev_labeled_same_pair_ts"),
        (pl.col("pairts_red_lbl_cum") - pl.col("is_red_lbl")).cast(pl.Int32).alias("cnt_prev_red_same_pair_ts_lbl"),
        (pl.col("pairts_yellow_lbl_cum") - pl.col("is_yellow_lbl")).cast(pl.Int32).alias("cnt_prev_yellow_same_pair_ts_lbl"),
        pl.when(pl.col("prev_red_lbl_epoch") > 0)
        .then(pl.col("event_epoch") - pl.col("prev_red_lbl_epoch"))
        .otherwise(-1)
        .cast(pl.Int32)
        .alias("sec_since_prev_red_lbl"),
        pl.when(pl.col("prev_yellow_lbl_epoch") > 0)
        .then(pl.col("event_epoch") - pl.col("prev_yellow_lbl_epoch"))
        .otherwise(-1)
        .cast(pl.Int32)
        .alias("sec_since_prev_yellow_lbl"),
        (pl.col("session_cum_amt") - pl.col("amt")).cast(pl.Float32).alias("session_prev_amt_sum"),
        (pl.col("day_cum_amt") - pl.col("amt")).cast(pl.Float32).alias("day_prev_amt_sum"),
    ])

    df = df.with_columns([
        pl.when(pl.col("cust_event_idx") > 2)
        .then(
            (
                ((pl.col("cust_cum_amt_sq") - pl.col("amt") * pl.col("amt")) / (pl.col("cust_event_idx") - 1))
                - (pl.col("cust_prev_amt_mean") * pl.col("cust_prev_amt_mean"))
            )
            .clip(lower_bound=0)
            .sqrt()
        )
        .otherwise(0.0)
        .cast(pl.Float32)
        .alias("cust_prev_amt_std"),
        ((pl.col("cust_prev_red_lbl_cnt") + 0.1) / (pl.col("cust_prev_labeled_cnt") + 1.0)).cast(pl.Float32).alias("cust_prev_red_lbl_rate"),
        ((pl.col("cust_prev_yellow_lbl_cnt") + 0.1) / (pl.col("cust_prev_labeled_cnt") + 1.0)).cast(pl.Float32).alias("cust_prev_yellow_lbl_rate"),
        (((pl.col("cust_prev_red_lbl_cnt") + pl.col("cust_prev_yellow_lbl_cnt")) + 0.1) / (pl.col("cust_prev_events") + 1.0)).cast(pl.Float32).alias("cust_prev_susp_lbl_rate"),
        (pl.col("cust_prev_red_lbl_cnt") > 0).cast(pl.Int8).alias("cust_prev_any_red_flag"),
        (pl.col("cust_prev_yellow_lbl_cnt") > 0).cast(pl.Int8).alias("cust_prev_any_yellow_flag"),
        ((pl.col("cnt_prev_red_same_desc_lbl") + 0.1) / (pl.col("cnt_prev_labeled_same_desc") + 1.0)).cast(pl.Float32).alias("red_rate_prev_same_desc_lbl"),
        ((pl.col("cnt_prev_red_same_mcc_lbl") + 0.1) / (pl.col("cnt_prev_labeled_same_mcc") + 1.0)).cast(pl.Float32).alias("red_rate_prev_same_mcc_lbl"),
        ((pl.col("cnt_prev_red_same_subtype_lbl") + 0.1) / (pl.col("cnt_prev_labeled_same_subtype") + 1.0)).cast(pl.Float32).alias("red_rate_prev_same_subtype_lbl"),
        ((pl.col("cnt_prev_red_same_type_lbl") + 0.1) / (pl.col("cnt_prev_labeled_same_type") + 1.0)).cast(pl.Float32).alias("red_rate_prev_same_type_lbl"),
        ((pl.col("cnt_prev_red_same_device_lbl") + 0.1) / (pl.col("cnt_prev_labeled_same_device") + 1.0)).cast(pl.Float32).alias("red_rate_prev_same_device_lbl"),
        ((pl.col("cnt_prev_red_same_pair_ts_lbl") + 0.1) / (pl.col("cnt_prev_labeled_same_pair_ts") + 1.0)).cast(pl.Float32).alias("red_rate_prev_same_pair_ts_lbl"),
        pl.when(pl.col("cnt_prev_same_session") > 0)
        .then(pl.col("session_prev_amt_sum") / pl.col("cnt_prev_same_session"))
        .otherwise(0.0)
        .cast(pl.Float32)
        .alias("session_prev_amt_mean"),
        (pl.col("event_epoch") - pl.col("session_first_epoch")).cast(pl.Int32).alias("sec_since_session_start"),
        (pl.col("cnt_prev_same_session") == 0).cast(pl.Int8).alias("is_first_event_in_session"),
        ((pl.col("cnt_prev_same_type") + 0.0) / (pl.col("cust_prev_events") + 1.0)).cast(pl.Float32).alias("share_prev_same_type"),
        ((pl.col("cnt_prev_same_desc") + 0.0) / (pl.col("cust_prev_events") + 1.0)).cast(pl.Float32).alias("share_prev_same_desc"),
        ((pl.col("cnt_prev_same_mcc") + 0.0) / (pl.col("cust_prev_events") + 1.0)).cast(pl.Float32).alias("share_prev_same_mcc"),
        ((pl.col("cnt_prev_same_subtype") + 0.0) / (pl.col("cust_prev_events") + 1.0)).cast(pl.Float32).alias("share_prev_same_subtype"),
        ((pl.col("cnt_prev_same_session") + 0.0) / (pl.col("cust_prev_events") + 1.0)).cast(pl.Float32).alias("share_prev_same_session"),
        ((pl.col("cnt_prev_same_timezone") + 0.0) / (pl.col("cust_prev_events") + 1.0)).cast(pl.Float32).alias("share_prev_same_timezone"),
        ((pl.col("cnt_prev_same_os") + 0.0) / (pl.col("cust_prev_events") + 1.0)).cast(pl.Float32).alias("share_prev_same_os"),
        ((pl.col("cnt_prev_same_device") + 0.0) / (pl.col("cust_prev_events") + 1.0)).cast(pl.Float32).alias("share_prev_same_device"),
        ((pl.col("cnt_prev_same_daypart") + 0.0) / (pl.col("cust_prev_events") + 1.0)).cast(pl.Float32).alias("share_prev_same_daypart"),
        (pl.col("cnt_prev_same_desc") == 0).cast(pl.Int8).alias("is_new_desc_for_user"),
        (pl.col("cnt_prev_same_mcc") == 0).cast(pl.Int8).alias("is_new_mcc_for_user"),
        (pl.col("cnt_prev_same_subtype") == 0).cast(pl.Int8).alias("is_new_subtype_for_user"),
        (pl.col("cnt_prev_same_timezone") == 0).cast(pl.Int8).alias("is_new_timezone_for_user"),
        (pl.col("cnt_prev_same_os") == 0).cast(pl.Int8).alias("is_new_os_for_user"),
        (pl.col("cnt_prev_same_device") == 0).cast(pl.Int8).alias("is_new_device_for_user"),
        pl.when(pl.col("prev_desc").is_not_null()).then((pl.col("event_desc") != pl.col("prev_desc")).cast(pl.Int8)).otherwise(0).alias("changed_desc_from_prev"),
        pl.when(pl.col("prev_mcc").is_not_null()).then((pl.col("mcc_code_i") != pl.col("prev_mcc")).cast(pl.Int8)).otherwise(0).alias("changed_mcc_from_prev"),
        pl.when(pl.col("prev_subtype").is_not_null()).then((pl.col("channel_indicator_sub_type") != pl.col("prev_subtype")).cast(pl.Int8)).otherwise(0).alias("changed_subtype_from_prev"),
        pl.when(pl.col("prev_timezone").is_not_null()).then((pl.col("timezone") != pl.col("prev_timezone")).cast(pl.Int8)).otherwise(0).alias("changed_timezone_from_prev"),
        pl.when(pl.col("prev_os").is_not_null()).then((pl.col("operating_system_type") != pl.col("prev_os")).cast(pl.Int8)).otherwise(0).alias("changed_os_from_prev"),
        pl.when(pl.col("prev_session").is_not_null()).then((pl.col("session_id") != pl.col("prev_session")).cast(pl.Int8)).otherwise(0).alias("changed_session_from_prev"),
        pl.when(pl.col("prev_device_fp").is_not_null()).then((pl.col("device_fp") != pl.col("prev_device_fp")).cast(pl.Int8)).otherwise(0).alias("changed_device_from_prev"),
        (pl.col("amt") - pl.col("cust_prev_amt_mean")).cast(pl.Float32).alias("amt_delta_user_mean"),
        (pl.col("amt").abs() / (pl.col("prev_amt").abs().fill_null(0.0) + 1.0)).cast(pl.Float32).alias("amt_abs_ratio_prev"),
        (pl.col("amt").abs() / (pl.col("cust_prev_amt_mean").abs() + 1.0)).cast(pl.Float32).alias("amt_abs_to_user_mean"),
        (pl.col("amt").abs() / (pl.col("cust_prev_amt_max").abs() + 1.0)).cast(pl.Float32).alias("amt_abs_to_user_max"),
    ])

    df = df.with_columns([
        ((pl.col("amt") - pl.col("cust_prev_amt_mean")) / (pl.col("cust_prev_amt_std") + 1.0)).cast(pl.Float32).alias("amt_zscore_user"),
    ])

    def _window_cnt_expr(k: int) -> pl.Expr:
        return (
            pl.when(pl.col("cust_prev_events") < k)
            .then(pl.col("cust_prev_events"))
            .otherwise(pl.lit(k))
            .cast(pl.Int32)
        )

    def _window_sum_expr(cum_col: str, k: int, dtype: pl.DataType = pl.Float32) -> pl.Expr:
        return (
            pl.col(cum_col).shift(1).over("customer_id").fill_null(0)
            - pl.col(cum_col).shift(k + 1).over("customer_id").fill_null(0)
        ).cast(dtype)

    window_exprs: List[pl.Expr] = []
    for k in (5, 20, 100):
        cnt_expr = _window_cnt_expr(k)
        amt_sum_expr = _window_sum_expr("cust_cum_amt", k, pl.Float32)
        amt_sq_sum_expr = _window_sum_expr("cust_cum_amt_sq", k, pl.Float32)
        neg_cnt_expr = _window_sum_expr("cust_neg_cum", k, pl.Int32)
        night_cnt_expr = _window_sum_expr("cust_night_cum", k, pl.Int32)
        weekend_cnt_expr = _window_sum_expr("cust_weekend_cum", k, pl.Int32)
        red_cnt_expr = _window_sum_expr("cust_red_lbl_cum", k, pl.Int32)
        yellow_cnt_expr = _window_sum_expr("cust_yellow_lbl_cum", k, pl.Int32)

        window_exprs.extend([
            cnt_expr.alias(f"cust_prev_cnt_last_{k}"),
            amt_sum_expr.alias(f"cust_prev_amt_sum_last_{k}"),
            pl.when(cnt_expr > 0).then(amt_sum_expr / cnt_expr).otherwise(0.0).cast(pl.Float32).alias(f"cust_prev_amt_mean_last_{k}"),
            pl.when(cnt_expr > 1)
            .then(((amt_sq_sum_expr / cnt_expr) - ((amt_sum_expr / cnt_expr) * (amt_sum_expr / cnt_expr))).clip(lower_bound=0).sqrt())
            .otherwise(0.0)
            .cast(pl.Float32)
            .alias(f"cust_prev_amt_std_last_{k}"),
            pl.when(cnt_expr > 0).then(neg_cnt_expr / cnt_expr).otherwise(0.0).cast(pl.Float32).alias(f"cust_prev_neg_share_last_{k}"),
            pl.when(cnt_expr > 0).then(night_cnt_expr / cnt_expr).otherwise(0.0).cast(pl.Float32).alias(f"cust_prev_night_share_last_{k}"),
            pl.when(cnt_expr > 0).then(weekend_cnt_expr / cnt_expr).otherwise(0.0).cast(pl.Float32).alias(f"cust_prev_weekend_share_last_{k}"),
            red_cnt_expr.alias(f"cust_prev_red_lbl_cnt_last_{k}"),
            yellow_cnt_expr.alias(f"cust_prev_yellow_lbl_cnt_last_{k}"),
            pl.when((red_cnt_expr + yellow_cnt_expr) > 0)
            .then((red_cnt_expr + 0.1) / (red_cnt_expr + yellow_cnt_expr + 1.0))
            .otherwise(0.0)
            .cast(pl.Float32)
            .alias(f"cust_prev_red_lbl_rate_last_{k}"),
        ])
    df = df.with_columns(window_exprs)

    df = df.with_columns([
        pl.when(pl.col("is_train_sample")).then((pl.col("train_target_raw") == 1).cast(pl.Int8)).otherwise(pl.lit(None)).alias("target_bin")
    ])

    select_cols = ["event_id", "period", "event_ts", "is_train_sample", "is_test", "is_pretest", "train_target_raw", "target_bin"] + FINAL_FEATURE_COLS
    row_filter = pl.col("is_train_sample") if mode == "val_honest" else (pl.col("is_train_sample") | pl.col("is_test") | pl.col("is_pretest"))
    out_df = df.filter(row_filter).select(select_cols)

    out_df.write_parquet(out_path, compression="zstd")

    n_train = int(out_df.filter(pl.col("is_train_sample")).height)
    n_test = int(out_df.filter(pl.col("is_test")).height)
    n_pretest = int(out_df.filter(pl.col("is_pretest")).height)
    logger.info("[part %s][%s] done: rows=%s, train_sample=%s, pretest=%s, test=%s",
                part_id, mode, f"{out_df.height:,}", f"{n_train:,}", f"{n_pretest:,}", f"{n_test:,}")

    del pretrain_df, train_df, pretest_df, test_df, df, out_df, custs_df, labels_df
    gc.collect()
    return out_path


def _train_scan_with_expr(
    cfg: RunConfig,
    expr: pl.Expr,
    key_name: str,
    cutoff_ts: Optional[pd.Timestamp] = None,
) -> pl.LazyFrame:
    parts = []
    for i in cfg.parts:
        lf = (
            pl.scan_parquet(cfg.data_dir / f"train_part_{i}.parquet")
            .with_columns(
                pl.col("event_dttm").str.strptime(pl.Datetime, format="%Y-%m-%d %H:%M:%S", strict=False).alias("event_ts")
            )
            .with_columns(
                (
                    pl.when(pl.col("event_ts").dt.hour() <= 5).then(pl.lit(0))
                    .when(pl.col("event_ts").dt.hour() <= 11).then(pl.lit(1))
                    .when(pl.col("event_ts").dt.hour() <= 17).then(pl.lit(2))
                    .otherwise(pl.lit(3))
                ).cast(pl.Int8).alias("daypart")
            )
        )
        if cutoff_ts is not None:
            lf = lf.filter(pl.col("event_ts") < pl.lit(cutoff_ts.to_pydatetime()).cast(pl.Datetime))
        parts.append(lf.select([pl.col("event_id"), expr]))
    return pl.concat(parts, how="vertical_relaxed")


def build_prior_table(
    cfg: RunConfig,
    logger: logging.Logger,
    labels_lf: pl.LazyFrame,
    key_name: str,
    expr: pl.Expr,
    mode: str,
    val_cutoff: Optional[pd.Timestamp] = None,
    force: bool = False,
) -> pl.DataFrame:
    out_path = cfg.cache_dir / _prior_cache_name(key_name=key_name, mode=mode, val_cutoff=val_cutoff)
    if out_path.exists() and (not force):
        return pl.read_parquet(out_path)

    logger.info("Building priors for [%s] key=%s", mode, key_name)
    cutoff_ts = val_cutoff if mode == "val_honest" else None
    lf = _train_scan_with_expr(cfg, expr, key_name, cutoff_ts=cutoff_ts)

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
        .collect()
    )

    prior.write_parquet(out_path, compression="zstd")
    return prior


def build_feature_table(
    cfg: RunConfig,
    logger: logging.Logger,
    labels_lf: pl.LazyFrame,
    mode: str,
    val_cutoff: Optional[pd.Timestamp] = None,
) -> pl.DataFrame:
    feature_paths = []
    for part_id in cfg.parts:
        feature_paths.append(
            build_features_for_part(
                cfg=cfg,
                logger=logger,
                labels_lf=labels_lf,
                part_id=part_id,
                mode=mode,
                val_cutoff=val_cutoff,
                force=cfg.force_rebuild_features,
            )
        )

    features = pl.concat([pl.scan_parquet(p) for p in feature_paths], how="vertical_relaxed").collect()

    logger.info("[%s] feature table shape: %s", mode, features.shape)
    logger.info("[%s] train sample rows: %s", mode, features.filter(pl.col("is_train_sample")).height)
    logger.info("[%s] test rows: %s", mode, features.filter(pl.col("is_test")).height)

    if cfg.add_category_priors:
        prior_feature_cols: List[str] = []
        for key_name, expr in PRIOR_COL_DEFS.items():
            prior_df = build_prior_table(
                cfg=cfg,
                logger=logger,
                labels_lf=labels_lf,
                key_name=key_name,
                expr=expr,
                mode=mode,
                val_cutoff=val_cutoff,
                force=cfg.force_rebuild_priors,
            )
            features = features.join(prior_df, on=key_name, how="left")
            prior_feature_cols.extend([c for c in prior_df.columns if c != key_name])

        fill_exprs = [pl.col(c).fill_null(pl.col(c).mean()).alias(c) for c in prior_feature_cols]
        if fill_exprs:
            features = features.with_columns(fill_exprs)

    drop_support = [c for c in PRIOR_SUPPORT_ONLY_COLS if c in features.columns]
    if drop_support:
        features = features.drop(drop_support)

    logger.info("[%s] feature table after priors: %s", mode, features.shape)
    return features


def make_weights(raw_target: np.ndarray, event_ts: Optional[Sequence[pd.Timestamp]] = None, neg_sample_border: str = "2025-04-01 00:00:00", sample_weight_mult: Optional[Sequence[float]] = None) -> np.ndarray:
    w = np.where(raw_target == 1, 10.0, np.where(raw_target == 0, 2.5, 1.0)).astype(np.float32)
    if event_ts is not None:
        ts = pd.to_datetime(np.asarray(event_ts))
        border = pd.Timestamp(neg_sample_border)
        green_mask = (raw_target == -1)
        recent_green = green_mask & (ts >= border)
        old_green = green_mask & (ts < border)
        w[recent_green] = 1.8
        w[old_green] = 3.0
    if sample_weight_mult is not None:
        w = w * np.asarray(sample_weight_mult, dtype=np.float32)
    return w



def feature_blocks(feature_cols: List[str]) -> Dict[str, List[str]]:
    raw_categorical = {
        "customer_id", "event_type_nm", "event_desc", "channel_indicator_type",
        "channel_indicator_sub_type", "currency_iso_cd", "mcc_code_i", "pos_cd", "timezone",
        "operating_system_type", "phone_voip_call_state", "web_rdp_connection",
        "developer_tools_i", "compromised_i", "device_fp",
    }
    pair_categorical = {
        "pair_event_type_subtype", "pair_event_desc_mcc", "pair_timezone_os", "pair_mcc_pos",
    }
    event_numeric = {
        "amt", "amt_log_abs", "amt_is_negative", "hour", "weekday", "day", "month",
        "is_weekend", "is_night", "is_work_hours", "daypart", "event_day_number", "battery_pct",
        "os_ver_major", "screen_w", "screen_h", "screen_pixels", "screen_ratio", "session_id",
    }
    core_history = {
        "cust_prev_events", "cust_prev_amt_mean", "cust_prev_amt_std", "cust_prev_amt_max",
        "sec_since_prev_event", "amt_delta_prev", "amt_delta_user_mean", "amt_abs_ratio_prev",
        "amt_abs_to_user_mean", "amt_abs_to_user_max", "amt_zscore_user",
    }
    session_day = {
        "events_before_today", "day_prev_amt_sum", "session_prev_amt_sum", "session_prev_amt_mean",
        "sec_since_session_start", "is_first_event_in_session",
    }
    label_feedback_global = {
        "cust_prev_red_lbl_cnt", "cust_prev_yellow_lbl_cnt", "cust_prev_labeled_cnt",
        "cust_prev_red_lbl_rate", "cust_prev_yellow_lbl_rate", "cust_prev_susp_lbl_rate",
        "cust_prev_any_red_flag", "cust_prev_any_yellow_flag", "sec_since_prev_red_lbl",
        "sec_since_prev_yellow_lbl",
    }

    blocks: Dict[str, List[str]] = {
        "raw_categorical": [],
        "pair_categorical": [],
        "event_numeric": [],
        "core_history": [],
        "repeat_statistics": [],
        "repeat_recency": [],
        "novelty_transitions": [],
        "session_day": [],
        "short_windows": [],
        "label_feedback_global": [],
        "label_feedback_entity": [],
        "pair_priors": [],
        "single_priors": [],
        "other": [],
    }

    for c in feature_cols:
        if c.startswith("prior_pair_"):
            blocks["pair_priors"].append(c)
        elif c.startswith("prior_"):
            blocks["single_priors"].append(c)
        elif c in pair_categorical:
            blocks["pair_categorical"].append(c)
        elif c in raw_categorical:
            blocks["raw_categorical"].append(c)
        elif c in event_numeric:
            blocks["event_numeric"].append(c)
        elif c in core_history:
            blocks["core_history"].append(c)
        elif c in session_day:
            blocks["session_day"].append(c)
        elif ("_last_5" in c) or ("_last_20" in c) or ("_last_100" in c):
            blocks["short_windows"].append(c)
        elif c in label_feedback_global:
            blocks["label_feedback_global"].append(c)
        elif c.startswith("cnt_prev_labeled_same_") or c.startswith("cnt_prev_red_same_") or c.startswith("cnt_prev_yellow_same_") or c.startswith("red_rate_prev_same_"):
            blocks["label_feedback_entity"].append(c)
        elif c.startswith("cnt_prev_same_") or c.startswith("share_prev_same_"):
            blocks["repeat_statistics"].append(c)
        elif c.startswith("sec_since_prev_same_"):
            blocks["repeat_recency"].append(c)
        elif c.startswith("is_new_") or c.startswith("changed_"):
            blocks["novelty_transitions"].append(c)
        else:
            blocks["other"].append(c)

    return {k: v for k, v in blocks.items() if v}


MODEL_BLOCKS = {
    "main": [
        "raw_categorical", "event_numeric", "core_history", "repeat_statistics",
        "repeat_recency", "short_windows", "label_feedback_global",
        "label_feedback_entity", "pair_priors",
    ],
    "recent": [
        "raw_categorical", "event_numeric", "core_history", "repeat_statistics",
        "repeat_recency", "short_windows", "label_feedback_global",
        "label_feedback_entity", "pair_priors",
    ],
    "susp": [
        "raw_categorical", "event_numeric", "core_history", "repeat_statistics",
        "repeat_recency", "session_day", "short_windows", "label_feedback_global",
        "label_feedback_entity", "pair_priors",
    ],
    "rg": [
        "raw_categorical", "pair_categorical", "event_numeric", "core_history",
        "repeat_statistics", "repeat_recency", "short_windows",
        "label_feedback_global", "pair_priors",
    ],
}

def select_model_features(model_name: str, feature_cols: List[str], logger: Optional[logging.Logger] = None) -> Tuple[List[str], Dict[str, List[str]]]:
    blocks = feature_blocks(feature_cols)
    chosen_blocks = MODEL_BLOCKS[model_name]
    selected: List[str] = []
    for block in chosen_blocks:
        selected.extend(blocks.get(block, []))
    selected = [c for c in feature_cols if c in set(selected)]
    if logger is not None:
        logger.info("[%s] feature blocks -> %s", model_name, ", ".join(f"{b}:{len(blocks.get(b, []))}" for b in chosen_blocks))
        logger.info("[%s] selected features: %s", model_name, len(selected))
    return selected, blocks

def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -40, 40)
    return 1.0 / (1.0 + np.exp(-x))


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-8, 1 - 1e-8)
    return np.log(p / (1 - p))


def _catboost_params_from_notebook(params_like_catboost: Dict[str, float], seed: int, use_gpu: bool, log_every: int) -> Dict[str, object]:
    params = {
        "loss_function": "Logloss",
        "eval_metric": "AUC",
        "iterations": int(params_like_catboost.get("iterations", 5000)),
        "learning_rate": float(params_like_catboost.get("learning_rate", 0.05)),
        "depth": int(params_like_catboost.get("depth", 8)),
        "l2_leaf_reg": float(params_like_catboost.get("l2_leaf_reg", 8.0)),
        "od_type": "Iter",
        "od_wait": int(params_like_catboost.get("od_wait", 250)),
        "random_seed": seed,
        "allow_writing_files": False,
        "verbose": int(log_every),
        "metric_period": int(log_every),
        "use_best_model": True,
    }
    if use_gpu:
        params.update({"task_type": "GPU", "devices": "0"})
    else:
        params.update({"task_type": "CPU", "thread_count": max(1, (os.cpu_count() or 4) - 1)})
    return params


def sanitize_categorical_matrix(df: pd.DataFrame, cat_cols: List[str]) -> pd.DataFrame:
    """Final safety pass before CatBoost: ensure categorical columns are non-negative int32."""
    if df is None:
        return df
    df = df.copy()
    for c in cat_cols:
        if c not in df.columns:
            continue
        s = pd.to_numeric(df[c], errors="coerce").fillna(-1).astype(np.int64)
        df[c] = np.where(s < 0, 0, s).astype(np.int32)
    return df


def fit_catboost_with_holdout(
    logger: logging.Logger,
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    w_val: np.ndarray,
    feature_cols: List[str],
    cat_cols: List[str],
    params_like_catboost: Dict[str, float],
    random_seed: int,
    use_gpu: bool,
    log_every: int,
    model_name: str,
) -> Tuple[CatBoostClassifier, int, float, Dict[str, object]]:
    params = _catboost_params_from_notebook(params_like_catboost, seed=random_seed, use_gpu=use_gpu, log_every=log_every)

    X_tr_cb = sanitize_categorical_matrix(X_tr[feature_cols], cat_cols)
    X_val_cb = sanitize_categorical_matrix(X_val[feature_cols], cat_cols)

    train_pool = Pool(X_tr_cb, label=y_tr, weight=w_tr, cat_features=cat_cols, feature_names=feature_cols)
    valid_pool = Pool(X_val_cb, label=y_val, weight=w_val, cat_features=cat_cols, feature_names=feature_cols)

    try:
        model = CatBoostClassifier(**params)
        model.fit(train_pool, eval_set=valid_pool, use_best_model=True)
    except Exception as e:
        if use_gpu:
            logger.warning("[%s] GPU fit failed, fallback to CPU: %s", model_name, e)
            params.pop("devices", None)
            params["task_type"] = "CPU"
            params["thread_count"] = max(1, (os.cpu_count() or 4) - 1)
            model = CatBoostClassifier(**params)
            model.fit(train_pool, eval_set=valid_pool, use_best_model=True)
        else:
            raise

    val_raw = model.predict(valid_pool, prediction_type="RawFormulaVal")
    val_ap = average_precision_score(y_val, val_raw)
    best_iter = model.get_best_iteration()
    if best_iter is None or best_iter <= 0:
        best_iter = int(params.get("iterations", 5000))
    else:
        best_iter = int(best_iter) + 1
    logger.info("[%s] best_iter=%s, val_pr_auc=%.6f", model_name, best_iter, val_ap)

    used_params = dict(params)
    used_params["best_iteration"] = best_iter
    return model, int(best_iter), float(val_ap), used_params


def refit_full_catboost(
    X: pd.DataFrame,
    y: np.ndarray,
    w: np.ndarray,
    feature_cols: List[str],
    cat_cols: List[str],
    used_params: Dict[str, object],
    best_iter: int,
) -> CatBoostClassifier:
    params = dict(used_params)
    params.pop("best_iteration", None)
    params.pop("use_best_model", None)
    params.pop("verbose", None)
    params.pop("metric_period", None)
    params.pop("od_type", None)
    params.pop("od_wait", None)
    params["iterations"] = int(max(300, best_iter))
    params["verbose"] = 200
    params["metric_period"] = 100

    X_cb = sanitize_categorical_matrix(X[feature_cols], cat_cols)
    train_pool = Pool(X_cb, label=y, weight=w, cat_features=cat_cols, feature_names=feature_cols)
    model = CatBoostClassifier(**params)
    model.fit(train_pool)
    return model


def split_train_test_pretest_frames(features: pl.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_pl = features.filter(pl.col("is_train_sample")).with_columns(pl.col("target_bin").cast(pl.Int8))
    test_pl = features.filter(pl.col("is_test"))
    pretest_pl = features.filter(pl.col("is_pretest"))

    train_df = train_pl.to_pandas()
    test_df = test_pl.to_pandas()
    pretest_df = pretest_pl.to_pandas()

    del train_pl, test_pl, pretest_pl, features
    gc.collect()

    for df in (train_df, test_df, pretest_df):
        df["event_ts"] = pd.to_datetime(df["event_ts"])
        df["is_pseudo"] = False
        df["sample_weight_mult"] = 1.0
    return train_df, test_df, pretest_df


def encode_catboost_categorical_frame(df: pd.DataFrame, cat_cols: List[str]) -> pd.DataFrame:
    """Encode categorical columns for LightGBM as non-negative int32 values.

    LightGBM treats negative categorical values as missing/NaN and emits warnings.
    We map all missing/invalid/negative values to 0 and shift valid categories by +1.
    """
    for c in cat_cols:
        s = pd.to_numeric(df[c], errors="coerce").fillna(-1).astype(np.int64)
        df[c] = np.where(s < 0, 0, s + 1).astype(np.int32)
    return df


def preprocess_full_frames(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: List[str],
    cat_cols: List[str],
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str], List[str], pd.Series]:
    feature_cols = [c for c in feature_cols if c not in {"target", "keep_green", "event_date"}]
    cat_cols = [c for c in cat_cols if c in feature_cols]
    num_cols = [c for c in feature_cols if c not in cat_cols]

    train_df = train_df.sort_values("event_ts").reset_index(drop=True)
    test_df = test_df.sort_values("event_ts").reset_index(drop=True)

    train_df = encode_catboost_categorical_frame(train_df, cat_cols)
    test_df = encode_catboost_categorical_frame(test_df, cat_cols)

    medians = train_df[num_cols].median(numeric_only=True)
    train_df[num_cols] = train_df[num_cols].fillna(medians)
    test_df[num_cols] = test_df[num_cols].fillna(medians)

    return train_df, test_df, cat_cols, num_cols, medians


def preprocess_honest_train_df(
    train_df: pd.DataFrame,
    feature_cols: List[str],
    cat_cols: List[str],
    val_start: pd.Timestamp,
) -> Tuple[pd.DataFrame, List[str], List[str], pd.Series]:
    feature_cols = [c for c in feature_cols if c not in {"target", "keep_green", "event_date"}]
    cat_cols = [c for c in cat_cols if c in feature_cols]
    num_cols = [c for c in feature_cols if c not in cat_cols]

    train_df = train_df.sort_values("event_ts").reset_index(drop=True)

    train_df = encode_catboost_categorical_frame(train_df, cat_cols)

    tr_mask = train_df["event_ts"] < val_start
    medians = train_df.loc[tr_mask, num_cols].median(numeric_only=True)
    train_df[num_cols] = train_df[num_cols].fillna(medians)

    return train_df, cat_cols, num_cols, medians


def preprocess_extra_frame(
    df: pd.DataFrame,
    feature_cols: List[str],
    cat_cols: List[str],
    medians: pd.Series,
) -> pd.DataFrame:
    feature_cols = [c for c in feature_cols if c not in {"target", "keep_green", "event_date"}]
    cat_cols = [c for c in cat_cols if c in feature_cols]
    num_cols = [c for c in feature_cols if c not in cat_cols]

    df = df.sort_values("event_ts").reset_index(drop=True)
    df = encode_catboost_categorical_frame(df, cat_cols)
    if len(num_cols):
        df[num_cols] = df[num_cols].fillna(medians)
    return df



def build_pseudolabeled_pretest(
    cfg: RunConfig,
    logger: logging.Logger,
    pretest_df: pd.DataFrame,
    feature_cols_main: List[str],
    cat_cols_main: List[str],
    feature_cols_recent: List[str],
    cat_cols_recent: List[str],
    feature_cols_susp: List[str],
    cat_cols_susp: List[str],
    feature_cols_rg: List[str],
    cat_cols_rg: List[str],
    model_main: CatBoostClassifier,
    model_recent: CatBoostClassifier,
    model_susp: CatBoostClassifier,
    model_rg: CatBoostClassifier,
    best_iter_main: int,
    best_iter_recent: int,
    best_iter_susp: int,
    best_iter_rg: int,
    blend_weights: Tuple[float, float, float],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if pretest_df.empty:
        return pd.DataFrame(), pd.DataFrame()

    X_pre_main = sanitize_categorical_matrix(pretest_df[feature_cols_main], cat_cols_main)
    X_pre_recent = sanitize_categorical_matrix(pretest_df[feature_cols_recent], cat_cols_recent)
    X_pre_susp = sanitize_categorical_matrix(pretest_df[feature_cols_susp], cat_cols_susp)
    X_pre_rg = sanitize_categorical_matrix(pretest_df[feature_cols_rg], cat_cols_rg)

    raw_main = model_main.predict(Pool(X_pre_main, cat_features=cat_cols_main, feature_names=feature_cols_main), prediction_type="RawFormulaVal")
    raw_recent = model_recent.predict(Pool(X_pre_recent, cat_features=cat_cols_recent, feature_names=feature_cols_recent), prediction_type="RawFormulaVal")
    raw_susp = model_susp.predict(Pool(X_pre_susp, cat_features=cat_cols_susp, feature_names=feature_cols_susp), prediction_type="RawFormulaVal")
    raw_rg = model_rg.predict(Pool(X_pre_rg, cat_features=cat_cols_rg, feature_names=feature_cols_rg), prediction_type="RawFormulaVal")
    raw_prod = _logit(_sigmoid(raw_susp) * _sigmoid(raw_rg))

    w_m, w_r, w_p = blend_weights
    raw_blend = w_m * raw_main + w_r * raw_recent + w_p * raw_prod

    pred_df = pd.DataFrame({
        "event_id": pretest_df["event_id"].values,
        "customer_id": pretest_df["customer_id"].values,
        "event_ts": pretest_df["event_ts"].values,
        "raw_main": raw_main,
        "raw_recent": raw_recent,
        "raw_susp": raw_susp,
        "raw_rg": raw_rg,
        "raw_prod": raw_prod,
        "raw_blend": raw_blend,
    })
    pred_df["p_main"] = _sigmoid(pred_df["raw_main"].values)
    pred_df["p_recent"] = _sigmoid(pred_df["raw_recent"].values)
    pred_df["p_susp"] = _sigmoid(pred_df["raw_susp"].values)
    pred_df["p_rg"] = _sigmoid(pred_df["raw_rg"].values)
    pred_df["p_blend"] = _sigmoid(pred_df["raw_blend"].values)

    red_mask = (pred_df["p_blend"] >= cfg.pseudo_red_min) & (pred_df["p_susp"] >= cfg.pseudo_susp_red_min) & (pred_df["p_rg"] >= cfg.pseudo_rg_red_min)
    red = pred_df.loc[red_mask].copy()
    red["pseudo_conf"] = red["p_blend"] * red["p_susp"] * red["p_rg"]
    red = red.sort_values(["pseudo_conf", "p_blend"], ascending=False).head(cfg.pseudo_max_red)
    red["pseudo_target_raw"] = 1
    red["sample_weight_mult"] = cfg.pseudo_weight_red * (0.5 + 0.5 * ((red["p_blend"] - cfg.pseudo_red_min) / max(1e-6, 1.0 - cfg.pseudo_red_min)).clip(lower=0, upper=1))

    taken_ids = set(red["event_id"].tolist())

    yellow_mask = (pred_df["p_susp"] >= cfg.pseudo_yellow_susp_min) & (pred_df["p_rg"] <= cfg.pseudo_rg_yellow_max) & (pred_df["p_blend"] <= cfg.pseudo_blend_yellow_max) & (~pred_df["event_id"].isin(taken_ids))
    yellow = pred_df.loc[yellow_mask].copy()
    yellow["pseudo_conf"] = yellow["p_susp"] * (1.0 - yellow["p_rg"]) * (1.0 - yellow["p_blend"])
    yellow = yellow.sort_values(["pseudo_conf", "p_susp"], ascending=False).head(cfg.pseudo_max_yellow)
    yellow["pseudo_target_raw"] = 0
    yellow["sample_weight_mult"] = cfg.pseudo_weight_yellow * (0.5 + 0.5 * ((yellow["p_susp"] - cfg.pseudo_yellow_susp_min) / max(1e-6, 1.0 - cfg.pseudo_yellow_susp_min)).clip(lower=0, upper=1))

    taken_ids.update(yellow["event_id"].tolist())

    green_mask = (pred_df["p_blend"] <= cfg.pseudo_green_max) & (pred_df["p_susp"] <= cfg.pseudo_susp_green_max) & (~pred_df["event_id"].isin(taken_ids))
    green = pred_df.loc[green_mask].copy()
    green["pseudo_conf"] = (1.0 - green["p_blend"]) * (1.0 - green["p_susp"])
    green = green.sort_values(["p_susp", "p_blend"], ascending=True).head(cfg.pseudo_max_green)
    green["pseudo_target_raw"] = -1
    green["sample_weight_mult"] = cfg.pseudo_weight_green * (0.5 + 0.5 * ((cfg.pseudo_green_max - green["p_blend"]) / max(1e-6, cfg.pseudo_green_max)).clip(lower=0, upper=1))

    pseudo_pred_df = pd.concat([red, yellow, green], ignore_index=True)
    if pseudo_pred_df.empty:
        logger.info("No confident pseudo-labels selected on pretest.")
        return pd.DataFrame(), pred_df

    pseudo_pred_df["sample_weight_mult"] = pseudo_pred_df["sample_weight_mult"].clip(lower=0.05).astype(np.float32)
    pseudo_pred_df = pseudo_pred_df.sort_values(["event_ts", "event_id"]).reset_index(drop=True)

    pseudo_features = pretest_df.merge(
        pseudo_pred_df[["event_id", "pseudo_target_raw", "sample_weight_mult", "p_blend", "p_susp", "p_rg", "pseudo_conf"]],
        on="event_id",
        how="inner",
    ).copy()
    pseudo_features["period"] = "pretest_pseudo"
    pseudo_features["is_train_sample"] = True
    pseudo_features["is_pretest"] = False
    pseudo_features["is_test"] = False
    pseudo_features["is_pseudo"] = True
    pseudo_features["train_target_raw"] = pseudo_features["pseudo_target_raw"].astype(np.int8)
    pseudo_features["target_bin"] = (pseudo_features["train_target_raw"] == 1).astype(np.int8)

    logger.info(
        "Pseudo-labels selected on pretest -> total=%s | red=%s | yellow=%s | green=%s",
        len(pseudo_features),
        int((pseudo_features["train_target_raw"] == 1).sum()),
        int((pseudo_features["train_target_raw"] == 0).sum()),
        int((pseudo_features["train_target_raw"] == -1).sum()),
    )
    return pseudo_features, pred_df


def train_and_validate(cfg: RunConfig, logger: logging.Logger) -> None:
    ensure_dirs(cfg)

    logger.info("DATA_DIR: %s", cfg.data_dir.resolve())
    logger.info("CACHE_DIR: %s", cfg.cache_dir.resolve())
    logger.info("OUTPUT_DIR: %s", cfg.output_dir.resolve())
    logger.info("Run config:\n%s", json.dumps(asdict(cfg), ensure_ascii=False, indent=2, default=str))

    labels_lf = pl.scan_parquet(cfg.data_dir / "train_labels.parquet")
    labels_df = pl.read_parquet(cfg.data_dir / "train_labels.parquet")
    logger.info("Labels: %s", labels_df.shape)

    val_start = cfg.val_start_ts()
    recent_border = cfg.recent_border_ts()

    logger.info("Building val_honest features first to reduce peak RAM usage...")
    features_val = build_feature_table(cfg, logger, labels_lf, mode="val_honest", val_cutoff=val_start)
    train_val_df, _, _ = split_train_test_pretest_frames(features_val)
    del features_val
    gc.collect()

    all_feature_cols = [c for c in train_val_df.columns if c not in META_COLS]
    if cfg.add_category_priors:
        all_feature_cols = [c for c in all_feature_cols if c != "target"]

    train_val_df, cat_cols_val, num_cols_val, _ = preprocess_honest_train_df(
        train_df=train_val_df,
        feature_cols=all_feature_cols,
        cat_cols=CAT_COLS,
        val_start=val_start,
    )

    logger.info("Building full features after val_honest preprocessing...")
    features_full = build_feature_table(cfg, logger, labels_lf, mode="full", val_cutoff=None)
    train_full_df, test_df, pretest_df = split_train_test_pretest_frames(features_full)
    del features_full
    gc.collect()

    train_full_df, test_df, cat_cols, num_cols, medians_full = preprocess_full_frames(
        train_df=train_full_df,
        test_df=test_df,
        feature_cols=all_feature_cols,
        cat_cols=CAT_COLS,
    )
    pretest_df = preprocess_extra_frame(pretest_df, feature_cols=all_feature_cols, cat_cols=CAT_COLS, medians=medians_full)

    logger.info("All features after pruning priors-only keys: %s", len(all_feature_cols))
    logger.info("Categorical features available: %s", len(cat_cols))
    logger.info("Numerical features available: %s", len(num_cols))
    logger.info("Train sample(full): %s", train_full_df.shape)
    logger.info("Train sample(val-honest): %s", train_val_df.shape)
    logger.info("Pretest rows: %s", pretest_df.shape)
    logger.info("Test rows: %s", test_df.shape)

    assert cat_cols == cat_cols_val
    assert set(num_cols) == set(num_cols_val)

    blocks_all = feature_blocks(all_feature_cols)
    feature_cols_by_model: Dict[str, List[str]] = {}
    cat_cols_by_model: Dict[str, List[str]] = {}
    for model_name in ("main", "recent", "susp", "rg"):
        feature_cols_by_model[model_name], _ = select_model_features(model_name, all_feature_cols, logger=logger)
        cat_cols_by_model[model_name] = [c for c in cat_cols if c in feature_cols_by_model[model_name]]

    val_mask = train_val_df["event_ts"] >= val_start
    y_main_val_all = train_val_df["target_bin"].astype(np.int8).values

    feature_cols_main = feature_cols_by_model["main"]
    cat_cols_main = cat_cols_by_model["main"]
    X_main_tr = train_val_df.loc[~val_mask, feature_cols_main]
    y_main_tr = y_main_val_all[~val_mask]
    w_main_tr = make_weights(
        train_val_df.loc[~val_mask, "train_target_raw"].values,
        train_val_df.loc[~val_mask, "event_ts"].values,
        neg_sample_border=cfg.neg_sample_border,
        sample_weight_mult=train_val_df.loc[~val_mask, "sample_weight_mult"].values,
    )

    X_main_val = train_val_df.loc[val_mask, feature_cols_main]
    y_main_val = y_main_val_all[val_mask]
    w_main_val = make_weights(
        train_val_df.loc[val_mask, "train_target_raw"].values,
        train_val_df.loc[val_mask, "event_ts"].values,
        neg_sample_border=cfg.neg_sample_border,
        sample_weight_mult=train_val_df.loc[val_mask, "sample_weight_mult"].values,
    )

    logger.info("Main train rows: %s | Main val rows: %s", len(X_main_tr), len(X_main_val))
    params_main = {"iterations": 5000, "learning_rate": 0.05, "depth": 8, "l2_leaf_reg": 8.0, "od_wait": 300}
    main_val_booster, best_iter_main, ap_main, used_params_main = fit_catboost_with_holdout(
        logger=logger, X_tr=X_main_tr, y_tr=y_main_tr, w_tr=w_main_tr, X_val=X_main_val, y_val=y_main_val, w_val=w_main_val,
        feature_cols=feature_cols_main, cat_cols=cat_cols_main, params_like_catboost=params_main, random_seed=cfg.random_seed,
        use_gpu=cfg.use_gpu, log_every=cfg.log_every, model_name="main",
    )

    recent_mask_all = (train_val_df["event_ts"] >= recent_border) | (train_val_df["train_target_raw"] != -1)
    recent_train_mask = recent_mask_all & (~val_mask)
    recent_val_mask = recent_mask_all & val_mask
    feature_cols_recent = feature_cols_by_model["recent"]
    cat_cols_recent = cat_cols_by_model["recent"]

    X_recent_tr = train_val_df.loc[recent_train_mask, feature_cols_recent]
    y_recent_tr = train_val_df.loc[recent_train_mask, "target_bin"].astype(np.int8).values
    w_recent_tr = make_weights(
        train_val_df.loc[recent_train_mask, "train_target_raw"].values,
        train_val_df.loc[recent_train_mask, "event_ts"].values,
        neg_sample_border=cfg.neg_sample_border,
        sample_weight_mult=train_val_df.loc[recent_train_mask, "sample_weight_mult"].values,
    )

    X_recent_val = train_val_df.loc[recent_val_mask, feature_cols_recent]
    y_recent_val = train_val_df.loc[recent_val_mask, "target_bin"].astype(np.int8).values
    w_recent_val = make_weights(
        train_val_df.loc[recent_val_mask, "train_target_raw"].values,
        train_val_df.loc[recent_val_mask, "event_ts"].values,
        neg_sample_border=cfg.neg_sample_border,
        sample_weight_mult=train_val_df.loc[recent_val_mask, "sample_weight_mult"].values,
    )

    logger.info("Recent train rows: %s | Recent val rows: %s", len(X_recent_tr), len(X_recent_val))
    params_recent = {"iterations": 5000, "learning_rate": 0.05, "depth": 8, "l2_leaf_reg": 8.0, "od_wait": 250}
    recent_val_booster, best_iter_recent, ap_recent_recentmask, used_params_recent = fit_catboost_with_holdout(
        logger=logger, X_tr=X_recent_tr, y_tr=y_recent_tr, w_tr=w_recent_tr, X_val=X_recent_val, y_val=y_recent_val, w_val=w_recent_val,
        feature_cols=feature_cols_recent, cat_cols=cat_cols_recent, params_like_catboost=params_recent, random_seed=cfg.random_seed,
        use_gpu=cfg.use_gpu, log_every=cfg.log_every, model_name="recent",
    )

    raw_target = train_val_df["train_target_raw"].values
    y_susp = (raw_target != -1).astype(np.int8)
    w_susp = np.where(raw_target != -1, 6.0, 1.2).astype(np.float32) * train_val_df["sample_weight_mult"].values.astype(np.float32)
    feature_cols_susp = feature_cols_by_model["susp"]
    cat_cols_susp = cat_cols_by_model["susp"]

    params_susp = {"iterations": 5000, "learning_rate": 0.05, "depth": 8, "l2_leaf_reg": 8.0, "od_wait": 250}
    susp_val_booster, best_iter_susp, ap_susp_holdout, used_params_susp = fit_catboost_with_holdout(
        logger=logger,
        X_tr=train_val_df.loc[~val_mask, feature_cols_susp], y_tr=y_susp[~val_mask], w_tr=w_susp[~val_mask],
        X_val=train_val_df.loc[val_mask, feature_cols_susp], y_val=y_susp[val_mask], w_val=w_susp[val_mask],
        feature_cols=feature_cols_susp, cat_cols=cat_cols_susp, params_like_catboost=params_susp, random_seed=cfg.random_seed,
        use_gpu=cfg.use_gpu, log_every=cfg.log_every, model_name="susp",
    )

    labeled_mask = train_val_df["train_target_raw"].values != -1
    labeled_train_mask = labeled_mask & (~val_mask)
    labeled_val_mask = labeled_mask & val_mask
    feature_cols_rg = feature_cols_by_model["rg"]
    cat_cols_rg = cat_cols_by_model["rg"]

    params_rg = {"iterations": 5000, "learning_rate": 0.05, "depth": 8, "l2_leaf_reg": 8.0, "od_wait": 250}
    rg_val_booster, best_iter_rg, ap_rg_labeled, used_params_rg = fit_catboost_with_holdout(
        logger=logger,
        X_tr=train_val_df.loc[labeled_train_mask, feature_cols_rg],
        y_tr=train_val_df.loc[labeled_train_mask, "target_bin"].astype(np.int8).values,
        w_tr=(np.where(train_val_df.loc[labeled_train_mask, "train_target_raw"].values == 1, 2.2, 1.0).astype(np.float32) * train_val_df.loc[labeled_train_mask, "sample_weight_mult"].values.astype(np.float32)),
        X_val=train_val_df.loc[labeled_val_mask, feature_cols_rg],
        y_val=train_val_df.loc[labeled_val_mask, "target_bin"].astype(np.int8).values,
        w_val=(np.where(train_val_df.loc[labeled_val_mask, "train_target_raw"].values == 1, 2.2, 1.0).astype(np.float32) * train_val_df.loc[labeled_val_mask, "sample_weight_mult"].values.astype(np.float32)),
        feature_cols=feature_cols_rg, cat_cols=cat_cols_rg, params_like_catboost=params_rg, random_seed=cfg.random_seed,
        use_gpu=cfg.use_gpu, log_every=cfg.log_every, model_name="rg",
    )

    y_val_global = train_val_df.loc[val_mask, "target_bin"].astype(np.int8).values
    pred_main_val = main_val_booster.predict(
        Pool(sanitize_categorical_matrix(train_val_df.loc[val_mask, feature_cols_main].copy(), cat_cols_main), cat_features=cat_cols_main, feature_names=feature_cols_main),
        prediction_type="RawFormulaVal",
    )
    pred_recent_val = recent_val_booster.predict(
        Pool(sanitize_categorical_matrix(train_val_df.loc[val_mask, feature_cols_recent].copy(), cat_cols_recent), cat_features=cat_cols_recent, feature_names=feature_cols_recent),
        prediction_type="RawFormulaVal",
    )
    pred_susp_val = susp_val_booster.predict(
        Pool(sanitize_categorical_matrix(train_val_df.loc[val_mask, feature_cols_susp].copy(), cat_cols_susp), cat_features=cat_cols_susp, feature_names=feature_cols_susp),
        prediction_type="RawFormulaVal",
    )
    pred_rg_val = rg_val_booster.predict(
        Pool(sanitize_categorical_matrix(train_val_df.loc[val_mask, feature_cols_rg].copy(), cat_cols_rg), cat_features=cat_cols_rg, feature_names=feature_cols_rg),
        prediction_type="RawFormulaVal",
    )
    pred_prod_val = _logit(_sigmoid(pred_susp_val) * _sigmoid(pred_rg_val))

    ap_main_global = average_precision_score(y_val_global, pred_main_val)
    ap_recent_global = average_precision_score(y_val_global, pred_recent_val)
    ap_prod_global = average_precision_score(y_val_global, pred_prod_val)
    ap_susp_global = average_precision_score(y_val_global, pred_susp_val)
    ap_rg_global = average_precision_score(y_val_global, pred_rg_val)

    best_ap = -1.0
    best_w: Optional[Tuple[float, float, float]] = None
    blend_rows: List[Dict[str, float]] = []
    for blend_w_main in np.arange(0.20, 0.96, 0.02):
        for blend_w_recent in np.arange(0.00, 0.51, 0.02):
            blend_w_prod = 1.0 - blend_w_main - blend_w_recent
            if blend_w_prod < 0:
                continue
            blend = blend_w_main * pred_main_val + blend_w_recent * pred_recent_val + blend_w_prod * pred_prod_val
            ap = average_precision_score(y_val_global, blend)
            row = {"w_main": float(blend_w_main), "w_recent": float(blend_w_recent), "w_prod": float(blend_w_prod), "ap": float(ap)}
            blend_rows.append(row)
            if ap > best_ap:
                best_ap = float(ap)
                best_w = (float(blend_w_main), float(blend_w_recent), float(blend_w_prod))

    logger.info("Main val PR-AUC:   %.6f", ap_main_global)
    logger.info("Recent val PR-AUC: %.6f", ap_recent_global)
    logger.info("Prod val PR-AUC:   %.6f", ap_prod_global)
    logger.info("Best blend weights (main,recent,prod): %s", best_w)
    logger.info("Best blended val PR-AUC: %.6f", best_ap)

    blend_df = pd.DataFrame(blend_rows).sort_values("ap", ascending=False)
    save_blend_search(cfg.output_dir, blend_df)

    X_main_full = train_full_df[feature_cols_main]
    y_main_full = train_full_df["target_bin"].astype(np.int8).values
    w_main_full = make_weights(train_full_df["train_target_raw"].values, train_full_df["event_ts"].values, neg_sample_border=cfg.neg_sample_border, sample_weight_mult=train_full_df["sample_weight_mult"].values)

    recent_mask_full = (train_full_df["event_ts"] >= recent_border) | (train_full_df["train_target_raw"] != -1)
    X_recent_full = train_full_df.loc[recent_mask_full, feature_cols_recent]
    y_recent_full = train_full_df.loc[recent_mask_full, "target_bin"].astype(np.int8).values
    w_recent_full = make_weights(train_full_df.loc[recent_mask_full, "train_target_raw"].values, train_full_df.loc[recent_mask_full, "event_ts"].values, neg_sample_border=cfg.neg_sample_border, sample_weight_mult=train_full_df.loc[recent_mask_full, "sample_weight_mult"].values)

    raw_target_full = train_full_df["train_target_raw"].values
    y_susp_full = (raw_target_full != -1).astype(np.int8)
    w_susp_full = np.where(raw_target_full != -1, 6.0, 1.2).astype(np.float32) * train_full_df["sample_weight_mult"].values.astype(np.float32)

    labeled_mask_full = train_full_df["train_target_raw"].values != -1
    X_rg_full = train_full_df.loc[labeled_mask_full, feature_cols_rg]
    y_rg_full = train_full_df.loc[labeled_mask_full, "target_bin"].astype(np.int8).values
    w_rg_full = np.where(train_full_df.loc[labeled_mask_full, "train_target_raw"].values == 1, 2.2, 1.0).astype(np.float32) * train_full_df.loc[labeled_mask_full, "sample_weight_mult"].values.astype(np.float32)

    if cfg.retrain_on_full:
        logger.info("Refit base full MAIN model...")
        model_main_base = refit_full_catboost(X_main_full, y_main_full, w_main_full, feature_cols_main, cat_cols_main, used_params_main, best_iter_main)
        logger.info("Refit base full RECENT model...")
        model_recent_base = refit_full_catboost(X_recent_full, y_recent_full, w_recent_full, feature_cols_recent, cat_cols_recent, used_params_recent, best_iter_recent)
        logger.info("Refit base full SUSP model...")
        model_susp_base = refit_full_catboost(train_full_df[feature_cols_susp], y_susp_full, w_susp_full, feature_cols_susp, cat_cols_susp, used_params_susp, best_iter_susp)
        logger.info("Refit base full RG model...")
        model_rg_base = refit_full_catboost(X_rg_full, y_rg_full, w_rg_full, feature_cols_rg, cat_cols_rg, used_params_rg, best_iter_rg)
    else:
        model_main_base = main_val_booster
        model_recent_base = recent_val_booster
        model_susp_base = susp_val_booster
        model_rg_base = rg_val_booster

    pseudo_selected_df = pd.DataFrame()
    pseudo_pred_df = pd.DataFrame()
    train_aug_df = train_full_df.copy()

    if cfg.use_pseudolabeling:
        assert best_w is not None
        pseudo_selected_df, pseudo_pred_df = build_pseudolabeled_pretest(
            cfg=cfg,
            logger=logger,
            pretest_df=pretest_df,
            feature_cols_main=feature_cols_main,
            cat_cols_main=cat_cols_main,
            feature_cols_recent=feature_cols_recent,
            cat_cols_recent=cat_cols_recent,
            feature_cols_susp=feature_cols_susp,
            cat_cols_susp=cat_cols_susp,
            feature_cols_rg=feature_cols_rg,
            cat_cols_rg=cat_cols_rg,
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
            pseudo_pred_df.to_parquet(cfg.output_dir / "pretest_predictions.parquet", index=False)
        if not pseudo_selected_df.empty:
            pseudo_selected_df.to_parquet(cfg.output_dir / "pretest_pseudolabels.parquet", index=False)
            keep_cols = list(train_full_df.columns)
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
        X_main_aug = train_aug_df[feature_cols_main]
        y_main_aug = train_aug_df["target_bin"].astype(np.int8).values
        w_main_aug = make_weights(train_aug_df["train_target_raw"].values, train_aug_df["event_ts"].values, neg_sample_border=cfg.neg_sample_border, sample_weight_mult=train_aug_df["sample_weight_mult"].values)

        recent_mask_aug = (train_aug_df["event_ts"] >= recent_border) | (train_aug_df["train_target_raw"] != -1)
        X_recent_aug = train_aug_df.loc[recent_mask_aug, feature_cols_recent]
        y_recent_aug = train_aug_df.loc[recent_mask_aug, "target_bin"].astype(np.int8).values
        w_recent_aug = make_weights(train_aug_df.loc[recent_mask_aug, "train_target_raw"].values, train_aug_df.loc[recent_mask_aug, "event_ts"].values, neg_sample_border=cfg.neg_sample_border, sample_weight_mult=train_aug_df.loc[recent_mask_aug, "sample_weight_mult"].values)

        raw_target_aug = train_aug_df["train_target_raw"].values
        y_susp_aug = (raw_target_aug != -1).astype(np.int8)
        w_susp_aug = np.where(raw_target_aug != -1, 6.0, 1.2).astype(np.float32) * train_aug_df["sample_weight_mult"].values.astype(np.float32)

        labeled_mask_aug = train_aug_df["train_target_raw"].values != -1
        X_rg_aug = train_aug_df.loc[labeled_mask_aug, feature_cols_rg]
        y_rg_aug = train_aug_df.loc[labeled_mask_aug, "target_bin"].astype(np.int8).values
        w_rg_aug = np.where(train_aug_df.loc[labeled_mask_aug, "train_target_raw"].values == 1, 2.2, 1.0).astype(np.float32) * train_aug_df.loc[labeled_mask_aug, "sample_weight_mult"].values.astype(np.float32)

        model_main_final = refit_full_catboost(X_main_aug, y_main_aug, w_main_aug, feature_cols_main, cat_cols_main, used_params_main, best_iter_main)
        model_recent_final = refit_full_catboost(X_recent_aug, y_recent_aug, w_recent_aug, feature_cols_recent, cat_cols_recent, used_params_recent, best_iter_recent)
        model_susp_final = refit_full_catboost(train_aug_df[feature_cols_susp], y_susp_aug, w_susp_aug, feature_cols_susp, cat_cols_susp, used_params_susp, best_iter_susp)
        model_rg_final = refit_full_catboost(X_rg_aug, y_rg_aug, w_rg_aug, feature_cols_rg, cat_cols_rg, used_params_rg, best_iter_rg)
    else:
        model_main_final = model_main_base
        model_recent_final = model_recent_base
        model_susp_final = model_susp_base
        model_rg_final = model_rg_base

    model_dir = cfg.output_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    model_main_final.save_model(str(model_dir / "main_catboost.cbm"))
    model_recent_final.save_model(str(model_dir / "recent_catboost.cbm"))
    model_susp_final.save_model(str(model_dir / "susp_catboost.cbm"))
    model_rg_final.save_model(str(model_dir / "rg_catboost.cbm"))

    test_pred_main = model_main_final.predict(
        Pool(sanitize_categorical_matrix(test_df[feature_cols_main].copy(), cat_cols_main), cat_features=cat_cols_main, feature_names=feature_cols_main),
        prediction_type="RawFormulaVal",
    )
    test_pred_recent = model_recent_final.predict(
        Pool(sanitize_categorical_matrix(test_df[feature_cols_recent].copy(), cat_cols_recent), cat_features=cat_cols_recent, feature_names=feature_cols_recent),
        prediction_type="RawFormulaVal",
    )
    test_pred_susp = model_susp_final.predict(
        Pool(sanitize_categorical_matrix(test_df[feature_cols_susp].copy(), cat_cols_susp), cat_features=cat_cols_susp, feature_names=feature_cols_susp),
        prediction_type="RawFormulaVal",
    )
    test_pred_rg = model_rg_final.predict(
        Pool(sanitize_categorical_matrix(test_df[feature_cols_rg].copy(), cat_cols_rg), cat_features=cat_cols_rg, feature_names=feature_cols_rg),
        prediction_type="RawFormulaVal",
    )
    test_pred_prod = _logit(_sigmoid(test_pred_susp) * _sigmoid(test_pred_rg))

    assert best_w is not None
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
        "event_id": train_val_df.loc[val_mask, "event_id"].values,
        "target": y_val_global,
        "pred_main": pred_main_val,
        "pred_recent": pred_recent_val,
        "pred_susp": pred_susp_val,
        "pred_rg": pred_rg_val,
        "pred_prod": pred_prod_val,
        "pred_blend": w_m * pred_main_val + w_r * pred_recent_val + w_p * pred_prod_val,
    })
    val_pred_df.to_parquet(cfg.output_dir / "val_predictions.parquet", index=False)

    arts = [
        ModelArtifacts("main", main_val_booster, model_main_final, best_iter_main, ap_main_global, used_params_main),
        ModelArtifacts("recent", recent_val_booster, model_recent_final, best_iter_recent, ap_recent_global, used_params_recent),
        ModelArtifacts("susp", susp_val_booster, model_susp_final, best_iter_susp, ap_susp_global, used_params_susp),
        ModelArtifacts("rg", rg_val_booster, model_rg_final, best_iter_rg, ap_rg_global, used_params_rg),
    ]
    save_feature_importance(cfg.output_dir, feature_cols_by_model, arts)

    metrics_payload = {
        "val_start": str(val_start),
        "recent_border": str(recent_border),
        "n_features_all": len(all_feature_cols),
        "n_features_by_model": {k: len(v) for k, v in feature_cols_by_model.items()},
        "n_cat_features_by_model": {k: len(v) for k, v in cat_cols_by_model.items()},
        "blocks_all": {k: len(v) for k, v in blocks_all.items()},
        "train_full_shape": list(train_full_df.shape),
        "train_full_aug_shape": list(train_aug_df.shape),
        "train_val_honest_shape": list(train_val_df.shape),
        "pretest_shape": list(pretest_df.shape),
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
            "thresholds": {
                "pseudo_red_min": cfg.pseudo_red_min,
                "pseudo_susp_red_min": cfg.pseudo_susp_red_min,
                "pseudo_rg_red_min": cfg.pseudo_rg_red_min,
                "pseudo_green_max": cfg.pseudo_green_max,
                "pseudo_susp_green_max": cfg.pseudo_susp_green_max,
                "pseudo_yellow_susp_min": cfg.pseudo_yellow_susp_min,
                "pseudo_rg_yellow_max": cfg.pseudo_rg_yellow_max,
                "pseudo_blend_yellow_max": cfg.pseudo_blend_yellow_max,
            },
            "caps": {
                "red": cfg.pseudo_max_red,
                "yellow": cfg.pseudo_max_yellow,
                "green": cfg.pseudo_max_green,
            },
        },
        "cache_files": {
            "features_full": [_feature_cache_name("full", p, None) for p in cfg.parts],
            "features_val_honest": [_feature_cache_name("val_honest", p, val_start) for p in cfg.parts],
            "priors_full": [_prior_cache_name(k, "full", None) for k in PRIOR_COL_DEFS.keys()],
            "priors_val_honest": [_prior_cache_name(k, "val_honest", val_start) for k in PRIOR_COL_DEFS.keys()],
        },
    }
    save_metrics(cfg.output_dir, metrics_payload)

    with open(cfg.output_dir / "feature_cols.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "all_feature_cols": all_feature_cols,
                "cat_cols_all": cat_cols,
                "num_cols_all": num_cols,
                "feature_cols_by_model": feature_cols_by_model,
                "cat_cols_by_model": cat_cols_by_model,
                "model_blocks": MODEL_BLOCKS,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    logger.info("Done.")

def main() -> None:
    cfg = parse_args()
    logger = setup_logging(cfg.output_dir)
    train_and_validate(cfg, logger)


if __name__ == "__main__":
    main()
