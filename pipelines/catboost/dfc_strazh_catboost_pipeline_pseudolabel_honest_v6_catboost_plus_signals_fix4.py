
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
import shutil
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
    # event numeric
    "amt", "amt_log_abs", "amt_is_negative", "hour", "weekday", "day", "month",
    "is_weekend", "is_night", "is_work_hours", "event_day_number", "battery_pct",
    "os_ver_major", "screen_w", "screen_h", "screen_pixels", "screen_ratio", "session_id",
    # user history / sequence
    "cust_prev_events", "cust_prev_amt_mean", "cust_prev_amt_std", "cust_prev_amt_max",
    "sec_since_prev_event", "amt_delta_prev", "amt_delta_user_mean", "amt_abs_ratio_prev",
    "amt_abs_to_user_mean", "amt_abs_to_user_max", "amt_zscore_user",
    "cnt_prev_same_type", "cnt_prev_same_desc", "cnt_prev_same_mcc", "cnt_prev_same_subtype",
    "cnt_prev_same_session", "cnt_prev_same_timezone", "cnt_prev_same_os", "cnt_prev_same_device",
    "share_prev_same_type", "share_prev_same_desc", "share_prev_same_mcc", "share_prev_same_subtype",
    "share_prev_same_session", "share_prev_same_timezone", "share_prev_same_os", "share_prev_same_device",
    "sec_since_prev_same_type", "sec_since_prev_same_desc", "sec_since_prev_same_mcc",
    "sec_since_prev_same_subtype", "sec_since_prev_same_session", "sec_since_prev_same_timezone",
    "sec_since_prev_same_os", "sec_since_prev_same_device",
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
    # contrast / burst / rank
    "amt_mean_last_5_to_last_100", "neg_share_last_5_to_last_100", "red_rate_last_5_to_last_100",
    "cnt_last_5_to_last_20", "sec_since_prev_to_user_median_gap", "sec_since_prev_to_same_desc_gap",
    "burst_events_5m", "burst_events_30m", "burst_events_2h", "burst_unique_desc_30m",
    "user_desc_entropy_last_20", "user_mcc_entropy_last_20", "user_subtype_entropy_last_20",
    "user_timezone_entropy_last_20", "user_device_entropy_last_20", "unique_desc_last_20",
    "unique_device_last_20", "unique_mcc_last_20", "share_same_device_last_20", "share_same_timezone_last_20",
    "amt_is_top1_last_20", "amt_percentile_last_100", "amt_abs_rank_last_20",
    "amt_std_last_5_to_last_100", "night_share_last_5_to_last_100", "weekend_share_last_5_to_last_100",
    "burst_events_30s", "burst_events_2m", "burst_events_10m", "burst_events_1h",
    "burst_velocity_30s_to_1h", "burst_velocity_2m_to_1h",
    "same_desc_streak_len", "same_mcc_streak_len", "same_subtype_streak_len",
    "share_same_desc_last_20", "share_same_mcc_last_20",
    "global_freq_pair_desc_mcc", "global_freq_pair_timezone_os", "global_log_cnt_pair_mcc_pos",
    "amt_to_user_desc_mean", "amt_to_user_mcc_mean", "amt_to_global_mcc_mean", "sec_since_prev_same_mcc_to_user_mcc_gap",
    "pair_device_mcc", "pair_device_timezone", "pair_mcc_hour",
    "user_hour_share", "user_weekday_share", "hour_rate_minus_global_hour_rate", "weekday_rate_minus_global_weekday_rate",
    # transitions / pair novelty
    "transition_desc_prev_to_curr", "transition_mcc_prev_to_curr", "transition_subtype_prev_to_curr",
    "transition_device_prev_to_curr", "transition_type_subtype_prev_to_curr",
    "cnt_prev_same_pair_desc_mcc", "cnt_prev_same_pair_type_subtype",
    "is_new_pair_desc_mcc_for_user", "is_new_pair_timezone_os_for_user",
    "sec_since_prev_same_pair_desc_mcc", "share_prev_same_pair_desc_mcc",
    # first-seen age / stability / regime
    "days_since_first_seen_desc", "days_since_first_seen_mcc", "days_since_first_seen_subtype",
    "days_since_first_seen_timezone", "days_since_first_seen_device", "days_since_first_seen_pair_desc_mcc",
    "device_streak_len", "timezone_streak_len", "os_streak_len", "session_event_rank",
    "days_since_customer_first_event", "days_since_customer_last_labeled", "customer_activity_age_days",
    "events_per_active_day", "recent_activity_to_lifetime_activity", "week_index_from_2025_06_01",
    # label-pressure / temporal context
    "red_lbl_cnt_7d", "yellow_lbl_cnt_7d", "red_lbl_cnt_30_events", "time_since_last_any_labeled",
    "same_desc_red_recent_flag", "same_mcc_red_recent_flag", "cnt_prev_same_hour_user", "cnt_prev_same_weekday_user", "user_dow_hour_seen_cnt",
    "is_unusual_hour_for_user", "is_unusual_weekday_for_user",
    # missingness / contradiction
    "battery_missing_now", "screen_missing_now", "os_version_missing_now", "device_fields_missing_cnt",
    "device_missing_changed_from_prev", "session_missing_changed_from_prev",
    "timezone_changed_but_device_same", "device_changed_but_session_same",
    "os_changed_but_device_fp_same", "screen_changed_but_os_same",
    "same_desc_but_amt_zscore_high", "same_device_but_timezone_new",
]

CAT_COLS = [
    "customer_id", "event_type_nm", "event_desc", "channel_indicator_type",
    "channel_indicator_sub_type", "currency_iso_cd", "mcc_code_i", "pos_cd",
    "timezone", "operating_system_type", "phone_voip_call_state", "web_rdp_connection",
    "developer_tools_i", "compromised_i", "device_fp",
    "pair_event_type_subtype", "pair_event_desc_mcc", "pair_timezone_os", "pair_mcc_pos",
    "pair_device_mcc", "pair_device_timezone", "pair_mcc_hour",
    "transition_desc_prev_to_curr", "transition_mcc_prev_to_curr", "transition_subtype_prev_to_curr",
    "transition_device_prev_to_curr", "transition_type_subtype_prev_to_curr",
]

META_COLS = [
    "event_id", "period", "event_ts", "is_train_sample", "is_test", "is_pretest",
    "train_target_raw", "target_bin", "is_pseudo", "sample_weight_mult",
]

PRIOR_COL_DEFS = {
    "event_desc": pl.col("event_desc").cast(pl.Int32, strict=False).fill_null(-1).alias("event_desc"),
    "mcc_code_i": pl.col("mcc_code").cast(pl.Int32, strict=False).fill_null(-1).alias("mcc_code_i"),
    "timezone": pl.col("timezone").cast(pl.Int32, strict=False).fill_null(-1).alias("timezone"),
    "operating_system_type": pl.col("operating_system_type").cast(pl.Int16, strict=False).fill_null(-1).alias("operating_system_type"),
    "channel_indicator_sub_type": pl.col("channel_indicator_sub_type").cast(pl.Int16, strict=False).fill_null(-1).alias("channel_indicator_sub_type"),
    "event_type_nm": pl.col("event_type_nm").cast(pl.Int32, strict=False).fill_null(-1).alias("event_type_nm"),
    "pos_cd": pl.col("pos_cd").cast(pl.Int16, strict=False).fill_null(-1).alias("pos_cd"),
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
}


def _entropy_from_values(values: object) -> float:
    if values is None:
        return 0.0
    arr = [int(v) for v in values if v is not None and int(v) >= 0]
    if len(arr) <= 1:
        return 0.0
    _, cnts = np.unique(np.asarray(arr, dtype=np.int64), return_counts=True)
    probs = cnts.astype(np.float64) / float(cnts.sum())
    return float(-(probs * np.log(probs + 1e-12)).sum())


def _median_positive(values: object) -> float:
    if values is None:
        return 0.0
    arr = [float(v) for v in values if v is not None and float(v) > 0]
    if not arr:
        return 0.0
    return float(np.median(np.asarray(arr, dtype=np.float64)))


SECONDS_PER_DAY = 86_400
TEST_PERIOD_START = pd.Timestamp("2025-06-01 00:00:00")
TEST_PERIOD_START_DAY_NUMBER = int(TEST_PERIOD_START.timestamp() // SECONDS_PER_DAY)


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
    feature_customer_buckets: int = 16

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
    parser.add_argument("--feature-customer-buckets", type=int, default=16)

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
        feature_customer_buckets=max(1, args.feature_customer_buckets),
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
        return f"features_v3_full_part_{part_id}.parquet"
    if mode == "val_honest":
        assert val_cutoff is not None
        return f"features_v3_valhonest_{_timestamp_slug(val_cutoff)}_part_{part_id}.parquet"
    raise ValueError(f"Unknown feature mode: {mode}")


def _prior_cache_name(key_name: str, mode: str, val_cutoff: Optional[pd.Timestamp]) -> str:
    if mode == "full":
        return f"prior_v2_full_{key_name}.parquet"
    if mode == "val_honest":
        assert val_cutoff is not None
        return f"prior_v2_valhonest_{_timestamp_slug(val_cutoff)}_{key_name}.parquet"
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


def _compute_and_write_features_for_concat_df(
    cfg: RunConfig,
    logger: logging.Logger,
    labels_lf: pl.LazyFrame | pl.DataFrame,
    df: pl.DataFrame,
    part_id: int,
    mode: str,
    out_path: Path,
    val_cutoff: Optional[pd.Timestamp] = None,
) -> Path:
    labels_df = labels_lf.collect() if isinstance(labels_lf, pl.LazyFrame) else labels_lf

    if mode == "full":
        df = (
            df.with_columns([
                pl.when(pl.col("period") == "test").then(pl.lit(3))
                .when(pl.col("period") == "pretest").then(pl.lit(2))
                .when(pl.col("period") == "train").then(pl.lit(1))
                .otherwise(pl.lit(0))
                .cast(pl.Int8)
                .alias("__source_priority")
            ])
            .sort(["customer_id", "event_id", "__source_priority", "event_dttm"], descending=[False, False, True, False])
            .unique(subset=["customer_id", "event_id"], keep="first")
            .drop("__source_priority")
        )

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
        pl.col("event_ts").dt.hour().cast(pl.Int8).alias("hour"),
        pl.col("event_ts").dt.weekday().cast(pl.Int8).alias("weekday"),
        pl.col("event_ts").dt.day().cast(pl.Int8).alias("day"),
        pl.col("event_ts").dt.month().cast(pl.Int8).alias("month"),
        (pl.col("event_ts").dt.weekday() >= 5).cast(pl.Int8).alias("is_weekend"),
        ((pl.col("event_ts").dt.hour() <= 5) | (pl.col("event_ts").dt.hour() >= 23)).cast(pl.Int8).alias("is_night"),
        ((pl.col("event_ts").dt.hour() >= 9) & (pl.col("event_ts").dt.hour() <= 18)).cast(pl.Int8).alias("is_work_hours"),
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
        pl.col("event_epoch").shift(1).over(["customer_id", "event_type_nm"]).alias("prev_same_type_epoch"),
        pl.col("event_epoch").shift(1).over(["customer_id", "event_desc"]).alias("prev_same_desc_epoch"),
        pl.col("event_epoch").shift(1).over(["customer_id", "mcc_code_i"]).alias("prev_same_mcc_epoch"),
        pl.col("event_epoch").shift(1).over(["customer_id", "channel_indicator_sub_type"]).alias("prev_same_subtype_epoch"),
        pl.col("event_epoch").shift(1).over(["customer_id", "session_id"]).alias("prev_same_session_epoch"),
        pl.col("event_epoch").shift(1).over(["customer_id", "timezone"]).alias("prev_same_timezone_epoch"),
        pl.col("event_epoch").shift(1).over(["customer_id", "operating_system_type"]).alias("prev_same_os_epoch"),
        pl.col("event_epoch").shift(1).over(["customer_id", "device_fp"]).alias("prev_same_device_epoch"),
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
        pl.col("pair_event_type_subtype").shift(1).over("customer_id").alias("prev_pair_event_type_subtype"),
        pl.col("screen_w").shift(1).over("customer_id").alias("prev_screen_w"),
        pl.col("screen_h").shift(1).over("customer_id").alias("prev_screen_h"),
        pl.col("event_epoch").shift(5).over("customer_id").alias("prev_5_epoch"),
        pl.col("event_epoch").shift(20).over("customer_id").alias("prev_20_epoch"),
        (pl.col("event_id").cum_count().over(["customer_id", "pair_event_desc_mcc"]) - 1).cast(pl.Int32).alias("cnt_prev_same_pair_desc_mcc"),
        (pl.col("event_id").cum_count().over(["customer_id", "pair_event_type_subtype"]) - 1).cast(pl.Int32).alias("cnt_prev_same_pair_type_subtype"),
        (pl.col("event_id").cum_count().over(["customer_id", "pair_timezone_os"]) - 1).cast(pl.Int32).alias("cnt_prev_same_pair_timezone_os"),
        (pl.col("event_id").cum_count().over(["customer_id", "hour"]) - 1).cast(pl.Int32).alias("cnt_prev_same_hour_user"),
        (pl.col("event_id").cum_count().over(["customer_id", "weekday"]) - 1).cast(pl.Int32).alias("cnt_prev_same_weekday_user"),
        (pl.col("event_id").cum_count().over(["customer_id", "weekday", "hour"]) - 1).cast(pl.Int32).alias("user_dow_hour_seen_cnt"),
        pl.col("event_epoch").shift(1).over(["customer_id", "pair_event_desc_mcc"]).alias("prev_same_pair_desc_mcc_epoch"),
        pl.col("event_epoch").cum_min().over(["customer_id", "event_desc"]).cast(pl.Int64).alias("first_seen_desc_epoch"),
        pl.col("event_epoch").cum_min().over(["customer_id", "mcc_code_i"]).cast(pl.Int64).alias("first_seen_mcc_epoch"),
        pl.col("event_epoch").cum_min().over(["customer_id", "channel_indicator_sub_type"]).cast(pl.Int64).alias("first_seen_subtype_epoch"),
        pl.col("event_epoch").cum_min().over(["customer_id", "timezone"]).cast(pl.Int64).alias("first_seen_timezone_epoch"),
        pl.col("event_epoch").cum_min().over(["customer_id", "device_fp"]).cast(pl.Int64).alias("first_seen_device_epoch"),
        pl.col("event_epoch").cum_min().over(["customer_id", "pair_event_desc_mcc"]).cast(pl.Int64).alias("first_seen_pair_desc_mcc_epoch"),
        pl.col("event_epoch").cum_min().over("customer_id").cast(pl.Int64).alias("customer_first_epoch"),
        pl.when(pl.col("is_labeled_fb") == 1).then(pl.col("event_epoch")).otherwise(pl.lit(0)).cast(pl.Int64).cum_max().over("customer_id").alias("any_lbl_cummax_epoch"),
        pl.when(pl.col("is_red_lbl") == 1).then(pl.col("event_epoch")).otherwise(pl.lit(0)).cast(pl.Int64).cum_max().over(["customer_id", "event_desc"]).alias("desc_red_cummax_epoch"),
        pl.when(pl.col("is_red_lbl") == 1).then(pl.col("event_epoch")).otherwise(pl.lit(0)).cast(pl.Int64).cum_max().over(["customer_id", "mcc_code_i"]).alias("mcc_red_cummax_epoch"),
        pl.when(pl.col("events_before_today") == 0).then(pl.lit(1)).otherwise(pl.lit(0)).cast(pl.Int8).alias("is_new_active_day"),
    ])

    df = df.with_columns([
        pl.col("is_new_active_day").cum_sum().over("customer_id").cast(pl.Int32).alias("cust_active_day_cum"),
        pl.col("any_lbl_cummax_epoch").shift(1).over("customer_id").fill_null(0).cast(pl.Int64).alias("prev_any_lbl_epoch"),
        pl.col("desc_red_cummax_epoch").shift(1).over(["customer_id", "event_desc"]).fill_null(0).cast(pl.Int64).alias("prev_red_same_desc_epoch"),
        pl.col("mcc_red_cummax_epoch").shift(1).over(["customer_id", "mcc_code_i"]).fill_null(0).cast(pl.Int64).alias("prev_red_same_mcc_epoch"),
        pl.when(pl.col("prev_device_fp").is_null() | (pl.col("device_fp") != pl.col("prev_device_fp"))).then(pl.lit(1)).otherwise(pl.lit(0)).cum_sum().over("customer_id").cast(pl.Int32).alias("device_streak_group"),
        pl.when(pl.col("prev_timezone").is_null() | (pl.col("timezone") != pl.col("prev_timezone"))).then(pl.lit(1)).otherwise(pl.lit(0)).cum_sum().over("customer_id").cast(pl.Int32).alias("timezone_streak_group"),
        pl.when(pl.col("prev_os").is_null() | (pl.col("operating_system_type") != pl.col("prev_os"))).then(pl.lit(1)).otherwise(pl.lit(0)).cum_sum().over("customer_id").cast(pl.Int32).alias("os_streak_group"),
        pl.when(pl.col("prev_desc").is_null() | (pl.col("event_desc") != pl.col("prev_desc"))).then(pl.lit(1)).otherwise(pl.lit(0)).cum_sum().over("customer_id").cast(pl.Int32).alias("desc_streak_group"),
        pl.when(pl.col("prev_mcc").is_null() | (pl.col("mcc_code_i") != pl.col("prev_mcc"))).then(pl.lit(1)).otherwise(pl.lit(0)).cum_sum().over("customer_id").cast(pl.Int32).alias("mcc_streak_group"),
        pl.when(pl.col("prev_subtype").is_null() | (pl.col("channel_indicator_sub_type") != pl.col("prev_subtype"))).then(pl.lit(1)).otherwise(pl.lit(0)).cum_sum().over("customer_id").cast(pl.Int32).alias("subtype_streak_group"),
    ])

    df = df.with_columns([
        (pl.col("event_id").cum_count().over(["customer_id", "device_streak_group"]) - 1).cast(pl.Int32).alias("device_streak_len"),
        (pl.col("event_id").cum_count().over(["customer_id", "timezone_streak_group"]) - 1).cast(pl.Int32).alias("timezone_streak_len"),
        (pl.col("event_id").cum_count().over(["customer_id", "os_streak_group"]) - 1).cast(pl.Int32).alias("os_streak_len"),
        (pl.col("event_id").cum_count().over(["customer_id", "desc_streak_group"]) - 1).cast(pl.Int32).alias("same_desc_streak_len"),
        (pl.col("event_id").cum_count().over(["customer_id", "mcc_streak_group"]) - 1).cast(pl.Int32).alias("same_mcc_streak_len"),
        (pl.col("event_id").cum_count().over(["customer_id", "subtype_streak_group"]) - 1).cast(pl.Int32).alias("same_subtype_streak_len"),
        (pl.col("cnt_prev_same_session") + 1).cast(pl.Int32).alias("session_event_rank"),
        (pl.col("battery_pct") < 0).cast(pl.Int8).alias("battery_missing_now"),
        (((pl.col("screen_w") < 0) | (pl.col("screen_h") < 0))).cast(pl.Int8).alias("screen_missing_now"),
        (pl.col("os_ver_major") < 0).cast(pl.Int8).alias("os_version_missing_now"),
        (
            (pl.col("battery_pct") < 0).cast(pl.Int8)
            + ((pl.col("screen_w") < 0) | (pl.col("screen_h") < 0)).cast(pl.Int8)
            + (pl.col("os_ver_major") < 0).cast(pl.Int8)
            + (pl.col("session_id") < 0).cast(pl.Int8)
            + (pl.col("developer_tools_i") < 0).cast(pl.Int8)
            + (pl.col("compromised_i") < 0).cast(pl.Int8)
        ).cast(pl.Int8).alias("device_fields_missing_cnt"),
        ((pl.col("event_day_number") - pl.lit(TEST_PERIOD_START_DAY_NUMBER)) // 7).cast(pl.Int16).alias("week_index_from_2025_06_01"),
    ])

    df = df.with_columns([
        pl.col("device_fields_missing_cnt").shift(1).over("customer_id").alias("prev_device_fields_missing_cnt"),
        pl.when(pl.col("cust_prev_cnt_last_5") > 0)
        .then(pl.col("event_epoch") - pl.col("prev_5_epoch").fill_null(pl.col("event_epoch")))
        .otherwise(-1)
        .cast(pl.Int32)
        .alias("span_last_5_sec"),
        pl.when(pl.col("cust_prev_cnt_last_20") > 0)
        .then(pl.col("event_epoch") - pl.col("prev_20_epoch").fill_null(pl.col("event_epoch")))
        .otherwise(-1)
        .cast(pl.Int32)
        .alias("span_last_20_sec"),
        pl.when(pl.col("prev_any_lbl_epoch") > 0).then(pl.col("event_epoch") - pl.col("prev_any_lbl_epoch")).otherwise(-1).cast(pl.Int32).alias("time_since_last_any_labeled"),
        pl.when(pl.col("prev_any_lbl_epoch") > 0).then(((pl.col("event_epoch") - pl.col("prev_any_lbl_epoch")) / pl.lit(SECONDS_PER_DAY)).floor()).otherwise(-1).cast(pl.Int32).alias("days_since_customer_last_labeled"),
        (((pl.col("event_epoch") - pl.col("customer_first_epoch")) / pl.lit(SECONDS_PER_DAY)).floor()).cast(pl.Int32).alias("days_since_customer_first_event"),
        (((pl.col("event_epoch") - pl.col("customer_first_epoch")) / pl.lit(SECONDS_PER_DAY)).floor()).cast(pl.Int32).alias("customer_activity_age_days"),
        (((pl.col("event_epoch") - pl.col("first_seen_desc_epoch")) / pl.lit(SECONDS_PER_DAY)).floor()).cast(pl.Int32).alias("days_since_first_seen_desc"),
        (((pl.col("event_epoch") - pl.col("first_seen_mcc_epoch")) / pl.lit(SECONDS_PER_DAY)).floor()).cast(pl.Int32).alias("days_since_first_seen_mcc"),
        (((pl.col("event_epoch") - pl.col("first_seen_subtype_epoch")) / pl.lit(SECONDS_PER_DAY)).floor()).cast(pl.Int32).alias("days_since_first_seen_subtype"),
        (((pl.col("event_epoch") - pl.col("first_seen_timezone_epoch")) / pl.lit(SECONDS_PER_DAY)).floor()).cast(pl.Int32).alias("days_since_first_seen_timezone"),
        (((pl.col("event_epoch") - pl.col("first_seen_device_epoch")) / pl.lit(SECONDS_PER_DAY)).floor()).cast(pl.Int32).alias("days_since_first_seen_device"),
        (((pl.col("event_epoch") - pl.col("first_seen_pair_desc_mcc_epoch")) / pl.lit(SECONDS_PER_DAY)).floor()).cast(pl.Int32).alias("days_since_first_seen_pair_desc_mcc"),
        pl.when(pl.col("cust_active_day_cum") > 0).then(pl.col("cust_prev_events") / pl.col("cust_active_day_cum")).otherwise(0.0).cast(pl.Float32).alias("events_per_active_day"),
        pl.when(pl.col("prev_same_pair_desc_mcc_epoch").is_not_null()).then(pl.col("event_epoch") - pl.col("prev_same_pair_desc_mcc_epoch")).otherwise(-1).cast(pl.Int32).alias("sec_since_prev_same_pair_desc_mcc"),
        ((pl.col("cnt_prev_same_pair_desc_mcc") + 0.0) / (pl.col("cust_prev_events") + 1.0)).cast(pl.Float32).alias("share_prev_same_pair_desc_mcc"),
        (pl.col("cnt_prev_same_pair_desc_mcc") == 0).cast(pl.Int8).alias("is_new_pair_desc_mcc_for_user"),
        (pl.col("cnt_prev_same_pair_timezone_os") == 0).cast(pl.Int8).alias("is_new_pair_timezone_os_for_user"),
        pl.lit(0.0).cast(pl.Float32).alias("share_same_device_last_20"),
        pl.lit(0.0).cast(pl.Float32).alias("share_same_timezone_last_20"),
        pl.lit(0.0).cast(pl.Float32).alias("share_same_desc_last_20"),
        pl.lit(0.0).cast(pl.Float32).alias("share_same_mcc_last_20"),
        ((pl.col("cust_prev_amt_mean_last_5").abs() + 1.0) / (pl.col("cust_prev_amt_mean_last_100").abs() + 1.0)).cast(pl.Float32).alias("amt_mean_last_5_to_last_100"),
        ((pl.col("cust_prev_amt_std_last_5") + 1.0) / (pl.col("cust_prev_amt_std_last_100") + 1.0)).cast(pl.Float32).alias("amt_std_last_5_to_last_100"),
        ((pl.col("cust_prev_neg_share_last_5") + 0.01) / (pl.col("cust_prev_neg_share_last_100") + 0.01)).cast(pl.Float32).alias("neg_share_last_5_to_last_100"),
        ((pl.col("cust_prev_night_share_last_5") + 0.01) / (pl.col("cust_prev_night_share_last_100") + 0.01)).cast(pl.Float32).alias("night_share_last_5_to_last_100"),
        ((pl.col("cust_prev_weekend_share_last_5") + 0.01) / (pl.col("cust_prev_weekend_share_last_100") + 0.01)).cast(pl.Float32).alias("weekend_share_last_5_to_last_100"),
        ((pl.col("cust_prev_red_lbl_rate_last_5") + 0.01) / (pl.col("cust_prev_red_lbl_rate_last_100") + 0.01)).cast(pl.Float32).alias("red_rate_last_5_to_last_100"),
        pl.lit(0.0).cast(pl.Float32).alias("sec_since_prev_to_user_median_gap"),
        pl.lit(0.0).cast(pl.Float32).alias("sec_since_prev_to_same_desc_gap"),
        (_window_sum_expr("cust_red_lbl_cum", 30, pl.Int32)).alias("red_lbl_cnt_30_events"),
        ((pl.col("cust_prev_events") >= 20) & (pl.col("cnt_prev_same_hour_user") == 0)).cast(pl.Int8).alias("is_unusual_hour_for_user"),
        ((pl.col("cust_prev_events") >= 20) & (pl.col("cnt_prev_same_weekday_user") == 0)).cast(pl.Int8).alias("is_unusual_weekday_for_user"),
        pl.when((pl.col("prev_red_same_desc_epoch") > 0) & ((pl.col("event_epoch") - pl.col("prev_red_same_desc_epoch")) <= 7 * SECONDS_PER_DAY)).then(pl.lit(1)).otherwise(pl.lit(0)).cast(pl.Int8).alias("same_desc_red_recent_flag"),
        pl.when((pl.col("prev_red_same_mcc_epoch") > 0) & ((pl.col("event_epoch") - pl.col("prev_red_same_mcc_epoch")) <= 7 * SECONDS_PER_DAY)).then(pl.lit(1)).otherwise(pl.lit(0)).cast(pl.Int8).alias("same_mcc_red_recent_flag"),
    ])

    df = df.with_columns([
        pl.when((pl.col("span_last_20_sec") > 0) & (pl.col("days_since_customer_first_event") >= 0))
        .then((pl.col("cust_prev_cnt_last_20") / (pl.col("span_last_20_sec") + 1.0)) / ((pl.col("cust_prev_events") + 1.0) / ((pl.col("days_since_customer_first_event") + 1.0) * pl.lit(SECONDS_PER_DAY))))
        .otherwise(0.0)
        .cast(pl.Float32)
        .alias("recent_activity_to_lifetime_activity"),
        pl.when((pl.col("span_last_5_sec") > 0) & (pl.col("span_last_20_sec") > 0))
        .then((pl.col("cust_prev_cnt_last_5") / (pl.col("span_last_5_sec") + 1.0)) / (pl.col("cust_prev_cnt_last_20") / (pl.col("span_last_20_sec") + 1.0) + 1e-6))
        .otherwise(0.0)
        .cast(pl.Float32)
        .alias("cnt_last_5_to_last_20"),
    ])

    # RAM-safe history features: keep the most useful short-window logic,
    # but avoid 100-step shift grids and Python map_elements entropy, which blow up memory on full shards.
    prev_epoch_hist_20 = [pl.col("event_epoch").shift(i).over("customer_id") for i in range(1, 21)]
    prev_desc_hist_20 = [pl.col("event_desc").shift(i).over("customer_id") for i in range(1, 21)]
    prev_mcc_hist_20 = [pl.col("mcc_code_i").shift(i).over("customer_id") for i in range(1, 21)]
    prev_subtype_hist_20 = [pl.col("channel_indicator_sub_type").shift(i).over("customer_id") for i in range(1, 21)]
    prev_timezone_hist_20 = [pl.col("timezone").shift(i).over("customer_id") for i in range(1, 21)]
    prev_device_hist_20 = [pl.col("device_fp").shift(i).over("customer_id") for i in range(1, 21)]
    prev_abs_amt_hist_20 = [pl.col("amt").abs().shift(i).over("customer_id") for i in range(1, 21)]
    prev_red_flag_hist_20 = [pl.col("is_red_lbl").shift(i).over("customer_id") for i in range(1, 21)]
    prev_yellow_flag_hist_20 = [pl.col("is_yellow_lbl").shift(i).over("customer_id") for i in range(1, 21)]

    df = df.with_columns([
        pl.concat_list(prev_desc_hist_20).alias("__desc_hist_last_20"),
        pl.concat_list(prev_mcc_hist_20).alias("__mcc_hist_last_20"),
        pl.concat_list(prev_subtype_hist_20).alias("__subtype_hist_last_20"),
        pl.concat_list(prev_timezone_hist_20).alias("__timezone_hist_last_20"),
        pl.concat_list(prev_device_hist_20).alias("__device_hist_last_20"),
        pl.concat_list([
            pl.when(pe.is_not_null() & ((pl.col("event_epoch") - pe) <= 1_800)).then(pd).otherwise(None)
            for pe, pd in zip(prev_epoch_hist_20, prev_desc_hist_20)
        ]).alias("__burst_desc_30m_list"),
    ])

    df = df.with_columns([
        pl.col("__desc_hist_last_20").list.drop_nulls().list.unique().list.len().cast(pl.Int16).alias("unique_desc_last_20"),
        pl.col("__mcc_hist_last_20").list.drop_nulls().list.unique().list.len().cast(pl.Int16).alias("unique_mcc_last_20"),
        pl.col("__device_hist_last_20").list.drop_nulls().list.unique().list.len().cast(pl.Int16).alias("unique_device_last_20"),
        pl.col("__subtype_hist_last_20").list.drop_nulls().list.unique().list.len().cast(pl.Int16).alias("__unique_subtype_last_20"),
        pl.col("__timezone_hist_last_20").list.drop_nulls().list.unique().list.len().cast(pl.Int16).alias("__unique_timezone_last_20"),
        pl.col("__burst_desc_30m_list").list.drop_nulls().list.unique().list.len().cast(pl.Int16).alias("burst_unique_desc_30m"),
        pl.when(pl.col("cust_prev_cnt_last_20") > 0)
        .then(
            pl.sum_horizontal([
                pl.when(pd.is_not_null() & (pd == pl.col("device_fp"))).then(pl.lit(1)).otherwise(pl.lit(0))
                for pd in prev_device_hist_20
            ]) / pl.col("cust_prev_cnt_last_20")
        )
        .otherwise(0.0)
        .cast(pl.Float32)
        .alias("share_same_device_last_20"),
        pl.when(pl.col("cust_prev_cnt_last_20") > 0)
        .then(
            pl.sum_horizontal([
                pl.when(pt.is_not_null() & (pt == pl.col("timezone"))).then(pl.lit(1)).otherwise(pl.lit(0))
                for pt in prev_timezone_hist_20
            ]) / pl.col("cust_prev_cnt_last_20")
        )
        .otherwise(0.0)
        .cast(pl.Float32)
        .alias("share_same_timezone_last_20"),
        pl.when(pl.col("cust_prev_cnt_last_20") > 0)
        .then(
            pl.sum_horizontal([
                pl.when(pd.is_not_null() & (pd == pl.col("event_desc"))).then(pl.lit(1)).otherwise(pl.lit(0))
                for pd in prev_desc_hist_20
            ]) / pl.col("cust_prev_cnt_last_20")
        )
        .otherwise(0.0)
        .cast(pl.Float32)
        .alias("share_same_desc_last_20"),
        pl.when(pl.col("cust_prev_cnt_last_20") > 0)
        .then(
            pl.sum_horizontal([
                pl.when(pm.is_not_null() & (pm == pl.col("mcc_code_i"))).then(pl.lit(1)).otherwise(pl.lit(0))
                for pm in prev_mcc_hist_20
            ]) / pl.col("cust_prev_cnt_last_20")
        )
        .otherwise(0.0)
        .cast(pl.Float32)
        .alias("share_same_mcc_last_20"),
        pl.sum_horizontal([
            pl.when(pe.is_not_null() & ((pl.col("event_epoch") - pe) <= 30)).then(pl.lit(1)).otherwise(pl.lit(0))
            for pe in prev_epoch_hist_20
        ]).cast(pl.Int16).alias("burst_events_30s"),
        pl.sum_horizontal([
            pl.when(pe.is_not_null() & ((pl.col("event_epoch") - pe) <= 120)).then(pl.lit(1)).otherwise(pl.lit(0))
            for pe in prev_epoch_hist_20
        ]).cast(pl.Int16).alias("burst_events_2m"),
        pl.sum_horizontal([
            pl.when(pe.is_not_null() & ((pl.col("event_epoch") - pe) <= 600)).then(pl.lit(1)).otherwise(pl.lit(0))
            for pe in prev_epoch_hist_20
        ]).cast(pl.Int16).alias("burst_events_10m"),
        pl.sum_horizontal([
            pl.when(pe.is_not_null() & ((pl.col("event_epoch") - pe) <= 3600)).then(pl.lit(1)).otherwise(pl.lit(0))
            for pe in prev_epoch_hist_20
        ]).cast(pl.Int16).alias("burst_events_1h"),
        pl.sum_horizontal([
            pl.when(pe.is_not_null() & ((pl.col("event_epoch") - pe) <= 300)).then(pl.lit(1)).otherwise(pl.lit(0))
            for pe in prev_epoch_hist_20
        ]).cast(pl.Int16).alias("burst_events_5m"),
        pl.sum_horizontal([
            pl.when(pe.is_not_null() & ((pl.col("event_epoch") - pe) <= 1_800)).then(pl.lit(1)).otherwise(pl.lit(0))
            for pe in prev_epoch_hist_20
        ]).cast(pl.Int16).alias("burst_events_30m"),
        pl.sum_horizontal([
            pl.when(pe.is_not_null() & ((pl.col("event_epoch") - pe) <= 7_200)).then(pl.lit(1)).otherwise(pl.lit(0))
            for pe in prev_epoch_hist_20
        ]).cast(pl.Int16).alias("burst_events_2h"),
        pl.sum_horizontal([
            pl.when(pe.is_not_null() & ((pl.col("event_epoch") - pe) <= 7 * SECONDS_PER_DAY)).then(pr.fill_null(0)).otherwise(pl.lit(0))
            for pe, pr in zip(prev_epoch_hist_20, prev_red_flag_hist_20)
        ]).cast(pl.Int16).alias("red_lbl_cnt_7d"),
        pl.sum_horizontal([
            pl.when(pe.is_not_null() & ((pl.col("event_epoch") - pe) <= 7 * SECONDS_PER_DAY)).then(py.fill_null(0)).otherwise(pl.lit(0))
            for pe, py in zip(prev_epoch_hist_20, prev_yellow_flag_hist_20)
        ]).cast(pl.Int16).alias("yellow_lbl_cnt_7d"),
        (pl.sum_horizontal([
            pl.when(pa.is_not_null() & (pa > pl.col("amt").abs())).then(pl.lit(1)).otherwise(pl.lit(0))
            for pa in prev_abs_amt_hist_20
        ]) + pl.lit(1)).cast(pl.Int16).alias("amt_abs_rank_last_20"),
        (pl.sum_horizontal([
            pl.when(pa.is_not_null() & (pa > pl.col("amt").abs())).then(pl.lit(1)).otherwise(pl.lit(0))
            for pa in prev_abs_amt_hist_20
        ]) == 0).cast(pl.Int8).alias("amt_is_top1_last_20"),
        (1.0 / (1.0 + (-((pl.col("amt").abs() - pl.col("cust_prev_amt_mean_last_100").abs()) / (pl.col("cust_prev_amt_std_last_100") + 1.0))).exp()))
        .cast(pl.Float32)
        .alias("amt_percentile_last_100"),
        ((pl.col("device_fields_missing_cnt") != pl.col("prev_device_fields_missing_cnt").fill_null(pl.col("device_fields_missing_cnt"))).cast(pl.Int8)).alias("device_missing_changed_from_prev"),
        (((pl.col("session_id") < 0).cast(pl.Int8)) != ((pl.col("prev_session").fill_null(-1) < 0).cast(pl.Int8))).cast(pl.Int8).alias("session_missing_changed_from_prev"),
    ])

    df = df.with_columns([
        pl.when(pl.col("burst_events_1h") > 0)
        .then((pl.col("burst_events_30s") / 30.0) / (pl.col("burst_events_1h") / 3600.0 + 1e-6))
        .otherwise(0.0)
        .cast(pl.Float32)
        .alias("burst_velocity_30s_to_1h"),
        pl.when(pl.col("burst_events_1h") > 0)
        .then((pl.col("burst_events_2m") / 120.0) / (pl.col("burst_events_1h") / 3600.0 + 1e-6))
        .otherwise(0.0)
        .cast(pl.Float32)
        .alias("burst_velocity_2m_to_1h"),
    ])

    df = df.with_columns([
        pl.when(pl.col("cust_prev_cnt_last_20") > 0).then(pl.col("unique_desc_last_20") / pl.col("cust_prev_cnt_last_20")).otherwise(0.0).cast(pl.Float32).alias("user_desc_entropy_last_20"),
        pl.when(pl.col("cust_prev_cnt_last_20") > 0).then(pl.col("unique_mcc_last_20") / pl.col("cust_prev_cnt_last_20")).otherwise(0.0).cast(pl.Float32).alias("user_mcc_entropy_last_20"),
        pl.when(pl.col("cust_prev_cnt_last_20") > 0).then(pl.col("__unique_subtype_last_20") / pl.col("cust_prev_cnt_last_20")).otherwise(0.0).cast(pl.Float32).alias("user_subtype_entropy_last_20"),
        pl.when(pl.col("cust_prev_cnt_last_20") > 0).then(pl.col("__unique_timezone_last_20") / pl.col("cust_prev_cnt_last_20")).otherwise(0.0).cast(pl.Float32).alias("user_timezone_entropy_last_20"),
        pl.when(pl.col("cust_prev_cnt_last_20") > 0).then(pl.col("unique_device_last_20") / pl.col("cust_prev_cnt_last_20")).otherwise(0.0).cast(pl.Float32).alias("user_device_entropy_last_20"),
    ])

    df = df.drop([
        "__desc_hist_last_20", "__mcc_hist_last_20", "__subtype_hist_last_20", "__timezone_hist_last_20", "__device_hist_last_20",
        "__burst_desc_30m_list", "__unique_subtype_last_20", "__unique_timezone_last_20",
    ])

    df = df.with_columns([
        (pl.struct([pl.col("prev_desc").fill_null(-1), pl.col("event_desc")]).hash(seed=101) % hash_mod).cast(pl.Int64).alias("transition_desc_prev_to_curr"),
        (pl.struct([pl.col("prev_mcc").fill_null(-1), pl.col("mcc_code_i")]).hash(seed=103) % hash_mod).cast(pl.Int64).alias("transition_mcc_prev_to_curr"),
        (pl.struct([pl.col("prev_subtype").fill_null(-1), pl.col("channel_indicator_sub_type")]).hash(seed=107) % hash_mod).cast(pl.Int64).alias("transition_subtype_prev_to_curr"),
        (pl.struct([pl.col("prev_device_fp").fill_null(-1), pl.col("device_fp")]).hash(seed=109) % hash_mod).cast(pl.Int64).alias("transition_device_prev_to_curr"),
        (pl.struct([pl.col("prev_pair_event_type_subtype").fill_null(-1), pl.col("pair_event_type_subtype")]).hash(seed=113) % hash_mod).cast(pl.Int64).alias("transition_type_subtype_prev_to_curr"),
        ((pl.col("changed_timezone_from_prev") == 1) & (pl.col("changed_device_from_prev") == 0)).cast(pl.Int8).alias("timezone_changed_but_device_same"),
        ((pl.col("changed_device_from_prev") == 1) & (pl.col("changed_session_from_prev") == 0) & (pl.col("session_id") >= 0)).cast(pl.Int8).alias("device_changed_but_session_same"),
        ((pl.col("changed_os_from_prev") == 1) & (pl.col("changed_device_from_prev") == 0)).cast(pl.Int8).alias("os_changed_but_device_fp_same"),
        ((((pl.col("screen_w") != pl.col("prev_screen_w").fill_null(pl.col("screen_w"))) | (pl.col("screen_h") != pl.col("prev_screen_h").fill_null(pl.col("screen_h")))) & (pl.col("changed_os_from_prev") == 0)).cast(pl.Int8)).alias("screen_changed_but_os_same"),
        ((pl.col("changed_desc_from_prev") == 0) & (pl.col("amt_zscore_user").abs() >= 3.0)).cast(pl.Int8).alias("same_desc_but_amt_zscore_high"),
        ((pl.col("changed_device_from_prev") == 0) & (pl.col("is_new_timezone_for_user") == 1)).cast(pl.Int8).alias("same_device_but_timezone_new"),
    ])

    df = df.with_columns([
        pl.when(pl.col("is_train_sample")).then((pl.col("train_target_raw") == 1).cast(pl.Int8)).otherwise(pl.lit(None)).alias("target_bin")
    ])

    select_cols = ["event_id", "period", "event_ts", "is_train_sample", "is_test", "is_pretest", "train_target_raw", "target_bin"] + FINAL_FEATURE_COLS
    existing_select_cols = [c for c in select_cols if c in df.columns]
    row_filter = pl.col("is_train_sample") if mode == "val_honest" else (pl.col("is_train_sample") | pl.col("is_test") | pl.col("is_pretest"))
    out_df = df.filter(row_filter).select(existing_select_cols)

    out_df.write_parquet(out_path, compression="zstd")

    n_train = int(out_df.filter(pl.col("is_train_sample")).height)
    n_test = int(out_df.filter(pl.col("is_test")).height)
    n_pretest = int(out_df.filter(pl.col("is_pretest")).height)
    logger.info("[part %s][%s] done: rows=%s, train_sample=%s, pretest=%s, test=%s",
                part_id, mode, f"{out_df.height:,}", f"{n_train:,}", f"{n_pretest:,}", f"{n_test:,}")

    del df, out_df, labels_df
    gc.collect()
    return out_path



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
    out_dir = cfg.cache_dir / f"{out_path.stem}__buckets"
    success_path = out_dir / "_SUCCESS"

    if out_dir.exists() and success_path.exists() and (not force):
        logger.info("[part %s][%s] use bucket-cache -> %s", part_id, mode, out_dir.name)
        return out_dir

    if force:
        if out_dir.exists():
            shutil.rmtree(out_dir, ignore_errors=True)
        if out_path.exists():
            out_path.unlink()

    out_dir.mkdir(parents=True, exist_ok=True)
    logger.info("[part %s][%s] building features in %s customer buckets...", part_id, mode, cfg.feature_customer_buckets)

    labels_df = labels_lf.collect() if isinstance(labels_lf, pl.LazyFrame) else labels_lf

    custs_df = (
        pl.scan_parquet(cfg.data_dir / f"pretrain_part_{part_id}.parquet")
        .select(pl.col("customer_id"))
        .unique()
        .collect()
    )
    custs_df = custs_df.with_columns(
        (pl.col("customer_id").hash(seed=cfg.random_seed) % pl.lit(cfg.feature_customer_buckets))
        .cast(pl.Int32)
        .alias("__bucket")
    )

    def _load_bucket_source(path: Path, bucket_customers: pl.DataFrame) -> pl.DataFrame:
        if bucket_customers.height == 0:
            return pl.DataFrame(schema={c: pl.Null for c in BASE_COLS})
        lf = (
            pl.scan_parquet(path)
            .select(BASE_COLS)
            .join(bucket_customers.lazy(), on="customer_id", how="inner")
        )
        return lf.collect()

    bucket_counts = custs_df.group_by("__bucket").len().sort("__bucket")
    for row in bucket_counts.iter_rows(named=True):
        bucket_id = int(row["__bucket"])
        bucket_customers = custs_df.filter(pl.col("__bucket") == bucket_id).select("customer_id")
        if bucket_customers.height == 0:
            continue

        logger.info("[part %s][%s] bucket %02d/%02d customers=%s", part_id, mode, bucket_id + 1, cfg.feature_customer_buckets, f"{bucket_customers.height:,}")

        pretrain_df = _load_bucket_source(cfg.data_dir / f"pretrain_part_{part_id}.parquet", bucket_customers)
        train_df = _load_bucket_source(cfg.data_dir / f"train_part_{part_id}.parquet", bucket_customers)

        concat_parts = [
            pretrain_df.with_columns(pl.lit("pretrain").alias("period")),
            train_df.with_columns(pl.lit("train").alias("period")),
        ]

        pretest_df = None
        test_df = None
        if mode == "full":
            pretest_df = _load_bucket_source(cfg.data_dir / "pretest.parquet", bucket_customers)
            test_df = _load_bucket_source(cfg.data_dir / "test.parquet", bucket_customers)
            concat_parts.extend([
                pretest_df.with_columns(pl.lit("pretest").alias("period")),
                test_df.with_columns(pl.lit("test").alias("period")),
            ])

        bucket_df = pl.concat(concat_parts, how="vertical_relaxed")
        bucket_out_path = out_dir / f"bucket_{bucket_id:03d}.parquet"
        _compute_and_write_features_for_concat_df(
            cfg=cfg,
            logger=logger,
            labels_lf=labels_df,
            df=bucket_df,
            part_id=part_id,
            mode=mode,
            out_path=bucket_out_path,
            val_cutoff=val_cutoff,
        )

        del bucket_customers, pretrain_df, train_df, pretest_df, test_df, concat_parts, bucket_df
        gc.collect()

    success_path.write_text("ok\n")
    logger.info("[part %s][%s] bucketed feature cache ready -> %s", part_id, mode, out_dir)
    del custs_df, labels_df
    gc.collect()
    return out_dir


def _train_scan_with_expr(
    cfg: RunConfig,
    expr: pl.Expr,
    key_name: str,
    cutoff_ts: Optional[pd.Timestamp] = None,
) -> pl.LazyFrame:
    parts = []
    for i in cfg.parts:
        lf = pl.scan_parquet(cfg.data_dir / f"train_part_{i}.parquet")
        if cutoff_ts is not None:
            lf = (
                lf.with_columns(
                    pl.col("event_dttm").str.strptime(pl.Datetime, format="%Y-%m-%d %H:%M:%S", strict=False).alias("event_ts")
                )
                .filter(pl.col("event_ts") < pl.lit(cutoff_ts.to_pydatetime()).cast(pl.Datetime))
            )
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



def _collect_compat(lf: pl.LazyFrame) -> pl.DataFrame:
    last_err: Optional[Exception] = None
    for kwargs in ({"engine": "streaming"}, {"streaming": True}, {}):
        try:
            return lf.collect(**kwargs)
        except TypeError:
            continue
        except Exception as e:  # pragma: no cover - fallback logic
            last_err = e
            continue
    if last_err is not None:
        raise last_err
    return lf.collect()


def _iter_bucket_files(bucket_dirs: Sequence[Path]) -> List[Path]:
    files: List[Path] = []
    for d in bucket_dirs:
        if d.is_dir():
            files.extend(sorted([p for p in d.glob("bucket_*.parquet") if p.is_file()]))
        elif d.is_file():
            files.append(d)
    return files


def _global_stat_cache_name(name: str, mode: str, val_cutoff: Optional[pd.Timestamp]) -> str:
    if mode == "full":
        return f"globalstat_v1_full_{name}.parquet"
    if mode == "val_honest":
        assert val_cutoff is not None
        return f"globalstat_v1_valhonest_{_timestamp_slug(val_cutoff)}_{name}.parquet"
    raise ValueError(f"Unknown mode for global stats: {mode}")


def _prepare_raw_feature_bucket_dirs(
    cfg: RunConfig,
    logger: logging.Logger,
    labels_lf: pl.LazyFrame,
    mode: str,
    val_cutoff: Optional[pd.Timestamp] = None,
) -> List[Path]:
    bucket_dirs: List[Path] = []
    for part_id in cfg.parts:
        bucket_dirs.append(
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
    return bucket_dirs


def _build_global_stat_caches(
    cfg: RunConfig,
    logger: logging.Logger,
    raw_bucket_dirs: Sequence[Path],
    mode: str,
    val_cutoff: Optional[pd.Timestamp] = None,
) -> Dict[str, Path]:
    stat_names = [
        "desc_freq",
        "device_freq",
        "mcc_freq",
        "timezone_freq",
        "pair_desc_mcc_freq",
        "pair_timezone_os_freq",
        "pair_mcc_pos_freq",
        "hour_freq",
        "weekday_freq",
        "desc_amt_stats",
        "mcc_amt_stats",
        "user_gap_stats",
        "same_desc_gap_stats",
        "same_mcc_gap_stats",
        "user_desc_amt_stats",
        "user_mcc_amt_stats",
        "cust_desc_rank",
    ]
    paths = {name: cfg.cache_dir / _global_stat_cache_name(name, mode, val_cutoff) for name in stat_names}
    if all(p.exists() for p in paths.values()) and (not cfg.force_rebuild_priors) and (not cfg.force_rebuild_features):
        return paths

    bucket_files = _iter_bucket_files(raw_bucket_dirs)
    if not bucket_files:
        raise RuntimeError(f"No raw feature bucket files found for mode={mode}")

    all_lf = pl.concat([pl.scan_parquet(p) for p in bucket_files], how="vertical_relaxed")

    if mode == "val_honest" and val_cutoff is not None:
        cutoff_expr = pl.lit(val_cutoff.to_pydatetime()).cast(pl.Datetime)
        global_ref_lf = all_lf.filter(pl.col("event_ts") < cutoff_expr)
        stats_ref_lf = global_ref_lf
    elif mode == "full":
        global_ref_lf = all_lf.filter(pl.col("is_train_sample") | pl.col("is_pretest"))
        stats_ref_lf = all_lf
    else:
        global_ref_lf = all_lf.filter(pl.col("is_train_sample"))
        stats_ref_lf = all_lf

    total_ref = int(_collect_compat(global_ref_lf.select(pl.len().alias("n"))).item(0, 0))
    if total_ref <= 0:
        global_ref_lf = all_lf
        stats_ref_lf = all_lf
        total_ref = int(_collect_compat(all_lf.select(pl.len().alias("n"))).item(0, 0))

    logger.info("[%s] building global stats from %s raw bucket files...", mode, len(bucket_files))

    desc_freq = _collect_compat(
        global_ref_lf.group_by("event_desc").len()
        .with_columns((pl.col("len") / pl.lit(float(max(total_ref, 1)))).cast(pl.Float32).alias("global_freq_event_desc"))
        .select(["event_desc", "global_freq_event_desc"])
    )
    desc_freq.write_parquet(paths["desc_freq"], compression="zstd")

    device_freq = _collect_compat(
        global_ref_lf.group_by("device_fp").len()
        .with_columns((pl.col("len") / pl.lit(float(max(total_ref, 1)))).cast(pl.Float32).alias("global_freq_device_fp"))
        .select(["device_fp", "global_freq_device_fp"])
    )
    device_freq.write_parquet(paths["device_freq"], compression="zstd")

    mcc_freq = _collect_compat(
        global_ref_lf.group_by("mcc_code_i").len()
        .with_columns((pl.col("len") / pl.lit(float(max(total_ref, 1)))).cast(pl.Float32).alias("global_freq_mcc"))
        .select(["mcc_code_i", "global_freq_mcc"])
    )
    mcc_freq.write_parquet(paths["mcc_freq"], compression="zstd")

    timezone_freq = _collect_compat(
        global_ref_lf.group_by("timezone").len()
        .with_columns((pl.col("len") / pl.lit(float(max(total_ref, 1)))).cast(pl.Float32).alias("global_freq_timezone"))
        .select(["timezone", "global_freq_timezone"])
    )
    timezone_freq.write_parquet(paths["timezone_freq"], compression="zstd")

    pair_desc_mcc_freq = _collect_compat(
        global_ref_lf.group_by("pair_event_desc_mcc").len()
        .with_columns((pl.col("len") / pl.lit(float(max(total_ref, 1)))).cast(pl.Float32).alias("global_freq_pair_desc_mcc"))
        .select(["pair_event_desc_mcc", "global_freq_pair_desc_mcc"])
    )
    pair_desc_mcc_freq.write_parquet(paths["pair_desc_mcc_freq"], compression="zstd")

    pair_timezone_os_freq = _collect_compat(
        global_ref_lf.group_by("pair_timezone_os").len()
        .with_columns((pl.col("len") / pl.lit(float(max(total_ref, 1)))).cast(pl.Float32).alias("global_freq_pair_timezone_os"))
        .select(["pair_timezone_os", "global_freq_pair_timezone_os"])
    )
    pair_timezone_os_freq.write_parquet(paths["pair_timezone_os_freq"], compression="zstd")

    pair_mcc_pos_freq = _collect_compat(
        global_ref_lf.group_by("pair_mcc_pos").len()
        .with_columns(pl.col("len").log1p().cast(pl.Float32).alias("global_log_cnt_pair_mcc_pos"))
        .select(["pair_mcc_pos", "global_log_cnt_pair_mcc_pos"])
    )
    pair_mcc_pos_freq.write_parquet(paths["pair_mcc_pos_freq"], compression="zstd")

    hour_freq = _collect_compat(
        global_ref_lf.group_by("hour").len()
        .with_columns((pl.col("len") / pl.lit(float(max(total_ref, 1)))).cast(pl.Float32).alias("global_freq_hour"))
        .select(["hour", "global_freq_hour"])
    )
    hour_freq.write_parquet(paths["hour_freq"], compression="zstd")

    weekday_freq = _collect_compat(
        global_ref_lf.group_by("weekday").len()
        .with_columns((pl.col("len") / pl.lit(float(max(total_ref, 1)))).cast(pl.Float32).alias("global_freq_weekday"))
        .select(["weekday", "global_freq_weekday"])
    )
    weekday_freq.write_parquet(paths["weekday_freq"], compression="zstd")

    desc_amt_stats = _collect_compat(
        global_ref_lf.group_by("event_desc").agg([
            pl.mean("amt").cast(pl.Float32).alias("global_amt_mean_desc"),
            pl.std("amt").fill_null(0.0).cast(pl.Float32).alias("global_amt_std_desc"),
        ])
    )
    desc_amt_stats.write_parquet(paths["desc_amt_stats"], compression="zstd")

    mcc_amt_stats = _collect_compat(
        global_ref_lf.group_by("mcc_code_i").agg([
            pl.mean("amt").cast(pl.Float32).alias("global_amt_mean_mcc"),
            pl.std("amt").fill_null(0.0).cast(pl.Float32).alias("global_amt_std_mcc"),
        ])
    )
    mcc_amt_stats.write_parquet(paths["mcc_amt_stats"], compression="zstd")

    user_gap_stats = _collect_compat(
        stats_ref_lf.group_by("customer_id").agg([
            pl.col("sec_since_prev_event")
            .filter(pl.col("sec_since_prev_event") > 0)
            .median()
            .fill_null(0.0)
            .cast(pl.Float32)
            .alias("user_median_prev_gap"),
        ])
    )
    user_gap_stats.write_parquet(paths["user_gap_stats"], compression="zstd")

    same_desc_gap_stats = _collect_compat(
        stats_ref_lf.group_by(["customer_id", "event_desc"]).agg([
            pl.col("sec_since_prev_same_desc")
            .filter(pl.col("sec_since_prev_same_desc") > 0)
            .median()
            .fill_null(0.0)
            .cast(pl.Float32)
            .alias("user_same_desc_median_gap"),
        ])
    )
    same_desc_gap_stats.write_parquet(paths["same_desc_gap_stats"], compression="zstd")

    same_mcc_gap_stats = _collect_compat(
        stats_ref_lf.group_by(["customer_id", "mcc_code_i"]).agg([
            pl.col("sec_since_prev_same_mcc")
            .filter(pl.col("sec_since_prev_same_mcc") > 0)
            .median()
            .fill_null(0.0)
            .cast(pl.Float32)
            .alias("user_same_mcc_median_gap"),
        ])
    )
    same_mcc_gap_stats.write_parquet(paths["same_mcc_gap_stats"], compression="zstd")

    user_desc_amt_stats = _collect_compat(
        stats_ref_lf.group_by(["customer_id", "event_desc"]).agg([
            pl.mean("amt").cast(pl.Float32).alias("user_desc_amt_mean"),
        ])
    )
    user_desc_amt_stats.write_parquet(paths["user_desc_amt_stats"], compression="zstd")

    user_mcc_amt_stats = _collect_compat(
        stats_ref_lf.group_by(["customer_id", "mcc_code_i"]).agg([
            pl.mean("amt").cast(pl.Float32).alias("user_mcc_amt_mean"),
        ])
    )
    user_mcc_amt_stats.write_parquet(paths["user_mcc_amt_stats"], compression="zstd")

    cust_desc_rank = _collect_compat(
        stats_ref_lf.group_by(["customer_id", "event_desc"]).len().rename({"len": "customer_event_desc_total_cnt"})
        .with_columns(
            pl.col("customer_event_desc_total_cnt")
            .rank("dense", descending=False)
            .over("customer_id")
            .cast(pl.Int32)
            .alias("global_freq_customer_event_desc_rank")
        )
        .select(["customer_id", "event_desc", "global_freq_customer_event_desc_rank"])
    )
    cust_desc_rank.write_parquet(paths["cust_desc_rank"], compression="zstd")

    del desc_freq, device_freq, mcc_freq, timezone_freq, pair_desc_mcc_freq, pair_timezone_os_freq, pair_mcc_pos_freq, hour_freq, weekday_freq, desc_amt_stats, mcc_amt_stats, user_gap_stats, same_desc_gap_stats, same_mcc_gap_stats, user_desc_amt_stats, user_mcc_amt_stats, cust_desc_rank
    gc.collect()
    return paths


def _prepare_enriched_feature_bucket_dirs(
    cfg: RunConfig,
    logger: logging.Logger,
    labels_lf: pl.LazyFrame,
    mode: str,
    val_cutoff: Optional[pd.Timestamp] = None,
) -> Tuple[List[Path], List[Path], Dict[str, Path]]:
    raw_dirs = _prepare_raw_feature_bucket_dirs(cfg, logger, labels_lf, mode=mode, val_cutoff=val_cutoff)

    prior_specs: List[Tuple[str, Path]] = []
    prior_fill_values: Dict[str, float] = {}
    if cfg.add_category_priors:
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
            prior_path = cfg.cache_dir / _prior_cache_name(key_name=key_name, mode=mode, val_cutoff=val_cutoff)
            prior_specs.append((key_name, prior_path))
            for col in prior_df.columns:
                if col != key_name:
                    val = float(prior_df[col].mean()) if prior_df.height > 0 else 0.0
                    prior_fill_values[col] = val

    stat_paths = _build_global_stat_caches(cfg, logger, raw_dirs, mode=mode, val_cutoff=val_cutoff)

    enriched_dirs: List[Path] = []
    rebuild_enriched = cfg.force_rebuild_features or cfg.force_rebuild_priors
    for raw_dir in raw_dirs:
        enriched_dir = cfg.cache_dir / f"{raw_dir.name}__enriched"
        success_path = enriched_dir / "_SUCCESS"
        if enriched_dir.exists() and success_path.exists() and (not rebuild_enriched):
            enriched_dirs.append(enriched_dir)
            continue

        if enriched_dir.exists():
            shutil.rmtree(enriched_dir, ignore_errors=True)
        enriched_dir.mkdir(parents=True, exist_ok=True)

        for bucket_file in sorted([p for p in raw_dir.glob("bucket_*.parquet") if p.is_file()]):
            bucket_lf = pl.scan_parquet(bucket_file)

            if cfg.add_category_priors:
                for key_name, prior_path in prior_specs:
                    prior_lf = pl.scan_parquet(prior_path)
                    bucket_lf = bucket_lf.join(prior_lf, on=key_name, how="left")

            bucket_lf = (
                bucket_lf
                .join(pl.scan_parquet(stat_paths["desc_freq"]), on="event_desc", how="left")
                .join(pl.scan_parquet(stat_paths["device_freq"]), on="device_fp", how="left")
                .join(pl.scan_parquet(stat_paths["mcc_freq"]), on="mcc_code_i", how="left")
                .join(pl.scan_parquet(stat_paths["timezone_freq"]), on="timezone", how="left")
                .join(pl.scan_parquet(stat_paths["pair_desc_mcc_freq"]), on="pair_event_desc_mcc", how="left")
                .join(pl.scan_parquet(stat_paths["pair_timezone_os_freq"]), on="pair_timezone_os", how="left")
                .join(pl.scan_parquet(stat_paths["pair_mcc_pos_freq"]), on="pair_mcc_pos", how="left")
                .join(pl.scan_parquet(stat_paths["hour_freq"]), on="hour", how="left")
                .join(pl.scan_parquet(stat_paths["weekday_freq"]), on="weekday", how="left")
                .join(pl.scan_parquet(stat_paths["desc_amt_stats"]), on="event_desc", how="left")
                .join(pl.scan_parquet(stat_paths["mcc_amt_stats"]), on="mcc_code_i", how="left")
                .join(pl.scan_parquet(stat_paths["user_gap_stats"]), on="customer_id", how="left")
                .join(pl.scan_parquet(stat_paths["same_desc_gap_stats"]), on=["customer_id", "event_desc"], how="left")
                .join(pl.scan_parquet(stat_paths["same_mcc_gap_stats"]), on=["customer_id", "mcc_code_i"], how="left")
                .join(pl.scan_parquet(stat_paths["user_desc_amt_stats"]), on=["customer_id", "event_desc"], how="left")
                .join(pl.scan_parquet(stat_paths["user_mcc_amt_stats"]), on=["customer_id", "mcc_code_i"], how="left")
                .join(pl.scan_parquet(stat_paths["cust_desc_rank"]), on=["customer_id", "event_desc"], how="left")
            )

            bucket_df = _collect_compat(bucket_lf)

            if cfg.add_category_priors and prior_fill_values:
                bucket_df = bucket_df.with_columns([
                    pl.col(col).fill_null(pl.lit(fill)).alias(col)
                    for col, fill in prior_fill_values.items()
                    if col in bucket_df.columns
                ])

            bucket_df = (
                bucket_df
                .with_columns([
                    pl.col("global_freq_event_desc").fill_null(0.0),
                    pl.col("global_freq_device_fp").fill_null(0.0),
                    pl.col("global_freq_mcc").fill_null(0.0),
                    pl.col("global_freq_timezone").fill_null(0.0),
                    pl.col("global_freq_pair_desc_mcc").fill_null(0.0),
                    pl.col("global_freq_pair_timezone_os").fill_null(0.0),
                    pl.col("global_log_cnt_pair_mcc_pos").fill_null(0.0),
                    pl.col("global_freq_hour").fill_null(0.0),
                    pl.col("global_freq_weekday").fill_null(0.0),
                    pl.col("global_amt_mean_desc").fill_null(0.0),
                    pl.col("global_amt_std_desc").fill_null(0.0),
                    pl.col("global_amt_mean_mcc").fill_null(0.0),
                    pl.col("global_amt_std_mcc").fill_null(0.0),
                    pl.col("user_median_prev_gap").fill_null(0.0),
                    pl.col("user_same_desc_median_gap").fill_null(0.0),
                    pl.col("user_same_mcc_median_gap").fill_null(0.0),
                    pl.col("user_desc_amt_mean").fill_null(0.0),
                    pl.col("user_mcc_amt_mean").fill_null(0.0),
                    pl.col("global_freq_customer_event_desc_rank").fill_null(0).cast(pl.Int32),
                ])
                .with_columns([
                    ((pl.col("share_prev_same_desc") - pl.col("global_freq_event_desc")).cast(pl.Float32)).alias("user_desc_rate_minus_global_desc_rate"),
                    ((pl.col("share_prev_same_mcc") - pl.col("global_freq_mcc")).cast(pl.Float32)).alias("user_mcc_rate_minus_global_mcc_rate"),
                    ((pl.col("share_prev_same_timezone") - pl.col("global_freq_timezone")).cast(pl.Float32)).alias("user_timezone_share_minus_global_timezone_share"),
                    ((pl.col("share_prev_same_device") - pl.col("global_freq_device_fp")).cast(pl.Float32)).alias("user_device_share_minus_global_device_share"),
                    ((pl.col("cnt_prev_same_hour_user") + 0.0) / (pl.col("cust_prev_events") + 1.0)).cast(pl.Float32).alias("user_hour_share"),
                    ((pl.col("cnt_prev_same_weekday_user") + 0.0) / (pl.col("cust_prev_events") + 1.0)).cast(pl.Float32).alias("user_weekday_share"),
                    (((pl.col("cnt_prev_same_hour_user") + 0.0) / (pl.col("cust_prev_events") + 1.0)) - pl.col("global_freq_hour")).cast(pl.Float32).alias("hour_rate_minus_global_hour_rate"),
                    (((pl.col("cnt_prev_same_weekday_user") + 0.0) / (pl.col("cust_prev_events") + 1.0)) - pl.col("global_freq_weekday")).cast(pl.Float32).alias("weekday_rate_minus_global_weekday_rate"),
                    ((pl.col("amt") - pl.col("global_amt_mean_desc")) / (pl.col("global_amt_std_desc") + 1.0)).cast(pl.Float32).alias("amt_zscore_within_desc_global"),
                    ((pl.col("amt") - pl.col("global_amt_mean_mcc")) / (pl.col("global_amt_std_mcc") + 1.0)).cast(pl.Float32).alias("amt_zscore_within_mcc_global"),
                    (pl.col("amt").abs() / (pl.col("user_desc_amt_mean").abs() + 1.0)).cast(pl.Float32).alias("amt_to_user_desc_mean"),
                    (pl.col("amt").abs() / (pl.col("user_mcc_amt_mean").abs() + 1.0)).cast(pl.Float32).alias("amt_to_user_mcc_mean"),
                    (pl.col("amt").abs() / (pl.col("global_amt_mean_mcc").abs() + 1.0)).cast(pl.Float32).alias("amt_to_global_mcc_mean"),
                    pl.when(pl.col("user_median_prev_gap") > 0).then(pl.col("sec_since_prev_event") / (pl.col("user_median_prev_gap") + 1.0)).otherwise(0.0).cast(pl.Float32).alias("sec_since_prev_to_user_median_gap"),
                    pl.when(pl.col("user_same_desc_median_gap") > 0).then(pl.col("sec_since_prev_same_desc") / (pl.col("user_same_desc_median_gap") + 1.0)).otherwise(0.0).cast(pl.Float32).alias("sec_since_prev_to_same_desc_gap"),
                    pl.when(pl.col("user_same_mcc_median_gap") > 0).then(pl.col("sec_since_prev_same_mcc") / (pl.col("user_same_mcc_median_gap") + 1.0)).otherwise(0.0).cast(pl.Float32).alias("sec_since_prev_same_mcc_to_user_mcc_gap"),
                ])
            )

            bucket_df.write_parquet(enriched_dir / bucket_file.name, compression="zstd")
            del bucket_df
            gc.collect()

        success_path.write_text("ok\n", encoding="utf-8")
        enriched_dirs.append(enriched_dir)

    return enriched_dirs, [p for _, p in prior_specs], stat_paths


def _collect_subset_from_bucket_dirs(
    bucket_dirs: Sequence[Path],
    subset_expr: pl.Expr,
    columns: Optional[Sequence[str]] = None,
) -> pl.DataFrame:
    frames: List[pl.DataFrame] = []
    for bucket_file in _iter_bucket_files(bucket_dirs):
        lf = pl.scan_parquet(bucket_file).filter(subset_expr)
        if columns is not None:
            lf = lf.select([pl.col(c) for c in columns])
        part = _collect_compat(lf)
        if part.height > 0:
            frames.append(part)
    if not frames:
        if columns is None:
            return pl.DataFrame()
        return pl.DataFrame(schema={c: pl.Null for c in columns})
    out = pl.concat(frames, how="vertical_relaxed")
    del frames
    gc.collect()
    return out


def _collect_rows_by_event_ids_from_bucket_dirs(
    bucket_dirs: Sequence[Path],
    event_ids: Sequence[int],
    columns: Optional[Sequence[str]] = None,
) -> pl.DataFrame:
    if not event_ids:
        if columns is None:
            return pl.DataFrame()
        return pl.DataFrame(schema={c: pl.Null for c in columns})
    ids_df = pl.DataFrame({"event_id": list(map(int, event_ids))})
    frames: List[pl.DataFrame] = []
    for bucket_file in _iter_bucket_files(bucket_dirs):
        lf = pl.scan_parquet(bucket_file).join(ids_df.lazy(), on="event_id", how="inner")
        if columns is not None:
            try:
                schema_names = list(lf.collect_schema().names())
            except Exception:
                schema_names = list(getattr(lf, "columns", []))
            select_exprs = []
            for c in columns:
                if c in schema_names:
                    select_exprs.append(pl.col(c).alias(c))
                else:
                    select_exprs.append(pl.lit(None).alias(c))
            lf = lf.select(select_exprs)
        part = _collect_compat(lf)
        if part.height > 0:
            frames.append(part)
    if not frames:
        if columns is None:
            return pl.DataFrame()
        return pl.DataFrame(schema={c: pl.Null for c in columns})
    out = pl.concat(frames, how="vertical_relaxed")
    del frames, ids_df
    gc.collect()
    return out


def _finalize_top_candidates(candidates: pd.DataFrame, top_n: int, sort_cols: List[str], ascending: List[bool], oversample_factor: int = 3) -> pd.DataFrame:
    if candidates.empty:
        return candidates
    keep_n = max(top_n, min(len(candidates), max(top_n * oversample_factor, top_n + 2048)))
    return candidates.sort_values(sort_cols, ascending=ascending).head(keep_n).reset_index(drop=True)


def _score_pretest_bucketwise(
    cfg: RunConfig,
    logger: logging.Logger,
    full_bucket_dirs: Sequence[Path],
    feature_cols: List[str],
    cat_cols: List[str],
    medians: pd.Series,
    model_main: CatBoostClassifier,
    model_recent: CatBoostClassifier,
    model_susp: CatBoostClassifier,
    model_rg: CatBoostClassifier,
    blend_weights: Tuple[float, float, float],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    pred_chunks_dir = cfg.output_dir / "pretest_prediction_chunks"
    if pred_chunks_dir.exists():
        shutil.rmtree(pred_chunks_dir, ignore_errors=True)
    pred_chunks_dir.mkdir(parents=True, exist_ok=True)

    keep_cols = [
        "event_id", "customer_id", "event_ts",
        "raw_main", "raw_recent", "raw_susp", "raw_rg", "raw_prod", "raw_blend",
        "p_main", "p_recent", "p_susp", "p_rg", "p_blend", "pseudo_conf",
    ]

    def _empty_keep_df() -> pd.DataFrame:
        return pd.DataFrame({c: pd.Series(dtype="float64") for c in keep_cols}).astype({
            "event_id": "int64",
            "customer_id": "int64",
        }, errors="ignore")

    def _event_id_set(df: pd.DataFrame) -> set[int]:
        return set(df["event_id"].tolist()) if (not df.empty and "event_id" in df.columns) else set()

    red_keep = _empty_keep_df()
    yellow_keep = _empty_keep_df()
    green_keep = _empty_keep_df()

    bucket_files = _iter_bucket_files(full_bucket_dirs)
    logger.info("Scoring pretest bucket-wise over %s enriched bucket files...", len(bucket_files))

    w_m, w_r, w_p = blend_weights

    for i, bucket_file in enumerate(bucket_files, start=1):
        pre_pl = _collect_compat(
            pl.scan_parquet(bucket_file).filter(pl.col("is_pretest"))
        )
        if pre_pl.height == 0:
            continue

        pre_df = pre_pl.to_pandas()
        del pre_pl
        gc.collect()

        pre_df["event_ts"] = pd.to_datetime(pre_df["event_ts"])
        pre_df = preprocess_extra_frame(pre_df, feature_cols=feature_cols, cat_cols=cat_cols, medians=medians)

        X_pre = sanitize_categorical_matrix(pre_df[feature_cols], cat_cols)
        pre_pool = Pool(X_pre, cat_features=cat_cols, feature_names=feature_cols)
        raw_main = model_main.predict(pre_pool, prediction_type="RawFormulaVal")
        raw_recent = model_recent.predict(pre_pool, prediction_type="RawFormulaVal")
        raw_susp = model_susp.predict(pre_pool, prediction_type="RawFormulaVal")
        raw_rg = model_rg.predict(pre_pool, prediction_type="RawFormulaVal")
        raw_prod = _logit(_sigmoid(raw_susp) * _sigmoid(raw_rg))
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
        pred_df["p_main"] = _sigmoid(pred_df["raw_main"].values)
        pred_df["p_recent"] = _sigmoid(pred_df["raw_recent"].values)
        pred_df["p_susp"] = _sigmoid(pred_df["raw_susp"].values)
        pred_df["p_rg"] = _sigmoid(pred_df["raw_rg"].values)
        pred_df["p_blend"] = _sigmoid(pred_df["raw_blend"].values)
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
        del pre_df, X_pre, pre_pool, pred_df
        gc.collect()

    red_keep = red_keep.sort_values(["pseudo_conf", "p_blend"], ascending=False).head(cfg.pseudo_max_red).copy() if not red_keep.empty else red_keep
    red_keep["pseudo_target_raw"] = 1
    if not red_keep.empty:
        red_keep["sample_weight_mult"] = cfg.pseudo_weight_red * (0.5 + 0.5 * ((red_keep["p_blend"] - cfg.pseudo_red_min) / max(1e-6, 1.0 - cfg.pseudo_red_min)).clip(lower=0, upper=1))

    taken_ids = _event_id_set(red_keep)

    if not yellow_keep.empty:
        yellow_keep = yellow_keep.loc[~yellow_keep["event_id"].isin(taken_ids)].sort_values(["pseudo_conf", "p_susp"], ascending=False).head(cfg.pseudo_max_yellow).copy()
        yellow_keep["pseudo_target_raw"] = 0
        yellow_keep["sample_weight_mult"] = cfg.pseudo_weight_yellow * (0.5 + 0.5 * ((yellow_keep["p_susp"] - cfg.pseudo_yellow_susp_min) / max(1e-6, 1.0 - cfg.pseudo_yellow_susp_min)).clip(lower=0, upper=1))
        taken_ids.update(yellow_keep["event_id"].tolist())

    if not green_keep.empty:
        green_keep = green_keep.loc[~green_keep["event_id"].isin(taken_ids)].sort_values(["p_susp", "p_blend"], ascending=True).head(cfg.pseudo_max_green).copy()
        green_keep["pseudo_target_raw"] = -1
        green_keep["sample_weight_mult"] = cfg.pseudo_weight_green * (0.5 + 0.5 * ((cfg.pseudo_green_max - green_keep["p_blend"]) / max(1e-6, cfg.pseudo_green_max)).clip(lower=0, upper=1))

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


def _materialize_pseudo_feature_rows(
    cfg: RunConfig,
    logger: logging.Logger,
    full_bucket_dirs: Sequence[Path],
    pseudo_pred_df: pd.DataFrame,
    feature_cols: List[str],
    cat_cols: List[str],
    medians: pd.Series,
) -> pd.DataFrame:
    if pseudo_pred_df.empty:
        return pd.DataFrame()

    select_cols = list(dict.fromkeys(META_COLS + feature_cols + ["customer_id"]))
    pseudo_pl = _collect_rows_by_event_ids_from_bucket_dirs(
        bucket_dirs=full_bucket_dirs,
        event_ids=pseudo_pred_df["event_id"].tolist(),
        columns=select_cols,
    )
    if pseudo_pl.height == 0:
        return pd.DataFrame()

    pseudo_features = pseudo_pl.to_pandas()
    del pseudo_pl
    gc.collect()

    pseudo_features["event_ts"] = pd.to_datetime(pseudo_features["event_ts"])
    pseudo_features = preprocess_extra_frame(pseudo_features, feature_cols=feature_cols, cat_cols=cat_cols, medians=medians)

    pseudo_features = pseudo_features.merge(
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
    return pseudo_features


def build_feature_table(
    cfg: RunConfig,
    logger: logging.Logger,
    labels_lf: pl.LazyFrame,
    mode: str,
    val_cutoff: Optional[pd.Timestamp] = None,
) -> pl.DataFrame:
    enriched_dirs, _, _ = _prepare_enriched_feature_bucket_dirs(
        cfg=cfg,
        logger=logger,
        labels_lf=labels_lf,
        mode=mode,
        val_cutoff=val_cutoff,
    )
    feature_scans = [pl.scan_parquet(p) for p in _iter_bucket_files(enriched_dirs)]
    features = _collect_compat(pl.concat(feature_scans, how="vertical_relaxed"))

    logger.info("[%s] feature table shape: %s", mode, features.shape)
    logger.info("[%s] train sample rows: %s", mode, features.filter(pl.col("is_train_sample")).height)
    logger.info("[%s] test rows: %s", mode, features.filter(pl.col("is_test")).height)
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
    feature_cols: List[str],
    cat_cols: List[str],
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

    X_pre = sanitize_categorical_matrix(pretest_df[feature_cols], cat_cols)
    pre_pool = Pool(X_pre, cat_features=cat_cols, feature_names=feature_cols)
    raw_main = model_main.predict(pre_pool, prediction_type="RawFormulaVal")
    raw_recent = model_recent.predict(pre_pool, prediction_type="RawFormulaVal")
    raw_susp = model_susp.predict(pre_pool, prediction_type="RawFormulaVal")
    raw_rg = model_rg.predict(pre_pool, prediction_type="RawFormulaVal")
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


@dataclass
class ModelArtifacts:
    name: str
    booster_val: CatBoostClassifier
    booster_final: CatBoostClassifier
    best_iter: int
    val_ap: float
    used_params: Dict[str, object]


def save_metrics(output_dir: Path, payload: Dict[str, object]) -> None:
    with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, default=str)


def save_blend_search(output_dir: Path, blend_df: pd.DataFrame) -> None:
    blend_df.to_csv(output_dir / "blend_grid.csv", index=False)


def save_feature_importance(
    output_dir: Path,
    feature_cols: List[str],
    model_artifacts: Sequence[ModelArtifacts],
) -> None:
    for art in model_artifacts:
        try:
            imp = art.booster_final.get_feature_importance(type="FeatureImportance")
        except Exception:
            imp = art.booster_final.get_feature_importance()
        df = pd.DataFrame({
            "feature": feature_cols,
            "importance": imp,
        }).sort_values("importance", ascending=False)
        df.to_csv(output_dir / f"feature_importance_{art.name}.csv", index=False)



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

    logger.info("Building val_honest enriched feature shards...")
    val_dirs, prior_paths_val, stat_paths_val = _prepare_enriched_feature_bucket_dirs(
        cfg=cfg,
        logger=logger,
        labels_lf=labels_lf,
        mode="val_honest",
        val_cutoff=val_start,
    )
    train_val_pl = _collect_subset_from_bucket_dirs(val_dirs, pl.col("is_train_sample"))
    logger.info("[val_honest][train] collected shape: %s", train_val_pl.shape)
    train_val_df = train_val_pl.to_pandas()
    del train_val_pl
    gc.collect()

    train_val_df["event_ts"] = pd.to_datetime(train_val_df["event_ts"])
    train_val_df["is_pseudo"] = False
    train_val_df["sample_weight_mult"] = 1.0

    feature_cols = [c for c in train_val_df.columns if c not in META_COLS]
    if cfg.add_category_priors:
        feature_cols = [c for c in feature_cols if c != "target"]

    train_val_df, cat_cols_val, num_cols_val, medians_val = preprocess_honest_train_df(
        train_df=train_val_df,
        feature_cols=feature_cols,
        cat_cols=CAT_COLS,
        val_start=val_start,
    )

    logger.info("Features: %s", len(feature_cols))
    logger.info("Categorical features: %s", len(cat_cols_val))
    logger.info("Numerical features: %s", len(num_cols_val))
    logger.info("Train sample(val-honest): %s", train_val_df.shape)

    val_mask = train_val_df["event_ts"] >= val_start
    y_main_val_all = train_val_df["target_bin"].astype(np.int8).values

    X_main_tr = train_val_df.loc[~val_mask, feature_cols]
    y_main_tr = y_main_val_all[~val_mask]
    w_main_tr = make_weights(
        train_val_df.loc[~val_mask, "train_target_raw"].values,
        train_val_df.loc[~val_mask, "event_ts"].values,
        neg_sample_border=cfg.neg_sample_border,
        sample_weight_mult=train_val_df.loc[~val_mask, "sample_weight_mult"].values,
    )

    X_main_val = train_val_df.loc[val_mask, feature_cols]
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
        feature_cols=feature_cols, cat_cols=cat_cols_val, params_like_catboost=params_main, random_seed=cfg.random_seed,
        use_gpu=cfg.use_gpu, log_every=cfg.log_every, model_name="main",
    )

    recent_mask_all = (train_val_df["event_ts"] >= recent_border) | (train_val_df["train_target_raw"] != -1)
    recent_train_mask = recent_mask_all & (~val_mask)
    recent_val_mask = recent_mask_all & val_mask

    X_recent_tr = train_val_df.loc[recent_train_mask, feature_cols]
    y_recent_tr = train_val_df.loc[recent_train_mask, "target_bin"].astype(np.int8).values
    w_recent_tr = make_weights(
        train_val_df.loc[recent_train_mask, "train_target_raw"].values,
        train_val_df.loc[recent_train_mask, "event_ts"].values,
        neg_sample_border=cfg.neg_sample_border,
        sample_weight_mult=train_val_df.loc[recent_train_mask, "sample_weight_mult"].values,
    )

    X_recent_val = train_val_df.loc[recent_val_mask, feature_cols]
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
        feature_cols=feature_cols, cat_cols=cat_cols_val, params_like_catboost=params_recent, random_seed=cfg.random_seed,
        use_gpu=cfg.use_gpu, log_every=cfg.log_every, model_name="recent",
    )

    raw_target = train_val_df["train_target_raw"].values
    y_susp = (raw_target != -1).astype(np.int8)
    w_susp = np.where(raw_target != -1, 6.0, 1.2).astype(np.float32) * train_val_df["sample_weight_mult"].values.astype(np.float32)

    params_susp = {"iterations": 5000, "learning_rate": 0.05, "depth": 8, "l2_leaf_reg": 8.0, "od_wait": 250}
    susp_val_booster, best_iter_susp, ap_susp_holdout, used_params_susp = fit_catboost_with_holdout(
        logger=logger,
        X_tr=train_val_df.loc[~val_mask, feature_cols], y_tr=y_susp[~val_mask], w_tr=w_susp[~val_mask],
        X_val=train_val_df.loc[val_mask, feature_cols], y_val=y_susp[val_mask], w_val=w_susp[val_mask],
        feature_cols=feature_cols, cat_cols=cat_cols_val, params_like_catboost=params_susp, random_seed=cfg.random_seed,
        use_gpu=cfg.use_gpu, log_every=cfg.log_every, model_name="susp",
    )

    labeled_mask = train_val_df["train_target_raw"].values != -1
    labeled_train_mask = labeled_mask & (~val_mask)
    labeled_val_mask = labeled_mask & val_mask

    params_rg = {"iterations": 5000, "learning_rate": 0.05, "depth": 8, "l2_leaf_reg": 8.0, "od_wait": 250}
    rg_val_booster, best_iter_rg, ap_rg_labeled, used_params_rg = fit_catboost_with_holdout(
        logger=logger,
        X_tr=train_val_df.loc[labeled_train_mask, feature_cols],
        y_tr=train_val_df.loc[labeled_train_mask, "target_bin"].astype(np.int8).values,
        w_tr=(np.where(train_val_df.loc[labeled_train_mask, "train_target_raw"].values == 1, 2.2, 1.0).astype(np.float32) * train_val_df.loc[labeled_train_mask, "sample_weight_mult"].values.astype(np.float32)),
        X_val=train_val_df.loc[labeled_val_mask, feature_cols],
        y_val=train_val_df.loc[labeled_val_mask, "target_bin"].astype(np.int8).values,
        w_val=(np.where(train_val_df.loc[labeled_val_mask, "train_target_raw"].values == 1, 2.2, 1.0).astype(np.float32) * train_val_df.loc[labeled_val_mask, "sample_weight_mult"].values.astype(np.float32)),
        feature_cols=feature_cols, cat_cols=cat_cols_val, params_like_catboost=params_rg, random_seed=cfg.random_seed,
        use_gpu=cfg.use_gpu, log_every=cfg.log_every, model_name="rg",
    )

    pred_main_val = main_val_booster.predict(Pool(sanitize_categorical_matrix(train_val_df.loc[val_mask, feature_cols], cat_cols_val), cat_features=cat_cols_val, feature_names=feature_cols), prediction_type="RawFormulaVal")
    pred_recent_val = recent_val_booster.predict(Pool(sanitize_categorical_matrix(train_val_df.loc[val_mask, feature_cols], cat_cols_val), cat_features=cat_cols_val, feature_names=feature_cols), prediction_type="RawFormulaVal")
    pred_susp_val = susp_val_booster.predict(Pool(sanitize_categorical_matrix(train_val_df.loc[val_mask, feature_cols], cat_cols_val), cat_features=cat_cols_val, feature_names=feature_cols), prediction_type="RawFormulaVal")
    pred_rg_val = rg_val_booster.predict(Pool(sanitize_categorical_matrix(train_val_df.loc[val_mask, feature_cols], cat_cols_val), cat_features=cat_cols_val, feature_names=feature_cols), prediction_type="RawFormulaVal")

    y_val_global = train_val_df.loc[val_mask, "target_bin"].astype(np.int8).values
    ap_main_global = average_precision_score(y_val_global, pred_main_val)
    ap_recent_global = average_precision_score(y_val_global, pred_recent_val)
    ap_susp_global = average_precision_score(y_val_global, pred_susp_val)
    ap_rg_global = average_precision_score(y_val_global, pred_rg_val)

    pred_prod_val = _logit(_sigmoid(pred_susp_val) * _sigmoid(pred_rg_val))
    ap_prod_global = average_precision_score(y_val_global, pred_prod_val)

    best_ap = -1.0
    best_w = None
    blend_rows = []
    grid = np.round(np.arange(0.0, 1.0001, 0.02), 2)
    for w_main in grid:
        for w_recent in grid:
            w_prod = 1.0 - w_main - w_recent
            if w_prod < 0:
                continue
            blend_pred = w_main * pred_main_val + w_recent * pred_recent_val + w_prod * pred_prod_val
            ap = average_precision_score(y_val_global, blend_pred)
            blend_rows.append({"w_main": float(w_main), "w_recent": float(w_recent), "w_prod": float(w_prod), "pr_auc": float(ap)})
            if ap > best_ap:
                best_ap = float(ap)
                best_w = (float(w_main), float(w_recent), float(w_prod))

    blend_df = pd.DataFrame(blend_rows).sort_values("pr_auc", ascending=False).reset_index(drop=True)
    save_blend_search(cfg.output_dir, blend_df)

    logger.info("Main val PR-AUC:   %.6f", ap_main_global)
    logger.info("Recent val PR-AUC: %.6f", ap_recent_global)
    logger.info("Prod val PR-AUC:   %.6f", ap_prod_global)
    logger.info("Best blend weights (main,recent,prod): %s", best_w)
    logger.info("Best blended val PR-AUC: %.6f", best_ap)

    logger.info("Building full enriched feature shards...")
    full_dirs, prior_paths_full, stat_paths_full = _prepare_enriched_feature_bucket_dirs(
        cfg=cfg,
        logger=logger,
        labels_lf=labels_lf,
        mode="full",
        val_cutoff=None,
    )

    logger.info("Collecting full train subset from enriched bucket shards...")
    train_full_pl = _collect_subset_from_bucket_dirs(full_dirs, pl.col("is_train_sample"))
    logger.info("Collecting full test subset from enriched bucket shards...")
    test_pl = _collect_subset_from_bucket_dirs(full_dirs, pl.col("is_test"))

    train_full_df = train_full_pl.to_pandas()
    test_df = test_pl.to_pandas()
    del train_full_pl, test_pl
    gc.collect()

    for df in (train_full_df, test_df):
        df["event_ts"] = pd.to_datetime(df["event_ts"])
        df["is_pseudo"] = False
        df["sample_weight_mult"] = 1.0

    train_full_df, test_df, cat_cols, num_cols, medians_full = preprocess_full_frames(
        train_df=train_full_df,
        test_df=test_df,
        feature_cols=feature_cols,
        cat_cols=CAT_COLS,
    )

    logger.info("Train sample(full): %s", train_full_df.shape)
    logger.info("Test rows: %s", test_df.shape)

    assert cat_cols == cat_cols_val
    assert set(num_cols) == set(num_cols_val)

    logger.info("Refit full models on true train sample...")
    X_main_full = train_full_df[feature_cols]
    y_main_full = train_full_df["target_bin"].astype(np.int8).values
    w_main_full = make_weights(train_full_df["train_target_raw"].values, train_full_df["event_ts"].values, neg_sample_border=cfg.neg_sample_border, sample_weight_mult=train_full_df["sample_weight_mult"].values)

    recent_mask_full = (train_full_df["event_ts"] >= recent_border) | (train_full_df["train_target_raw"] != -1)
    X_recent_full = train_full_df.loc[recent_mask_full, feature_cols]
    y_recent_full = train_full_df.loc[recent_mask_full, "target_bin"].astype(np.int8).values
    w_recent_full = make_weights(train_full_df.loc[recent_mask_full, "train_target_raw"].values, train_full_df.loc[recent_mask_full, "event_ts"].values, neg_sample_border=cfg.neg_sample_border, sample_weight_mult=train_full_df.loc[recent_mask_full, "sample_weight_mult"].values)

    raw_target_full = train_full_df["train_target_raw"].values
    y_susp_full = (raw_target_full != -1).astype(np.int8)
    w_susp_full = np.where(raw_target_full != -1, 6.0, 1.2).astype(np.float32) * train_full_df["sample_weight_mult"].values.astype(np.float32)

    labeled_mask_full = train_full_df["train_target_raw"].values != -1
    X_rg_full = train_full_df.loc[labeled_mask_full, feature_cols]
    y_rg_full = train_full_df.loc[labeled_mask_full, "target_bin"].astype(np.int8).values
    w_rg_full = np.where(train_full_df.loc[labeled_mask_full, "train_target_raw"].values == 1, 2.2, 1.0).astype(np.float32) * train_full_df.loc[labeled_mask_full, "sample_weight_mult"].values.astype(np.float32)

    model_main_base = refit_full_catboost(X_main_full, y_main_full, w_main_full, feature_cols, cat_cols, used_params_main, best_iter_main)
    model_recent_base = refit_full_catboost(X_recent_full, y_recent_full, w_recent_full, feature_cols, cat_cols, used_params_recent, best_iter_recent)
    model_susp_base = refit_full_catboost(train_full_df[feature_cols], y_susp_full, w_susp_full, feature_cols, cat_cols, used_params_susp, best_iter_susp)
    model_rg_base = refit_full_catboost(X_rg_full, y_rg_full, w_rg_full, feature_cols, cat_cols, used_params_rg, best_iter_rg)

    pseudo_selected_df = pd.DataFrame()
    pretest_manifest_df = pd.DataFrame()

    if cfg.use_pseudolabeling:
        logger.info("Scoring pretest in bucket-wise disk-backed mode...")
        pseudo_pred_df, pretest_manifest_df = _score_pretest_bucketwise(
            cfg=cfg,
            logger=logger,
            full_bucket_dirs=full_dirs,
            feature_cols=feature_cols,
            cat_cols=cat_cols,
            medians=medians_full,
            model_main=model_main_base,
            model_recent=model_recent_base,
            model_susp=model_susp_base,
            model_rg=model_rg_base,
            blend_weights=best_w,
        )
        if not pseudo_pred_df.empty:
            pseudo_selected_df = _materialize_pseudo_feature_rows(
                cfg=cfg,
                logger=logger,
                full_bucket_dirs=full_dirs,
                pseudo_pred_df=pseudo_pred_df,
                feature_cols=feature_cols,
                cat_cols=cat_cols,
                medians=medians_full,
            )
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
        logger.info("Retrain full models with pseudo-labeled pretest rows...")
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
        X_main_aug = train_aug_df[feature_cols]
        y_main_aug = train_aug_df["target_bin"].astype(np.int8).values
        w_main_aug = make_weights(train_aug_df["train_target_raw"].values, train_aug_df["event_ts"].values, neg_sample_border=cfg.neg_sample_border, sample_weight_mult=train_aug_df["sample_weight_mult"].values)

        recent_mask_aug = (train_aug_df["event_ts"] >= recent_border) | (train_aug_df["train_target_raw"] != -1)
        X_recent_aug = train_aug_df.loc[recent_mask_aug, feature_cols]
        y_recent_aug = train_aug_df.loc[recent_mask_aug, "target_bin"].astype(np.int8).values
        w_recent_aug = make_weights(train_aug_df.loc[recent_mask_aug, "train_target_raw"].values, train_aug_df.loc[recent_mask_aug, "event_ts"].values, neg_sample_border=cfg.neg_sample_border, sample_weight_mult=train_aug_df.loc[recent_mask_aug, "sample_weight_mult"].values)

        raw_target_aug = train_aug_df["train_target_raw"].values
        y_susp_aug = (raw_target_aug != -1).astype(np.int8)
        w_susp_aug = np.where(raw_target_aug != -1, 6.0, 1.2).astype(np.float32) * train_aug_df["sample_weight_mult"].values.astype(np.float32)

        labeled_mask_aug = train_aug_df["train_target_raw"].values != -1
        X_rg_aug = train_aug_df.loc[labeled_mask_aug, feature_cols]
        y_rg_aug = train_aug_df.loc[labeled_mask_aug, "target_bin"].astype(np.int8).values
        w_rg_aug = np.where(train_aug_df.loc[labeled_mask_aug, "train_target_raw"].values == 1, 2.2, 1.0).astype(np.float32) * train_aug_df.loc[labeled_mask_aug, "sample_weight_mult"].values.astype(np.float32)

        model_main_final = refit_full_catboost(X_main_aug, y_main_aug, w_main_aug, feature_cols, cat_cols, used_params_main, best_iter_main)
        model_recent_final = refit_full_catboost(X_recent_aug, y_recent_aug, w_recent_aug, feature_cols, cat_cols, used_params_recent, best_iter_recent)
        model_susp_final = refit_full_catboost(train_aug_df[feature_cols], y_susp_aug, w_susp_aug, feature_cols, cat_cols, used_params_susp, best_iter_susp)
        model_rg_final = refit_full_catboost(X_rg_aug, y_rg_aug, w_rg_aug, feature_cols, cat_cols, used_params_rg, best_iter_rg)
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

    X_test = sanitize_categorical_matrix(test_df[feature_cols], cat_cols)
    test_pool = Pool(X_test, cat_features=cat_cols, feature_names=feature_cols)
    test_pred_main = model_main_final.predict(test_pool, prediction_type="RawFormulaVal")
    test_pred_recent = model_recent_final.predict(test_pool, prediction_type="RawFormulaVal")
    test_pred_susp = model_susp_final.predict(test_pool, prediction_type="RawFormulaVal")
    test_pred_rg = model_rg_final.predict(test_pool, prediction_type="RawFormulaVal")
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
    save_feature_importance(cfg.output_dir, feature_cols, arts)

    metrics_payload = {
        "val_start": str(val_start),
        "recent_border": str(recent_border),
        "n_features": len(feature_cols),
        "n_cat_features": len(cat_cols),
        "n_num_features": len(num_cols),
        "train_full_shape": list(train_full_df.shape),
        "train_full_aug_shape": list(train_aug_df.shape),
        "train_val_honest_shape": list(train_val_df.shape),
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
            "prediction_chunks_dir": str(cfg.output_dir / "pretest_prediction_chunks"),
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
            "features_full_raw": [_feature_cache_name("full", p, None) for p in cfg.parts],
            "features_val_honest_raw": [_feature_cache_name("val_honest", p, val_start) for p in cfg.parts],
            "priors_full": [_prior_cache_name(k, "full", None) for k in PRIOR_COL_DEFS.keys()],
            "priors_val_honest": [_prior_cache_name(k, "val_honest", val_start) for k in PRIOR_COL_DEFS.keys()],
        },
    }
    save_metrics(cfg.output_dir, metrics_payload)

    with open(cfg.output_dir / "feature_cols.json", "w", encoding="utf-8") as f:
        json.dump({"feature_cols": feature_cols, "cat_cols": cat_cols, "num_cols": num_cols}, f, ensure_ascii=False, indent=2)

    logger.info("Done.")

def main() -> None:
    cfg = parse_args()
    logger = setup_logging(cfg.output_dir)
    train_and_validate(cfg, logger)


if __name__ == "__main__":
    main()
