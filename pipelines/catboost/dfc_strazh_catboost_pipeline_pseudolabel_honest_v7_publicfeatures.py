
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
    "accept_language", "browser_language",
]

FINAL_FEATURE_COLS = [
    # raw / categorical
    "customer_id", "event_type_nm", "event_desc", "channel_indicator_type",
    "channel_indicator_sub_type", "currency_iso_cd", "mcc_code_i", "pos_cd", "timezone",
    "operating_system_type", "phone_voip_call_state", "web_rdp_connection",
    "developer_tools_i", "compromised_i", "device_fp",
    "accept_lang_code", "browser_lang_code", "prev_mcc_code_i",
    "pair_event_type_subtype", "pair_event_desc_mcc", "pair_timezone_os", "pair_mcc_pos",
    # event numeric
    "amt", "amt_log_abs", "amt_is_negative", "hour", "weekday", "day", "month",
    "is_weekend", "is_night", "is_work_hours", "event_day_number", "battery_pct",
    "os_ver_major", "screen_w", "screen_h", "screen_pixels", "screen_ratio", "session_id",
    "lang_mismatch", "voip_rdp_combo", "any_risk_flag", "compromised_devtools",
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
    "events_before_today", "day_prev_amt_sum", "today_total_amount", "today_max_amount", "today_amt_vs_daily_norm",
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
    "burst_events_5m", "burst_events_30m", "burst_events_2h",
    "cnt_15min", "cnt_1h", "cnt_6h", "amt_sum_15min", "amt_sum_1h", "amt_sum_6h",
    "burst_ratio_15m_1h", "burst_ratio_1h_6h", "spend_concentration_1h",
    "burst_unique_desc_30m",
    "user_desc_entropy_last_20", "user_mcc_entropy_last_20", "user_subtype_entropy_last_20",
    "user_timezone_entropy_last_20", "user_device_entropy_last_20", "unique_desc_last_20",
    "unique_device_last_20", "unique_mcc_last_20", "share_same_device_last_20", "share_same_timezone_last_20",
    "amt_is_top1_last_20", "amt_percentile_last_100", "amt_abs_rank_last_20",
    # transitions / pair novelty
    "transition_desc_prev_to_curr", "transition_mcc_prev_to_curr", "transition_subtype_prev_to_curr",
    "transition_device_prev_to_curr", "transition_type_subtype_prev_to_curr",
    "fast_timezone_change_same_device",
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
    "same_desc_red_recent_flag", "same_mcc_red_recent_flag", "user_dow_hour_seen_cnt",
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
    "transition_desc_prev_to_curr", "transition_mcc_prev_to_curr", "transition_subtype_prev_to_curr",
    "transition_device_prev_to_curr", "transition_type_subtype_prev_to_curr",
    "fast_timezone_change_same_device",
]

META_COLS = [
    "event_id", "period", "event_ts", "is_train_sample", "is_test", "is_pretest",
    "train_target_raw", "target_bin", "is_pseudo", "sample_weight_mult",
]

FEEDBACK_EXTRA_COLS = [
    "cust_prev_red_lbl_cnt", "cust_prev_yellow_lbl_cnt", "cust_prev_labeled_cnt",
    "cust_prev_red_lbl_rate", "cust_prev_yellow_lbl_rate", "cust_prev_susp_lbl_rate",
    "cust_prev_any_red_flag", "cust_prev_any_yellow_flag",
    "sec_since_prev_red_lbl", "sec_since_prev_yellow_lbl",
    "cnt_prev_labeled_same_desc", "cnt_prev_red_same_desc_lbl", "cnt_prev_yellow_same_desc_lbl",
    "red_rate_prev_same_desc_lbl", "cnt_prev_labeled_same_mcc", "cnt_prev_red_same_mcc_lbl",
    "cnt_prev_yellow_same_mcc_lbl", "red_rate_prev_same_mcc_lbl", "red_lbl_cnt_7d",
    "yellow_lbl_cnt_7d", "same_desc_red_recent_flag", "same_mcc_red_recent_flag",
    "days_since_customer_last_labeled", "time_since_last_any_labeled",
    "today_amt_vs_daily_norm", "cnt_15min", "cnt_1h", "lang_mismatch", "any_risk_flag",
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

    nn_data_dir: Optional[Path] = None
    use_nn_pseudo_consensus: bool = True
    nn_pseudo_red_min: float = 0.70
    nn_pseudo_susp_red_min: float = 0.60
    nn_pseudo_ry_red_min: float = 0.55
    nn_pseudo_yellow_susp_min: float = 0.60
    nn_pseudo_yellow_ry_max: float = 0.45
    nn_pseudo_yellow_final_max: float = 0.45
    nn_pseudo_green_max: float = 0.20
    nn_pseudo_susp_green_max: float = 0.25

    parts: Tuple[int, ...] = (1, 2, 3)
    log_every: int = 200
    feature_customer_buckets: int = 16
    customer_embeddings_path: Optional[Path] = None
    enable_feedback_injection: bool = True
    feedback_alpha_max: float = 0.50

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
    parser.add_argument("--customer-embeddings-path", type=Path, default=None)
    parser.add_argument("--no-feedback-injection", action="store_true")
    parser.add_argument("--feedback-alpha-max", type=float, default=0.50)

    parser.add_argument("--nn-data-dir", type=Path, default=None)
    parser.add_argument("--no-nn-pseudo-consensus", action="store_true")
    parser.add_argument("--nn-pseudo-red-min", type=float, default=0.70)
    parser.add_argument("--nn-pseudo-susp-red-min", type=float, default=0.60)
    parser.add_argument("--nn-pseudo-ry-red-min", type=float, default=0.55)
    parser.add_argument("--nn-pseudo-yellow-susp-min", type=float, default=0.60)
    parser.add_argument("--nn-pseudo-yellow-ry-max", type=float, default=0.45)
    parser.add_argument("--nn-pseudo-yellow-final-max", type=float, default=0.45)
    parser.add_argument("--nn-pseudo-green-max", type=float, default=0.20)
    parser.add_argument("--nn-pseudo-susp-green-max", type=float, default=0.25)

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
        nn_data_dir=args.nn_data_dir,
        use_nn_pseudo_consensus=not args.no_nn_pseudo_consensus,
        nn_pseudo_red_min=args.nn_pseudo_red_min,
        nn_pseudo_susp_red_min=args.nn_pseudo_susp_red_min,
        nn_pseudo_ry_red_min=args.nn_pseudo_ry_red_min,
        nn_pseudo_yellow_susp_min=args.nn_pseudo_yellow_susp_min,
        nn_pseudo_yellow_ry_max=args.nn_pseudo_yellow_ry_max,
        nn_pseudo_yellow_final_max=args.nn_pseudo_yellow_final_max,
        nn_pseudo_green_max=args.nn_pseudo_green_max,
        nn_pseudo_susp_green_max=args.nn_pseudo_susp_green_max,
        feature_customer_buckets=max(1, args.feature_customer_buckets),
        customer_embeddings_path=args.customer_embeddings_path,
        enable_feedback_injection=not args.no_feedback_injection,
        feedback_alpha_max=float(args.feedback_alpha_max),
    )


NN_BASE_FEATURE_COLS = ["nn_final", "nn_red", "nn_susp", "nn_ry"]
NN_DERIVED_FEATURE_COLS = ["nn_prod", "nn_red_minus_susp", "nn_final_margin"]
NN_ALL_FEATURE_COLS = NN_BASE_FEATURE_COLS + NN_DERIVED_FEATURE_COLS


def _standardize_nn_prediction_frame(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=["event_id", *NN_ALL_FEATURE_COLS])

    out = df.copy()
    rename_map = {
        "predict": "nn_final",
        "predict_final": "nn_final",
        "predict_red_main": "nn_red",
        "predict_suspicious": "nn_susp",
        "predict_red_given_suspicious": "nn_ry",
    }
    for src, dst in rename_map.items():
        if src in out.columns and dst not in out.columns:
            out[dst] = out[src]

    keep = ["event_id"] + [c for c in NN_BASE_FEATURE_COLS if c in out.columns]
    out = out[keep].copy()

    if "event_id" not in out.columns:
        raise ValueError("NN prediction frame must contain event_id")

    for c in NN_BASE_FEATURE_COLS:
        if c not in out.columns:
            out[c] = np.nan
        out[c] = pd.to_numeric(out[c], errors="coerce").astype(np.float32)

    out["nn_prod"] = (out["nn_susp"].astype(np.float32) * out["nn_ry"].astype(np.float32)).astype(np.float32)
    out["nn_red_minus_susp"] = (out["nn_red"].astype(np.float32) - out["nn_susp"].astype(np.float32)).astype(np.float32)
    out["nn_final_margin"] = np.abs(out["nn_final"].astype(np.float32) - 0.5).astype(np.float32)

    out = out.drop_duplicates(subset=["event_id"], keep="last").reset_index(drop=True)
    return out[["event_id", *NN_ALL_FEATURE_COLS]]


def load_nn_feature_bundle(nn_data_dir: Optional[Path], logger: logging.Logger) -> Dict[str, pd.DataFrame]:
    bundle: Dict[str, pd.DataFrame] = {}
    if nn_data_dir is None:
        logger.info("NN feature bundle disabled.")
        return bundle

    nn_data_dir = Path(nn_data_dir)
    if not nn_data_dir.exists():
        raise FileNotFoundError(f"NN data dir not found: {nn_data_dir}")

    candidate_map = {
        "train_oof": ["nn_train_oof.parquet", "oof_predictions.parquet"],
        # train_full/debug predictions may exist, but MUST NOT be used on train rows
        # because that would leak in-sample NN scores into CatBoost.
        "train_full_debug": ["nn_train_final_model.parquet", "nn_train_cv_ensemble.parquet"],
        "pretest": ["nn_pretest_final_model.parquet", "nn_pretest_cv_ensemble.parquet"],
        "test": ["nn_test_final_model.parquet", "nn_test_cv_ensemble.parquet", "test_predictions_final_model.parquet", "test_predictions_cv_ensemble.parquet"],
    }

    for key, names in candidate_map.items():
        path = None
        for name in names:
            candidate = nn_data_dir / name
            if candidate.exists():
                path = candidate
                break
        if path is None:
            logger.info("NN bundle missing optional split=%s in %s", key, nn_data_dir)
            bundle[key] = pd.DataFrame(columns=["event_id", *NN_ALL_FEATURE_COLS])
            continue
        df = pd.read_parquet(path)
        bundle[key] = _standardize_nn_prediction_frame(df)
        logger.info("Loaded NN split=%s from %s -> shape=%s", key, path, bundle[key].shape)

    return bundle


def merge_nn_features(df: pd.DataFrame, nn_df: pd.DataFrame, logger: logging.Logger, tag: str) -> pd.DataFrame:
    if df is None or df.empty:
        return df
    if nn_df is None or nn_df.empty:
        out = df.copy()
        for c in NN_ALL_FEATURE_COLS:
            if c not in out.columns:
                out[c] = np.nan
        logger.info("%s NN merge skipped -> no NN rows, filled NaNs for %s cols", tag, len(NN_ALL_FEATURE_COLS))
        return out
    out = df.merge(nn_df, on="event_id", how="left")
    for c in NN_ALL_FEATURE_COLS:
        if c not in out.columns:
            out[c] = np.nan
    matched = out[NN_BASE_FEATURE_COLS[0]].notna().sum() if NN_BASE_FEATURE_COLS[0] in out.columns else 0
    logger.info("%s NN merge -> rows=%s matched=%s unmatched=%s match_rate=%.4f", tag, len(out), int(matched), int(len(out) - matched), float(matched / max(1, len(out))))
    return out


def load_customer_embeddings(embeddings_path: Optional[Path], logger: logging.Logger) -> pd.DataFrame:
    if embeddings_path is None:
        logger.info("Customer embedding bundle disabled.")
        return pd.DataFrame(columns=["customer_id"])
    embeddings_path = Path(embeddings_path)
    if not embeddings_path.exists():
        raise FileNotFoundError(f"Customer embeddings file not found: {embeddings_path}")
    df = pd.read_parquet(embeddings_path)
    if "customer_id" not in df.columns:
        raise ValueError("Customer embeddings parquet must contain customer_id")
    out = df.copy()
    out["customer_id"] = pd.to_numeric(out["customer_id"], errors="raise").astype(np.int64)
    feature_cols = []
    for c in out.columns:
        if c == "customer_id":
            continue
        new_c = c if str(c).startswith("cust_emb_") else f"cust_emb_{c}"
        if new_c != c:
            out = out.rename(columns={c: new_c})
        feature_cols.append(new_c)
    for c in feature_cols:
        out[c] = pd.to_numeric(out[c], errors="coerce").astype(np.float32)
    out = out.drop_duplicates(subset=["customer_id"], keep="last").reset_index(drop=True)
    logger.info("Loaded customer embeddings -> rows=%s dims=%s from %s", len(out), len(feature_cols), embeddings_path)
    return out[["customer_id", *feature_cols]]


def merge_customer_embeddings(df: pd.DataFrame, emb_df: pd.DataFrame, logger: logging.Logger, tag: str) -> pd.DataFrame:
    if df is None or df.empty:
        return df
    if emb_df is None or emb_df.empty:
        return df
    out = df.merge(emb_df, on="customer_id", how="left")
    emb_cols = [c for c in emb_df.columns if c != "customer_id"]
    matched = int(out[emb_cols[0]].notna().sum()) if emb_cols else 0
    logger.info("%s customer-embedding merge -> rows=%s matched=%s unmatched=%s", tag, len(out), matched, int(len(out) - matched))
    return out


def _rank_to_unit_interval(x: np.ndarray) -> np.ndarray:
    s = pd.Series(np.asarray(x, dtype=np.float64))
    if len(s) == 0:
        return np.asarray([], dtype=np.float32)
    return (s.rank(method="average", pct=True).to_numpy()).astype(np.float32)


def _feedback_feature_columns(feature_cols: Sequence[str], cat_cols: Sequence[str]) -> Tuple[List[str], List[str]]:
    feature_cols = list(feature_cols)
    cat_cols = list(cat_cols)
    fb_cols = list(dict.fromkeys([c for c in cat_cols if c in feature_cols] + [c for c in FEEDBACK_EXTRA_COLS if c in feature_cols]))
    fb_cat_cols = [c for c in cat_cols if c in fb_cols]
    return fb_cols, fb_cat_cols


def _fit_feedback_injection(
    cfg: RunConfig,
    logger: logging.Logger,
    train_df: pd.DataFrame,
    val_mask: np.ndarray,
    feature_cols: Sequence[str],
    cat_cols: Sequence[str],
    base_pred_val: np.ndarray,
    y_val: np.ndarray,
    val_start: pd.Timestamp,
) -> Optional[Dict[str, object]]:
    if not cfg.enable_feedback_injection:
        logger.info("Feedback injection disabled by config.")
        return None
    fb_feature_cols, fb_cat_cols = _feedback_feature_columns(feature_cols, cat_cols)
    if len(fb_feature_cols) < 8:
        logger.info("Feedback injection skipped: too few usable FB features (%s)", len(fb_feature_cols))
        return None

    tr_mask = ~val_mask
    X_tr = train_df.loc[tr_mask, fb_feature_cols]
    X_val = train_df.loc[val_mask, fb_feature_cols]
    y_tr = train_df.loc[tr_mask, "target_bin"].astype(np.int8).values
    y_val_local = np.asarray(y_val, dtype=np.int8)
    w_tr = make_weights(train_df.loc[tr_mask, "train_target_raw"].values, train_df.loc[tr_mask, "event_ts"].values, neg_sample_border=cfg.neg_sample_border, sample_weight_mult=train_df.loc[tr_mask, "sample_weight_mult"].values)
    w_val = make_weights(train_df.loc[val_mask, "train_target_raw"].values, train_df.loc[val_mask, "event_ts"].values, neg_sample_border=cfg.neg_sample_border, sample_weight_mult=train_df.loc[val_mask, "sample_weight_mult"].values)

    params_fb = {"iterations": 5000, "learning_rate": 0.05, "depth": 8, "l2_leaf_reg": 8.0, "od_wait": 250}
    fb_val_model, best_iter_fb, ap_fb_val, used_params_fb = fit_catboost_with_holdout(
        logger=logger,
        X_tr=X_tr, y_tr=y_tr, w_tr=w_tr,
        X_val=X_val, y_val=y_val_local, w_val=w_val,
        feature_cols=fb_feature_cols, cat_cols=fb_cat_cols, params_like_catboost=params_fb,
        random_seed=cfg.random_seed + 77, use_gpu=cfg.use_gpu, log_every=cfg.log_every, model_name="feedback",
    )

    val_pool = Pool(sanitize_categorical_matrix(X_val, fb_cat_cols), cat_features=fb_cat_cols, feature_names=fb_feature_cols)
    pred_fb_val = fb_val_model.predict(val_pool, prediction_type="RawFormulaVal")

    hist_custs = set(train_df.loc[(train_df["event_ts"] < val_start) & (train_df["train_target_raw"] != -1), "customer_id"].astype(np.int64).unique().tolist())
    val_customers = train_df.loc[val_mask, "customer_id"].astype(np.int64)
    val_has_hist = val_customers.isin(hist_custs).to_numpy()
    r_base = _rank_to_unit_interval(base_pred_val)
    r_fb = _rank_to_unit_interval(pred_fb_val)
    best_alpha = 0.0
    best_ap = average_precision_score(y_val_local, r_base)
    step = 0.05
    alpha_grid = np.round(np.arange(0.0, max(step, cfg.feedback_alpha_max) + 1e-9, step), 2)
    for alpha in alpha_grid:
        blend = r_base.copy()
        if val_has_hist.any() and alpha > 0:
            blend[val_has_hist] = (1.0 - alpha) * r_base[val_has_hist] + alpha * r_fb[val_has_hist]
        ap = average_precision_score(y_val_local, blend)
        logger.info("Feedback alpha=%.2f -> val PR-AUC=%.6f | has_hist=%s/%s", alpha, ap, int(val_has_hist.sum()), len(val_has_hist))
        if ap > best_ap:
            best_ap = float(ap)
            best_alpha = float(alpha)
    logger.info("Feedback model val PR-AUC=%.6f | best injection alpha=%.2f -> PR-AUC=%.6f", ap_fb_val, best_alpha, best_ap)
    return {
        "val_model": fb_val_model,
        "feature_cols": fb_feature_cols,
        "cat_cols": fb_cat_cols,
        "best_iter": int(best_iter_fb),
        "val_ap": float(ap_fb_val),
        "best_alpha": float(best_alpha),
        "best_blend_ap": float(best_ap),
        "used_params": used_params_fb,
        "val_has_hist_rate": float(val_has_hist.mean()) if len(val_has_hist) else 0.0,
        "val_pred": pred_fb_val.astype(np.float32),
        "val_has_hist": val_has_hist.astype(bool),
    }


def _apply_feedback_rank_injection(base_pred: np.ndarray, fb_pred: Optional[np.ndarray], has_hist_mask: np.ndarray, alpha: float) -> np.ndarray:
    base_rank = _rank_to_unit_interval(base_pred)
    if fb_pred is None or alpha <= 0:
        return base_rank
    fb_rank = _rank_to_unit_interval(fb_pred)
    out = base_rank.copy()
    if len(out) and has_hist_mask.any():
        out[has_hist_mask] = (1.0 - alpha) * out[has_hist_mask] + alpha * fb_rank[has_hist_mask]
    return out.astype(np.float32)


def _nn_consensus_available(pred_df: pd.DataFrame) -> bool:
    return all(c in pred_df.columns for c in NN_BASE_FEATURE_COLS) and pred_df[NN_BASE_FEATURE_COLS].notna().any().any()


def _apply_nn_pseudo_consensus(cfg: RunConfig, pred_df: pd.DataFrame, red_mask: pd.Series, yellow_mask: pd.Series, green_mask: pd.Series) -> Tuple[pd.Series, pd.Series, pd.Series]:
    if (not cfg.use_nn_pseudo_consensus) or (not _nn_consensus_available(pred_df)):
        return red_mask, yellow_mask, green_mask

    red_mask = red_mask & (pred_df["nn_final"] >= cfg.nn_pseudo_red_min) & (pred_df["nn_susp"] >= cfg.nn_pseudo_susp_red_min) & (pred_df["nn_ry"] >= cfg.nn_pseudo_ry_red_min)
    yellow_mask = yellow_mask & (pred_df["nn_susp"] >= cfg.nn_pseudo_yellow_susp_min) & (pred_df["nn_ry"] <= cfg.nn_pseudo_yellow_ry_max) & (pred_df["nn_final"] <= cfg.nn_pseudo_yellow_final_max)
    green_mask = green_mask & (pred_df["nn_final"] <= cfg.nn_pseudo_green_max) & (pred_df["nn_susp"] <= cfg.nn_pseudo_susp_green_max)
    return red_mask, yellow_mask, green_mask


def _augment_pseudo_pred_df_with_nn(pred_df: pd.DataFrame, nn_df: Optional[pd.DataFrame]) -> pd.DataFrame:
    out = pred_df.copy()
    if nn_df is not None and not nn_df.empty:
        out = out.merge(nn_df, on="event_id", how="left")
    for c in NN_ALL_FEATURE_COLS:
        if c not in out.columns:
            out[c] = np.nan
    return out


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
            ((pl.col("accept_language").cast(pl.Utf8).str.extract(r"(?i)([a-z]{2})", 1).str.to_lowercase().fill_null("na").hash(seed=29)) % pl.lit(2_147_483_647)).cast(pl.Int32).alias("accept_lang_code"),
            ((pl.col("browser_language").cast(pl.Utf8).str.extract(r"(?i)([a-z]{2})", 1).str.to_lowercase().fill_null("na").hash(seed=31)) % pl.lit(2_147_483_647)).cast(pl.Int32).alias("browser_lang_code"),
            pl.when(
                pl.col("accept_language").is_not_null() & pl.col("browser_language").is_not_null()
            ).then(
                (pl.col("accept_language").cast(pl.Utf8).str.extract(r"(?i)([a-z]{2})", 1).str.to_lowercase().fill_null("na")
                 != pl.col("browser_language").cast(pl.Utf8).str.extract(r"(?i)([a-z]{2})", 1).str.to_lowercase().fill_null("na")).cast(pl.Int8)
            ).otherwise(pl.lit(-1).cast(pl.Int8)).alias("lang_mismatch"),
        ])
        .drop([
            "event_dttm", "operaton_amt", "mcc_code", "battery", "device_system_version",
            "screen_size", "developer_tools", "compromised", "accept_language", "browser_language",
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
        ((pl.col("phone_voip_call_state") == 1) & (pl.col("web_rdp_connection") == 1)).cast(pl.Int8).alias("voip_rdp_combo"),
        (((pl.col("phone_voip_call_state") == 1) | (pl.col("web_rdp_connection") == 1) | (pl.col("developer_tools_i") == 1) | (pl.col("compromised_i") == 1)).cast(pl.Int8)).alias("any_risk_flag"),
        ((pl.col("developer_tools_i") == 1) & (pl.col("compromised_i") == 1)).cast(pl.Int8).alias("compromised_devtools"),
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
        pl.col("mcc_code_i").shift(1).over("customer_id").fill_null(-1).cast(pl.Int32).alias("prev_mcc_code_i"),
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
        pl.col("amt").abs().cum_sum().over(["customer_id", "event_date"]).alias("day_cum_amt_abs"),
        pl.col("amt").abs().cum_max().over(["customer_id", "event_date"]).alias("day_cum_abs_max"),
        pl.col("amt").cum_sum().over(["customer_id", "session_id"]).alias("session_cum_amt"),
        pl.col("event_epoch").cum_min().over(["customer_id", "session_id"]).cast(pl.Int64).alias("session_first_epoch"),
        pl.col("red_lbl_epoch").cum_max().over("customer_id").cast(pl.Int64).alias("red_cummax_epoch"),
        pl.col("yellow_lbl_epoch").cum_max().over("customer_id").cast(pl.Int64).alias("yellow_cummax_epoch"),
    ])

    df = df.with_columns([
        pl.col("red_cummax_epoch").shift(1).over("customer_id").fill_null(0).cast(pl.Int64).alias("prev_red_lbl_epoch"),
        pl.col("yellow_cummax_epoch").shift(1).over("customer_id").fill_null(0).cast(pl.Int64).alias("prev_yellow_lbl_epoch"),
        pl.col("cust_amt_cummax").shift(1).over("customer_id").fill_null(0.0).cast(pl.Float32).alias("cust_prev_amt_max"),
        pl.col("day_cum_abs_max").shift(1).over(["customer_id", "event_date"]).fill_null(0.0).cast(pl.Float32).alias("today_max_amount"),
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
        (pl.col("day_cum_amt_abs") - pl.col("amt").abs()).cast(pl.Float32).alias("today_total_amount"),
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
        pl.when(pl.col("events_before_today") > 0)
        .then(pl.col("amt").abs() / ((pl.col("today_total_amount") / pl.col("events_before_today")) + 1.0))
        .otherwise(pl.col("amt").abs())
        .cast(pl.Float32)
        .alias("today_amt_vs_daily_norm"),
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
    ])

    df = df.with_columns([
        (pl.col("event_id").cum_count().over(["customer_id", "device_streak_group"]) - 1).cast(pl.Int32).alias("device_streak_len"),
        (pl.col("event_id").cum_count().over(["customer_id", "timezone_streak_group"]) - 1).cast(pl.Int32).alias("timezone_streak_len"),
        (pl.col("event_id").cum_count().over(["customer_id", "os_streak_group"]) - 1).cast(pl.Int32).alias("os_streak_len"),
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
        ((pl.col("cust_prev_amt_mean_last_5").abs() + 1.0) / (pl.col("cust_prev_amt_mean_last_100").abs() + 1.0)).cast(pl.Float32).alias("amt_mean_last_5_to_last_100"),
        ((pl.col("cust_prev_neg_share_last_5") + 0.01) / (pl.col("cust_prev_neg_share_last_100") + 0.01)).cast(pl.Float32).alias("neg_share_last_5_to_last_100"),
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
            pl.when(pe.is_not_null() & ((pl.col("event_epoch") - pe) <= 900)).then(pl.lit(1)).otherwise(pl.lit(0))
            for pe in prev_epoch_hist_20
        ]).cast(pl.Int16).alias("cnt_15min"),
        pl.sum_horizontal([
            pl.when(pe.is_not_null() & ((pl.col("event_epoch") - pe) <= 3_600)).then(pl.lit(1)).otherwise(pl.lit(0))
            for pe in prev_epoch_hist_20
        ]).cast(pl.Int16).alias("cnt_1h"),
        pl.sum_horizontal([
            pl.when(pe.is_not_null() & ((pl.col("event_epoch") - pe) <= 21_600)).then(pl.lit(1)).otherwise(pl.lit(0))
            for pe in prev_epoch_hist_20
        ]).cast(pl.Int16).alias("cnt_6h"),
        pl.sum_horizontal([
            pl.when(pe.is_not_null() & ((pl.col("event_epoch") - pe) <= 900)).then(pa.fill_null(0.0)).otherwise(pl.lit(0.0))
            for pe, pa in zip(prev_epoch_hist_20, prev_abs_amt_hist_20)
        ]).cast(pl.Float32).alias("amt_sum_15min"),
        pl.sum_horizontal([
            pl.when(pe.is_not_null() & ((pl.col("event_epoch") - pe) <= 3_600)).then(pa.fill_null(0.0)).otherwise(pl.lit(0.0))
            for pe, pa in zip(prev_epoch_hist_20, prev_abs_amt_hist_20)
        ]).cast(pl.Float32).alias("amt_sum_1h"),
        pl.sum_horizontal([
            pl.when(pe.is_not_null() & ((pl.col("event_epoch") - pe) <= 21_600)).then(pa.fill_null(0.0)).otherwise(pl.lit(0.0))
            for pe, pa in zip(prev_epoch_hist_20, prev_abs_amt_hist_20)
        ]).cast(pl.Float32).alias("amt_sum_6h"),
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
        pl.when(pl.col("cust_prev_cnt_last_20") > 0).then(pl.col("unique_desc_last_20") / pl.col("cust_prev_cnt_last_20")).otherwise(0.0).cast(pl.Float32).alias("user_desc_entropy_last_20"),
        pl.when(pl.col("cust_prev_cnt_last_20") > 0).then(pl.col("unique_mcc_last_20") / pl.col("cust_prev_cnt_last_20")).otherwise(0.0).cast(pl.Float32).alias("user_mcc_entropy_last_20"),
        pl.when(pl.col("cust_prev_cnt_last_20") > 0).then(pl.col("__unique_subtype_last_20") / pl.col("cust_prev_cnt_last_20")).otherwise(0.0).cast(pl.Float32).alias("user_subtype_entropy_last_20"),
        pl.when(pl.col("cust_prev_cnt_last_20") > 0).then(pl.col("__unique_timezone_last_20") / pl.col("cust_prev_cnt_last_20")).otherwise(0.0).cast(pl.Float32).alias("user_timezone_entropy_last_20"),
        pl.when(pl.col("cust_prev_cnt_last_20") > 0).then(pl.col("unique_device_last_20") / pl.col("cust_prev_cnt_last_20")).otherwise(0.0).cast(pl.Float32).alias("user_device_entropy_last_20"),
        pl.when(pl.col("cnt_1h") > 0).then(pl.col("cnt_15min") / pl.col("cnt_1h")).otherwise(0.0).cast(pl.Float32).alias("burst_ratio_15m_1h"),
        pl.when(pl.col("cnt_6h") > 0).then(pl.col("cnt_1h") / pl.col("cnt_6h")).otherwise(0.0).cast(pl.Float32).alias("burst_ratio_1h_6h"),
        pl.when(pl.col("amt_sum_6h") > 0).then(pl.col("amt_sum_1h") / (pl.col("amt_sum_6h") + 1e-6)).otherwise(0.0).cast(pl.Float32).alias("spend_concentration_1h"),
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
        ((pl.col("changed_timezone_from_prev") == 1) & (pl.col("changed_device_from_prev") == 0) & (pl.col("sec_since_prev_event") >= 0) & (pl.col("sec_since_prev_event") <= 7_200)).cast(pl.Int8).alias("fast_timezone_change_same_device"),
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
    row_filter = pl.col("is_train_sample") if mode == "val_honest" else (pl.col("is_train_sample") | pl.col("is_test") | pl.col("is_pretest"))
    out_df = df.filter(row_filter).select(select_cols)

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
        "desc_amt_stats",
        "user_gap_stats",
        "same_desc_gap_stats",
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

    desc_amt_stats = _collect_compat(
        global_ref_lf.group_by("event_desc").agg([
            pl.mean("amt").cast(pl.Float32).alias("global_amt_mean_desc"),
            pl.std("amt").fill_null(0.0).cast(pl.Float32).alias("global_amt_std_desc"),
        ])
    )
    desc_amt_stats.write_parquet(paths["desc_amt_stats"], compression="zstd")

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

    del desc_freq, device_freq, mcc_freq, timezone_freq, desc_amt_stats, user_gap_stats, same_desc_gap_stats, cust_desc_rank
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
                .join(pl.scan_parquet(stat_paths["desc_amt_stats"]), on="event_desc", how="left")
                .join(pl.scan_parquet(stat_paths["user_gap_stats"]), on="customer_id", how="left")
                .join(pl.scan_parquet(stat_paths["same_desc_gap_stats"]), on=["customer_id", "event_desc"], how="left")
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
                    pl.col("global_amt_mean_desc").fill_null(0.0),
                    pl.col("global_amt_std_desc").fill_null(0.0),
                    pl.col("user_median_prev_gap").fill_null(0.0),
                    pl.col("user_same_desc_median_gap").fill_null(0.0),
                    pl.col("global_freq_customer_event_desc_rank").fill_null(0).cast(pl.Int32),
                ])
                .with_columns([
                    ((pl.col("share_prev_same_desc") - pl.col("global_freq_event_desc")).cast(pl.Float32)).alias("user_desc_rate_minus_global_desc_rate"),
                    ((pl.col("share_prev_same_mcc") - pl.col("global_freq_mcc")).cast(pl.Float32)).alias("user_mcc_rate_minus_global_mcc_rate"),
                    ((pl.col("share_prev_same_timezone") - pl.col("global_freq_timezone")).cast(pl.Float32)).alias("user_timezone_share_minus_global_timezone_share"),
                    ((pl.col("share_prev_same_device") - pl.col("global_freq_device_fp")).cast(pl.Float32)).alias("user_device_share_minus_global_device_share"),
                    ((pl.col("amt") - pl.col("global_amt_mean_desc")) / (pl.col("global_amt_std_desc") + 1.0)).cast(pl.Float32).alias("amt_zscore_within_desc_global"),
                    pl.when(pl.col("user_median_prev_gap") > 0).then(pl.col("sec_since_prev_event") / (pl.col("user_median_prev_gap") + 1.0)).otherwise(0.0).cast(pl.Float32).alias("sec_since_prev_to_user_median_gap"),
                    pl.when(pl.col("user_same_desc_median_gap") > 0).then(pl.col("sec_since_prev_same_desc") / (pl.col("user_same_desc_median_gap") + 1.0)).otherwise(0.0).cast(pl.Float32).alias("sec_since_prev_to_same_desc_gap"),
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
    nn_pretest_df: Optional[pd.DataFrame] = None,
    customer_emb_df: Optional[pd.DataFrame] = None,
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
        pre_df = _augment_pseudo_pred_df_with_nn(pre_df, nn_pretest_df)
        pre_df = merge_customer_embeddings(pre_df, customer_emb_df, logger, "pretest_score")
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
        pred_df = _augment_pseudo_pred_df_with_nn(pred_df, nn_pretest_df)
        pred_df.to_parquet(pred_chunks_dir / f"{bucket_file.stem}.parquet", index=False)

        red_mask = (pred_df["p_blend"] >= cfg.pseudo_red_min) & (pred_df["p_susp"] >= cfg.pseudo_susp_red_min) & (pred_df["p_rg"] >= cfg.pseudo_rg_red_min)
        yellow_mask = (
            (pred_df["p_susp"] >= cfg.pseudo_yellow_susp_min)
            & (pred_df["p_rg"] <= cfg.pseudo_rg_yellow_max)
            & (pred_df["p_blend"] <= cfg.pseudo_blend_yellow_max)
        )
        green_mask = (
            (pred_df["p_blend"] <= cfg.pseudo_green_max)
            & (pred_df["p_susp"] <= cfg.pseudo_susp_green_max)
        )
        red_mask, yellow_mask, green_mask = _apply_nn_pseudo_consensus(cfg, pred_df, red_mask, yellow_mask, green_mask)

        if red_mask.any():
            red_chunk = pred_df.loc[red_mask].copy()
            red_chunk["pseudo_conf"] = red_chunk["p_blend"] * red_chunk["p_susp"] * red_chunk["p_rg"]
            if _nn_consensus_available(red_chunk):
                red_chunk["pseudo_conf"] = red_chunk["pseudo_conf"] * (0.5 + 0.5 * red_chunk[["nn_final", "nn_susp", "nn_ry"]].mean(axis=1))
            red_keep = pd.concat([red_keep, red_chunk], ignore_index=True)
            red_keep = _finalize_top_candidates(red_keep, cfg.pseudo_max_red, ["pseudo_conf", "p_blend"], [False, False])

        taken_red = _event_id_set(red_keep)
        yellow_mask = yellow_mask & (~pred_df["event_id"].isin(taken_red))
        if yellow_mask.any():
            yellow_chunk = pred_df.loc[yellow_mask].copy()
            yellow_chunk["pseudo_conf"] = yellow_chunk["p_susp"] * (1.0 - yellow_chunk["p_rg"]) * (1.0 - yellow_chunk["p_blend"])
            if _nn_consensus_available(yellow_chunk):
                yellow_chunk["pseudo_conf"] = yellow_chunk["pseudo_conf"] * (0.5 + 0.5 * (yellow_chunk["nn_susp"] + (1.0 - yellow_chunk["nn_ry"]) + (1.0 - yellow_chunk["nn_final"])) / 3.0)
            yellow_keep = pd.concat([yellow_keep, yellow_chunk], ignore_index=True)
            yellow_keep = _finalize_top_candidates(yellow_keep, cfg.pseudo_max_yellow, ["pseudo_conf", "p_susp"], [False, False])

        taken_y = _event_id_set(red_keep) | _event_id_set(yellow_keep)
        green_mask = green_mask & (~pred_df["event_id"].isin(taken_y))
        if green_mask.any():
            green_chunk = pred_df.loc[green_mask].copy()
            green_chunk["pseudo_conf"] = (1.0 - green_chunk["p_blend"]) * (1.0 - green_chunk["p_susp"])
            if _nn_consensus_available(green_chunk):
                green_chunk["pseudo_conf"] = green_chunk["pseudo_conf"] * (0.5 + 0.5 * ((1.0 - green_chunk["nn_final"]) + (1.0 - green_chunk["nn_susp"])) / 2.0)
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
    nn_pretest_df: Optional[pd.DataFrame] = None,
    customer_emb_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    if pseudo_pred_df.empty:
        return pd.DataFrame()

    bucket_feature_cols = [c for c in feature_cols if c not in NN_ALL_FEATURE_COLS and not c.startswith("cust_emb_")]
    select_cols = list(dict.fromkeys(META_COLS + bucket_feature_cols + ["customer_id"]))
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
    pseudo_features = _augment_pseudo_pred_df_with_nn(pseudo_features, nn_pretest_df)
    pseudo_features = merge_customer_embeddings(pseudo_features, customer_emb_df, logger, "pseudo_pretest")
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

    nn_bundle = load_nn_feature_bundle(cfg.nn_data_dir, logger)
    customer_emb_df = load_customer_embeddings(cfg.customer_embeddings_path, logger)
    nn_train_oof_df = nn_bundle.get("train_oof", pd.DataFrame(columns=["event_id", *NN_ALL_FEATURE_COLS]))
    nn_train_full_debug_df = nn_bundle.get("train_full_debug", pd.DataFrame(columns=["event_id", *NN_ALL_FEATURE_COLS]))
    nn_pretest_df = nn_bundle.get("pretest", pd.DataFrame(columns=["event_id", *NN_ALL_FEATURE_COLS]))
    nn_test_df = nn_bundle.get("test", pd.DataFrame(columns=["event_id", *NN_ALL_FEATURE_COLS]))

    if cfg.nn_data_dir is not None and nn_train_oof_df.empty:
        raise RuntimeError(
            "NN data dir is provided, but honest train OOF predictions were not found. "
            "CatBoost stacking on train must use NN OOF only."
        )
    if cfg.nn_data_dir is not None and not nn_train_full_debug_df.empty:
        logger.info(
            "NN full-train debug predictions detected -> shape=%s. They will be IGNORED for CatBoost train rows; only NN OOF is used on train to avoid leakage.",
            nn_train_full_debug_df.shape,
        )
    if cfg.nn_data_dir is not None and nn_test_df.empty:
        logger.warning("NN test predictions are missing. Test rows will receive NaN NN features.")
    if cfg.nn_data_dir is not None and nn_pretest_df.empty:
        logger.warning("NN pretest predictions are missing. NN pseudo-consensus will be effectively disabled.")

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
    train_val_df = merge_nn_features(train_val_df, nn_train_oof_df, logger, "train_val_honest")
    train_val_df = merge_customer_embeddings(train_val_df, customer_emb_df, logger, "train_val_honest")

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

    train_full_df = merge_nn_features(train_full_df, nn_train_oof_df, logger, "train_full_oof")
    test_df = merge_nn_features(test_df, nn_test_df, logger, "test")
    train_full_df = merge_customer_embeddings(train_full_df, customer_emb_df, logger, "train_full")
    test_df = merge_customer_embeddings(test_df, customer_emb_df, logger, "test")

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
            nn_pretest_df=nn_pretest_df,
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
                nn_pretest_df=nn_pretest_df,
                customer_emb_df=customer_emb_df,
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

    feedback_full_model = None
    fb_feature_cols_final: List[str] = []
    fb_cat_cols_final: List[str] = []
    if feedback_artifact is not None and cfg.enable_feedback_injection:
        fb_feature_cols_final, fb_cat_cols_final = _feedback_feature_columns(base_feature_cols, cat_cols)
        if len(fb_feature_cols_final) >= 8:
            logger.info("Refit full feedback model on true train sample...")
            feedback_full_model = refit_full_catboost(
                train_full_df[fb_feature_cols_final],
                y_main_full,
                w_main_full,
                fb_feature_cols_final,
                fb_cat_cols_final,
                feedback_artifact["used_params"],
                int(feedback_artifact["best_iter"]),
            )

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
        "nn_data_dir": str(cfg.nn_data_dir) if cfg.nn_data_dir is not None else None,
        "nn_features_enabled": bool(cfg.nn_data_dir),
        "customer_embeddings_path": str(cfg.customer_embeddings_path) if cfg.customer_embeddings_path is not None else None,
        "customer_embeddings_enabled": bool(cfg.customer_embeddings_path),
        "nn_train_source": "oof_only",
        "nn_pseudo_consensus": bool(cfg.use_nn_pseudo_consensus),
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
        "feedback_injection": {
            "enabled": bool(feedback_artifact is not None and cfg.enable_feedback_injection),
            "best_alpha": None if feedback_artifact is None else float(feedback_artifact["best_alpha"]),
            "val_ap_feedback_model": None if feedback_artifact is None else float(feedback_artifact["val_ap"]),
            "val_ap_rank_injected": None if feedback_artifact is None else float(feedback_artifact["best_blend_ap"]),
            "best_iter": None if feedback_artifact is None else int(feedback_artifact["best_iter"]),
            "n_features": 0 if feedback_artifact is None else len(feedback_artifact["feature_cols"]),
            "feature_cols": [] if feedback_artifact is None else feedback_artifact["feature_cols"],
            "val_has_hist_rate": 0.0 if feedback_artifact is None else float(feedback_artifact["val_has_hist_rate"]),
        },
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


# =========================
# V6 overrides: NN-aware meta blender and stricter pseudo consensus
# =========================
NN_SOURCE_FINAL_COLS = [f"{c}_src_final" for c in NN_BASE_FEATURE_COLS]
NN_SOURCE_CV_COLS = [f"{c}_src_cv" for c in NN_BASE_FEATURE_COLS]
NN_DISAGREE_COLS = [f"{c}_disagree" for c in NN_BASE_FEATURE_COLS]
NN_EXTRA_FEATURE_COLS = NN_SOURCE_FINAL_COLS + NN_SOURCE_CV_COLS + NN_DISAGREE_COLS + ["nn_consensus_mean", "nn_consensus_min"]
NN_MERGE_COLS = NN_ALL_FEATURE_COLS + NN_EXTRA_FEATURE_COLS
META_REGIME_CANDIDATES = [
    "is_night", "is_weekend", "hour", "weekday", "month",
    "is_new_device_for_user", "is_new_timezone_for_user", "is_new_os_for_user",
    "battery_missing_now", "screen_missing_now", "os_version_missing_now",
    "device_fields_missing_cnt", "same_device_but_timezone_new",
    "device_changed_but_session_same", "timezone_changed_but_device_same",
    "fast_timezone_change_same_device", "same_desc_but_amt_zscore_high", "telemetry_available_any",
    "amt_zscore_user", "burst_events_30m", "red_lbl_cnt_7d",
    "cnt_15min", "cnt_1h", "today_amt_vs_daily_norm", "lang_mismatch", "any_risk_flag",
    "week_index_from_2025_06_01", "channel_indicator_sub_type",
]


def _empty_nn_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=["event_id", *NN_MERGE_COLS])


def _standardize_nn_prediction_frame_v6(df: Optional[pd.DataFrame]) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=["event_id", *NN_BASE_FEATURE_COLS])
    out = df.copy()
    rename_map = {
        "predict": "nn_final",
        "predict_final": "nn_final",
        "predict_red_main": "nn_red",
        "predict_suspicious": "nn_susp",
        "predict_red_given_suspicious": "nn_ry",
    }
    for src, dst in rename_map.items():
        if src in out.columns and dst not in out.columns:
            out[dst] = out[src]
    keep = ["event_id"] + [c for c in NN_BASE_FEATURE_COLS if c in out.columns]
    out = out[keep].copy()
    if "event_id" not in out.columns:
        raise ValueError("NN prediction frame must contain event_id")
    out["event_id"] = pd.to_numeric(out["event_id"], errors="raise").astype(np.int64)
    for c in NN_BASE_FEATURE_COLS:
        if c not in out.columns:
            out[c] = np.nan
        out[c] = pd.to_numeric(out[c], errors="coerce").astype(np.float32)
    out = out.drop_duplicates(subset=["event_id"], keep="last").reset_index(drop=True)
    return out[["event_id", *NN_BASE_FEATURE_COLS]]


def _add_nn_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in NN_BASE_FEATURE_COLS:
        if c not in out.columns:
            out[c] = np.nan
        out[c] = pd.to_numeric(out[c], errors="coerce").astype(np.float32)
    out["nn_prod"] = (out["nn_susp"] * out["nn_ry"]).astype(np.float32)
    out["nn_red_minus_susp"] = (out["nn_red"] - out["nn_susp"]).astype(np.float32)
    out["nn_final_margin"] = np.abs(out["nn_final"] - 0.5).astype(np.float32)
    return out


def _prefix_nn_source_columns(df: pd.DataFrame, suffix: str) -> pd.DataFrame:
    if df is None or df.empty:
        cols = ["event_id"] + [f"{c}_{suffix}" for c in NN_BASE_FEATURE_COLS]
        return pd.DataFrame(columns=cols)
    out = df[["event_id", *NN_BASE_FEATURE_COLS]].copy()
    return out.rename(columns={c: f"{c}_{suffix}" for c in NN_BASE_FEATURE_COLS})


def _combine_nn_sources(primary_df: Optional[pd.DataFrame], secondary_df: Optional[pd.DataFrame]) -> pd.DataFrame:
    primary = _standardize_nn_prediction_frame_v6(primary_df)
    secondary = _standardize_nn_prediction_frame_v6(secondary_df)
    if primary.empty and secondary.empty:
        return _empty_nn_frame()

    merged = pd.merge(
        _prefix_nn_source_columns(primary, "src_final"),
        _prefix_nn_source_columns(secondary, "src_cv"),
        on="event_id",
        how="outer",
    )
    out = pd.DataFrame({"event_id": merged["event_id"].astype(np.int64)})
    for c in NN_BASE_FEATURE_COLS:
        a = pd.to_numeric(merged.get(f"{c}_src_final"), errors="coerce")
        b = pd.to_numeric(merged.get(f"{c}_src_cv"), errors="coerce")
        vals = pd.concat([a, b], axis=1)
        out[c] = vals.mean(axis=1, skipna=True).astype(np.float32)
        out[f"{c}_src_final"] = a.astype(np.float32)
        out[f"{c}_src_cv"] = b.astype(np.float32)
        out[f"{c}_disagree"] = np.abs(a - b).astype(np.float32)
    out = _add_nn_derived_features(out)
    consensus_cols = [c for c in ["nn_final", "nn_susp", "nn_ry"] if c in out.columns]
    if consensus_cols:
        out["nn_consensus_mean"] = out[consensus_cols].mean(axis=1).astype(np.float32)
        out["nn_consensus_min"] = out[consensus_cols].min(axis=1).astype(np.float32)
    else:
        out["nn_consensus_mean"] = np.nan
        out["nn_consensus_min"] = np.nan
    out = out.drop_duplicates(subset=["event_id"], keep="last").reset_index(drop=True)
    for c in NN_MERGE_COLS:
        if c not in out.columns:
            out[c] = np.nan
    return out[["event_id", *NN_MERGE_COLS]]


def _read_first_existing_parquet(base_dir: Path, candidates: Sequence[str]) -> Optional[pd.DataFrame]:
    for name in candidates:
        path = base_dir / name
        if path.exists():
            return pd.read_parquet(path)
    return None


def load_nn_feature_bundle(nn_data_dir: Optional[Path], logger: logging.Logger) -> Dict[str, pd.DataFrame]:
    bundle: Dict[str, pd.DataFrame] = {}
    if nn_data_dir is None:
        logger.info("NN feature bundle disabled.")
        return bundle

    nn_data_dir = Path(nn_data_dir)
    if not nn_data_dir.exists():
        raise FileNotFoundError(f"NN data dir not found: {nn_data_dir}")

    train_oof_df = _read_first_existing_parquet(nn_data_dir, ["nn_train_oof.parquet", "oof_predictions.parquet"])
    train_full_debug_df = _read_first_existing_parquet(nn_data_dir, ["nn_train_final_model.parquet"])
    train_cv_debug_df = _read_first_existing_parquet(nn_data_dir, ["nn_train_cv_ensemble.parquet"])
    pre_final_df = _read_first_existing_parquet(nn_data_dir, ["nn_pretest_final_model.parquet"])
    pre_cv_df = _read_first_existing_parquet(nn_data_dir, ["nn_pretest_cv_ensemble.parquet"])
    test_final_df = _read_first_existing_parquet(nn_data_dir, ["nn_test_final_model.parquet", "test_predictions_final_model.parquet"])
    test_cv_df = _read_first_existing_parquet(nn_data_dir, ["nn_test_cv_ensemble.parquet", "test_predictions_cv_ensemble.parquet"])

    bundle["train_oof"] = _combine_nn_sources(train_oof_df, None)
    bundle["train_full_debug"] = _combine_nn_sources(train_full_debug_df, train_cv_debug_df)
    bundle["pretest"] = _combine_nn_sources(pre_final_df, pre_cv_df)
    bundle["test"] = _combine_nn_sources(test_final_df, test_cv_df)

    for key, df in bundle.items():
        logger.info("Loaded NN split=%s -> shape=%s | nonnull_nn_final=%s", key, df.shape, int(df["nn_final"].notna().sum()) if (not df.empty and "nn_final" in df.columns) else 0)
    return bundle


def merge_nn_features(df: pd.DataFrame, nn_df: pd.DataFrame, logger: logging.Logger, tag: str) -> pd.DataFrame:
    if df is None or df.empty:
        return df
    if nn_df is None or nn_df.empty:
        out = df.copy()
        for c in NN_MERGE_COLS:
            if c not in out.columns:
                out[c] = np.nan
        logger.info("%s NN merge skipped -> no NN rows, filled NaNs for %s cols", tag, len(NN_MERGE_COLS))
        return out
    out = df.merge(nn_df, on="event_id", how="left")
    for c in NN_MERGE_COLS:
        if c not in out.columns:
            out[c] = np.nan
    matched = out["nn_final"].notna().sum() if "nn_final" in out.columns else 0
    logger.info("%s NN merge -> rows=%s matched=%s unmatched=%s match_rate=%.4f", tag, len(out), int(matched), int(len(out) - matched), float(matched / max(1, len(out))))
    return out


def load_customer_embeddings(embeddings_path: Optional[Path], logger: logging.Logger) -> pd.DataFrame:
    if embeddings_path is None:
        logger.info("Customer embedding bundle disabled.")
        return pd.DataFrame(columns=["customer_id"])
    embeddings_path = Path(embeddings_path)
    if not embeddings_path.exists():
        raise FileNotFoundError(f"Customer embeddings file not found: {embeddings_path}")
    df = pd.read_parquet(embeddings_path)
    if "customer_id" not in df.columns:
        raise ValueError("Customer embeddings parquet must contain customer_id")
    out = df.copy()
    out["customer_id"] = pd.to_numeric(out["customer_id"], errors="raise").astype(np.int64)
    feature_cols = []
    for c in out.columns:
        if c == "customer_id":
            continue
        new_c = c if str(c).startswith("cust_emb_") else f"cust_emb_{c}"
        if new_c != c:
            out = out.rename(columns={c: new_c})
        feature_cols.append(new_c)
    for c in feature_cols:
        out[c] = pd.to_numeric(out[c], errors="coerce").astype(np.float32)
    out = out.drop_duplicates(subset=["customer_id"], keep="last").reset_index(drop=True)
    logger.info("Loaded customer embeddings -> rows=%s dims=%s from %s", len(out), len(feature_cols), embeddings_path)
    return out[["customer_id", *feature_cols]]


def merge_customer_embeddings(df: pd.DataFrame, emb_df: pd.DataFrame, logger: logging.Logger, tag: str) -> pd.DataFrame:
    if df is None or df.empty:
        return df
    if emb_df is None or emb_df.empty:
        return df
    out = df.merge(emb_df, on="customer_id", how="left")
    emb_cols = [c for c in emb_df.columns if c != "customer_id"]
    matched = int(out[emb_cols[0]].notna().sum()) if emb_cols else 0
    logger.info("%s customer-embedding merge -> rows=%s matched=%s unmatched=%s", tag, len(out), matched, int(len(out) - matched))
    return out


def _rank_to_unit_interval(x: np.ndarray) -> np.ndarray:
    s = pd.Series(np.asarray(x, dtype=np.float64))
    if len(s) == 0:
        return np.asarray([], dtype=np.float32)
    return (s.rank(method="average", pct=True).to_numpy()).astype(np.float32)


def _feedback_feature_columns(feature_cols: Sequence[str], cat_cols: Sequence[str]) -> Tuple[List[str], List[str]]:
    feature_cols = list(feature_cols)
    cat_cols = list(cat_cols)
    fb_cols = list(dict.fromkeys([c for c in cat_cols if c in feature_cols] + [c for c in FEEDBACK_EXTRA_COLS if c in feature_cols]))
    fb_cat_cols = [c for c in cat_cols if c in fb_cols]
    return fb_cols, fb_cat_cols


def _fit_feedback_injection(
    cfg: RunConfig,
    logger: logging.Logger,
    train_df: pd.DataFrame,
    val_mask: np.ndarray,
    feature_cols: Sequence[str],
    cat_cols: Sequence[str],
    base_pred_val: np.ndarray,
    y_val: np.ndarray,
    val_start: pd.Timestamp,
) -> Optional[Dict[str, object]]:
    if not cfg.enable_feedback_injection:
        logger.info("Feedback injection disabled by config.")
        return None
    fb_feature_cols, fb_cat_cols = _feedback_feature_columns(feature_cols, cat_cols)
    if len(fb_feature_cols) < 8:
        logger.info("Feedback injection skipped: too few usable FB features (%s)", len(fb_feature_cols))
        return None

    tr_mask = ~val_mask
    X_tr = train_df.loc[tr_mask, fb_feature_cols]
    X_val = train_df.loc[val_mask, fb_feature_cols]
    y_tr = train_df.loc[tr_mask, "target_bin"].astype(np.int8).values
    y_val_local = np.asarray(y_val, dtype=np.int8)
    w_tr = make_weights(train_df.loc[tr_mask, "train_target_raw"].values, train_df.loc[tr_mask, "event_ts"].values, neg_sample_border=cfg.neg_sample_border, sample_weight_mult=train_df.loc[tr_mask, "sample_weight_mult"].values)
    w_val = make_weights(train_df.loc[val_mask, "train_target_raw"].values, train_df.loc[val_mask, "event_ts"].values, neg_sample_border=cfg.neg_sample_border, sample_weight_mult=train_df.loc[val_mask, "sample_weight_mult"].values)

    params_fb = {"iterations": 5000, "learning_rate": 0.05, "depth": 8, "l2_leaf_reg": 8.0, "od_wait": 250}
    fb_val_model, best_iter_fb, ap_fb_val, used_params_fb = fit_catboost_with_holdout(
        logger=logger,
        X_tr=X_tr, y_tr=y_tr, w_tr=w_tr,
        X_val=X_val, y_val=y_val_local, w_val=w_val,
        feature_cols=fb_feature_cols, cat_cols=fb_cat_cols, params_like_catboost=params_fb,
        random_seed=cfg.random_seed + 77, use_gpu=cfg.use_gpu, log_every=cfg.log_every, model_name="feedback",
    )

    val_pool = Pool(sanitize_categorical_matrix(X_val, fb_cat_cols), cat_features=fb_cat_cols, feature_names=fb_feature_cols)
    pred_fb_val = fb_val_model.predict(val_pool, prediction_type="RawFormulaVal")

    hist_custs = set(train_df.loc[(train_df["event_ts"] < val_start) & (train_df["train_target_raw"] != -1), "customer_id"].astype(np.int64).unique().tolist())
    val_customers = train_df.loc[val_mask, "customer_id"].astype(np.int64)
    val_has_hist = val_customers.isin(hist_custs).to_numpy()
    r_base = _rank_to_unit_interval(base_pred_val)
    r_fb = _rank_to_unit_interval(pred_fb_val)
    best_alpha = 0.0
    best_ap = average_precision_score(y_val_local, r_base)
    step = 0.05
    alpha_grid = np.round(np.arange(0.0, max(step, cfg.feedback_alpha_max) + 1e-9, step), 2)
    for alpha in alpha_grid:
        blend = r_base.copy()
        if val_has_hist.any() and alpha > 0:
            blend[val_has_hist] = (1.0 - alpha) * r_base[val_has_hist] + alpha * r_fb[val_has_hist]
        ap = average_precision_score(y_val_local, blend)
        logger.info("Feedback alpha=%.2f -> val PR-AUC=%.6f | has_hist=%s/%s", alpha, ap, int(val_has_hist.sum()), len(val_has_hist))
        if ap > best_ap:
            best_ap = float(ap)
            best_alpha = float(alpha)
    logger.info("Feedback model val PR-AUC=%.6f | best injection alpha=%.2f -> PR-AUC=%.6f", ap_fb_val, best_alpha, best_ap)
    return {
        "val_model": fb_val_model,
        "feature_cols": fb_feature_cols,
        "cat_cols": fb_cat_cols,
        "best_iter": int(best_iter_fb),
        "val_ap": float(ap_fb_val),
        "best_alpha": float(best_alpha),
        "best_blend_ap": float(best_ap),
        "used_params": used_params_fb,
        "val_has_hist_rate": float(val_has_hist.mean()) if len(val_has_hist) else 0.0,
        "val_pred": pred_fb_val.astype(np.float32),
        "val_has_hist": val_has_hist.astype(bool),
    }


def _apply_feedback_rank_injection(base_pred: np.ndarray, fb_pred: Optional[np.ndarray], has_hist_mask: np.ndarray, alpha: float) -> np.ndarray:
    base_rank = _rank_to_unit_interval(base_pred)
    if fb_pred is None or alpha <= 0:
        return base_rank
    fb_rank = _rank_to_unit_interval(fb_pred)
    out = base_rank.copy()
    if len(out) and has_hist_mask.any():
        out[has_hist_mask] = (1.0 - alpha) * out[has_hist_mask] + alpha * fb_rank[has_hist_mask]
    return out.astype(np.float32)


def _nn_consensus_available(pred_df: pd.DataFrame) -> bool:
    return all(c in pred_df.columns for c in NN_BASE_FEATURE_COLS) and pred_df[NN_BASE_FEATURE_COLS].notna().any().any()


def _apply_nn_pseudo_consensus(cfg: RunConfig, pred_df: pd.DataFrame, red_mask: pd.Series, yellow_mask: pd.Series, green_mask: pd.Series) -> Tuple[pd.Series, pd.Series, pd.Series]:
    if (not cfg.use_nn_pseudo_consensus) or (not _nn_consensus_available(pred_df)):
        return red_mask, yellow_mask, green_mask

    red_mask = red_mask & (pred_df["nn_final"] >= cfg.nn_pseudo_red_min) & (pred_df["nn_susp"] >= cfg.nn_pseudo_susp_red_min) & (pred_df["nn_ry"] >= cfg.nn_pseudo_ry_red_min)
    yellow_mask = yellow_mask & (pred_df["nn_susp"] >= cfg.nn_pseudo_yellow_susp_min) & (pred_df["nn_ry"] <= cfg.nn_pseudo_yellow_ry_max) & (pred_df["nn_final"] <= cfg.nn_pseudo_yellow_final_max)
    green_mask = green_mask & (pred_df["nn_final"] <= cfg.nn_pseudo_green_max) & (pred_df["nn_susp"] <= cfg.nn_pseudo_susp_green_max)

    max_disagree = float(getattr(cfg, "nn_pseudo_disagree_max", 0.22))
    if all(c in pred_df.columns for c in ["nn_final_disagree", "nn_susp_disagree", "nn_ry_disagree"]):
        red_mask = red_mask & pred_df["nn_final_disagree"].fillna(0.0).le(max_disagree) & pred_df["nn_susp_disagree"].fillna(0.0).le(max_disagree) & pred_df["nn_ry_disagree"].fillna(0.0).le(max_disagree)
        yellow_mask = yellow_mask & pred_df["nn_susp_disagree"].fillna(0.0).le(max_disagree) & pred_df["nn_ry_disagree"].fillna(0.0).le(max_disagree)
        green_mask = green_mask & pred_df["nn_final_disagree"].fillna(0.0).le(max_disagree) & pred_df["nn_susp_disagree"].fillna(0.0).le(max_disagree)
    return red_mask, yellow_mask, green_mask


def _augment_pseudo_pred_df_with_nn(pred_df: pd.DataFrame, nn_df: Optional[pd.DataFrame]) -> pd.DataFrame:
    out = pred_df.copy()
    if nn_df is not None and not nn_df.empty:
        out = out.merge(nn_df, on="event_id", how="left")
    for c in NN_MERGE_COLS:
        if c not in out.columns:
            out[c] = np.nan
    return out


def _select_meta_feature_cols(df: pd.DataFrame) -> List[str]:
    candidate_cols = [
        "raw_main", "raw_recent", "raw_susp", "raw_rg", "raw_prod",
        "p_main", "p_recent", "p_susp", "p_rg", "p_prod",
        *NN_ALL_FEATURE_COLS,
        *META_REGIME_CANDIDATES,
    ]
    cols = [c for c in candidate_cols if c in df.columns]
    return list(dict.fromkeys(cols))


def _prepare_meta_matrix(df: pd.DataFrame, feature_cols: List[str], medians: Optional[pd.Series] = None) -> Tuple[pd.DataFrame, pd.Series]:
    X = df[feature_cols].copy()
    for c in feature_cols:
        X[c] = pd.to_numeric(X[c], errors="coerce").astype(np.float32)
    if medians is None:
        medians = X.median(numeric_only=True)
    X = X.fillna(medians)
    return X, medians


def _fit_meta_blender(
    cfg: RunConfig,
    logger: logging.Logger,
    meta_df: pd.DataFrame,
    y: np.ndarray,
    static_raw: np.ndarray,
) -> Optional[Dict[str, object]]:
    if meta_df is None or meta_df.empty:
        return None
    meta_df = meta_df.copy().reset_index(drop=True)
    feature_cols = _select_meta_feature_cols(meta_df)
    if len(feature_cols) < 4:
        logger.info("Meta blender skipped: too few usable features (%s)", len(feature_cols))
        return None

    order = np.argsort(pd.to_datetime(meta_df["event_ts"]).values) if "event_ts" in meta_df.columns else np.arange(len(meta_df))
    meta_df = meta_df.iloc[order].reset_index(drop=True)
    y_sorted = np.asarray(y, dtype=np.int8)[order]
    static_sorted = np.asarray(static_raw, dtype=np.float32)[order]

    split_idx = int(len(meta_df) * 0.60)
    split_idx = min(max(split_idx, 5000), max(len(meta_df) - 2000, 1)) if len(meta_df) > 8000 else max(len(meta_df) // 2, 1)
    tr_idx = np.arange(split_idx)
    va_idx = np.arange(split_idx, len(meta_df))
    if len(va_idx) == 0 or len(np.unique(y_sorted[tr_idx])) < 2 or len(np.unique(y_sorted[va_idx])) < 2:
        logger.info("Meta blender skipped: unstable split or single-class partition.")
        return None

    X_tr, medians = _prepare_meta_matrix(meta_df.iloc[tr_idx], feature_cols)
    X_va, _ = _prepare_meta_matrix(meta_df.iloc[va_idx], feature_cols, medians=medians)
    y_tr = y_sorted[tr_idx]
    y_va = y_sorted[va_idx]
    static_ap = average_precision_score(y_va, static_sorted[va_idx])

    params = {
        "loss_function": "Logloss",
        "eval_metric": "AUC",
        "iterations": 1200,
        "learning_rate": 0.03,
        "depth": 4,
        "l2_leaf_reg": 12.0,
        "od_type": "Iter",
        "od_wait": 100,
        "random_seed": int(cfg.random_seed) + 1337,
        "allow_writing_files": False,
        "verbose": int(cfg.log_every),
        "metric_period": int(cfg.log_every),
        "use_best_model": True,
        "task_type": "CPU",
        "thread_count": max(1, (os.cpu_count() or 4) - 1),
    }
    model = CatBoostClassifier(**params)
    model.fit(Pool(X_tr, label=y_tr, feature_names=feature_cols), eval_set=Pool(X_va, label=y_va, feature_names=feature_cols), use_best_model=True)
    raw_va = model.predict(Pool(X_va, feature_names=feature_cols), prediction_type="RawFormulaVal")
    meta_ap = average_precision_score(y_va, raw_va)
    best_iter = model.get_best_iteration()
    best_iter = int(best_iter) + 1 if best_iter is not None and best_iter > 0 else int(params["iterations"])

    if meta_ap <= static_ap + 1e-4:
        logger.info("Meta blender rejected: eval_ap=%.6f <= static_ap=%.6f", meta_ap, static_ap)
        return None

    X_full, medians_full = _prepare_meta_matrix(meta_df, feature_cols)
    model_full = CatBoostClassifier(**{**params, "iterations": best_iter, "use_best_model": False})
    model_full.fit(Pool(X_full, label=y_sorted, feature_names=feature_cols))
    logger.info("Meta blender accepted: eval_ap=%.6f > static_ap=%.6f | features=%s | best_iter=%s", meta_ap, static_ap, len(feature_cols), best_iter)
    return {
        "model": model_full,
        "feature_cols": feature_cols,
        "medians": medians_full,
        "eval_ap": float(meta_ap),
        "baseline_ap": float(static_ap),
        "best_iter": int(best_iter),
    }


def _predict_meta_raw(meta_artifact: Optional[Dict[str, object]], pred_df: pd.DataFrame) -> Optional[np.ndarray]:
    if not meta_artifact:
        return None
    feature_cols = meta_artifact["feature_cols"]
    medians = meta_artifact["medians"]
    X_meta, _ = _prepare_meta_matrix(pred_df, feature_cols, medians=medians)
    model = meta_artifact["model"]
    raw = model.predict(Pool(X_meta, feature_names=feature_cols), prediction_type="RawFormulaVal")
    return np.asarray(raw, dtype=np.float32)


def _apply_group_fraction_cap(df: pd.DataFrame, max_total: int, group_col: str = "week_index_from_2025_06_01", max_frac: float = 0.22) -> pd.DataFrame:
    if df is None or df.empty or group_col not in df.columns or max_total <= 0:
        return df.head(max_total).copy() if df is not None else df
    df = df.copy().sort_values(["pseudo_conf", "p_blend"], ascending=[False, False]).reset_index(drop=True)
    group_vals = df[group_col].fillna(-1).tolist()
    per_group_cap = max(1, int(np.ceil(max_total * max_frac)))
    counts = {}
    selected_idx = []
    for idx, g in enumerate(group_vals):
        cnt = counts.get(g, 0)
        if cnt >= per_group_cap:
            continue
        selected_idx.append(idx)
        counts[g] = cnt + 1
        if len(selected_idx) >= max_total:
            break
    if len(selected_idx) < min(max_total, len(df)):
        already = set(selected_idx)
        for idx in range(len(df)):
            if idx in already:
                continue
            selected_idx.append(idx)
            if len(selected_idx) >= max_total:
                break
    return df.iloc[selected_idx].copy().reset_index(drop=True)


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
    nn_pretest_df: Optional[pd.DataFrame] = None,
    meta_artifact: Optional[Dict[str, object]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    pred_chunks_dir = cfg.output_dir / "pretest_prediction_chunks"
    if pred_chunks_dir.exists():
        shutil.rmtree(pred_chunks_dir, ignore_errors=True)
    pred_chunks_dir.mkdir(parents=True, exist_ok=True)

    keep_cols = [
        "event_id", "customer_id", "event_ts", "week_index_from_2025_06_01",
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

    bucket_files = _iter_bucket_files(full_bucket_dirs)
    logger.info("Scoring pretest bucket-wise over %s enriched bucket files...", len(bucket_files))
    w_m, w_r, w_p = blend_weights

    for i, bucket_file in enumerate(bucket_files, start=1):
        pre_pl = _collect_compat(pl.scan_parquet(bucket_file).filter(pl.col("is_pretest")))
        if pre_pl.height == 0:
            continue
        pre_df = pre_pl.to_pandas()
        del pre_pl
        gc.collect()

        pre_df["event_ts"] = pd.to_datetime(pre_df["event_ts"])
        pre_df = _augment_pseudo_pred_df_with_nn(pre_df, nn_pretest_df)
        pre_df = merge_customer_embeddings(pre_df, customer_emb_df, logger, "pretest_score")
        pre_df = preprocess_extra_frame(pre_df, feature_cols=feature_cols, cat_cols=cat_cols, medians=medians)

        X_pre = sanitize_categorical_matrix(pre_df[feature_cols], cat_cols)
        pre_pool = Pool(X_pre, cat_features=cat_cols, feature_names=feature_cols)
        raw_main = model_main.predict(pre_pool, prediction_type="RawFormulaVal")
        raw_recent = model_recent.predict(pre_pool, prediction_type="RawFormulaVal")
        raw_susp = model_susp.predict(pre_pool, prediction_type="RawFormulaVal")
        raw_rg = model_rg.predict(pre_pool, prediction_type="RawFormulaVal")
        raw_prod = _logit(_sigmoid(raw_susp) * _sigmoid(raw_rg))
        raw_blend_static = w_m * raw_main + w_r * raw_recent + w_p * raw_prod

        pred_df = pd.DataFrame({
            "event_id": pre_df["event_id"].values,
            "customer_id": pre_df["customer_id"].values,
            "event_ts": pre_df["event_ts"].values,
            "week_index_from_2025_06_01": pre_df["week_index_from_2025_06_01"].values if "week_index_from_2025_06_01" in pre_df.columns else np.nan,
            "raw_main": raw_main,
            "raw_recent": raw_recent,
            "raw_susp": raw_susp,
            "raw_rg": raw_rg,
            "raw_prod": raw_prod,
            "raw_blend_static": raw_blend_static,
        })
        pred_df["p_main"] = _sigmoid(pred_df["raw_main"].values)
        pred_df["p_recent"] = _sigmoid(pred_df["raw_recent"].values)
        pred_df["p_susp"] = _sigmoid(pred_df["raw_susp"].values)
        pred_df["p_rg"] = _sigmoid(pred_df["raw_rg"].values)
        pred_df["p_prod"] = _sigmoid(pred_df["raw_prod"].values)
        pred_df = pd.concat([pred_df, pre_df[[c for c in META_REGIME_CANDIDATES if c in pre_df.columns]].reset_index(drop=True)], axis=1)
        pred_df = _augment_pseudo_pred_df_with_nn(pred_df, nn_pretest_df)
        meta_raw = _predict_meta_raw(meta_artifact, pred_df)
        if meta_raw is not None:
            pred_df["raw_blend"] = meta_raw
        else:
            pred_df["raw_blend"] = pred_df["raw_blend_static"].values
        pred_df["p_blend"] = _sigmoid(pred_df["raw_blend"].values)
        pred_df.to_parquet(pred_chunks_dir / f"{bucket_file.stem}.parquet", index=False)

        red_mask = (pred_df["p_blend"] >= cfg.pseudo_red_min) & (pred_df["p_susp"] >= cfg.pseudo_susp_red_min) & (pred_df["p_rg"] >= cfg.pseudo_rg_red_min)
        yellow_mask = (pred_df["p_susp"] >= cfg.pseudo_yellow_susp_min) & (pred_df["p_rg"] <= cfg.pseudo_rg_yellow_max) & (pred_df["p_blend"] <= cfg.pseudo_blend_yellow_max)
        green_mask = (pred_df["p_blend"] <= cfg.pseudo_green_max) & (pred_df["p_susp"] <= cfg.pseudo_susp_green_max)
        red_mask, yellow_mask, green_mask = _apply_nn_pseudo_consensus(cfg, pred_df, red_mask, yellow_mask, green_mask)

        if red_mask.any():
            red_chunk = pred_df.loc[red_mask].copy()
            red_chunk["pseudo_conf"] = red_chunk["p_blend"] * red_chunk["p_susp"] * red_chunk["p_rg"]
            if _nn_consensus_available(red_chunk):
                red_chunk["pseudo_conf"] = red_chunk["pseudo_conf"] * (0.5 + 0.5 * red_chunk[["nn_final", "nn_susp", "nn_ry"]].mean(axis=1))
            red_keep = pd.concat([red_keep, red_chunk[keep_cols]], ignore_index=True)
            red_keep = _finalize_top_candidates(red_keep, cfg.pseudo_max_red * 2, ["pseudo_conf", "p_blend"], [False, False])

        taken_red = _event_id_set(red_keep)
        yellow_mask = yellow_mask & (~pred_df["event_id"].isin(taken_red))
        if yellow_mask.any():
            yellow_chunk = pred_df.loc[yellow_mask].copy()
            yellow_chunk["pseudo_conf"] = yellow_chunk["p_susp"] * (1.0 - yellow_chunk["p_rg"]) * (1.0 - yellow_chunk["p_blend"])
            if _nn_consensus_available(yellow_chunk):
                yellow_chunk["pseudo_conf"] = yellow_chunk["pseudo_conf"] * (0.5 + 0.5 * (yellow_chunk["nn_susp"] + (1.0 - yellow_chunk["nn_ry"]) + (1.0 - yellow_chunk["nn_final"])) / 3.0)
            yellow_keep = pd.concat([yellow_keep, yellow_chunk[keep_cols]], ignore_index=True)
            yellow_keep = _finalize_top_candidates(yellow_keep, cfg.pseudo_max_yellow * 2, ["pseudo_conf", "p_susp"], [False, False])

        taken_y = _event_id_set(red_keep) | _event_id_set(yellow_keep)
        green_mask = green_mask & (~pred_df["event_id"].isin(taken_y))
        if green_mask.any():
            green_chunk = pred_df.loc[green_mask].copy()
            green_chunk["pseudo_conf"] = (1.0 - green_chunk["p_blend"]) * (1.0 - green_chunk["p_susp"])
            if _nn_consensus_available(green_chunk):
                green_chunk["pseudo_conf"] = green_chunk["pseudo_conf"] * (0.5 + 0.5 * ((1.0 - green_chunk["nn_final"]) + (1.0 - green_chunk["nn_susp"])) / 2.0)
            green_keep = pd.concat([green_keep, green_chunk[keep_cols]], ignore_index=True)
            green_keep = _finalize_top_candidates(green_keep, cfg.pseudo_max_green * 2, ["p_susp", "p_blend"], [True, True])

        logger.info("Pretest score bucket %s/%s -> rows=%s | red_cand=%s | yellow_cand=%s | green_cand=%s", i, len(bucket_files), len(pre_df), len(red_keep), len(yellow_keep), len(green_keep))
        del pre_df, X_pre, pre_pool, pred_df
        gc.collect()

    red_keep = red_keep.sort_values(["pseudo_conf", "p_blend"], ascending=False).copy() if not red_keep.empty else red_keep
    red_keep = _apply_group_fraction_cap(red_keep, cfg.pseudo_max_red, max_frac=float(getattr(cfg, "pseudo_week_cap_frac", 0.22))) if not red_keep.empty else red_keep
    if not red_keep.empty:
        red_keep["pseudo_target_raw"] = 1
        red_keep["sample_weight_mult"] = cfg.pseudo_weight_red * (0.5 + 0.5 * ((red_keep["p_blend"] - cfg.pseudo_red_min) / max(1e-6, 1.0 - cfg.pseudo_red_min)).clip(lower=0, upper=1))

    taken_ids = _event_id_set(red_keep)
    if not yellow_keep.empty:
        yellow_keep = yellow_keep.loc[~yellow_keep["event_id"].isin(taken_ids)].sort_values(["pseudo_conf", "p_susp"], ascending=False).copy()
        yellow_keep = _apply_group_fraction_cap(yellow_keep, cfg.pseudo_max_yellow, max_frac=float(getattr(cfg, "pseudo_week_cap_frac", 0.22)))
        yellow_keep["pseudo_target_raw"] = 0
        yellow_keep["sample_weight_mult"] = cfg.pseudo_weight_yellow * (0.5 + 0.5 * ((yellow_keep["p_susp"] - cfg.pseudo_yellow_susp_min) / max(1e-6, 1.0 - cfg.pseudo_yellow_susp_min)).clip(lower=0, upper=1))
        taken_ids.update(yellow_keep["event_id"].tolist())

    if not green_keep.empty:
        green_keep = green_keep.loc[~green_keep["event_id"].isin(taken_ids)].sort_values(["p_susp", "p_blend"], ascending=True).copy()
        green_keep = _apply_group_fraction_cap(green_keep, cfg.pseudo_max_green, max_frac=float(getattr(cfg, "pseudo_week_cap_frac", 0.22)))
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


def train_and_validate(cfg: RunConfig, logger: logging.Logger) -> None:
    ensure_dirs(cfg)

    logger.info("DATA_DIR: %s", cfg.data_dir.resolve())
    logger.info("CACHE_DIR: %s", cfg.cache_dir.resolve())
    logger.info("OUTPUT_DIR: %s", cfg.output_dir.resolve())
    logger.info("Run config:\n%s", json.dumps(asdict(cfg), ensure_ascii=False, indent=2, default=str))

    # dynamic defaults without changing original dataclass/CLI
    if not hasattr(cfg, "nn_pseudo_disagree_max"):
        setattr(cfg, "nn_pseudo_disagree_max", 0.22)
    if not hasattr(cfg, "pseudo_week_cap_frac"):
        setattr(cfg, "pseudo_week_cap_frac", 0.22)

    nn_bundle = load_nn_feature_bundle(cfg.nn_data_dir, logger)
    customer_emb_df = load_customer_embeddings(cfg.customer_embeddings_path, logger)
    nn_train_oof_df = nn_bundle.get("train_oof", _empty_nn_frame())
    nn_train_full_debug_df = nn_bundle.get("train_full_debug", _empty_nn_frame())
    nn_pretest_df = nn_bundle.get("pretest", _empty_nn_frame())
    nn_test_df = nn_bundle.get("test", _empty_nn_frame())

    if cfg.nn_data_dir is not None and nn_train_oof_df.empty:
        raise RuntimeError(
            "NN data dir is provided, but honest train OOF predictions were not found. "
            "CatBoost stacking on train must use NN OOF only."
        )
    if cfg.nn_data_dir is not None and not nn_train_full_debug_df.empty:
        logger.info(
            "NN full-train/debug predictions detected -> shape=%s. They are used only for diagnostics/pseudo consensus, not for base head training.",
            nn_train_full_debug_df.shape,
        )
    if cfg.nn_data_dir is not None and nn_test_df.empty:
        logger.warning("NN test predictions are missing. Test rows will receive NaN NN features.")
    if cfg.nn_data_dir is not None and nn_pretest_df.empty:
        logger.warning("NN pretest predictions are missing. NN pseudo-consensus will be effectively disabled.")

    labels_lf = pl.scan_parquet(cfg.data_dir / "train_labels.parquet")
    labels_df = pl.read_parquet(cfg.data_dir / "train_labels.parquet")
    logger.info("Labels: %s", labels_df.shape)

    val_start = cfg.val_start_ts()
    recent_border = cfg.recent_border_ts()

    logger.info("Building val_honest enriched feature shards...")
    val_dirs, _, _ = _prepare_enriched_feature_bucket_dirs(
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
    train_val_df = merge_nn_features(train_val_df, nn_train_oof_df, logger, "train_val_honest")
    train_val_df = merge_customer_embeddings(train_val_df, customer_emb_df, logger, "train_val_honest")

    base_feature_cols = [c for c in train_val_df.columns if c not in META_COLS and not c.startswith("nn_")]
    if cfg.add_category_priors:
        base_feature_cols = [c for c in base_feature_cols if c != "target"]

    train_val_df, cat_cols_val, num_cols_val, medians_val = preprocess_honest_train_df(
        train_df=train_val_df,
        feature_cols=base_feature_cols,
        cat_cols=CAT_COLS,
        val_start=val_start,
    )

    logger.info("Base head features: %s", len(base_feature_cols))
    logger.info("Categorical features: %s", len(cat_cols_val))
    logger.info("Numerical features: %s", len(num_cols_val))
    logger.info("Train sample(val-honest): %s", train_val_df.shape)

    val_mask = train_val_df["event_ts"] >= val_start
    y_main_val_all = train_val_df["target_bin"].astype(np.int8).values

    X_main_tr = train_val_df.loc[~val_mask, base_feature_cols]
    y_main_tr = y_main_val_all[~val_mask]
    w_main_tr = make_weights(train_val_df.loc[~val_mask, "train_target_raw"].values, train_val_df.loc[~val_mask, "event_ts"].values, neg_sample_border=cfg.neg_sample_border, sample_weight_mult=train_val_df.loc[~val_mask, "sample_weight_mult"].values)

    X_main_val = train_val_df.loc[val_mask, base_feature_cols]
    y_main_val = y_main_val_all[val_mask]
    w_main_val = make_weights(train_val_df.loc[val_mask, "train_target_raw"].values, train_val_df.loc[val_mask, "event_ts"].values, neg_sample_border=cfg.neg_sample_border, sample_weight_mult=train_val_df.loc[val_mask, "sample_weight_mult"].values)

    logger.info("Main train rows: %s | Main val rows: %s", len(X_main_tr), len(X_main_val))
    params_main = {"iterations": 5000, "learning_rate": 0.05, "depth": 8, "l2_leaf_reg": 8.0, "od_wait": 300}
    main_val_booster, best_iter_main, ap_main, used_params_main = fit_catboost_with_holdout(
        logger=logger, X_tr=X_main_tr, y_tr=y_main_tr, w_tr=w_main_tr, X_val=X_main_val, y_val=y_main_val, w_val=w_main_val,
        feature_cols=base_feature_cols, cat_cols=cat_cols_val, params_like_catboost=params_main, random_seed=cfg.random_seed,
        use_gpu=cfg.use_gpu, log_every=cfg.log_every, model_name="main",
    )

    recent_mask_all = (train_val_df["event_ts"] >= recent_border) | (train_val_df["train_target_raw"] != -1)
    recent_train_mask = recent_mask_all & (~val_mask)
    recent_val_mask = recent_mask_all & val_mask

    X_recent_tr = train_val_df.loc[recent_train_mask, base_feature_cols]
    y_recent_tr = train_val_df.loc[recent_train_mask, "target_bin"].astype(np.int8).values
    w_recent_tr = make_weights(train_val_df.loc[recent_train_mask, "train_target_raw"].values, train_val_df.loc[recent_train_mask, "event_ts"].values, neg_sample_border=cfg.neg_sample_border, sample_weight_mult=train_val_df.loc[recent_train_mask, "sample_weight_mult"].values)

    X_recent_val = train_val_df.loc[recent_val_mask, base_feature_cols]
    y_recent_val = train_val_df.loc[recent_val_mask, "target_bin"].astype(np.int8).values
    w_recent_val = make_weights(train_val_df.loc[recent_val_mask, "train_target_raw"].values, train_val_df.loc[recent_val_mask, "event_ts"].values, neg_sample_border=cfg.neg_sample_border, sample_weight_mult=train_val_df.loc[recent_val_mask, "sample_weight_mult"].values)

    logger.info("Recent train rows: %s | Recent val rows: %s", len(X_recent_tr), len(X_recent_val))
    params_recent = {"iterations": 5000, "learning_rate": 0.05, "depth": 8, "l2_leaf_reg": 8.0, "od_wait": 250}
    recent_val_booster, best_iter_recent, ap_recent_recentmask, used_params_recent = fit_catboost_with_holdout(
        logger=logger, X_tr=X_recent_tr, y_tr=y_recent_tr, w_tr=w_recent_tr, X_val=X_recent_val, y_val=y_recent_val, w_val=w_recent_val,
        feature_cols=base_feature_cols, cat_cols=cat_cols_val, params_like_catboost=params_recent, random_seed=cfg.random_seed,
        use_gpu=cfg.use_gpu, log_every=cfg.log_every, model_name="recent",
    )

    raw_target = train_val_df["train_target_raw"].values
    y_susp = (raw_target != -1).astype(np.int8)
    w_susp = np.where(raw_target != -1, 6.0, 1.2).astype(np.float32) * train_val_df["sample_weight_mult"].values.astype(np.float32)

    params_susp = {"iterations": 5000, "learning_rate": 0.05, "depth": 8, "l2_leaf_reg": 8.0, "od_wait": 250}
    susp_val_booster, best_iter_susp, ap_susp_holdout, used_params_susp = fit_catboost_with_holdout(
        logger=logger,
        X_tr=train_val_df.loc[~val_mask, base_feature_cols], y_tr=y_susp[~val_mask], w_tr=w_susp[~val_mask],
        X_val=train_val_df.loc[val_mask, base_feature_cols], y_val=y_susp[val_mask], w_val=w_susp[val_mask],
        feature_cols=base_feature_cols, cat_cols=cat_cols_val, params_like_catboost=params_susp, random_seed=cfg.random_seed,
        use_gpu=cfg.use_gpu, log_every=cfg.log_every, model_name="susp",
    )

    labeled_mask = train_val_df["train_target_raw"].values != -1
    labeled_train_mask = labeled_mask & (~val_mask)
    labeled_val_mask = labeled_mask & val_mask

    params_rg = {"iterations": 5000, "learning_rate": 0.05, "depth": 8, "l2_leaf_reg": 8.0, "od_wait": 250}
    rg_val_booster, best_iter_rg, ap_rg_labeled, used_params_rg = fit_catboost_with_holdout(
        logger=logger,
        X_tr=train_val_df.loc[labeled_train_mask, base_feature_cols],
        y_tr=train_val_df.loc[labeled_train_mask, "target_bin"].astype(np.int8).values,
        w_tr=(np.where(train_val_df.loc[labeled_train_mask, "train_target_raw"].values == 1, 2.2, 1.0).astype(np.float32) * train_val_df.loc[labeled_train_mask, "sample_weight_mult"].values.astype(np.float32)),
        X_val=train_val_df.loc[labeled_val_mask, base_feature_cols],
        y_val=train_val_df.loc[labeled_val_mask, "target_bin"].astype(np.int8).values,
        w_val=(np.where(train_val_df.loc[labeled_val_mask, "train_target_raw"].values == 1, 2.2, 1.0).astype(np.float32) * train_val_df.loc[labeled_val_mask, "sample_weight_mult"].values.astype(np.float32)),
        feature_cols=base_feature_cols, cat_cols=cat_cols_val, params_like_catboost=params_rg, random_seed=cfg.random_seed,
        use_gpu=cfg.use_gpu, log_every=cfg.log_every, model_name="rg",
    )

    pred_main_val = main_val_booster.predict(Pool(sanitize_categorical_matrix(train_val_df.loc[val_mask, base_feature_cols], cat_cols_val), cat_features=cat_cols_val, feature_names=base_feature_cols), prediction_type="RawFormulaVal")
    pred_recent_val = recent_val_booster.predict(Pool(sanitize_categorical_matrix(train_val_df.loc[val_mask, base_feature_cols], cat_cols_val), cat_features=cat_cols_val, feature_names=base_feature_cols), prediction_type="RawFormulaVal")
    pred_susp_val = susp_val_booster.predict(Pool(sanitize_categorical_matrix(train_val_df.loc[val_mask, base_feature_cols], cat_cols_val), cat_features=cat_cols_val, feature_names=base_feature_cols), prediction_type="RawFormulaVal")
    pred_rg_val = rg_val_booster.predict(Pool(sanitize_categorical_matrix(train_val_df.loc[val_mask, base_feature_cols], cat_cols_val), cat_features=cat_cols_val, feature_names=base_feature_cols), prediction_type="RawFormulaVal")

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

    assert best_w is not None
    w_m, w_r, w_p = best_w
    static_blend_val = w_m * pred_main_val + w_r * pred_recent_val + w_p * pred_prod_val
    val_meta_df = train_val_df.loc[val_mask, ["event_id", "event_ts"] + [c for c in META_REGIME_CANDIDATES if c in train_val_df.columns]].copy().reset_index(drop=True)
    val_meta_df["raw_main"] = pred_main_val.astype(np.float32)
    val_meta_df["raw_recent"] = pred_recent_val.astype(np.float32)
    val_meta_df["raw_susp"] = pred_susp_val.astype(np.float32)
    val_meta_df["raw_rg"] = pred_rg_val.astype(np.float32)
    val_meta_df["raw_prod"] = pred_prod_val.astype(np.float32)
    for raw_name, prob_name in [("raw_main", "p_main"), ("raw_recent", "p_recent"), ("raw_susp", "p_susp"), ("raw_rg", "p_rg"), ("raw_prod", "p_prod")]:
        val_meta_df[prob_name] = _sigmoid(val_meta_df[raw_name].values)
    for c in NN_MERGE_COLS:
        if c in train_val_df.columns:
            val_meta_df[c] = train_val_df.loc[val_mask, c].values

    meta_artifact = _fit_meta_blender(cfg, logger, val_meta_df, y_val_global, static_blend_val)
    if meta_artifact is not None:
        pred_meta_val = _predict_meta_raw(meta_artifact, val_meta_df)
        ap_meta_val = average_precision_score(y_val_global, pred_meta_val)
        logger.info("Meta blended val PR-AUC (full holdout, optimistic): %.6f", ap_meta_val)
    else:
        pred_meta_val = None
        ap_meta_val = float("nan")

    base_pred_for_fb_val = pred_meta_val if pred_meta_val is not None else static_blend_val
    feedback_artifact = _fit_feedback_injection(
        cfg=cfg,
        logger=logger,
        train_df=train_val_df,
        val_mask=val_mask.to_numpy() if hasattr(val_mask, "to_numpy") else np.asarray(val_mask),
        feature_cols=base_feature_cols,
        cat_cols=cat_cols_val,
        base_pred_val=base_pred_for_fb_val,
        y_val=y_val_global,
        val_start=val_start,
    )
    if feedback_artifact is not None:
        pred_fb_val = np.asarray(feedback_artifact["val_pred"], dtype=np.float32)
        pred_final_val = _apply_feedback_rank_injection(
            base_pred=base_pred_for_fb_val,
            fb_pred=pred_fb_val,
            has_hist_mask=np.asarray(feedback_artifact["val_has_hist"], dtype=bool),
            alpha=float(feedback_artifact["best_alpha"]),
        )
        ap_final_val = average_precision_score(y_val_global, pred_final_val)
        logger.info("Feedback-injected val PR-AUC (optimistic full holdout): %.6f", ap_final_val)
    else:
        pred_fb_val = None
        pred_final_val = base_pred_for_fb_val
        ap_final_val = average_precision_score(y_val_global, pred_final_val)

    logger.info("Building full enriched feature shards...")
    full_dirs, _, _ = _prepare_enriched_feature_bucket_dirs(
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

    train_full_df = merge_nn_features(train_full_df, nn_train_oof_df, logger, "train_full_oof")
    test_df = merge_nn_features(test_df, nn_test_df, logger, "test")
    train_full_df = merge_customer_embeddings(train_full_df, customer_emb_df, logger, "train_full")
    test_df = merge_customer_embeddings(test_df, customer_emb_df, logger, "test")

    train_full_df, test_df, cat_cols, num_cols, medians_full = preprocess_full_frames(
        train_df=train_full_df,
        test_df=test_df,
        feature_cols=base_feature_cols,
        cat_cols=CAT_COLS,
    )

    logger.info("Train sample(full): %s", train_full_df.shape)
    logger.info("Test rows: %s", test_df.shape)

    assert cat_cols == cat_cols_val
    assert set(num_cols) == set(num_cols_val)

    logger.info("Refit full base head models on true train sample (without NN shortcut features)...")
    X_main_full = train_full_df[base_feature_cols]
    y_main_full = train_full_df["target_bin"].astype(np.int8).values
    w_main_full = make_weights(train_full_df["train_target_raw"].values, train_full_df["event_ts"].values, neg_sample_border=cfg.neg_sample_border, sample_weight_mult=train_full_df["sample_weight_mult"].values)

    recent_mask_full = (train_full_df["event_ts"] >= recent_border) | (train_full_df["train_target_raw"] != -1)
    X_recent_full = train_full_df.loc[recent_mask_full, base_feature_cols]
    y_recent_full = train_full_df.loc[recent_mask_full, "target_bin"].astype(np.int8).values
    w_recent_full = make_weights(train_full_df.loc[recent_mask_full, "train_target_raw"].values, train_full_df.loc[recent_mask_full, "event_ts"].values, neg_sample_border=cfg.neg_sample_border, sample_weight_mult=train_full_df.loc[recent_mask_full, "sample_weight_mult"].values)

    raw_target_full = train_full_df["train_target_raw"].values
    y_susp_full = (raw_target_full != -1).astype(np.int8)
    w_susp_full = np.where(raw_target_full != -1, 6.0, 1.2).astype(np.float32) * train_full_df["sample_weight_mult"].values.astype(np.float32)

    labeled_mask_full = train_full_df["train_target_raw"].values != -1
    X_rg_full = train_full_df.loc[labeled_mask_full, base_feature_cols]
    y_rg_full = train_full_df.loc[labeled_mask_full, "target_bin"].astype(np.int8).values
    w_rg_full = np.where(train_full_df.loc[labeled_mask_full, "train_target_raw"].values == 1, 2.2, 1.0).astype(np.float32) * train_full_df.loc[labeled_mask_full, "sample_weight_mult"].values.astype(np.float32)

    model_main_base = refit_full_catboost(X_main_full, y_main_full, w_main_full, base_feature_cols, cat_cols, used_params_main, best_iter_main)
    model_recent_base = refit_full_catboost(X_recent_full, y_recent_full, w_recent_full, base_feature_cols, cat_cols, used_params_recent, best_iter_recent)
    model_susp_base = refit_full_catboost(train_full_df[base_feature_cols], y_susp_full, w_susp_full, base_feature_cols, cat_cols, used_params_susp, best_iter_susp)
    model_rg_base = refit_full_catboost(X_rg_full, y_rg_full, w_rg_full, base_feature_cols, cat_cols, used_params_rg, best_iter_rg)

    pseudo_selected_df = pd.DataFrame()
    pretest_manifest_df = pd.DataFrame()

    if cfg.use_pseudolabeling:
        logger.info("Scoring pretest in bucket-wise disk-backed mode...")
        pseudo_pred_df, pretest_manifest_df = _score_pretest_bucketwise(
            cfg=cfg,
            logger=logger,
            full_bucket_dirs=full_dirs,
            feature_cols=base_feature_cols,
            cat_cols=cat_cols,
            medians=medians_full,
            model_main=model_main_base,
            model_recent=model_recent_base,
            model_susp=model_susp_base,
            model_rg=model_rg_base,
            blend_weights=best_w,
            nn_pretest_df=nn_pretest_df,
            meta_artifact=meta_artifact,
        )
        if not pseudo_pred_df.empty:
            pseudo_selected_df = _materialize_pseudo_feature_rows(
                cfg=cfg,
                logger=logger,
                full_bucket_dirs=full_dirs,
                pseudo_pred_df=pseudo_pred_df,
                feature_cols=base_feature_cols,
                cat_cols=cat_cols,
                medians=medians_full,
                nn_pretest_df=nn_pretest_df,
                customer_emb_df=customer_emb_df,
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
        logger.info("Retrain full base head models with pseudo-labeled pretest rows...")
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
        X_main_aug = train_aug_df[base_feature_cols]
        y_main_aug = train_aug_df["target_bin"].astype(np.int8).values
        w_main_aug = make_weights(train_aug_df["train_target_raw"].values, train_aug_df["event_ts"].values, neg_sample_border=cfg.neg_sample_border, sample_weight_mult=train_aug_df["sample_weight_mult"].values)

        recent_mask_aug = (train_aug_df["event_ts"] >= recent_border) | (train_aug_df["train_target_raw"] != -1)
        X_recent_aug = train_aug_df.loc[recent_mask_aug, base_feature_cols]
        y_recent_aug = train_aug_df.loc[recent_mask_aug, "target_bin"].astype(np.int8).values
        w_recent_aug = make_weights(train_aug_df.loc[recent_mask_aug, "train_target_raw"].values, train_aug_df.loc[recent_mask_aug, "event_ts"].values, neg_sample_border=cfg.neg_sample_border, sample_weight_mult=train_aug_df.loc[recent_mask_aug, "sample_weight_mult"].values)

        raw_target_aug = train_aug_df["train_target_raw"].values
        y_susp_aug = (raw_target_aug != -1).astype(np.int8)
        w_susp_aug = np.where(raw_target_aug != -1, 6.0, 1.2).astype(np.float32) * train_aug_df["sample_weight_mult"].values.astype(np.float32)

        labeled_mask_aug = train_aug_df["train_target_raw"].values != -1
        X_rg_aug = train_aug_df.loc[labeled_mask_aug, base_feature_cols]
        y_rg_aug = train_aug_df.loc[labeled_mask_aug, "target_bin"].astype(np.int8).values
        w_rg_aug = np.where(train_aug_df.loc[labeled_mask_aug, "train_target_raw"].values == 1, 2.2, 1.0).astype(np.float32) * train_aug_df.loc[labeled_mask_aug, "sample_weight_mult"].values.astype(np.float32)

        model_main_final = refit_full_catboost(X_main_aug, y_main_aug, w_main_aug, base_feature_cols, cat_cols, used_params_main, best_iter_main)
        model_recent_final = refit_full_catboost(X_recent_aug, y_recent_aug, w_recent_aug, base_feature_cols, cat_cols, used_params_recent, best_iter_recent)
        model_susp_final = refit_full_catboost(train_aug_df[base_feature_cols], y_susp_aug, w_susp_aug, base_feature_cols, cat_cols, used_params_susp, best_iter_susp)
        model_rg_final = refit_full_catboost(X_rg_aug, y_rg_aug, w_rg_aug, base_feature_cols, cat_cols, used_params_rg, best_iter_rg)
    else:
        model_main_final = model_main_base
        model_recent_final = model_recent_base
        model_susp_final = model_susp_base
        model_rg_final = model_rg_base

    feedback_full_model = None
    fb_feature_cols_final: List[str] = []
    fb_cat_cols_final: List[str] = []
    if feedback_artifact is not None and cfg.enable_feedback_injection:
        fb_feature_cols_final, fb_cat_cols_final = _feedback_feature_columns(base_feature_cols, cat_cols)
        if len(fb_feature_cols_final) >= 8:
            logger.info("Refit full feedback model on true train sample...")
            feedback_full_model = refit_full_catboost(
                train_full_df[fb_feature_cols_final],
                y_main_full,
                w_main_full,
                fb_feature_cols_final,
                fb_cat_cols_final,
                feedback_artifact["used_params"],
                int(feedback_artifact["best_iter"]),
            )

    model_dir = cfg.output_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    model_main_final.save_model(str(model_dir / "main_catboost.cbm"))
    model_recent_final.save_model(str(model_dir / "recent_catboost.cbm"))
    model_susp_final.save_model(str(model_dir / "susp_catboost.cbm"))
    model_rg_final.save_model(str(model_dir / "rg_catboost.cbm"))
    if meta_artifact is not None:
        meta_artifact["model"].save_model(str(model_dir / "meta_blender_catboost.cbm"))
    if feedback_full_model is not None:
        feedback_full_model.save_model(str(model_dir / "feedback_catboost.cbm"))

    X_test = sanitize_categorical_matrix(test_df[base_feature_cols], cat_cols)
    test_pool = Pool(X_test, cat_features=cat_cols, feature_names=base_feature_cols)
    test_pred_main = model_main_final.predict(test_pool, prediction_type="RawFormulaVal")
    test_pred_recent = model_recent_final.predict(test_pool, prediction_type="RawFormulaVal")
    test_pred_susp = model_susp_final.predict(test_pool, prediction_type="RawFormulaVal")
    test_pred_rg = model_rg_final.predict(test_pool, prediction_type="RawFormulaVal")
    test_pred_prod = _logit(_sigmoid(test_pred_susp) * _sigmoid(test_pred_rg))

    test_pred_df = test_df[["event_id", "event_ts"] + [c for c in META_REGIME_CANDIDATES if c in test_df.columns] + [c for c in NN_MERGE_COLS if c in test_df.columns]].copy().reset_index(drop=True)
    test_pred_df["raw_main"] = test_pred_main.astype(np.float32)
    test_pred_df["raw_recent"] = test_pred_recent.astype(np.float32)
    test_pred_df["raw_susp"] = test_pred_susp.astype(np.float32)
    test_pred_df["raw_rg"] = test_pred_rg.astype(np.float32)
    test_pred_df["raw_prod"] = test_pred_prod.astype(np.float32)
    for raw_name, prob_name in [("raw_main", "p_main"), ("raw_recent", "p_recent"), ("raw_susp", "p_susp"), ("raw_rg", "p_rg"), ("raw_prod", "p_prod")]:
        test_pred_df[prob_name] = _sigmoid(test_pred_df[raw_name].values)
    test_pred_df["raw_blend_static"] = (w_m * test_pred_main + w_r * test_pred_recent + w_p * test_pred_prod).astype(np.float32)
    meta_test_raw = _predict_meta_raw(meta_artifact, test_pred_df)
    if meta_test_raw is not None:
        test_pred_blend = meta_test_raw
    else:
        test_pred_blend = test_pred_df["raw_blend_static"].values

    if feedback_full_model is not None and feedback_artifact is not None:
        fb_test_pool = Pool(
            sanitize_categorical_matrix(test_df[fb_feature_cols_final], fb_cat_cols_final),
            cat_features=fb_cat_cols_final,
            feature_names=fb_feature_cols_final,
        )
        test_pred_fb = feedback_full_model.predict(fb_test_pool, prediction_type="RawFormulaVal")
        labeled_custs = set(labels_df["customer_id"].cast(pl.Int64).to_list())
        test_has_hist = test_df["customer_id"].astype(np.int64).isin(labeled_custs).to_numpy()
        test_pred_final = _apply_feedback_rank_injection(
            base_pred=np.asarray(test_pred_blend, dtype=np.float32),
            fb_pred=np.asarray(test_pred_fb, dtype=np.float32),
            has_hist_mask=test_has_hist,
            alpha=float(feedback_artifact["best_alpha"]),
        )
    else:
        test_pred_fb = None
        test_pred_final = np.asarray(test_pred_blend, dtype=np.float32)

    pred_df = pd.DataFrame({"event_id": test_df["event_id"].values, "predict": test_pred_final})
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
        "pred_blend_static": static_blend_val,
        "pred_final": pred_final_val,
    })
    if pred_meta_val is not None:
        val_pred_df["pred_meta"] = pred_meta_val
    if pred_fb_val is not None:
        val_pred_df["pred_fb"] = pred_fb_val
    val_pred_df.to_parquet(cfg.output_dir / "val_predictions.parquet", index=False)

    arts = [
        ModelArtifacts("main", main_val_booster, model_main_final, best_iter_main, ap_main_global, used_params_main),
        ModelArtifacts("recent", recent_val_booster, model_recent_final, best_iter_recent, ap_recent_global, used_params_recent),
        ModelArtifacts("susp", susp_val_booster, model_susp_final, best_iter_susp, ap_susp_global, used_params_susp),
        ModelArtifacts("rg", rg_val_booster, model_rg_final, best_iter_rg, ap_rg_global, used_params_rg),
    ]
    save_feature_importance(cfg.output_dir, base_feature_cols, arts)

    metrics_payload = {
        "val_start": str(val_start),
        "recent_border": str(recent_border),
        "n_features_base_heads": len(base_feature_cols),
        "n_cat_features": len(cat_cols),
        "n_num_features": len(num_cols),
        "nn_data_dir": str(cfg.nn_data_dir) if cfg.nn_data_dir is not None else None,
        "nn_features_enabled": bool(cfg.nn_data_dir),
        "customer_embeddings_path": str(cfg.customer_embeddings_path) if cfg.customer_embeddings_path is not None else None,
        "customer_embeddings_enabled": bool(cfg.customer_embeddings_path),
        "nn_train_source": "oof_only_for_meta_and_pseudo; not used by base heads",
        "nn_pseudo_consensus": bool(cfg.use_nn_pseudo_consensus),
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
        "feedback_injected_val_pr_auc": float(ap_final_val),
        "meta_blender": {
            "enabled": bool(meta_artifact is not None),
            "eval_ap_inner": None if meta_artifact is None else float(meta_artifact["eval_ap"]),
            "eval_ap_inner_static_baseline": None if meta_artifact is None else float(meta_artifact["baseline_ap"]),
            "optimistic_full_holdout_ap": None if pred_meta_val is None else float(ap_meta_val),
            "n_features": 0 if meta_artifact is None else len(meta_artifact["feature_cols"]),
            "feature_cols": [] if meta_artifact is None else meta_artifact["feature_cols"],
            "best_iter": None if meta_artifact is None else int(meta_artifact["best_iter"]),
        },
        "best_blend_weights": {"main": float(w_m), "recent": float(w_r), "prod": float(w_p)},
        "feedback_injection": {
            "enabled": bool(feedback_artifact is not None and cfg.enable_feedback_injection),
            "best_alpha": None if feedback_artifact is None else float(feedback_artifact["best_alpha"]),
            "val_ap_feedback_model": None if feedback_artifact is None else float(feedback_artifact["val_ap"]),
            "val_ap_rank_injected": None if feedback_artifact is None else float(feedback_artifact["best_blend_ap"]),
            "best_iter": None if feedback_artifact is None else int(feedback_artifact["best_iter"]),
            "n_features": 0 if feedback_artifact is None else len(feedback_artifact["feature_cols"]),
            "feature_cols": [] if feedback_artifact is None else feedback_artifact["feature_cols"],
            "val_has_hist_rate": 0.0 if feedback_artifact is None else float(feedback_artifact["val_has_hist_rate"]),
        },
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
                "nn_pseudo_disagree_max": float(getattr(cfg, "nn_pseudo_disagree_max", 0.22)),
            },
            "caps": {
                "red": cfg.pseudo_max_red,
                "yellow": cfg.pseudo_max_yellow,
                "green": cfg.pseudo_max_green,
                "week_cap_frac": float(getattr(cfg, "pseudo_week_cap_frac", 0.22)),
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
        json.dump({"feature_cols_base_heads": base_feature_cols, "cat_cols": cat_cols, "num_cols": num_cols}, f, ensure_ascii=False, indent=2)

    logger.info("Done.")

def main() -> None:
    cfg = parse_args()
    logger = setup_logging(cfg.output_dir)
    train_and_validate(cfg, logger)


if __name__ == "__main__":
    main()
