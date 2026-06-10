
#!/usr/bin/env python3
"""
Data Fusion Contest 2026 / Task 1 "Страж"
TabM pipeline ported from the LightGBM working baseline with honest OOT validation.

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

What is fixed for local validation:
- validation feature tables are rebuilt with label-history truncated at VAL_START
  so validation rows do not see labels from inside the validation window
- category priors for validation are also rebuilt only on history before VAL_START
- numeric imputers for validation are fit only on train-before-VAL_START rows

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
import torch
import torch.nn as nn
import torch.nn.functional as F
from tabm import EnsembleView, LinearEnsemble, make_tabm_backbone
from rtdl_num_embeddings import LinearReLUEmbeddings, PiecewiseLinearEmbeddings, PeriodicEmbeddings, compute_bins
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
    # raw (mostly categorical)
    "customer_id", "event_type_nm", "event_desc", "channel_indicator_type",
    "channel_indicator_sub_type", "currency_iso_cd", "mcc_code_i", "pos_cd", "timezone",
    "operating_system_type", "phone_voip_call_state", "web_rdp_connection",
    "developer_tools_i", "compromised_i",
    # event numeric
    "amt", "amt_log_abs", "amt_is_negative", "hour", "weekday", "day", "month",
    "is_weekend", "event_day_number", "battery_pct", "os_ver_major", "screen_w",
    "screen_h", "screen_pixels", "screen_ratio", "session_id",
    # sequence
    "cust_prev_events", "cust_prev_amt_mean", "cust_prev_amt_std", "sec_since_prev_event",
    "amt_delta_prev", "cnt_prev_same_type", "cnt_prev_same_desc", "cnt_prev_same_mcc",
    "cnt_prev_same_subtype", "cnt_prev_same_session", "sec_since_prev_same_type",
    "sec_since_prev_same_desc", "events_before_today",
    # dynamic feedback history (strictly from previous labeled events)
    "cust_prev_red_lbl_cnt", "cust_prev_yellow_lbl_cnt", "cust_prev_labeled_cnt",
    "cust_prev_red_lbl_rate", "cust_prev_yellow_lbl_rate", "cust_prev_susp_lbl_rate",
    "cust_prev_any_red_flag", "cust_prev_any_yellow_flag",
    "sec_since_prev_red_lbl", "sec_since_prev_yellow_lbl",
    "cnt_prev_labeled_same_desc", "cnt_prev_red_same_desc_lbl", "cnt_prev_yellow_same_desc_lbl",
    "red_rate_prev_same_desc_lbl",
]

CAT_COLS = [
    "customer_id", "event_type_nm", "event_desc", "channel_indicator_type",
    "channel_indicator_sub_type", "currency_iso_cd", "mcc_code_i", "pos_cd",
    "timezone", "operating_system_type", "phone_voip_call_state", "web_rdp_connection",
    "developer_tools_i", "compromised_i",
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
    parser.add_argument("--output-dir", type=Path, default=Path("outputs_lgbm"))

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
    logger = logging.getLogger("dfc_strazh_lgbm")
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
        return f"features_v2_full_part_{part_id}.parquet"
    if mode == "val_honest":
        assert val_cutoff is not None
        return f"features_v2_valhonest_{_timestamp_slug(val_cutoff)}_part_{part_id}.parquet"
    raise ValueError(f"Unknown feature mode: {mode}")


def _prior_cache_name(key_name: str, mode: str, val_cutoff: Optional[pd.Timestamp]) -> str:
    if mode == "full":
        return f"prior_full_{key_name}.parquet"
    if mode == "val_honest":
        assert val_cutoff is not None
        return f"prior_valhonest_{_timestamp_slug(val_cutoff)}_{key_name}.parquet"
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
    pretest_df = pl.read_parquet(cfg.data_dir / "pretest.parquet", columns=BASE_COLS).join(custs_df, on="customer_id", how="inner")
    test_df = pl.read_parquet(cfg.data_dir / "test.parquet", columns=BASE_COLS).join(custs_df, on="customer_id", how="inner")

    df = pl.concat([
        pretrain_df.with_columns(pl.lit("pretrain").alias("period")),
        train_df.with_columns(pl.lit("train").alias("period")),
        pretest_df.with_columns(pl.lit("pretest").alias("period")),
        test_df.with_columns(pl.lit("test").alias("period")),
    ], how="vertical_relaxed")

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
        .sort(["customer_id", "event_ts", "event_id"])
    )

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
        pl.col("event_epoch").shift(1).over("customer_id").alias("prev_event_epoch"),
        pl.col("amt").shift(1).over("customer_id").alias("prev_amt"),
        (pl.col("event_id").cum_count().over(["customer_id", "event_type_nm"]) - 1).cast(pl.Int16).alias("cnt_prev_same_type"),
        (pl.col("event_id").cum_count().over(["customer_id", "event_desc"]) - 1).cast(pl.Int16).alias("cnt_prev_same_desc"),
        (pl.col("event_id").cum_count().over(["customer_id", "mcc_code_i"]) - 1).cast(pl.Int16).alias("cnt_prev_same_mcc"),
        (pl.col("event_id").cum_count().over(["customer_id", "channel_indicator_sub_type"]) - 1).cast(pl.Int16).alias("cnt_prev_same_subtype"),
        (pl.col("event_id").cum_count().over(["customer_id", "session_id"]) - 1).cast(pl.Int16).alias("cnt_prev_same_session"),
        pl.col("event_epoch").shift(1).over(["customer_id", "event_type_nm"]).alias("prev_same_type_epoch"),
        pl.col("event_epoch").shift(1).over(["customer_id", "event_desc"]).alias("prev_same_desc_epoch"),
        pl.col("is_red_lbl").cum_sum().over("customer_id").cast(pl.Int32).alias("cust_red_lbl_cum"),
        pl.col("is_yellow_lbl").cum_sum().over("customer_id").cast(pl.Int32).alias("cust_yellow_lbl_cum"),
        pl.col("is_labeled_fb").cum_sum().over("customer_id").cast(pl.Int32).alias("cust_labeled_fb_cum"),
        pl.col("is_red_lbl").cum_sum().over(["customer_id", "event_desc"]).cast(pl.Int16).alias("desc_red_lbl_cum"),
        pl.col("is_yellow_lbl").cum_sum().over(["customer_id", "event_desc"]).cast(pl.Int16).alias("desc_yellow_lbl_cum"),
        pl.col("is_labeled_fb").cum_sum().over(["customer_id", "event_desc"]).cast(pl.Int16).alias("desc_labeled_fb_cum"),
        (pl.col("event_id").cum_count().over(["customer_id", "event_date"]) - 1).cast(pl.Int16).alias("events_before_today"),
        pl.col("red_lbl_epoch").cum_max().over("customer_id").cast(pl.Int64).alias("red_cummax_epoch"),
        pl.col("yellow_lbl_epoch").cum_max().over("customer_id").cast(pl.Int64).alias("yellow_cummax_epoch"),
    ])

    df = df.with_columns([
        pl.col("red_cummax_epoch").shift(1).over("customer_id").fill_null(0).cast(pl.Int64).alias("prev_red_lbl_epoch"),
        pl.col("yellow_cummax_epoch").shift(1).over("customer_id").fill_null(0).cast(pl.Int64).alias("prev_yellow_lbl_epoch"),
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
        (pl.col("cust_red_lbl_cum") - pl.col("is_red_lbl")).cast(pl.Int32).alias("cust_prev_red_lbl_cnt"),
        (pl.col("cust_yellow_lbl_cum") - pl.col("is_yellow_lbl")).cast(pl.Int32).alias("cust_prev_yellow_lbl_cnt"),
        (pl.col("cust_labeled_fb_cum") - pl.col("is_labeled_fb")).cast(pl.Int32).alias("cust_prev_labeled_cnt"),
        (pl.col("desc_labeled_fb_cum") - pl.col("is_labeled_fb")).cast(pl.Int16).alias("cnt_prev_labeled_same_desc"),
        (pl.col("desc_red_lbl_cum") - pl.col("is_red_lbl")).cast(pl.Int16).alias("cnt_prev_red_same_desc_lbl"),
        (pl.col("desc_yellow_lbl_cum") - pl.col("is_yellow_lbl")).cast(pl.Int16).alias("cnt_prev_yellow_same_desc_lbl"),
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
    ])

    df = df.with_columns([
        pl.when(pl.col("is_train_sample")).then((pl.col("train_target_raw") == 1).cast(pl.Int8)).otherwise(pl.lit(None)).alias("target_bin")
    ])

    select_cols = ["event_id", "period", "event_ts", "is_train_sample", "is_test", "is_pretest", "train_target_raw", "target_bin"] + FINAL_FEATURE_COLS
    out_df = df.filter(pl.col("is_train_sample") | pl.col("is_test") | pl.col("is_pretest")).select(select_cols)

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


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -40, 40)
    return 1.0 / (1.0 + np.exp(-x))


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-8, 1 - 1e-8)
    return np.log(p / (1 - p))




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


@dataclass
class TabMPreprocessor:
    feature_cols: List[str]
    cat_cols: List[str]
    num_cols: List[str]
    medians: Dict[str, float]
    num_means: Dict[str, float]
    num_stds: Dict[str, float]
    num_clip_value: float
    cat_maps: Dict[str, Dict[object, int]]
    cat_is_numeric: Dict[str, bool]
    cat_cardinalities: Dict[str, int]
    cat_embedding_dims: Dict[str, int]
    num_embedding_type: str
    num_embedding_dim: int
    piecewise_bins: Optional[List[torch.Tensor]] = None


@dataclass
class TabMRunParams:
    max_epochs: int
    patience: int
    batch_size: int
    eval_batch_size: int
    learning_rate: float
    weight_decay: float
    d_block: int
    n_blocks: int
    dropout: float
    k: int
    arch_type: str
    grad_clip_norm: float
    num_embedding_type: str
    num_embedding_dim: int
    cat_embedding_dim_max: int
    piecewise_n_bins: int
    piecewise_sample_size: int
    num_clip_value: float
    use_compile: bool = False


@dataclass
class TabMModelBundle:
    model: nn.Module
    preprocessor: TabMPreprocessor
    run_params: TabMRunParams
    best_epoch: int
    val_ap: float
    used_params: Dict[str, object]


@dataclass
class TabMArrays:
    x_num: Optional[np.ndarray]
    x_cat: Optional[np.ndarray]
    y: Optional[np.ndarray] = None
    w: Optional[np.ndarray] = None


class CustomTabMModel(nn.Module):
    """TabM backbone with custom numeric embeddings and categorical embeddings.

    Why this wrapper exists:
    - The ready-made `tabm.TabM` one-hot encodes categorical features.
    - This competition pipeline uses very high-cardinality features like `customer_id`.
    - For such features, one-hot encoding would make the input impractically wide.

    So we keep the official TabM backbone and efficient ensemble head from the `tabm`
    package, but use custom input modules for the raw feature representation.
    """

    def __init__(
        self,
        *,
        n_num_features: int,
        cat_cardinalities: List[int],
        cat_embedding_dims: List[int],
        num_embedding_type: str,
        num_embedding_dim: int,
        piecewise_bins: Optional[List[torch.Tensor]],
        d_out: int,
        d_block: int,
        n_blocks: int,
        dropout: float,
        k: int,
        arch_type: str,
        activation: str = "ReLU",
    ) -> None:
        super().__init__()
        self.n_num_features = int(n_num_features)
        self.cat_cardinalities = list(cat_cardinalities)
        self.cat_embedding_dims = list(cat_embedding_dims)
        self.num_embedding_type = str(num_embedding_type)
        self.num_embedding_dim = int(num_embedding_dim)
        self.k = int(k)

        num_chunks: List[int] = []
        self.num_module: Optional[nn.Module]
        if self.n_num_features <= 0 or self.num_embedding_type == "none":
            self.num_module = None
            num_repr_dim = self.n_num_features
            num_chunks = [1] * self.n_num_features
        elif self.num_embedding_type == "linear":
            self.num_module = LinearReLUEmbeddings(self.n_num_features, d_embedding=self.num_embedding_dim)
            num_repr_dim = self.n_num_features * self.num_embedding_dim
            num_chunks = [self.num_embedding_dim] * self.n_num_features
        elif self.num_embedding_type == "periodic":
            self.num_module = PeriodicEmbeddings(self.n_num_features, d_embedding=self.num_embedding_dim, lite=False)
            num_repr_dim = self.n_num_features * self.num_embedding_dim
            num_chunks = [self.num_embedding_dim] * self.n_num_features
        elif self.num_embedding_type == "piecewise":
            if piecewise_bins is None:
                raise ValueError("piecewise_bins must be provided when num_embedding_type='piecewise'")
            self.num_module = PiecewiseLinearEmbeddings(piecewise_bins, d_embedding=self.num_embedding_dim, activation=True, version="B")
            num_repr_dim = self.n_num_features * self.num_embedding_dim
            num_chunks = [self.num_embedding_dim] * self.n_num_features
        else:
            raise ValueError(f"Unknown num_embedding_type: {self.num_embedding_type}")

        self.cat_embeddings = nn.ModuleList()
        cat_chunks: List[int] = []
        cat_repr_dim = 0
        for cardinality, emb_dim in zip(self.cat_cardinalities, self.cat_embedding_dims):
            self.cat_embeddings.append(nn.Embedding(int(cardinality), int(emb_dim)))
            cat_chunks.append(int(emb_dim))
            cat_repr_dim += int(emb_dim)

        d_in = int(num_repr_dim + cat_repr_dim)
        if d_in <= 0:
            raise ValueError("The input dimensionality for TabM must be positive")

        self.ensemble_view = EnsembleView(k=self.k)
        self.backbone = make_tabm_backbone(
            d_in=d_in,
            n_blocks=int(n_blocks),
            d_block=int(d_block),
            dropout=float(dropout),
            activation=activation,
            k=self.k,
            arch_type=arch_type,
            start_scaling_init="normal",
            start_scaling_init_chunks=(num_chunks + cat_chunks) if (num_chunks or cat_chunks) else None,
        )
        self.output = LinearEnsemble(self.backbone.get_original_output_shape()[0], d_out, k=self.backbone.k)

    def forward(self, x_num: Optional[torch.Tensor], x_cat: Optional[torch.Tensor]) -> torch.Tensor:
        parts: List[torch.Tensor] = []
        if self.n_num_features:
            if x_num is None:
                raise ValueError("x_num must not be None when numerical features are present")
            z_num = x_num if self.num_module is None else self.num_module(x_num)
            parts.append(z_num.flatten(1))
        if self.cat_embeddings:
            if x_cat is None:
                raise ValueError("x_cat must not be None when categorical features are present")
            cat_parts = [emb(x_cat[:, i]) for i, emb in enumerate(self.cat_embeddings)]
            parts.append(torch.cat(cat_parts, dim=1))
        if not parts:
            raise ValueError("CustomTabMModel received no inputs")
        x = torch.cat(parts, dim=1)
        x = self.ensemble_view(x)
        x = self.backbone(x)
        return self.output(x)


def _default_cat_embedding_dim(cardinality: int, max_dim: int) -> int:
    return int(min(max_dim, max(4, round(1.6 * (float(cardinality) ** 0.25)))))


_CAT_NUMERIC_SENTINEL = np.int64(-(2**62))
_CAT_STRING_SENTINEL = "__MISSING__"


def _normalize_cat_series(s: pd.Series, is_numeric: bool) -> pd.Series:
    if is_numeric:
        return pd.to_numeric(s, errors="coerce").fillna(_CAT_NUMERIC_SENTINEL).astype(np.int64)
    return s.astype("string").fillna(_CAT_STRING_SENTINEL).astype(str)


def _build_cat_mapping(s: pd.Series, is_numeric: bool) -> Dict[object, int]:
    normalized = _normalize_cat_series(s, is_numeric=is_numeric)
    unique_values = pd.unique(normalized)
    return {val: idx for idx, val in enumerate(unique_values.tolist())}




def _safe_numeric_frame(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    if not cols:
        return pd.DataFrame(index=df.index)
    out = df[cols].apply(pd.to_numeric, errors="coerce")
    out = out.replace([np.inf, -np.inf], np.nan)
    return out


def _fit_numeric_stats(ref_df: pd.DataFrame, num_cols: List[str]) -> Tuple[pd.Series, pd.Series, pd.Series]:
    if not num_cols:
        empty = pd.Series(dtype=np.float64)
        return empty, empty, empty
    ref_num = _safe_numeric_frame(ref_df, num_cols)
    medians = ref_num.median(numeric_only=True)
    ref_num = ref_num.fillna(medians)
    means = ref_num.mean(numeric_only=True)
    stds = ref_num.std(ddof=0, numeric_only=True).replace(0.0, 1.0).fillna(1.0)
    return medians, means, stds


def _apply_numeric_transform(
    df: pd.DataFrame,
    num_cols: List[str],
    medians: pd.Series,
    means: pd.Series,
    stds: pd.Series,
    clip_value: float,
) -> pd.DataFrame:
    if not num_cols:
        return df
    x_num = _safe_numeric_frame(df, num_cols)
    x_num = x_num.fillna(medians)
    x_num = (x_num - means) / stds
    if clip_value > 0:
        x_num = x_num.clip(lower=-clip_value, upper=clip_value)
    x_num = x_num.fillna(0.0).astype(np.float32)
    df[num_cols] = x_num
    return df

def _compute_piecewise_bins_from_reference(
    ref_df: pd.DataFrame,
    num_cols: List[str],
    n_bins: int,
    sample_size: int,
    seed: int,
) -> Optional[List[torch.Tensor]]:
    if not num_cols:
        return None
    x_ref = ref_df[num_cols]
    if len(x_ref) > sample_size:
        rng = np.random.default_rng(seed)
        take_idx = rng.choice(len(x_ref), size=sample_size, replace=False)
        x_ref = x_ref.iloc[take_idx]
    x_tensor = torch.tensor(x_ref.to_numpy(dtype=np.float32, copy=True), dtype=torch.float32)
    return compute_bins(x_tensor, n_bins=n_bins, verbose=False)


def fit_tabm_preprocessor(
    train_df: pd.DataFrame,
    feature_cols: List[str],
    cat_cols: List[str],
    *,
    ref_mask: Optional[pd.Series],
    num_embedding_type: str,
    num_embedding_dim: int,
    cat_embedding_dim_max: int,
    piecewise_n_bins: int,
    piecewise_sample_size: int,
    random_seed: int,
    num_clip_value: float,
) -> Tuple[pd.DataFrame, List[str], List[str], TabMPreprocessor]:
    feature_cols = [c for c in feature_cols if c not in {"target", "keep_green", "event_date"}]
    cat_cols = [c for c in cat_cols if c in feature_cols]
    num_cols = [c for c in feature_cols if c not in cat_cols]

    train_df = train_df.sort_values("event_ts").reset_index(drop=True).copy()
    if ref_mask is None:
        ref_df = train_df
    else:
        ref_df = train_df.loc[ref_mask].copy()

    medians, num_means, num_stds = _fit_numeric_stats(ref_df, num_cols)
    if num_cols:
        train_df = _apply_numeric_transform(train_df, num_cols, medians, num_means, num_stds, clip_value=float(num_clip_value))

    cat_maps: Dict[str, Dict[object, int]] = {}
    cat_is_numeric: Dict[str, bool] = {}
    cat_cardinalities: Dict[str, int] = {}
    cat_embedding_dims: Dict[str, int] = {}
    for c in cat_cols:
        is_numeric = pd.api.types.is_numeric_dtype(ref_df[c])
        cat_is_numeric[c] = bool(is_numeric)
        mapping = _build_cat_mapping(ref_df[c], is_numeric=is_numeric)
        cat_maps[c] = mapping
        cat_cardinalities[c] = len(mapping) + 1  # reserve one bucket for unseen values
        cat_embedding_dims[c] = _default_cat_embedding_dim(cat_cardinalities[c], max_dim=cat_embedding_dim_max)

        normalized_full = _normalize_cat_series(train_df[c], is_numeric=is_numeric)
        train_df[c] = normalized_full.map(mapping).fillna(len(mapping)).astype(np.int32)

    piecewise_bins = None
    if num_embedding_type == "piecewise":
        ref_df_for_bins = ref_df.copy()
        ref_df_for_bins = _apply_numeric_transform(ref_df_for_bins, num_cols, medians, num_means, num_stds, clip_value=float(num_clip_value))
        piecewise_bins = _compute_piecewise_bins_from_reference(
            ref_df=ref_df_for_bins,
            num_cols=num_cols,
            n_bins=piecewise_n_bins,
            sample_size=piecewise_sample_size,
            seed=random_seed,
        )

    preprocessor = TabMPreprocessor(
        feature_cols=feature_cols,
        cat_cols=cat_cols,
        num_cols=num_cols,
        medians={c: float(v) for c, v in medians.items()},
        num_means={c: float(v) for c, v in num_means.items()},
        num_stds={c: float(v) for c, v in num_stds.items()},
        num_clip_value=float(num_clip_value),
        cat_maps=cat_maps,
        cat_is_numeric=cat_is_numeric,
        cat_cardinalities=cat_cardinalities,
        cat_embedding_dims=cat_embedding_dims,
        num_embedding_type=num_embedding_type,
        num_embedding_dim=int(num_embedding_dim),
        piecewise_bins=piecewise_bins,
    )
    return train_df, cat_cols, num_cols, preprocessor


def transform_tabm_frame(df: pd.DataFrame, preprocessor: TabMPreprocessor) -> pd.DataFrame:
    df = df.sort_values("event_ts").reset_index(drop=True).copy()
    if preprocessor.num_cols:
        medians = pd.Series(preprocessor.medians)
        num_means = pd.Series(preprocessor.num_means)
        num_stds = pd.Series(preprocessor.num_stds)
        df = _apply_numeric_transform(df, preprocessor.num_cols, medians, num_means, num_stds, clip_value=float(preprocessor.num_clip_value))
    for c in preprocessor.cat_cols:
        mapping = preprocessor.cat_maps[c]
        is_numeric = preprocessor.cat_is_numeric[c]
        normalized = _normalize_cat_series(df[c], is_numeric=is_numeric)
        df[c] = normalized.map(mapping).fillna(len(mapping)).astype(np.int32)
    return df


def preprocess_full_frames(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: List[str],
    cat_cols: List[str],
    run_params: TabMRunParams,
    random_seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str], List[str], TabMPreprocessor]:
    train_df, cat_cols, num_cols, preprocessor = fit_tabm_preprocessor(
        train_df=train_df,
        feature_cols=feature_cols,
        cat_cols=cat_cols,
        ref_mask=None,
        num_embedding_type=run_params.num_embedding_type,
        num_embedding_dim=run_params.num_embedding_dim,
        cat_embedding_dim_max=run_params.cat_embedding_dim_max,
        piecewise_n_bins=run_params.piecewise_n_bins,
        piecewise_sample_size=run_params.piecewise_sample_size,
        random_seed=random_seed,
        num_clip_value=run_params.num_clip_value,
    )
    test_df = transform_tabm_frame(test_df, preprocessor)
    return train_df, test_df, cat_cols, num_cols, preprocessor


def preprocess_honest_train_df(
    train_df: pd.DataFrame,
    feature_cols: List[str],
    cat_cols: List[str],
    val_start: pd.Timestamp,
    run_params: TabMRunParams,
    random_seed: int,
) -> Tuple[pd.DataFrame, List[str], List[str], TabMPreprocessor]:
    train_df = train_df.sort_values("event_ts").reset_index(drop=True)
    ref_mask = train_df["event_ts"] < val_start
    return fit_tabm_preprocessor(
        train_df=train_df,
        feature_cols=feature_cols,
        cat_cols=cat_cols,
        ref_mask=ref_mask,
        num_embedding_type=run_params.num_embedding_type,
        num_embedding_dim=run_params.num_embedding_dim,
        cat_embedding_dim_max=run_params.cat_embedding_dim_max,
        piecewise_n_bins=run_params.piecewise_n_bins,
        piecewise_sample_size=run_params.piecewise_sample_size,
        random_seed=random_seed,
        num_clip_value=run_params.num_clip_value,
    )


def preprocess_extra_frame(df: pd.DataFrame, preprocessor: TabMPreprocessor) -> pd.DataFrame:
    return transform_tabm_frame(df, preprocessor)


def validate_processed_tabm_frame(
    df: pd.DataFrame,
    preprocessor: TabMPreprocessor,
    *,
    logger: Optional[logging.Logger] = None,
    frame_name: str = "frame",
) -> None:
    if df.empty:
        return

    bad_numeric: List[str] = []
    for c in preprocessor.num_cols:
        if c not in df.columns:
            continue
        arr = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float32, copy=False)
        if not np.isfinite(arr).all():
            bad_numeric.append(c)
    if bad_numeric:
        raise RuntimeError(
            f"[{frame_name}] found non-finite numeric columns after TabM preprocessing: {bad_numeric[:10]}"
        )

    cat_issues: List[str] = []
    for c in preprocessor.cat_cols:
        if c not in df.columns:
            continue
        vals = pd.to_numeric(df[c], errors="coerce").fillna(-1).to_numpy(dtype=np.int64, copy=False)
        upper = int(preprocessor.cat_cardinalities[c]) - 1
        bad_mask = (vals < 0) | (vals > upper)
        if bad_mask.any():
            bad_count = int(bad_mask.sum())
            bad_min = int(vals[bad_mask].min())
            bad_max = int(vals[bad_mask].max())
            cat_issues.append(f"{c}: bad={bad_count}, min={bad_min}, max={bad_max}, allowed=[0,{upper}]")
    if cat_issues:
        raise RuntimeError(
            f"[{frame_name}] categorical codes are outside fitted cardinalities. "
            f"This usually means raw and already-preprocessed rows were mixed, or preprocessing was applied twice. "
            f"Examples: {cat_issues[:5]}"
        )

    if logger is not None:
        logger.info("[%s] processed frame sanity-check passed: rows=%s", frame_name, f"{len(df):,}")


def frame_to_tabm_arrays(
    df: pd.DataFrame,
    feature_cols: List[str],
    cat_cols: List[str],
    num_cols: List[str],
    *,
    y: Optional[np.ndarray] = None,
    w: Optional[np.ndarray] = None,
) -> TabMArrays:
    x_num = None
    x_cat = None
    if num_cols:
        x_num = np.ascontiguousarray(df[num_cols].to_numpy(dtype=np.float32, copy=True))
    if cat_cols:
        x_cat = np.ascontiguousarray(df[cat_cols].to_numpy(dtype=np.int32, copy=True))
    return TabMArrays(x_num=x_num, x_cat=x_cat, y=y, w=w)


def build_default_tabm_run_params(cfg: RunConfig) -> TabMRunParams:
    return TabMRunParams(
        max_epochs=20,
        patience=5,
        batch_size=65536,
        eval_batch_size=131072,
        learning_rate=0.002,
        weight_decay=0.0003,
        d_block=512,
        n_blocks=3,
        dropout=0.10,
        k=32,
        arch_type="tabm",
        grad_clip_norm=1.0,
        num_embedding_type="linear",
        num_embedding_dim=16,
        cat_embedding_dim_max=32,
        piecewise_n_bins=48,
        piecewise_sample_size=250000,
        num_clip_value=8.0,
        use_compile=False,
    )


def _resolve_torch_device(use_gpu: bool) -> torch.device:
    if use_gpu and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)




def _get_autocast_kwargs(device: torch.device) -> Tuple[Dict[str, object], bool]:
    if device.type != "cuda":
        return {"device_type": device.type, "enabled": False}, False
    if torch.cuda.is_bf16_supported():
        return {"device_type": "cuda", "enabled": True, "dtype": torch.bfloat16}, False
    # fp16 is less stable for raw tabular pipelines with wide numeric scale; keep it off by default.
    return {"device_type": "cuda", "enabled": False}, False

def _build_tabm_model(preprocessor: TabMPreprocessor, run_params: TabMRunParams) -> CustomTabMModel:
    cat_cardinalities = [preprocessor.cat_cardinalities[c] for c in preprocessor.cat_cols]
    cat_embedding_dims = [preprocessor.cat_embedding_dims[c] for c in preprocessor.cat_cols]
    return CustomTabMModel(
        n_num_features=len(preprocessor.num_cols),
        cat_cardinalities=cat_cardinalities,
        cat_embedding_dims=cat_embedding_dims,
        num_embedding_type=preprocessor.num_embedding_type,
        num_embedding_dim=preprocessor.num_embedding_dim,
        piecewise_bins=preprocessor.piecewise_bins,
        d_out=1,
        d_block=run_params.d_block,
        n_blocks=run_params.n_blocks,
        dropout=run_params.dropout,
        k=run_params.k,
        arch_type=run_params.arch_type,
    )


def _batch_index_iterator(n_rows: int, batch_size: int, shuffle: bool, seed: int) -> Iterable[np.ndarray]:
    indices = np.arange(n_rows, dtype=np.int64)
    if shuffle:
        rng = np.random.default_rng(seed)
        rng.shuffle(indices)
    for start in range(0, n_rows, batch_size):
        yield indices[start : start + batch_size]


@torch.no_grad()
def predict_tabm_raw(
    model: nn.Module,
    arrays: TabMArrays,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    was_training = model.training
    model.eval()
    original_device = next(model.parameters()).device
    if original_device != device:
        model.to(device)

    probs_parts: List[np.ndarray] = []
    n_rows = 0 if (arrays.x_num is None and arrays.x_cat is None) else (len(arrays.x_num) if arrays.x_num is not None else len(arrays.x_cat))
    autocast_kwargs, _ = _get_autocast_kwargs(device)

    for batch_idx in _batch_index_iterator(n_rows, batch_size, shuffle=False, seed=0):
        xb_num = None if arrays.x_num is None else torch.as_tensor(arrays.x_num[batch_idx], dtype=torch.float32, device=device)
        xb_cat = None if arrays.x_cat is None else torch.as_tensor(arrays.x_cat[batch_idx], dtype=torch.long, device=device)
        with torch.autocast(**autocast_kwargs):
            logits = model(xb_num, xb_cat).squeeze(-1)
            probs = torch.sigmoid(logits).mean(dim=1)
        probs = torch.nan_to_num(probs, nan=0.5, posinf=1.0, neginf=0.0)
        probs_parts.append(probs.detach().cpu().numpy())

    probs = np.concatenate(probs_parts) if probs_parts else np.empty(0, dtype=np.float32)
    probs = np.clip(probs.astype(np.float64, copy=False), 1e-6, 1.0 - 1e-6)
    raw = _logit(probs)

    if original_device != device:
        model.to(original_device)
    if was_training:
        model.train()
    return raw.astype(np.float32, copy=False)


def fit_tabm_with_holdout(
    logger: logging.Logger,
    train_arrays: TabMArrays,
    valid_arrays: TabMArrays,
    preprocessor: TabMPreprocessor,
    run_params: TabMRunParams,
    random_seed: int,
    use_gpu: bool,
    model_name: str,
) -> Tuple[nn.Module, int, float, Dict[str, object]]:
    _seed_everything(random_seed)
    device = _resolve_torch_device(use_gpu)
    model = _build_tabm_model(preprocessor=preprocessor, run_params=run_params).to(device)
    if run_params.use_compile and hasattr(torch, "compile"):
        try:
            model = torch.compile(model)
        except Exception as e:
            logger.warning("[%s] torch.compile failed, continue without compile: %s", model_name, e)

    optimizer = torch.optim.AdamW(model.parameters(), lr=run_params.learning_rate, weight_decay=run_params.weight_decay)
    autocast_kwargs, use_grad_scaler = _get_autocast_kwargs(device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_grad_scaler)

    best_epoch = 0
    best_ap = -1.0
    best_state: Optional[Dict[str, torch.Tensor]] = None
    no_improve_epochs = 0

    n_train = 0 if (train_arrays.x_num is None and train_arrays.x_cat is None) else (len(train_arrays.x_num) if train_arrays.x_num is not None else len(train_arrays.x_cat))
    autocast_kwargs, _ = _get_autocast_kwargs(device)

    for epoch in range(1, run_params.max_epochs + 1):
        model.train()
        epoch_loss_sum = 0.0
        epoch_weight_sum = 0.0
        epoch_start = time.time()

        for step, batch_idx in enumerate(_batch_index_iterator(n_train, run_params.batch_size, shuffle=True, seed=random_seed + epoch), start=1):
            xb_num = None if train_arrays.x_num is None else torch.as_tensor(train_arrays.x_num[batch_idx], dtype=torch.float32, device=device)
            xb_cat = None if train_arrays.x_cat is None else torch.as_tensor(train_arrays.x_cat[batch_idx], dtype=torch.long, device=device)
            yb = torch.as_tensor(train_arrays.y[batch_idx], dtype=torch.float32, device=device)
            wb = torch.as_tensor(train_arrays.w[batch_idx], dtype=torch.float32, device=device)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(**autocast_kwargs):
                logits = model(xb_num, xb_cat).squeeze(-1)
                target = yb[:, None].expand_as(logits)
                weight = wb[:, None].expand_as(logits)
                loss_raw = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
                loss = (loss_raw * weight).sum() / weight.sum().clamp_min(1.0)

            if not torch.isfinite(loss):
                raise RuntimeError(f"[{model_name}] non-finite loss at epoch={epoch} step={step}")
            scaler.scale(loss).backward()
            if run_params.grad_clip_norm > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), run_params.grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()

            epoch_loss_sum += float((loss.detach().cpu().item()) * len(batch_idx))
            epoch_weight_sum += float(len(batch_idx))

        train_loss = epoch_loss_sum / max(epoch_weight_sum, 1.0)
        val_raw = predict_tabm_raw(model, valid_arrays, batch_size=run_params.eval_batch_size, device=device)
        if not np.isfinite(val_raw).all():
            bad = int((~np.isfinite(val_raw)).sum())
            raise RuntimeError(f"[{model_name}] validation prediction contains non-finite values: {bad}")
        val_ap = average_precision_score(valid_arrays.y, val_raw)
        epoch_time = time.time() - epoch_start
        logger.info("[%s] epoch=%d/%d train_loss=%.6f val_pr_auc=%.6f time_sec=%.1f", model_name, epoch, run_params.max_epochs, train_loss, val_ap, epoch_time)

        if val_ap > best_ap:
            best_ap = float(val_ap)
            best_epoch = int(epoch)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve_epochs = 0
        else:
            no_improve_epochs += 1
            if no_improve_epochs >= run_params.patience:
                logger.info("[%s] early stopping at epoch %d; best_epoch=%d best_val_pr_auc=%.6f", model_name, epoch, best_epoch, best_ap)
                break

    if best_state is None:
        raise RuntimeError(f"[{model_name}] training finished without best state")

    model.load_state_dict(best_state)
    model.to("cpu")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    used_params = {
        "max_epochs": int(run_params.max_epochs),
        "patience": int(run_params.patience),
        "batch_size": int(run_params.batch_size),
        "eval_batch_size": int(run_params.eval_batch_size),
        "learning_rate": float(run_params.learning_rate),
        "weight_decay": float(run_params.weight_decay),
        "d_block": int(run_params.d_block),
        "n_blocks": int(run_params.n_blocks),
        "dropout": float(run_params.dropout),
        "k": int(run_params.k),
        "arch_type": str(run_params.arch_type),
        "grad_clip_norm": float(run_params.grad_clip_norm),
        "num_embedding_type": str(run_params.num_embedding_type),
        "num_embedding_dim": int(run_params.num_embedding_dim),
        "cat_embedding_dim_max": int(run_params.cat_embedding_dim_max),
        "piecewise_n_bins": int(run_params.piecewise_n_bins),
        "piecewise_sample_size": int(run_params.piecewise_sample_size),
        "num_clip_value": float(run_params.num_clip_value),
        "best_epoch": int(best_epoch),
        "device": str(device),
    }
    return model, best_epoch, float(best_ap), used_params


def refit_full_tabm(
    logger: logging.Logger,
    train_arrays: TabMArrays,
    preprocessor: TabMPreprocessor,
    run_params: TabMRunParams,
    fit_epochs: int,
    random_seed: int,
    use_gpu: bool,
    model_name: str,
) -> nn.Module:
    _seed_everything(random_seed)
    device = _resolve_torch_device(use_gpu)
    model = _build_tabm_model(preprocessor=preprocessor, run_params=run_params).to(device)
    if run_params.use_compile and hasattr(torch, "compile"):
        try:
            model = torch.compile(model)
        except Exception as e:
            logger.warning("[%s] torch.compile failed in refit, continue without compile: %s", model_name, e)

    optimizer = torch.optim.AdamW(model.parameters(), lr=run_params.learning_rate, weight_decay=run_params.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    n_train = 0 if (train_arrays.x_num is None and train_arrays.x_cat is None) else (len(train_arrays.x_num) if train_arrays.x_num is not None else len(train_arrays.x_cat))
    autocast_kwargs, _ = _get_autocast_kwargs(device)

    for epoch in range(1, max(1, fit_epochs) + 1):
        model.train()
        epoch_loss_sum = 0.0
        epoch_weight_sum = 0.0
        epoch_start = time.time()
        for step, batch_idx in enumerate(_batch_index_iterator(n_train, run_params.batch_size, shuffle=True, seed=random_seed + 1000 + epoch), start=1):
            xb_num = None if train_arrays.x_num is None else torch.as_tensor(train_arrays.x_num[batch_idx], dtype=torch.float32, device=device)
            xb_cat = None if train_arrays.x_cat is None else torch.as_tensor(train_arrays.x_cat[batch_idx], dtype=torch.long, device=device)
            yb = torch.as_tensor(train_arrays.y[batch_idx], dtype=torch.float32, device=device)
            wb = torch.as_tensor(train_arrays.w[batch_idx], dtype=torch.float32, device=device)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(**autocast_kwargs):
                logits = model(xb_num, xb_cat).squeeze(-1)
                target = yb[:, None].expand_as(logits)
                weight = wb[:, None].expand_as(logits)
                loss_raw = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
                loss = (loss_raw * weight).sum() / weight.sum().clamp_min(1.0)
            if not torch.isfinite(loss):
                raise RuntimeError(f"[{model_name}/full-refit] non-finite loss at epoch={epoch} step={step}")
            scaler.scale(loss).backward()
            if run_params.grad_clip_norm > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), run_params.grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
            epoch_loss_sum += float((loss.detach().cpu().item()) * len(batch_idx))
            epoch_weight_sum += float(len(batch_idx))

        logger.info("[%s/full-refit] epoch=%d/%d train_loss=%.6f time_sec=%.1f", model_name, epoch, max(1, fit_epochs), epoch_loss_sum / max(epoch_weight_sum, 1.0), time.time() - epoch_start)

    model.to("cpu")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return model


def save_tabm_checkpoint(
    path: Path,
    model: nn.Module,
    preprocessor: TabMPreprocessor,
    run_params: TabMRunParams,
    fit_epoch: int,
) -> None:
    ckpt = {
        "state_dict": model.state_dict(),
        "feature_cols": preprocessor.feature_cols,
        "cat_cols": preprocessor.cat_cols,
        "num_cols": preprocessor.num_cols,
        "medians": preprocessor.medians,
        "num_means": preprocessor.num_means,
        "num_stds": preprocessor.num_stds,
        "num_clip_value": preprocessor.num_clip_value,
        "cat_maps": preprocessor.cat_maps,
        "cat_is_numeric": preprocessor.cat_is_numeric,
        "cat_cardinalities": preprocessor.cat_cardinalities,
        "cat_embedding_dims": preprocessor.cat_embedding_dims,
        "num_embedding_type": preprocessor.num_embedding_type,
        "num_embedding_dim": preprocessor.num_embedding_dim,
        "piecewise_bins": preprocessor.piecewise_bins,
        "run_params": asdict(run_params),
        "fit_epoch": int(fit_epoch),
    }
    torch.save(ckpt, path)


def build_pseudolabeled_pretest(
    cfg: RunConfig,
    logger: logging.Logger,
    pretest_df: pd.DataFrame,
    feature_cols: List[str],
    cat_cols: List[str],
    num_cols: List[str],
    model_main: nn.Module,
    model_recent: nn.Module,
    model_susp: nn.Module,
    model_rg: nn.Module,
    blend_weights: Tuple[float, float, float],
    eval_batch_size: int,
    use_gpu: bool,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if pretest_df.empty:
        return pd.DataFrame(), pd.DataFrame()

    pre_arrays = frame_to_tabm_arrays(pretest_df, feature_cols, cat_cols, num_cols)
    device = _resolve_torch_device(use_gpu)
    raw_main = predict_tabm_raw(model_main, pre_arrays, batch_size=eval_batch_size, device=device)
    raw_recent = predict_tabm_raw(model_recent, pre_arrays, batch_size=eval_batch_size, device=device)
    raw_susp = predict_tabm_raw(model_susp, pre_arrays, batch_size=eval_batch_size, device=device)
    raw_rg = predict_tabm_raw(model_rg, pre_arrays, batch_size=eval_batch_size, device=device)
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

    red_mask = (
        (pred_df["p_blend"] >= cfg.pseudo_red_min)
        & (pred_df["p_susp"] >= cfg.pseudo_susp_red_min)
        & (pred_df["p_rg"] >= cfg.pseudo_rg_red_min)
    )
    red = pred_df.loc[red_mask].copy()
    red["pseudo_conf"] = red["p_blend"] * red["p_susp"] * red["p_rg"]
    red = red.sort_values(["pseudo_conf", "p_blend"], ascending=False).head(cfg.pseudo_max_red)
    red["pseudo_target_raw"] = 1
    red["sample_weight_mult"] = cfg.pseudo_weight_red * (
        0.5
        + 0.5
        * ((red["p_blend"] - cfg.pseudo_red_min) / max(1e-6, 1.0 - cfg.pseudo_red_min)).clip(lower=0, upper=1)
    )

    taken_ids = set(red["event_id"].tolist())

    yellow_mask = (
        (pred_df["p_susp"] >= cfg.pseudo_yellow_susp_min)
        & (pred_df["p_rg"] <= cfg.pseudo_rg_yellow_max)
        & (pred_df["p_blend"] <= cfg.pseudo_blend_yellow_max)
        & (~pred_df["event_id"].isin(taken_ids))
    )
    yellow = pred_df.loc[yellow_mask].copy()
    yellow["pseudo_conf"] = yellow["p_susp"] * (1.0 - yellow["p_rg"]) * (1.0 - yellow["p_blend"])
    yellow = yellow.sort_values(["pseudo_conf", "p_susp"], ascending=False).head(cfg.pseudo_max_yellow)
    yellow["pseudo_target_raw"] = 0
    yellow["sample_weight_mult"] = cfg.pseudo_weight_yellow * (
        0.5
        + 0.5
        * ((yellow["p_susp"] - cfg.pseudo_yellow_susp_min) / max(1e-6, 1.0 - cfg.pseudo_yellow_susp_min)).clip(lower=0, upper=1)
    )

    taken_ids.update(yellow["event_id"].tolist())

    green_mask = (
        (pred_df["p_blend"] <= cfg.pseudo_green_max)
        & (pred_df["p_susp"] <= cfg.pseudo_susp_green_max)
        & (~pred_df["event_id"].isin(taken_ids))
    )
    green = pred_df.loc[green_mask].copy()
    green["pseudo_conf"] = (1.0 - green["p_blend"]) * (1.0 - green["p_susp"])
    green = green.sort_values(["p_susp", "p_blend"], ascending=True).head(cfg.pseudo_max_green)
    green["pseudo_target_raw"] = -1
    green["sample_weight_mult"] = cfg.pseudo_weight_green * (
        0.5
        + 0.5
        * ((cfg.pseudo_green_max - green["p_blend"]) / max(1e-6, cfg.pseudo_green_max)).clip(lower=0, upper=1)
    )

    pseudo_pred_df = pd.concat([red, yellow, green], ignore_index=True)
    if pseudo_pred_df.empty:
        logger.info("Pseudo-labeling selected 0 rows from pretest")
        return pd.DataFrame(), pred_df

    selected = pseudo_pred_df[["event_id", "pseudo_target_raw", "sample_weight_mult"]].copy()
    selected = selected.merge(pretest_df, on="event_id", how="left")
    selected["train_target_raw"] = selected["pseudo_target_raw"].astype(np.int8)
    selected["target_bin"] = (selected["train_target_raw"] == 1).astype(np.int8)
    selected["period"] = "pseudo_pretest"
    selected["is_train_sample"] = True
    selected["is_pretest"] = True
    selected["is_test"] = False
    selected["is_pseudo"] = True

    logger.info(
        "Pseudo-labeling selected rows: total=%s | red=%s | yellow=%s | green=%s",
        len(selected),
        int((selected["train_target_raw"] == 1).sum()),
        int((selected["train_target_raw"] == 0).sum()),
        int((selected["train_target_raw"] == -1).sum()),
    )
    return selected, pred_df


@dataclass
class ModelArtifacts:
    name: str
    bundle_val: TabMModelBundle
    bundle_final: TabMModelBundle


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
    note = pd.DataFrame({
        "feature": feature_cols,
        "importance_note": [
            "Feature importance is not computed for this TabM pipeline; use permutation importance on OOF/holdout if needed."
        ]
        + [""] * (len(feature_cols) - 1),
    })
    for art in model_artifacts:
        note.to_csv(output_dir / f"feature_importance_{art.name}.csv", index=False)


def _make_arrays_from_subset(
    df: pd.DataFrame,
    mask: pd.Series,
    feature_cols: List[str],
    cat_cols: List[str],
    num_cols: List[str],
    *,
    y: np.ndarray,
    w: np.ndarray,
) -> TabMArrays:
    sub = df.loc[mask, feature_cols]
    return frame_to_tabm_arrays(sub, feature_cols, cat_cols, num_cols, y=y[mask], w=w[mask])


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
    run_params = build_default_tabm_run_params(cfg)
    logger.info("TabM params:\n%s", json.dumps(asdict(run_params), ensure_ascii=False, indent=2, default=str))

    features_full = build_feature_table(cfg, logger, labels_lf, mode="full", val_cutoff=None)
    train_full_df, test_df, pretest_df = split_train_test_pretest_frames(features_full)

    features_val = build_feature_table(cfg, logger, labels_lf, mode="val_honest", val_cutoff=val_start)
    train_val_df, _, _ = split_train_test_pretest_frames(features_val)
    del features_val
    gc.collect()

    feature_cols = [c for c in train_full_df.columns if c not in META_COLS]
    if cfg.add_category_priors:
        feature_cols = [c for c in feature_cols if c != "target"]

    train_full_df, test_df, cat_cols, num_cols, full_preprocessor = preprocess_full_frames(
        train_df=train_full_df,
        test_df=test_df,
        feature_cols=feature_cols,
        cat_cols=CAT_COLS,
        run_params=run_params,
        random_seed=cfg.random_seed,
    )
    pretest_df = preprocess_extra_frame(pretest_df, preprocessor=full_preprocessor)
    validate_processed_tabm_frame(train_full_df, full_preprocessor, logger=logger, frame_name="train_full_processed")
    validate_processed_tabm_frame(pretest_df, full_preprocessor, logger=logger, frame_name="pretest_processed")
    validate_processed_tabm_frame(test_df, full_preprocessor, logger=logger, frame_name="test_processed")

    train_val_df, cat_cols_val, num_cols_val, honest_preprocessor = preprocess_honest_train_df(
        train_df=train_val_df,
        feature_cols=feature_cols,
        cat_cols=CAT_COLS,
        val_start=val_start,
        run_params=run_params,
        random_seed=cfg.random_seed,
    )

    logger.info("Features: %s", len(feature_cols))
    logger.info("Categorical features: %s", len(cat_cols))
    logger.info("Numerical features: %s", len(num_cols))
    logger.info("Train sample(full): %s", train_full_df.shape)
    logger.info("Train sample(val-honest): %s", train_val_df.shape)
    logger.info("Pretest rows: %s", pretest_df.shape)
    logger.info("Test rows: %s", test_df.shape)

    assert cat_cols == cat_cols_val
    assert set(num_cols) == set(num_cols_val)

    val_mask = train_val_df["event_ts"] >= val_start
    y_main_val_all = train_val_df["target_bin"].astype(np.int8).values

    w_main_all = make_weights(
        train_val_df["train_target_raw"].values,
        train_val_df["event_ts"].values,
        neg_sample_border=cfg.neg_sample_border,
        sample_weight_mult=train_val_df["sample_weight_mult"].values,
    )
    arrays_main_tr = _make_arrays_from_subset(train_val_df, ~val_mask, feature_cols, cat_cols, num_cols, y=y_main_val_all, w=w_main_all)
    arrays_main_val = _make_arrays_from_subset(train_val_df, val_mask, feature_cols, cat_cols, num_cols, y=y_main_val_all, w=w_main_all)
    logger.info("Main train rows: %s | Main val rows: %s", (~val_mask).sum(), val_mask.sum())
    model_main_val, best_epoch_main, ap_main, used_params_main = fit_tabm_with_holdout(
        logger=logger,
        train_arrays=arrays_main_tr,
        valid_arrays=arrays_main_val,
        preprocessor=honest_preprocessor,
        run_params=run_params,
        random_seed=cfg.random_seed,
        use_gpu=cfg.use_gpu,
        model_name="main",
    )

    recent_mask_all = (train_val_df["event_ts"] >= recent_border) | (train_val_df["train_target_raw"] != -1)
    recent_train_mask = recent_mask_all & (~val_mask)
    recent_val_mask = recent_mask_all & val_mask
    y_recent_all = train_val_df["target_bin"].astype(np.int8).values
    w_recent_all = w_main_all
    arrays_recent_tr = _make_arrays_from_subset(train_val_df, recent_train_mask, feature_cols, cat_cols, num_cols, y=y_recent_all, w=w_recent_all)
    arrays_recent_val = _make_arrays_from_subset(train_val_df, recent_val_mask, feature_cols, cat_cols, num_cols, y=y_recent_all, w=w_recent_all)
    logger.info("Recent train rows: %s | Recent val rows: %s", int(recent_train_mask.sum()), int(recent_val_mask.sum()))
    model_recent_val, best_epoch_recent, ap_recent_recentmask, used_params_recent = fit_tabm_with_holdout(
        logger=logger,
        train_arrays=arrays_recent_tr,
        valid_arrays=arrays_recent_val,
        preprocessor=honest_preprocessor,
        run_params=run_params,
        random_seed=cfg.random_seed + 1,
        use_gpu=cfg.use_gpu,
        model_name="recent",
    )

    raw_target = train_val_df["train_target_raw"].values
    y_susp_all = (raw_target != -1).astype(np.int8)
    w_susp_all = np.where(raw_target != -1, 6.0, 1.2).astype(np.float32) * train_val_df["sample_weight_mult"].values.astype(np.float32)
    arrays_susp_tr = _make_arrays_from_subset(train_val_df, ~val_mask, feature_cols, cat_cols, num_cols, y=y_susp_all, w=w_susp_all)
    arrays_susp_val = _make_arrays_from_subset(train_val_df, val_mask, feature_cols, cat_cols, num_cols, y=y_susp_all, w=w_susp_all)
    model_susp_val, best_epoch_susp, ap_susp_holdout, used_params_susp = fit_tabm_with_holdout(
        logger=logger,
        train_arrays=arrays_susp_tr,
        valid_arrays=arrays_susp_val,
        preprocessor=honest_preprocessor,
        run_params=run_params,
        random_seed=cfg.random_seed + 2,
        use_gpu=cfg.use_gpu,
        model_name="susp",
    )

    labeled_mask = train_val_df["train_target_raw"].values != -1
    labeled_train_mask = labeled_mask & (~val_mask)
    labeled_val_mask = labeled_mask & val_mask
    y_rg_all = train_val_df["target_bin"].astype(np.int8).values
    w_rg_all = np.where(train_val_df["train_target_raw"].values == 1, 2.2, 1.0).astype(np.float32) * train_val_df["sample_weight_mult"].values.astype(np.float32)
    arrays_rg_tr = _make_arrays_from_subset(train_val_df, labeled_train_mask, feature_cols, cat_cols, num_cols, y=y_rg_all, w=w_rg_all)
    arrays_rg_val = _make_arrays_from_subset(train_val_df, labeled_val_mask, feature_cols, cat_cols, num_cols, y=y_rg_all, w=w_rg_all)
    model_rg_val, best_epoch_rg, ap_rg_labeled, used_params_rg = fit_tabm_with_holdout(
        logger=logger,
        train_arrays=arrays_rg_tr,
        valid_arrays=arrays_rg_val,
        preprocessor=honest_preprocessor,
        run_params=run_params,
        random_seed=cfg.random_seed + 3,
        use_gpu=cfg.use_gpu,
        model_name="rg",
    )

    y_val_global = train_val_df.loc[val_mask, "target_bin"].astype(np.int8).values
    val_global_arrays = frame_to_tabm_arrays(train_val_df.loc[val_mask, feature_cols], feature_cols, cat_cols, num_cols)
    device = _resolve_torch_device(cfg.use_gpu)
    pred_main_val = predict_tabm_raw(model_main_val, val_global_arrays, batch_size=run_params.eval_batch_size, device=device)
    pred_recent_val = predict_tabm_raw(model_recent_val, val_global_arrays, batch_size=run_params.eval_batch_size, device=device)
    pred_susp_val = predict_tabm_raw(model_susp_val, val_global_arrays, batch_size=run_params.eval_batch_size, device=device)
    pred_rg_val = predict_tabm_raw(model_rg_val, val_global_arrays, batch_size=run_params.eval_batch_size, device=device)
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

    X_main_full = frame_to_tabm_arrays(
        train_full_df[feature_cols], feature_cols, cat_cols, num_cols,
        y=train_full_df["target_bin"].astype(np.int8).values,
        w=make_weights(train_full_df["train_target_raw"].values, train_full_df["event_ts"].values, neg_sample_border=cfg.neg_sample_border, sample_weight_mult=train_full_df["sample_weight_mult"].values),
    )

    recent_mask_full = (train_full_df["event_ts"] >= recent_border) | (train_full_df["train_target_raw"] != -1)
    X_recent_full = frame_to_tabm_arrays(
        train_full_df.loc[recent_mask_full, feature_cols], feature_cols, cat_cols, num_cols,
        y=train_full_df.loc[recent_mask_full, "target_bin"].astype(np.int8).values,
        w=make_weights(train_full_df.loc[recent_mask_full, "train_target_raw"].values, train_full_df.loc[recent_mask_full, "event_ts"].values, neg_sample_border=cfg.neg_sample_border, sample_weight_mult=train_full_df.loc[recent_mask_full, "sample_weight_mult"].values),
    )

    raw_target_full = train_full_df["train_target_raw"].values
    y_susp_full = (raw_target_full != -1).astype(np.int8)
    w_susp_full = np.where(raw_target_full != -1, 6.0, 1.2).astype(np.float32) * train_full_df["sample_weight_mult"].values.astype(np.float32)
    X_susp_full = frame_to_tabm_arrays(train_full_df[feature_cols], feature_cols, cat_cols, num_cols, y=y_susp_full, w=w_susp_full)

    labeled_mask_full = train_full_df["train_target_raw"].values != -1
    X_rg_full = frame_to_tabm_arrays(
        train_full_df.loc[labeled_mask_full, feature_cols], feature_cols, cat_cols, num_cols,
        y=train_full_df.loc[labeled_mask_full, "target_bin"].astype(np.int8).values,
        w=np.where(train_full_df.loc[labeled_mask_full, "train_target_raw"].values == 1, 2.2, 1.0).astype(np.float32) * train_full_df.loc[labeled_mask_full, "sample_weight_mult"].values.astype(np.float32),
    )

    if cfg.retrain_on_full:
        logger.info("Refit base full MAIN model...")
        model_main_base = refit_full_tabm(logger, X_main_full, full_preprocessor, run_params, best_epoch_main, cfg.random_seed, cfg.use_gpu, "main")
        logger.info("Refit base full RECENT model...")
        model_recent_base = refit_full_tabm(logger, X_recent_full, full_preprocessor, run_params, best_epoch_recent, cfg.random_seed + 1, cfg.use_gpu, "recent")
        logger.info("Refit base full SUSP model...")
        model_susp_base = refit_full_tabm(logger, X_susp_full, full_preprocessor, run_params, best_epoch_susp, cfg.random_seed + 2, cfg.use_gpu, "susp")
        logger.info("Refit base full RG model...")
        model_rg_base = refit_full_tabm(logger, X_rg_full, full_preprocessor, run_params, best_epoch_rg, cfg.random_seed + 3, cfg.use_gpu, "rg")
    else:
        model_main_base = model_main_val
        model_recent_base = model_recent_val
        model_susp_base = model_susp_val
        model_rg_base = model_rg_val

    pseudo_selected_df = pd.DataFrame()
    pseudo_pred_df = pd.DataFrame()
    train_aug_df = train_full_df.copy()

    if cfg.use_pseudolabeling:
        assert best_w is not None
        pseudo_selected_df, pseudo_pred_df = build_pseudolabeled_pretest(
            cfg=cfg,
            logger=logger,
            pretest_df=pretest_df,
            feature_cols=feature_cols,
            cat_cols=cat_cols,
            num_cols=num_cols,
            model_main=model_main_base,
            model_recent=model_recent_base,
            model_susp=model_susp_base,
            model_rg=model_rg_base,
            blend_weights=best_w,
            eval_batch_size=run_params.eval_batch_size,
            use_gpu=cfg.use_gpu,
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
            # pretest_df was already transformed by full_preprocessor before pseudo-label selection,
            # so pseudo_selected_df is already in TabM processed feature space. Re-applying
            # transform_tabm_frame here would corrupt numeric features and remap categorical ids
            # as if they were raw categories.
            train_aug_df = pd.concat([train_full_df, pseudo_selected_df[keep_cols]], ignore_index=True).sort_values(["event_ts", "event_id"]).reset_index(drop=True)
            validate_processed_tabm_frame(train_aug_df, full_preprocessor, logger=logger, frame_name="train_aug_processed")

    if cfg.use_pseudolabeling and (not pseudo_selected_df.empty):
        logger.info("Retrain full models with pseudo-labeled pretest rows...")
        X_main_aug = frame_to_tabm_arrays(
            train_aug_df[feature_cols], feature_cols, cat_cols, num_cols,
            y=train_aug_df["target_bin"].astype(np.int8).values,
            w=make_weights(train_aug_df["train_target_raw"].values, train_aug_df["event_ts"].values, neg_sample_border=cfg.neg_sample_border, sample_weight_mult=train_aug_df["sample_weight_mult"].values),
        )

        recent_mask_aug = (train_aug_df["event_ts"] >= recent_border) | (train_aug_df["train_target_raw"] != -1)
        X_recent_aug = frame_to_tabm_arrays(
            train_aug_df.loc[recent_mask_aug, feature_cols], feature_cols, cat_cols, num_cols,
            y=train_aug_df.loc[recent_mask_aug, "target_bin"].astype(np.int8).values,
            w=make_weights(train_aug_df.loc[recent_mask_aug, "train_target_raw"].values, train_aug_df.loc[recent_mask_aug, "event_ts"].values, neg_sample_border=cfg.neg_sample_border, sample_weight_mult=train_aug_df.loc[recent_mask_aug, "sample_weight_mult"].values),
        )

        raw_target_aug = train_aug_df["train_target_raw"].values
        y_susp_aug = (raw_target_aug != -1).astype(np.int8)
        w_susp_aug = np.where(raw_target_aug != -1, 6.0, 1.2).astype(np.float32) * train_aug_df["sample_weight_mult"].values.astype(np.float32)
        X_susp_aug = frame_to_tabm_arrays(train_aug_df[feature_cols], feature_cols, cat_cols, num_cols, y=y_susp_aug, w=w_susp_aug)

        labeled_mask_aug = train_aug_df["train_target_raw"].values != -1
        X_rg_aug = frame_to_tabm_arrays(
            train_aug_df.loc[labeled_mask_aug, feature_cols], feature_cols, cat_cols, num_cols,
            y=train_aug_df.loc[labeled_mask_aug, "target_bin"].astype(np.int8).values,
            w=np.where(train_aug_df.loc[labeled_mask_aug, "train_target_raw"].values == 1, 2.2, 1.0).astype(np.float32) * train_aug_df.loc[labeled_mask_aug, "sample_weight_mult"].values.astype(np.float32),
        )

        model_main_final = refit_full_tabm(logger, X_main_aug, full_preprocessor, run_params, best_epoch_main, cfg.random_seed + 10, cfg.use_gpu, "main")
        model_recent_final = refit_full_tabm(logger, X_recent_aug, full_preprocessor, run_params, best_epoch_recent, cfg.random_seed + 11, cfg.use_gpu, "recent")
        model_susp_final = refit_full_tabm(logger, X_susp_aug, full_preprocessor, run_params, best_epoch_susp, cfg.random_seed + 12, cfg.use_gpu, "susp")
        model_rg_final = refit_full_tabm(logger, X_rg_aug, full_preprocessor, run_params, best_epoch_rg, cfg.random_seed + 13, cfg.use_gpu, "rg")
    else:
        model_main_final = model_main_base
        model_recent_final = model_recent_base
        model_susp_final = model_susp_base
        model_rg_final = model_rg_base

    model_dir = cfg.output_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    save_tabm_checkpoint(model_dir / "main_tabm.pt", model_main_final, full_preprocessor, run_params, best_epoch_main)
    save_tabm_checkpoint(model_dir / "recent_tabm.pt", model_recent_final, full_preprocessor, run_params, best_epoch_recent)
    save_tabm_checkpoint(model_dir / "susp_tabm.pt", model_susp_final, full_preprocessor, run_params, best_epoch_susp)
    save_tabm_checkpoint(model_dir / "rg_tabm.pt", model_rg_final, full_preprocessor, run_params, best_epoch_rg)

    X_test = frame_to_tabm_arrays(test_df[feature_cols], feature_cols, cat_cols, num_cols)
    test_pred_main = predict_tabm_raw(model_main_final, X_test, batch_size=run_params.eval_batch_size, device=device)
    test_pred_recent = predict_tabm_raw(model_recent_final, X_test, batch_size=run_params.eval_batch_size, device=device)
    test_pred_susp = predict_tabm_raw(model_susp_final, X_test, batch_size=run_params.eval_batch_size, device=device)
    test_pred_rg = predict_tabm_raw(model_rg_final, X_test, batch_size=run_params.eval_batch_size, device=device)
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

    val_bundle_main = TabMModelBundle(model=model_main_val, preprocessor=honest_preprocessor, run_params=run_params, best_epoch=best_epoch_main, val_ap=ap_main_global, used_params=used_params_main)
    val_bundle_recent = TabMModelBundle(model=model_recent_val, preprocessor=honest_preprocessor, run_params=run_params, best_epoch=best_epoch_recent, val_ap=ap_recent_global, used_params=used_params_recent)
    val_bundle_susp = TabMModelBundle(model=model_susp_val, preprocessor=honest_preprocessor, run_params=run_params, best_epoch=best_epoch_susp, val_ap=ap_susp_global, used_params=used_params_susp)
    val_bundle_rg = TabMModelBundle(model=model_rg_val, preprocessor=honest_preprocessor, run_params=run_params, best_epoch=best_epoch_rg, val_ap=ap_rg_global, used_params=used_params_rg)

    final_bundle_main = TabMModelBundle(model=model_main_final, preprocessor=full_preprocessor, run_params=run_params, best_epoch=best_epoch_main, val_ap=ap_main_global, used_params=used_params_main)
    final_bundle_recent = TabMModelBundle(model=model_recent_final, preprocessor=full_preprocessor, run_params=run_params, best_epoch=best_epoch_recent, val_ap=ap_recent_global, used_params=used_params_recent)
    final_bundle_susp = TabMModelBundle(model=model_susp_final, preprocessor=full_preprocessor, run_params=run_params, best_epoch=best_epoch_susp, val_ap=ap_susp_global, used_params=used_params_susp)
    final_bundle_rg = TabMModelBundle(model=model_rg_final, preprocessor=full_preprocessor, run_params=run_params, best_epoch=best_epoch_rg, val_ap=ap_rg_global, used_params=used_params_rg)

    arts = [
        ModelArtifacts("main", val_bundle_main, final_bundle_main),
        ModelArtifacts("recent", val_bundle_recent, final_bundle_recent),
        ModelArtifacts("susp", val_bundle_susp, final_bundle_susp),
        ModelArtifacts("rg", val_bundle_rg, final_bundle_rg),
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
        "best_epochs": {"main": int(best_epoch_main), "recent": int(best_epoch_recent), "susp": int(best_epoch_susp), "rg": int(best_epoch_rg)},
        "used_params": {"main": used_params_main, "recent": used_params_recent, "susp": used_params_susp, "rg": used_params_rg},
        "tabm_preprocessor": {
            "num_embedding_type": full_preprocessor.num_embedding_type,
            "num_embedding_dim": full_preprocessor.num_embedding_dim,
            "cat_cardinalities": full_preprocessor.cat_cardinalities,
            "cat_embedding_dims": full_preprocessor.cat_embedding_dims,
        },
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
        json.dump({"feature_cols": feature_cols, "cat_cols": cat_cols, "num_cols": num_cols}, f, ensure_ascii=False, indent=2)

    logger.info("Done.")


def main() -> None:
    cfg = parse_args()
    logger = setup_logging(cfg.output_dir)
    train_and_validate(cfg, logger)


if __name__ == "__main__":
    main()
