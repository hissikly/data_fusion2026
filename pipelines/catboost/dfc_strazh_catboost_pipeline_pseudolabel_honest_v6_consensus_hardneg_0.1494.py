
#!/usr/bin/env python3
"""
Patched CatBoost pipeline for Data Fusion Contest 2026 / "Страж".

What this wrapper changes relative to the base pipeline:
- switches CatBoost early stopping metric from AUC to PRAUC:type=Classic
- adds cross-customer global device/session features in the enriched bucket stage
- adds a numeric hard_negative_score feature
- upweights hard greens during training based on a heuristic hard-negative mining rule
- makes pseudo-label selection more consensus-based across main/recent/susp/rg heads

Why a wrapper:
- it preserves the original, already debugged training flow
- it keeps the code diff focused on the strongest practical upgrades
- it is easier to audit and back out than a giant monolithic rewrite
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import logging
import os
import sys
import shutil
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import polars as pl
from catboost import CatBoostClassifier, Pool


ACTIVE_CFG = None
BASE_MOD = None


def _load_module(module_name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import module from {file_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(module_name, None)
        raise
    return module


@dataclass
class RunConfig:
    base_pipeline_path: Path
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

    # new knobs
    shared_device_min_customers: int = 2
    shared_session_min_customers: int = 2

    enable_hard_negative_mining: bool = True
    hard_negative_weight: float = 2.50
    hard_negative_top_quantile: float = 0.97
    hard_negative_score_min: float = 1.50

    pseudo_red_main_min: float = 0.90
    pseudo_red_recent_min: float = 0.90
    pseudo_green_main_max: float = 0.02
    pseudo_green_recent_max: float = 0.02
    pseudo_yellow_main_max: float = 0.20
    pseudo_yellow_recent_max: float = 0.20
    pseudo_consensus_min_agree: int = 4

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
    parser.add_argument(
        "--base-pipeline-path",
        type=Path,
        default=Path(__file__).with_name("dfc_strazh_catboost_pipeline_pseudolabel_honest_v5_diskbacked_full.py"),
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--cache-dir", type=Path, default=Path("cache"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs_catboost_honest_v6"))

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

    parser.add_argument("--shared-device-min-customers", type=int, default=2)
    parser.add_argument("--shared-session-min-customers", type=int, default=2)

    parser.add_argument("--disable-hard-negative-mining", action="store_true")
    parser.add_argument("--hard-negative-weight", type=float, default=2.50)
    parser.add_argument("--hard-negative-top-quantile", type=float, default=0.97)
    parser.add_argument("--hard-negative-score-min", type=float, default=1.50)

    parser.add_argument("--pseudo-red-main-min", type=float, default=0.90)
    parser.add_argument("--pseudo-red-recent-min", type=float, default=0.90)
    parser.add_argument("--pseudo-green-main-max", type=float, default=0.02)
    parser.add_argument("--pseudo-green-recent-max", type=float, default=0.02)
    parser.add_argument("--pseudo-yellow-main-max", type=float, default=0.20)
    parser.add_argument("--pseudo-yellow-recent-max", type=float, default=0.20)
    parser.add_argument("--pseudo-consensus-min-agree", type=int, default=4)

    parser.add_argument("--feature-customer-buckets", type=int, default=16)

    args = parser.parse_args()
    return RunConfig(
        base_pipeline_path=args.base_pipeline_path,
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
        shared_device_min_customers=max(2, args.shared_device_min_customers),
        shared_session_min_customers=max(2, args.shared_session_min_customers),
        enable_hard_negative_mining=not args.disable_hard_negative_mining,
        hard_negative_weight=max(1.0, float(args.hard_negative_weight)),
        hard_negative_top_quantile=float(np.clip(args.hard_negative_top_quantile, 0.50, 0.999)),
        hard_negative_score_min=float(max(0.0, args.hard_negative_score_min)),
        pseudo_red_main_min=float(np.clip(args.pseudo_red_main_min, 0.0, 1.0)),
        pseudo_red_recent_min=float(np.clip(args.pseudo_red_recent_min, 0.0, 1.0)),
        pseudo_green_main_max=float(np.clip(args.pseudo_green_main_max, 0.0, 1.0)),
        pseudo_green_recent_max=float(np.clip(args.pseudo_green_recent_max, 0.0, 1.0)),
        pseudo_yellow_main_max=float(np.clip(args.pseudo_yellow_main_max, 0.0, 1.0)),
        pseudo_yellow_recent_max=float(np.clip(args.pseudo_yellow_recent_max, 0.0, 1.0)),
        pseudo_consensus_min_agree=int(max(3, min(5, args.pseudo_consensus_min_agree))),
        feature_customer_buckets=max(1, args.feature_customer_buckets),
    )


def _catboost_params_from_notebook_patched(params_like_catboost: Dict[str, float], seed: int, use_gpu: bool, log_every: int) -> Dict[str, object]:
    params = {
        "loss_function": "Logloss",
        # CatBoost supports PRAUC for classification metrics.
        # We disable weight usage in the eval metric to keep early stopping closer
        # to the competition metric computed by sklearn.average_precision_score.
        "eval_metric": "PRAUC:type=Classic;use_weights=False",
        "custom_metric": ["AUC:type=Classic", "Logloss"],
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


def _build_global_stat_caches_patched(
    cfg: RunConfig,
    logger: logging.Logger,
    raw_bucket_dirs: Sequence[Path],
    mode: str,
    val_cutoff: Optional[pd.Timestamp] = None,
) -> Dict[str, Path]:
    base = BASE_MOD
    stat_names = [
        "desc_freq",
        "device_freq",
        "mcc_freq",
        "timezone_freq",
        "desc_amt_stats",
        "user_gap_stats",
        "same_desc_gap_stats",
        "cust_desc_rank",
        # new cross-customer / cross-session features
        "session_freq",
        "device_customer_cnt",
        "session_customer_cnt",
        "device_label_stats",
        "session_label_stats",
    ]
    paths = {name: cfg.cache_dir / base._global_stat_cache_name(name, mode, val_cutoff) for name in stat_names}
    if all(p.exists() for p in paths.values()) and (not cfg.force_rebuild_features):
        return paths

    bucket_files = base._iter_bucket_files(raw_bucket_dirs)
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

    total_ref = int(base._collect_compat(global_ref_lf.select(pl.len().alias("n"))).item(0, 0))
    if total_ref <= 0:
        global_ref_lf = all_lf
        stats_ref_lf = all_lf
        total_ref = int(base._collect_compat(all_lf.select(pl.len().alias("n"))).item(0, 0))

    logger.info("[%s] building patched global stats from %s raw bucket files...", mode, len(bucket_files))

    desc_freq = base._collect_compat(
        global_ref_lf.group_by("event_desc").len()
        .with_columns((pl.col("len") / pl.lit(float(max(total_ref, 1)))).cast(pl.Float32).alias("global_freq_event_desc"))
        .select(["event_desc", "global_freq_event_desc"])
    )
    desc_freq.write_parquet(paths["desc_freq"], compression="zstd")

    device_freq = base._collect_compat(
        global_ref_lf.group_by("device_fp").len()
        .with_columns((pl.col("len") / pl.lit(float(max(total_ref, 1)))).cast(pl.Float32).alias("global_freq_device_fp"))
        .select(["device_fp", "global_freq_device_fp"])
    )
    device_freq.write_parquet(paths["device_freq"], compression="zstd")

    mcc_freq = base._collect_compat(
        global_ref_lf.group_by("mcc_code_i").len()
        .with_columns((pl.col("len") / pl.lit(float(max(total_ref, 1)))).cast(pl.Float32).alias("global_freq_mcc"))
        .select(["mcc_code_i", "global_freq_mcc"])
    )
    mcc_freq.write_parquet(paths["mcc_freq"], compression="zstd")

    timezone_freq = base._collect_compat(
        global_ref_lf.group_by("timezone").len()
        .with_columns((pl.col("len") / pl.lit(float(max(total_ref, 1)))).cast(pl.Float32).alias("global_freq_timezone"))
        .select(["timezone", "global_freq_timezone"])
    )
    timezone_freq.write_parquet(paths["timezone_freq"], compression="zstd")

    desc_amt_stats = base._collect_compat(
        global_ref_lf.group_by("event_desc").agg([
            pl.mean("amt").cast(pl.Float32).alias("global_amt_mean_desc"),
            pl.std("amt").fill_null(0.0).cast(pl.Float32).alias("global_amt_std_desc"),
        ])
    )
    desc_amt_stats.write_parquet(paths["desc_amt_stats"], compression="zstd")

    user_gap_stats = base._collect_compat(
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

    same_desc_gap_stats = base._collect_compat(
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

    cust_desc_rank = base._collect_compat(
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

    session_ref = global_ref_lf.filter(pl.col("session_id") >= 0)

    session_freq = base._collect_compat(
        session_ref.group_by("session_id").len()
        .with_columns((pl.col("len") / pl.lit(float(max(total_ref, 1)))).cast(pl.Float32).alias("global_freq_session_id"))
        .select(["session_id", "global_freq_session_id"])
    )
    session_freq.write_parquet(paths["session_freq"], compression="zstd")

    device_customer_cnt = base._collect_compat(
        global_ref_lf.group_by("device_fp").agg([
            pl.n_unique("customer_id").cast(pl.Int32).alias("global_device_customer_cnt"),
        ])
    )
    device_customer_cnt.write_parquet(paths["device_customer_cnt"], compression="zstd")

    session_customer_cnt = base._collect_compat(
        session_ref.group_by("session_id").agg([
            pl.n_unique("customer_id").cast(pl.Int32).alias("global_session_customer_cnt"),
        ])
    )
    session_customer_cnt.write_parquet(paths["session_customer_cnt"], compression="zstd")

    labeled_train_ref = global_ref_lf.filter(pl.col("is_train_sample"))
    device_label_stats = base._collect_compat(
        labeled_train_ref.group_by("device_fp").agg([
            pl.len().cast(pl.Int32).alias("__device_total"),
            (pl.col("train_target_raw") != -1).cast(pl.Int32).sum().alias("__device_labeled"),
            (pl.col("train_target_raw") == 1).cast(pl.Int32).sum().alias("__device_red"),
        ]).with_columns([
            ((pl.col("__device_labeled") + 1.0) / (pl.col("__device_total") + 200.0)).cast(pl.Float32).alias("global_device_labeled_rate"),
            ((pl.col("__device_red") + 1.0) / (pl.col("__device_labeled") + 2.0)).cast(pl.Float32).alias("global_device_red_share_labeled"),
        ]).select(["device_fp", "global_device_labeled_rate", "global_device_red_share_labeled"])
    )
    device_label_stats.write_parquet(paths["device_label_stats"], compression="zstd")

    session_label_stats = base._collect_compat(
        labeled_train_ref.filter(pl.col("session_id") >= 0).group_by("session_id").agg([
            pl.len().cast(pl.Int32).alias("__session_total"),
            (pl.col("train_target_raw") != -1).cast(pl.Int32).sum().alias("__session_labeled"),
            (pl.col("train_target_raw") == 1).cast(pl.Int32).sum().alias("__session_red"),
        ]).with_columns([
            ((pl.col("__session_labeled") + 1.0) / (pl.col("__session_total") + 200.0)).cast(pl.Float32).alias("global_session_labeled_rate"),
            ((pl.col("__session_red") + 1.0) / (pl.col("__session_labeled") + 2.0)).cast(pl.Float32).alias("global_session_red_share_labeled"),
        ]).select(["session_id", "global_session_labeled_rate", "global_session_red_share_labeled"])
    )
    session_label_stats.write_parquet(paths["session_label_stats"], compression="zstd")

    del (
        desc_freq, device_freq, mcc_freq, timezone_freq, desc_amt_stats,
        user_gap_stats, same_desc_gap_stats, cust_desc_rank, session_freq,
        device_customer_cnt, session_customer_cnt, device_label_stats, session_label_stats,
    )
    gc.collect()
    return paths


def _prepare_enriched_feature_bucket_dirs_patched(
    cfg: RunConfig,
    logger: logging.Logger,
    labels_lf: pl.LazyFrame,
    mode: str,
    val_cutoff: Optional[pd.Timestamp] = None,
) -> Tuple[List[Path], List[Path], Dict[str, Path]]:
    base = BASE_MOD
    raw_dirs = base._prepare_raw_feature_bucket_dirs(cfg, logger, labels_lf, mode=mode, val_cutoff=val_cutoff)

    prior_specs: List[Tuple[str, Path]] = []
    prior_fill_values: Dict[str, float] = {}
    if cfg.add_category_priors:
        for key_name, expr in base.PRIOR_COL_DEFS.items():
            prior_df = base.build_prior_table(
                cfg=cfg,
                logger=logger,
                labels_lf=labels_lf,
                key_name=key_name,
                expr=expr,
                mode=mode,
                val_cutoff=val_cutoff,
                force=cfg.force_rebuild_priors,
            )
            prior_path = cfg.cache_dir / base._prior_cache_name(key_name=key_name, mode=mode, val_cutoff=val_cutoff)
            prior_specs.append((key_name, prior_path))
            for col in prior_df.columns:
                if col != key_name:
                    val = float(prior_df[col].mean()) if prior_df.height > 0 else 0.0
                    prior_fill_values[col] = val

    stat_paths = _build_global_stat_caches_patched(cfg, logger, raw_dirs, mode=mode, val_cutoff=val_cutoff)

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
                .join(pl.scan_parquet(stat_paths["session_freq"]), on="session_id", how="left")
                .join(pl.scan_parquet(stat_paths["device_customer_cnt"]), on="device_fp", how="left")
                .join(pl.scan_parquet(stat_paths["session_customer_cnt"]), on="session_id", how="left")
                .join(pl.scan_parquet(stat_paths["device_label_stats"]), on="device_fp", how="left")
                .join(pl.scan_parquet(stat_paths["session_label_stats"]), on="session_id", how="left")
            )

            bucket_df = base._collect_compat(bucket_lf)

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
                    pl.col("global_freq_session_id").fill_null(0.0),
                    pl.col("global_device_customer_cnt").fill_null(1).cast(pl.Int32),
                    pl.col("global_session_customer_cnt").fill_null(1).cast(pl.Int32),
                    pl.col("global_device_labeled_rate").fill_null(0.0),
                    pl.col("global_device_red_share_labeled").fill_null(0.0),
                    pl.col("global_session_labeled_rate").fill_null(0.0),
                    pl.col("global_session_red_share_labeled").fill_null(0.0),
                ])
                .with_columns([
                    ((pl.col("share_prev_same_desc") - pl.col("global_freq_event_desc")).cast(pl.Float32)).alias("user_desc_rate_minus_global_desc_rate"),
                    ((pl.col("share_prev_same_mcc") - pl.col("global_freq_mcc")).cast(pl.Float32)).alias("user_mcc_rate_minus_global_mcc_rate"),
                    ((pl.col("share_prev_same_timezone") - pl.col("global_freq_timezone")).cast(pl.Float32)).alias("user_timezone_share_minus_global_timezone_share"),
                    ((pl.col("share_prev_same_device") - pl.col("global_freq_device_fp")).cast(pl.Float32)).alias("user_device_share_minus_global_device_share"),
                    ((pl.col("amt") - pl.col("global_amt_mean_desc")) / (pl.col("global_amt_std_desc") + 1.0)).cast(pl.Float32).alias("amt_zscore_within_desc_global"),
                    pl.when(pl.col("user_median_prev_gap") > 0).then(pl.col("sec_since_prev_event") / (pl.col("user_median_prev_gap") + 1.0)).otherwise(0.0).cast(pl.Float32).alias("sec_since_prev_to_user_median_gap"),
                    pl.when(pl.col("user_same_desc_median_gap") > 0).then(pl.col("sec_since_prev_same_desc") / (pl.col("user_same_desc_median_gap") + 1.0)).otherwise(0.0).cast(pl.Float32).alias("sec_since_prev_to_same_desc_gap"),

                    (pl.col("global_device_customer_cnt") >= pl.lit(cfg.shared_device_min_customers)).cast(pl.Int8).alias("is_shared_device_cross_customer"),
                    pl.when(pl.col("session_id") >= 0).then(pl.col("global_session_customer_cnt") >= pl.lit(cfg.shared_session_min_customers)).otherwise(False).cast(pl.Int8).alias("is_shared_session_cross_customer"),

                    ((pl.col("cnt_prev_same_device") + 1.0) / (pl.col("global_device_customer_cnt") + 1.0)).cast(pl.Float32).alias("user_device_cnt_vs_global_device_customers"),
                    pl.when(pl.col("session_id") >= 0)
                    .then((pl.col("cnt_prev_same_session") + 1.0) / (pl.col("global_session_customer_cnt") + 1.0))
                    .otherwise(0.0)
                    .cast(pl.Float32)
                    .alias("user_session_cnt_vs_global_session_customers"),

                    (pl.col("global_device_red_share_labeled") - pl.col("cust_prev_red_lbl_rate")).cast(pl.Float32).alias("device_red_share_minus_user_red_rate"),
                    (pl.col("global_session_red_share_labeled") - pl.col("cust_prev_red_lbl_rate")).cast(pl.Float32).alias("session_red_share_minus_user_red_rate"),
                ])
                .with_columns([
                    (
                        pl.col("same_desc_red_recent_flag").cast(pl.Float32) * 1.20
                        + pl.col("same_mcc_red_recent_flag").cast(pl.Float32) * 0.90
                        + pl.col("device_changed_but_session_same").cast(pl.Float32) * 0.80
                        + pl.col("timezone_changed_but_device_same").cast(pl.Float32) * 0.55
                        + pl.col("same_device_but_timezone_new").cast(pl.Float32) * 0.70
                        + (pl.col("burst_events_30m") >= 3).cast(pl.Float32) * 0.40
                        + (pl.col("burst_events_2h") >= 5).cast(pl.Float32) * 0.25
                        + pl.col("is_unusual_hour_for_user").cast(pl.Float32) * 0.35
                        + pl.col("is_unusual_weekday_for_user").cast(pl.Float32) * 0.25
                        + pl.col("is_shared_device_cross_customer").cast(pl.Float32) * 0.35
                        + pl.col("is_shared_session_cross_customer").cast(pl.Float32) * 0.20
                        + (pl.col("global_device_red_share_labeled") * 2.5).cast(pl.Float32)
                        + (pl.col("global_session_red_share_labeled") * 2.0).cast(pl.Float32)
                        + pl.col("amt_zscore_within_desc_global").abs().clip(0.0, 6.0).cast(pl.Float32) * 0.08
                    ).cast(pl.Float32).alias("hard_negative_score")
                ])
            )

            bucket_df.write_parquet(enriched_dir / bucket_file.name, compression="zstd")
            del bucket_df
            gc.collect()

        success_path.write_text("ok\n", encoding="utf-8")
        enriched_dirs.append(enriched_dir)

    return enriched_dirs, [p for _, p in prior_specs], stat_paths


def _apply_hard_negative_mining(df: pd.DataFrame, val_start: Optional[pd.Timestamp] = None) -> pd.DataFrame:
    cfg = ACTIVE_CFG
    if cfg is None or not getattr(cfg, "enable_hard_negative_mining", False):
        return df
    if "hard_negative_score" not in df.columns or "train_target_raw" not in df.columns:
        return df

    score = pd.to_numeric(df["hard_negative_score"], errors="coerce").fillna(0.0).astype(np.float32).values
    green_mask = (df["train_target_raw"].values == -1)

    if val_start is not None and "event_ts" in df.columns:
        eligible_mask = green_mask & (pd.to_datetime(df["event_ts"]).values < np.datetime64(val_start))
    else:
        eligible_mask = green_mask

    if not np.any(eligible_mask):
        return df

    eligible_scores = score[eligible_mask]
    cutoff = float(np.quantile(eligible_scores, cfg.hard_negative_top_quantile))
    cutoff = max(cutoff, float(cfg.hard_negative_score_min))

    selected = eligible_mask & (score >= cutoff)
    if not np.any(selected):
        return df

    if "sample_weight_mult" not in df.columns:
        df["sample_weight_mult"] = 1.0

    df.loc[selected, "sample_weight_mult"] = (
        df.loc[selected, "sample_weight_mult"].astype(np.float32) * np.float32(cfg.hard_negative_weight)
    )
    df["is_hard_negative_mined"] = 0
    df.loc[selected, "is_hard_negative_mined"] = 1
    return df


def preprocess_honest_train_df_patched(
    train_df: pd.DataFrame,
    feature_cols: List[str],
    cat_cols: List[str],
    val_start: pd.Timestamp,
):
    df, cat_cols_out, num_cols, medians = BASE_MOD.preprocess_honest_train_df(
        train_df=train_df,
        feature_cols=feature_cols,
        cat_cols=cat_cols,
        val_start=val_start,
    )
    df = _apply_hard_negative_mining(df, val_start=val_start)
    return df, cat_cols_out, num_cols, medians


def preprocess_full_frames_patched(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: List[str],
    cat_cols: List[str],
):
    tr, te, cat_cols_out, num_cols, medians = BASE_MOD.preprocess_full_frames(
        train_df=train_df,
        test_df=test_df,
        feature_cols=feature_cols,
        cat_cols=cat_cols,
    )
    tr = _apply_hard_negative_mining(tr, val_start=None)
    return tr, te, cat_cols_out, num_cols, medians


def _empty_keep_df(keep_cols: Sequence[str]) -> pd.DataFrame:
    out = pd.DataFrame({c: pd.Series(dtype="float64") for c in keep_cols})
    for c in ("event_id", "customer_id"):
        if c in out.columns:
            out[c] = out[c].astype("int64")
    return out


def _event_id_set(df: pd.DataFrame) -> set[int]:
    return set(df["event_id"].tolist()) if (not df.empty and "event_id" in df.columns) else set()


def _finalize_top_candidates(candidates: pd.DataFrame, top_n: int, sort_cols: List[str], ascending: List[bool], oversample_factor: int = 3) -> pd.DataFrame:
    if candidates.empty:
        return candidates
    keep_n = max(top_n, min(len(candidates), max(top_n * oversample_factor, top_n + 2048)))
    return candidates.sort_values(sort_cols, ascending=ascending).head(keep_n).reset_index(drop=True)


def _append_consensus_columns(pred_df: pd.DataFrame, cfg: RunConfig) -> pd.DataFrame:
    pred_df = pred_df.copy()

    red_votes = (
        (pred_df["p_blend"] >= cfg.pseudo_red_min).astype(np.int8)
        + (pred_df["p_main"] >= cfg.pseudo_red_main_min).astype(np.int8)
        + (pred_df["p_recent"] >= cfg.pseudo_red_recent_min).astype(np.int8)
        + (pred_df["p_susp"] >= cfg.pseudo_susp_red_min).astype(np.int8)
        + (pred_df["p_rg"] >= cfg.pseudo_rg_red_min).astype(np.int8)
    )

    yellow_votes = (
        (pred_df["p_susp"] >= cfg.pseudo_yellow_susp_min).astype(np.int8)
        + (pred_df["p_rg"] <= cfg.pseudo_rg_yellow_max).astype(np.int8)
        + (pred_df["p_blend"] <= cfg.pseudo_blend_yellow_max).astype(np.int8)
        + (pred_df["p_main"] <= cfg.pseudo_yellow_main_max).astype(np.int8)
        + (pred_df["p_recent"] <= cfg.pseudo_yellow_recent_max).astype(np.int8)
    )

    green_votes = (
        (pred_df["p_blend"] <= cfg.pseudo_green_max).astype(np.int8)
        + (pred_df["p_main"] <= cfg.pseudo_green_main_max).astype(np.int8)
        + (pred_df["p_recent"] <= cfg.pseudo_green_recent_max).astype(np.int8)
        + (pred_df["p_susp"] <= cfg.pseudo_susp_green_max).astype(np.int8)
    )

    pred_df["red_agree"] = red_votes.astype(np.int8)
    pred_df["yellow_agree"] = yellow_votes.astype(np.int8)
    pred_df["green_agree"] = green_votes.astype(np.int8)
    return pred_df


def _split_pseudo_candidates(pred_df: pd.DataFrame, cfg: RunConfig) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    pred_df = _append_consensus_columns(pred_df, cfg)

    red_mask = pred_df["red_agree"] >= cfg.pseudo_consensus_min_agree
    red = pred_df.loc[red_mask].copy()
    if not red.empty:
        red["pseudo_conf"] = (
            red["p_blend"] * red["p_susp"] * red["p_rg"]
            * (0.75 + 0.25 * (red["p_main"] + red["p_recent"]) / 2.0)
            * (red["red_agree"] / 5.0)
        )

    taken_red = set(red["event_id"].tolist()) if not red.empty else set()

    yellow_need = max(4, cfg.pseudo_consensus_min_agree)
    yellow_mask = (pred_df["yellow_agree"] >= yellow_need) & (~pred_df["event_id"].isin(taken_red))
    yellow = pred_df.loc[yellow_mask].copy()
    if not yellow.empty:
        yellow["pseudo_conf"] = (
            yellow["p_susp"]
            * (1.0 - yellow["p_rg"])
            * (1.0 - yellow["p_blend"])
            * (1.0 - yellow["p_main"])
            * (1.0 - yellow["p_recent"])
            * (yellow["yellow_agree"] / 5.0)
        )

    taken_y = taken_red | (set(yellow["event_id"].tolist()) if not yellow.empty else set())

    green_need = max(3, cfg.pseudo_consensus_min_agree - 1)
    green_mask = (pred_df["green_agree"] >= green_need) & (~pred_df["event_id"].isin(taken_y))
    green = pred_df.loc[green_mask].copy()
    if not green.empty:
        green["pseudo_conf"] = (
            (1.0 - green["p_blend"])
            * (1.0 - green["p_main"])
            * (1.0 - green["p_recent"])
            * (1.0 - green["p_susp"])
            * (green["green_agree"] / 4.0)
        )

    return red, yellow, green


def _score_pretest_bucketwise_patched(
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
):
    base = BASE_MOD
    pred_chunks_dir = cfg.output_dir / "pretest_prediction_chunks"
    if pred_chunks_dir.exists():
        shutil.rmtree(pred_chunks_dir, ignore_errors=True)
    pred_chunks_dir.mkdir(parents=True, exist_ok=True)

    keep_cols = [
        "event_id", "customer_id", "event_ts",
        "raw_main", "raw_recent", "raw_susp", "raw_rg", "raw_prod", "raw_blend",
        "p_main", "p_recent", "p_susp", "p_rg", "p_blend",
        "red_agree", "yellow_agree", "green_agree", "pseudo_conf",
    ]

    red_keep = _empty_keep_df(keep_cols)
    yellow_keep = _empty_keep_df(keep_cols)
    green_keep = _empty_keep_df(keep_cols)

    bucket_files = base._iter_bucket_files(full_bucket_dirs)
    logger.info("Scoring pretest bucket-wise over %s enriched bucket files (consensus pseudo mode)...", len(bucket_files))

    w_m, w_r, w_p = blend_weights

    for i, bucket_file in enumerate(bucket_files, start=1):
        pre_pl = base._collect_compat(pl.scan_parquet(bucket_file).filter(pl.col("is_pretest")))
        if pre_pl.height == 0:
            continue

        pre_df = pre_pl.to_pandas()
        del pre_pl
        gc.collect()

        pre_df["event_ts"] = pd.to_datetime(pre_df["event_ts"])
        pre_df = BASE_MOD.preprocess_extra_frame(pre_df, feature_cols=feature_cols, cat_cols=cat_cols, medians=medians)

        X_pre = BASE_MOD.sanitize_categorical_matrix(pre_df[feature_cols], cat_cols)
        pre_pool = Pool(X_pre, cat_features=cat_cols, feature_names=feature_cols)
        raw_main = model_main.predict(pre_pool, prediction_type="RawFormulaVal")
        raw_recent = model_recent.predict(pre_pool, prediction_type="RawFormulaVal")
        raw_susp = model_susp.predict(pre_pool, prediction_type="RawFormulaVal")
        raw_rg = model_rg.predict(pre_pool, prediction_type="RawFormulaVal")
        raw_prod = BASE_MOD._logit(BASE_MOD._sigmoid(raw_susp) * BASE_MOD._sigmoid(raw_rg))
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
        pred_df["p_main"] = BASE_MOD._sigmoid(pred_df["raw_main"].values)
        pred_df["p_recent"] = BASE_MOD._sigmoid(pred_df["raw_recent"].values)
        pred_df["p_susp"] = BASE_MOD._sigmoid(pred_df["raw_susp"].values)
        pred_df["p_rg"] = BASE_MOD._sigmoid(pred_df["raw_rg"].values)
        pred_df["p_blend"] = BASE_MOD._sigmoid(pred_df["raw_blend"].values)

        red_chunk, yellow_chunk, green_chunk = _split_pseudo_candidates(pred_df, cfg)
        pred_df.to_parquet(pred_chunks_dir / f"{bucket_file.stem}.parquet", index=False)

        if not red_chunk.empty:
            red_keep = pd.concat([red_keep, red_chunk[keep_cols]], ignore_index=True)
            red_keep = _finalize_top_candidates(red_keep, cfg.pseudo_max_red, ["pseudo_conf", "p_blend"], [False, False])

        taken_red = _event_id_set(red_keep)

        if not yellow_chunk.empty:
            yellow_chunk = yellow_chunk.loc[~yellow_chunk["event_id"].isin(taken_red)]
            yellow_keep = pd.concat([yellow_keep, yellow_chunk[keep_cols]], ignore_index=True)
            yellow_keep = _finalize_top_candidates(yellow_keep, cfg.pseudo_max_yellow, ["pseudo_conf", "p_susp"], [False, False])

        taken_y = _event_id_set(red_keep) | _event_id_set(yellow_keep)
        if not green_chunk.empty:
            green_chunk = green_chunk.loc[~green_chunk["event_id"].isin(taken_y)]
            green_keep = pd.concat([green_keep, green_chunk[keep_cols]], ignore_index=True)
            green_keep = _finalize_top_candidates(green_keep, cfg.pseudo_max_green, ["pseudo_conf", "p_blend"], [False, True])

        logger.info(
            "Pretest score bucket %s/%s -> rows=%s | red_cand=%s | yellow_cand=%s | green_cand=%s",
            i, len(bucket_files), len(pre_df), len(red_keep), len(yellow_keep), len(green_keep),
        )
        del pre_df, X_pre, pre_pool, pred_df, red_chunk, yellow_chunk, green_chunk
        gc.collect()

    red_keep = red_keep.sort_values(["pseudo_conf", "p_blend"], ascending=False).head(cfg.pseudo_max_red).copy() if not red_keep.empty else red_keep
    red_keep["pseudo_target_raw"] = 1
    if not red_keep.empty:
        red_keep["sample_weight_mult"] = cfg.pseudo_weight_red * (
            0.5
            + 0.5 * ((red_keep["p_blend"] - cfg.pseudo_red_min) / max(1e-6, 1.0 - cfg.pseudo_red_min)).clip(lower=0, upper=1)
        ) * (0.75 + 0.25 * (red_keep["red_agree"] / 5.0))

    taken_ids = _event_id_set(red_keep)

    if not yellow_keep.empty:
        yellow_keep = yellow_keep.loc[~yellow_keep["event_id"].isin(taken_ids)].sort_values(
            ["pseudo_conf", "p_susp"], ascending=False
        ).head(cfg.pseudo_max_yellow).copy()
        yellow_keep["pseudo_target_raw"] = 0
        yellow_keep["sample_weight_mult"] = cfg.pseudo_weight_yellow * (
            0.5
            + 0.5 * ((yellow_keep["p_susp"] - cfg.pseudo_yellow_susp_min) / max(1e-6, 1.0 - cfg.pseudo_yellow_susp_min)).clip(lower=0, upper=1)
        ) * (0.75 + 0.25 * (yellow_keep["yellow_agree"] / 5.0))
        taken_ids.update(yellow_keep["event_id"].tolist())

    if not green_keep.empty:
        green_keep = green_keep.loc[~green_keep["event_id"].isin(taken_ids)].sort_values(
            ["pseudo_conf", "p_blend"], ascending=[False, True]
        ).head(cfg.pseudo_max_green).copy()
        green_keep["pseudo_target_raw"] = -1
        green_keep["sample_weight_mult"] = cfg.pseudo_weight_green * (
            0.5
            + 0.5 * ((cfg.pseudo_green_max - green_keep["p_blend"]) / max(1e-6, cfg.pseudo_green_max)).clip(lower=0, upper=1)
        ) * (0.75 + 0.25 * (green_keep["green_agree"] / 4.0))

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


def _patch_base_module(base_mod) -> None:
    base_mod._catboost_params_from_notebook = _catboost_params_from_notebook_patched
    base_mod._build_global_stat_caches = _build_global_stat_caches_patched
    base_mod._prepare_enriched_feature_bucket_dirs = _prepare_enriched_feature_bucket_dirs_patched
    base_mod.preprocess_honest_train_df = preprocess_honest_train_df_patched
    base_mod.preprocess_full_frames = preprocess_full_frames_patched
    base_mod._score_pretest_bucketwise = _score_pretest_bucketwise_patched


def main() -> None:
    global ACTIVE_CFG, BASE_MOD
    cfg = parse_args()
    ACTIVE_CFG = cfg

    if not cfg.base_pipeline_path.exists():
        raise FileNotFoundError(f"Base pipeline not found: {cfg.base_pipeline_path}")

    BASE_MOD = _load_module("strazh_catboost_base_v5", cfg.base_pipeline_path)
    _patch_base_module(BASE_MOD)

    logger = BASE_MOD.setup_logging(cfg.output_dir)
    logger.info("Using patched base pipeline: %s", cfg.base_pipeline_path.resolve())
    logger.info("Patched config:\n%s", json.dumps(asdict(cfg), ensure_ascii=False, indent=2, default=str))

    BASE_MOD.train_and_validate(cfg, logger)


if __name__ == "__main__":
    main()
