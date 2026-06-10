
#!/usr/bin/env python3
"""
Standalone LightGBM pipeline for Data Fusion Contest 2026 / "Страж".

This script is a from-scratch LightGBM rewrite inspired by the CatBoost v6 wrapper:
- honest time split with AP (PR-AUC / average_precision_score) early stopping
- extra global device/session statistics
- hard-negative mining for difficult greens
- 4-head model family:
    * main   : red vs (yellow + green)
    * recent : red vs (yellow + green), trained on recent slice
    * susp   : (red + yellow) vs green
    * rg     : red vs yellow
- consensus pseudo-labeling on pretest
- final full retrain + test scoring

Important difference:
The uploaded v6 file is only a wrapper that patches an unseen base CatBoost pipeline and
delegates the real work to `train_and_validate(...)`. Because that base file was not provided,
this LightGBM version is implemented as a standalone pipeline instead of a 1:1 patch.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
import math
import os
import re
import shutil
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
from sklearn.metrics import average_precision_score


EXPECTED_COLUMNS = [
    "customer_id",
    "event_id",
    "event_dttm",
    "event_type_nm",
    "event_desc",
    "channel_indicator_type",
    "channel_indicator_sub_type",
    "operaton_amt",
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
    "screen_size",
    "developer_tools",
    "phone_voip_call_state",
    "web_rdp_connection",
    "compromised",
]

META_COLS = {
    "customer_id",
    "event_id",
    "event_ts",
    "period",
    "train_target_raw",
    "sample_weight_mult",
}

DEFAULT_CAT_COLS = [
    "event_type_nm",
    "event_desc",
    "channel_indicator_type",
    "channel_indicator_sub_type",
    "currency_iso_cd",
    "mcc_code",
    "pos_cd",
    "accept_language_primary",
    "browser_language_primary",
    "timezone",
    "operating_system_type",
    "device_system_version_major",
]


@dataclass
class RunConfig:
    data_dir: Path
    cache_dir: Path
    output_dir: Path

    # explicit overrides; if omitted we try to auto-discover files
    pretrain_glob: Optional[str] = None
    train_glob: Optional[str] = None
    pretest_path: Optional[Path] = None
    test_path: Optional[Path] = None
    labels_path: Optional[Path] = None

    val_start: str = "2025-05-01 00:00:00"
    recent_border: str = "2025-02-01 00:00:00"
    neg_sample_border: str = "2025-04-01 00:00:00"
    neg_sample_mod_recent: int = 10
    neg_sample_mod_old: int = 30

    force_rebuild_features: bool = False
    force_rebuild_stats: bool = False
    force_rebuild_models: bool = False

    seed: int = 42
    use_gpu: bool = True
    num_threads: int = max(1, (os.cpu_count() or 8) - 1)

    # LightGBM
    num_boost_round: int = 4000
    early_stopping_rounds: int = 250
    learning_rate: float = 0.03
    num_leaves: int = 255
    min_data_in_leaf: int = 64
    feature_fraction: float = 0.85
    bagging_fraction: float = 0.85
    bagging_freq: int = 1
    lambda_l1: float = 0.0
    lambda_l2: float = 8.0
    max_bin: int = 255

    retrain_on_full: bool = True
    use_pseudolabeling: bool = True

    # pseudo thresholds, intentionally close to v6
    pseudo_red_min: float = 0.995
    pseudo_susp_red_min: float = 0.98
    pseudo_rg_red_min: float = 0.90
    pseudo_green_max: float = 0.005
    pseudo_susp_green_max: float = 0.02
    pseudo_yellow_susp_min: float = 0.98
    pseudo_rg_yellow_max: float = 0.08
    pseudo_blend_yellow_max: float = 0.25
    pseudo_red_main_min: float = 0.90
    pseudo_red_recent_min: float = 0.90
    pseudo_green_main_max: float = 0.02
    pseudo_green_recent_max: float = 0.02
    pseudo_yellow_main_max: float = 0.20
    pseudo_yellow_recent_max: float = 0.20
    pseudo_consensus_min_agree: int = 4

    pseudo_max_red: int = 15000
    pseudo_max_yellow: int = 25000
    pseudo_max_green: int = 120000
    pseudo_weight_red: float = 0.80
    pseudo_weight_yellow: float = 0.60
    pseudo_weight_green: float = 0.35

    enable_hard_negative_mining: bool = True
    hard_negative_weight: float = 2.50
    hard_negative_top_quantile: float = 0.97
    hard_negative_score_min: float = 1.50

    shared_device_min_customers: int = 2
    shared_session_min_customers: int = 2

    log_every: int = 200

    def val_start_ts(self) -> pd.Timestamp:
        return pd.Timestamp(self.val_start)

    def recent_border_ts(self) -> pd.Timestamp:
        return pd.Timestamp(self.recent_border)

    def neg_sample_border_ts(self) -> pd.Timestamp:
        return pd.Timestamp(self.neg_sample_border)


def parse_args() -> RunConfig:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--cache-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)

    p.add_argument("--pretrain-glob", type=str, default=None)
    p.add_argument("--train-glob", type=str, default=None)
    p.add_argument("--pretest-path", type=Path, default=None)
    p.add_argument("--test-path", type=Path, default=None)
    p.add_argument("--labels-path", type=Path, default=None)

    p.add_argument("--val-start", type=str, default="2025-05-01 00:00:00")
    p.add_argument("--recent-border", type=str, default="2025-02-01 00:00:00")
    p.add_argument("--neg-sample-border", type=str, default="2025-04-01 00:00:00")
    p.add_argument("--neg-sample-mod-recent", type=int, default=10)
    p.add_argument("--neg-sample-mod-old", type=int, default=30)

    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--num-threads", type=int, default=max(1, (os.cpu_count() or 8) - 1))

    p.add_argument("--force-rebuild-features", action="store_true")
    p.add_argument("--force-rebuild-stats", action="store_true")
    p.add_argument("--force-rebuild-models", action="store_true")
    p.add_argument("--no-retrain-on-full", action="store_true")
    p.add_argument("--no-pseudolabeling", action="store_true")

    p.add_argument("--num-boost-round", type=int, default=4000)
    p.add_argument("--early-stopping-rounds", type=int, default=250)
    p.add_argument("--learning-rate", type=float, default=0.03)
    p.add_argument("--num-leaves", type=int, default=255)
    p.add_argument("--min-data-in-leaf", type=int, default=64)
    p.add_argument("--feature-fraction", type=float, default=0.85)
    p.add_argument("--bagging-fraction", type=float, default=0.85)
    p.add_argument("--bagging-freq", type=int, default=1)
    p.add_argument("--lambda-l1", type=float, default=0.0)
    p.add_argument("--lambda-l2", type=float, default=8.0)
    p.add_argument("--max-bin", type=int, default=255)

    p.add_argument("--pseudo-red-min", type=float, default=0.995)
    p.add_argument("--pseudo-susp-red-min", type=float, default=0.98)
    p.add_argument("--pseudo-rg-red-min", type=float, default=0.90)
    p.add_argument("--pseudo-green-max", type=float, default=0.005)
    p.add_argument("--pseudo-susp-green-max", type=float, default=0.02)
    p.add_argument("--pseudo-yellow-susp-min", type=float, default=0.98)
    p.add_argument("--pseudo-rg-yellow-max", type=float, default=0.08)
    p.add_argument("--pseudo-blend-yellow-max", type=float, default=0.25)
    p.add_argument("--pseudo-red-main-min", type=float, default=0.90)
    p.add_argument("--pseudo-red-recent-min", type=float, default=0.90)
    p.add_argument("--pseudo-green-main-max", type=float, default=0.02)
    p.add_argument("--pseudo-green-recent-max", type=float, default=0.02)
    p.add_argument("--pseudo-yellow-main-max", type=float, default=0.20)
    p.add_argument("--pseudo-yellow-recent-max", type=float, default=0.20)
    p.add_argument("--pseudo-consensus-min-agree", type=int, default=4)
    p.add_argument("--pseudo-max-red", type=int, default=15000)
    p.add_argument("--pseudo-max-yellow", type=int, default=25000)
    p.add_argument("--pseudo-max-green", type=int, default=120000)
    p.add_argument("--pseudo-weight-red", type=float, default=0.80)
    p.add_argument("--pseudo-weight-yellow", type=float, default=0.60)
    p.add_argument("--pseudo-weight-green", type=float, default=0.35)

    p.add_argument("--disable-hard-negative-mining", action="store_true")
    p.add_argument("--hard-negative-weight", type=float, default=2.50)
    p.add_argument("--hard-negative-top-quantile", type=float, default=0.97)
    p.add_argument("--hard-negative-score-min", type=float, default=1.50)
    p.add_argument("--shared-device-min-customers", type=int, default=2)
    p.add_argument("--shared-session-min-customers", type=int, default=2)

    a = p.parse_args()
    return RunConfig(
        data_dir=a.data_dir,
        cache_dir=a.cache_dir,
        output_dir=a.output_dir,
        pretrain_glob=a.pretrain_glob,
        train_glob=a.train_glob,
        pretest_path=a.pretest_path,
        test_path=a.test_path,
        labels_path=a.labels_path,
        val_start=a.val_start,
        recent_border=a.recent_border,
        neg_sample_border=a.neg_sample_border,
        neg_sample_mod_recent=a.neg_sample_mod_recent,
        neg_sample_mod_old=a.neg_sample_mod_old,
        force_rebuild_features=a.force_rebuild_features,
        force_rebuild_stats=a.force_rebuild_stats,
        force_rebuild_models=a.force_rebuild_models,
        seed=a.seed,
        use_gpu=not a.cpu,
        num_threads=max(1, a.num_threads),
        num_boost_round=a.num_boost_round,
        early_stopping_rounds=a.early_stopping_rounds,
        learning_rate=a.learning_rate,
        num_leaves=a.num_leaves,
        min_data_in_leaf=a.min_data_in_leaf,
        feature_fraction=a.feature_fraction,
        bagging_fraction=a.bagging_fraction,
        bagging_freq=a.bagging_freq,
        lambda_l1=a.lambda_l1,
        lambda_l2=a.lambda_l2,
        max_bin=a.max_bin,
        retrain_on_full=not a.no_retrain_on_full,
        use_pseudolabeling=not a.no_pseudolabeling,
        pseudo_red_min=a.pseudo_red_min,
        pseudo_susp_red_min=a.pseudo_susp_red_min,
        pseudo_rg_red_min=a.pseudo_rg_red_min,
        pseudo_green_max=a.pseudo_green_max,
        pseudo_susp_green_max=a.pseudo_susp_green_max,
        pseudo_yellow_susp_min=a.pseudo_yellow_susp_min,
        pseudo_rg_yellow_max=a.pseudo_rg_yellow_max,
        pseudo_blend_yellow_max=a.pseudo_blend_yellow_max,
        pseudo_red_main_min=a.pseudo_red_main_min,
        pseudo_red_recent_min=a.pseudo_red_recent_min,
        pseudo_green_main_max=a.pseudo_green_main_max,
        pseudo_green_recent_max=a.pseudo_green_recent_max,
        pseudo_yellow_main_max=a.pseudo_yellow_main_max,
        pseudo_yellow_recent_max=a.pseudo_yellow_recent_max,
        pseudo_consensus_min_agree=max(3, min(5, a.pseudo_consensus_min_agree)),
        pseudo_max_red=a.pseudo_max_red,
        pseudo_max_yellow=a.pseudo_max_yellow,
        pseudo_max_green=a.pseudo_max_green,
        pseudo_weight_red=a.pseudo_weight_red,
        pseudo_weight_yellow=a.pseudo_weight_yellow,
        pseudo_weight_green=a.pseudo_weight_green,
        enable_hard_negative_mining=not a.disable_hard_negative_mining,
        hard_negative_weight=max(1.0, a.hard_negative_weight),
        hard_negative_top_quantile=float(np.clip(a.hard_negative_top_quantile, 0.50, 0.999)),
        hard_negative_score_min=max(0.0, a.hard_negative_score_min),
        shared_device_min_customers=max(2, a.shared_device_min_customers),
        shared_session_min_customers=max(2, a.shared_session_min_customers),
    )


def setup_logging(output_dir: Path) -> logging.Logger:
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("strazh_lgb")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    fh = logging.FileHandler(output_dir / "run.log", encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    return logger


def stable_hash_to_int(value: object, mod: int = 2_147_483_647) -> int:
    s = str(value).encode("utf-8", errors="ignore")
    return int(hashlib.md5(s).hexdigest()[:12], 16) % mod


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50.0, 50.0)))


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def optimize_frame_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    out = df
    for col in out.columns:
        dt = out[col].dtype
        if pd.api.types.is_float_dtype(dt):
            out[col] = pd.to_numeric(out[col], downcast="float")
        elif pd.api.types.is_integer_dtype(dt):
            out[col] = pd.to_numeric(out[col], downcast="integer")
        elif col in DEFAULT_CAT_COLS and dt == object:
            out[col] = out[col].astype("category")
    return out


def _scan_concat(paths: Sequence[Path], columns: Sequence[str]) -> pl.LazyFrame:
    return pl.concat([pl.scan_parquet(str(p)).select(list(columns)) for p in paths], how="vertical_relaxed")


def _filtered_scan(paths: Sequence[Path], columns: Sequence[str], val_cutoff: Optional[pd.Timestamp]) -> pl.LazyFrame:
    lf = _scan_concat(paths, columns)
    if val_cutoff is not None and "event_ts" in columns:
        cutoff_expr = pl.lit(val_cutoff.to_pydatetime()).cast(pl.Datetime)
        lf = lf.filter(pl.col("event_ts") < cutoff_expr)
    return lf


def collect_streaming(lf: pl.LazyFrame) -> pl.DataFrame:
    try:
        return lf.collect(streaming=True)
    except TypeError:
        return lf.collect()


def _find_paths_by_glob(root: Path, pattern: Optional[str]) -> List[Path]:
    if not pattern:
        return []
    return sorted([p for p in root.glob(pattern) if p.is_file()])


def discover_input_paths(cfg: RunConfig, logger: logging.Logger) -> Dict[str, object]:
    root = cfg.data_dir

    def _auto_find_labels() -> Optional[Path]:
        candidates = []
        for p in root.rglob("*"):
            if p.is_file() and p.suffix.lower() in {".csv", ".parquet"}:
                name = p.name.lower()
                if any(tok in name for tok in ["target", "label", "markup"]):
                    candidates.append(p)
        for p in sorted(candidates, key=lambda x: (x.suffix != ".csv", len(x.name))):
            try:
                if p.suffix.lower() == ".csv":
                    df = pd.read_csv(p, nrows=5)
                else:
                    df = pl.read_parquet(p, n_rows=5).to_pandas()
                cols = set(df.columns)
                if {"event_id", "target"}.issubset(cols):
                    return p
            except Exception:
                continue
        return None

    def _auto_find_one(keywords: Sequence[str], forbidden: Sequence[str] = ()) -> Optional[Path]:
        candidates = []
        for p in root.rglob("*.parquet"):
            name = p.name.lower()
            if all(k in name for k in keywords) and not any(f in name for f in forbidden):
                candidates.append(p)
        if candidates:
            return sorted(candidates)[0]
        return None

    def _auto_find_many(train_like: bool, pretrain_like: bool) -> List[Path]:
        out = []
        forbidden = ["target", "label", "labels", "markup", "sample", "submit"]
        for p in root.rglob("*.parquet"):
            name = p.name.lower()
            if any(tok in name for tok in forbidden):
                continue
            is_testish = ("test" in name) or ("pretest" in name) or ("pre_test" in name)
            if is_testish:
                continue
            has_train = "train" in name
            has_pre = ("pretrain" in name) or ("pre_train" in name)
            if train_like and has_train and not has_pre:
                out.append(p)
            if pretrain_like and has_pre:
                out.append(p)
        return sorted(out)

    pretrain_files = _find_paths_by_glob(root, cfg.pretrain_glob) if cfg.pretrain_glob else _auto_find_many(False, True)
    train_files = _find_paths_by_glob(root, cfg.train_glob) if cfg.train_glob else _auto_find_many(True, False)
    pretest_path = cfg.pretest_path or _auto_find_one(["pre", "test"], forbidden=["sample"])
    test_path = cfg.test_path or _auto_find_one(["test"], forbidden=["pre", "sample"])
    labels_path = cfg.labels_path or _auto_find_labels()

    if len(pretrain_files) != len(train_files):
        raise RuntimeError(
            f"Could not reliably pair pretrain/train files. Found pretrain={len(pretrain_files)}, train={len(train_files)}. "
            f"Pass explicit --pretrain-glob and --train-glob."
        )
    if not pretrain_files or pretest_path is None or test_path is None or labels_path is None:
        raise RuntimeError(
            "Auto-discovery failed. Please pass --pretrain-glob, --train-glob, --pretest-path, --test-path, --labels-path explicitly."
        )

    logger.info("Discovered %s pretrain parts, %s train parts", len(pretrain_files), len(train_files))
    logger.info("Pretest: %s", pretest_path)
    logger.info("Test: %s", test_path)
    logger.info("Labels: %s", labels_path)
    return {
        "pretrain_files": pretrain_files,
        "train_files": train_files,
        "pretest_path": pretest_path,
        "test_path": test_path,
        "labels_path": labels_path,
    }


def read_table(path: Path) -> pl.DataFrame:
    if path.suffix.lower() == ".csv":
        return pl.read_csv(path)
    return pl.read_parquet(path)


def normalize_operations_schema(df: pl.DataFrame) -> pl.DataFrame:
    cols = set(df.columns)
    rename_map = {}
    if "channel_indicator_subtype" in cols and "channel_indicator_sub_type" not in cols:
        rename_map["channel_indicator_subtype"] = "channel_indicator_sub_type"
    if rename_map:
        df = df.rename(rename_map)
    cols = set(df.columns)
    missing = [c for c in EXPECTED_COLUMNS if c not in cols]
    for c in missing:
        df = df.with_columns(pl.lit(None).alias(c))
    return df.select(EXPECTED_COLUMNS)


def load_labels(labels_path: Path) -> pl.DataFrame:
    df = read_table(labels_path)
    if "target" not in df.columns or "event_id" not in df.columns:
        raise RuntimeError(f"Labels file must contain event_id and target: {labels_path}")
    return df.select(["event_id", "target"]).unique(subset=["event_id"])


def clean_test_duplicates(pretest_df: pl.DataFrame, test_df: pl.DataFrame) -> Tuple[pl.DataFrame, pl.DataFrame]:
    pretest_df = normalize_operations_schema(pretest_df).with_columns(pl.lit("pretest").alias("__src"))
    test_df = normalize_operations_schema(test_df).with_columns(pl.lit("test").alias("__src"))
    merged = pl.concat([pretest_df, test_df], how="vertical_relaxed")
    merged = merged.sort(["customer_id", "event_id", "__src", "event_dttm"], descending=[False, False, True, False])
    merged = merged.unique(subset=["customer_id", "event_id"], keep="first")
    pretest_out = merged.filter(pl.col("__src") == "pretest").drop("__src")
    test_out = merged.filter(pl.col("__src") == "test").drop("__src")
    return pretest_out, test_out


def build_part_customer_maps(train_files: Sequence[Path], logger: logging.Logger) -> List[set]:
    parts: List[set] = []
    for i, path in enumerate(train_files):
        df = pl.read_parquet(path, columns=["customer_id"]).unique()
        customers = set(df["customer_id"].to_list())
        parts.append(customers)
        logger.info("Customer map part %s: %s customers", i + 1, len(customers))
    return parts


def assign_test_rows_to_parts(df: pl.DataFrame, customer_maps: Sequence[set]) -> List[pl.DataFrame]:
    out = []
    for customer_set in customer_maps:
        sub = df.filter(pl.col("customer_id").is_in(list(customer_set)))
        out.append(sub)
    return out


def _string_col(expr: pl.Expr, default: str = "__NA__") -> pl.Expr:
    return expr.cast(pl.Utf8).fill_null(default)


def engineer_base_features(df: pl.DataFrame) -> pl.DataFrame:
    # expects normalized schema plus columns: period, train_target_raw
    df = (
        df.with_columns([
            pl.col("event_dttm").str.strptime(pl.Datetime, strict=False).alias("event_ts"),
            pl.col("operaton_amt").cast(pl.Float64, strict=False).alias("amt_raw"),
            _string_col(pl.col("event_type_nm")).alias("event_type_nm"),
            _string_col(pl.col("event_desc")).alias("event_desc"),
            _string_col(pl.col("channel_indicator_type")).alias("channel_indicator_type"),
            _string_col(pl.col("channel_indicator_sub_type")).alias("channel_indicator_sub_type"),
            _string_col(pl.col("currency_iso_cd")).alias("currency_iso_cd"),
            _string_col(pl.col("mcc_code")).alias("mcc_code"),
            _string_col(pl.col("pos_cd")).alias("pos_cd"),
            _string_col(pl.col("accept_language")).alias("accept_language"),
            _string_col(pl.col("browser_language")).alias("browser_language"),
            _string_col(pl.col("timezone")).alias("timezone"),
            _string_col(pl.col("session_id")).alias("session_id"),
            _string_col(pl.col("operating_system_type")).alias("operating_system_type"),
            _string_col(pl.col("battery")).alias("battery"),
            _string_col(pl.col("device_system_version")).alias("device_system_version"),
            _string_col(pl.col("screen_size")).alias("screen_size"),
            _string_col(pl.col("developer_tools")).alias("developer_tools"),
            _string_col(pl.col("phone_voip_call_state")).alias("phone_voip_call_state"),
            _string_col(pl.col("web_rdp_connection")).alias("web_rdp_connection"),
            _string_col(pl.col("compromised")).alias("compromised"),
        ])
        .sort(["customer_id", "event_ts", "event_id"])
    )

    battery_num = (
        pl.col("battery")
        .str.extract(r"(\d+)", 1)
        .cast(pl.Int32, strict=False)
        .fill_null(-1)
    )
    screen_w = pl.col("screen_size").str.extract(r"^(\d+)", 1).cast(pl.Int32, strict=False).fill_null(-1)
    screen_h = pl.col("screen_size").str.extract(r"x(\d+)", 1).cast(pl.Int32, strict=False).fill_null(-1)
    os_major = pl.col("device_system_version").str.extract(r"(\d+)", 1).fill_null("__NA__")

    accept_primary = (
        pl.col("accept_language")
        .str.to_lowercase()
        .str.split(by=",")
        .list.get(0)
        .str.split(by=";")
        .list.get(0)
        .fill_null("__NA__")
    )
    browser_primary = (
        pl.col("browser_language")
        .str.to_lowercase()
        .str.split(by=",")
        .list.get(0)
        .str.split(by=";")
        .list.get(0)
        .fill_null("__NA__")
    )

    device_fp = pl.concat_str(
        [
            pl.col("operating_system_type"),
            os_major,
            pl.col("screen_size"),
            accept_primary,
            browser_primary,
            pl.col("timezone"),
            pl.col("developer_tools"),
            pl.col("phone_voip_call_state"),
            pl.col("web_rdp_connection"),
            pl.col("compromised"),
        ],
        separator="|",
    )

    df = df.with_columns([
        pl.col("amt_raw").fill_null(0.0).alias("amt"),
        pl.col("amt_raw").is_null().cast(pl.Int8).alias("amt_is_missing"),
        pl.col("amt_raw").fill_null(0.0).abs().log1p().cast(pl.Float32).alias("log_amt"),
        battery_num.alias("battery_pct"),
        (battery_num < 15).cast(pl.Int8).alias("battery_low_flag"),
        screen_w.alias("screen_w"),
        screen_h.alias("screen_h"),
        pl.when((screen_w > 0) & (screen_h > 0)).then((screen_w.cast(pl.Float32) / screen_h.cast(pl.Float32))).otherwise(0.0).alias("screen_ratio"),
        (screen_w * screen_h).cast(pl.Int64).alias("screen_pixels"),
        accept_primary.alias("accept_language_primary"),
        browser_primary.alias("browser_language_primary"),
        os_major.alias("device_system_version_major"),
        device_fp.alias("device_fp"),
        pl.col("event_ts").dt.hour().cast(pl.Int16).alias("event_hour"),
        pl.col("event_ts").dt.weekday().cast(pl.Int16).alias("event_dow"),
        pl.col("event_ts").dt.ordinal_day().cast(pl.Int16).alias("event_doy"),
        pl.col("event_ts").dt.week().cast(pl.Int16).alias("event_week"),
        pl.col("event_ts").dt.month().cast(pl.Int16).alias("event_month"),
        pl.col("event_ts").dt.day().cast(pl.Int16).alias("event_day"),
        pl.col("period").eq("train").cast(pl.Int8).alias("is_train_row"),
        pl.col("period").eq("pretest").cast(pl.Int8).alias("is_pretest"),
        pl.col("period").eq("test").cast(pl.Int8).alias("is_test"),
        pl.col("session_id").ne("__NA__").cast(pl.Int8).alias("session_present"),
        pl.col("developer_tools").eq("1").cast(pl.Int8).alias("developer_tools_flag"),
        pl.col("phone_voip_call_state").eq("1").cast(pl.Int8).alias("phone_voip_flag"),
        pl.col("web_rdp_connection").eq("1").cast(pl.Int8).alias("web_rdp_flag"),
        pl.col("compromised").ne("0").cast(pl.Int8).alias("compromised_flag"),
    ])

    # groupwise temporal features
    prev_ts = pl.col("event_ts").shift(1).over("customer_id")
    prev_device = pl.col("device_fp").shift(1).over("customer_id")
    prev_timezone = pl.col("timezone").shift(1).over("customer_id")
    prev_session = pl.col("session_id").shift(1).over("customer_id")
    prev_log_amt = pl.col("log_amt").shift(1).over("customer_id")

    df = df.with_columns([
        (pl.cum_count("event_id").over("customer_id") - 1).cast(pl.Int32).alias("cnt_prev_events"),
        (
            (pl.col("event_ts").cast(pl.Int64) - prev_ts.cast(pl.Int64))
            / 1_000_000
        ).fill_null(-1).cast(pl.Float32).alias("sec_since_prev_event"),
        (
            (pl.col("event_ts").cast(pl.Int64) - pl.col("event_ts").shift(1).over(["customer_id", "event_desc"]).cast(pl.Int64))
            / 1_000_000
        ).fill_null(-1).cast(pl.Float32).alias("sec_since_prev_same_desc"),
        (
            (pl.cum_count("event_id").over(["customer_id", "event_desc"]) - 1)
        ).cast(pl.Int32).alias("cnt_prev_same_desc"),
        (
            (pl.cum_count("event_id").over(["customer_id", "mcc_code"]) - 1)
        ).cast(pl.Int32).alias("cnt_prev_same_mcc"),
        (
            (pl.cum_count("event_id").over(["customer_id", "timezone"]) - 1)
        ).cast(pl.Int32).alias("cnt_prev_same_timezone"),
        (
            (pl.cum_count("event_id").over(["customer_id", "device_fp"]) - 1)
        ).cast(pl.Int32).alias("cnt_prev_same_device"),
        (
            (pl.cum_count("event_id").over(["customer_id", "session_id"]) - 1)
        ).cast(pl.Int32).alias("cnt_prev_same_session"),
        prev_device.alias("prev_device_fp"),
        prev_timezone.alias("prev_timezone"),
        prev_session.alias("prev_session_id"),
        (pl.col("log_amt") - prev_log_amt.fill_null(0.0)).cast(pl.Float32).alias("delta_log_amt_vs_prev"),
    ])

    df = df.with_columns([
        pl.when(pl.col("cnt_prev_events") > 0).then(pl.col("cnt_prev_same_desc") / pl.col("cnt_prev_events")).otherwise(0.0).cast(pl.Float32).alias("share_prev_same_desc"),
        pl.when(pl.col("cnt_prev_events") > 0).then(pl.col("cnt_prev_same_mcc") / pl.col("cnt_prev_events")).otherwise(0.0).cast(pl.Float32).alias("share_prev_same_mcc"),
        pl.when(pl.col("cnt_prev_events") > 0).then(pl.col("cnt_prev_same_timezone") / pl.col("cnt_prev_events")).otherwise(0.0).cast(pl.Float32).alias("share_prev_same_timezone"),
        pl.when(pl.col("cnt_prev_events") > 0).then(pl.col("cnt_prev_same_device") / pl.col("cnt_prev_events")).otherwise(0.0).cast(pl.Float32).alias("share_prev_same_device"),
        pl.when(pl.col("cnt_prev_events") > 0).then(pl.col("cnt_prev_same_session") / pl.col("cnt_prev_events")).otherwise(0.0).cast(pl.Float32).alias("share_prev_same_session"),
        ((pl.col("sec_since_prev_event") >= 0) & (pl.col("sec_since_prev_event") <= 1800)).cast(pl.Int8).alias("burst_30m_flag"),
        ((pl.col("sec_since_prev_event") >= 0) & (pl.col("sec_since_prev_event") <= 7200)).cast(pl.Int8).alias("burst_2h_flag"),
        ((pl.col("device_fp") != pl.col("prev_device_fp")) & (pl.col("session_id") == pl.col("prev_session_id"))).cast(pl.Int8).alias("device_changed_but_session_same"),
        ((pl.col("timezone") != pl.col("prev_timezone")) & (pl.col("device_fp") == pl.col("prev_device_fp"))).cast(pl.Int8).alias("timezone_changed_but_device_same"),
        ((pl.col("device_fp") == pl.col("prev_device_fp")) & (pl.col("cnt_prev_same_timezone") == 0)).cast(pl.Int8).alias("same_device_but_timezone_new"),
        ((pl.col("event_hour") <= 5) | (pl.col("event_hour") >= 23)).cast(pl.Int8).alias("night_hour_flag"),
    ])

    red_obs = pl.col("train_target_raw").eq(1).cast(pl.Int32)
    labeled_obs = pl.col("train_target_raw").ne(-1).cast(pl.Int32)

    df = df.with_columns([
        (labeled_obs.cum_sum().over("customer_id") - labeled_obs).cast(pl.Int32).alias("cust_prev_labeled_cnt"),
        (red_obs.cum_sum().over("customer_id") - red_obs).cast(pl.Int32).alias("cust_prev_red_cnt"),
        ((red_obs.cum_sum().over(["customer_id", "event_desc"]) - red_obs) > 0).cast(pl.Int8).alias("same_desc_red_hist_flag"),
        ((red_obs.cum_sum().over(["customer_id", "mcc_code"]) - red_obs) > 0).cast(pl.Int8).alias("same_mcc_red_hist_flag"),
        ((labeled_obs.cum_sum().over(["customer_id", "event_desc"]) - labeled_obs) > 0).cast(pl.Int8).alias("same_desc_labeled_hist_flag"),
        ((labeled_obs.cum_sum().over(["customer_id", "mcc_code"]) - labeled_obs) > 0).cast(pl.Int8).alias("same_mcc_labeled_hist_flag"),
    ]).with_columns([
        pl.when(pl.col("cust_prev_labeled_cnt") > 0)
        .then(pl.col("cust_prev_red_cnt") / pl.col("cust_prev_labeled_cnt"))
        .otherwise(0.0)
        .cast(pl.Float32)
        .alias("cust_prev_red_lbl_rate"),
    ])

    df = df.with_columns([
        pl.col("device_fp").map_elements(stable_hash_to_int, return_dtype=pl.Int64).alias("device_fp_hash"),
        pl.col("session_id").map_elements(stable_hash_to_int, return_dtype=pl.Int64).alias("session_id_hash"),
    ])

    return df.drop(["event_dttm", "amt_raw", "prev_device_fp", "prev_timezone", "prev_session_id"])


def build_train_feature_part(
    cfg: RunConfig,
    logger: logging.Logger,
    part_idx: int,
    pretrain_path: Path,
    train_path: Path,
    labels_df: pl.DataFrame,
) -> Path:
    out_path = cfg.cache_dir / f"train_features_part{part_idx:02d}.parquet"
    if out_path.exists() and (not cfg.force_rebuild_features):
        return out_path

    logger.info("Building train features for part %s", part_idx)
    pre = normalize_operations_schema(read_table(pretrain_path)).with_columns([
        pl.lit("pretrain").alias("period"),
        pl.lit(-1).cast(pl.Int8).alias("train_target_raw"),
    ])
    train = normalize_operations_schema(read_table(train_path)).join(labels_df, on="event_id", how="left").with_columns([
        pl.lit("train").alias("period"),
        pl.when(pl.col("target").is_null()).then(-1).otherwise(pl.col("target")).cast(pl.Int8).alias("train_target_raw"),
    ]).drop("target")

    full = pl.concat([pre, train], how="vertical_relaxed")
    feat = engineer_base_features(full)
    feat = feat.filter(pl.col("period") == "train")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    feat.write_parquet(out_path, compression="zstd")
    del pre, train, full, feat
    gc.collect()
    return out_path


def build_infer_feature_part(
    cfg: RunConfig,
    logger: logging.Logger,
    part_idx: int,
    pretrain_path: Path,
    train_path: Path,
    pretest_part: pl.DataFrame,
    test_part: pl.DataFrame,
    labels_df: pl.DataFrame,
) -> Tuple[Path, Path]:
    pretest_out = cfg.cache_dir / f"pretest_features_part{part_idx:02d}.parquet"
    test_out = cfg.cache_dir / f"test_features_part{part_idx:02d}.parquet"
    if pretest_out.exists() and test_out.exists() and (not cfg.force_rebuild_features):
        return pretest_out, test_out

    logger.info("Building inference features for part %s", part_idx)
    pre = normalize_operations_schema(read_table(pretrain_path)).with_columns([
        pl.lit("pretrain").alias("period"),
        pl.lit(-1).cast(pl.Int8).alias("train_target_raw"),
    ])
    train = normalize_operations_schema(read_table(train_path)).join(labels_df, on="event_id", how="left").with_columns([
        pl.lit("train").alias("period"),
        pl.when(pl.col("target").is_null()).then(-1).otherwise(pl.col("target")).cast(pl.Int8).alias("train_target_raw"),
    ]).drop("target")
    pretest = normalize_operations_schema(pretest_part).with_columns([
        pl.lit("pretest").alias("period"),
        pl.lit(-1).cast(pl.Int8).alias("train_target_raw"),
    ])
    test = normalize_operations_schema(test_part).with_columns([
        pl.lit("test").alias("period"),
        pl.lit(-1).cast(pl.Int8).alias("train_target_raw"),
    ])

    full = pl.concat([pre, train, pretest, test], how="vertical_relaxed")
    feat = engineer_base_features(full)
    feat.filter(pl.col("period") == "pretest").write_parquet(pretest_out, compression="zstd")
    feat.filter(pl.col("period") == "test").write_parquet(test_out, compression="zstd")

    del pre, train, pretest, test, full, feat
    gc.collect()
    return pretest_out, test_out



def _merge_additive_counts(acc: Optional[pd.DataFrame], cur: pd.DataFrame, key_cols: Sequence[str], count_col: str) -> pd.DataFrame:
    if acc is None:
        return cur
    out = acc.merge(cur, on=list(key_cols), how="outer", suffixes=("_x", "_y"))
    out[count_col] = out.pop(f"{count_col}_x").fillna(0).astype(np.int64) + out.pop(f"{count_col}_y").fillna(0).astype(np.int64)
    return optimize_frame_dtypes(out)


def _merge_sum_count_stats(
    acc: Optional[pd.DataFrame],
    cur: pd.DataFrame,
    key_cols: Sequence[str],
    sum_col: str,
    cnt_col: str,
    sumsq_col: Optional[str] = None,
) -> pd.DataFrame:
    if acc is None:
        return cur
    out = acc.merge(cur, on=list(key_cols), how="outer", suffixes=("_x", "_y"))
    cols = [sum_col, cnt_col] + ([sumsq_col] if sumsq_col else [])
    for col in cols:
        out[col] = out.pop(f"{col}_x").fillna(0) + out.pop(f"{col}_y").fillna(0)
    return optimize_frame_dtypes(out)


def _merge_nunique_customer_sets(acc: Dict[object, set], cur: pd.DataFrame, key_col: str, customer_col: str = "customer_id") -> Dict[object, set]:
    for key, grp in cur.groupby(key_col, observed=True):
        s = acc.setdefault(key, set())
        s.update(grp[customer_col].astype("int64").tolist())
    return acc


def _read_train_feature_part_for_stats(
    path: Path,
    needed_cols: Sequence[str],
    val_cutoff: Optional[pd.Timestamp],
) -> pd.DataFrame:
    df = pd.read_parquet(path, columns=list(dict.fromkeys(needed_cols)))
    if val_cutoff is not None and "event_ts" in df.columns:
        ts = pd.to_datetime(df["event_ts"])
        df = df.loc[ts < val_cutoff].copy()
    return optimize_frame_dtypes(df)


def _write_stats_df(df: pd.DataFrame, path: Path) -> None:
    optimize_frame_dtypes(df).to_parquet(path, index=False)


def _load_stat_tables(stat_paths: Dict[str, Path]) -> Dict[str, pd.DataFrame]:
    out: Dict[str, pd.DataFrame] = {}
    for name, path in stat_paths.items():
        out[name] = optimize_frame_dtypes(pd.read_parquet(path))
    return out


def enrich_with_global_stats_preloaded(df: pd.DataFrame, stat_tables: Dict[str, pd.DataFrame], cfg: RunConfig) -> pd.DataFrame:
    merges = [
        ("desc_freq", ["event_desc"]),
        ("device_freq", ["device_fp"]),
        ("mcc_freq", ["mcc_code"]),
        ("timezone_freq", ["timezone"]),
        ("desc_amt_stats", ["event_desc"]),
        ("user_gap_stats", ["customer_id"]),
        ("same_desc_gap_stats", ["customer_id", "event_desc"]),
        ("cust_desc_rank", ["customer_id", "event_desc"]),
        ("session_freq", ["session_id"]),
        ("device_customer_cnt", ["device_fp"]),
        ("session_customer_cnt", ["session_id"]),
        ("device_label_stats", ["device_fp"]),
        ("session_label_stats", ["session_id"]),
    ]
    out = df
    for stat_name, on_cols in merges:
        out = out.merge(stat_tables[stat_name], on=on_cols, how="left", copy=False)

    fill_map = {
        "global_freq_event_desc": 0.0,
        "global_freq_device_fp": 0.0,
        "global_freq_mcc": 0.0,
        "global_freq_timezone": 0.0,
        "global_amt_mean_desc": 0.0,
        "global_amt_std_desc": 0.0,
        "user_median_prev_gap": 0.0,
        "user_same_desc_median_gap": 0.0,
        "global_freq_customer_event_desc_rank": 0,
        "global_freq_session_id": 0.0,
        "global_device_customer_cnt": 1,
        "global_session_customer_cnt": 1,
        "global_device_labeled_rate": 0.0,
        "global_device_red_share_labeled": 0.0,
        "global_session_labeled_rate": 0.0,
        "global_session_red_share_labeled": 0.0,
    }
    for col, val in fill_map.items():
        if col in out.columns:
            out[col] = out[col].fillna(val)

    out["user_desc_rate_minus_global_desc_rate"] = out["share_prev_same_desc"] - out["global_freq_event_desc"]
    out["user_mcc_rate_minus_global_mcc_rate"] = out["share_prev_same_mcc"] - out["global_freq_mcc"]
    out["user_timezone_share_minus_global_timezone_share"] = out["share_prev_same_timezone"] - out["global_freq_timezone"]
    out["user_device_share_minus_global_device_share"] = out["share_prev_same_device"] - out["global_freq_device_fp"]
    out["amt_zscore_within_desc_global"] = ((out["amt"] - out["global_amt_mean_desc"]) / (out["global_amt_std_desc"] + 1.0)).astype(np.float32)
    out["sec_since_prev_to_user_median_gap"] = np.where(out["user_median_prev_gap"] > 0, out["sec_since_prev_event"] / (out["user_median_prev_gap"] + 1.0), 0.0).astype(np.float32)
    out["sec_since_prev_to_same_desc_gap"] = np.where(out["user_same_desc_median_gap"] > 0, out["sec_since_prev_same_desc"] / (out["user_same_desc_median_gap"] + 1.0), 0.0).astype(np.float32)

    out["is_shared_device_cross_customer"] = (out["global_device_customer_cnt"] >= cfg.shared_device_min_customers).astype(np.int8)
    out["is_shared_session_cross_customer"] = np.where(
        out["session_present"] == 1,
        (out["global_session_customer_cnt"] >= cfg.shared_session_min_customers).astype(np.int8),
        0,
    ).astype(np.int8)

    out["user_device_cnt_vs_global_device_customers"] = ((out["cnt_prev_same_device"] + 1.0) / (out["global_device_customer_cnt"] + 1.0)).astype(np.float32)
    out["user_session_cnt_vs_global_session_customers"] = np.where(
        out["session_present"] == 1,
        (out["cnt_prev_same_session"] + 1.0) / (out["global_session_customer_cnt"] + 1.0),
        0.0,
    ).astype(np.float32)

    out["device_red_share_minus_user_red_rate"] = (out["global_device_red_share_labeled"] - out["cust_prev_red_lbl_rate"]).astype(np.float32)
    out["session_red_share_minus_user_red_rate"] = (out["global_session_red_share_labeled"] - out["cust_prev_red_lbl_rate"]).astype(np.float32)

    out["hard_negative_score"] = (
        out["same_desc_red_hist_flag"].astype(np.float32) * 1.20
        + out["same_mcc_red_hist_flag"].astype(np.float32) * 0.90
        + out["device_changed_but_session_same"].astype(np.float32) * 0.80
        + out["timezone_changed_but_device_same"].astype(np.float32) * 0.55
        + out["same_device_but_timezone_new"].astype(np.float32) * 0.70
        + (out["burst_events_30m"] >= 3).astype(np.float32) * 0.40
        + (out["burst_events_2h"] >= 5).astype(np.float32) * 0.25
        + out["is_unusual_hour_for_user"].astype(np.float32) * 0.35
        + out["is_unusual_weekday_for_user"].astype(np.float32) * 0.25
        + out["is_shared_device_cross_customer"].astype(np.float32) * 0.35
        + out["is_shared_session_cross_customer"].astype(np.float32) * 0.20
        + (out["global_device_red_share_labeled"] * 2.5).astype(np.float32)
        + (out["global_session_red_share_labeled"] * 2.0).astype(np.float32)
        + np.clip(np.abs(out["amt_zscore_within_desc_global"].astype(np.float32)), 0.0, 6.0) * 0.08
    ).astype(np.float32)
    return optimize_frame_dtypes(out)



def build_global_stats_from_train(
    cfg: RunConfig,
    logger: logging.Logger,
    train_feature_paths: Sequence[Path],
    mode: str,
    val_cutoff: Optional[pd.Timestamp],
) -> Dict[str, Path]:
    out_dir = cfg.cache_dir / f"stats_{mode}"
    stamp = "full" if val_cutoff is None else val_cutoff.strftime("%Y%m%d_%H%M%S")
    ready_flag = out_dir / f"_SUCCESS_{stamp}"
    stat_names = [
        "desc_freq",
        "device_freq",
        "mcc_freq",
        "timezone_freq",
        "desc_amt_stats",
        "user_gap_stats",
        "same_desc_gap_stats",
        "cust_desc_rank",
        "session_freq",
        "device_customer_cnt",
        "session_customer_cnt",
        "device_label_stats",
        "session_label_stats",
    ]
    paths = {name: out_dir / f"{name}_{stamp}.parquet" for name in stat_names}
    if ready_flag.exists() and all(p.exists() for p in paths.values()) and (not cfg.force_rebuild_stats):
        return paths

    out_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Building global stats: mode=%s (incremental)", mode)

    total_ref = 0
    desc_counts = None
    device_counts = None
    mcc_counts = None
    timezone_counts = None
    session_counts = None
    desc_amt = None
    user_gap_parts: List[pd.DataFrame] = []
    same_desc_gap_parts: List[pd.DataFrame] = []
    cust_desc_parts: List[pd.DataFrame] = []
    device_customers: Dict[object, set] = {}
    session_customers: Dict[object, set] = {}
    device_label_parts: List[pd.DataFrame] = []
    session_label_parts: List[pd.DataFrame] = []

    for idx, path in enumerate(train_feature_paths, start=1):
        logger.info("Global stats %s: part %s/%s", mode, idx, len(train_feature_paths))
        needed_cols = [
            "customer_id", "event_desc", "device_fp", "mcc_code", "timezone", "session_id",
            "session_present", "amt", "sec_since_prev_event", "sec_since_prev_same_desc",
            "train_target_raw", "event_ts",
        ]
        part = _read_train_feature_part_for_stats(path, needed_cols, val_cutoff)
        if part.empty:
            del part
            gc.collect()
            continue

        total_ref += len(part)

        cur = part.groupby("event_desc", observed=True).size().reset_index(name="len")
        desc_counts = _merge_additive_counts(desc_counts, cur, ["event_desc"], "len")
        del cur

        cur = part.groupby("device_fp", observed=True).size().reset_index(name="len")
        device_counts = _merge_additive_counts(device_counts, cur, ["device_fp"], "len")
        del cur

        cur = part.groupby("mcc_code", observed=True).size().reset_index(name="len")
        mcc_counts = _merge_additive_counts(mcc_counts, cur, ["mcc_code"], "len")
        del cur

        cur = part.groupby("timezone", observed=True).size().reset_index(name="len")
        timezone_counts = _merge_additive_counts(timezone_counts, cur, ["timezone"], "len")
        del cur

        sess = part.loc[part["session_present"] == 1, ["session_id"]]
        if not sess.empty:
            cur = sess.groupby("session_id", observed=True).size().reset_index(name="len")
            session_counts = _merge_additive_counts(session_counts, cur, ["session_id"], "len")
            del cur
        del sess

        cur = part.groupby("event_desc", observed=True).agg(
            amt_sum=("amt", "sum"),
            amt_cnt=("amt", "size"),
            amt_sumsq=("amt", lambda s: np.square(pd.to_numeric(s, errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)).sum()),
        ).reset_index()
        desc_amt = _merge_sum_count_stats(desc_amt, cur, ["event_desc"], "amt_sum", "amt_cnt", "amt_sumsq")
        del cur

        cur = part.loc[part["sec_since_prev_event"] > 0, ["customer_id", "sec_since_prev_event"]]
        if not cur.empty:
            user_gap_parts.append(cur.copy())
        del cur

        cur = part.loc[part["sec_since_prev_same_desc"] > 0, ["customer_id", "event_desc", "sec_since_prev_same_desc"]]
        if not cur.empty:
            same_desc_gap_parts.append(cur.copy())
        del cur

        cur = part.groupby(["customer_id", "event_desc"], observed=True).size().reset_index(name="customer_event_desc_total_cnt")
        cust_desc_parts.append(cur)

        _merge_nunique_customer_sets(device_customers, part[["device_fp", "customer_id"]], "device_fp")
        sess_cust = part.loc[part["session_present"] == 1, ["session_id", "customer_id"]]
        if not sess_cust.empty:
            _merge_nunique_customer_sets(session_customers, sess_cust, "session_id")
        del sess_cust

        labeled = part.loc[part["train_target_raw"] != -1, ["device_fp", "train_target_raw"]]
        if not labeled.empty:
            cur = labeled.groupby("device_fp", observed=True).agg(
                __device_labeled=("train_target_raw", "size"),
                __device_red=("train_target_raw", lambda s: (s == 1).sum()),
            ).reset_index()
            device_label_parts.append(cur)
            del cur
        del labeled

        labeled_sess = part.loc[(part["session_present"] == 1) & (part["train_target_raw"] != -1), ["session_id", "train_target_raw"]]
        if not labeled_sess.empty:
            cur = labeled_sess.groupby("session_id", observed=True).agg(
                __session_labeled=("train_target_raw", "size"),
                __session_red=("train_target_raw", lambda s: (s == 1).sum()),
            ).reset_index()
            session_label_parts.append(cur)
            del cur
        del labeled_sess, part
        gc.collect()

    total_ref = max(total_ref, 1)

    desc_freq = desc_counts.copy()
    desc_freq["global_freq_event_desc"] = (desc_freq["len"] / float(total_ref)).astype(np.float32)
    _write_stats_df(desc_freq[["event_desc", "global_freq_event_desc"]], paths["desc_freq"])
    del desc_freq, desc_counts; gc.collect()

    device_freq = device_counts.copy()
    device_freq["global_freq_device_fp"] = (device_freq["len"] / float(total_ref)).astype(np.float32)
    _write_stats_df(device_freq[["device_fp", "global_freq_device_fp"]], paths["device_freq"])
    del device_freq, device_counts; gc.collect()

    mcc_freq = mcc_counts.copy()
    mcc_freq["global_freq_mcc"] = (mcc_freq["len"] / float(total_ref)).astype(np.float32)
    _write_stats_df(mcc_freq[["mcc_code", "global_freq_mcc"]], paths["mcc_freq"])
    del mcc_freq, mcc_counts; gc.collect()

    timezone_freq = timezone_counts.copy()
    timezone_freq["global_freq_timezone"] = (timezone_freq["len"] / float(total_ref)).astype(np.float32)
    _write_stats_df(timezone_freq[["timezone", "global_freq_timezone"]], paths["timezone_freq"])
    del timezone_freq, timezone_counts; gc.collect()

    if session_counts is None:
        session_counts = pd.DataFrame({"session_id": pd.Series(dtype="object"), "len": pd.Series(dtype="int64")})
    session_freq = session_counts.copy()
    session_freq["global_freq_session_id"] = (session_freq["len"] / float(total_ref)).astype(np.float32)
    _write_stats_df(session_freq[["session_id", "global_freq_session_id"]], paths["session_freq"])
    del session_freq, session_counts; gc.collect()

    desc_amt["global_amt_mean_desc"] = (desc_amt["amt_sum"] / np.maximum(desc_amt["amt_cnt"], 1)).astype(np.float32)
    variance = np.maximum(desc_amt["amt_sumsq"] / np.maximum(desc_amt["amt_cnt"], 1) - np.square(desc_amt["global_amt_mean_desc"].astype(np.float64)), 0.0)
    desc_amt["global_amt_std_desc"] = np.sqrt(variance).astype(np.float32)
    _write_stats_df(desc_amt[["event_desc", "global_amt_mean_desc", "global_amt_std_desc"]], paths["desc_amt_stats"])
    del desc_amt, variance; gc.collect()

    if user_gap_parts:
        user_gap = pd.concat(user_gap_parts, ignore_index=True)
        user_gap = user_gap.groupby("customer_id", observed=True)["sec_since_prev_event"].median().reset_index(name="user_median_prev_gap")
    else:
        user_gap = pd.DataFrame({"customer_id": pd.Series(dtype="int64"), "user_median_prev_gap": pd.Series(dtype="float32")})
    _write_stats_df(user_gap, paths["user_gap_stats"])
    del user_gap, user_gap_parts; gc.collect()

    if same_desc_gap_parts:
        same_desc_gap = pd.concat(same_desc_gap_parts, ignore_index=True)
        same_desc_gap = same_desc_gap.groupby(["customer_id", "event_desc"], observed=True)["sec_since_prev_same_desc"].median().reset_index(name="user_same_desc_median_gap")
    else:
        same_desc_gap = pd.DataFrame({
            "customer_id": pd.Series(dtype="int64"),
            "event_desc": pd.Series(dtype="int64"),
            "user_same_desc_median_gap": pd.Series(dtype="float32"),
        })
    _write_stats_df(same_desc_gap, paths["same_desc_gap_stats"])
    del same_desc_gap, same_desc_gap_parts; gc.collect()

    cust_desc = pd.concat(cust_desc_parts, ignore_index=True)
    cust_desc = cust_desc.groupby(["customer_id", "event_desc"], observed=True)["customer_event_desc_total_cnt"].sum().reset_index()
    cust_desc["global_freq_customer_event_desc_rank"] = cust_desc.groupby("customer_id", observed=True)["customer_event_desc_total_cnt"].rank(method="dense", ascending=True).astype(np.int32)
    _write_stats_df(cust_desc[["customer_id", "event_desc", "global_freq_customer_event_desc_rank"]], paths["cust_desc_rank"])
    del cust_desc, cust_desc_parts; gc.collect()

    device_customer_cnt = pd.DataFrame({
        "device_fp": list(device_customers.keys()),
        "global_device_customer_cnt": np.array([len(v) for v in device_customers.values()], dtype=np.int32),
    })
    _write_stats_df(device_customer_cnt, paths["device_customer_cnt"])
    del device_customer_cnt, device_customers; gc.collect()

    session_customer_cnt = pd.DataFrame({
        "session_id": list(session_customers.keys()),
        "global_session_customer_cnt": np.array([len(v) for v in session_customers.values()], dtype=np.int32),
    })
    _write_stats_df(session_customer_cnt, paths["session_customer_cnt"])
    del session_customer_cnt, session_customers; gc.collect()

    if device_label_parts:
        device_label = pd.concat(device_label_parts, ignore_index=True).groupby("device_fp", observed=True)[["__device_labeled", "__device_red"]].sum().reset_index()
    else:
        device_label = pd.DataFrame({"device_fp": pd.Series(dtype="object"), "__device_labeled": pd.Series(dtype="int64"), "__device_red": pd.Series(dtype="int64")})
    device_label["global_device_labeled_rate"] = ((device_label["__device_labeled"] + 1.0) / (device_label["__device_labeled"] + 200.0)).astype(np.float32)
    device_label["global_device_red_share_labeled"] = ((device_label["__device_red"] + 1.0) / (device_label["__device_labeled"] + 2.0)).astype(np.float32)
    _write_stats_df(device_label[["device_fp", "global_device_labeled_rate", "global_device_red_share_labeled"]], paths["device_label_stats"])
    del device_label, device_label_parts; gc.collect()

    if session_label_parts:
        session_label = pd.concat(session_label_parts, ignore_index=True).groupby("session_id", observed=True)[["__session_labeled", "__session_red"]].sum().reset_index()
    else:
        session_label = pd.DataFrame({"session_id": pd.Series(dtype="object"), "__session_labeled": pd.Series(dtype="int64"), "__session_red": pd.Series(dtype="int64")})
    session_label["global_session_labeled_rate"] = ((session_label["__session_labeled"] + 1.0) / (session_label["__session_labeled"] + 200.0)).astype(np.float32)
    session_label["global_session_red_share_labeled"] = ((session_label["__session_red"] + 1.0) / (session_label["__session_labeled"] + 2.0)).astype(np.float32)
    _write_stats_df(session_label[["session_id", "global_session_labeled_rate", "global_session_red_share_labeled"]], paths["session_label_stats"])
    del session_label, session_label_parts; gc.collect()

    ready_flag.write_text("ok\\n", encoding="utf-8")
    return paths


def enrich_with_global_stats(df: pd.DataFrame, stat_paths: Dict[str, Path], cfg: RunConfig) -> pd.DataFrame:
    merges = [
        ("desc_freq", ["event_desc"]),
        ("device_freq", ["device_fp"]),
        ("mcc_freq", ["mcc_code"]),
        ("timezone_freq", ["timezone"]),
        ("desc_amt_stats", ["event_desc"]),
        ("user_gap_stats", ["customer_id"]),
        ("same_desc_gap_stats", ["customer_id", "event_desc"]),
        ("cust_desc_rank", ["customer_id", "event_desc"]),
        ("session_freq", ["session_id"]),
        ("device_customer_cnt", ["device_fp"]),
        ("session_customer_cnt", ["session_id"]),
        ("device_label_stats", ["device_fp"]),
        ("session_label_stats", ["session_id"]),
    ]
    for stat_name, on_cols in merges:
        sdf = pd.read_parquet(stat_paths[stat_name])
        sdf = optimize_frame_dtypes(sdf)
        df = df.merge(sdf, on=on_cols, how="left", copy=False)
        del sdf
        gc.collect()

    fill_map = {
        "global_freq_event_desc": 0.0,
        "global_freq_device_fp": 0.0,
        "global_freq_mcc": 0.0,
        "global_freq_timezone": 0.0,
        "global_amt_mean_desc": 0.0,
        "global_amt_std_desc": 0.0,
        "user_median_prev_gap": 0.0,
        "user_same_desc_median_gap": 0.0,
        "global_freq_customer_event_desc_rank": 0,
        "global_freq_session_id": 0.0,
        "global_device_customer_cnt": 1,
        "global_session_customer_cnt": 1,
        "global_device_labeled_rate": 0.0,
        "global_device_red_share_labeled": 0.0,
        "global_session_labeled_rate": 0.0,
        "global_session_red_share_labeled": 0.0,
    }
    for col, val in fill_map.items():
        if col in df.columns:
            df[col] = df[col].fillna(val)

    df["user_desc_rate_minus_global_desc_rate"] = df["share_prev_same_desc"] - df["global_freq_event_desc"]
    df["user_mcc_rate_minus_global_mcc_rate"] = df["share_prev_same_mcc"] - df["global_freq_mcc"]
    df["user_timezone_share_minus_global_timezone_share"] = df["share_prev_same_timezone"] - df["global_freq_timezone"]
    df["user_device_share_minus_global_device_share"] = df["share_prev_same_device"] - df["global_freq_device_fp"]
    df["amt_zscore_within_desc_global"] = (df["amt"] - df["global_amt_mean_desc"]) / (df["global_amt_std_desc"] + 1.0)
    df["sec_since_prev_to_user_median_gap"] = np.where(
        df["user_median_prev_gap"] > 0,
        df["sec_since_prev_event"] / (df["user_median_prev_gap"] + 1.0),
        0.0,
    )
    df["sec_since_prev_to_same_desc_gap"] = np.where(
        df["user_same_desc_median_gap"] > 0,
        df["sec_since_prev_same_desc"] / (df["user_same_desc_median_gap"] + 1.0),
        0.0,
    )
    df["is_shared_device_cross_customer"] = (df["global_device_customer_cnt"] >= cfg.shared_device_min_customers).astype(np.int8)
    df["is_shared_session_cross_customer"] = ((df["session_present"] == 1) & (df["global_session_customer_cnt"] >= cfg.shared_session_min_customers)).astype(np.int8)
    df["user_device_cnt_vs_global_device_customers"] = (df["cnt_prev_same_device"] + 1.0) / (df["global_device_customer_cnt"] + 1.0)
    df["user_session_cnt_vs_global_session_customers"] = np.where(
        df["session_present"] == 1,
        (df["cnt_prev_same_session"] + 1.0) / (df["global_session_customer_cnt"] + 1.0),
        0.0,
    )
    df["device_red_share_minus_user_red_rate"] = df["global_device_red_share_labeled"] - df["cust_prev_red_lbl_rate"]
    df["session_red_share_minus_user_red_rate"] = df["global_session_red_share_labeled"] - df["cust_prev_red_lbl_rate"]

    df["hard_negative_score"] = (
        df["same_desc_red_hist_flag"].astype(np.float32) * 1.20
        + df["same_mcc_red_hist_flag"].astype(np.float32) * 0.90
        + df["same_desc_labeled_hist_flag"].astype(np.float32) * 0.50
        + df["same_mcc_labeled_hist_flag"].astype(np.float32) * 0.40
        + df["device_changed_but_session_same"].astype(np.float32) * 0.80
        + df["timezone_changed_but_device_same"].astype(np.float32) * 0.55
        + df["same_device_but_timezone_new"].astype(np.float32) * 0.70
        + df["burst_30m_flag"].astype(np.float32) * 0.40
        + df["burst_2h_flag"].astype(np.float32) * 0.25
        + df["night_hour_flag"].astype(np.float32) * 0.25
        + df["is_shared_device_cross_customer"].astype(np.float32) * 0.35
        + df["is_shared_session_cross_customer"].astype(np.float32) * 0.20
        + (df["global_device_red_share_labeled"] * 2.5).astype(np.float32)
        + (df["global_session_red_share_labeled"] * 2.0).astype(np.float32)
        + np.clip(np.abs(df["amt_zscore_within_desc_global"]), 0.0, 6.0).astype(np.float32) * 0.08
    ).astype(np.float32)
    return optimize_frame_dtypes(df)


def sampled_train_keep_mask(df: pd.DataFrame, cfg: RunConfig) -> np.ndarray:
    target_raw = df["train_target_raw"].values
    event_ids = df["event_id"].astype("int64").values
    event_ts = pd.to_datetime(df["event_ts"])
    recent_mask = event_ts >= cfg.neg_sample_border_ts()
    mod_recent = np.maximum(1, int(cfg.neg_sample_mod_recent))
    mod_old = np.maximum(1, int(cfg.neg_sample_mod_old))
    keep_neg = np.where(recent_mask.values, (event_ids % mod_recent) == 0, (event_ids % mod_old) == 0)
    keep = (target_raw != -1) | keep_neg
    return keep


def apply_hard_negative_mining(df: pd.DataFrame, cfg: RunConfig, val_start: Optional[pd.Timestamp]) -> pd.DataFrame:
    if (not cfg.enable_hard_negative_mining) or "hard_negative_score" not in df.columns:
        return df
    if "sample_weight_mult" not in df.columns:
        df["sample_weight_mult"] = 1.0

    green_mask = (df["train_target_raw"].values == -1)
    if val_start is not None:
        eligible_mask = green_mask & (pd.to_datetime(df["event_ts"]).values < np.datetime64(val_start))
    else:
        eligible_mask = green_mask
    if not np.any(eligible_mask):
        return df

    score = pd.to_numeric(df["hard_negative_score"], errors="coerce").fillna(0.0).values
    cutoff = float(np.quantile(score[eligible_mask], cfg.hard_negative_top_quantile))
    cutoff = max(cutoff, cfg.hard_negative_score_min)
    selected = eligible_mask & (score >= cutoff)
    if np.any(selected):
        df.loc[selected, "sample_weight_mult"] = df.loc[selected, "sample_weight_mult"].astype(np.float32) * np.float32(cfg.hard_negative_weight)
        df["is_hard_negative_mined"] = 0
        df.loc[selected, "is_hard_negative_mined"] = 1
    else:
        df["is_hard_negative_mined"] = 0
    return df


def load_concat_parquet(paths: Sequence[Path], columns: Optional[Sequence[str]] = None) -> pd.DataFrame:
    if not paths:
        return pd.DataFrame()
    if columns is None:
        lf = pl.concat([pl.scan_parquet(str(p)) for p in paths], how="vertical_relaxed")
    else:
        lf = pl.concat([pl.scan_parquet(str(p)).select(list(columns)) for p in paths], how="vertical_relaxed")
    df = collect_streaming(lf).to_pandas()
    return optimize_frame_dtypes(df)


def build_feature_caches(cfg: RunConfig, logger: logging.Logger, paths: Dict[str, object]) -> Tuple[List[Path], List[Path], List[Path]]:
    labels_df = load_labels(paths["labels_path"])
    pretrain_files: List[Path] = paths["pretrain_files"]
    train_files: List[Path] = paths["train_files"]

    train_feat_paths: List[Path] = []
    for i, (pretrain_path, train_path) in enumerate(zip(pretrain_files, train_files), start=1):
        train_feat_paths.append(build_train_feature_part(cfg, logger, i, pretrain_path, train_path, labels_df))

    pretest_df, test_df = clean_test_duplicates(read_table(paths["pretest_path"]), read_table(paths["test_path"]))
    customer_maps = build_part_customer_maps(train_files, logger)
    pretest_parts = assign_test_rows_to_parts(pretest_df, customer_maps)
    test_parts = assign_test_rows_to_parts(test_df, customer_maps)

    pretest_feat_paths: List[Path] = []
    test_feat_paths: List[Path] = []
    for i, (pretrain_path, train_path, pre_sub, test_sub) in enumerate(zip(pretrain_files, train_files, pretest_parts, test_parts), start=1):
        pre_p, test_p = build_infer_feature_part(cfg, logger, i, pretrain_path, train_path, pre_sub, test_sub, labels_df)
        pretest_feat_paths.append(pre_p)
        test_feat_paths.append(test_p)

    return train_feat_paths, pretest_feat_paths, test_feat_paths


def encode_categories(
    train_df: pd.DataFrame,
    other_dfs: Sequence[pd.DataFrame],
    cat_cols: Sequence[str],
) -> Tuple[pd.DataFrame, List[pd.DataFrame], Dict[str, Dict[str, int]]]:
    mappings: Dict[str, Dict[str, int]] = {}
    out_train = train_df.copy()
    out_others = [df.copy() for df in other_dfs]
    for col in cat_cols:
        series_list = [out_train[col].astype(str).fillna("__NA__")] if col in out_train.columns else [pd.Series([], dtype="object")]
        for df in out_others:
            if col in df.columns:
                series_list.append(df[col].astype(str).fillna("__NA__"))
        uniq = pd.concat(series_list, ignore_index=True).drop_duplicates().tolist()
        mapping = {v: i + 1 for i, v in enumerate(uniq)}
        mappings[col] = mapping
        if col in out_train.columns:
            out_train[col] = out_train[col].astype(str).fillna("__NA__").map(mapping).fillna(0).astype(np.int32)
        for i, df in enumerate(out_others):
            if col not in df.columns:
                df[col] = 0
            else:
                df[col] = df[col].astype(str).fillna("__NA__").map(mapping).fillna(0).astype(np.int32)
            out_others[i] = df
    return out_train, out_others, mappings


def apply_category_mappings(df: pd.DataFrame, mappings: Dict[str, Dict[str, int]], cat_cols: Sequence[str]) -> pd.DataFrame:
    out = df.copy()
    for col in cat_cols:
        mapping = mappings.get(col, {})
        if col not in out.columns:
            out[col] = 0
        else:
            out[col] = out[col].astype(str).fillna("__NA__").map(mapping).fillna(0).astype(np.int32)
    return out


def numeric_fill_medians(train_df: pd.DataFrame, other_dfs: Sequence[pd.DataFrame], feature_cols: Sequence[str]) -> Tuple[pd.DataFrame, List[pd.DataFrame], pd.Series]:
    out_train = train_df.copy()
    out_others = [df.copy() for df in other_dfs]
    num_cols = [c for c in feature_cols if c not in DEFAULT_CAT_COLS and c in out_train.columns]
    medians = out_train[num_cols].median(numeric_only=True)
    out_train[num_cols] = out_train[num_cols].fillna(medians)
    for i, df in enumerate(out_others):
        missing_cols = [c for c in num_cols if c not in df.columns]
        for c in missing_cols:
            df[c] = medians[c]
        df[num_cols] = df[num_cols].fillna(medians)
        out_others[i] = df
    return out_train, out_others, medians


def get_feature_cols(df: pd.DataFrame) -> List[str]:
    cols = []
    for c in df.columns:
        if c in META_COLS:
            continue
        if c.startswith("__"):
            continue
        cols.append(c)
    return cols


def ap_eval(preds: np.ndarray, dataset: lgb.Dataset):
    y = dataset.get_label()
    if len(np.unique(y)) < 2:
        return "ap", 0.0, True
    return "ap", float(average_precision_score(y, preds)), True


def lgb_params(cfg: RunConfig, positive_scale: Optional[float] = None) -> Dict[str, object]:
    params = {
        "objective": "binary",
        "metric": "None",
        "learning_rate": cfg.learning_rate,
        "num_leaves": cfg.num_leaves,
        "min_data_in_leaf": cfg.min_data_in_leaf,
        "feature_fraction": cfg.feature_fraction,
        "bagging_fraction": cfg.bagging_fraction,
        "bagging_freq": cfg.bagging_freq,
        "lambda_l1": cfg.lambda_l1,
        "lambda_l2": cfg.lambda_l2,
        "max_bin": cfg.max_bin,
        "seed": cfg.seed,
        "feature_pre_filter": False,
        "verbosity": -1,
        "num_threads": cfg.num_threads,
    }
    if cfg.use_gpu:
        params.update({
            "device_type": "gpu",
            "gpu_use_dp": False,
        })
    if positive_scale is not None and positive_scale > 0:
        params["scale_pos_weight"] = float(positive_scale)
    return params


def train_lgb_binary(
    cfg: RunConfig,
    logger: logging.Logger,
    name: str,
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    X_val: Optional[pd.DataFrame],
    y_val: Optional[np.ndarray],
    w_val: Optional[np.ndarray],
    cat_cols: Sequence[str],
) -> lgb.Booster:
    pos = max(1, int((y_tr == 1).sum()))
    neg = max(1, int((y_tr == 0).sum()))
    pos_scale = min(200.0, max(1.0, neg / pos))
    params = lgb_params(cfg, positive_scale=pos_scale)
    cat_idx = [X_tr.columns.get_loc(c) for c in cat_cols if c in X_tr.columns]
    ds_tr = lgb.Dataset(X_tr, label=y_tr, weight=w_tr, categorical_feature=cat_idx, free_raw_data=False)
    valid_sets = [ds_tr]
    valid_names = ["train"]
    callbacks = [lgb.log_evaluation(period=cfg.log_every)]
    if X_val is not None and y_val is not None and len(y_val) > 0:
        ds_val = lgb.Dataset(X_val, label=y_val, weight=w_val, categorical_feature=cat_idx, reference=ds_tr, free_raw_data=False)
        valid_sets.append(ds_val)
        valid_names.append("valid")
        callbacks.append(lgb.early_stopping(cfg.early_stopping_rounds, first_metric_only=True, verbose=True))
    else:
        ds_val = None

    logger.info("[%s] train rows=%s pos=%s neg=%s pos_scale=%.2f", name, len(X_tr), int((y_tr == 1).sum()), int((y_tr == 0).sum()), pos_scale)
    booster = lgb.train(
        params=params,
        train_set=ds_tr,
        num_boost_round=cfg.num_boost_round,
        valid_sets=valid_sets,
        valid_names=valid_names,
        feval=ap_eval,
        callbacks=callbacks,
    )
    return booster



def prepare_main_frames(
    cfg: RunConfig,
    honest_stats: Dict[str, Path],
    train_feat_paths: Sequence[Path],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    stat_tables = _load_stat_tables(honest_stats)
    train_chunks: List[pd.DataFrame] = []
    val_chunks: List[pd.DataFrame] = []

    for i, path in enumerate(train_feat_paths, start=1):
        df = pd.read_parquet(path)
        if df.empty:
            continue
        df = enrich_with_global_stats_preloaded(df, stat_tables, cfg)
        df = optimize_frame_dtypes(df)
        df = df.loc[sampled_train_keep_mask(df, cfg)].reset_index(drop=True)
        df["sample_weight_mult"] = df.get("sample_weight_mult", 1.0)
        df = apply_hard_negative_mining(df, cfg, cfg.val_start_ts())

        event_ts = pd.to_datetime(df["event_ts"])
        tr = df.loc[event_ts < cfg.val_start_ts()].reset_index(drop=True)
        va = df.loc[event_ts >= cfg.val_start_ts()].reset_index(drop=True)
        if not tr.empty:
            train_chunks.append(tr)
        if not va.empty:
            val_chunks.append(va)
        del df, tr, va, event_ts
        gc.collect()

    del stat_tables
    gc.collect()
    train_part = pd.concat(train_chunks, ignore_index=True) if train_chunks else pd.DataFrame()
    val_part = pd.concat(val_chunks, ignore_index=True) if val_chunks else pd.DataFrame()
    return optimize_frame_dtypes(train_part), optimize_frame_dtypes(val_part)


def base_weights_for_target(target_raw: np.ndarray) -> np.ndarray:
    out = np.ones(len(target_raw), dtype=np.float32)
    out[target_raw == 1] = 8.0
    out[target_raw == 0] = 3.0
    return out


def train_model_family(
    cfg: RunConfig,
    logger: logging.Logger,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_cols: Sequence[str],
    cat_cols: Sequence[str],
) -> Tuple[Dict[str, lgb.Booster], Dict[str, float], Dict[str, float], Dict[str, Dict[str, int]], pd.Series]:
    all_for_encoding = [val_df]
    enc_train, enc_others, mappings = encode_categories(train_df, all_for_encoding, cat_cols)
    enc_val = enc_others[0]
    enc_train, [enc_val], medians = numeric_fill_medians(enc_train, [enc_val], feature_cols)

    X_train = enc_train[feature_cols]
    X_val = enc_val[feature_cols]

    raw_target_train = enc_train["train_target_raw"].values
    raw_target_val = enc_val["train_target_raw"].values
    base_w_train = base_weights_for_target(raw_target_train) * enc_train["sample_weight_mult"].astype(np.float32).values
    base_w_val = base_weights_for_target(raw_target_val) * enc_val["sample_weight_mult"].astype(np.float32).values

    models: Dict[str, lgb.Booster] = {}
    metrics: Dict[str, float] = {}

    # main
    y_tr = (raw_target_train == 1).astype(np.int8)
    y_val = (raw_target_val == 1).astype(np.int8)
    models["main"] = train_lgb_binary(cfg, logger, "main", X_train, y_tr, base_w_train, X_val, y_val, base_w_val, cat_cols)
    metrics["ap_main"] = average_precision_score(y_val, models["main"].predict(X_val, num_iteration=models["main"].best_iteration))

    # recent
    recent_tr_mask = pd.to_datetime(enc_train["event_ts"]) >= cfg.recent_border_ts()
    recent_val_mask = pd.to_datetime(enc_val["event_ts"]) >= cfg.recent_border_ts()
    if recent_tr_mask.sum() < 5000:
        recent_tr_mask[:] = True
    if recent_val_mask.sum() < 1000:
        recent_val_mask[:] = True
    models["recent"] = train_lgb_binary(
        cfg,
        logger,
        "recent",
        X_train.loc[recent_tr_mask],
        y_tr[recent_tr_mask],
        base_w_train[recent_tr_mask],
        X_val.loc[recent_val_mask],
        y_val[recent_val_mask],
        base_w_val[recent_val_mask],
        cat_cols,
    )
    metrics["ap_recent"] = average_precision_score(y_val[recent_val_mask], models["recent"].predict(X_val.loc[recent_val_mask], num_iteration=models["recent"].best_iteration))

    # susp: (red + yellow) vs green
    y_tr_susp = (raw_target_train != -1).astype(np.int8)
    y_val_susp = (raw_target_val != -1).astype(np.int8)
    models["susp"] = train_lgb_binary(cfg, logger, "susp", X_train, y_tr_susp, base_w_train, X_val, y_val_susp, base_w_val, cat_cols)
    metrics["ap_susp"] = average_precision_score(y_val_susp, models["susp"].predict(X_val, num_iteration=models["susp"].best_iteration))

    # rg: red vs yellow
    rg_tr_mask = raw_target_train != -1
    rg_val_mask = raw_target_val != -1
    y_tr_rg = (raw_target_train[rg_tr_mask] == 1).astype(np.int8)
    y_val_rg = (raw_target_val[rg_val_mask] == 1).astype(np.int8)
    w_tr_rg = base_w_train[rg_tr_mask]
    w_val_rg = base_w_val[rg_val_mask]
    models["rg"] = train_lgb_binary(
        cfg, logger, "rg",
        X_train.loc[rg_tr_mask], y_tr_rg, w_tr_rg,
        X_val.loc[rg_val_mask], y_val_rg, w_val_rg,
        cat_cols,
    )
    metrics["ap_rg"] = average_precision_score(y_val_rg, models["rg"].predict(X_val.loc[rg_val_mask], num_iteration=models["rg"].best_iteration))

    blend_weights = search_blend_weights(
        models=models,
        X_val=X_val,
        y_val=y_val,
    )
    metrics["blend_main"] = blend_weights["w_main"]
    metrics["blend_recent"] = blend_weights["w_recent"]
    metrics["blend_prod"] = blend_weights["w_prod"]
    metrics["ap_blend"] = blend_weights["best_ap"]

    model_dir = cfg.output_dir / "honest_models"
    model_dir.mkdir(parents=True, exist_ok=True)
    for name, model in models.items():
        model.save_model(str(model_dir / f"{name}.txt"))
    with open(model_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    with open(model_dir / "medians.json", "w", encoding="utf-8") as f:
        json.dump({k: float(v) if pd.notnull(v) else 0.0 for k, v in medians.items()}, f, ensure_ascii=False, indent=2)

    return models, blend_weights, metrics, mappings, medians


def score_model_family(models: Dict[str, lgb.Booster], X: pd.DataFrame) -> pd.DataFrame:
    p_main = models["main"].predict(X, num_iteration=models["main"].best_iteration)
    p_recent = models["recent"].predict(X, num_iteration=models["recent"].best_iteration)
    p_susp = models["susp"].predict(X, num_iteration=models["susp"].best_iteration)
    p_rg = models["rg"].predict(X, num_iteration=models["rg"].best_iteration)
    out = pd.DataFrame({
        "p_main": p_main,
        "p_recent": p_recent,
        "p_susp": p_susp,
        "p_rg": p_rg,
    })
    out["raw_main"] = logit(out["p_main"].values)
    out["raw_recent"] = logit(out["p_recent"].values)
    out["raw_susp"] = logit(out["p_susp"].values)
    out["raw_rg"] = logit(out["p_rg"].values)
    out["raw_prod"] = logit(out["p_susp"].values * out["p_rg"].values)
    return out


def search_blend_weights(models: Dict[str, lgb.Booster], X_val: pd.DataFrame, y_val: np.ndarray) -> Dict[str, float]:
    preds = score_model_family(models, X_val)
    best = {"best_ap": -1.0, "w_main": 0.5, "w_recent": 0.2, "w_prod": 0.3}
    grid = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    raw_main = preds["raw_main"].values
    raw_recent = preds["raw_recent"].values
    raw_prod = preds["raw_prod"].values
    for w_main in grid:
        for w_recent in grid:
            if w_main + w_recent > 1.0:
                continue
            w_prod = 1.0 - w_main - w_recent
            raw = w_main * raw_main + w_recent * raw_recent + w_prod * raw_prod
            p = sigmoid(raw)
            ap = average_precision_score(y_val, p)
            if ap > best["best_ap"]:
                best = {"best_ap": float(ap), "w_main": float(w_main), "w_recent": float(w_recent), "w_prod": float(w_prod)}
    return best


def append_consensus_columns(pred_df: pd.DataFrame, cfg: RunConfig) -> pd.DataFrame:
    pred_df = pred_df.copy()
    pred_df["red_agree"] = (
        (pred_df["p_blend"] >= cfg.pseudo_red_min).astype(np.int8)
        + (pred_df["p_main"] >= cfg.pseudo_red_main_min).astype(np.int8)
        + (pred_df["p_recent"] >= cfg.pseudo_red_recent_min).astype(np.int8)
        + (pred_df["p_susp"] >= cfg.pseudo_susp_red_min).astype(np.int8)
        + (pred_df["p_rg"] >= cfg.pseudo_rg_red_min).astype(np.int8)
    )
    pred_df["yellow_agree"] = (
        (pred_df["p_susp"] >= cfg.pseudo_yellow_susp_min).astype(np.int8)
        + (pred_df["p_rg"] <= cfg.pseudo_rg_yellow_max).astype(np.int8)
        + (pred_df["p_blend"] <= cfg.pseudo_blend_yellow_max).astype(np.int8)
        + (pred_df["p_main"] <= cfg.pseudo_yellow_main_max).astype(np.int8)
        + (pred_df["p_recent"] <= cfg.pseudo_yellow_recent_max).astype(np.int8)
    )
    pred_df["green_agree"] = (
        (pred_df["p_blend"] <= cfg.pseudo_green_max).astype(np.int8)
        + (pred_df["p_main"] <= cfg.pseudo_green_main_max).astype(np.int8)
        + (pred_df["p_recent"] <= cfg.pseudo_green_recent_max).astype(np.int8)
        + (pred_df["p_susp"] <= cfg.pseudo_susp_green_max).astype(np.int8)
    )
    return pred_df


def finalize_top_candidates(df: pd.DataFrame, top_n: int, sort_cols: List[str], ascending: List[bool], oversample_factor: int = 3) -> pd.DataFrame:
    if df.empty:
        return df
    keep_n = max(top_n, min(len(df), max(top_n * oversample_factor, top_n + 2048)))
    return df.sort_values(sort_cols, ascending=ascending).head(keep_n).reset_index(drop=True)


def select_pseudo_from_scored(
    pred_df: pd.DataFrame,
    feature_df: pd.DataFrame,
    cfg: RunConfig,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    pred_df = append_consensus_columns(pred_df, cfg)

    red = pred_df.loc[pred_df["red_agree"] >= cfg.pseudo_consensus_min_agree].copy()
    if not red.empty:
        red["pseudo_conf"] = (
            red["p_blend"] * red["p_susp"] * red["p_rg"]
            * (0.75 + 0.25 * (red["p_main"] + red["p_recent"]) / 2.0)
            * (red["red_agree"] / 5.0)
        )

    taken_red = set(red["event_id"].tolist()) if not red.empty else set()

    yellow_need = max(4, cfg.pseudo_consensus_min_agree)
    yellow = pred_df.loc[(pred_df["yellow_agree"] >= yellow_need) & (~pred_df["event_id"].isin(taken_red))].copy()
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
    green = pred_df.loc[(pred_df["green_agree"] >= green_need) & (~pred_df["event_id"].isin(taken_y))].copy()
    if not green.empty:
        green["pseudo_conf"] = (
            (1.0 - green["p_blend"])
            * (1.0 - green["p_main"])
            * (1.0 - green["p_recent"])
            * (1.0 - green["p_susp"])
            * (green["green_agree"] / 4.0)
        )

    keep_cols = ["event_id", "customer_id", "event_ts"]
    red = red.merge(feature_df, on=keep_cols, how="left") if not red.empty else red
    yellow = yellow.merge(feature_df, on=keep_cols, how="left") if not yellow.empty else yellow
    green = green.merge(feature_df, on=keep_cols, how="left") if not green.empty else green

    return red, yellow, green


def prepare_scored_frame(
    feature_df: pd.DataFrame,
    score_df: pd.DataFrame,
    blend_weights: Dict[str, float],
) -> pd.DataFrame:
    out = pd.concat([feature_df[["event_id", "customer_id", "event_ts"]].reset_index(drop=True), score_df.reset_index(drop=True)], axis=1)
    raw_blend = (
        blend_weights["w_main"] * out["raw_main"].values
        + blend_weights["w_recent"] * out["raw_recent"].values
        + blend_weights["w_prod"] * out["raw_prod"].values
    )
    out["raw_blend"] = raw_blend
    out["p_blend"] = sigmoid(raw_blend)
    return out


def build_pseudo_dataset(
    cfg: RunConfig,
    logger: logging.Logger,
    models: Dict[str, lgb.Booster],
    blend_weights: Dict[str, float],
    honest_stats: Dict[str, Path],
    pretest_feat_paths: Sequence[Path],
    feature_cols: Sequence[str],
    cat_cols: Sequence[str],
    cat_mappings: Dict[str, Dict[str, int]],
    medians: pd.Series,
) -> pd.DataFrame:
    if not cfg.use_pseudolabeling:
        return pd.DataFrame()

    stat_tables = _load_stat_tables(honest_stats)
    red_keep = pd.DataFrame()
    yellow_keep = pd.DataFrame()
    green_keep = pd.DataFrame()

    for i, path in enumerate(pretest_feat_paths, start=1):
        part_df = pd.read_parquet(path)
        if part_df.empty:
            continue
        part_df = enrich_with_global_stats_preloaded(part_df, stat_tables, cfg)
        part_df = optimize_frame_dtypes(part_df)

        enc_part = apply_category_mappings(part_df.copy(), cat_mappings, cat_cols)
        for c in feature_cols:
            if c not in enc_part.columns:
                enc_part[c] = medians.get(c, 0.0)
        enc_part[feature_cols] = enc_part[feature_cols].fillna(medians)

        score_df = score_model_family(models, enc_part[feature_cols])
        scored = prepare_scored_frame(part_df, score_df, blend_weights)
        red, yellow, green = select_pseudo_from_scored(scored, part_df, cfg)

        if not red.empty:
            red_keep = pd.concat([red_keep, red], ignore_index=True)
            red_keep = finalize_top_candidates(red_keep, cfg.pseudo_max_red, ["pseudo_conf", "p_blend"], [False, False])
        taken_red = set(red_keep["event_id"].tolist()) if not red_keep.empty else set()

        if not yellow.empty:
            yellow = yellow.loc[~yellow["event_id"].isin(taken_red)]
            yellow_keep = pd.concat([yellow_keep, yellow], ignore_index=True)
            yellow_keep = finalize_top_candidates(yellow_keep, cfg.pseudo_max_yellow, ["pseudo_conf", "p_susp"], [False, False])

        taken_y = taken_red | (set(yellow_keep["event_id"].tolist()) if not yellow_keep.empty else set())
        if not green.empty:
            green = green.loc[~green["event_id"].isin(taken_y)]
            green_keep = pd.concat([green_keep, green], ignore_index=True)
            green_keep = finalize_top_candidates(green_keep, cfg.pseudo_max_green, ["pseudo_conf", "p_blend"], [False, True])

        logger.info("Pretest part %s -> red=%s yellow=%s green=%s", i, len(red_keep), len(yellow_keep), len(green_keep))
        del part_df, enc_part, score_df, scored, red, yellow, green
        gc.collect()

    if not red_keep.empty:
        red_keep = red_keep.sort_values(["pseudo_conf", "p_blend"], ascending=False).head(cfg.pseudo_max_red).copy()
        red_keep["train_target_raw"] = 1
        red_keep["sample_weight_mult"] = cfg.pseudo_weight_red * (
            0.5 + 0.5 * ((red_keep["p_blend"] - cfg.pseudo_red_min) / max(1e-6, 1.0 - cfg.pseudo_red_min)).clip(0, 1)
        ) * (0.75 + 0.25 * (red_keep["red_agree"] / 5.0))

    taken_ids = set(red_keep["event_id"].tolist()) if not red_keep.empty else set()
    if not yellow_keep.empty:
        yellow_keep = yellow_keep.loc[~yellow_keep["event_id"].isin(taken_ids)].sort_values(["pseudo_conf", "p_susp"], ascending=False).head(cfg.pseudo_max_yellow).copy()
        yellow_keep["train_target_raw"] = 0
        yellow_keep["sample_weight_mult"] = cfg.pseudo_weight_yellow * (
            0.5 + 0.5 * ((yellow_keep["p_susp"] - cfg.pseudo_yellow_susp_min) / max(1e-6, 1.0 - cfg.pseudo_yellow_susp_min)).clip(0, 1)
        ) * (0.75 + 0.25 * (yellow_keep["yellow_agree"] / 5.0))
        taken_ids.update(yellow_keep["event_id"].tolist())

    if not green_keep.empty:
        green_keep = green_keep.loc[~green_keep["event_id"].isin(taken_ids)].sort_values(["pseudo_conf", "p_blend"], ascending=[False, True]).head(cfg.pseudo_max_green).copy()
        green_keep["train_target_raw"] = -1
        green_keep["sample_weight_mult"] = cfg.pseudo_weight_green * (
            0.5 + 0.5 * ((cfg.pseudo_green_max - green_keep["p_blend"]) / max(1e-6, cfg.pseudo_green_max)).clip(0, 1)
        ) * (0.75 + 0.25 * (green_keep["green_agree"] / 4.0))

    del stat_tables
    gc.collect()
    pseudo_df = pd.concat([red_keep, yellow_keep, green_keep], ignore_index=True)
    if not pseudo_df.empty:
        pseudo_df["period"] = "pseudo_pretest"
        pseudo_df["sample_weight_mult"] = pseudo_df["sample_weight_mult"].clip(lower=0.05).astype(np.float32)
        pseudo_df.to_parquet(cfg.output_dir / "pseudo_selected.parquet", index=False)
    logger.info("Pseudo dataset size: %s", len(pseudo_df))
    return pseudo_df



def train_full_models(
    cfg: RunConfig,
    logger: logging.Logger,
    full_stats: Dict[str, Path],
    train_feat_paths: Sequence[Path],
    pseudo_df: pd.DataFrame,
    blend_weights_seed: Dict[str, float],
) -> Tuple[Dict[str, lgb.Booster], Dict[str, float], Dict[str, Dict[str, int]], pd.Series, List[str], List[str]]:
    stat_tables = _load_stat_tables(full_stats)
    full_chunks: List[pd.DataFrame] = []

    for i, path in enumerate(train_feat_paths, start=1):
        part = pd.read_parquet(path)
        if part.empty:
            continue
        part = enrich_with_global_stats_preloaded(part, stat_tables, cfg)
        part = optimize_frame_dtypes(part)
        part = part.loc[sampled_train_keep_mask(part, cfg)].reset_index(drop=True)
        part["sample_weight_mult"] = part.get("sample_weight_mult", 1.0)
        full_chunks.append(part)
        del part
        gc.collect()

    del stat_tables
    gc.collect()

    full_train = pd.concat(full_chunks, ignore_index=True) if full_chunks else pd.DataFrame()
    del full_chunks
    gc.collect()

    if not pseudo_df.empty:
        full_train = pd.concat([full_train, pseudo_df], ignore_index=True, sort=False)
    full_train = apply_hard_negative_mining(full_train, cfg, None)

    feature_cols = get_feature_cols(full_train)
    cat_cols = [c for c in DEFAULT_CAT_COLS if c in full_train.columns]
    enc_full, _, mappings = encode_categories(full_train, [], cat_cols)
    enc_full, _, medians = numeric_fill_medians(enc_full, [], feature_cols)

    X_full = enc_full[feature_cols]
    raw_target = enc_full["train_target_raw"].values
    weights = base_weights_for_target(raw_target) * enc_full["sample_weight_mult"].astype(np.float32).values

    models = {}
    y_main = (raw_target == 1).astype(np.int8)
    models["main"] = train_lgb_binary(cfg, logger, "full_main", X_full, y_main, weights, None, None, None, cat_cols)

    recent_mask = pd.to_datetime(enc_full["event_ts"]) >= cfg.recent_border_ts()
    if recent_mask.sum() < 5000:
        recent_mask[:] = True
    models["recent"] = train_lgb_binary(cfg, logger, "full_recent", X_full.loc[recent_mask], y_main[recent_mask], weights[recent_mask], None, None, None, cat_cols)

    y_susp = (raw_target != -1).astype(np.int8)
    models["susp"] = train_lgb_binary(cfg, logger, "full_susp", X_full, y_susp, weights, None, None, None, cat_cols)

    rg_mask = raw_target != -1
    y_rg = (raw_target[rg_mask] == 1).astype(np.int8)
    models["rg"] = train_lgb_binary(cfg, logger, "full_rg", X_full.loc[rg_mask], y_rg, weights[rg_mask], None, None, None, cat_cols)

    blend_weights = dict(blend_weights_seed)
    model_dir = cfg.output_dir / "full_models"
    model_dir.mkdir(parents=True, exist_ok=True)
    for name, model in models.items():
        model.save_model(str(model_dir / f"{name}.txt"))

    return models, blend_weights, mappings, medians, feature_cols, cat_cols


def encode_with_reference(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    cat_cols: Sequence[str],
    cat_mappings: Dict[str, Dict[str, int]],
    medians: pd.Series,
) -> pd.DataFrame:
    enc_df = apply_category_mappings(df.copy(), cat_mappings, cat_cols)
    for c in feature_cols:
        if c not in enc_df.columns:
            enc_df[c] = medians.get(c, 0.0)
    enc_df[feature_cols] = enc_df[feature_cols].fillna(medians)
    return enc_df



def score_test_parts(
    cfg: RunConfig,
    logger: logging.Logger,
    models: Dict[str, lgb.Booster],
    blend_weights: Dict[str, float],
    full_stats: Dict[str, Path],
    test_feat_paths: Sequence[Path],
    feature_cols: Sequence[str],
    cat_cols: Sequence[str],
    cat_mappings: Dict[str, Dict[str, int]],
    medians: pd.Series,
) -> pd.DataFrame:
    stat_tables = _load_stat_tables(full_stats)
    out_chunks = []
    for i, path in enumerate(test_feat_paths, start=1):
        part_df = pd.read_parquet(path)
        if part_df.empty:
            continue
        part_df = enrich_with_global_stats_preloaded(part_df, stat_tables, cfg)
        part_df = optimize_frame_dtypes(part_df)
        enc_part = encode_with_reference(part_df, feature_cols, cat_cols, cat_mappings, medians)
        score_df = score_model_family(models, enc_part[feature_cols])
        scored = prepare_scored_frame(part_df, score_df, blend_weights)
        scored = scored[["event_id", "p_blend"]].rename(columns={"p_blend": "predict"})
        out_chunks.append(scored)
        logger.info("Scored test part %s: %s rows", i, len(scored))
        del part_df, enc_part, score_df, scored
        gc.collect()
    del stat_tables
    gc.collect()
    if not out_chunks:
        return pd.DataFrame(columns=["event_id", "predict"])
    return pd.concat(out_chunks, ignore_index=True)


def save_submission(cfg: RunConfig, submission_df: pd.DataFrame) -> None:
    submission_df = submission_df.sort_values("event_id").reset_index(drop=True)
    out_csv = cfg.output_dir / "submission.csv"
    submission_df.to_csv(out_csv, index=False)
    submission_df.to_parquet(cfg.output_dir / "submission.parquet", index=False)


def main() -> None:
    cfg = parse_args()
    logger = setup_logging(cfg.output_dir)
    logger.info("Config:\n%s", json.dumps(asdict(cfg), ensure_ascii=False, indent=2, default=str))

    paths = discover_input_paths(cfg, logger)
    train_feat_paths, pretest_feat_paths, test_feat_paths = build_feature_caches(cfg, logger, paths)

    honest_stats = build_global_stats_from_train(cfg, logger, train_feat_paths, mode="honest", val_cutoff=cfg.val_start_ts())

    train_part, val_part = prepare_main_frames(cfg, honest_stats, train_feat_paths)
    feature_cols = get_feature_cols(train_part)
    cat_cols = [c for c in DEFAULT_CAT_COLS if c in feature_cols]

    models_honest, blend_honest, metrics, honest_cat_mappings, honest_medians = train_model_family(cfg, logger, train_part, val_part, feature_cols, cat_cols)
    logger.info("Honest metrics: %s", metrics)

    pseudo_df = build_pseudo_dataset(
        cfg, logger, models_honest, blend_honest, honest_stats, pretest_feat_paths,
        feature_cols, cat_cols, honest_cat_mappings, honest_medians,
    )

    del train_part, val_part
    gc.collect()

    if cfg.retrain_on_full:
        full_stats = build_global_stats_from_train(cfg, logger, train_feat_paths, mode="full", val_cutoff=None)
        gc.collect()
        models_full, blend_full, full_cat_mappings, full_medians, full_feature_cols, full_cat_cols = train_full_models(
            cfg, logger, full_stats, train_feat_paths, pseudo_df, blend_honest
        )
        submission = score_test_parts(
            cfg, logger, models_full, blend_full, full_stats, test_feat_paths,
            full_feature_cols, full_cat_cols, full_cat_mappings, full_medians,
        )
    else:
        submission = score_test_parts(
            cfg, logger, models_honest, blend_honest, honest_stats, test_feat_paths,
            feature_cols, cat_cols, honest_cat_mappings, honest_medians,
        )

    save_submission(cfg, submission)
    logger.info("Done. Submission rows=%s saved to %s", len(submission), cfg.output_dir / "submission.csv")


if __name__ == "__main__":
    main()
