#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Run inference for the original memsafe neural pipeline from saved checkpoints,
without retraining, and export normalized parquet files for the CatBoost stack.

Expected outputs in --output-dir:
- nn_train_oof.parquet              (copied/normalized from original run)
- nn_train_final_model.parquet      (full-train predictions from final_model.pt)
- nn_pretest_final_model.parquet    (pretest predictions from final_model.pt)
- nn_test_final_model.parquet       (test predictions from final_model.pt)
- nn_pretest_cv_ensemble.parquet    (pretest mean prediction over fold checkpoints)
- nn_test_cv_ensemble.parquet       (test mean prediction over fold checkpoints)
- manifest.json
- run_options.json / results.json   (copied from original run if present)
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import logging
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

PRETEST_DATASET_ID = 2
TEST_DATASET_ID = 3
TRAIN_DATASET_ID = 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--nn-run-dir", type=Path, required=True, help="Path to finished neural run dir with models/ and run_options.json")
    parser.add_argument("--input-path", type=str, required=True, help="Same parquet/glob input path used by the original neural pipeline")
    parser.add_argument("--output-dir", type=Path, default=Path("nn_data"))
    parser.add_argument("--train-script-path", type=Path, default=None, help="Path to train_last_n_pooling_original_memsafe_v2.py")
    parser.add_argument("--batch-size", type=int, default=None, help="Override inference batch size")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--skip-cv-ensemble", action="store_true")
    parser.add_argument("--skip-final-model", action="store_true")
    return parser.parse_args()


def setup_logger(output_dir: Path) -> logging.Logger:
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("nn_inference_to_nn_data")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    fh = logging.FileHandler(output_dir / "nn_inference.log", encoding="utf-8")
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    sh = logging.StreamHandler()
    sh.setFormatter(formatter)
    logger.addHandler(sh)
    return logger


def load_train_module(train_script_path: Path):
    spec = importlib.util.spec_from_file_location("guardian_nn_train_mod", train_script_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import train script from {train_script_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, payload: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, default=str)


def normalize_pred_df(df: pd.DataFrame) -> pd.DataFrame:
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

    cols = ["event_id", "nn_final", "nn_red", "nn_susp", "nn_ry"]
    for c in cols:
        if c not in out.columns:
            if c == "event_id":
                raise ValueError("Prediction dataframe must contain event_id")
            out[c] = np.nan
    out = out[cols].copy()
    out["event_id"] = pd.to_numeric(out["event_id"], errors="raise").astype(np.int64)
    for c in cols[1:]:
        out[c] = pd.to_numeric(out[c], errors="coerce").astype(np.float32)
    out = out.drop_duplicates(subset=["event_id"], keep="last").sort_values("event_id").reset_index(drop=True)
    return out


def load_checkpoint(checkpoint_path: Path, train_mod, device: torch.device):
    try:
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except TypeError:
        # Older PyTorch versions do not support weights_only.
        payload = torch.load(checkpoint_path, map_location="cpu")
    model_config_payload = payload["model_config"]
    if isinstance(model_config_payload, dict):
        model_config = train_mod.ModelConfig(**model_config_payload)
    else:
        model_config = model_config_payload

    cat_cols = payload.get("active_cat_cols")
    if cat_cols is None:
        cat_cols = payload.get("cat_cols")
    if cat_cols is None:
        raise KeyError("Checkpoint missing categorical column list: expected 'active_cat_cols' or 'cat_cols'")

    num_cols = payload.get("active_num_cols")
    if num_cols is None:
        num_cols = payload.get("num_cols")
    # num_cols is currently not needed to rebuild the model, but validating its presence
    # here gives a clearer error if the checkpoint format is unexpectedly incomplete.
    if num_cols is None:
        raise KeyError("Checkpoint missing numerical column list: expected 'active_num_cols' or 'num_cols'")

    model = train_mod.build_model(
        cat_cols=cat_cols,
        cat_cardinalities_total=payload["cat_cardinalities_total"],
        cat_real_cardinalities=payload["cat_real_cardinalities"],
        model_config=model_config,
        device=device,
    )
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return payload, model, model_config


def pick_batch_size(args: argparse.Namespace, run_opts: dict, device: torch.device) -> int:
    if args.batch_size is not None:
        return int(args.batch_size)
    if device.type == "cuda":
        return int(run_opts.get("batch_size_gpu", 64))
    return int(run_opts.get("batch_size_cpu", 16))


def maybe_copy(src: Path, dst: Path) -> None:
    if src.exists():
        shutil.copy2(src, dst)


def build_infer_store_for_folds(train_mod, run_opts: dict, logger: logging.Logger):
    use_label_history = bool(run_opts.get("use_label_history", False))
    active_cat_cols = train_mod.get_active_cat_cols()
    infer_history_tail_events = run_opts.get("infer_history_tail_events")
    if infer_history_tail_events is None:
        infer_history_tail_events = int(run_opts["last_n"])
    else:
        infer_history_tail_events = int(infer_history_tail_events)

    store, _ = train_mod.load_and_preprocess(
        input_path=run_opts["input_path"],
        active_cat_cols=active_cat_cols,
        use_label_history=use_label_history,
        logger=logger,
        dataset_filter=[PRETEST_DATASET_ID, TEST_DATASET_ID],
        history_tail_dataset_ids=[0, TRAIN_DATASET_ID] if infer_history_tail_events > 0 else None,
        history_tail_before_dt=train_mod.TRAIN_END_EXCLUSIVE,
        history_tail_events=max(0, infer_history_tail_events),
        num_matrix_dtype=run_opts.get("num_matrix_dtype", "float16"),
        dedup_event_id_keep_last=True,
        tag="NN inference folds",
    )
    segments = train_mod.build_segments(
        customer_id=store.customer_id,
        event_dttm=store.event_dttm,
        last_n=int(run_opts["last_n"]),
        max_pred_seq_len=int(run_opts["max_pred_seq_len"]),
        use_future_branches=bool(run_opts.get("use_future_branches", False)),
        future_windows=list(run_opts.get("future_windows", [3, 10, 30, 100])),
        future_max_hours=float(run_opts.get("future_max_hours", 24.0)),
    )
    return store, segments


def build_store_for_final_model(train_mod, run_opts: dict, logger: logging.Logger):
    use_label_history = bool(run_opts.get("use_label_history", False))
    active_cat_cols = train_mod.get_active_cat_cols()
    final_pretrain_tail_events = run_opts.get("final_pretrain_tail_events")
    if final_pretrain_tail_events is None:
        final_pretrain_tail_events = int(run_opts["last_n"])
    else:
        final_pretrain_tail_events = int(final_pretrain_tail_events)

    store, _ = train_mod.load_and_preprocess(
        input_path=run_opts["input_path"],
        active_cat_cols=active_cat_cols,
        use_label_history=use_label_history,
        logger=logger,
        dataset_filter=[TRAIN_DATASET_ID, PRETEST_DATASET_ID, TEST_DATASET_ID],
        history_tail_dataset_ids=[0] if final_pretrain_tail_events > 0 else None,
        history_tail_before_dt=train_mod.TRAIN_START,
        history_tail_events=max(0, final_pretrain_tail_events),
        num_matrix_dtype=run_opts.get("num_matrix_dtype", "float16"),
        dedup_event_id_keep_last=True,
        tag="NN inference final-model",
    )
    segments = train_mod.build_segments(
        customer_id=store.customer_id,
        event_dttm=store.event_dttm,
        last_n=int(run_opts["last_n"]),
        max_pred_seq_len=int(run_opts["max_pred_seq_len"]),
        use_future_branches=bool(run_opts.get("use_future_branches", False)),
        future_windows=list(run_opts.get("future_windows", [3, 10, 30, 100])),
        future_max_hours=float(run_opts.get("future_max_hours", 24.0)),
    )
    return store, segments


def run_prediction_for_mask(train_mod, model, encoded_store, segments: np.ndarray, pred_mask: np.ndarray, future_visible_mask: np.ndarray, batch_size: int, device: torch.device) -> pd.DataFrame:
    selected_global_index = np.flatnonzero(pred_mask)
    if len(selected_global_index) == 0:
        return pd.DataFrame(columns=["event_id", "nn_final", "nn_red", "nn_susp", "nn_ry"])

    subset_segments = train_mod.filter_segments_by_target_mask(segments, pred_mask)
    dataset = train_mod.SequenceSegmentDataset(
        store=encoded_store,
        segments=subset_segments,
        row_train_mask=np.zeros_like(pred_mask, dtype=bool),
        row_pred_mask=pred_mask,
        row_future_visible_mask=future_visible_mask,
    )
    loader = train_mod.make_loader(dataset, batch_size=batch_size, shuffle=False, device=device)
    pred_all = train_mod.predict_loader_all(model=model, loader=loader, device=device, use_pred_mask=True)

    pred_pos = train_mod.map_positions(selected_global_index, pred_all["idx"])
    out = pd.DataFrame(
        {
            "event_id": encoded_store.event_id[selected_global_index],
            "nn_final": np.full(len(selected_global_index), np.nan, dtype=np.float32),
            "nn_red": np.full(len(selected_global_index), np.nan, dtype=np.float32),
            "nn_susp": np.full(len(selected_global_index), np.nan, dtype=np.float32),
            "nn_ry": np.full(len(selected_global_index), np.nan, dtype=np.float32),
        }
    )
    out.loc[pred_pos, "nn_final"] = pred_all["final_score"]
    out.loc[pred_pos, "nn_red"] = pred_all["red_score"]
    out.loc[pred_pos, "nn_susp"] = pred_all["suspicious_score"]
    out.loc[pred_pos, "nn_ry"] = pred_all["ry_score"]
    return out.sort_values("event_id").reset_index(drop=True)


def build_encoded_store_from_checkpoint(train_mod, store, payload, logger: logging.Logger, tag: str):
    encoded_store, _, _, _ = train_mod.build_encoded_store_from_vocab(
        store=store,
        cat_vocab_values=payload["cat_vocab_values"],
        cat_mode_info=payload["cat_mode_info"],
        logger=logger,
        tag=tag,
    )
    return encoded_store


def average_prediction_frames(frames: List[pd.DataFrame]) -> pd.DataFrame:
    if not frames:
        return pd.DataFrame(columns=["event_id", "nn_final", "nn_red", "nn_susp", "nn_ry"])
    merged = frames[0].copy()
    merged = merged.rename(columns={c: f"{c}__0" for c in ["nn_final", "nn_red", "nn_susp", "nn_ry"]})
    for i, frame in enumerate(frames[1:], start=1):
        frame_i = frame.rename(columns={c: f"{c}__{i}" for c in ["nn_final", "nn_red", "nn_susp", "nn_ry"]})
        merged = merged.merge(frame_i, on="event_id", how="outer")
    out = pd.DataFrame({"event_id": merged["event_id"]})
    for base in ["nn_final", "nn_red", "nn_susp", "nn_ry"]:
        cols = [c for c in merged.columns if c.startswith(base + "__")]
        out[base] = merged[cols].mean(axis=1, skipna=True).astype(np.float32)
    return out.sort_values("event_id").reset_index(drop=True)


def main() -> None:
    args = parse_args()
    logger = setup_logger(args.output_dir)

    run_dir = args.nn_run_dir
    run_options_path = run_dir / "run_options.json"
    if not run_options_path.exists():
        raise FileNotFoundError(f"run_options.json not found in {run_dir}")

    run_opts = load_json(run_options_path)
    run_opts["input_path"] = args.input_path

    train_script_path = args.train_script_path
    if train_script_path is None:
        candidate = Path(__file__).with_name("train_last_n_pooling_original_memsafe_v2.py")
        if candidate.exists():
            train_script_path = candidate
        else:
            raise FileNotFoundError("Provide --train-script-path pointing to train_last_n_pooling_original_memsafe_v2.py")

    logger.info("Using train script: %s", train_script_path)
    logger.info("Using run dir: %s", run_dir)
    logger.info("Using input path: %s", args.input_path)

    train_mod = load_train_module(train_script_path)

    device = torch.device("cpu" if args.cpu or (not torch.cuda.is_available()) else "cuda")
    batch_size = pick_batch_size(args, run_opts, device)
    logger.info("Device: %s | batch_size=%s", device, batch_size)

    maybe_copy(run_dir / "run_options.json", args.output_dir / "run_options.json")
    maybe_copy(run_dir / "results.json", args.output_dir / "results.json")

    manifest: Dict[str, object] = {
        "nn_run_dir": str(run_dir),
        "train_script_path": str(train_script_path),
        "input_path": args.input_path,
        "device": str(device),
        "batch_size": int(batch_size),
        "files": {},
    }

    oof_path = run_dir / "oof_predictions.parquet"
    if oof_path.exists():
        oof_df = normalize_pred_df(pd.read_parquet(oof_path))
        out_path = args.output_dir / "nn_train_oof.parquet"
        oof_df.to_parquet(out_path, index=False)
        manifest["files"]["nn_train_oof"] = str(out_path)
        logger.info("Saved normalized OOF -> %s shape=%s", out_path, oof_df.shape)
    else:
        logger.warning("OOF parquet not found: %s", oof_path)

    if not args.skip_final_model:
        final_ckpt = run_dir / "models" / "final_model.pt"
        if final_ckpt.exists():
            logger.info("Running final-model inference from %s", final_ckpt)
            final_store, final_segments = build_store_for_final_model(train_mod, run_opts, logger)
            payload, model, _ = load_checkpoint(final_ckpt, train_mod, device)
            final_encoded_store = build_encoded_store_from_checkpoint(train_mod, final_store, payload, logger, tag="NN final-model inference")

            split_specs = [
                ("nn_train_final_model.parquet", final_encoded_store.dataset_id == TRAIN_DATASET_ID),
                ("nn_pretest_final_model.parquet", final_encoded_store.dataset_id == PRETEST_DATASET_ID),
                ("nn_test_final_model.parquet", final_encoded_store.dataset_id == TEST_DATASET_ID),
            ]
            for filename, mask in split_specs:
                pred_df = run_prediction_for_mask(
                    train_mod=train_mod,
                    model=model,
                    encoded_store=final_encoded_store,
                    segments=final_segments,
                    pred_mask=mask,
                    future_visible_mask=mask,
                    batch_size=batch_size,
                    device=device,
                )
                out_path = args.output_dir / filename
                pred_df.to_parquet(out_path, index=False)
                manifest["files"][filename.replace('.parquet', '')] = str(out_path)
                logger.info("Saved %s -> %s shape=%s", filename, out_path, pred_df.shape)

            del model, final_encoded_store, final_store, final_segments
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
        else:
            logger.warning("Final-model checkpoint not found: %s", final_ckpt)

    if not args.skip_cv_ensemble:
        fold_ckpts = sorted((run_dir / "models").glob("fold_*.pt"))
        if fold_ckpts:
            logger.info("Running CV-ensemble inference over %s fold checkpoints", len(fold_ckpts))
            infer_store, infer_segments = build_infer_store_for_folds(train_mod, run_opts, logger)
            pre_frames: List[pd.DataFrame] = []
            test_frames: List[pd.DataFrame] = []
            for ckpt in fold_ckpts:
                payload, model, _ = load_checkpoint(ckpt, train_mod, device)
                infer_encoded_store = build_encoded_store_from_checkpoint(train_mod, infer_store, payload, logger, tag=f"{ckpt.stem} inference")

                pre_mask = infer_encoded_store.dataset_id == PRETEST_DATASET_ID
                test_mask = infer_encoded_store.dataset_id == TEST_DATASET_ID
                pre_frames.append(
                    run_prediction_for_mask(
                        train_mod=train_mod,
                        model=model,
                        encoded_store=infer_encoded_store,
                        segments=infer_segments,
                        pred_mask=pre_mask,
                        future_visible_mask=pre_mask,
                        batch_size=batch_size,
                        device=device,
                    )
                )
                test_frames.append(
                    run_prediction_for_mask(
                        train_mod=train_mod,
                        model=model,
                        encoded_store=infer_encoded_store,
                        segments=infer_segments,
                        pred_mask=test_mask,
                        future_visible_mask=test_mask,
                        batch_size=batch_size,
                        device=device,
                    )
                )

                del model, infer_encoded_store
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            pre_ens = average_prediction_frames(pre_frames)
            test_ens = average_prediction_frames(test_frames)

            pre_path = args.output_dir / "nn_pretest_cv_ensemble.parquet"
            test_path = args.output_dir / "nn_test_cv_ensemble.parquet"
            pre_ens.to_parquet(pre_path, index=False)
            test_ens.to_parquet(test_path, index=False)
            manifest["files"]["nn_pretest_cv_ensemble"] = str(pre_path)
            manifest["files"]["nn_test_cv_ensemble"] = str(test_path)
            logger.info("Saved CV-ensemble pretest -> %s shape=%s", pre_path, pre_ens.shape)
            logger.info("Saved CV-ensemble test -> %s shape=%s", test_path, test_ens.shape)

            del infer_store, infer_segments
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
        else:
            logger.warning("No fold checkpoints found in %s", run_dir / 'models')

    save_json(args.output_dir / "manifest.json", manifest)
    logger.info("Done. Manifest -> %s", args.output_dir / "manifest.json")


if __name__ == "__main__":
    main()
