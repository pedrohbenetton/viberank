"""Stage 2 LightGBM LambdaMART reranker training and exact TreeSHAP explanations.

Strictly enforces out-of-time separation:
- Training groups come from ``train_s2`` interactions using ``train_s1`` histories.
- Validation groups come from ``val`` interactions using ``train_s1 + train_s2`` histories.
- Features are extracted identically via ``SharedFeatureExtractor``.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import faiss
import lightgbm as lgb
import numpy as np
import pandas as pd

from src.contracts import (
    RERANKER_FEATURE_NAMES,
    CandidateBatch,
    CollaborativeScoreProvider,
    FeatureContribution,
    ProjectConfig,
    UserContext,
    compute_user_vector,
    load_config,
    validate_catalog_df,
    validate_embeddings_alignment,
    validate_interactions_df,
    validate_no_metadata_leakage,
    validate_no_temporal_leakage,
)
from src.reranker.features import SharedFeatureExtractor, build_feature_spec


def _build_ranking_dataset(
    interactions_df: pd.DataFrame,
    target_split: str,
    history_splits: Sequence[str],
    item_fused_emb: np.ndarray,
    faiss_index: faiss.Index,
    extractor: SharedFeatureExtractor,
    top_k_candidates: int = 100,
    decay: float = 0.75,
    ensure_positive_for_empty: bool = False,
) -> tuple[pd.DataFrame, np.ndarray, list[int]]:
    """Build LightGBM ranking features, binary relevance labels, and group sizes."""
    hist_df = interactions_df.loc[
        interactions_df["split"].isin(history_splits)
    ].sort_values(["user_idx", "timestamp", "item_idx"], kind="mergesort")
    tgt_df = interactions_df.loc[interactions_df["split"] == target_split]

    hist_map: dict[int, tuple[int, ...]] = {}
    for user_idx, group in hist_df.groupby("user_idx", sort=False):
        hist_map[int(user_idx)] = tuple(int(x) for x in group["item_idx"].tolist())

    feature_frames: list[pd.DataFrame] = []
    label_chunks: list[np.ndarray] = []
    group_sizes: list[int] = []

    fallback_batches: list[tuple[int, tuple[int, ...], set[int], np.ndarray, np.ndarray]] = []

    for user_idx, group in tgt_df.groupby("user_idx", sort=True):
        u_int = int(user_idx)
        hist = hist_map.get(u_int, ())
        if not hist:
            continue

        positives = {int(x) for x in group["item_idx"].tolist()}
        if not positives:
            continue

        u_vec = compute_user_vector(item_fused_emb, hist, decay=decay)
        seen = set(hist)
        search_k = min(faiss_index.ntotal, top_k_candidates + len(seen))
        raw_scores, raw_idxs = faiss_index.search(u_vec.reshape(1, -1), search_k)

        cand_idxs_list: list[int] = []
        cand_scores_list: list[float] = []
        for idx_val, score_val in zip(raw_idxs[0], raw_scores[0]):
            c_int = int(idx_val)
            if c_int < 0 or c_int in seen:
                continue
            cand_idxs_list.append(c_int)
            cand_scores_list.append(float(score_val))
            if len(cand_idxs_list) >= top_k_candidates:
                break

        if not cand_idxs_list:
            continue

        cand_idxs = np.asarray(cand_idxs_list, dtype=np.int64)
        cand_scores = np.asarray(cand_scores_list, dtype=np.float32)
        labels = np.array([1 if int(c) in positives else 0 for c in cand_idxs], dtype=np.int32)

        if int(labels.sum()) == 0:
            if ensure_positive_for_empty:
                fallback_batches.append((u_int, hist, positives, cand_idxs, cand_scores))
            continue

        feats = extractor.extract(
            UserContext(user_idx=u_int, history_item_idxs=hist, u_vec=u_vec),
            CandidateBatch(item_idxs=cand_idxs, stage1_scores=cand_scores),
        )
        feature_frames.append(feats)
        label_chunks.append(labels)
        group_sizes.append(len(cand_idxs))

    # Only if zero Stage 1 candidate groups contained any positive hit (e.g. tiny synthetic test),
    # inject positive items into training groups so LambdaMART can still fit cleanly.
    if not feature_frames and ensure_positive_for_empty and fallback_batches:
        for u_int, hist, positives, cand_idxs, cand_scores in fallback_batches:
            u_vec = compute_user_vector(item_fused_emb, hist, decay=decay)
            pos_list = sorted(positives)
            keep_n = max(1, top_k_candidates - len(pos_list))
            merged_idxs = np.concatenate([np.asarray(pos_list, dtype=np.int64), cand_idxs[:keep_n]])
            merged_scores = (item_fused_emb[merged_idxs] @ u_vec).astype(np.float32)
            labels = np.array(
                [1 if int(c) in positives else 0 for c in merged_idxs], dtype=np.int32
            )
            feats = extractor.extract(
                UserContext(user_idx=u_int, history_item_idxs=hist, u_vec=u_vec),
                CandidateBatch(item_idxs=merged_idxs, stage1_scores=merged_scores),
            )
            feature_frames.append(feats)
            label_chunks.append(labels)
            group_sizes.append(len(merged_idxs))

    if not feature_frames:
        empty_df = pd.DataFrame({c: np.empty(0, dtype=np.float32) for c in RERANKER_FEATURE_NAMES})
        return empty_df, np.empty(0, dtype=np.int32), []

    X = pd.concat(feature_frames, axis=0, ignore_index=True)
    y = np.concatenate(label_chunks, axis=0)
    return X, y, group_sizes


def predict_with_treeshap(
    booster: lgb.Booster,
    features_df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """Run LightGBM scoring and exact TreeSHAP attribution (``pred_contrib=True``).

    Returns ``(scores, shap_matrix)`` where ``shap_matrix`` has shape ``(K, num_features + 1)``
    with the last column holding the model bias term.
    """
    if len(features_df) == 0:
        n_cols = len(RERANKER_FEATURE_NAMES) + 1
        return np.empty(0, dtype=np.float32), np.empty((0, n_cols), dtype=np.float64)

    ordered = features_df[list(RERANKER_FEATURE_NAMES)].to_numpy(dtype=np.float32)
    scores = np.asarray(booster.predict(ordered), dtype=np.float32)
    shap_matrix = np.asarray(booster.predict(ordered, pred_contrib=True), dtype=np.float64)
    return scores, shap_matrix


def explain_candidates_treeshap(
    booster: lgb.Booster,
    features_df: pd.DataFrame,
    top_n: int = 3,
) -> tuple[np.ndarray, np.ndarray, list[list[FeatureContribution]]]:
    """Return scores, ``(K, 19)`` TreeSHAP matrix, and top-N ``FeatureContribution`` drivers."""
    scores, shap_matrix = predict_with_treeshap(booster, features_df)
    n_feats = len(RERANKER_FEATURE_NAMES)
    explanations: list[list[FeatureContribution]] = []

    for row_idx in range(len(features_df)):
        row_shap = shap_matrix[row_idx, :n_feats]
        top_indices = np.argsort(-np.abs(row_shap))[:top_n]
        drivers: list[FeatureContribution] = []
        for feat_idx in top_indices:
            feat_name = RERANKER_FEATURE_NAMES[int(feat_idx)]
            raw_val = float(features_df.iloc[row_idx, int(feat_idx)])
            clean_val = raw_val if np.isfinite(raw_val) else None
            drivers.append(
                FeatureContribution(
                    feature_name=feat_name,
                    value=clean_val,
                    shap_value=float(row_shap[int(feat_idx)]),
                )
            )
        explanations.append(drivers)

    return scores, shap_matrix, explanations


def train_reranker(
    cfg: ProjectConfig,
    catalog_df: pd.DataFrame,
    interactions_df: pd.DataFrame,
    item_img_emb: np.ndarray,
    item_txt_emb: np.ndarray,
    item_fused_emb: np.ndarray,
    faiss_index: faiss.Index,
    output_dir: Path | None = None,
    collab_provider: CollaborativeScoreProvider | None = None,
) -> dict[str, Any]:
    """Train out-of-time Stage 2 LightGBM LambdaMART reranker and persist model + spec."""
    validate_catalog_df(catalog_df)
    num_items = len(catalog_df)
    validate_interactions_df(interactions_df, num_items=num_items)
    validate_no_temporal_leakage(interactions_df)
    validate_no_metadata_leakage(catalog_df, interactions_df)
    validate_embeddings_alignment(
        item_img=item_img_emb,
        item_txt=item_txt_emb,
        item_fused=item_fused_emb,
        num_items=num_items,
        embedding_dim=cfg.stage1.embedding_dim,
    )

    extractor = SharedFeatureExtractor(
        catalog_df=catalog_df,
        item_img_emb=item_img_emb,
        item_txt_emb=item_txt_emb,
        item_fused_emb=item_fused_emb,
        bayes_prior_m=cfg.data.bayes_prior_m,
        collab_provider=collab_provider,
    )

    print("[train_lgbm] Building out-of-time train_s2 ranking groups...", flush=True)
    X_train, y_train, train_groups = _build_ranking_dataset(
        interactions_df=interactions_df,
        target_split="train_s2",
        history_splits=("train_s1",),
        item_fused_emb=item_fused_emb,
        faiss_index=faiss_index,
        extractor=extractor,
        top_k_candidates=cfg.stage2.top_k_candidates,
        decay=cfg.stage1.inference_history_decay,
        ensure_positive_for_empty=True,
    )
    if not train_groups:
        raise ValueError("No valid training groups constructed from train_s2")

    X_val, y_val, val_groups = _build_ranking_dataset(
        interactions_df=interactions_df,
        target_split="val",
        history_splits=("train_s1", "train_s2"),
        item_fused_emb=item_fused_emb,
        faiss_index=faiss_index,
        extractor=extractor,
        top_k_candidates=cfg.stage2.top_k_candidates,
        decay=cfg.stage1.inference_history_decay,
        ensure_positive_for_empty=False,
    )

    print(
        f"[train_lgbm] Fitting LambdaMART on {len(train_groups)} train groups "
        f"({len(X_train)} rows) & {len(val_groups)} val groups...",
        flush=True,
    )
    ranker = lgb.LGBMRanker(
        objective="lambdarank",
        metric="ndcg",
        num_leaves=cfg.stage2.num_leaves,
        learning_rate=cfg.stage2.learning_rate,
        n_estimators=cfg.stage2.n_estimators,
        subsample_for_bin=50000,
        colsample_bytree=0.9,
        subsample=0.9,
        random_state=cfg.seed,
        n_jobs=-1,
        verbose=-1,
    )

    fit_kwargs: dict[str, Any] = {
        "X": X_train[list(RERANKER_FEATURE_NAMES)],
        "y": y_train,
        "group": train_groups,
    }
    if val_groups:
        fit_kwargs["eval_set"] = [(X_val[list(RERANKER_FEATURE_NAMES)], y_val)]
        fit_kwargs["eval_group"] = [val_groups]
        fit_kwargs["eval_at"] = [10]
        fit_kwargs["callbacks"] = [lgb.early_stopping(stopping_rounds=25, verbose=False)]

    ranker.fit(**fit_kwargs)
    booster = ranker.booster_

    target_dir = output_dir or cfg.paths.reranker_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    model_path = target_dir / "lgbm_reranker.txt"
    spec_path = target_dir / "feature_spec.json"
    meta_path = target_dir / "train_meta.json"

    booster.save_model(str(model_path))
    feature_spec = build_feature_spec(extractor)
    with spec_path.open("w", encoding="utf-8") as fh:
        json.dump(feature_spec, fh, indent=2)

    meta = {
        "model_type": cfg.stage2.model_type,
        "num_train_groups": len(train_groups),
        "num_train_rows": int(len(X_train)),
        "num_val_groups": len(val_groups),
        "num_val_rows": int(len(X_val)),
        "best_iteration": int(getattr(ranker, "best_iteration_", 0) or booster.current_iteration()),
        "feature_names": list(RERANKER_FEATURE_NAMES),
    }
    with meta_path.open("w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)

    return {
        **meta,
        "model_path": str(model_path),
        "feature_spec_path": str(spec_path),
    }


def train_reranker_from_config(
    cfg: ProjectConfig,
    run_name: str = "tiny_stub",
    output_dir: Path | None = None,
    collab_provider: CollaborativeScoreProvider | None = None,
) -> dict[str, Any]:
    """Load artifacts from ``cfg.paths`` for ``run_name`` and train Stage 2 reranker."""
    paths = cfg.paths
    catalog_df = pd.read_parquet(paths.catalog_path)
    interactions_df = pd.read_parquet(paths.interactions_path)
    item_img = np.load(paths.item_img_emb_path(run_name))
    item_txt = np.load(paths.item_txt_emb_path(run_name))
    item_fused = np.load(paths.item_fused_emb_path(run_name))
    faiss_index = faiss.read_index(str(paths.faiss_index_path(run_name)))

    return train_reranker(
        cfg=cfg,
        catalog_df=catalog_df,
        interactions_df=interactions_df,
        item_img_emb=item_img,
        item_txt_emb=item_txt,
        item_fused_emb=item_fused,
        faiss_index=faiss_index,
        output_dir=output_dir,
        collab_provider=collab_provider,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train Stage 2 LightGBM LambdaMART reranker on train_s2 (validated on val)."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/tiny.yaml"))
    parser.add_argument("--run-name", type=str, default="tiny_stub")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    result = train_reranker_from_config(
        cfg=cfg,
        run_name=args.run_name,
        output_dir=args.output_dir,
    )
    print(
        f"Trained Stage 2 LambdaMART reranker: train_groups={result['num_train_groups']}, "
        f"val_groups={result['num_val_groups']}, best_iter={result['best_iteration']} -> "
        f"{result['model_path']}"
    )


if __name__ == "__main__":
    main()
