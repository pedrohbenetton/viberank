"""Phase 0 verification suite: environment, contracts, zero-leakage, tiny fixtures."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.contracts import (
    CATALOG_REQUIRED_COLUMNS,
    INTERACTIONS_REQUIRED_COLUMNS,
    PTBR_QUERIES_REQUIRED_COLUMNS,
    RERANKER_FEATURE_NAMES,
    UMAP_2D_REQUIRED_COLUMNS,
    CandidateBatch,
    FeatureExtractorProtocol,
    UserContext,
    compute_user_vector,
    load_config,
    project_user_to_umap_2d,
    validate_catalog_df,
    validate_embeddings_alignment,
    validate_interactions_df,
    validate_no_metadata_leakage,
    validate_no_temporal_leakage,
    validate_ptbr_queries_df,
)
from src.data.generate_tiny import generate_tiny_artifacts
from src.reranker.features import SharedFeatureExtractor, build_feature_spec


class _MockCollabProvider:
    """Mock ALS + EASE^R score provider returning NaN for cold users/items."""

    def __init__(self, cold_items: set[int], warm_users: set[int]) -> None:
        self.cold_items = cold_items
        self.warm_users = warm_users

    def score_als(self, user_idx: int | None, item_idxs: np.ndarray) -> np.ndarray:
        if user_idx is None or user_idx not in self.warm_users:
            return np.full(len(item_idxs), np.nan, dtype=np.float32)
        out = np.empty(len(item_idxs), dtype=np.float32)
        for pos, item_idx in enumerate(item_idxs):
            out[pos] = np.nan if int(item_idx) in self.cold_items else 0.42
        return out

    def score_ease(self, history_item_idxs: tuple[int, ...], item_idxs: np.ndarray) -> np.ndarray:
        if len(history_item_idxs) == 0:
            return np.full(len(item_idxs), np.nan, dtype=np.float32)
        out = np.empty(len(item_idxs), dtype=np.float32)
        for pos, item_idx in enumerate(item_idxs):
            out[pos] = np.nan if int(item_idx) in self.cold_items else 0.31
        return out


def test_python_312_and_wheels_import() -> None:
    assert sys.version_info[:2] == (3, 12)
    import gradio  # noqa: F401
    import implicit  # noqa: F401
    import lightgbm  # noqa: F401
    import plotly  # noqa: F401
    import rank_bm25  # noqa: F401
    import umap  # noqa: F401


def test_configs_validate_cleanly() -> None:
    tiny_cfg = load_config("configs/tiny.yaml")
    full_cfg = load_config("configs/full.yaml")

    assert tiny_cfg.profile == "tiny"
    assert tiny_cfg.data.target_num_items == 500
    assert tiny_cfg.stage1.pair_mode == "item_transition"
    assert tiny_cfg.ptbr_queries.mode == "dictionary_template"

    assert full_cfg.profile == "full"
    assert full_cfg.data.target_num_items == 25000
    assert full_cfg.stage1.pair_mode == "item_transition"
    assert full_cfg.ptbr_queries.mode == "dictionary_template"


def test_tiny_generation_zero_leakage_and_stub_artifacts(tmp_path: Path) -> None:
    cfg = load_config("configs/tiny.yaml")
    paths = generate_tiny_artifacts(
        cfg,
        with_stub_artifacts=True,
        artifacts_dir_override=tmp_path,
    )

    catalog_df = pd.read_parquet(paths.catalog_path)
    interactions_df = pd.read_parquet(paths.interactions_path)
    ptbr_df = pd.read_parquet(paths.ptbr_queries_path)

    assert tuple(catalog_df.columns) == CATALOG_REQUIRED_COLUMNS
    assert tuple(interactions_df.columns) == INTERACTIONS_REQUIRED_COLUMNS
    assert tuple(ptbr_df.columns) == PTBR_QUERIES_REQUIRED_COLUMNS

    validate_catalog_df(catalog_df)
    validate_interactions_df(interactions_df, num_items=len(catalog_df))
    validate_no_temporal_leakage(interactions_df)
    validate_no_metadata_leakage(catalog_df, interactions_df)
    validate_ptbr_queries_df(ptbr_df, num_items=len(catalog_df), enforce_item_disjoint=True)

    # Cold-start items must exist, have 0 train_s1 counts, NaN avg_rating_s1, and appear in test
    cold_df = catalog_df.loc[catalog_df["is_cold_test"]]
    assert len(cold_df) >= 20
    assert (cold_df["rating_count_s1"] == 0).all()
    assert cold_df["avg_rating_s1"].isna().all()
    test_items = set(interactions_df.loc[interactions_df["split"] == "test", "item_idx"].tolist())
    assert len(set(cold_df["item_idx"].tolist()) & test_items) >= 20

    # Long-tail slice should be populated strictly among warm train_s1 items
    assert int(catalog_df["is_long_tail"].sum()) > 0
    assert not (catalog_df["is_long_tail"] & catalog_df["is_cold_test"]).any()

    # Negative test: temporal leakage must be caught
    leaked_inter = interactions_df.copy()
    test_mask = leaked_inter["split"] == "test"
    first_test_idx = leaked_inter.index[test_mask][0]
    leaked_inter.loc[first_test_idx, "timestamp"] = 1
    with pytest.raises(ValueError, match="Temporal leakage"):
        validate_no_temporal_leakage(leaked_inter)

    # Negative test: metadata leakage (e.g., future count on cold item) must be caught
    leaked_cat = catalog_df.copy()
    first_cold_idx = leaked_cat.index[leaked_cat["is_cold_test"]][0]
    leaked_cat.loc[first_cold_idx, "rating_count_s1"] = 3
    with pytest.raises(ValueError, match="Metadata leakage"):
        validate_no_metadata_leakage(leaked_cat, interactions_df)

    # Verify thumbnails decode to 224x224 RGB images
    for raw_bytes in catalog_df["image_bytes"].head(10):
        with Image.open(io.BytesIO(raw_bytes)) as img:
            assert img.mode == "RGB"
            assert img.size == (224, 224)

    # Verify stub embeddings, FAISS IndexFlatIP, and UMAP 2D alignment
    item_img = np.load(paths.item_img_emb_path("tiny_stub"))
    item_txt = np.load(paths.item_txt_emb_path("tiny_stub"))
    item_fused = np.load(paths.item_fused_emb_path("tiny_stub"))
    validate_embeddings_alignment(item_img, item_txt, item_fused, num_items=len(catalog_df))

    index = faiss.read_index(str(paths.faiss_index_path("tiny_stub")))
    assert index.ntotal == len(catalog_df)
    scores, idxs = index.search(item_fused[:5], 10)
    assert np.array_equal(idxs[:, 0], np.arange(5))
    assert np.allclose(scores[:, 0], 1.0, atol=1e-4)

    umap_df = pd.read_parquet(paths.umap_2d_path("tiny_stub"))
    assert tuple(umap_df.columns) == UMAP_2D_REQUIRED_COLUMNS
    assert len(umap_df) == len(catalog_df)
    assert np.isfinite(umap_df[["x", "y"]].to_numpy()).all()

    # Verify SharedFeatureExtractor for both warm and pure cold-start requests
    cold_set = set(cold_df["item_idx"].astype(int).tolist())
    warm_items = catalog_df.loc[~catalog_df["is_cold_test"], "item_idx"].astype(int).tolist()
    provider = _MockCollabProvider(cold_items=cold_set, warm_users={0})
    extractor = SharedFeatureExtractor(
        catalog_df=catalog_df,
        item_img_emb=item_img,
        item_txt_emb=item_txt,
        item_fused_emb=item_fused,
        bayes_prior_m=cfg.data.bayes_prior_m,
        collab_provider=provider,
    )
    assert isinstance(extractor, FeatureExtractorProtocol)
    assert extractor.feature_names == RERANKER_FEATURE_NAMES

    spec = build_feature_spec(extractor)
    assert tuple(spec["feature_names"]) == RERANKER_FEATURE_NAMES
    assert np.isfinite(spec["global_mean_rating_s1"])

    # Warm request with 1 cold candidate + warm candidates
    hist = tuple(warm_items[:3])
    u_vec_warm = compute_user_vector(
        item_fused,
        hist,
        query_embedding=item_txt[warm_items[3]],
        decay=cfg.stage1.inference_history_decay,
        query_beta=cfg.stage1.inference_query_beta,
    )
    assert np.isclose(np.linalg.norm(u_vec_warm), 1.0, atol=1e-4)

    cold_sample = next(iter(cold_set))
    cand_idxs = np.array([warm_items[4], cold_sample, warm_items[5]], dtype=np.int64)
    cand_scores = (item_fused[cand_idxs] @ u_vec_warm).astype(np.float32)
    warm_feats = extractor.extract(
        UserContext(user_idx=0, history_item_idxs=hist, u_vec=u_vec_warm),
        CandidateBatch(item_idxs=cand_idxs, stage1_scores=cand_scores),
    )
    assert tuple(warm_feats.columns) == RERANKER_FEATURE_NAMES
    assert all(dtype == np.float32 for dtype in warm_feats.dtypes)
    assert np.isfinite(warm_feats.loc[0, "als_score"])
    assert np.isnan(warm_feats.loc[1, "als_score"])
    assert np.isnan(warm_feats.loc[1, "avg_rating_s1"])
    assert np.isfinite(warm_feats.loc[1, "bayes_rating_s1"])
    assert warm_feats.loc[0, "history_len"] == 3.0

    # Pure cold-start user (empty history)
    u_vec_cold = compute_user_vector(item_fused, (), query_embedding=item_txt[cold_sample])
    cold_feats = extractor.extract(
        UserContext(user_idx=None, history_item_idxs=(), u_vec=u_vec_cold),
        CandidateBatch(item_idxs=cand_idxs, stage1_scores=cand_scores),
    )
    assert cold_feats["sim_last_click"].isna().all()
    assert cold_feats["cat_l2_match_rate"].isna().all()
    assert cold_feats["als_score"].isna().all()
    assert cold_feats["ease_score"].isna().all()
    assert (cold_feats["history_len"] == 0.0).all()

    # 2D user projection sanity check
    xy = project_user_to_umap_2d(
        top_item_idxs=idxs[0],
        top_scores=scores[0],
        umap_coords=umap_df[["x", "y"]].to_numpy(dtype=np.float32),
    )
    assert len(xy) == 2 and all(np.isfinite(xy))
