"""Shared Stage 2 feature extractor used identically in training and serving."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.contracts import (
    RERANKER_FEATURE_NAMES,
    CandidateBatch,
    CollaborativeScoreProvider,
    UserContext,
    validate_catalog_df,
    validate_embeddings_alignment,
)


class SharedFeatureExtractor:
    """Extracts the canonical 18-feature matrix for Stage 2 LambdaMART reranking.

    Missing or cold-start signals are intentionally emitted as ``np.nan`` so
    LightGBM learns native missing-value splits without artificial zero imputation.
    """

    def __init__(
        self,
        catalog_df: pd.DataFrame,
        item_img_emb: np.ndarray,
        item_txt_emb: np.ndarray,
        item_fused_emb: np.ndarray,
        bayes_prior_m: float = 5.0,
        global_mean_rating_s1: float | None = None,
        collab_provider: CollaborativeScoreProvider | None = None,
    ) -> None:
        validate_catalog_df(catalog_df)
        num_items = len(catalog_df)
        emb_dim = int(item_fused_emb.shape[1])
        validate_embeddings_alignment(
            item_img_emb,
            item_txt_emb,
            item_fused_emb,
            num_items=num_items,
            embedding_dim=emb_dim,
        )

        self.num_items = num_items
        self.embedding_dim = emb_dim
        self.bayes_prior_m = float(bayes_prior_m)
        self.collab_provider = collab_provider

        self.item_img_emb = item_img_emb
        self.item_txt_emb = item_txt_emb
        self.item_fused_emb = item_fused_emb

        # Pre-encode categorical and numeric catalog columns as dense NumPy arrays for <2ms extract.
        self._cat_l2_codes = pd.Categorical(
            catalog_df["category_l2"].fillna("__MISSING__").astype(str)
        ).codes.astype(np.int32)
        self._cat_l3_codes = pd.Categorical(
            catalog_df["category_l3"].fillna("__MISSING__").astype(str)
        ).codes.astype(np.int32)
        self._brand_codes = pd.Categorical(
            catalog_df["brand"].fillna("__MISSING__").astype(str)
        ).codes.astype(np.int32)

        self._prices = catalog_df["price"].to_numpy(dtype=np.float32)
        self._price_log = np.log1p(np.maximum(self._prices, 0.0)).astype(np.float32)

        counts = catalog_df["rating_count_s1"].to_numpy(dtype=np.float32)
        avgs = catalog_df["avg_rating_s1"].to_numpy(dtype=np.float32)
        self._rating_count_s1_log = np.log1p(np.maximum(counts, 0.0)).astype(np.float32)
        self._avg_rating_s1 = avgs

        if global_mean_rating_s1 is None:
            warm_mask = (counts > 0) & np.isfinite(avgs)
            if np.any(warm_mask):
                total_w = float(np.sum(counts[warm_mask]))
                global_mean = float(np.sum(counts[warm_mask] * avgs[warm_mask]) / total_w)
            else:
                global_mean = 4.0
        else:
            global_mean = float(global_mean_rating_s1)
        self.global_mean_rating_s1 = global_mean

        safe_avgs = np.where(np.isfinite(avgs), avgs, global_mean).astype(np.float32)
        denom = counts + self.bayes_prior_m
        self._bayes_rating_s1 = np.where(
            denom > 0,
            (counts * safe_avgs + self.bayes_prior_m * global_mean) / np.maximum(denom, 1e-6),
            global_mean,
        ).astype(np.float32)

    @property
    def feature_names(self) -> tuple[str, ...]:
        return RERANKER_FEATURE_NAMES

    def extract(self, user_ctx: UserContext, candidates: CandidateBatch) -> pd.DataFrame:
        """Build a (K, 18) float32 DataFrame aligned to ``RERANKER_FEATURE_NAMES``."""
        cand_idxs = np.asarray(candidates.item_idxs, dtype=np.int64)
        stage1_scores = np.asarray(candidates.stage1_scores, dtype=np.float32)
        n_cand = len(cand_idxs)
        if len(stage1_scores) != n_cand:
            raise ValueError(
                f"Candidate length mismatch: item_idxs={n_cand}, stage1_scores={len(stage1_scores)}"
            )
        if n_cand == 0:
            return pd.DataFrame(
                {name: np.empty(0, dtype=np.float32) for name in RERANKER_FEATURE_NAMES}
            )

        u_vec = np.asarray(user_ctx.u_vec, dtype=np.float32)
        sim_img_uvec = (self.item_img_emb[cand_idxs] @ u_vec).astype(np.float32)
        sim_txt_uvec = (self.item_txt_emb[cand_idxs] @ u_vec).astype(np.float32)

        history = tuple(int(i) for i in user_ctx.history_item_idxs)
        history_len = len(history)
        nan_vec = np.full(n_cand, np.nan, dtype=np.float32)

        if history_len > 0:
            last_idx = history[-1]
            hist5 = np.asarray(history[-5:], dtype=np.int64)

            cand_fused = self.item_fused_emb[cand_idxs]
            cand_img = self.item_img_emb[cand_idxs]

            sim_last_click = (cand_fused @ self.item_fused_emb[last_idx]).astype(np.float32)
            sim_hist5 = cand_fused @ self.item_fused_emb[hist5].T
            sim_max_hist5 = np.max(sim_hist5, axis=1).astype(np.float32)
            sim_mean_hist5 = np.mean(sim_hist5, axis=1).astype(np.float32)
            sim_img_last_click = (cand_img @ self.item_img_emb[last_idx]).astype(np.float32)

            hist_arr = np.asarray(history, dtype=np.int64)
            hist_l2 = self._cat_l2_codes[hist_arr]
            cat_l2_match_rate = (
                self._cat_l2_codes[cand_idxs, None] == hist_l2[None, :]
            ).mean(axis=1, dtype=np.float32)

            cat_l3_match_last = (
                self._cat_l3_codes[cand_idxs] == self._cat_l3_codes[last_idx]
            ).astype(np.float32)

            hist_brands = self._brand_codes[hist_arr]
            brand_match_rate = (
                self._brand_codes[cand_idxs, None] == hist_brands[None, :]
            ).mean(axis=1, dtype=np.float32)

            mean_hist_price = float(np.mean(self._prices[hist_arr]))
            if mean_hist_price > 1e-3:
                price_rel_diff = (
                    (self._prices[cand_idxs] - mean_hist_price) / mean_hist_price
                ).astype(np.float32)
            else:
                price_rel_diff = nan_vec.copy()
        else:
            sim_last_click = nan_vec.copy()
            sim_max_hist5 = nan_vec.copy()
            sim_mean_hist5 = nan_vec.copy()
            sim_img_last_click = nan_vec.copy()
            cat_l2_match_rate = nan_vec.copy()
            cat_l3_match_last = nan_vec.copy()
            brand_match_rate = nan_vec.copy()
            price_rel_diff = nan_vec.copy()

        if self.collab_provider is not None:
            als_score = np.asarray(
                self.collab_provider.score_als(user_ctx.user_idx, cand_idxs),
                dtype=np.float32,
            )
            ease_score = np.asarray(
                self.collab_provider.score_ease(history, cand_idxs),
                dtype=np.float32,
            )
        else:
            als_score = nan_vec.copy()
            ease_score = nan_vec.copy()

        data: dict[str, np.ndarray] = {
            "stage1_score": stage1_scores,
            "sim_img_uvec": sim_img_uvec,
            "sim_txt_uvec": sim_txt_uvec,
            "sim_last_click": sim_last_click,
            "sim_max_hist5": sim_max_hist5,
            "sim_mean_hist5": sim_mean_hist5,
            "sim_img_last_click": sim_img_last_click,
            "cat_l2_match_rate": cat_l2_match_rate,
            "cat_l3_match_last": cat_l3_match_last,
            "brand_match_rate": brand_match_rate,
            "price_log": self._price_log[cand_idxs],
            "price_rel_diff": price_rel_diff,
            "rating_count_s1_log": self._rating_count_s1_log[cand_idxs],
            "avg_rating_s1": self._avg_rating_s1[cand_idxs],
            "bayes_rating_s1": self._bayes_rating_s1[cand_idxs],
            "als_score": als_score,
            "ease_score": ease_score,
            "history_len": np.full(n_cand, float(history_len), dtype=np.float32),
        }
        return pd.DataFrame(data, columns=list(RERANKER_FEATURE_NAMES))


def build_feature_spec(extractor: SharedFeatureExtractor) -> dict[str, Any]:
    """Serialize feature metadata required to instantiate an identical extractor at serving."""
    return {
        "feature_names": list(extractor.feature_names),
        "embedding_dim": extractor.embedding_dim,
        "bayes_prior_m": extractor.bayes_prior_m,
        "global_mean_rating_s1": extractor.global_mean_rating_s1,
    }
