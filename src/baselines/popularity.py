"""Popularity baseline trained strictly on ``train_s1`` interactions."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from src.contracts import validate_catalog_df, validate_interactions_df
from src.eval.metrics import top_k_from_scores


class PopularityBaseline:
    """Global popularity baseline ranked by ``rating_count_s1`` then ``avg_rating_s1``."""

    name: str = "popularity"

    def __init__(self, name: str = "popularity") -> None:
        self.name = name
        self.num_items: int = 0
        self._scores: np.ndarray | None = None
        self._counts_s1: np.ndarray | None = None
        self._avg_ratings_s1: np.ndarray | None = None

    def fit(
        self,
        catalog_df: pd.DataFrame,
        interactions_df: pd.DataFrame,
    ) -> PopularityBaseline:
        """Fit popularity scores strictly on ``interactions_df[split == 'train_s1']``."""
        validate_catalog_df(catalog_df)
        num_items = len(catalog_df)
        validate_interactions_df(interactions_df, num_items=num_items)

        s1 = interactions_df.loc[interactions_df["split"] == "train_s1"]
        agg = s1.groupby("item_idx", sort=False).agg(
            count_s1=("rating", "size"),
            avg_s1=("rating", "mean"),
        )

        counts = np.zeros(num_items, dtype=np.int64)
        avgs = np.full(num_items, np.nan, dtype=np.float64)
        for item_idx, row in agg.iterrows():
            idx = int(item_idx)
            counts[idx] = int(row["count_s1"])
            avgs[idx] = float(row["avg_s1"])

        safe_avgs = np.where(counts > 0, avgs, -1.0)
        item_idxs = np.arange(num_items, dtype=np.int64)
        # Primary: count desc; secondary: avg_rating desc; tertiary: item_idx asc
        order = np.lexsort((item_idxs, -safe_avgs, -counts))

        # Assign strictly decreasing scores so float32 preserves exact tie-break ordering
        scores = np.empty(num_items, dtype=np.float32)
        scores[order] = np.arange(num_items, 0, -1, dtype=np.float32)

        self.num_items = num_items
        self._counts_s1 = counts
        self._avg_ratings_s1 = avgs
        self._scores = scores
        return self

    def score_all(
        self,
        user_idx: int | None = None,
        history_item_idxs: Sequence[int] = (),
        query_text: str | None = None,
    ) -> np.ndarray:
        """Return precomputed ``train_s1`` popularity scores for all catalog items."""
        if self._scores is None:
            raise RuntimeError("PopularityBaseline must be fitted before scoring.")
        return self._scores.copy()

    def recommend(
        self,
        user_idx: int | None,
        history_item_idxs: Sequence[int],
        top_k: int = 50,
        query_text: str | None = None,
        exclude_items: set[int] | frozenset[int] | Sequence[int] | None = None,
    ) -> np.ndarray:
        """Return top-K popular items excluding seen items."""
        scores = self.score_all(
            user_idx=user_idx,
            history_item_idxs=history_item_idxs,
            query_text=query_text,
        )
        return top_k_from_scores(scores, top_k=top_k, exclude_items=exclude_items)
