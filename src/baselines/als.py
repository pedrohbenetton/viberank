"""Implicit Alternating Least Squares (ALS) baseline trained strictly on ``train_s1``."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
import scipy.sparse as sp
from implicit.als import AlternatingLeastSquares
from threadpoolctl import threadpool_limits

from src.contracts import validate_catalog_df, validate_interactions_df
from src.eval.metrics import top_k_from_scores


class ALSBaseline:
    """Matrix-factorization ALS baseline exposing ``score_als`` with cold-entity NaNs."""

    name: str = "als"

    def __init__(
        self,
        name: str = "als",
        factors: int = 64,
        regularization: float = 0.05,
        iterations: int = 15,
        alpha: float = 15.0,
        random_state: int = 42,
    ) -> None:
        self.name = name
        self.factors = int(factors)
        self.regularization = float(regularization)
        self.iterations = int(iterations)
        self.alpha = float(alpha)
        self.random_state = int(random_state)

        self.num_items: int = 0
        self._user_to_row: dict[int, int] = {}
        self._warm_item_mask: np.ndarray = np.zeros(0, dtype=bool)
        self._user_factors: np.ndarray | None = None
        self._item_factors: np.ndarray | None = None

    def fit(
        self,
        catalog_df: pd.DataFrame,
        interactions_df: pd.DataFrame,
    ) -> ALSBaseline:
        """Fit ``implicit.als.AlternatingLeastSquares`` strictly on ``train_s1``."""
        validate_catalog_df(catalog_df)
        num_items = len(catalog_df)
        validate_interactions_df(interactions_df, num_items=num_items)

        s1 = interactions_df.loc[interactions_df["split"] == "train_s1"]
        self.num_items = num_items
        self._warm_item_mask = np.zeros(num_items, dtype=bool)

        if len(s1) == 0:
            self._user_to_row = {}
            self._user_factors = np.zeros((0, self.factors), dtype=np.float32)
            self._item_factors = np.zeros((num_items, self.factors), dtype=np.float32)
            return self

        unique_users = np.sort(s1["user_idx"].unique().astype(np.int64))
        self._user_to_row = {int(u): pos for pos, u in enumerate(unique_users)}

        rows = s1["user_idx"].map(self._user_to_row).to_numpy(dtype=np.int64)
        cols = s1["item_idx"].to_numpy(dtype=np.int64)
        ratings = s1["rating"].to_numpy(dtype=np.float32)
        confidence = (1.0 + self.alpha * np.maximum(ratings, 0.0)).astype(np.float32)

        self._warm_item_mask[cols] = True
        user_item_csr = sp.csr_matrix(
            (confidence, (rows, cols)),
            shape=(len(unique_users), num_items),
            dtype=np.float32,
        )

        with threadpool_limits(limits=1, user_api="blas"):
            model = AlternatingLeastSquares(
                factors=self.factors,
                regularization=self.regularization,
                iterations=self.iterations,
                random_state=self.random_state,
                use_gpu=False,
            )
            model.fit(user_item_csr, show_progress=False)

        self._user_factors = np.asarray(model.user_factors, dtype=np.float32)
        self._item_factors = np.asarray(model.item_factors, dtype=np.float32)
        return self

    def score_als(self, user_idx: int | None, item_idxs: np.ndarray) -> np.ndarray:
        """Score ``item_idxs`` for ``user_idx``, returning ``np.nan`` for cold users/items."""
        if self._user_factors is None or self._item_factors is None:
            raise RuntimeError("ALSBaseline must be fitted before calling score_als.")

        cand = np.asarray(item_idxs, dtype=np.int64)
        out = np.full(len(cand), np.nan, dtype=np.float32)
        if len(cand) == 0 or user_idx is None:
            return out

        row = self._user_to_row.get(int(user_idx))
        if row is None:
            return out

        in_bounds = (cand >= 0) & (cand < self.num_items)
        valid_mask = np.zeros(len(cand), dtype=bool)
        if np.any(in_bounds):
            valid_mask[in_bounds] = self._warm_item_mask[cand[in_bounds]]

        if not np.any(valid_mask):
            return out

        u_vec = self._user_factors[row]
        valid_items = cand[valid_mask]
        out[valid_mask] = (self._item_factors[valid_items] @ u_vec).astype(np.float32)
        return out

    def score_all(
        self,
        user_idx: int | None,
        history_item_idxs: Sequence[int] = (),
        query_text: str | None = None,
    ) -> np.ndarray:
        """Score every catalog item for ``user_idx`` (cold items/users receive ``np.nan``)."""
        del history_item_idxs, query_text
        all_items = np.arange(self.num_items, dtype=np.int64)
        return self.score_als(user_idx=user_idx, item_idxs=all_items)

    def recommend(
        self,
        user_idx: int | None,
        history_item_idxs: Sequence[int],
        top_k: int = 50,
        query_text: str | None = None,
        exclude_items: set[int] | frozenset[int] | Sequence[int] | None = None,
    ) -> np.ndarray:
        """Return top-K ALS recommendations for ``user_idx``."""
        scores = self.score_all(
            user_idx=user_idx,
            history_item_idxs=history_item_idxs,
            query_text=query_text,
        )
        return top_k_from_scores(scores, top_k=top_k, exclude_items=exclude_items)
