"""Closed-form EASE^R baseline fitted strictly on ``train_s1`` interactions."""

from __future__ import annotations

import gc
from collections.abc import Sequence

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.linalg.lapack import dpotrf, dpotri, spotrf, spotri

from src.contracts import CollaborativeScoreProvider, validate_catalog_df, validate_interactions_df
from src.eval.metrics import top_k_from_scores


class EASEBaseline:
    """Closed-form EASE^R (``B = I - P / diag(P)`` with zero diagonal) on ``train_s1``."""

    name: str = "ease"

    def __init__(
        self,
        name: str = "ease",
        reg_lambda: float = 250.0,
        float32_threshold: int = 5000,
    ) -> None:
        if reg_lambda <= 0.0:
            raise ValueError(f"reg_lambda must be > 0, got {reg_lambda}")
        self.name = name
        self.reg_lambda = float(reg_lambda)
        self.float32_threshold = int(float32_threshold)
        self.num_items: int = 0
        self._warm_item_mask: np.ndarray = np.zeros(0, dtype=bool)
        self._item_to_warm_pos: np.ndarray = np.zeros(0, dtype=np.int64)
        self._B: np.ndarray | None = None

    def fit(
        self,
        catalog_df: pd.DataFrame,
        interactions_df: pd.DataFrame,
    ) -> EASEBaseline:
        """Compute closed-form EASE^R item-item matrix strictly from ``train_s1``."""
        validate_catalog_df(catalog_df)
        num_items = len(catalog_df)
        validate_interactions_df(interactions_df, num_items=num_items)

        s1 = interactions_df.loc[interactions_df["split"] == "train_s1"]
        self.num_items = num_items
        self._warm_item_mask = np.zeros(num_items, dtype=bool)
        self._item_to_warm_pos = np.full(num_items, -1, dtype=np.int64)

        if len(s1) == 0:
            self._B = np.zeros((0, 0), dtype=np.float32)
            return self

        unique_users = np.sort(s1["user_idx"].unique().astype(np.int64))
        user_to_row = {int(u): pos for pos, u in enumerate(unique_users)}

        warm_items = np.sort(s1["item_idx"].unique().astype(np.int64))
        n_warm = len(warm_items)
        self._warm_item_mask[warm_items] = True
        self._item_to_warm_pos[warm_items] = np.arange(n_warm, dtype=np.int64)

        rows = s1["user_idx"].map(user_to_row).to_numpy(dtype=np.int64)
        cols = self._item_to_warm_pos[s1["item_idx"].to_numpy(dtype=np.int64)]
        vals = np.ones(len(s1), dtype=np.float32)

        x_csr = sp.csr_matrix((vals, (rows, cols)), shape=(len(unique_users), n_warm))
        g_coo = (x_csr.T @ x_csr).tocoo()
        del x_csr, rows, cols, vals

        dtype = np.float64 if n_warm <= self.float32_threshold else np.float32
        buf = np.zeros((n_warm, n_warm), dtype=dtype, order="F")
        buf[g_coo.row, g_coo.col] = g_coo.data.astype(dtype, copy=False)
        del g_coo
        buf[np.diag_indices(n_warm)] += dtype(self.reg_lambda)

        # In-place Cholesky factorization & symmetric inverse: holds only 1 dense matrix in RAM.
        potrf, potri = (dpotrf, dpotri) if dtype == np.float64 else (spotrf, spotri)
        chol, info = potrf(buf, lower=1, overwrite_a=1)
        if info != 0:
            raise RuntimeError(f"LAPACK potrf failed with info={info}")
        inv, info = potri(chol, lower=1, overwrite_c=1)
        if info != 0:
            raise RuntimeError(f"LAPACK potri failed with info={info}")
        del chol, buf

        # Blocked in-place symmetrization (lower triangle -> upper triangle, <= 8 MB temp)
        block = 1024
        for r0 in range(0, n_warm, block):
            r1 = min(r0 + block, n_warm)
            sub = inv[r0:r1, r0:r1]
            iu = np.triu_indices(r1 - r0, k=1)
            sub[iu] = sub[(iu[1], iu[0])]
            for c0 in range(r1, n_warm, block):
                c1 = min(c0 + block, n_warm)
                inv[r0:r1, c0:c1] = inv[c0:c1, r0:r1].T

        diag_prec = np.diag(inv).copy()
        # Divide rows in-place by -diag(P) and zero diagonal -> inv holds B^T in Fortran order,
        # so its zero-copy transpose view `inv.T` holds B in C-contiguous order.
        inv /= (-diag_prec)[:, None]
        np.fill_diagonal(inv, 0.0)
        b_mat = inv.T

        if dtype == np.float64:
            self._B = np.ascontiguousarray(b_mat, dtype=np.float32)
            del inv, b_mat
        else:
            self._B = b_mat
        gc.collect()
        return self

    def score_ease(
        self,
        history_item_idxs: Sequence[int],
        item_idxs: np.ndarray,
    ) -> np.ndarray:
        """Score ``item_idxs`` given ``history_item_idxs``, returning ``np.nan`` when cold/empty."""
        if self._B is None:
            raise RuntimeError("EASEBaseline must be fitted before calling score_ease.")

        cand = np.asarray(item_idxs, dtype=np.int64)
        out = np.full(len(cand), np.nan, dtype=np.float32)
        if len(cand) == 0 or len(history_item_idxs) == 0 or self._B.shape[0] == 0:
            return out

        warm_hist_pos: list[int] = []
        seen_pos: set[int] = set()
        for raw_idx in history_item_idxs:
            idx = int(raw_idx)
            if 0 <= idx < self.num_items:
                pos = int(self._item_to_warm_pos[idx])
                if pos >= 0 and pos not in seen_pos:
                    seen_pos.add(pos)
                    warm_hist_pos.append(pos)
        if not warm_hist_pos:
            return out

        in_bounds = (cand >= 0) & (cand < self.num_items)
        cand_pos = np.full(len(cand), -1, dtype=np.int64)
        if np.any(in_bounds):
            cand_pos[in_bounds] = self._item_to_warm_pos[cand[in_bounds]]
        valid_mask = cand_pos >= 0

        if not np.any(valid_mask):
            return out

        user_scores = self._B[warm_hist_pos].sum(axis=0, dtype=np.float32)
        out[valid_mask] = user_scores[cand_pos[valid_mask]]
        return out

    def score_all(
        self,
        user_idx: int | None = None,
        history_item_idxs: Sequence[int] = (),
        query_text: str | None = None,
    ) -> np.ndarray:
        """Score every catalog item from ``history_item_idxs`` (cold items receive ``np.nan``)."""
        del user_idx, query_text
        all_items = np.arange(self.num_items, dtype=np.int64)
        return self.score_ease(history_item_idxs=history_item_idxs, item_idxs=all_items)

    def recommend(
        self,
        user_idx: int | None,
        history_item_idxs: Sequence[int],
        top_k: int = 50,
        query_text: str | None = None,
        exclude_items: set[int] | frozenset[int] | Sequence[int] | None = None,
    ) -> np.ndarray:
        """Return top-K EASE^R recommendations from ``history_item_idxs``."""
        scores = self.score_all(
            user_idx=user_idx,
            history_item_idxs=history_item_idxs,
            query_text=query_text,
        )
        return top_k_from_scores(scores, top_k=top_k, exclude_items=exclude_items)


class CombinedCollabScoreProvider:
    """Adapter combining ``ALSBaseline`` and ``EASEBaseline`` as ``CollaborativeScoreProvider``."""

    def __init__(
        self,
        als_model: object | None = None,
        ease_model: object | None = None,
    ) -> None:
        self.als_model = als_model
        self.ease_model = ease_model

    def score_als(self, user_idx: int | None, item_idxs: np.ndarray) -> np.ndarray:
        if self.als_model is None:
            return np.full(len(item_idxs), np.nan, dtype=np.float32)
        return self.als_model.score_als(user_idx, item_idxs)  # type: ignore[attr-defined]

    def score_ease(
        self, history_item_idxs: Sequence[int], item_idxs: np.ndarray
    ) -> np.ndarray:
        if self.ease_model is None:
            return np.full(len(item_idxs), np.nan, dtype=np.float32)
        return self.ease_model.score_ease(history_item_idxs, item_idxs)  # type: ignore[attr-defined]


assert isinstance(CombinedCollabScoreProvider(), CollaborativeScoreProvider)
