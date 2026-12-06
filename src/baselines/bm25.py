"""BM25Okapi lexical baseline over catalog title, brand, and categories."""

from __future__ import annotations

import re
from collections.abc import Sequence

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi

from src.contracts import validate_catalog_df
from src.eval.metrics import top_k_from_scores

_TOKEN_RE = re.compile(r"\w+", flags=re.UNICODE)


def tokenize_text(text: str) -> list[str]:
    """Lowercase alphanumeric/Unicode tokenization for BM25."""
    return _TOKEN_RE.findall(text.lower())


class BM25Baseline:
    """``rank_bm25.BM25Okapi`` lexical retriever for text queries and user history."""

    name: str = "bm25"

    def __init__(self, name: str = "bm25", k1: float = 1.5, b: float = 0.75) -> None:
        self.name = name
        self.k1 = float(k1)
        self.b = float(b)
        self.num_items: int = 0
        self._item_tokens: list[list[str]] = []
        self._bm25: BM25Okapi | None = None

    def fit(
        self,
        catalog_df: pd.DataFrame,
        interactions_df: pd.DataFrame | None = None,
    ) -> BM25Baseline:
        """Index catalog metadata (title + brand + category_l2 + category_l3)."""
        validate_catalog_df(catalog_df)
        del interactions_df  # BM25 does not use interactions; kept for uniform fit() API.

        docs: list[list[str]] = []
        for row in catalog_df.itertuples(index=False):
            doc_str = f"{row.title} {row.brand} {row.category_l2} {row.category_l3}"
            tokens = tokenize_text(doc_str)
            docs.append(tokens if tokens else ["__empty__"])

        self.num_items = len(catalog_df)
        self._item_tokens = docs
        self._bm25 = BM25Okapi(docs, k1=self.k1, b=self.b)
        return self

    def _build_query_tokens(
        self,
        history_item_idxs: Sequence[int],
        query_text: str | None = None,
    ) -> list[str]:
        tokens: list[str] = []
        if query_text:
            tokens.extend(tokenize_text(query_text))
        for item_idx in history_item_idxs:
            idx = int(item_idx)
            if 0 <= idx < self.num_items:
                tokens.extend(self._item_tokens[idx])
        return tokens

    def score_all(
        self,
        user_idx: int | None = None,
        history_item_idxs: Sequence[int] = (),
        query_text: str | None = None,
    ) -> np.ndarray:
        """Score all catalog items via BM25Okapi for a text query and/or history."""
        del user_idx
        if self._bm25 is None:
            raise RuntimeError("BM25Baseline must be fitted before scoring.")
        query_tokens = self._build_query_tokens(
            history_item_idxs=history_item_idxs,
            query_text=query_text,
        )
        if not query_tokens:
            return np.zeros(self.num_items, dtype=np.float32)
        scores = np.asarray(self._bm25.get_scores(query_tokens), dtype=np.float32)
        return scores

    def recommend(
        self,
        user_idx: int | None,
        history_item_idxs: Sequence[int],
        top_k: int = 50,
        query_text: str | None = None,
        exclude_items: set[int] | frozenset[int] | Sequence[int] | None = None,
    ) -> np.ndarray:
        """Return top-K BM25 items excluding already-seen items."""
        scores = self.score_all(
            user_idx=user_idx,
            history_item_idxs=history_item_idxs,
            query_text=query_text,
        )
        return top_k_from_scores(scores, top_k=top_k, exclude_items=exclude_items)
