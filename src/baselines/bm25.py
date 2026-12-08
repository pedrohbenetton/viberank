"""BM25Okapi lexical baseline over catalog title, brand, and categories."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence

import numpy as np
import pandas as pd
import scipy.sparse as sp

from src.contracts import validate_catalog_df
from src.eval.metrics import top_k_from_scores

_TOKEN_RE = re.compile(r"\w+", flags=re.UNICODE)


def tokenize_text(text: str) -> list[str]:
    """Lowercase alphanumeric/Unicode tokenization for BM25."""
    return _TOKEN_RE.findall(text.lower())


class BM25Baseline:
    """Vectorized Okapi BM25 retriever (matching ``rank_bm25.BM25Okapi``) for queries & history."""

    name: str = "bm25"

    def __init__(
        self,
        name: str = "bm25",
        k1: float = 1.5,
        b: float = 0.75,
        epsilon: float = 0.25,
    ) -> None:
        self.name = name
        self.k1 = float(k1)
        self.b = float(b)
        self.epsilon = float(epsilon)
        self.num_items: int = 0
        self._vocab: dict[str, int] = {}
        self._item_term_counts: list[tuple[tuple[int, int], ...]] = []
        self._term_doc_csc: sp.csc_matrix | None = None

    def fit(
        self,
        catalog_df: pd.DataFrame,
        interactions_df: pd.DataFrame | None = None,
    ) -> BM25Baseline:
        """Index catalog metadata (title + brand + category_l2 + category_l3)."""
        validate_catalog_df(catalog_df)
        del interactions_df  # BM25 does not use interactions; kept for uniform fit() API.

        num_items = len(catalog_df)
        self.num_items = num_items
        if num_items == 0:
            self._vocab = {}
            self._item_term_counts = []
            self._term_doc_csc = sp.csc_matrix((0, 0), dtype=np.float32)
            return self

        vocab: dict[str, int] = {}
        doc_freq: list[int] = []
        doc_lens = np.empty(num_items, dtype=np.float64)
        item_term_counts: list[tuple[tuple[int, int], ...]] = []
        total_nnz = 0

        for doc_idx, row in enumerate(catalog_df.itertuples(index=False)):
            doc_str = f"{row.title} {row.brand} {row.category_l2} {row.category_l3}"
            tokens = tokenize_text(doc_str)
            if not tokens:
                tokens = ["__empty__"]
            doc_lens[doc_idx] = float(len(tokens))

            counts = Counter(tokens)
            encoded_pairs: list[tuple[int, int]] = []
            for tok, tf in counts.items():
                tid = vocab.get(tok)
                if tid is None:
                    tid = len(vocab)
                    vocab[tok] = tid
                    doc_freq.append(1)
                else:
                    doc_freq[tid] += 1
                encoded_pairs.append((tid, tf))
            item_term_counts.append(tuple(encoded_pairs))
            total_nnz += len(encoded_pairs)

        avgdl = float(doc_lens.mean()) if num_items > 0 else 1.0
        vocab_size = len(vocab)

        # Match rank_bm25.BM25Okapi._calc_idf (ATIRE floor on negative IDFs)
        idf = np.empty(vocab_size, dtype=np.float64)
        for tid, freq in enumerate(doc_freq):
            idf[tid] = math.log(num_items - freq + 0.5) - math.log(freq + 0.5)
        avg_idf = float(idf.mean()) if vocab_size > 0 else 0.0
        eps_floor = self.epsilon * avg_idf
        idf[idf < 0.0] = eps_floor

        rows = np.empty(total_nnz, dtype=np.int32)
        cols = np.empty(total_nnz, dtype=np.int32)
        vals = np.empty(total_nnz, dtype=np.float32)

        k1 = self.k1
        b = self.b
        pos = 0
        for doc_idx, pairs in enumerate(item_term_counts):
            dl_norm = k1 * (1.0 - b + b * doc_lens[doc_idx] / avgdl)
            for tid, tf in pairs:
                rows[pos] = doc_idx
                cols[pos] = tid
                vals[pos] = np.float32(idf[tid] * (tf * (k1 + 1.0)) / (tf + dl_norm))
                pos += 1

        self._vocab = vocab
        self._item_term_counts = item_term_counts
        self._term_doc_csc = sp.csc_matrix(
            (vals, (rows, cols)),
            shape=(num_items, vocab_size),
            dtype=np.float32,
        )
        return self

    def _build_query_term_counts(
        self,
        history_item_idxs: Sequence[int],
        query_text: str | None = None,
    ) -> dict[int, int]:
        q_counts: dict[int, int] = {}
        if query_text:
            vocab = self._vocab
            for tok in tokenize_text(query_text):
                tid = vocab.get(tok)
                if tid is not None:
                    q_counts[tid] = q_counts.get(tid, 0) + 1
        for item_idx in history_item_idxs:
            idx = int(item_idx)
            if 0 <= idx < self.num_items:
                for tid, tf in self._item_term_counts[idx]:
                    q_counts[tid] = q_counts.get(tid, 0) + tf
        return q_counts

    def score_all(
        self,
        user_idx: int | None = None,
        history_item_idxs: Sequence[int] = (),
        query_text: str | None = None,
    ) -> np.ndarray:
        """Score all catalog items via BM25Okapi for a text query and/or history."""
        del user_idx
        if self._term_doc_csc is None:
            raise RuntimeError("BM25Baseline must be fitted before scoring.")
        q_counts = self._build_query_term_counts(
            history_item_idxs=history_item_idxs,
            query_text=query_text,
        )
        scores = np.zeros(self.num_items, dtype=np.float32)
        if not q_counts:
            return scores

        indptr = self._term_doc_csc.indptr
        indices = self._term_doc_csc.indices
        data = self._term_doc_csc.data
        for tid, q_tf in q_counts.items():
            s, e = int(indptr[tid]), int(indptr[tid + 1])
            if s < e:
                if q_tf == 1:
                    scores[indices[s:e]] += data[s:e]
                else:
                    scores[indices[s:e]] += data[s:e] * np.float32(q_tf)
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
