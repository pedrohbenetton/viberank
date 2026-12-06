"""Full-catalog ranking metrics, paired bootstrap CIs, slice evaluation, and latency tracking."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

import numpy as np
import pandas as pd

from src.contracts import (
    EvalReport,
    LatencyMetrics,
    SliceMetrics,
    l2_normalize,
    validate_catalog_df,
    validate_interactions_df,
    validate_ptbr_queries_df,
)

SLICE_NAMES: tuple[str, ...] = (
    "overall",
    "warm",
    "item_cold_start",
    "long_tail",
    "ptbr_search",
)


@runtime_checkable
class RecommenderProtocol(Protocol):
    """Unified interface shared by all baselines and evaluated models."""

    name: str

    def recommend(
        self,
        user_idx: int | None,
        history_item_idxs: Sequence[int],
        top_k: int = 50,
        query_text: str | None = None,
        exclude_items: set[int] | frozenset[int] | Sequence[int] | None = None,
    ) -> np.ndarray:
        """Return up to ``top_k`` ranked ``item_idx`` values sorted descending by score."""
        ...


@dataclass(frozen=True)
class EvalQuery:
    """A single evaluation request with user history, optional text query, and ground truth."""

    query_id: str
    user_idx: int | None
    history_item_idxs: tuple[int, ...]
    relevant_items: frozenset[int]
    exclude_items: frozenset[int]
    query_text: str | None = None


def top_k_from_scores(
    scores: np.ndarray,
    top_k: int,
    exclude_items: set[int] | frozenset[int] | Sequence[int] | None = None,
) -> np.ndarray:
    """Return top-K item indices sorted by descending score (deterministic on ties).

    Items with ``NaN`` or ``-inf`` scores, as well as ``exclude_items``, are masked out.
    """
    if top_k <= 0 or len(scores) == 0:
        return np.empty(0, dtype=np.int64)

    work = np.asarray(scores, dtype=np.float64).copy()
    if exclude_items:
        excl = np.fromiter(
            (int(i) for i in exclude_items if 0 <= int(i) < len(work)),
            dtype=np.int64,
        )
        if len(excl) > 0:
            work[excl] = -np.inf

    valid_idxs = np.flatnonzero(np.isfinite(work))
    if len(valid_idxs) == 0:
        return np.empty(0, dtype=np.int64)

    k = min(top_k, len(valid_idxs))
    # valid_idxs is ascending, so stable sort breaks ties deterministically by smaller idx.
    order = np.argsort(-work[valid_idxs], kind="stable")[:k]
    return valid_idxs[order].astype(np.int64)


def _as_item_set(
    relevant_items: set[int] | frozenset[int] | Sequence[int],
) -> set[int] | frozenset[int]:
    if isinstance(relevant_items, (set, frozenset)):
        return relevant_items
    return set(relevant_items)


def recall_at_k(
    ranked_items: Sequence[int] | np.ndarray,
    relevant_items: set[int] | frozenset[int] | Sequence[int],
    k: int,
) -> float:
    """Compute Recall@K for a single ranked list and ground-truth item set."""
    if k <= 0 or len(relevant_items) == 0:
        return 0.0
    rel_set = _as_item_set(relevant_items)
    if not rel_set:
        return 0.0
    hits = sum(1 for item in ranked_items[:k] if int(item) in rel_set)
    return float(hits / len(rel_set))


def ndcg_at_k(
    ranked_items: Sequence[int] | np.ndarray,
    relevant_items: set[int] | frozenset[int] | Sequence[int],
    k: int,
) -> float:
    """Compute binary-relevance NDCG@K for a single ranked list."""
    if k <= 0 or len(relevant_items) == 0:
        return 0.0
    rel_set = _as_item_set(relevant_items)
    if not rel_set:
        return 0.0

    dcg = 0.0
    for rank_idx, item in enumerate(ranked_items[:k]):
        if int(item) in rel_set:
            dcg += 1.0 / math.log2(rank_idx + 2)

    ideal_hits = min(k, len(rel_set))
    idcg = sum(1.0 / math.log2(rank_idx + 2) for rank_idx in range(ideal_hits))
    if idcg <= 0.0:
        return 0.0
    return float(dcg / idcg)


def mrr_at_k(
    ranked_items: Sequence[int] | np.ndarray,
    relevant_items: set[int] | frozenset[int] | Sequence[int],
    k: int,
) -> float:
    """Compute Mean Reciprocal Rank @ K for a single ranked list."""
    if k <= 0 or len(relevant_items) == 0:
        return 0.0
    rel_set = _as_item_set(relevant_items)
    if not rel_set:
        return 0.0
    for rank_idx, item in enumerate(ranked_items[:k]):
        if int(item) in rel_set:
            return float(1.0 / (rank_idx + 1))
    return 0.0


def catalog_coverage_at_k(
    ranked_lists: Sequence[Sequence[int] | np.ndarray],
    num_items: int,
    k: int,
) -> float:
    """Compute fraction of catalog items appearing in at least one Top-K list."""
    if num_items <= 0 or k <= 0 or len(ranked_lists) == 0:
        return 0.0
    recommended: set[int] = set()
    for ranked in ranked_lists:
        for item in ranked[:k]:
            recommended.add(int(item))
    return float(len(recommended) / num_items)


def query_ild_at_k(
    ranked_items: Sequence[int] | np.ndarray,
    item_embeddings: np.ndarray | None,
    k: int,
) -> float:
    """Compute Intra-List Diversity @ K as mean pairwise cosine distance."""
    if item_embeddings is None or k <= 1:
        return 0.0
    top = np.asarray(ranked_items[:k], dtype=np.int64)
    if len(top) < 2:
        return 0.0
    emb = l2_normalize(item_embeddings[top])
    cos_sim = np.clip(emb @ emb.T, -1.0, 1.0)
    cos_dist = 1.0 - cos_sim
    m = len(top)
    off_diag_sum = float(cos_dist.sum() - np.trace(cos_dist))
    return float(max(0.0, off_diag_sum / float(m * (m - 1))))


def ild_at_k(
    ranked_lists: Sequence[Sequence[int] | np.ndarray],
    item_embeddings: np.ndarray | None,
    k: int,
) -> float:
    """Compute mean Intra-List Diversity @ K across all queries."""
    if item_embeddings is None or k <= 1 or len(ranked_lists) == 0:
        return 0.0
    scores = [query_ild_at_k(ranked, item_embeddings, k) for ranked in ranked_lists]
    return float(np.mean(scores))


def bootstrap_ci(
    values: Sequence[float] | np.ndarray,
    baseline_values: Sequence[float] | np.ndarray | None = None,
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> tuple[float, float]:
    """Compute bootstrap confidence interval for mean(values) or paired mean(values - baseline).

    When ``baseline_values`` is provided, returns the paired bootstrap CI of the
    per-query difference ``values - baseline_values``.
    """
    arr = np.asarray(values, dtype=np.float64)
    if baseline_values is not None:
        base = np.asarray(baseline_values, dtype=np.float64)
        if base.shape != arr.shape:
            raise ValueError(
                f"Paired bootstrap requires matching shapes, got {arr.shape} vs {base.shape}"
            )
        arr = arr - base

    n = len(arr)
    if n == 0:
        return (0.0, 0.0)
    if n == 1 or n_bootstrap <= 1:
        val = float(arr[0]) if n == 1 else float(np.mean(arr))
        return (val, val)

    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_bootstrap, dtype=np.float64)
    chunk_size = 250
    for start in range(0, n_bootstrap, chunk_size):
        end = min(n_bootstrap, start + chunk_size)
        idx = rng.integers(0, n, size=(end - start, n))
        boot_means[start:end] = arr[idx].mean(axis=1)

    alpha = (1.0 - ci) / 2.0
    low = float(np.quantile(boot_means, alpha))
    high = float(np.quantile(boot_means, 1.0 - alpha))
    return (low, high)


def paired_bootstrap_test(
    values_a: Sequence[float] | np.ndarray,
    values_b: Sequence[float] | np.ndarray,
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> dict[str, float | bool]:
    """Run paired bootstrap comparison for ``values_a - values_b``."""
    arr_a = np.asarray(values_a, dtype=np.float64)
    arr_b = np.asarray(values_b, dtype=np.float64)
    if arr_a.shape != arr_b.shape:
        raise ValueError(
            f"Paired bootstrap requires matching shapes, got {arr_a.shape} vs {arr_b.shape}"
        )
    if len(arr_a) == 0:
        return {
            "mean_diff": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "p_value": 1.0,
            "significant": False,
        }

    diff = arr_a - arr_b
    mean_diff = float(np.mean(diff))
    rng = np.random.default_rng(seed)
    n = len(diff)
    boot_means = np.empty(n_bootstrap, dtype=np.float64)
    chunk_size = 250
    for start in range(0, n_bootstrap, chunk_size):
        end = min(n_bootstrap, start + chunk_size)
        idx = rng.integers(0, n, size=(end - start, n))
        boot_means[start:end] = diff[idx].mean(axis=1)

    alpha = (1.0 - ci) / 2.0
    ci_low = float(np.quantile(boot_means, alpha))
    ci_high = float(np.quantile(boot_means, 1.0 - alpha))
    # Two-sided bootstrap p-value around zero
    p_left = float(np.mean(boot_means <= 0.0))
    p_right = float(np.mean(boot_means >= 0.0))
    p_val = float(min(1.0, 2.0 * min(p_left, p_right)))
    significant = bool(ci_low > 0.0 or ci_high < 0.0)
    return {
        "mean_diff": mean_diff,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p_value": p_val,
        "significant": significant,
    }


def compute_latency_metrics(latencies_ms: Sequence[float] | np.ndarray) -> LatencyMetrics:
    """Compute P50 and P95 request latency in milliseconds."""
    arr = np.asarray(latencies_ms, dtype=np.float64)
    if len(arr) == 0:
        return LatencyMetrics(p50_ms=0.0, p95_ms=0.0)
    return LatencyMetrics(
        p50_ms=float(np.percentile(arr, 50)),
        p95_ms=float(np.percentile(arr, 95)),
    )


def build_eval_queries(
    catalog_df: pd.DataFrame,
    interactions_df: pd.DataFrame,
    split: Literal["val", "test"],
    ptbr_queries_df: pd.DataFrame | None = None,
    min_rating_positive: float = 4.0,
) -> dict[str, list[EvalQuery]]:
    """Construct leakage-free evaluation queries partitioned across all 5 canonical slices."""
    if split not in ("val", "test"):
        raise ValueError(f"Evaluation split must be 'val' or 'test', got '{split}'")

    validate_catalog_df(catalog_df)
    validate_interactions_df(interactions_df, num_items=len(catalog_df))

    prior_splits = ("train_s1", "train_s2") if split == "val" else ("train_s1", "train_s2", "val")

    prior_df = interactions_df.loc[interactions_df["split"].isin(prior_splits)].sort_values(
        "timestamp", kind="mergesort"
    )
    user_histories: dict[int, tuple[int, ...]] = {}
    user_seen_all: dict[int, frozenset[int]] = {}
    for user_idx, group in prior_df.groupby("user_idx", sort=False):
        u = int(user_idx)
        all_items = tuple(int(i) for i in group["item_idx"].tolist())
        pos_items = tuple(
            int(i)
            for i, r in zip(group["item_idx"].tolist(), group["rating"].tolist())
            if float(r) >= min_rating_positive
        )
        user_histories[u] = pos_items if pos_items else all_items
        user_seen_all[u] = frozenset(all_items)

    target_df = interactions_df.loc[
        (interactions_df["split"] == split) & (interactions_df["rating"] >= min_rating_positive)
    ]

    cold_items = set(catalog_df.loc[catalog_df["is_cold_test"], "item_idx"].astype(int).tolist())
    long_tail_items = set(
        catalog_df.loc[catalog_df["is_long_tail"], "item_idx"].astype(int).tolist()
    )

    slices: dict[str, list[EvalQuery]] = {name: [] for name in SLICE_NAMES}

    for user_idx, group in target_df.groupby("user_idx", sort=True):
        u = int(user_idx)
        history = user_histories.get(u, ())
        seen = user_seen_all.get(u, frozenset())
        gt_all = frozenset(int(i) for i in group["item_idx"].tolist())
        if not gt_all:
            continue

        slices["overall"].append(
            EvalQuery(
                query_id=f"{split}_u_{u}",
                user_idx=u,
                history_item_idxs=history,
                relevant_items=gt_all,
                exclude_items=seen,
            )
        )

        gt_warm = gt_all - cold_items
        if gt_warm:
            slices["warm"].append(
                EvalQuery(
                    query_id=f"{split}_u_{u}",
                    user_idx=u,
                    history_item_idxs=history,
                    relevant_items=gt_warm,
                    exclude_items=seen,
                )
            )

        gt_cold = gt_all & cold_items
        if gt_cold:
            slices["item_cold_start"].append(
                EvalQuery(
                    query_id=f"{split}_u_{u}",
                    user_idx=u,
                    history_item_idxs=history,
                    relevant_items=gt_cold,
                    exclude_items=seen,
                )
            )

        gt_tail = gt_all & long_tail_items
        if gt_tail:
            slices["long_tail"].append(
                EvalQuery(
                    query_id=f"{split}_u_{u}",
                    user_idx=u,
                    history_item_idxs=history,
                    relevant_items=gt_tail,
                    exclude_items=seen,
                )
            )

    if ptbr_queries_df is not None:
        validate_ptbr_queries_df(
            ptbr_queries_df, num_items=len(catalog_df), enforce_item_disjoint=False
        )
        ptbr_split_df = ptbr_queries_df.loc[ptbr_queries_df["split"] == split]
        for row in ptbr_split_df.itertuples(index=False):
            slices["ptbr_search"].append(
                EvalQuery(
                    query_id=str(row.query_id),
                    user_idx=None,
                    history_item_idxs=(),
                    relevant_items=frozenset({int(row.target_item_idx)}),
                    exclude_items=frozenset(),
                    query_text=str(row.query_ptbr),
                )
            )

    return slices


def evaluate_slice_from_rankings(
    queries: Sequence[EvalQuery],
    ranked_by_query_id: dict[str, np.ndarray],
    num_items: int,
    item_embeddings: np.ndarray | None = None,
    bootstrap_samples: int = 1000,
    seed: int = 42,
) -> tuple[SliceMetrics, dict[str, np.ndarray]]:
    """Compute aggregated ``SliceMetrics`` plus per-query metric arrays for paired tests."""
    if len(queries) == 0:
        empty = SliceMetrics(
            num_queries=0,
            recall_at_10=0.0,
            recall_at_50=0.0,
            ndcg_at_10=0.0,
            mrr_at_10=0.0,
            coverage_at_10=0.0,
            ild_at_10=0.0,
            ci95_ndcg_at_10=None,
            ci95_recall_at_10=None,
        )
        return empty, {
            "recall_at_10": np.empty(0, dtype=np.float64),
            "recall_at_50": np.empty(0, dtype=np.float64),
            "ndcg_at_10": np.empty(0, dtype=np.float64),
            "mrr_at_10": np.empty(0, dtype=np.float64),
        }

    n = len(queries)
    r10 = np.empty(n, dtype=np.float64)
    r50 = np.empty(n, dtype=np.float64)
    n10 = np.empty(n, dtype=np.float64)
    m10 = np.empty(n, dtype=np.float64)
    ranked_lists: list[np.ndarray] = []

    for idx, q in enumerate(queries):
        ranked = ranked_by_query_id[q.query_id]
        ranked_lists.append(ranked)
        r10[idx] = recall_at_k(ranked, q.relevant_items, 10)
        r50[idx] = recall_at_k(ranked, q.relevant_items, 50)
        n10[idx] = ndcg_at_k(ranked, q.relevant_items, 10)
        m10[idx] = mrr_at_k(ranked, q.relevant_items, 10)

    cov10 = catalog_coverage_at_k(ranked_lists, num_items=num_items, k=10)
    ild10 = ild_at_k(ranked_lists, item_embeddings=item_embeddings, k=10)
    ci_ndcg = bootstrap_ci(n10, n_bootstrap=bootstrap_samples, seed=seed)
    ci_rec = bootstrap_ci(r10, n_bootstrap=bootstrap_samples, seed=seed)

    metrics = SliceMetrics(
        num_queries=n,
        recall_at_10=float(np.mean(r10)),
        recall_at_50=float(np.mean(r50)),
        ndcg_at_10=float(np.mean(n10)),
        mrr_at_10=float(np.mean(m10)),
        coverage_at_10=cov10,
        ild_at_10=ild10,
        ci95_ndcg_at_10=ci_ndcg,
        ci95_recall_at_10=ci_rec,
    )
    per_query = {
        "recall_at_10": r10,
        "recall_at_50": r50,
        "ndcg_at_10": n10,
        "mrr_at_10": m10,
    }
    return metrics, per_query


def evaluate_recommender(
    recommender: RecommenderProtocol,
    catalog_df: pd.DataFrame,
    interactions_df: pd.DataFrame,
    split: Literal["val", "test"],
    ptbr_queries_df: pd.DataFrame | None = None,
    item_embeddings: np.ndarray | None = None,
    top_k: int = 50,
    bootstrap_samples: int = 1000,
    min_rating_positive: float = 4.0,
    seed: int = 42,
    run_name: str | None = None,
) -> tuple[EvalReport, dict[str, dict[str, np.ndarray]]]:
    """Evaluate a recommender across all slices and return a validated ``EvalReport``."""
    slice_queries = build_eval_queries(
        catalog_df=catalog_df,
        interactions_df=interactions_df,
        split=split,
        ptbr_queries_df=ptbr_queries_df,
        min_rating_positive=min_rating_positive,
    )
    num_items = len(catalog_df)

    # Deduplicate inference across user-level slices (overall/warm/cold/long_tail share query_id)
    ranked_by_query_id: dict[str, np.ndarray] = {}
    latencies_ms: list[float] = []
    for slice_name in SLICE_NAMES:
        for q in slice_queries[slice_name]:
            if q.query_id in ranked_by_query_id:
                continue
            t0 = time.perf_counter()
            ranked = recommender.recommend(
                user_idx=q.user_idx,
                history_item_idxs=q.history_item_idxs,
                top_k=top_k,
                query_text=q.query_text,
                exclude_items=q.exclude_items,
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(dt_ms)
            ranked_by_query_id[q.query_id] = np.asarray(ranked, dtype=np.int64)

    slice_metrics: dict[str, SliceMetrics] = {}
    per_query_all: dict[str, dict[str, np.ndarray]] = {}
    for slice_name in SLICE_NAMES:
        metrics, per_query = evaluate_slice_from_rankings(
            queries=slice_queries[slice_name],
            ranked_by_query_id=ranked_by_query_id,
            num_items=num_items,
            item_embeddings=item_embeddings,
            bootstrap_samples=bootstrap_samples,
            seed=seed,
        )
        slice_metrics[slice_name] = metrics
        per_query_all[slice_name] = per_query

    report = EvalReport(
        run_name=run_name or getattr(recommender, "name", "unnamed"),
        split=split,
        slices=slice_metrics,
        latency_ms=compute_latency_metrics(latencies_ms),
    )
    return report, per_query_all
