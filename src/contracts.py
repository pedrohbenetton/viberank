"""Canonical contracts, config models, artifact paths, and validation guards.

Tracks A, B, C, and D communicate strictly through the schemas, file paths,
and protocols defined in this module.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol, runtime_checkable

import numpy as np
import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

# ---------------------------------------------------------------------------
# Canonical Constants & Column Contracts
# ---------------------------------------------------------------------------

SPLIT_NAMES: tuple[str, ...] = ("train_s1", "train_s2", "val", "test")
PTBR_SPLIT_NAMES: tuple[str, ...] = ("train", "val", "test")

CATALOG_REQUIRED_COLUMNS: tuple[str, ...] = (
    "item_idx",
    "parent_asin",
    "title",
    "brand",
    "category_l2",
    "category_l3",
    "price",
    "avg_rating_s1",
    "rating_count_s1",
    "first_seen_ts_s1",
    "image_url",
    "image_bytes",
    "is_cold_test",
    "is_long_tail",
)

INTERACTIONS_REQUIRED_COLUMNS: tuple[str, ...] = (
    "user_idx",
    "item_idx",
    "timestamp",
    "rating",
    "split",
)

PTBR_QUERIES_REQUIRED_COLUMNS: tuple[str, ...] = (
    "query_id",
    "query_ptbr",
    "query_en",
    "target_item_idx",
    "split",
)

UMAP_2D_REQUIRED_COLUMNS: tuple[str, ...] = (
    "item_idx",
    "x",
    "y",
    "cluster_label",
)

RERANKER_FEATURE_NAMES: tuple[str, ...] = (
    "stage1_score",
    "sim_img_uvec",
    "sim_txt_uvec",
    "sim_last_click",
    "sim_max_hist5",
    "sim_mean_hist5",
    "sim_img_last_click",
    "cat_l2_match_rate",
    "cat_l3_match_last",
    "brand_match_rate",
    "price_log",
    "price_rel_diff",
    "rating_count_s1_log",
    "avg_rating_s1",
    "bayes_rating_s1",
    "als_score",
    "ease_score",
    "history_len",
)


# ---------------------------------------------------------------------------
# Pydantic Configuration Models
# ---------------------------------------------------------------------------


class DataConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_id: str = "McAuley-Lab/Amazon-Reviews-2023"
    subcategory: str = "Clothing_Shoes_and_Jewelry"
    image_size: int = Field(default=224, ge=64)
    min_rating_positive: float = Field(default=4.0, ge=1.0, le=5.0)
    k_core: int = Field(default=5, ge=1)
    target_num_items: int = Field(default=25000, ge=10)
    target_num_users: int = Field(default=40000, ge=10)
    cold_test_item_ratio: float = Field(default=0.10, ge=0.0, le=0.5)
    long_tail_quantile: float = Field(default=0.80, gt=0.0, lt=1.0)
    bayes_prior_m: float = Field(default=5.0, ge=0.0)


class SplitsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    train_s1: float = Field(default=0.70, gt=0.0, lt=1.0)
    train_s2: float = Field(default=0.10, gt=0.0, lt=1.0)
    val: float = Field(default=0.10, gt=0.0, lt=1.0)
    test: float = Field(default=0.10, gt=0.0, lt=1.0)

    @model_validator(mode="after")
    def _validate_sum(self) -> SplitsConfig:
        total = self.train_s1 + self.train_s2 + self.val + self.test
        if not np.isclose(total, 1.0, atol=1e-6):
            raise ValueError(f"Split fractions must sum to 1.0, got {total:.6f}")
        return self


class PtbrQueriesConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: Literal["dictionary_template", "nmt_local"] = "dictionary_template"
    train_queries: int = Field(default=6000, ge=1)
    val_queries: int = Field(default=1000, ge=1)
    test_queries: int = Field(default=1000, ge=1)
    enforce_item_disjoint_splits: bool = True


class Stage1Config(BaseModel):
    model_config = ConfigDict(extra="forbid")

    base_model_id: str = "google/siglip2-base-patch16-224"
    embedding_dim: int = Field(default=768, ge=32)
    pair_mode: Literal["item_transition", "user_prefix"] = "item_transition"
    lora_r: int = Field(default=16, ge=1)
    lora_alpha: int = Field(default=32, ge=1)
    lora_dropout: float = Field(default=0.05, ge=0.0, lt=1.0)
    num_hard_negatives_category: int = Field(default=2, ge=0)
    num_hard_negatives_zeroshot: int = Field(default=2, ge=0)
    fusion_alpha_default: float = Field(default=0.55, ge=0.0, le=1.0)
    inference_history_decay: float = Field(default=0.75, gt=0.0, le=1.0)
    inference_query_beta: float = Field(default=0.60, ge=0.0, le=1.0)
    faiss_top_k: int = Field(default=100, ge=1)


class Stage2Config(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_type: Literal["lightgbm_lambdarank"] = "lightgbm_lambdarank"
    top_k_candidates: int = Field(default=100, ge=1)
    num_leaves: int = Field(default=31, ge=2)
    learning_rate: float = Field(default=0.05, gt=0.0)
    n_estimators: int = Field(default=300, ge=1)


class EvalConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ks: list[int] = Field(default_factory=lambda: [10, 50])
    bootstrap_samples: int = Field(default=1000, ge=10)
    baselines: list[str] = Field(default_factory=list)
    ablations: list[str] = Field(default_factory=list)


class HfHubConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_repo_id: str
    model_repo_id: str
    space_repo_id: str


class ProjectConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    profile: Literal["tiny", "full"]
    seed: int = 42
    artifacts_dir: Path
    data: DataConfig
    splits: SplitsConfig
    ptbr_queries: PtbrQueriesConfig
    stage1: Stage1Config
    stage2: Stage2Config
    eval: EvalConfig
    hf_hub: HfHubConfig

    @property
    def paths(self) -> ArtifactPaths:
        return ArtifactPaths(self.artifacts_dir)


def load_config(path: str | Path) -> ProjectConfig:
    """Load and validate a YAML profile config into a ProjectConfig."""
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return ProjectConfig.model_validate(raw)


# ---------------------------------------------------------------------------
# Artifact Path Registry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ArtifactPaths:
    """Canonical file layout under ``artifacts/<profile>/``."""

    root: Path

    def __post_init__(self) -> None:
        object.__setattr__(self, "root", Path(self.root))

    @property
    def catalog_path(self) -> Path:
        return self.root / "catalog.parquet"

    @property
    def interactions_path(self) -> Path:
        return self.root / "interactions.parquet"

    @property
    def ptbr_queries_path(self) -> Path:
        return self.root / "ptbr_queries.parquet"

    def embeddings_dir(self, run_name: str) -> Path:
        return self.root / "embeddings" / run_name

    def item_img_emb_path(self, run_name: str) -> Path:
        return self.embeddings_dir(run_name) / "item_img.npy"

    def item_txt_emb_path(self, run_name: str) -> Path:
        return self.embeddings_dir(run_name) / "item_txt.npy"

    def item_fused_emb_path(self, run_name: str) -> Path:
        return self.embeddings_dir(run_name) / "item_fused.npy"

    def faiss_index_path(self, run_name: str) -> Path:
        return self.embeddings_dir(run_name) / "faiss.index"

    def umap_2d_path(self, run_name: str) -> Path:
        return self.embeddings_dir(run_name) / "umap_2d.parquet"

    @property
    def reranker_dir(self) -> Path:
        return self.root / "reranker"

    @property
    def reranker_model_path(self) -> Path:
        return self.reranker_dir / "lgbm_reranker.txt"

    @property
    def feature_spec_path(self) -> Path:
        return self.reranker_dir / "feature_spec.json"

    def eval_metrics_path(self, run_name: str) -> Path:
        return self.root / "eval" / f"metrics_{run_name}.json"


# ---------------------------------------------------------------------------
# Shared Feature Extractor & Serving Protocols
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class UserContext:
    """User state consumed identically by Stage 2 training and live serving."""

    user_idx: int | None
    history_item_idxs: tuple[int, ...]
    u_vec: np.ndarray
    query_text: str | None = None
    query_embedding: np.ndarray | None = None


@dataclass(frozen=True)
class CandidateBatch:
    """Stage 1 retrieval candidate indices and scores for a single request."""

    item_idxs: np.ndarray
    stage1_scores: np.ndarray


@runtime_checkable
class CollaborativeScoreProvider(Protocol):
    """Optional collaborative filtering score provider (returns NaN for cold entities)."""

    def score_als(self, user_idx: int | None, item_idxs: np.ndarray) -> np.ndarray:
        """Return float32 ALS scores aligned to ``item_idxs``, using NaN when unavailable."""
        ...

    def score_ease(
        self, history_item_idxs: Sequence[int], item_idxs: np.ndarray
    ) -> np.ndarray:
        """Return float32 EASE^R scores aligned to ``item_idxs``, using NaN when unavailable."""
        ...


@runtime_checkable
class FeatureExtractorProtocol(Protocol):
    """Shared Stage 2 feature extractor interface between Track C and Track D."""

    @property
    def feature_names(self) -> tuple[str, ...]:
        ...

    def extract(self, user_ctx: UserContext, candidates: CandidateBatch) -> pd.DataFrame:
        ...


# ---------------------------------------------------------------------------
# Serving & Evaluation Output Schemas
# ---------------------------------------------------------------------------


class FeatureContribution(BaseModel):
    model_config = ConfigDict(extra="forbid")

    feature_name: str
    value: float | None
    shap_value: float


class XRayCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    item_idx: int
    parent_asin: str
    title: str
    brand: str
    category_l2: str
    category_l3: str
    price: float
    image_url: str
    stage1_rank: int
    stage2_rank: int
    rank_delta: int
    stage1_score: float
    stage2_score: float
    is_cold_test: bool = False
    is_long_tail: bool = False
    top_contributions: list[FeatureContribution] = Field(default_factory=list)


class UserTrajectoryPoint(BaseModel):
    model_config = ConfigDict(extra="forbid")

    step: int
    x: float
    y: float
    label: str


class RecommendationResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    recommendations: list[XRayCandidate]
    xray_candidates: list[XRayCandidate]
    user_2d_trajectory: list[UserTrajectoryPoint]
    stage1_latency_ms: float
    feature_latency_ms: float
    stage2_latency_ms: float
    total_latency_ms: float


class SliceMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    num_queries: int
    recall_at_10: float
    recall_at_50: float
    ndcg_at_10: float
    mrr_at_10: float
    coverage_at_10: float
    ild_at_10: float
    ci95_ndcg_at_10: tuple[float, float] | None = None
    ci95_recall_at_10: tuple[float, float] | None = None


class LatencyMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    p50_ms: float
    p95_ms: float


class EvalReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_name: str
    split: Literal["val", "test"]
    slices: dict[str, SliceMetrics]
    latency_ms: LatencyMetrics


# ---------------------------------------------------------------------------
# Shared Vector & 2D Projection Math Utilities
# ---------------------------------------------------------------------------


def l2_normalize(vec: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """L2-normalize a 1D vector or 2D row-matrix in float32."""
    arr = np.asarray(vec, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        if norm < eps:
            return np.zeros_like(arr, dtype=np.float32)
        return (arr / norm).astype(np.float32)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    safe_norms = np.where(norms < eps, 1.0, norms)
    out = arr / safe_norms
    out = np.where(norms < eps, 0.0, out)
    return out.astype(np.float32)


def compute_user_vector(
    item_fused_emb: np.ndarray,
    history_item_idxs: Sequence[int],
    query_embedding: np.ndarray | None = None,
    decay: float = 0.75,
    query_beta: float = 0.60,
) -> np.ndarray:
    """Compute a normalized user vector from click history (exponential decay) + optional query.

    ``history_item_idxs`` is ordered chronologically (oldest -> most recent click).
    """
    emb_dim = int(item_fused_emb.shape[1])
    u_hist: np.ndarray | None = None
    if len(history_item_idxs) > 0:
        hist_arr = np.asarray(history_item_idxs, dtype=np.int64)
        n_hist = len(hist_arr)
        # Most recent click receives weight 1.0, older clicks decay by ``decay``^distance.
        exponents = np.arange(n_hist - 1, -1, -1, dtype=np.float32)
        weights = (decay**exponents).astype(np.float32)
        weighted = (item_fused_emb[hist_arr] * weights[:, None]).sum(axis=0)
        u_hist = l2_normalize(weighted)

    u_query: np.ndarray | None = None
    if query_embedding is not None:
        u_query = l2_normalize(query_embedding)

    if u_query is not None and u_hist is not None:
        combined = query_beta * u_query + (1.0 - query_beta) * u_hist
        return l2_normalize(combined)
    if u_query is not None:
        return u_query
    if u_hist is not None:
        return u_hist
    return np.zeros(emb_dim, dtype=np.float32)


def project_user_to_umap_2d(
    top_item_idxs: np.ndarray,
    top_scores: np.ndarray,
    umap_coords: np.ndarray,
    temperature: float = 0.10,
) -> tuple[float, float]:
    """Project a user vector to 2D via softmax-weighted barycenter of top FAISS neighbors."""
    if len(top_item_idxs) == 0:
        mean_xy = umap_coords.mean(axis=0)
        return float(mean_xy[0]), float(mean_xy[1])

    scores = np.asarray(top_scores, dtype=np.float64)
    scaled = (scores - np.max(scores)) / max(temperature, 1e-6)
    weights = np.exp(scaled)
    weight_sum = float(np.sum(weights))
    if weight_sum <= 0.0 or not np.isfinite(weight_sum):
        weights = np.full_like(scores, 1.0 / len(scores))
    else:
        weights /= weight_sum

    coords = np.asarray(umap_coords[np.asarray(top_item_idxs, dtype=np.int64)], dtype=np.float64)
    xy = (coords * weights[:, None]).sum(axis=0)
    return float(xy[0]), float(xy[1])


# ---------------------------------------------------------------------------
# Strict Artifact & Zero-Leakage Validators
# ---------------------------------------------------------------------------


def _require_columns(df: pd.DataFrame, required: Sequence[str], name: str) -> None:
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def validate_catalog_df(df: pd.DataFrame) -> None:
    """Validate catalog schema, contiguous 0..N-1 item_idx, and non-empty image bytes."""
    _require_columns(df, CATALOG_REQUIRED_COLUMNS, "catalog")
    if len(df) == 0:
        raise ValueError("catalog cannot be empty")

    item_idxs = df["item_idx"].to_numpy()
    expected = np.arange(len(df), dtype=np.int64)
    if not np.array_equal(item_idxs.astype(np.int64), expected):
        raise ValueError("catalog.item_idx must be contiguous 0..N-1 in row order")

    if df["parent_asin"].isna().any() or df["parent_asin"].duplicated().any():
        raise ValueError("catalog.parent_asin must be non-null and unique")

    if (df["price"].isna() | (df["price"] < 0)).any():
        raise ValueError("catalog.price must be non-null and >= 0")

    if df["image_bytes"].isna().any():
        raise ValueError("catalog.image_bytes must be non-null")
    empty_imgs = df["image_bytes"].map(
        lambda b: not isinstance(b, (bytes, bytearray)) or len(b) == 0
    )
    if empty_imgs.any():
        raise ValueError("catalog.image_bytes contains empty or invalid binary entries")


def validate_interactions_df(df: pd.DataFrame, num_items: int) -> None:
    """Validate interactions schema, valid split labels, and item_idx bounds."""
    _require_columns(df, INTERACTIONS_REQUIRED_COLUMNS, "interactions")
    if len(df) == 0:
        raise ValueError("interactions cannot be empty")

    invalid_splits = set(df["split"].unique()) - set(SPLIT_NAMES)
    if invalid_splits:
        raise ValueError(f"interactions contains invalid split labels: {invalid_splits}")

    item_idxs = df["item_idx"].to_numpy()
    if (item_idxs < 0).any() or (item_idxs >= num_items).any():
        raise ValueError(f"interactions.item_idx out of bounds [0, {num_items})")

    if (df["user_idx"].to_numpy() < 0).any():
        raise ValueError("interactions.user_idx must be >= 0")

    if (df["timestamp"].to_numpy() < 0).any():
        raise ValueError("interactions.timestamp must be >= 0")


def validate_no_temporal_leakage(interactions_df: pd.DataFrame) -> None:
    """Enforce strict global temporal ordering across train_s1 -> train_s2 -> val -> test."""
    _require_columns(interactions_df, ("timestamp", "split"), "interactions")
    bounds: list[tuple[str, int, int]] = []
    for split_name in SPLIT_NAMES:
        part = interactions_df.loc[interactions_df["split"] == split_name, "timestamp"]
        if len(part) == 0:
            raise ValueError(f"interactions split '{split_name}' is empty")
        bounds.append((split_name, int(part.min()), int(part.max())))

    for (prev_name, _, prev_max), (curr_name, curr_min, _) in zip(bounds, bounds[1:]):
        if prev_max > curr_min:
            raise ValueError(
                f"Temporal leakage detected between {prev_name} (max_ts={prev_max}) "
                f"and {curr_name} (min_ts={curr_min})"
            )


def validate_no_metadata_leakage(
    catalog_df: pd.DataFrame, interactions_df: pd.DataFrame
) -> None:
    """Verify rating_count_s1, avg_rating_s1, and first_seen_ts_s1 come strictly from train_s1."""
    validate_catalog_df(catalog_df)
    validate_interactions_df(interactions_df, num_items=len(catalog_df))

    s1 = interactions_df.loc[interactions_df["split"] == "train_s1"]
    agg = (
        s1.groupby("item_idx", sort=False)
        .agg(
            expected_count=("rating", "size"),
            expected_avg=("rating", "mean"),
            expected_first_ts=("timestamp", "min"),
        )
        .reindex(catalog_df["item_idx"].to_numpy())
    )

    expected_counts = agg["expected_count"].fillna(0).to_numpy(dtype=np.int64)
    actual_counts = catalog_df["rating_count_s1"].to_numpy(dtype=np.int64)
    if not np.array_equal(actual_counts, expected_counts):
        raise ValueError("Metadata leakage: catalog.rating_count_s1 mismatches train_s1 counts")

    expected_avg = agg["expected_avg"].to_numpy(dtype=np.float64)
    actual_avg = catalog_df["avg_rating_s1"].to_numpy(dtype=np.float64)
    warm_mask = expected_counts > 0
    if not np.all(np.isnan(actual_avg[~warm_mask])):
        raise ValueError(
            "Metadata leakage: cold items (rating_count_s1 == 0) must have NaN avg_rating_s1"
        )
    if warm_mask.any() and not np.allclose(
        actual_avg[warm_mask], expected_avg[warm_mask], atol=1e-4, equal_nan=False
    ):
        raise ValueError("Metadata leakage: catalog.avg_rating_s1 mismatches train_s1 ratings")

    expected_first = agg["expected_first_ts"].to_numpy(dtype=np.float64)
    actual_first = catalog_df["first_seen_ts_s1"].to_numpy(dtype=np.float64)
    if not np.all(np.isnan(actual_first[~warm_mask])):
        raise ValueError(
            "Metadata leakage: cold items (rating_count_s1 == 0) must have NaN first_seen_ts_s1"
        )
    if warm_mask.any() and not np.allclose(
        actual_first[warm_mask], expected_first[warm_mask], atol=1e-4, equal_nan=False
    ):
        raise ValueError(
            "Metadata leakage: catalog.first_seen_ts_s1 mismatches train_s1 timestamps"
        )

    is_cold = catalog_df["is_cold_test"].to_numpy(dtype=bool)
    if np.any(actual_counts[is_cold] != 0):
        raise ValueError("Cold-test items must have rating_count_s1 == 0")


def validate_ptbr_queries_df(
    df: pd.DataFrame, num_items: int, enforce_item_disjoint: bool = True
) -> None:
    """Validate PT-BR query table and enforce item-disjoint train/val/test splits."""
    _require_columns(df, PTBR_QUERIES_REQUIRED_COLUMNS, "ptbr_queries")
    if len(df) == 0:
        raise ValueError("ptbr_queries cannot be empty")

    invalid_splits = set(df["split"].unique()) - set(PTBR_SPLIT_NAMES)
    if invalid_splits:
        raise ValueError(f"ptbr_queries contains invalid split labels: {invalid_splits}")

    for col in ("query_ptbr", "query_en"):
        if df[col].isna().any() or (df[col].astype(str).str.strip() == "").any():
            raise ValueError(f"ptbr_queries.{col} contains null or empty strings")

    targets = df["target_item_idx"].to_numpy()
    if (targets < 0).any() or (targets >= num_items).any():
        raise ValueError(f"ptbr_queries.target_item_idx out of bounds [0, {num_items})")

    if enforce_item_disjoint:
        split_items = {
            s: set(df.loc[df["split"] == s, "target_item_idx"].tolist())
            for s in PTBR_SPLIT_NAMES
        }
        for i, s1 in enumerate(PTBR_SPLIT_NAMES):
            for s2 in PTBR_SPLIT_NAMES[i + 1 :]:
                overlap = split_items[s1] & split_items[s2]
                if overlap:
                    raise ValueError(
                        f"ptbr_queries target_item_idx overlap between '{s1}' and '{s2}': "
                        f"{len(overlap)} shared items"
                    )


def validate_embeddings_alignment(
    item_img: np.ndarray,
    item_txt: np.ndarray,
    item_fused: np.ndarray,
    num_items: int,
    embedding_dim: int = 768,
) -> None:
    """Validate (N, D) float32 L2-normalized embedding matrices aligned to 0..N-1."""
    expected_shape = (num_items, embedding_dim)
    for name, arr in (
        ("item_img", item_img),
        ("item_txt", item_txt),
        ("item_fused", item_fused),
    ):
        if arr.shape != expected_shape:
            raise ValueError(f"{name} shape {arr.shape} != expected {expected_shape}")
        if arr.dtype != np.float32:
            raise ValueError(f"{name} dtype {arr.dtype} != float32")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} contains NaN or Inf values")
        norms = np.linalg.norm(arr, axis=1)
        if not np.allclose(norms, 1.0, atol=1e-3):
            raise ValueError(f"{name} rows are not L2-normalized (min={norms.min():.4f})")
