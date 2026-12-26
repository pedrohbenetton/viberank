"""Two-Stage Multimodal Fashion RecSys serving engine.

Loads Stage 1 (FAISS + embeddings + UMAP 2D) and optional Stage 2 (LightGBM LambdaMART
with TreeSHAP ``pred_contrib=True`` explanations) from local ``ArtifactPaths`` or
Hugging Face Hub snapshots, returning validated ``RecommendationResponse`` payloads.
"""

from __future__ import annotations

import io
import json
import logging
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal

import faiss
import lightgbm as lgb
import numpy as np
import pandas as pd
from PIL import Image

from src.contracts import (
    RERANKER_FEATURE_NAMES,
    UMAP_2D_REQUIRED_COLUMNS,
    ArtifactPaths,
    CandidateBatch,
    CollaborativeScoreProvider,
    FeatureContribution,
    ProjectConfig,
    RecommendationResponse,
    UserContext,
    UserTrajectoryPoint,
    XRayCandidate,
    compute_user_vector,
    l2_normalize,
    load_config,
    project_user_to_umap_2d,
    validate_catalog_df,
    validate_embeddings_alignment,
)
from src.reranker.features import SharedFeatureExtractor
from src.serving.query_grounding import (
    CatalogQueryIndex,
    QueryMatchDetails,
    build_precision_bilingual_lexicon,
    score_stage2_with_query,
    strip_accents,
    tokenize,
)

logger = logging.getLogger(__name__)

QueryEncoder = Callable[[str], np.ndarray]
ImageEncoder = Callable[[Image.Image | np.ndarray | bytes], np.ndarray]

_strip_accents = strip_accents
_tokenize = tokenize
_build_ptbr_to_en_lexicon = build_precision_bilingual_lexicon


class LexicalCatalogQueryEncoder:
    """Deterministic CPU-friendly PT-BR/EN query encoder using catalog text embeddings.

    Delegates bilingual intent parsing and field-weighted BM25 scoring to
    ``CatalogQueryIndex`` and computes a softmax-tempered L2-normalized centroid
    over category-consistent catalog items in ``item_txt_emb`` space.
    """

    def __init__(
        self,
        catalog_df: pd.DataFrame,
        item_txt_emb: np.ndarray,
        query_index: CatalogQueryIndex | None = None,
    ) -> None:
        self.item_txt_emb = item_txt_emb
        self.query_index = query_index or CatalogQueryIndex(catalog_df)
        self._fallback_vec = l2_normalize(item_txt_emb.mean(axis=0))

    def encode_with_match(self, query_text: str) -> tuple[np.ndarray, bool]:
        """Encode a PT-BR or EN query string and report whether catalog tokens matched."""
        vec, has_match = self.query_index.encode_text_centroid(
            query_text=query_text,
            item_txt_emb=self.item_txt_emb,
            top_k=20,
            temperature=0.70,
        )
        if not has_match:
            return self._fallback_vec.copy(), False
        return vec, True

    def encode(self, query_text: str) -> np.ndarray:
        """Encode a PT-BR or EN query string into an L2-normalized embedding."""
        vec, _ = self.encode_with_match(query_text)
        return vec


class VisualColorFallbackEncoder:
    """Deterministic CPU-friendly fallback image encoder matching catalog thumbnail colors."""

    def __init__(self, catalog_df: pd.DataFrame, item_img_emb: np.ndarray, max_items: int = 2000):
        self._catalog_df = catalog_df
        self._item_img_emb = item_img_emb
        self._max_items = max_items
        self._ref_idxs: np.ndarray | None = None
        self._ref_rgb_sigs: np.ndarray | None = None

    @staticmethod
    def _extract_rgb_signature(pil_img: Image.Image) -> np.ndarray:
        rgb = pil_img.convert("RGB").resize((64, 64))
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
        center = arr[14:50, 14:50]
        return np.concatenate([center.mean(axis=(0, 1)), arr.mean(axis=(0, 1))]).astype(np.float32)

    @staticmethod
    def _to_pil(image: Image.Image | np.ndarray | bytes) -> Image.Image:
        if isinstance(image, Image.Image):
            return image
        if isinstance(image, (bytes, bytearray)):
            return Image.open(io.BytesIO(image))
        arr = np.asarray(image)
        if arr.dtype != np.uint8:
            arr = np.clip(arr * (255.0 if arr.max() <= 1.0 else 1.0), 0, 255).astype(np.uint8)
        return Image.fromarray(arr)

    def _ensure_index(self) -> None:
        if self._ref_rgb_sigs is not None:
            return
        n_total = len(self._catalog_df)
        if n_total <= self._max_items:
            idxs = np.arange(n_total, dtype=np.int64)
        else:
            step = max(1, n_total // self._max_items)
            idxs = np.arange(0, n_total, step, dtype=np.int64)[: self._max_items]
        sigs = np.zeros((len(idxs), 6), dtype=np.float32)
        raw_col = self._catalog_df["image_bytes"].iloc[idxs]
        for pos, raw_bytes in enumerate(raw_col):
            with Image.open(io.BytesIO(raw_bytes)) as img:
                sigs[pos] = self._extract_rgb_signature(img)
        self._ref_idxs = idxs
        self._ref_rgb_sigs = sigs

    def encode(self, image: Image.Image | np.ndarray | bytes) -> np.ndarray:
        """Encode an uploaded reference image into an L2-normalized embedding."""
        self._ensure_index()
        assert self._ref_idxs is not None and self._ref_rgb_sigs is not None
        pil_img = self._to_pil(image)
        sig = self._extract_rgb_signature(pil_img)
        dists = np.linalg.norm(self._ref_rgb_sigs - sig[None, :], axis=1)
        top_k = min(12, len(dists))
        best = np.argpartition(dists, top_k - 1)[:top_k]
        best = best[np.argsort(dists[best])]
        weights = np.exp(-6.0 * dists[best]).astype(np.float32)
        matched_item_idxs = self._ref_idxs[best]
        centroid = (self._item_img_emb[matched_item_idxs] * weights[:, None]).sum(axis=0)
        return l2_normalize(centroid)


class LazySigLIP2Encoder:
    """Lazy-loading SigLIP 2 text and image encoder (imports torch/transformers on demand)."""

    def __init__(self, model_id_or_path: str, device: str | None = None) -> None:
        self.model_id_or_path = model_id_or_path
        self._requested_device = device
        self._model: Any = None
        self._processor: Any = None
        self._device: str = "cpu"

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModel, AutoProcessor

        self._device = (
            self._requested_device
            if self._requested_device is not None
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        candidates = [self.model_id_or_path]
        if self.model_id_or_path != "google/siglip2-base-patch16-224":
            candidates.append("google/siglip2-base-patch16-224")

        last_exc: Exception | None = None
        for model_ref in candidates:
            for local_only in (False, True):
                try:
                    kwargs = {"local_files_only": True} if local_only else {}
                    self._processor = AutoProcessor.from_pretrained(model_ref, **kwargs)
                    self._model = AutoModel.from_pretrained(model_ref, **kwargs).to(self._device)
                    self._model.eval()
                    return
                except Exception as exc:
                    last_exc = exc
        assert last_exc is not None
        raise last_exc

    @staticmethod
    def _extract_tensor(feats: Any) -> Any:
        if hasattr(feats, "pooler_output") and feats.pooler_output is not None:
            return feats.pooler_output
        if hasattr(feats, "image_embeds") and feats.image_embeds is not None:
            return feats.image_embeds
        if hasattr(feats, "text_embeds") and feats.text_embeds is not None:
            return feats.text_embeds
        return feats

    def encode_text(self, query_text: str) -> np.ndarray:
        """Encode text into an L2-normalized float32 vector via SigLIP 2."""
        import torch

        self._load()
        inputs = self._processor(
            text=[query_text],
            padding="max_length",
            max_length=64,
            truncation=True,
            return_tensors="pt",
        ).to(self._device)
        with torch.no_grad():
            feats = self._extract_tensor(self._model.get_text_features(**inputs))
            vec = feats[0].detach().cpu().numpy().astype(np.float32)
        return l2_normalize(vec)

    def encode_image(self, image: Image.Image | np.ndarray | bytes) -> np.ndarray:
        """Encode an image into an L2-normalized float32 vector via SigLIP 2."""
        import torch

        self._load()
        pil_img = VisualColorFallbackEncoder._to_pil(image).convert("RGB")
        inputs = self._processor(images=[pil_img], return_tensors="pt").to(self._device)
        with torch.no_grad():
            feats = self._extract_tensor(self._model.get_image_features(**inputs))
            vec = feats[0].detach().cpu().numpy().astype(np.float32)
        return l2_normalize(vec)


def _hf_hub_download_with_cache_fallback(
    hf_hub_download_fn: Any,
    repo_id: str,
    rel_path: str,
    repo_type: str,
    cache_dir: str | Path | None,
) -> str:
    cache_str = str(cache_dir) if cache_dir is not None else None
    try:
        return str(
            hf_hub_download_fn(
                repo_id=repo_id,
                filename=rel_path,
                repo_type=repo_type,
                cache_dir=cache_str,
            )
        )
    except Exception as remote_exc:
        try:
            return str(
                hf_hub_download_fn(
                    repo_id=repo_id,
                    filename=rel_path,
                    repo_type=repo_type,
                    cache_dir=cache_str,
                    local_files_only=True,
                )
            )
        except Exception:
            raise remote_exc


def _download_hf_artifacts(
    repo_id: str,
    run_name: str,
    cache_dir: str | Path | None = None,
    repo_type: str = "model",
) -> ArtifactPaths:
    """Download canonical serving artifacts from Hugging Face Hub with local-cache fallback."""
    from huggingface_hub import hf_hub_download

    required_files = [
        "catalog.parquet",
        f"embeddings/{run_name}/item_img.npy",
        f"embeddings/{run_name}/item_txt.npy",
        f"embeddings/{run_name}/item_fused.npy",
        f"embeddings/{run_name}/faiss.index",
        f"embeddings/{run_name}/umap_2d.parquet",
    ]
    optional_files = [
        "reranker/lgbm_reranker.txt",
        "reranker/feature_spec.json",
    ]

    snapshot_root: Path | None = None
    for rel_path in required_files:
        local_file = Path(
            _hf_hub_download_with_cache_fallback(
                hf_hub_download,
                repo_id=repo_id,
                rel_path=rel_path,
                repo_type=repo_type,
                cache_dir=cache_dir,
            )
        )
        candidate_root = local_file.parents[len(Path(rel_path).parts) - 1]
        if snapshot_root is None:
            snapshot_root = candidate_root

    assert snapshot_root is not None
    for rel_path in optional_files:
        try:
            _hf_hub_download_with_cache_fallback(
                hf_hub_download,
                repo_id=repo_id,
                rel_path=rel_path,
                repo_type=repo_type,
                cache_dir=cache_dir,
            )
        except Exception:
            logger.info("Optional HF Hub artifact not found: %s/%s", repo_id, rel_path)

    return ArtifactPaths(snapshot_root)


class TwoStageEngine:
    """Interactive Two-Stage Multimodal Recommendation & X-Ray Serving Engine."""

    def __init__(
        self,
        paths: ArtifactPaths,
        run_name: str = "tiny_stub",
        config: ProjectConfig | None = None,
        use_reranker: bool = True,
        reranker_model_path: Path | None = None,
        feature_spec_path: Path | None = None,
        collab_provider: CollaborativeScoreProvider | None = None,
        query_encoder: QueryEncoder | None = None,
        image_encoder: ImageEncoder | None = None,
        encoder_mode: Literal["auto", "siglip2", "fallback"] = "auto",
        siglip2_model_id: str | None = None,
    ) -> None:
        self.paths = paths
        self.run_name = run_name
        self.config = config
        self.encoder_mode = encoder_mode

        # 1. Load & validate catalog
        self.catalog_df = pd.read_parquet(paths.catalog_path)
        validate_catalog_df(self.catalog_df)
        self.num_items = len(self.catalog_df)

        # 2. Load & validate embeddings
        self.item_img_emb = np.load(paths.item_img_emb_path(run_name)).astype(np.float32)
        self.item_txt_emb = np.load(paths.item_txt_emb_path(run_name)).astype(np.float32)
        self.item_fused_emb = np.load(paths.item_fused_emb_path(run_name)).astype(np.float32)
        self.embedding_dim = int(self.item_fused_emb.shape[1])
        validate_embeddings_alignment(
            self.item_img_emb,
            self.item_txt_emb,
            self.item_fused_emb,
            num_items=self.num_items,
            embedding_dim=self.embedding_dim,
        )

        # 3. Load FAISS index
        self.faiss_index = faiss.read_index(str(paths.faiss_index_path(run_name)))
        if self.faiss_index.ntotal != self.num_items:
            raise ValueError(
                f"FAISS index ntotal ({self.faiss_index.ntotal}) != catalog rows ({self.num_items})"
            )

        # 4. Load & align UMAP 2D map
        umap_df = pd.read_parquet(paths.umap_2d_path(run_name))
        missing_umap = [c for c in UMAP_2D_REQUIRED_COLUMNS if c not in umap_df.columns]
        if missing_umap:
            raise ValueError(f"umap_2d missing required columns: {missing_umap}")
        self.umap_df = umap_df.sort_values("item_idx").reset_index(drop=True)
        if not np.array_equal(
            self.umap_df["item_idx"].to_numpy(dtype=np.int64),
            np.arange(self.num_items, dtype=np.int64),
        ):
            raise ValueError("umap_2d.item_idx must cover contiguous 0..N-1")
        self.umap_coords = self.umap_df[["x", "y"]].to_numpy(dtype=np.float32)

        # 5. Stage 1 inference hyperparameters
        self.decay = config.stage1.inference_history_decay if config else 0.75
        self.query_beta = config.stage1.inference_query_beta if config else 0.60
        self.faiss_top_k = config.stage1.faiss_top_k if config else 100
        default_bayes_m = config.data.bayes_prior_m if config else 5.0

        # 6. Optional Stage 2 LightGBM reranker + feature_spec.json
        self.booster: lgb.Booster | None = None
        self.feature_spec: dict[str, Any] = {}
        bayes_prior_m = default_bayes_m
        global_mean_s1: float | None = None

        resolved_model_path = reranker_model_path or paths.reranker_model_path
        resolved_spec_path = feature_spec_path or paths.feature_spec_path

        if use_reranker and resolved_model_path.exists():
            if resolved_spec_path.exists():
                with resolved_spec_path.open("r", encoding="utf-8") as fh:
                    self.feature_spec = json.load(fh)
                spec_names = tuple(self.feature_spec.get("feature_names", []))
                if spec_names and spec_names != RERANKER_FEATURE_NAMES:
                    raise ValueError(
                        f"feature_spec mismatch: {spec_names} != {RERANKER_FEATURE_NAMES}"
                    )
                bayes_prior_m = float(self.feature_spec.get("bayes_prior_m", default_bayes_m))
                if "global_mean_rating_s1" in self.feature_spec:
                    global_mean_s1 = float(self.feature_spec["global_mean_rating_s1"])

            self.booster = lgb.Booster(model_file=str(resolved_model_path))

        # 7. Shared Stage 2 feature extractor (identical to training!)
        self.feature_extractor = SharedFeatureExtractor(
            catalog_df=self.catalog_df,
            item_img_emb=self.item_img_emb,
            item_txt_emb=self.item_txt_emb,
            item_fused_emb=self.item_fused_emb,
            bayes_prior_m=bayes_prior_m,
            global_mean_rating_s1=global_mean_s1,
            collab_provider=collab_provider,
        )

        # 8. Pluggable encoders (SigLIP 2 when real embeddings + torch/transformers, else fallback)
        self._query_index = CatalogQueryIndex(self.catalog_df)
        self._lexical_encoder = LexicalCatalogQueryEncoder(
            self.catalog_df,
            self.item_txt_emb,
            query_index=self._query_index,
        )
        self._visual_fallback = VisualColorFallbackEncoder(self.catalog_df, self.item_img_emb)
        self._siglip2: LazySigLIP2Encoder | None = None

        model_id = siglip2_model_id or (
            config.stage1.base_model_id if config else "google/siglip2-base-patch16-224"
        )
        should_try_siglip = (
            encoder_mode == "siglip2"
            or (encoder_mode == "auto" and run_name != "tiny_stub")
        )
        if should_try_siglip and (query_encoder is None or image_encoder is None):
            try:
                import torch  # noqa: F401
                import transformers  # noqa: F401

                self._siglip2 = LazySigLIP2Encoder(model_id_or_path=model_id)
            except ImportError:
                logger.info("torch/transformers unavailable; using local fallback encoders.")
                self._siglip2 = None

        if query_encoder is not None:
            self.query_encoder: QueryEncoder = query_encoder
        elif self._siglip2 is not None and encoder_mode == "auto":
            siglip2_ref = self._siglip2
            lex_ref = self._lexical_encoder

            def _hybrid_text_encode(query_text: str) -> np.ndarray:
                lex_vec, has_match = lex_ref.encode_with_match(query_text)
                try:
                    sig_vec = siglip2_ref.encode_text(query_text)
                except Exception:
                    logger.warning("SigLIP2 text encode failed; falling back to lexical centroid.")
                    return lex_vec
                if has_match:
                    return l2_normalize(0.30 * sig_vec + 0.70 * lex_vec)
                return sig_vec

            self.query_encoder = _hybrid_text_encode
        elif self._siglip2 is not None:
            siglip2_ref = self._siglip2
            lex_ref = self._lexical_encoder

            def _siglip_text_with_fallback(query_text: str) -> np.ndarray:
                try:
                    return siglip2_ref.encode_text(query_text)
                except Exception:
                    logger.warning("SigLIP2 text encode failed; falling back to lexical centroid.")
                    return lex_ref.encode(query_text)

            self.query_encoder = _siglip_text_with_fallback
        else:
            self.query_encoder = self._lexical_encoder.encode

        if image_encoder is not None:
            self.image_encoder: ImageEncoder = image_encoder
        elif self._siglip2 is not None:
            siglip2_img_ref = self._siglip2
            vis_fallback_ref = self._visual_fallback

            def _siglip_image_with_fallback(image: Image.Image | np.ndarray | bytes) -> np.ndarray:
                try:
                    return siglip2_img_ref.encode_image(image)
                except Exception:
                    logger.warning("SigLIP2 image encode failed; falling back to color encoder.")
                    return vis_fallback_ref.encode(image)

            self.image_encoder = _siglip_image_with_fallback
        else:
            self.image_encoder = self._visual_fallback.encode

        # Pre-cache fast catalog metadata lookup arrays for sub-millisecond response assembly
        self._parent_asins = self.catalog_df["parent_asin"].astype(str).tolist()
        self._titles = self.catalog_df["title"].astype(str).tolist()
        self._brands = self.catalog_df["brand"].astype(str).tolist()
        self._cat_l2s = self.catalog_df["category_l2"].astype(str).tolist()
        self._cat_l3s = self.catalog_df["category_l3"].astype(str).tolist()
        self._prices = self.catalog_df["price"].to_numpy(dtype=np.float64)
        self._image_urls = self.catalog_df["image_url"].astype(str).tolist()
        self._is_cold = self.catalog_df["is_cold_test"].to_numpy(dtype=bool)
        self._is_tail = self.catalog_df["is_long_tail"].to_numpy(dtype=bool)

    @property
    def has_reranker(self) -> bool:
        return self.booster is not None

    @classmethod
    def from_config(
        cls,
        config_path: str | Path = "configs/tiny.yaml",
        run_name: str = "tiny_stub",
        hf_repo_id: str | None = None,
        use_reranker: bool = True,
        **kwargs: Any,
    ) -> TwoStageEngine:
        """Instantiate engine from a YAML profile config (local disk or HF Hub fallback)."""
        cfg = load_config(config_path)
        paths = cfg.paths
        if hf_repo_id is not None and not paths.catalog_path.exists():
            paths = _download_hf_artifacts(repo_id=hf_repo_id, run_name=run_name)
        if hf_repo_id is not None and "siglip2_model_id" not in kwargs:
            kwargs["siglip2_model_id"] = hf_repo_id
        return cls(
            paths=paths,
            run_name=run_name,
            config=cfg,
            use_reranker=use_reranker,
            **kwargs,
        )

    @classmethod
    def from_hf_hub(
        cls,
        repo_id: str,
        run_name: str = "siglip2_ft_multimodal_hn_ptbr",
        repo_type: str = "model",
        cache_dir: str | Path | None = None,
        **kwargs: Any,
    ) -> TwoStageEngine:
        """Instantiate engine directly from Hugging Face Hub artifacts."""
        paths = _download_hf_artifacts(
            repo_id=repo_id,
            run_name=run_name,
            cache_dir=cache_dir,
            repo_type=repo_type,
        )
        if "siglip2_model_id" not in kwargs:
            kwargs["siglip2_model_id"] = repo_id
        return cls(paths=paths, run_name=run_name, **kwargs)

    def _encode_query_signal(
        self,
        query_text: str | None,
        reference_image: Image.Image | np.ndarray | bytes | None,
    ) -> np.ndarray | None:
        txt_vec: np.ndarray | None = None
        img_vec: np.ndarray | None = None

        if query_text is not None and query_text.strip():
            txt_vec = l2_normalize(self.query_encoder(query_text.strip()))
        if reference_image is not None:
            img_vec = l2_normalize(self.image_encoder(reference_image))

        if txt_vec is not None and img_vec is not None:
            return l2_normalize(0.5 * txt_vec + 0.5 * img_vec)
        if txt_vec is not None:
            return txt_vec
        if img_vec is not None:
            return img_vec
        return None

    def _faiss_search(
        self, u_vec: np.ndarray, k: int, exclude_idxs: set[int] | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        fetch_k = min(self.num_items, k + (len(exclude_idxs) if exclude_idxs else 0))
        if fetch_k <= 0:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
        q = np.ascontiguousarray(u_vec.reshape(1, -1), dtype=np.float32)
        scores_2d, idxs_2d = self.faiss_index.search(q, fetch_k)
        raw_idxs = idxs_2d[0]
        raw_scores = scores_2d[0]

        valid_mask = raw_idxs >= 0
        raw_idxs = raw_idxs[valid_mask].astype(np.int64)
        raw_scores = raw_scores[valid_mask].astype(np.float32)

        if exclude_idxs:
            keep = [pos for pos, idx in enumerate(raw_idxs) if int(idx) not in exclude_idxs]
            raw_idxs = raw_idxs[keep]
            raw_scores = raw_scores[keep]

        return raw_idxs[:k], raw_scores[:k]

    def _build_trajectory(
        self,
        history: tuple[int, ...],
        query_emb: np.ndarray | None,
        query_text: str | None,
        has_image: bool,
        final_idxs: np.ndarray,
        final_scores: np.ndarray,
    ) -> list[UserTrajectoryPoint]:
        points: list[UserTrajectoryPoint] = []
        proj_k = min(15, self.num_items)

        if len(history) == 0:
            if query_emb is None:
                return []
            x, y = project_user_to_umap_2d(
                final_idxs[:proj_k], final_scores[:proj_k], self.umap_coords
            )
            if query_text and query_text.strip():
                label = f"Search: {query_text.strip()[:28]}"
            elif has_image:
                label = "Visual query"
            else:
                label = "Query"
            return [UserTrajectoryPoint(step=1, x=x, y=y, label=label)]

        for step_idx in range(1, len(history) + 1):
            prefix = history[:step_idx]
            clicked_item = prefix[-1]
            short_title = self._titles[clicked_item][:26]
            if step_idx == len(history) and len(final_idxs) > 0:
                top_i = final_idxs[:proj_k]
                top_s = final_scores[:proj_k]
            else:
                u_step = compute_user_vector(
                    self.item_fused_emb,
                    prefix,
                    query_embedding=query_emb,
                    decay=self.decay,
                    query_beta=self.query_beta,
                )
                top_i, top_s = self._faiss_search(u_step, k=proj_k, exclude_idxs=None)
            x, y = project_user_to_umap_2d(top_i, top_s, self.umap_coords)
            points.append(
                UserTrajectoryPoint(
                    step=step_idx,
                    x=x,
                    y=y,
                    label=f"#{step_idx} {short_title}",
                )
            )
        return points

    def _compute_stage2_and_shap(
        self,
        features_df: pd.DataFrame,
        stage1_scores: np.ndarray,
        top_contrib_k: int = 3,
    ) -> tuple[np.ndarray, list[list[FeatureContribution]]]:
        n_cand = len(features_df)
        if self.booster is None or n_cand == 0:
            return stage1_scores.astype(np.float32), [[] for _ in range(n_cand)]

        # LightGBM pred_contrib=True returns (K, F + 1): last column is base value
        # and row sums equal raw predictions.
        raw_contribs = self.booster.predict(features_df, pred_contrib=True)
        contribs = np.asarray(raw_contribs, dtype=np.float64)
        stage2_scores = contribs.sum(axis=1).astype(np.float32)

        feat_names = self.feature_extractor.feature_names
        feat_contribs = contribs[:, : len(feat_names)]
        feat_values = features_df.to_numpy(dtype=np.float64)

        per_item_contribs: list[list[FeatureContribution]] = []
        for row_idx in range(n_cand):
            row_shap = feat_contribs[row_idx]
            top_feat_idxs = np.argsort(-np.abs(row_shap))[:top_contrib_k]
            row_items: list[FeatureContribution] = []
            for f_idx in top_feat_idxs:
                raw_val = float(feat_values[row_idx, f_idx])
                clean_val: float | None = None if not np.isfinite(raw_val) else raw_val
                row_items.append(
                    FeatureContribution(
                        feature_name=feat_names[int(f_idx)],
                        value=clean_val,
                        shap_value=float(row_shap[int(f_idx)]),
                    )
                )
            per_item_contribs.append(row_items)

        return stage2_scores, per_item_contribs

    def recommend(
        self,
        history_item_idxs: Sequence[int] = (),
        query_text: str | None = None,
        reference_image: Image.Image | np.ndarray | bytes | None = None,
        user_idx: int | None = None,
        top_k: int = 10,
        xray_top_k: int = 20,
        stage1_top_k: int | None = None,
        exclude_history: bool = True,
    ) -> RecommendationResponse:
        """Run full Stage 1 retrieval + Stage 2 reranking + TreeSHAP X-Ray + 2D trajectory."""
        t_start = time.perf_counter()

        clean_history = tuple(
            int(idx) for idx in history_item_idxs if 0 <= int(idx) < self.num_items
        )
        k_stage1 = min(self.num_items, stage1_top_k or self.faiss_top_k)

        # ---- Stage 1: Query/Image Encoding + User Vector + Hybrid FAISS Retrieval ----
        t_s1_start = time.perf_counter()
        clean_query = query_text.strip() if query_text is not None else ""
        has_text_query = bool(clean_query)
        query_emb = self._encode_query_signal(query_text, reference_image)
        match_details: QueryMatchDetails | None = None

        if len(clean_history) == 0 and query_emb is None:
            # Cold-start browse fallback: surface most popular catalog items
            pop_order = np.argsort(-self.catalog_df["rating_count_s1"].to_numpy(dtype=np.int64))
            cand_idxs = pop_order[:k_stage1].astype(np.int64)
            cand_scores = np.linspace(1.0, 0.1, num=len(cand_idxs), dtype=np.float32)
            u_vec = np.zeros(self.embedding_dim, dtype=np.float32)
        else:
            u_vec = compute_user_vector(
                item_fused_emb=self.item_fused_emb,
                history_item_idxs=clean_history,
                query_embedding=query_emb,
                decay=self.decay,
                query_beta=self.query_beta,
            )
            exclude_set = set(clean_history) if exclude_history else None
            if has_text_query:
                match_details = self._query_index.score_details(clean_query)
                if match_details.has_lexical_match:
                    pool_k = min(self.num_items, max(k_stage1, 200))
                    faiss_idxs, _ = self._faiss_search(u_vec, k=pool_k, exclude_idxs=exclude_set)
                    lex_idxs, _, _ = self._query_index.search(
                        clean_query, top_k=pool_k, exclude_items=exclude_set
                    )
                    merged_idxs = np.unique(np.concatenate([faiss_idxs, lex_idxs])).astype(np.int64)
                    if len(merged_idxs) > 0:
                        dense_s = (self.item_fused_emb[merged_idxs] @ u_vec).astype(np.float32)
                        max_lex = float(np.max(match_details.lexical_scores))
                        lex_norm = (
                            match_details.lexical_scores[merged_idxs] / max(max_lex, 1e-6)
                        ).astype(np.float32)
                        align_norm = (
                            np.clip(match_details.alignment_scores[merged_idxs], -3.2, 2.5) / 2.5
                        ).astype(np.float32)
                        hybrid_scores = (
                            0.45 * dense_s + 0.35 * lex_norm + 0.30 * align_norm
                        ).astype(np.float32)
                        order_s1 = np.argsort(-hybrid_scores, kind="stable")[:k_stage1]
                        cand_idxs = merged_idxs[order_s1]
                        cand_scores = hybrid_scores[order_s1]
                    else:
                        cand_idxs = np.empty(0, dtype=np.int64)
                        cand_scores = np.empty(0, dtype=np.float32)
                else:
                    cand_idxs, cand_scores = self._faiss_search(
                        u_vec, k=k_stage1, exclude_idxs=exclude_set
                    )
            else:
                cand_idxs, cand_scores = self._faiss_search(
                    u_vec, k=k_stage1, exclude_idxs=exclude_set
                )
        stage1_latency_ms = (time.perf_counter() - t_s1_start) * 1000.0

        # ---- Stage 2 Feature Extraction ----
        t_feat_start = time.perf_counter()
        user_ctx = UserContext(
            user_idx=user_idx,
            history_item_idxs=clean_history,
            u_vec=u_vec,
            query_text=query_text,
            query_embedding=query_emb,
        )
        features_df = self.feature_extractor.extract(
            user_ctx=user_ctx,
            candidates=CandidateBatch(item_idxs=cand_idxs, stage1_scores=cand_scores),
        )
        feature_latency_ms = (time.perf_counter() - t_feat_start) * 1000.0

        # ---- Stage 2 LightGBM Reranking & TreeSHAP (respecting guards) ----
        t_s2_start = time.perf_counter()
        if self.booster is None:
            stage2_scores = cand_scores.astype(np.float32)
            per_item_contribs = [[] for _ in range(len(cand_idxs))]
            stage2_latency_ms = 0.0
        elif has_text_query:
            stage2_scores, per_item_contribs = score_stage2_with_query(
                features_df=features_df,
                stage1_scores=cand_scores,
                cand_idxs=cand_idxs,
                query_text=clean_query,
                query_index=self._query_index,
                history_len=len(clean_history),
                booster=self.booster,
                top_contrib_k=3,
                match_details=match_details,
            )
            stage2_latency_ms = (time.perf_counter() - t_s2_start) * 1000.0
        else:
            stage2_scores, per_item_contribs = self._compute_stage2_and_shap(
                features_df=features_df,
                stage1_scores=cand_scores,
                top_contrib_k=3,
            )
            stage2_latency_ms = (time.perf_counter() - t_s2_start) * 1000.0

        # ---- Assemble ranked XRayCandidate list ----
        order = np.argsort(-stage2_scores, kind="stable")
        max_xray = min(len(order), max(top_k, xray_top_k))
        xray_candidates: list[XRayCandidate] = []

        for s2_pos, orig_pos in enumerate(order[:max_xray]):
            item_idx = int(cand_idxs[orig_pos])
            s1_rank = int(orig_pos) + 1
            s2_rank = s2_pos + 1
            xray_candidates.append(
                XRayCandidate(
                    item_idx=item_idx,
                    parent_asin=self._parent_asins[item_idx],
                    title=self._titles[item_idx],
                    brand=self._brands[item_idx],
                    category_l2=self._cat_l2s[item_idx],
                    category_l3=self._cat_l3s[item_idx],
                    price=float(self._prices[item_idx]),
                    image_url=self._image_urls[item_idx],
                    stage1_rank=s1_rank,
                    stage2_rank=s2_rank,
                    rank_delta=s1_rank - s2_rank,
                    stage1_score=float(cand_scores[orig_pos]),
                    stage2_score=float(stage2_scores[orig_pos]),
                    is_cold_test=bool(self._is_cold[item_idx]),
                    is_long_tail=bool(self._is_tail[item_idx]),
                    top_contributions=per_item_contribs[orig_pos],
                )
            )

        trajectory = self._build_trajectory(
            history=clean_history,
            query_emb=query_emb,
            query_text=query_text,
            has_image=reference_image is not None,
            final_idxs=cand_idxs,
            final_scores=cand_scores,
        )

        total_latency_ms = (time.perf_counter() - t_start) * 1000.0
        return RecommendationResponse(
            recommendations=xray_candidates[:top_k],
            xray_candidates=xray_candidates,
            user_2d_trajectory=trajectory,
            stage1_latency_ms=round(stage1_latency_ms, 3),
            feature_latency_ms=round(feature_latency_ms, 3),
            stage2_latency_ms=round(stage2_latency_ms, 3),
            total_latency_ms=round(total_latency_ms, 3),
        )

    def get_item_pil_image(self, item_idx: int) -> Image.Image:
        """Decode an item's RGB thumbnail from ``catalog.parquet``."""
        raw_bytes = self.catalog_df["image_bytes"].iloc[int(item_idx)]
        with Image.open(io.BytesIO(raw_bytes)) as img:
            return img.convert("RGB")
