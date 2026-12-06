"""Zero-shot Vision-Language Model extractors and retrieval evaluators (SigLIP 2 & Marqo).

All heavy GPU/HF dependencies (``torch``, ``transformers``, ``open_clip``) are strictly
lazy-imported inside extractor methods so this module imports cleanly on CPU-only
environments and can be tested using precomputed embeddings.
"""

from __future__ import annotations

import importlib.util
import io
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from PIL import Image

from src.contracts import (
    compute_user_vector,
    l2_normalize,
    validate_catalog_df,
    validate_embeddings_alignment,
)
from src.eval.metrics import top_k_from_scores

SIGLIP2_MODEL_ID = "google/siglip2-base-patch16-224"
MARQO_FASHIONSIGLIP_MODEL_ID = "Marqo/marqo-fashionSigLIP"


def has_vlm_dependencies(backend: Literal["siglip2", "marqo"] = "siglip2") -> bool:
    """Check whether optional GPU/VLM packages are installed without importing them."""
    if importlib.util.find_spec("torch") is None:
        return False
    if backend == "siglip2":
        return importlib.util.find_spec("transformers") is not None
    if backend == "marqo":
        return importlib.util.find_spec("open_clip") is not None
    return False


def format_item_text(title: str, brand: str, category_l2: str, category_l3: str) -> str:
    """Format canonical item text prompt for zero-shot VLM encoding."""
    return f"{title}. Brand: {brand}. Category: {category_l2} > {category_l3}."


def _coerce_pil_image(item: Image.Image | bytes | bytearray) -> Image.Image:
    if isinstance(item, Image.Image):
        return item.convert("RGB")
    with Image.open(io.BytesIO(bytes(item))) as img:
        return img.convert("RGB")


def _extract_feature_tensor(output: Any) -> Any:
    if hasattr(output, "pooler_output") and output.pooler_output is not None:
        return output.pooler_output
    if hasattr(output, "image_embeds") and output.image_embeds is not None:
        return output.image_embeds
    if hasattr(output, "text_embeds") and output.text_embeds is not None:
        return output.text_embeds
    return output


class _BaseLazyVLMExtractor:
    """Shared batched extraction & fusion logic for lazy-loaded VLM towers."""

    def __init__(self, model_id: str, device: str | None = None, batch_size: int = 32) -> None:
        self.model_id = model_id
        self.requested_device = device
        self.batch_size = max(1, int(batch_size))
        self._device: str | None = None
        self._model: Any = None
        self._processor: Any = None
        self._tokenizer: Any = None

    def _resolve_device(self, torch_mod: Any) -> str:
        if self._device is not None:
            return self._device
        if self.requested_device is not None:
            self._device = self.requested_device
        elif torch_mod.cuda.is_available():
            self._device = "cuda"
        else:
            self._device = "cpu"
        return self._device

    def load(self) -> None:  # pragma: no cover - requires GPU/HF deps
        raise NotImplementedError

    def encode_images(
        self, images: Sequence[Image.Image | bytes | bytearray]
    ) -> np.ndarray:  # pragma: no cover - requires GPU/HF deps
        raise NotImplementedError

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def extract_catalog_embeddings(
        self,
        catalog_df: pd.DataFrame,
        alpha: float = 0.55,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Extract L2-normalized ``(item_img, item_txt, item_fused)`` matrices."""
        validate_catalog_df(catalog_df)
        texts = [
            format_item_text(
                str(row.title),
                str(row.brand),
                str(row.category_l2),
                str(row.category_l3),
            )
            for row in catalog_df.itertuples(index=False)
        ]
        images = catalog_df["image_bytes"].tolist()

        item_img = l2_normalize(self.encode_images(images))
        item_txt = l2_normalize(self.encode_texts(texts))
        item_fused = l2_normalize(float(alpha) * item_img + (1.0 - float(alpha)) * item_txt)

        validate_embeddings_alignment(
            item_img,
            item_txt,
            item_fused,
            num_items=len(catalog_df),
            embedding_dim=int(item_fused.shape[1]),
        )
        return item_img, item_txt, item_fused


class SigLIP2Extractor(_BaseLazyVLMExtractor):
    """Lazy-loaded ``google/siglip2-base-patch16-224`` zero-shot extractor."""

    def __init__(
        self,
        model_id: str = SIGLIP2_MODEL_ID,
        device: str | None = None,
        batch_size: int = 32,
    ) -> None:
        super().__init__(model_id=model_id, device=device, batch_size=batch_size)

    def load(self) -> None:  # pragma: no cover - requires torch/transformers
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoModel, AutoProcessor
        except ImportError as exc:
            raise ImportError(
                "SigLIP2Extractor requires optional [train] dependencies (`torch`, `transformers`)."
            ) from exc

        dev = self._resolve_device(torch)
        self._processor = AutoProcessor.from_pretrained(self.model_id)
        self._model = AutoModel.from_pretrained(self.model_id).to(dev)
        self._model.eval()

    def encode_images(
        self, images: Sequence[Image.Image | bytes | bytearray]
    ) -> np.ndarray:  # pragma: no cover - requires torch/transformers
        if len(images) == 0:
            return np.empty((0, 0), dtype=np.float32)
        self.load()
        import torch

        dev = self._resolve_device(torch)
        chunks: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(images), self.batch_size):
                batch_imgs = [
                    _coerce_pil_image(img) for img in images[start : start + self.batch_size]
                ]
                inputs = self._processor(images=batch_imgs, return_tensors="pt").to(dev)
                feats = _extract_feature_tensor(self._model.get_image_features(**inputs))
                chunks.append(feats.detach().cpu().numpy().astype(np.float32))
        return l2_normalize(np.vstack(chunks))

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:  # pragma: no cover
        if len(texts) == 0:
            return np.empty((0, 0), dtype=np.float32)
        self.load()
        import torch

        dev = self._resolve_device(torch)
        chunks: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(texts), self.batch_size):
                batch_txt = list(texts[start : start + self.batch_size])
                inputs = self._processor(
                    text=batch_txt,
                    padding="max_length",
                    max_length=64,
                    truncation=True,
                    return_tensors="pt",
                ).to(dev)
                feats = _extract_feature_tensor(self._model.get_text_features(**inputs))
                chunks.append(feats.detach().cpu().numpy().astype(np.float32))
        return l2_normalize(np.vstack(chunks))


class MarqoFashionSigLIPExtractor(_BaseLazyVLMExtractor):
    """Lazy-loaded ``Marqo/marqo-fashionSigLIP`` open_clip zero-shot extractor."""

    def __init__(
        self,
        model_id: str = MARQO_FASHIONSIGLIP_MODEL_ID,
        device: str | None = None,
        batch_size: int = 32,
    ) -> None:
        super().__init__(model_id=model_id, device=device, batch_size=batch_size)

    def load(self) -> None:  # pragma: no cover - requires torch/open_clip
        if self._model is not None:
            return
        try:
            import open_clip
            import torch
        except ImportError as exc:
            raise ImportError(
                "MarqoFashionSigLIPExtractor requires optional [train] dependencies "
                "(`torch`, `open_clip_torch`)."
            ) from exc

        dev = self._resolve_device(torch)
        hub_id = self.model_id if self.model_id.startswith("hf-hub:") else f"hf-hub:{self.model_id}"
        model, _, preprocess = open_clip.create_model_and_transforms(hub_id)
        self._model = model.to(dev)
        self._model.eval()
        self._processor = preprocess
        self._tokenizer = open_clip.get_tokenizer(hub_id)

    def encode_images(
        self, images: Sequence[Image.Image | bytes | bytearray]
    ) -> np.ndarray:  # pragma: no cover - requires torch/open_clip
        if len(images) == 0:
            return np.empty((0, 0), dtype=np.float32)
        self.load()
        import torch

        dev = self._resolve_device(torch)
        chunks: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(images), self.batch_size):
                batch_tensors = torch.stack(
                    [
                        self._processor(_coerce_pil_image(img))
                        for img in images[start : start + self.batch_size]
                    ]
                ).to(dev)
                feats = self._model.encode_image(batch_tensors)
                chunks.append(feats.detach().cpu().numpy().astype(np.float32))
        return l2_normalize(np.vstack(chunks))

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:  # pragma: no cover
        if len(texts) == 0:
            return np.empty((0, 0), dtype=np.float32)
        self.load()
        import torch

        dev = self._resolve_device(torch)
        chunks: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(texts), self.batch_size):
                batch_txt = list(texts[start : start + self.batch_size])
                tokens = self._tokenizer(batch_txt).to(dev)
                feats = self._model.encode_text(tokens)
                chunks.append(feats.detach().cpu().numpy().astype(np.float32))
        return l2_normalize(np.vstack(chunks))


class ZeroShotVLMBaseline:
    """Zero-shot VLM retriever supporting both precomputed embeddings and live extractors."""

    def __init__(
        self,
        name: str = "siglip2_zeroshot",
        extractor: _BaseLazyVLMExtractor | None = None,
        text_encoder: Callable[[Sequence[str]], np.ndarray] | None = None,
        alpha: float = 0.55,
        history_decay: float = 0.75,
        query_beta: float = 0.60,
        allow_missing_query_encoder: bool = True,
    ) -> None:
        self.name = name
        self.extractor = extractor
        self.text_encoder = text_encoder
        self.alpha = float(alpha)
        self.history_decay = float(history_decay)
        self.query_beta = float(query_beta)
        self.allow_missing_query_encoder = allow_missing_query_encoder

        self.num_items: int = 0
        self.embedding_dim: int = 0
        self._item_img: np.ndarray | None = None
        self._item_txt: np.ndarray | None = None
        self._item_fused: np.ndarray | None = None
        self._query_cache: dict[str, np.ndarray] = {}

    def fit(
        self,
        catalog_df: pd.DataFrame,
        interactions_df: pd.DataFrame | None = None,
        *,
        item_img_emb: np.ndarray | None = None,
        item_txt_emb: np.ndarray | None = None,
        item_fused_emb: np.ndarray | None = None,
        embeddings_dir: str | Path | None = None,
        precomputed_query_embeddings: dict[str, np.ndarray] | None = None,
    ) -> ZeroShotVLMBaseline:
        """Load precomputed embeddings or extract them with the configured VLM extractor."""
        del interactions_df  # Zero-shot VLM does not train on interaction splits.
        validate_catalog_df(catalog_df)
        num_items = len(catalog_df)

        if embeddings_dir is not None:
            emb_path = Path(embeddings_dir)
            item_img_emb = np.load(emb_path / "item_img.npy")
            item_txt_emb = np.load(emb_path / "item_txt.npy")
            fused_path = emb_path / "item_fused.npy"
            if fused_path.exists():
                item_fused_emb = np.load(fused_path)

        if item_img_emb is not None and item_txt_emb is not None:
            img = np.asarray(item_img_emb, dtype=np.float32)
            txt = np.asarray(item_txt_emb, dtype=np.float32)
            if item_fused_emb is not None:
                fused = np.asarray(item_fused_emb, dtype=np.float32)
            else:
                fused = l2_normalize(self.alpha * img + (1.0 - self.alpha) * txt)
        elif self.extractor is not None:
            img, txt, fused = self.extractor.extract_catalog_embeddings(
                catalog_df=catalog_df, alpha=self.alpha
            )
        else:
            raise ValueError(
                "ZeroShotVLMBaseline.fit requires precomputed embeddings, `embeddings_dir`, "
                "or an `extractor`."
            )

        emb_dim = int(fused.shape[1])
        validate_embeddings_alignment(
            img, txt, fused, num_items=num_items, embedding_dim=emb_dim
        )

        self.num_items = num_items
        self.embedding_dim = emb_dim
        self._item_img = img
        self._item_txt = txt
        self._item_fused = fused
        self._query_cache = {}
        if precomputed_query_embeddings:
            for q_text, vec in precomputed_query_embeddings.items():
                self._query_cache[str(q_text)] = l2_normalize(
                    np.asarray(vec, dtype=np.float32)
                )
        return self

    def encode_query(self, query_text: str) -> np.ndarray | None:
        """Encode a text query using cache, custom ``text_encoder``, or ``extractor``."""
        if query_text in self._query_cache:
            return self._query_cache[query_text]

        if self.text_encoder is not None:
            encoded = l2_normalize(
                np.asarray(self.text_encoder([query_text])[0], dtype=np.float32)
            )
            self._query_cache[query_text] = encoded
            return encoded

        if self.extractor is not None:
            encoded = l2_normalize(
                np.asarray(self.extractor.encode_texts([query_text])[0], dtype=np.float32)
            )
            self._query_cache[query_text] = encoded
            return encoded

        if self.allow_missing_query_encoder:
            return None
        raise RuntimeError(
            f"{self.name} cannot encode text query '{query_text}' without a text encoder."
        )

    def score_all(
        self,
        user_idx: int | None = None,
        history_item_idxs: Sequence[int] = (),
        query_text: str | None = None,
    ) -> np.ndarray:
        """Score all catalog items via cosine similarity against the fused user vector."""
        del user_idx
        if self._item_fused is None:
            raise RuntimeError("ZeroShotVLMBaseline must be fitted before scoring.")

        q_emb = self.encode_query(query_text) if query_text else None
        if len(history_item_idxs) == 0 and q_emb is None:
            return np.zeros(self.num_items, dtype=np.float32)

        u_vec = compute_user_vector(
            item_fused_emb=self._item_fused,
            history_item_idxs=history_item_idxs,
            query_embedding=q_emb,
            decay=self.history_decay,
            query_beta=self.query_beta,
        )
        if float(np.linalg.norm(u_vec)) < 1e-12:
            return np.zeros(self.num_items, dtype=np.float32)
        return (self._item_fused @ u_vec).astype(np.float32)

    def recommend(
        self,
        user_idx: int | None,
        history_item_idxs: Sequence[int],
        top_k: int = 50,
        query_text: str | None = None,
        exclude_items: set[int] | frozenset[int] | Sequence[int] | None = None,
    ) -> np.ndarray:
        """Return top-K zero-shot VLM items excluding ``exclude_items``."""
        scores = self.score_all(
            user_idx=user_idx,
            history_item_idxs=history_item_idxs,
            query_text=query_text,
        )
        return top_k_from_scores(scores, top_k=top_k, exclude_items=exclude_items)
