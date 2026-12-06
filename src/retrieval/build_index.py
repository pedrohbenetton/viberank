"""Stage 1 fused embedding builder, alpha tuning on val, FAISS IndexFlatIP, and UMAP 2D.

Supports both:
- Precomputed embeddings mode (pure CPU NumPy/FAISS/UMAP, works on ``tiny_stub``)
- Model-inference mode (lazy-imports ``torch``/``transformers`` via ``train_siglip2``)
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import pandas as pd

from src.contracts import (
    UMAP_2D_REQUIRED_COLUMNS,
    ProjectConfig,
    compute_user_vector,
    l2_normalize,
    load_config,
    validate_catalog_df,
    validate_embeddings_alignment,
    validate_interactions_df,
)

DEFAULT_ALPHA_GRID: tuple[float, ...] = (0.0, 0.15, 0.30, 0.45, 0.55, 0.70, 0.85, 1.0)


def fuse_embeddings(
    item_img: np.ndarray,
    item_txt: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """Compute ``L2Norm(alpha * item_img + (1 - alpha) * item_txt)`` in float32."""
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"fusion alpha must be in [0, 1], got {alpha}")
    img = np.asarray(item_img, dtype=np.float32)
    txt = np.asarray(item_txt, dtype=np.float32)
    if img.shape != txt.shape:
        raise ValueError(f"Embedding shape mismatch: item_img={img.shape}, item_txt={txt.shape}")
    return l2_normalize(float(alpha) * img + (1.0 - float(alpha)) * txt)


def _dcg_at_k(relevances: np.ndarray) -> float:
    if len(relevances) == 0:
        return 0.0
    discounts = np.log2(np.arange(2, len(relevances) + 2, dtype=np.float64))
    return float(np.sum(relevances / discounts))


def _evaluate_fused_on_val(
    item_fused: np.ndarray,
    val_queries: list[tuple[tuple[int, ...], set[int]]],
    decay: float,
    ks: tuple[int, int] = (10, 50),
) -> dict[str, float]:
    """Evaluate Recall@K and NDCG@10 on out-of-time ``val`` user queries."""
    k_small, k_large = ks
    dim = int(item_fused.shape[1])
    index = faiss.IndexFlatIP(dim)
    index.add(item_fused)

    user_vecs = np.vstack(
        [compute_user_vector(item_fused, hist, decay=decay) for hist, _ in val_queries]
    ).astype(np.float32)

    max_hist = max(len(hist) for hist, _ in val_queries)
    search_k = min(item_fused.shape[0], k_large + max_hist)
    _, raw_idxs = index.search(user_vecs, search_k)

    ndcgs: list[float] = []
    recalls_small: list[float] = []
    recalls_large: list[float] = []

    for row_idx, (hist, positives) in enumerate(val_queries):
        seen = set(hist)
        ranked: list[int] = []
        for cand in raw_idxs[row_idx]:
            c_int = int(cand)
            if c_int < 0 or c_int in seen:
                continue
            ranked.append(c_int)
            if len(ranked) >= k_large:
                break

        top_small = ranked[:k_small]
        hits_small = sum(1 for item in top_small if item in positives)
        hits_large = sum(1 for item in ranked if item in positives)
        n_pos = len(positives)

        recalls_small.append(hits_small / n_pos)
        recalls_large.append(hits_large / n_pos)

        rel = np.array([1.0 if item in positives else 0.0 for item in top_small], dtype=np.float64)
        ideal_len = min(n_pos, k_small)
        ideal = np.ones(ideal_len, dtype=np.float64)
        idcg = _dcg_at_k(ideal)
        ndcgs.append(_dcg_at_k(rel) / idcg if idcg > 0.0 else 0.0)

    return {
        "ndcg_at_10": float(np.mean(ndcgs)),
        "recall_at_10": float(np.mean(recalls_small)),
        "recall_at_50": float(np.mean(recalls_large)),
    }


def tune_fusion_alpha_on_val(
    item_img: np.ndarray,
    item_txt: np.ndarray,
    interactions_df: pd.DataFrame,
    decay: float = 0.75,
    default_alpha: float = 0.55,
    alpha_grid: Sequence[float] = DEFAULT_ALPHA_GRID,
) -> tuple[float, list[dict[str, float]]]:
    """Grid-search multimodal fusion ``alpha`` strictly on ``val`` (history <= ``train_s2``)."""
    hist_df = interactions_df.loc[
        interactions_df["split"].isin(("train_s1", "train_s2"))
    ].sort_values(["user_idx", "timestamp", "item_idx"], kind="mergesort")
    val_df = interactions_df.loc[interactions_df["split"] == "val"]

    hist_map: dict[int, tuple[int, ...]] = {}
    for user_idx, group in hist_df.groupby("user_idx", sort=False):
        hist_map[int(user_idx)] = tuple(int(x) for x in group["item_idx"].tolist())

    val_queries: list[tuple[tuple[int, ...], set[int]]] = []
    for user_idx, group in val_df.groupby("user_idx", sort=True):
        hist = hist_map.get(int(user_idx), ())
        if not hist:
            continue
        positives = {int(x) for x in group["item_idx"].tolist()}
        if positives:
            val_queries.append((hist, positives))

    if not val_queries:
        return float(default_alpha), []

    results: list[dict[str, float]] = []
    for alpha in alpha_grid:
        fused = fuse_embeddings(item_img, item_txt, float(alpha))
        metrics = _evaluate_fused_on_val(fused, val_queries, decay=decay)
        results.append({"alpha": float(alpha), **metrics})

    best_row = max(
        results,
        key=lambda r: (
            round(r["ndcg_at_10"], 8),
            round(r["recall_at_50"], 8),
            -abs(r["alpha"] - float(default_alpha)),
        ),
    )
    return float(best_row["alpha"]), results


def build_faiss_index(item_fused: np.ndarray) -> faiss.IndexFlatIP:
    """Build an exact inner-product ``faiss.IndexFlatIP`` over normalized embeddings."""
    arr = np.ascontiguousarray(item_fused, dtype=np.float32)
    index = faiss.IndexFlatIP(int(arr.shape[1]))
    index.add(arr)
    return index


def build_umap_2d(
    item_fused: np.ndarray,
    catalog_df: pd.DataFrame,
    seed: int = 42,
    n_neighbors: int = 15,
    min_dist: float = 0.15,
) -> pd.DataFrame:
    """Project catalog embeddings to 2D via UMAP and validate ``UMAP_2D_REQUIRED_COLUMNS``."""
    n_items = len(catalog_df)
    if n_items <= 3:
        coords = np.zeros((n_items, 2), dtype=np.float32)
        if n_items > 1:
            coords[:, 0] = np.linspace(-1.0, 1.0, n_items, dtype=np.float32)
    else:
        import umap

        safe_neighbors = min(n_neighbors, max(2, n_items - 1))
        reducer = umap.UMAP(
            n_components=2,
            n_neighbors=safe_neighbors,
            min_dist=min_dist,
            metric="cosine",
            random_state=seed,
        )
        coords = np.asarray(reducer.fit_transform(item_fused), dtype=np.float32)

    return pd.DataFrame(
        {
            "item_idx": catalog_df["item_idx"].to_numpy(dtype=np.int32),
            "x": coords[:, 0].astype(np.float32),
            "y": coords[:, 1].astype(np.float32),
            "cluster_label": catalog_df["category_l2"].astype(str),
        },
        columns=list(UMAP_2D_REQUIRED_COLUMNS),
    )


def build_index_from_embeddings(
    cfg: ProjectConfig,
    catalog_df: pd.DataFrame,
    interactions_df: pd.DataFrame,
    item_img: np.ndarray,
    item_txt: np.ndarray,
    run_name: str,
    output_dir: Path | None = None,
    tune_alpha: bool = True,
    fixed_alpha: float | None = None,
    alpha_grid: Sequence[float] = DEFAULT_ALPHA_GRID,
    skip_umap: bool = False,
) -> dict[str, Any]:
    """Fuse embeddings, validate alignment, build FAISS + optional UMAP 2D, and persist."""
    validate_catalog_df(catalog_df)
    num_items = len(catalog_df)
    validate_interactions_df(interactions_df, num_items=num_items)

    item_img = l2_normalize(np.asarray(item_img, dtype=np.float32))
    item_txt = l2_normalize(np.asarray(item_txt, dtype=np.float32))

    if fixed_alpha is not None:
        chosen_alpha = float(fixed_alpha)
        tuning_history: list[dict[str, float]] = []
    elif tune_alpha:
        chosen_alpha, tuning_history = tune_fusion_alpha_on_val(
            item_img=item_img,
            item_txt=item_txt,
            interactions_df=interactions_df,
            decay=cfg.stage1.inference_history_decay,
            default_alpha=cfg.stage1.fusion_alpha_default,
            alpha_grid=alpha_grid,
        )
    else:
        chosen_alpha = float(cfg.stage1.fusion_alpha_default)
        tuning_history = []

    item_fused = fuse_embeddings(item_img, item_txt, chosen_alpha)
    validate_embeddings_alignment(
        item_img=item_img,
        item_txt=item_txt,
        item_fused=item_fused,
        num_items=num_items,
        embedding_dim=cfg.stage1.embedding_dim,
    )

    index = build_faiss_index(item_fused)
    umap_df = (
        None
        if skip_umap
        else build_umap_2d(item_fused=item_fused, catalog_df=catalog_df, seed=cfg.seed)
    )

    target_dir = output_dir or cfg.paths.embeddings_dir(run_name)
    target_dir.mkdir(parents=True, exist_ok=True)

    img_path = target_dir / "item_img.npy"
    txt_path = target_dir / "item_txt.npy"
    fused_path = target_dir / "item_fused.npy"
    faiss_path = target_dir / "faiss.index"
    umap_path = target_dir / "umap_2d.parquet"
    meta_path = target_dir / "index_meta.json"

    np.save(img_path, item_img)
    np.save(txt_path, item_txt)
    np.save(fused_path, item_fused)
    faiss.write_index(index, str(faiss_path))
    if umap_df is not None:
        umap_df.to_parquet(umap_path, index=False)

    meta = {
        "run_name": run_name,
        "num_items": num_items,
        "embedding_dim": cfg.stage1.embedding_dim,
        "best_alpha": chosen_alpha,
        "tune_alpha": bool(tune_alpha and fixed_alpha is None),
        "tuning_results": tuning_history,
    }
    with meta_path.open("w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)

    return {
        **meta,
        "output_dir": str(target_dir),
        "faiss_ntotal": int(index.ntotal),
        "umap_rows": 0 if umap_df is None else int(len(umap_df)),
    }


def build_index_from_config(
    cfg: ProjectConfig,
    run_name: str = "tiny_stub",
    source_dir: Path | None = None,
    source_run_name: str | None = None,
    model_name_or_path: str | Path | None = None,
    output_dir: Path | None = None,
    tune_alpha: bool = True,
    fixed_alpha: float | None = None,
    batch_size: int = 64,
    skip_umap: bool = False,
) -> dict[str, Any]:
    """Build Stage 1 index from either precomputed ``item_{img,txt}.npy`` or a HF/SigLIP2 model."""
    paths = cfg.paths
    catalog_df = pd.read_parquet(paths.catalog_path)
    interactions_df = pd.read_parquet(paths.interactions_path)

    if model_name_or_path is not None:
        from src.retrieval.train_siglip2 import extract_siglip2_embeddings

        item_img, item_txt = extract_siglip2_embeddings(
            catalog_df=catalog_df,
            model_name_or_path=model_name_or_path,
            batch_size=batch_size,
        )
    else:
        emb_dir = source_dir or paths.embeddings_dir(source_run_name or run_name)
        img_file = emb_dir / "item_img.npy"
        txt_file = emb_dir / "item_txt.npy"
        if not img_file.exists() or not txt_file.exists():
            raise FileNotFoundError(
                f"Expected precomputed item_img.npy and item_txt.npy in {emb_dir}"
            )
        item_img = np.load(img_file)
        item_txt = np.load(txt_file)

    return build_index_from_embeddings(
        cfg=cfg,
        catalog_df=catalog_df,
        interactions_df=interactions_df,
        item_img=item_img,
        item_txt=item_txt,
        run_name=run_name,
        output_dir=output_dir,
        tune_alpha=tune_alpha,
        fixed_alpha=fixed_alpha,
        skip_umap=skip_umap,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fuse Stage 1 embeddings (with val alpha tuning), build FAISS & UMAP 2D."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/tiny.yaml"))
    parser.add_argument("--run-name", type=str, default="tiny_stub")
    parser.add_argument("--source-run-name", type=str, default=None)
    parser.add_argument("--source-dir", type=Path, default=None)
    parser.add_argument("--model-path", type=str, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--fixed-alpha", type=float, default=None)
    parser.add_argument("--no-tune-alpha", action="store_true", default=False)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--skip-umap", action="store_true", default=False)
    args = parser.parse_args()

    cfg = load_config(args.config)
    result = build_index_from_config(
        cfg=cfg,
        run_name=args.run_name,
        source_dir=args.source_dir,
        source_run_name=args.source_run_name,
        model_name_or_path=args.model_path,
        output_dir=args.output_dir,
        tune_alpha=not args.no_tune_alpha,
        fixed_alpha=args.fixed_alpha,
        batch_size=args.batch_size,
        skip_umap=args.skip_umap,
    )
    print(
        f"Built index '{result['run_name']}': ntotal={result['faiss_ntotal']}, "
        f"best_alpha={result['best_alpha']:.2f}, dir={result['output_dir']}"
    )


if __name__ == "__main__":
    main()
