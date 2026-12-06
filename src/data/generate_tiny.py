"""Deterministic `--profile tiny` fixture & stub artifact generator.

Produces contract-compliant Parquet tables (`catalog`, `interactions`, `ptbr_queries`)
plus optional cluster-structured stub embeddings, FAISS index, and UMAP 2D map
for zero-credit local development and parallel track testing.
"""

from __future__ import annotations

import argparse
import io
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from src.contracts import (
    CATALOG_REQUIRED_COLUMNS,
    INTERACTIONS_REQUIRED_COLUMNS,
    SPLIT_NAMES,
    UMAP_2D_REQUIRED_COLUMNS,
    ArtifactPaths,
    ProjectConfig,
    l2_normalize,
    load_config,
    validate_catalog_df,
    validate_embeddings_alignment,
    validate_interactions_df,
    validate_no_metadata_leakage,
    validate_no_temporal_leakage,
)
from src.data.ptbr_generator import generate_ptbr_queries_for_catalog

CATEGORY_TREE: dict[str, list[str]] = {
    "Footwear": ["Running Sneakers", "Casual Sneakers", "Chelsea Boots", "Loafers"],
    "Outerwear": ["Denim Jacket", "Leather Jacket", "Trench Coat", "Puffer Jacket"],
    "Dresses": ["Midi Dress", "Maxi Dress", "Wrap Dress"],
    "Tops": ["Oxford Shirt", "Oversized Hoodie", "Linen Shirt"],
    "Accessories": ["Crossbody Bag", "Leather Belt"],
    "Activewear": ["Running Leggings", "Training Shorts"],
}

BRANDS: tuple[str, ...] = (
    "NordicThread",
    "Veloce",
    "UrbanLoom",
    "StudioMar",
    "Kinetix",
    "CasaLinho",
    "Avenue9",
    "Monolith",
    "Solstice",
    "RawDenim",
    "TerraWear",
    "AtelierV",
    "FormaFit",
    "Boreal",
    "Linea",
)

COLORS: tuple[tuple[str, tuple[int, int, int]], ...] = (
    ("Black", (28, 28, 32)),
    ("White", (238, 238, 235)),
    ("Navy", (28, 48, 82)),
    ("Olive", (90, 102, 62)),
    ("Beige", (214, 198, 172)),
    ("Camel", (184, 134, 82)),
    ("Burgundy", (118, 34, 48)),
    ("Charcoal", (68, 72, 78)),
    ("Indigo", (46, 66, 114)),
    ("Cream", (242, 234, 216)),
    ("Terracotta", (188, 96, 64)),
    ("Emerald", (34, 116, 84)),
)

MATERIALS: tuple[str, ...] = (
    "Leather",
    "Suede",
    "Linen",
    "Denim",
    "Cotton",
    "Wool",
    "Canvas",
    "Mesh",
    "Knit",
    "Satin",
)

VIBES: tuple[str, ...] = (
    "Minimalist",
    "Streetwear",
    "Vintage",
    "Tailored",
    "Boho",
    "Athleisure",
    "Classic",
    "Oversized",
    "Slim",
    "Casual",
)


def _render_fashion_thumbnail(
    color_rgb: tuple[int, int, int],
    cat_l2: str,
    item_idx: int,
    image_size: int = 224,
) -> bytes:
    """Render a valid, visually distinct 224x224 RGB JPEG fashion thumbnail."""
    bg = (246, 244, 240)
    img = Image.new("RGB", (image_size, image_size), color=bg)
    draw = ImageDraw.Draw(img)

    # Subtle framing card
    accent = tuple(max(0, min(255, c - 25)) for c in color_rgb)
    draw.rectangle([10, 10, image_size - 10, image_size - 10], outline=(218, 214, 206), width=2)

    cy = image_size // 2
    if cat_l2 == "Footwear":
        draw.rounded_rectangle(
            [42, cy - 12, 182, cy + 44], radius=18, fill=color_rgb, outline=accent, width=3
        )
        draw.rectangle([42, cy + 32, 182, cy + 48], fill=(235, 235, 232))
    elif cat_l2 == "Outerwear":
        draw.polygon(
            [
                (64, 44),
                (160, 44),
                (186, 108),
                (162, 118),
                (154, 88),
                (154, 178),
                (70, 178),
                (70, 88),
                (62, 118),
                (38, 108),
            ],
            fill=color_rgb,
            outline=accent,
        )
    elif cat_l2 == "Dresses":
        draw.polygon(
            [(84, 42), (140, 42), (132, 92), (166, 182), (58, 182), (92, 92)],
            fill=color_rgb,
            outline=accent,
        )
    elif cat_l2 == "Tops":
        draw.polygon(
            [
                (68, 52),
                (156, 52),
                (180, 96),
                (156, 108),
                (148, 86),
                (148, 172),
                (76, 172),
                (76, 86),
                (68, 108),
                (44, 96),
            ],
            fill=color_rgb,
            outline=accent,
        )
    elif cat_l2 == "Accessories":
        draw.arc([82, 44, 142, 104], start=180, end=360, fill=accent, width=6)
        draw.rounded_rectangle(
            [58, 76, 166, 168], radius=14, fill=color_rgb, outline=accent, width=3
        )
    else:  # Activewear
        draw.polygon(
            [(74, 48), (150, 48), (160, 176), (124, 176), (112, 104), (100, 176), (64, 176)],
            fill=color_rgb,
            outline=accent,
        )

    # Small item badge dot for deterministic variation
    badge_x = 24 + (item_idx % 5) * 8
    draw.ellipse([badge_x, 22, badge_x + 12, 34], fill=color_rgb)

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _build_synthetic_catalog_and_interactions(
    cfg: ProjectConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(cfg.seed)
    n_items = cfg.data.target_num_items
    n_users = cfg.data.target_num_users
    n_cold_items = max(10, int(round(n_items * cfg.data.cold_test_item_ratio)))

    cat_l2_list = list(CATEGORY_TREE.keys())
    cold_item_set = set(rng.choice(n_items, size=n_cold_items, replace=False).tolist())
    warm_item_ids = np.array([i for i in range(n_items) if i not in cold_item_set], dtype=np.int32)

    # Assign item latent clusters (used for realistic interactions & stub embeddings)
    n_clusters = len(cat_l2_list)
    item_cluster = np.zeros(n_items, dtype=np.int32)
    catalog_rows: list[dict[str, Any]] = []

    for item_idx in range(n_items):
        cluster_idx = item_idx % n_clusters
        item_cluster[item_idx] = cluster_idx
        cat_l2 = cat_l2_list[cluster_idx]
        subcats = CATEGORY_TREE[cat_l2]
        cat_l3 = subcats[int(rng.integers(0, len(subcats)))]
        brand = BRANDS[int(rng.integers(0, len(BRANDS)))]
        color_name, color_rgb = COLORS[int(rng.integers(0, len(COLORS)))]
        material = MATERIALS[int(rng.integers(0, len(MATERIALS)))]
        vibe = VIBES[int(rng.integers(0, len(VIBES)))]

        base_price = 35.0 + cluster_idx * 18.0 + float(rng.uniform(0.0, 95.0))
        price = float(np.round(base_price, 2))
        title = f"{brand} {vibe} {color_name} {material} {cat_l3}"
        parent_asin = f"B0TINY{item_idx:04d}"
        image_bytes = _render_fashion_thumbnail(
            color_rgb=color_rgb,
            cat_l2=cat_l2,
            item_idx=item_idx,
            image_size=cfg.data.image_size,
        )

        catalog_rows.append(
            {
                "item_idx": np.int32(item_idx),
                "parent_asin": parent_asin,
                "title": title,
                "brand": brand,
                "category_l2": cat_l2,
                "category_l3": cat_l3,
                "price": np.float32(price),
                "avg_rating_s1": np.float32(np.nan),
                "rating_count_s1": np.int32(0),
                "first_seen_ts_s1": np.float64(np.nan),
                "image_url": f"https://example.invalid/tiny/{parent_asin}.jpg",
                "image_bytes": image_bytes,
                "is_cold_test": bool(item_idx in cold_item_set),
                "is_long_tail": False,
            }
        )

    catalog_df = pd.DataFrame(catalog_rows, columns=list(CATALOG_REQUIRED_COLUMNS))

    # Popularity weights on warm items (Zipf-like distribution to create real head vs long-tail)
    warm_ranks = np.arange(1, len(warm_item_ids) + 1, dtype=np.float64)
    rng.shuffle(warm_ranks)
    warm_pop_weights = 1.0 / np.power(warm_ranks, 1.15)
    warm_pop_weights /= warm_pop_weights.sum()

    # Build chronological interactions in 4 strictly ordered global time windows:
    # train_s1 (70%), train_s2 (10%), val (10%), test (10%).
    user_primary_cluster = rng.integers(0, n_clusters, size=n_users)
    raw_interactions: list[dict[str, Any]] = []
    seen_pairs: set[tuple[int, int]] = set()

    # Precompute per-cluster warm item probabilities
    cluster_warm_items: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for c_idx in range(n_clusters):
        mask = item_cluster[warm_item_ids] == c_idx
        c_items = warm_item_ids[mask]
        c_weights = warm_pop_weights[mask]
        c_weights = c_weights / c_weights.sum()
        cluster_warm_items[c_idx] = (c_items, c_weights)

    base_ts = 1_640_995_200  # 2022-01-01T00:00:00Z
    step_sec = 3600

    # Generate ~18 interactions per user across timeline
    all_events: list[tuple[int, int, int, float]] = []
    ts_cursor = base_ts

    # Phase A: Warm historical events (covering train_s1, train_s2, val, and most of test)
    total_warm_target = n_users * 18
    for _ in range(total_warm_target):
        u_idx = int(rng.integers(0, n_users))
        c_idx = int(user_primary_cluster[u_idx])
        if rng.random() < 0.78:
            c_items, c_weights = cluster_warm_items[c_idx]
            i_idx = int(rng.choice(c_items, p=c_weights))
        else:
            i_idx = int(rng.choice(warm_item_ids, p=warm_pop_weights))

        if (u_idx, i_idx) in seen_pairs:
            continue
        seen_pairs.add((u_idx, i_idx))
        ts_cursor += int(rng.integers(120, step_sec))
        rating = float(rng.choice([4.0, 4.5, 5.0], p=[0.20, 0.25, 0.55]))
        all_events.append((ts_cursor, u_idx, i_idx, rating))

    # Global 4-way temporal split cutoffs
    n_warm_events = len(all_events)
    cut_s1 = int(n_warm_events * cfg.splits.train_s1)
    cut_s2 = int(n_warm_events * (cfg.splits.train_s1 + cfg.splits.train_s2))
    cut_val = int(n_warm_events * (cfg.splits.train_s1 + cfg.splits.train_s2 + cfg.splits.val))

    for idx, (ts, u_idx, i_idx, rating) in enumerate(all_events):
        if idx < cut_s1:
            split = "train_s1"
        elif idx < cut_s2:
            split = "train_s2"
        elif idx < cut_val:
            split = "val"
        else:
            split = "test"
        raw_interactions.append(
            {
                "user_idx": np.int32(u_idx),
                "item_idx": np.int32(i_idx),
                "timestamp": np.int64(ts),
                "rating": np.float32(rating),
                "split": split,
            }
        )

    # Phase B: Inject true cold-start item interactions strictly into the `test` window
    cold_arr = np.array(sorted(cold_item_set), dtype=np.int32)
    for c_item in cold_arr:
        n_hits = int(rng.integers(2, 5))
        c_idx = int(item_cluster[c_item])
        matching_users = np.where(user_primary_cluster == c_idx)[0]
        if len(matching_users) < n_hits:
            matching_users = np.arange(n_users)
        chosen_users = rng.choice(matching_users, size=n_hits, replace=False)
        for u_idx in chosen_users:
            ts_cursor += int(rng.integers(120, step_sec))
            rating = float(rng.choice([4.0, 4.5, 5.0], p=[0.20, 0.25, 0.55]))
            raw_interactions.append(
                {
                    "user_idx": np.int32(int(u_idx)),
                    "item_idx": np.int32(int(c_item)),
                    "timestamp": np.int64(ts_cursor),
                    "rating": np.float32(rating),
                    "split": "test",
                }
            )

    interactions_df = pd.DataFrame(raw_interactions, columns=list(INTERACTIONS_REQUIRED_COLUMNS))
    interactions_df = interactions_df.sort_values("timestamp").reset_index(drop=True)

    # Compute catalog train_s1-only metadata (Adjustment 2 — zero future leakage!)
    s1 = interactions_df.loc[interactions_df["split"] == "train_s1"]
    s1_agg = s1.groupby("item_idx").agg(
        rating_count_s1=("rating", "size"),
        avg_rating_s1=("rating", "mean"),
        first_seen_ts_s1=("timestamp", "min"),
    )

    counts = np.zeros(n_items, dtype=np.int32)
    avgs = np.full(n_items, np.nan, dtype=np.float32)
    first_ts = np.full(n_items, np.nan, dtype=np.float64)

    for item_idx, row in s1_agg.iterrows():
        idx = int(item_idx)
        counts[idx] = np.int32(row["rating_count_s1"])
        avgs[idx] = np.float32(row["avg_rating_s1"])
        first_ts[idx] = np.float64(row["first_seen_ts_s1"])

    catalog_df["rating_count_s1"] = counts
    catalog_df["avg_rating_s1"] = avgs
    catalog_df["first_seen_ts_s1"] = first_ts

    # Mark cold items (including any warm item that happened to get 0 hits in train_s1)
    catalog_df["is_cold_test"] = counts == 0

    # Long-tail: bottom `long_tail_quantile` (80%) of warm items by train_s1 popularity
    warm_counts = counts[counts > 0]
    if len(warm_counts) > 0:
        tail_threshold = float(np.quantile(warm_counts, cfg.data.long_tail_quantile))
        catalog_df["is_long_tail"] = (counts > 0) & (counts <= tail_threshold)
    else:
        catalog_df["is_long_tail"] = False

    validate_catalog_df(catalog_df)
    validate_interactions_df(interactions_df, num_items=n_items)
    validate_no_temporal_leakage(interactions_df)
    validate_no_metadata_leakage(catalog_df, interactions_df)
    return catalog_df, interactions_df, item_cluster


def _build_stub_embeddings_and_indices(
    cfg: ProjectConfig,
    catalog_df: pd.DataFrame,
    item_cluster: np.ndarray,
    run_name: str = "tiny_stub",
) -> None:
    """Create deterministic cluster-structured (N, D) embeddings, FAISS index, and UMAP 2D."""
    import umap

    rng = np.random.default_rng(cfg.seed + 101)
    n_items = len(catalog_df)
    dim = cfg.stage1.embedding_dim

    n_clusters = int(item_cluster.max()) + 1
    cluster_bases = rng.normal(0.0, 1.0, size=(n_clusters, dim)).astype(np.float32)
    cluster_bases = l2_normalize(cluster_bases)

    # Subcategory offsets inside each L2 cluster for fine-grained neighborhood structure
    cat_l3_codes = pd.Categorical(catalog_df["category_l3"]).codes
    n_sub = int(cat_l3_codes.max()) + 1
    sub_bases = l2_normalize(rng.normal(0.0, 1.0, size=(n_sub, dim)).astype(np.float32))

    base_vec = (
        0.65 * cluster_bases[item_cluster]
        + 0.25 * sub_bases[cat_l3_codes]
    ).astype(np.float32)

    img_noise = rng.normal(0.0, 0.15, size=(n_items, dim)).astype(np.float32)
    txt_noise = rng.normal(0.0, 0.15, size=(n_items, dim)).astype(np.float32)

    item_img = l2_normalize(base_vec + img_noise)
    item_txt = l2_normalize(base_vec + txt_noise)
    alpha = cfg.stage1.fusion_alpha_default
    item_fused = l2_normalize(alpha * item_img + (1.0 - alpha) * item_txt)

    validate_embeddings_alignment(
        item_img, item_txt, item_fused, num_items=n_items, embedding_dim=dim
    )

    paths = cfg.paths
    emb_dir = paths.embeddings_dir(run_name)
    emb_dir.mkdir(parents=True, exist_ok=True)

    np.save(paths.item_img_emb_path(run_name), item_img)
    np.save(paths.item_txt_emb_path(run_name), item_txt)
    np.save(paths.item_fused_emb_path(run_name), item_fused)

    index = faiss.IndexFlatIP(dim)
    index.add(item_fused)
    faiss.write_index(index, str(paths.faiss_index_path(run_name)))

    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=15,
        min_dist=0.15,
        metric="cosine",
        random_state=cfg.seed,
    )
    coords = reducer.fit_transform(item_fused)
    umap_df = pd.DataFrame(
        {
            "item_idx": catalog_df["item_idx"].to_numpy(dtype=np.int32),
            "x": coords[:, 0].astype(np.float32),
            "y": coords[:, 1].astype(np.float32),
            "cluster_label": catalog_df["category_l2"].astype(str),
        },
        columns=list(UMAP_2D_REQUIRED_COLUMNS),
    )
    umap_df.to_parquet(paths.umap_2d_path(run_name), index=False)


def generate_tiny_artifacts(
    config: ProjectConfig,
    with_stub_artifacts: bool = True,
    artifacts_dir_override: Path | None = None,
) -> ArtifactPaths:
    """Generate full `--profile tiny` artifacts and validate every contract."""
    if artifacts_dir_override is not None:
        config = config.model_copy(update={"artifacts_dir": artifacts_dir_override})

    paths = config.paths
    paths.root.mkdir(parents=True, exist_ok=True)

    catalog_df, interactions_df, item_cluster = _build_synthetic_catalog_and_interactions(config)
    ptbr_df = generate_ptbr_queries_for_catalog(
        catalog_df=catalog_df,
        train_n=config.ptbr_queries.train_queries,
        val_n=config.ptbr_queries.val_queries,
        test_n=config.ptbr_queries.test_queries,
        seed=config.seed,
        enforce_item_disjoint_splits=config.ptbr_queries.enforce_item_disjoint_splits,
    )

    catalog_df.to_parquet(paths.catalog_path, index=False)
    interactions_df.to_parquet(paths.interactions_path, index=False)
    ptbr_df.to_parquet(paths.ptbr_queries_path, index=False)

    if with_stub_artifacts:
        _build_stub_embeddings_and_indices(
            cfg=config,
            catalog_df=catalog_df,
            item_cluster=item_cluster,
            run_name="tiny_stub",
        )

    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate `--profile tiny` local fixtures.")
    parser.add_argument("--config", type=Path, default=Path("configs/tiny.yaml"))
    parser.add_argument(
        "--with-stub-artifacts",
        action="store_true",
        default=False,
        help="Also generate tiny_stub embeddings, FAISS index, and UMAP 2D map.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    paths = generate_tiny_artifacts(cfg, with_stub_artifacts=args.with_stub_artifacts)

    catalog_df = pd.read_parquet(paths.catalog_path)
    interactions_df = pd.read_parquet(paths.interactions_path)
    ptbr_df = pd.read_parquet(paths.ptbr_queries_path)

    split_counts = {s: int((interactions_df["split"] == s).sum()) for s in SPLIT_NAMES}
    ptbr_counts = {
        s: int((ptbr_df["split"] == s).sum()) for s in ("train", "val", "test")
    }
    print(f"Generated tiny artifacts in: {paths.root}")
    print(
        f"Catalog: {len(catalog_df)} items | "
        f"cold_test={int(catalog_df['is_cold_test'].sum())} | "
        f"long_tail={int(catalog_df['is_long_tail'].sum())}"
    )
    print(
        f"Interactions: {len(interactions_df)} rows across "
        f"{interactions_df['user_idx'].nunique()} users | splits={split_counts}"
    )
    print(f"PT-BR queries: {len(ptbr_df)} rows | splits={ptbr_counts}")
    if args.with_stub_artifacts:
        print(f"Stub embeddings/FAISS/UMAP written to: {paths.embeddings_dir('tiny_stub')}")


if __name__ == "__main__":
    main()
