"""Track A unit & integration tests for dataset curation, PT-BR queries, and Colab notebook."""

from __future__ import annotations

import ast
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.contracts import (
    CATALOG_REQUIRED_COLUMNS,
    INTERACTIONS_REQUIRED_COLUMNS,
    PTBR_QUERIES_REQUIRED_COLUMNS,
    SPLIT_NAMES,
    load_config,
    validate_catalog_df,
    validate_interactions_df,
    validate_no_metadata_leakage,
    validate_no_temporal_leakage,
    validate_ptbr_queries_df,
)
from src.data.build_dataset import (
    apply_k_core,
    curate_amazon_dataset,
    deduplicate_first_positive,
    encode_image_rgb_jpeg,
    extract_categories,
    extract_image_url,
    filter_positive_interactions,
    filter_temporal_window,
    load_amazon_reviews_raw,
    run_build_dataset,
)
from src.data.build_ptbr_queries import build_ptbr_queries, run_build_ptbr_queries


def _make_jpeg_bytes(rgb: tuple[int, int, int], size: tuple[int, int] = (64, 96)) -> bytes:
    img = Image.new("RGB", size, color=rgb)
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def _build_synthetic_amazon_raw(
    n_users: int = 24,
    n_items: int = 30,
    seed: int = 7,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create realistic synthetic Amazon-2023-like reviews & metadata DataFrames."""
    rng = np.random.default_rng(seed)

    meta_rows = []
    for i in range(n_items):
        asin = f"B0SYNTH{i:04d}"
        meta_rows.append(
            {
                "parent_asin": asin,
                "title": f"Classic Black Leather Sneaker {i}",
                "store": f"Brand{i % 5}",
                "categories": ["Clothing, Shoes & Jewelry", "Footwear", "Running Sneakers"],
                "price": f"${45 + i * 2}.99",
                "images": [{"large": f"https://img.example.invalid/{asin}.jpg"}],
                # Deliberate leaked raw metadata fields that MUST be ignored:
                "average_rating": 1.23,
                "rating_number": 99999,
            }
        )
    # Add an item with a broken image URL that should be dropped cleanly
    meta_rows.append(
        {
            "parent_asin": "B0BADIMG000",
            "title": "Broken Image Jacket",
            "store": "BadBrand",
            "categories": ["Clothing, Shoes & Jewelry", "Outerwear", "Denim Jacket"],
            "price": "$89.00",
            "images": [{"large": "https://img.example.invalid/B0BADIMG000.jpg"}],
            "average_rating": 5.0,
            "rating_number": 100,
        }
    )
    meta_df = pd.DataFrame(meta_rows)

    review_rows = []
    base_ts = 1_650_000_000
    ts_cursor = base_ts

    # Dense chronological interactions across users & items
    for step in range(450):
        u_idx = step % n_users
        # Keep the last 4 items only in the final test portion for natural cold-start coverage
        if step < 360:
            i_idx = int(rng.integers(0, n_items - 4))
        else:
            i_idx = int(rng.integers(0, n_items))
        ts_cursor += 600
        # Include some low ratings (< 4.0) and duplicate (user, item) pairs to test filtering
        rating = 2.0 if step % 15 == 0 else float(rng.choice([4.0, 4.5, 5.0]))
        review_rows.append(
            {
                "user_id": f"U{u_idx:04d}",
                "parent_asin": f"B0SYNTH{i_idx:04d}",
                "rating": rating,
                "timestamp": ts_cursor * 1000,  # millisecond epoch like Amazon 2023
            }
        )

    # Extra duplicate positive interaction at a later timestamp (must keep earliest)
    review_rows.append(
        {
            "user_id": "U0000",
            "parent_asin": "B0SYNTH0000",
            "rating": 5.0,
            "timestamp": base_ts + 100,
        }
    )
    review_rows.append(
        {
            "user_id": "U0000",
            "parent_asin": "B0SYNTH0000",
            "rating": 4.0,
            "timestamp": ts_cursor + 5000,
        }
    )

    # Interactions with bad-image item to verify bad-image drop + contiguous item_idx
    for u_idx in range(6):
        ts_cursor += 300
        review_rows.append(
            {
                "user_id": f"U{u_idx:04d}",
                "parent_asin": "B0BADIMG000",
                "rating": 5.0,
                "timestamp": ts_cursor,
            }
        )

    return pd.DataFrame(review_rows), meta_df


def test_pure_dataframe_filters_and_iterative_k_core() -> None:
    df = pd.DataFrame(
        {
            "user_id": ["u1", "u1", "u1", "u2", "u2", "u3", "u3", "u4"],
            "parent_asin": ["i1", "i1", "i2", "i1", "i2", "i1", "i2", "i3"],
            "rating": [4.0, 5.0, 4.5, 4.0, 3.0, 5.0, 4.0, 5.0],
            "timestamp": [200, 100, 300, 150, 250, 180, 220, 400],
        }
    )

    win = filter_temporal_window(df, min_ts=100, max_ts=350)
    assert len(win) == 7

    pos = filter_positive_interactions(win, min_rating_positive=4.0)
    assert (pos["rating"] >= 4.0).all()
    assert len(pos) == 6

    dedup = deduplicate_first_positive(pos)
    u1_i1 = dedup.loc[(dedup["user_id"] == "u1") & (dedup["parent_asin"] == "i1")]
    assert len(u1_i1) == 1
    assert int(u1_i1.iloc[0]["timestamp"]) == 100
    assert float(u1_i1.iloc[0]["rating"]) == 5.0

    # Iterative k-core (k=2): u2 only has i1 left (degree 1), so u2 drops cleanly
    core = apply_k_core(dedup, k=2)
    assert set(core["user_id"].unique()) == {"u1", "u3"}
    assert set(core["parent_asin"].unique()) == {"i1", "i2"}
    assert (core["user_id"].value_counts() >= 2).all()
    assert (core["parent_asin"].value_counts() >= 2).all()


def test_curate_amazon_dataset_zero_leakage_and_offline_images(tmp_path: Path) -> None:
    cfg = load_config("configs/tiny.yaml").model_copy(
        update={
            "artifacts_dir": tmp_path,
            "data": load_config("configs/tiny.yaml").data.model_copy(
                update={
                    "k_core": 3,
                    "target_num_items": 30,
                    "target_num_users": 24,
                    "cold_test_item_ratio": 0.15,
                }
            ),
            "ptbr_queries": load_config("configs/tiny.yaml").ptbr_queries.model_copy(
                update={"train_queries": 30, "val_queries": 10, "test_queries": 10}
            ),
        }
    )

    reviews_df, meta_df = _build_synthetic_amazon_raw()

    def offline_fetcher(url: str) -> bytes | None:
        if "B0BADIMG000" in url:
            return b"not-a-valid-image"
        return _make_jpeg_bytes((40, 90, 140), size=(80, 120))

    catalog_df, interactions_df = curate_amazon_dataset(
        reviews_df=reviews_df,
        meta_df=meta_df,
        cfg=cfg,
        image_fetcher=offline_fetcher,
        max_image_workers=4,
    )

    assert tuple(catalog_df.columns) == CATALOG_REQUIRED_COLUMNS
    assert tuple(interactions_df.columns) == INTERACTIONS_REQUIRED_COLUMNS
    assert "B0BADIMG000" not in set(catalog_df["parent_asin"])

    validate_catalog_df(catalog_df)
    validate_interactions_df(interactions_df, num_items=len(catalog_df))
    validate_no_temporal_leakage(interactions_df)
    validate_no_metadata_leakage(catalog_df, interactions_df)

    # All 4 splits must be populated and strictly ordered
    for split_name in SPLIT_NAMES:
        assert (interactions_df["split"] == split_name).sum() > 0

    # Cold-test items must have 0 train_s1 ratings, NaN avg/first_seen, and appear in test
    cold_df = catalog_df.loc[catalog_df["is_cold_test"]]
    assert len(cold_df) >= 1
    assert (cold_df["rating_count_s1"] == 0).all()
    assert cold_df["avg_rating_s1"].isna().all()
    assert cold_df["first_seen_ts_s1"].isna().all()
    test_items = set(interactions_df.loc[interactions_df["split"] == "test", "item_idx"].tolist())
    assert set(cold_df["item_idx"].tolist()).issubset(test_items)

    # Raw leaked metadata (average_rating=1.23, rating_number=99999) must NOT leak into catalog
    warm_df = catalog_df.loc[catalog_df["rating_count_s1"] > 0]
    assert (warm_df["avg_rating_s1"] >= 4.0).all()
    assert (warm_df["rating_count_s1"] < 99999).all()

    # Every catalog image must decode as 224x224 RGB JPEG
    for raw_bytes in catalog_df["image_bytes"]:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            assert img.mode == "RGB"
            assert img.size == (224, 224)

    # Test encode_image_rgb_jpeg error on empty bytes
    with pytest.raises(ValueError, match="Empty image bytes"):
        encode_image_rgb_jpeg(b"", image_size=224)


def test_run_build_dataset_and_ptbr_queries_end_to_end(tmp_path: Path) -> None:
    base_cfg = load_config("configs/tiny.yaml")
    cfg = base_cfg.model_copy(
        update={
            "artifacts_dir": tmp_path,
            "data": base_cfg.data.model_copy(
                update={
                    "k_core": 3,
                    "target_num_items": 30,
                    "target_num_users": 24,
                    "cold_test_item_ratio": 0.15,
                }
            ),
            "ptbr_queries": base_cfg.ptbr_queries.model_copy(
                update={"train_queries": 40, "val_queries": 12, "test_queries": 12}
            ),
        }
    )

    reviews_df, meta_df = _build_synthetic_amazon_raw()

    def offline_fetcher(url: str) -> bytes | None:
        if "B0BADIMG000" in url:
            return None
        return _make_jpeg_bytes((180, 60, 50))

    paths = run_build_dataset(
        cfg=cfg,
        reviews_df=reviews_df,
        meta_df=meta_df,
        image_fetcher=offline_fetcher,
    )
    assert paths.catalog_path.exists()
    assert paths.interactions_path.exists()

    # Default dictionary_template mode
    ptbr_path = run_build_ptbr_queries(cfg=cfg)
    assert ptbr_path.exists()
    catalog_df = pd.read_parquet(paths.catalog_path)
    ptbr_df = pd.read_parquet(ptbr_path)

    assert tuple(ptbr_df.columns) == PTBR_QUERIES_REQUIRED_COLUMNS
    validate_ptbr_queries_df(ptbr_df, num_items=len(catalog_df), enforce_item_disjoint=True)
    assert int((ptbr_df["split"] == "train").sum()) == 40
    assert int((ptbr_df["split"] == "val").sum()) == 12
    assert int((ptbr_df["split"] == "test").sum()) == 12

    # nmt_local mode with custom translator (including empty entry fallback)
    def mock_translator(batch: list[str]) -> list[str]:
        return ["" if idx == 0 else f"ptbr traducao: {text}" for idx, text in enumerate(batch)]

    nmt_df = build_ptbr_queries(
        catalog_df=catalog_df,
        cfg=cfg,
        mode_override="nmt_local",
        translator=mock_translator,
    )
    validate_ptbr_queries_df(nmt_df, num_items=len(catalog_df), enforce_item_disjoint=True)
    assert nmt_df.loc[0, "query_ptbr"] == ptbr_df.loc[0, "query_ptbr"]
    assert nmt_df.loc[1, "query_ptbr"].startswith("ptbr traducao:")

    # nmt_local fallback when translator raises
    def failing_translator(batch: list[str]) -> list[str]:
        raise RuntimeError("offline environment")

    fb_df = build_ptbr_queries(
        catalog_df=catalog_df,
        cfg=cfg,
        mode_override="nmt_local",
        translator=failing_translator,
    )
    assert fb_df["query_ptbr"].tolist() == ptbr_df["query_ptbr"].tolist()


def test_lazy_imports_and_existing_tiny_artifacts() -> None:
    # Importing build_dataset & build_ptbr_queries must not eagerly import datasets/transformers
    assert "datasets" not in sys.modules
    assert "transformers" not in sys.modules

    cfg = load_config("configs/tiny.yaml")
    paths = cfg.paths
    catalog_df = pd.read_parquet(paths.catalog_path)
    interactions_df = pd.read_parquet(paths.interactions_path)
    ptbr_df = pd.read_parquet(paths.ptbr_queries_path)

    validate_catalog_df(catalog_df)
    validate_interactions_df(interactions_df, num_items=len(catalog_df))
    validate_no_temporal_leakage(interactions_df)
    validate_no_metadata_leakage(catalog_df, interactions_df)
    validate_ptbr_queries_df(
        ptbr_df,
        num_items=len(catalog_df),
        enforce_item_disjoint=cfg.ptbr_queries.enforce_item_disjoint_splits,
    )


def test_colab_notebook_json_and_syntax_valid() -> None:
    nb_path = Path("notebooks/01_colab_build_dataset.ipynb")
    assert nb_path.exists()

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert isinstance(nb["cells"], list)
    assert len(nb["cells"]) >= 4

    code_sources: list[str] = []
    for cell in nb["cells"]:
        assert cell["cell_type"] in {"markdown", "code"}
        src = "".join(cell["source"])
        assert src.strip()
        if cell["cell_type"] == "code":
            ast.parse(src)
            code_sources.append(src)

    joined = "\n".join(code_sources)
    assert "src.data.build_dataset" in joined
    assert "src.data.build_ptbr_queries" in joined
    assert "configs/full.yaml" in joined


def test_cli_entrypoints_with_monkeypatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.data import build_dataset
    from src.data import build_ptbr_queries as ptbr_cli

    reviews_df, meta_df = _build_synthetic_amazon_raw()

    monkeypatch.setattr(
        build_dataset,
        "load_amazon_reviews_raw",
        lambda cfg, **kwargs: (reviews_df, meta_df),
    )
    monkeypatch.setattr(
        build_dataset,
        "default_http_image_fetcher",
        lambda url, timeout=10.0: None
        if "B0BADIMG000" in url
        else _make_jpeg_bytes((20, 120, 80)),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_dataset",
            "--config",
            "configs/tiny.yaml",
            "--artifacts-dir",
            str(tmp_path),
        ],
    )
    build_dataset.main()

    assert (tmp_path / "catalog.parquet").exists()
    assert (tmp_path / "interactions.parquet").exists()

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_ptbr_queries",
            "--config",
            "configs/tiny.yaml",
            "--artifacts-dir",
            str(tmp_path),
            "--mode",
            "dictionary_template",
        ],
    )
    ptbr_cli.main()
    assert (tmp_path / "ptbr_queries.parquet").exists()
    ptbr_df = pd.read_parquet(tmp_path / "ptbr_queries.parquet")
    catalog_df = pd.read_parquet(tmp_path / "catalog.parquet")
    validate_ptbr_queries_df(ptbr_df, num_items=len(catalog_df), enforce_item_disjoint=True)


def test_real_amazon_2023_metadata_and_stream_parsers(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.data import build_dataset

    # MAIN variant must take precedence over secondary PT01 angles
    meta_sample = {
        "parent_asin": "B0REAL001",
        "categories": [
            "Clothing, Shoes & Jewelry",
            "Women",
            "Shoes",
            "Outdoor",
            "Hiking Shoes",
        ],
        "images": [
            {"variant": "PT01", "large": "https://img.example.invalid/side.jpg"},
            {
                "variant": "MAIN",
                "thumb": "https://img.example.invalid/thumb.jpg",
                "large": "https://img.example.invalid/main_large.jpg",
            },
        ],
    }
    assert extract_categories(meta_sample) == ("Shoes", "Hiking Shoes")
    assert extract_image_url(meta_sample) == "https://img.example.invalid/main_large.jpg"

    csv_lines = [
        "user_id,parent_asin,rating,timestamp",
        "U1,B0REAL001,5.0,1675524098918",
        "U2,B0REAL001,2.0,1675524099000",
    ]
    meta_lines = [
        json.dumps(meta_sample),
        json.dumps({"parent_asin": "B0UNUSED", "title": "Ignore"}),
    ]

    def fake_stream(dataset_id: str, filename: str, **kwargs: object):
        del dataset_id, kwargs
        if filename.endswith(".csv"):
            return iter(csv_lines)
        return iter(meta_lines)

    monkeypatch.setattr(build_dataset, "_stream_hf_hub_lines", fake_stream)
    cfg = load_config("configs/tiny.yaml")
    rev_df, m_df = load_amazon_reviews_raw(
        cfg=cfg,
        review_source="5core_csv",
        preprune_before_meta=False,
    )
    assert len(rev_df) == 1
    assert int(rev_df.iloc[0]["timestamp"]) == 1675524098
    assert m_df["parent_asin"].tolist() == ["B0REAL001"]
