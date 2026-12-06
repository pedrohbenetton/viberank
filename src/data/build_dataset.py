"""Full Amazon Reviews 2023 dataset curation pipeline with zero temporal/metadata leakage.

Provides modular pure-DataFrame transformations, parallel image fetching/encoding
with an injectable fetcher for offline tests, global 4-way temporal splitting,
strict `train_s1`-only catalog metadata aggregation, contract validation, and
optional Hugging Face Hub upload.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import logging
import time
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from src.contracts import (
    CATALOG_REQUIRED_COLUMNS,
    INTERACTIONS_REQUIRED_COLUMNS,
    SPLIT_NAMES,
    ArtifactPaths,
    ProjectConfig,
    SplitsConfig,
    load_config,
    validate_catalog_df,
    validate_interactions_df,
    validate_no_metadata_leakage,
    validate_no_temporal_leakage,
)

logger = logging.getLogger(__name__)

ImageFetcher = Callable[[str], bytes | None]


def normalize_timestamp_series(ts: pd.Series) -> pd.Series:
    """Normalize timestamps to integer seconds (converting millisecond epochs > 1e12)."""
    numeric = pd.to_numeric(ts, errors="coerce")
    if numeric.isna().any():
        raise ValueError("Timestamps contain non-numeric or NaN values")
    arr = numeric.to_numpy(dtype=np.int64)
    # Amazon Reviews 2023 stores timestamps in milliseconds (~1.5e12 - 1.7e12).
    arr = np.where(arr > 1_000_000_000_000, arr // 1000, arr)
    return pd.Series(arr, index=ts.index, dtype=np.int64)


def filter_temporal_window(
    df: pd.DataFrame,
    min_ts: int | None = None,
    max_ts: int | None = None,
    ts_col: str = "timestamp",
) -> pd.DataFrame:
    """Filter interactions to an optional inclusive `[min_ts, max_ts]` epoch-second window."""
    if len(df) == 0:
        return df.copy()
    out = df.copy()
    out[ts_col] = normalize_timestamp_series(out[ts_col])
    mask = pd.Series(True, index=out.index)
    if min_ts is not None:
        mask &= out[ts_col] >= int(min_ts)
    if max_ts is not None:
        mask &= out[ts_col] <= int(max_ts)
    return out.loc[mask].reset_index(drop=True)


def filter_positive_interactions(
    df: pd.DataFrame,
    min_rating_positive: float = 4.0,
    user_col: str = "user_id",
    item_col: str = "parent_asin",
    rating_col: str = "rating",
    ts_col: str = "timestamp",
) -> pd.DataFrame:
    """Keep valid positive interactions with `rating >= min_rating_positive`."""
    if len(df) == 0:
        return df.copy()
    out = df.dropna(subset=[user_col, item_col, rating_col, ts_col]).copy()
    out[user_col] = out[user_col].astype(str).str.strip()
    out[item_col] = out[item_col].astype(str).str.strip()
    out[rating_col] = pd.to_numeric(out[rating_col], errors="coerce")
    out = out.dropna(subset=[rating_col])
    out = out.loc[
        (out[user_col] != "")
        & (out[item_col] != "")
        & (out[rating_col] >= float(min_rating_positive))
    ].copy()
    out[ts_col] = normalize_timestamp_series(out[ts_col])
    out = out.loc[out[ts_col] >= 0].reset_index(drop=True)
    return out


def deduplicate_first_positive(
    df: pd.DataFrame,
    user_col: str = "user_id",
    item_col: str = "parent_asin",
    ts_col: str = "timestamp",
) -> pd.DataFrame:
    """Sort chronologically and keep only the first positive interaction per `(user, item)`."""
    if len(df) == 0:
        return df.copy()
    sorted_df = df.sort_values(
        [ts_col, user_col, item_col], ascending=[True, True, True], kind="mergesort"
    )
    return sorted_df.drop_duplicates(subset=[user_col, item_col], keep="first").reset_index(
        drop=True
    )


def apply_k_core(
    df: pd.DataFrame,
    k: int = 5,
    user_col: str = "user_id",
    item_col: str = "parent_asin",
) -> pd.DataFrame:
    """Iteratively filter users and items until every remaining node has degree >= `k`."""
    if k <= 1 or len(df) == 0:
        return df.reset_index(drop=True).copy()

    cur = df.copy()
    while len(cur) > 0:
        user_counts = cur[user_col].value_counts()
        valid_users = user_counts.index[user_counts >= k]
        cur = cur.loc[cur[user_col].isin(valid_users)]
        if len(cur) == 0:
            break

        item_counts = cur[item_col].value_counts()
        valid_items = item_counts.index[item_counts >= k]
        next_cur = cur.loc[cur[item_col].isin(valid_items)]

        if len(next_cur) == len(cur) and (cur[user_col].value_counts() >= k).all():
            cur = next_cur
            break
        cur = next_cur
    return cur.reset_index(drop=True)


def subsample_to_targets(
    df: pd.DataFrame,
    target_num_users: int,
    target_num_items: int,
    k: int = 5,
    user_col: str = "user_id",
    item_col: str = "parent_asin",
) -> pd.DataFrame:
    """Cap user/item counts to configured targets while preserving `k`-core connectivity."""
    if len(df) == 0:
        return df.copy()

    cur = df.copy()
    n_items = cur[item_col].nunique()
    n_users = cur[user_col].nunique()

    if n_items <= target_num_items and n_users <= target_num_users:
        return cur.reset_index(drop=True)

    # Keep highest-degree items/users first so iterative k-core retains maximal density.
    if n_items > target_num_items:
        top_items = cur[item_col].value_counts().head(target_num_items).index
        cur = cur.loc[cur[item_col].isin(top_items)]

    if cur[user_col].nunique() > target_num_users:
        top_users = cur[user_col].value_counts().head(target_num_users).index
        cur = cur.loc[cur[user_col].isin(top_users)]

    return apply_k_core(cur, k=k, user_col=user_col, item_col=item_col)


def assign_global_temporal_splits(
    df: pd.DataFrame,
    splits_cfg: SplitsConfig,
    ts_col: str = "timestamp",
    user_col: str = "user_id",
    item_col: str = "parent_asin",
) -> pd.DataFrame:
    """Assign strictly ordered global 4-way splits (`train_s1`, `train_s2`, `val`, `test`)."""
    n_rows = len(df)
    if n_rows < len(SPLIT_NAMES):
        raise ValueError(
            f"Need at least {len(SPLIT_NAMES)} interactions for 4-way split, got {n_rows}"
        )

    sort_cols = [c for c in (ts_col, user_col, item_col) if c in df.columns]
    out = df.sort_values(sort_cols, ascending=True, kind="mergesort").reset_index(drop=True)

    cut_s1 = max(1, int(round(n_rows * splits_cfg.train_s1)))
    cut_s2 = max(cut_s1 + 1, int(round(n_rows * (splits_cfg.train_s1 + splits_cfg.train_s2))))
    cut_val = max(
        cut_s2 + 1,
        int(round(n_rows * (splits_cfg.train_s1 + splits_cfg.train_s2 + splits_cfg.val))),
    )
    if cut_val >= n_rows:
        cut_val = n_rows - 1
        cut_s2 = min(cut_s2, cut_val - 1)
        cut_s1 = min(cut_s1, cut_s2 - 1)

    split_arr = np.empty(n_rows, dtype=object)
    split_arr[:cut_s1] = "train_s1"
    split_arr[cut_s1:cut_s2] = "train_s2"
    split_arr[cut_s2:cut_val] = "val"
    split_arr[cut_val:] = "test"
    out["split"] = split_arr
    return out


def ensure_cold_test_items(
    df: pd.DataFrame,
    cold_test_item_ratio: float,
    item_col: str = "parent_asin",
) -> pd.DataFrame:
    """Ensure ~`cold_test_item_ratio` of items appear only in `test` (zero `train_s1` history)."""
    if cold_test_item_ratio <= 0.0 or len(df) == 0:
        return df.reset_index(drop=True)

    all_items = df[item_col].unique()
    target_cold = int(round(len(all_items) * cold_test_item_ratio))
    if target_cold == 0:
        return df.reset_index(drop=True)

    pre_test_mask = df["split"].isin(["train_s1", "train_s2", "val"])
    pre_test_items = set(df.loc[pre_test_mask, item_col].unique())
    test_items = set(df.loc[df["split"] == "test", item_col].unique())

    natural_cold = test_items - pre_test_items
    needed = target_cold - len(natural_cold)
    if needed <= 0:
        return df.reset_index(drop=True)

    # Prefer test items with fewest pre-test rows so warm splits lose minimal signal.
    candidates = list(test_items & pre_test_items)
    if not candidates:
        return df.reset_index(drop=True)

    pre_counts = (
        df.loc[pre_test_mask & df[item_col].isin(candidates), item_col]
        .value_counts()
        .sort_values(ascending=True)
    )

    cur = df.copy()
    split_counts = cur["split"].value_counts().to_dict()
    to_mask_items: list[Any] = []
    for cand_item in pre_counts.index:
        if len(to_mask_items) >= needed:
            break
        item_pre = cur.loc[
            (cur[item_col] == cand_item) & cur["split"].isin(["train_s1", "train_s2", "val"])
        ]
        dec = item_pre["split"].value_counts().to_dict()
        # Never empty any pre-test split.
        if any(split_counts.get(s, 0) - dec.get(s, 0) < 1 for s in ("train_s1", "train_s2", "val")):
            continue
        to_mask_items.append(cand_item)
        for s, cnt in dec.items():
            split_counts[s] -= cnt

    if to_mask_items:
        drop_mask = cur[item_col].isin(to_mask_items) & cur["split"].isin(
            ["train_s1", "train_s2", "val"]
        )
        cur = cur.loc[~drop_mask].reset_index(drop=True)
    return cur


def parse_price(raw_price: Any, default: float = 0.0) -> float:
    """Parse raw Amazon price values (float, int, or '$29.99' strings) into non-negative float."""
    if raw_price is None:
        return default
    if isinstance(raw_price, (int, float, np.number)):
        val = float(raw_price)
        return val if np.isfinite(val) and val >= 0.0 else default
    text = str(raw_price).strip()
    if not text or text.lower() in {"none", "nan", "null", "n/a"}:
        return default
    cleaned = "".join(ch for ch in text if ch.isdigit() or ch == ".")
    if not cleaned:
        return default
    try:
        # Handle malformed strings with multiple dots cleanly.
        parts = cleaned.split(".")
        normalized = parts[0] if len(parts) == 1 else f"{parts[0]}.{''.join(parts[1:])}"
        val = float(normalized)
        return val if np.isfinite(val) and val >= 0.0 else default
    except ValueError:
        return default


_DEPARTMENT_TOKENS: frozenset[str] = frozenset(
    {
        "women",
        "men",
        "girls",
        "boys",
        "baby",
        "unisex",
        "novelty & more",
        "luggage & travel gear",
    }
)


def extract_categories(raw_meta: dict[str, Any]) -> tuple[str, str]:
    """Extract `(category_l2, category_l3)` from a raw metadata record."""
    if raw_meta.get("category_l2") and raw_meta.get("category_l3"):
        return str(raw_meta["category_l2"]).strip(), str(raw_meta["category_l3"]).strip()

    cats = raw_meta.get("categories")
    if isinstance(cats, (list, tuple, np.ndarray)):
        # Amazon 2023 sometimes nests a single path list inside `categories`.
        flat: list[str] = []
        for entry in cats:
            if isinstance(entry, (list, tuple, np.ndarray)):
                flat.extend(str(x).strip() for x in entry if str(x).strip())
            elif str(entry).strip():
                flat.append(str(entry).strip())
        if len(flat) >= 4 and flat[1].lower() in _DEPARTMENT_TOKENS:
            # Skip root + department ("Women"/"Men") so L2 reflects garment type ("Shoes", etc.).
            return flat[2], flat[-1]
        if len(flat) >= 3:
            return flat[1], flat[-1]
        if len(flat) == 2:
            return flat[0], flat[1]
        if len(flat) == 1:
            return flat[0], flat[0]

    main_cat = str(raw_meta.get("main_category") or "Fashion").strip() or "Fashion"
    return main_cat, main_cat


def extract_brand(raw_meta: dict[str, Any]) -> str:
    """Extract clean brand name from `brand`, `store`, or `details`."""
    for key in ("brand", "store"):
        val = raw_meta.get(key)
        if val is not None and str(val).strip():
            return str(val).strip()
    details = raw_meta.get("details")
    if isinstance(details, dict):
        for key in ("Brand", "brand", "Manufacturer"):
            val = details.get(key)
            if val is not None and str(val).strip():
                return str(val).strip()
    return "Unknown"


def extract_image_url(raw_meta: dict[str, Any]) -> str:
    """Extract the highest-priority valid HTTP image URL from raw Amazon metadata."""
    direct = raw_meta.get("image_url")
    if isinstance(direct, str) and direct.strip().startswith(("http://", "https://")):
        return direct.strip()

    images = raw_meta.get("images")
    if isinstance(images, dict):
        for key in ("large", "hi_res", "thumb"):
            vals = images.get(key)
            if isinstance(vals, (list, tuple, np.ndarray)):
                for url in vals:
                    if isinstance(url, str) and url.strip().startswith(("http://", "https://")):
                        return url.strip()
    elif isinstance(images, (list, tuple, np.ndarray)):
        # Prioritize MAIN product variant before secondary angles/swatches.
        dict_items = [item for item in images if isinstance(item, dict)]
        ordered_dicts = sorted(
            dict_items,
            key=lambda item: 0 if str(item.get("variant", "")).upper() == "MAIN" else 1,
        )
        for item in ordered_dicts:
            for key in ("large", "hi_res", "thumb"):
                url = item.get(key)
                if isinstance(url, str) and url.strip().startswith(("http://", "https://")):
                    return url.strip()
        for item in images:
            if isinstance(item, str) and item.strip().startswith(("http://", "https://")):
                return item.strip()
    return ""


def encode_image_rgb_jpeg(raw_bytes: bytes, image_size: int = 224) -> bytes:
    """Decode raw image bytes, normalize to `(image_size, image_size)` RGB JPEG bytes."""
    if not raw_bytes:
        raise ValueError("Empty image bytes")
    with Image.open(io.BytesIO(raw_bytes)) as img:
        rgb = img.convert("RGB")
        fitted = ImageOps.fit(
            rgb,
            (image_size, image_size),
            method=Image.Resampling.LANCZOS,
        )
        buf = io.BytesIO()
        fitted.save(buf, format="JPEG", quality=85)
        return buf.getvalue()


def default_http_image_fetcher(url: str, timeout: float = 10.0) -> bytes | None:
    """Fetch raw image bytes over HTTP using lazy-imported `httpx` or `requests`."""
    if not url or not url.startswith(("http://", "https://")):
        return None
    headers = {"User-Agent": "hf-recsys/0.1"}
    try:
        import httpx

        for attempt in range(2):
            try:
                resp = httpx.get(url, timeout=timeout, follow_redirects=True, headers=headers)
                if resp.status_code == 200 and resp.content:
                    return bytes(resp.content)
                return None
            except Exception:
                if attempt == 0:
                    time.sleep(0.25)
        return None
    except ImportError:
        pass

    try:
        import requests

        resp = requests.get(url, timeout=timeout, headers=headers)
        if resp.status_code == 200 and resp.content:
            return bytes(resp.content)
        return None
    except ImportError:
        import urllib.request

        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = resp.read()
                return bytes(data) if data else None
        except Exception:
            return None
    except Exception:
        return None


def fetch_and_encode_images(
    urls: Sequence[str],
    image_size: int = 224,
    max_workers: int = 16,
    fetcher: ImageFetcher | None = None,
) -> list[bytes | None]:
    """Download and encode images into RGB `image_size x image_size` JPEGs in parallel."""
    fn = fetcher or default_http_image_fetcher

    def _process_one(url: str) -> bytes | None:
        try:
            raw = fn(url)
            if not raw:
                return None
            return encode_image_rgb_jpeg(raw, image_size=image_size)
        except Exception:
            return None

    workers = max(1, min(int(max_workers), max(1, len(urls))))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_process_one, urls))


def compute_train_s1_catalog_stats(
    catalog_df: pd.DataFrame,
    interactions_df: pd.DataFrame,
    long_tail_quantile: float = 0.80,
) -> pd.DataFrame:
    """Compute popularity, rating, first-seen timestamp, cold-test, and long-tail flags.

    All rating/popularity statistics are aggregated STRICTLY from `train_s1` interactions
    to guarantee zero temporal or metadata leakage from `train_s2`, `val`, or `test`.
    """
    out = catalog_df.copy()
    n_items = len(out)

    s1 = interactions_df.loc[interactions_df["split"] == "train_s1"]
    s1_agg = s1.groupby("item_idx", sort=False).agg(
        rating_count_s1=("rating", "size"),
        avg_rating_s1=("rating", "mean"),
        first_seen_ts_s1=("timestamp", "min"),
    )

    counts = np.zeros(n_items, dtype=np.int32)
    avgs = np.full(n_items, np.nan, dtype=np.float32)
    first_ts = np.full(n_items, np.nan, dtype=np.float64)

    for idx_val, row in s1_agg.iterrows():
        idx = int(idx_val)
        counts[idx] = np.int32(row["rating_count_s1"])
        avgs[idx] = np.float32(row["avg_rating_s1"])
        first_ts[idx] = np.float64(row["first_seen_ts_s1"])

    out["rating_count_s1"] = counts
    out["avg_rating_s1"] = avgs
    out["first_seen_ts_s1"] = first_ts

    test_items = set(
        interactions_df.loc[interactions_df["split"] == "test", "item_idx"].astype(int)
    )
    in_test = out["item_idx"].astype(int).isin(test_items).to_numpy(dtype=bool)
    out["is_cold_test"] = (counts == 0) & in_test

    warm_counts = counts[counts > 0]
    if len(warm_counts) > 0:
        tail_threshold = float(np.quantile(warm_counts, long_tail_quantile))
        out["is_long_tail"] = (counts > 0) & (counts <= tail_threshold)
    else:
        out["is_long_tail"] = False

    return out


def curate_amazon_dataset(
    reviews_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    cfg: ProjectConfig,
    min_ts: int | None = None,
    max_ts: int | None = None,
    image_fetcher: ImageFetcher | None = None,
    max_image_workers: int = 16,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Curate raw reviews + metadata DataFrames into contract-compliant catalog & interactions."""
    if len(reviews_df) == 0 or len(meta_df) == 0:
        raise ValueError("reviews_df and meta_df must be non-empty")

    # 1. Clean metadata & extract valid image URLs first (ignoring raw average_rating/rating_number)
    meta_clean = meta_df.dropna(subset=["parent_asin"]).copy()
    meta_clean["parent_asin"] = meta_clean["parent_asin"].astype(str).str.strip()
    meta_clean = meta_clean.loc[meta_clean["parent_asin"] != ""].drop_duplicates(
        subset=["parent_asin"], keep="first"
    )

    meta_records: list[dict[str, Any]] = []
    for row in meta_clean.to_dict(orient="records"):
        img_url = extract_image_url(row)
        if not img_url:
            continue
        cat_l2, cat_l3 = extract_categories(row)
        title = str(row.get("title") or "").strip() or f"{cat_l3} Item"
        meta_records.append(
            {
                "parent_asin": row["parent_asin"],
                "title": title,
                "brand": extract_brand(row),
                "category_l2": cat_l2,
                "category_l3": cat_l3,
                "raw_price": row.get("price"),
                "image_url": img_url,
            }
        )
    if not meta_records:
        raise ValueError("No metadata items with valid image URLs found")

    item_meta_df = pd.DataFrame(meta_records)
    valid_asins = set(item_meta_df["parent_asin"])

    # 2. Temporal windowing, positive filter, deduplication, metadata join, k-core, subsampling
    inter = filter_temporal_window(reviews_df, min_ts=min_ts, max_ts=max_ts)
    inter = filter_positive_interactions(
        inter, min_rating_positive=cfg.data.min_rating_positive
    )
    inter = inter.loc[inter["parent_asin"].isin(valid_asins)].reset_index(drop=True)
    inter = deduplicate_first_positive(inter)
    inter = apply_k_core(inter, k=cfg.data.k_core)
    inter = subsample_to_targets(
        inter,
        target_num_users=cfg.data.target_num_users,
        target_num_items=cfg.data.target_num_items,
        k=cfg.data.k_core,
    )
    if len(inter) == 0:
        raise ValueError("No interactions survived filtering and k-core pruning")

    # 3. Fetch & encode 224x224 RGB JPEG images for surviving items; drop failures cleanly
    surviving_asins = sorted(inter["parent_asin"].unique())
    item_meta_df = (
        item_meta_df.loc[item_meta_df["parent_asin"].isin(surviving_asins)]
        .sort_values("parent_asin")
        .reset_index(drop=True)
    )
    encoded_imgs = fetch_and_encode_images(
        item_meta_df["image_url"].tolist(),
        image_size=cfg.data.image_size,
        max_workers=max_image_workers,
        fetcher=image_fetcher,
    )
    item_meta_df["image_bytes"] = encoded_imgs
    item_meta_df = item_meta_df.dropna(subset=["image_bytes"]).reset_index(drop=True)
    if len(item_meta_df) == 0:
        raise ValueError("All item image fetches/encodings failed")

    inter = inter.loc[inter["parent_asin"].isin(set(item_meta_df["parent_asin"]))].reset_index(
        drop=True
    )
    inter = apply_k_core(inter, k=cfg.data.k_core)
    if len(inter) == 0:
        raise ValueError("No interactions survived after dropping failed-image items")

    # 4. Global 4-way temporal split + cold-test item carving (before index mapping)
    inter = assign_global_temporal_splits(inter, cfg.splits)
    inter = ensure_cold_test_items(inter, cold_test_item_ratio=cfg.data.cold_test_item_ratio)

    # Keep only items with at least 1 interaction after cold-test carving
    final_asins = sorted(inter["parent_asin"].unique())
    item_meta_df = (
        item_meta_df.loc[item_meta_df["parent_asin"].isin(final_asins)]
        .sort_values("parent_asin")
        .reset_index(drop=True)
    )

    # Fill missing prices safely (median of valid positive prices, or 0.0)
    parsed_prices = [parse_price(p, default=np.nan) for p in item_meta_df["raw_price"]]
    price_series = pd.Series(parsed_prices, dtype=np.float64)
    fallback_price = float(price_series.median()) if price_series.notna().any() else 0.0
    if not np.isfinite(fallback_price) or fallback_price < 0.0:
        fallback_price = 0.0
    item_meta_df["price"] = price_series.fillna(fallback_price).astype(np.float32)

    # 5. Deterministic contiguous 0..N-1 item_idx and 0..U-1 user_idx
    asin_to_idx = {asin: idx for idx, asin in enumerate(item_meta_df["parent_asin"].tolist())}
    sorted_users = sorted(inter["user_id"].unique())
    user_to_idx = {uid: idx for idx, uid in enumerate(sorted_users)}

    item_meta_df["item_idx"] = np.arange(len(item_meta_df), dtype=np.int32)
    item_meta_df["avg_rating_s1"] = np.float32(np.nan)
    item_meta_df["rating_count_s1"] = np.int32(0)
    item_meta_df["first_seen_ts_s1"] = np.float64(np.nan)
    item_meta_df["is_cold_test"] = False
    item_meta_df["is_long_tail"] = False

    catalog_df = item_meta_df[list(CATALOG_REQUIRED_COLUMNS)].copy()

    interactions_df = pd.DataFrame(
        {
            "user_idx": inter["user_id"].map(user_to_idx).astype(np.int32),
            "item_idx": inter["parent_asin"].map(asin_to_idx).astype(np.int32),
            "timestamp": inter["timestamp"].astype(np.int64),
            "rating": inter["rating"].astype(np.float32),
            "split": inter["split"].astype(str),
        },
        columns=list(INTERACTIONS_REQUIRED_COLUMNS),
    )

    # 6. Strict train_s1-only catalog metadata aggregation + contract validation
    catalog_df = compute_train_s1_catalog_stats(
        catalog_df=catalog_df,
        interactions_df=interactions_df,
        long_tail_quantile=cfg.data.long_tail_quantile,
    )

    validate_catalog_df(catalog_df)
    validate_interactions_df(interactions_df, num_items=len(catalog_df))
    validate_no_temporal_leakage(interactions_df)
    validate_no_metadata_leakage(catalog_df, interactions_df)
    return catalog_df, interactions_df


def _stream_hf_hub_lines(
    dataset_id: str,
    filename: str,
    timeout: float = 60.0,
    max_retries: int = 3,
) -> Iterator[str]:
    """Stream UTF-8 lines directly from a Hugging Face dataset file over HTTP."""
    from huggingface_hub import hf_hub_url

    url = hf_hub_url(repo_id=dataset_id, filename=filename, repo_type="dataset")
    headers = {"User-Agent": "hf-recsys/0.1"}
    try:
        import httpx

        last_exc: Exception | None = None
        for attempt in range(max_retries):
            yielded_any = False
            try:
                with httpx.stream(
                    "GET", url, follow_redirects=True, timeout=timeout, headers=headers
                ) as resp:
                    resp.raise_for_status()
                    for line in resp.iter_lines():
                        if line:
                            yielded_any = True
                            yield line
                return
            except Exception as exc:
                last_exc = exc
                if yielded_any or attempt + 1 >= max_retries:
                    raise
                time.sleep(0.5 * (attempt + 1))
        if last_exc is not None:
            raise last_exc
        return
    except ImportError:
        pass

    import urllib.request

    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8").rstrip("\r\n")
            if line:
                yield line


def _iter_amazon_review_records(
    dataset_id: str,
    subcategory: str,
    review_source: Literal["5core_csv", "raw_jsonl"] = "5core_csv",
) -> Iterator[dict[str, Any]]:
    """Yield normalized review dicts from Amazon Reviews 2023 HF Hub files."""
    if review_source == "5core_csv":
        filename = f"benchmark/5core/rating_only/{subcategory}.csv"
        lines = _stream_hf_hub_lines(dataset_id=dataset_id, filename=filename)
        reader = csv.DictReader(lines)
        for row in reader:
            yield row
    else:
        filename = f"raw/review_categories/{subcategory}.jsonl"
        for line in _stream_hf_hub_lines(dataset_id=dataset_id, filename=filename):
            yield json.loads(line)


def _iter_amazon_meta_records(
    dataset_id: str,
    subcategory: str,
) -> Iterator[dict[str, Any]]:
    """Yield metadata dicts line-by-line from `raw/meta_categories/meta_<subcat>.jsonl`."""
    filename = f"raw/meta_categories/meta_{subcategory}.jsonl"
    for line in _stream_hf_hub_lines(dataset_id=dataset_id, filename=filename):
        yield json.loads(line)


def load_amazon_reviews_raw(
    cfg: ProjectConfig,
    min_ts: int | None = None,
    max_ts: int | None = None,
    max_raw_reviews: int | None = None,
    review_source: Literal["5core_csv", "raw_jsonl"] = "5core_csv",
    max_meta_scan: int | None = None,
    preprune_before_meta: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stream Amazon Reviews 2023 reviews & metadata directly from HF Hub files."""
    review_rows: list[dict[str, Any]] = []
    review_stream = _iter_amazon_review_records(
        dataset_id=cfg.data.dataset_id,
        subcategory=cfg.data.subcategory,
        review_source=review_source,
    )

    for idx, row in enumerate(review_stream):
        if max_raw_reviews is not None and idx >= max_raw_reviews:
            break
        rating = row.get("rating")
        if rating is None or float(rating) < cfg.data.min_rating_positive:
            continue
        ts_raw = row.get("timestamp")
        if ts_raw is None:
            continue
        ts = int(float(ts_raw))
        if ts > 1_000_000_000_000:
            ts //= 1000
        if min_ts is not None and ts < min_ts:
            continue
        if max_ts is not None and ts > max_ts:
            continue
        user_id = row.get("user_id")
        parent_asin = row.get("parent_asin")
        if not user_id or not parent_asin:
            continue
        review_rows.append(
            {
                "user_id": str(user_id),
                "parent_asin": str(parent_asin),
                "rating": float(rating),
                "timestamp": ts,
            }
        )

    reviews_df = pd.DataFrame(review_rows)
    if len(reviews_df) == 0:
        return reviews_df, pd.DataFrame()

    # Pre-prune reviews before scanning 18GB meta JSONL so we only retain relevant ASINs.
    if preprune_before_meta and len(reviews_df) > cfg.data.k_core * 4:
        pruned = deduplicate_first_positive(reviews_df)
        pruned = apply_k_core(pruned, k=cfg.data.k_core)
        pruned = subsample_to_targets(
            pruned,
            target_num_users=int(cfg.data.target_num_users * 1.4),
            target_num_items=int(cfg.data.target_num_items * 1.4),
            k=cfg.data.k_core,
        )
        if len(pruned) > 0:
            reviews_df = pruned

    candidate_asins = set(reviews_df["parent_asin"].unique())
    found_asins: set[str] = set()
    meta_rows: list[dict[str, Any]] = []
    meta_stream = _iter_amazon_meta_records(
        dataset_id=cfg.data.dataset_id,
        subcategory=cfg.data.subcategory,
    )
    for m_idx, row in enumerate(meta_stream):
        if max_meta_scan is not None and m_idx >= max_meta_scan:
            break
        asin = row.get("parent_asin")
        if asin is not None:
            asin_str = str(asin).strip()
            if asin_str in candidate_asins and asin_str not in found_asins:
                found_asins.add(asin_str)
                meta_rows.append(dict(row))
                if len(found_asins) >= len(candidate_asins):
                    break

    return reviews_df, pd.DataFrame(meta_rows)


def push_dataset_to_hub(
    paths: ArtifactPaths,
    repo_id: str,
    private: bool = False,
) -> None:
    """Upload curated Parquet dataset artifacts to Hugging Face Hub."""
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)
    for file_path in (paths.catalog_path, paths.interactions_path, paths.ptbr_queries_path):
        if file_path.exists():
            api.upload_file(
                path_or_fileobj=str(file_path),
                path_in_repo=f"data/{file_path.name}",
                repo_id=repo_id,
                repo_type="dataset",
            )


def run_build_dataset(
    cfg: ProjectConfig,
    reviews_df: pd.DataFrame | None = None,
    meta_df: pd.DataFrame | None = None,
    min_ts: int | None = None,
    max_ts: int | None = None,
    max_raw_reviews: int | None = None,
    review_source: Literal["5core_csv", "raw_jsonl"] = "5core_csv",
    max_meta_scan: int | None = None,
    max_image_workers: int = 16,
    image_fetcher: ImageFetcher | None = None,
    push_to_hub: bool = False,
    repo_id_override: str | None = None,
    private_repo: bool = False,
) -> ArtifactPaths:
    """Execute dataset curation end-to-end and write `catalog.parquet` & `interactions.parquet`."""
    if reviews_df is None or meta_df is None:
        reviews_df, meta_df = load_amazon_reviews_raw(
            cfg=cfg,
            min_ts=min_ts,
            max_ts=max_ts,
            max_raw_reviews=max_raw_reviews,
            review_source=review_source,
            max_meta_scan=max_meta_scan,
        )

    catalog_df, interactions_df = curate_amazon_dataset(
        reviews_df=reviews_df,
        meta_df=meta_df,
        cfg=cfg,
        min_ts=min_ts,
        max_ts=max_ts,
        image_fetcher=image_fetcher,
        max_image_workers=max_image_workers,
    )

    paths = cfg.paths
    paths.root.mkdir(parents=True, exist_ok=True)
    catalog_df.to_parquet(paths.catalog_path, index=False)
    interactions_df.to_parquet(paths.interactions_path, index=False)

    if push_to_hub:
        target_repo = repo_id_override or cfg.hf_hub.dataset_repo_id
        push_dataset_to_hub(paths=paths, repo_id=target_repo, private=private_repo)

    return paths


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Curate Amazon Reviews 2023 Clothing_Shoes_and_Jewelry with zero leakage."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/full.yaml"))
    parser.add_argument("--artifacts-dir", type=Path, default=None)
    parser.add_argument("--min-ts", type=int, default=None)
    parser.add_argument("--max-ts", type=int, default=None)
    parser.add_argument("--max-raw-reviews", type=int, default=None)
    parser.add_argument(
        "--review-source",
        choices=("5core_csv", "raw_jsonl"),
        default="5core_csv",
        help="Stream pre-filtered 5-core CSV (fast) or raw full JSONL reviews.",
    )
    parser.add_argument("--max-meta-scan", type=int, default=None)
    parser.add_argument("--max-image-workers", type=int, default=16)
    parser.add_argument("--push-to-hub", action="store_true", default=False)
    parser.add_argument("--repo-id", type=str, default=None)
    parser.add_argument("--private", action="store_true", default=False)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.artifacts_dir is not None:
        cfg = cfg.model_copy(update={"artifacts_dir": args.artifacts_dir})

    paths = run_build_dataset(
        cfg=cfg,
        min_ts=args.min_ts,
        max_ts=args.max_ts,
        max_raw_reviews=args.max_raw_reviews,
        review_source=args.review_source,
        max_meta_scan=args.max_meta_scan,
        max_image_workers=args.max_image_workers,
        push_to_hub=args.push_to_hub,
        repo_id_override=args.repo_id,
        private_repo=args.private,
    )
    catalog_df = pd.read_parquet(paths.catalog_path)
    interactions_df = pd.read_parquet(paths.interactions_path)
    split_counts = {s: int((interactions_df["split"] == s).sum()) for s in SPLIT_NAMES}
    print(f"Curated dataset saved to: {paths.root}")
    print(
        f"Catalog: {len(catalog_df)} items | "
        f"cold_test={int(catalog_df['is_cold_test'].sum())} | "
        f"long_tail={int(catalog_df['is_long_tail'].sum())}"
    )
    print(
        f"Interactions: {len(interactions_df)} rows | "
        f"users={interactions_df['user_idx'].nunique()} | splits={split_counts}"
    )


if __name__ == "__main__":
    main()
