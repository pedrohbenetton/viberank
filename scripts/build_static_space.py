"""Build a self-contained Hugging Face Static Space (``sdk: static``) from real model artifacts."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from space.app import CATEGORY_PALETTE, EXAMPLE_QUERIES, FALLBACK_PALETTE  # noqa: E402
from src.contracts import ArtifactPaths, l2_normalize  # noqa: E402
from src.serving.outfit import (  # noqa: E402
    OUTFIT_SLOTS,
    classify_audience,
    classify_garment_slot,
    export_static_outfit_tags,
)
from src.serving.pipeline import TwoStageEngine  # noqa: E402
from src.serving.query_grounding import (  # noqa: E402
    COMPOSITE_L2_LABELS,
    export_static_intent_rules,
    strip_accents,
    tokenize,
)

MODEL_REPO_ID = "pedrohbenetton/siglip2-fashion-recsys-multilingual"
DATASET_REPO_ID = "pedrohbenetton/fashion-recsys-amazon23-multimodal"
DEFAULT_RUN_NAME = "siglip2_ft_multimodal_hn_ptbr"

EXTRA_SHOWCASE_QUERIES: tuple[str, ...] = (
    "white shoes",
    "baby blue dress",
    "tênis infantil",
    "boho summer dress",
    "casual white sneakers",
    "black leather jacket",
    "linen button down shirt",
    "classic blue denim jeans",
)

BENCHMARK_MODELS: tuple[str, ...] = (
    "popularity",
    "bm25",
    "als",
    "ease",
    "siglip2_zeroshot",
    "marqo_fashionsiglip_zeroshot",
    "siglip2_ft_text",
    "siglip2_ft_image",
    "siglip2_ft_multimodal_no_hn",
    "siglip2_ft_multimodal_hn_ptbr",
    "two_stage_complete",
)

STATIC_SPACE_README = f"""---
title: VibeRank — Two-Stage Multimodal Fashion RecSys
emoji: 👗
colorFrom: gray
colorTo: yellow
sdk: static
app_file: index.html
models:
  - {MODEL_REPO_ID}
datasets:
  - {DATASET_REPO_ID}
license: apache-2.0
pinned: false
---

# VibeRank — Two-Stage Multimodal Fashion Recommender

Free **Static Hugging Face Space** powered by real artifacts from
[`{MODEL_REPO_ID}`](https://huggingface.co/{MODEL_REPO_ID}):

- **Stage 1 Retrieval:** Fine-tuned bilingual **SigLIP 2 LoRA** fused embeddings
  (`FAISS IndexFlatIP`, 24,767 catalog items) + precision PT-BR/EN query grounding.
- **Stage 2 Reranker:** Out-of-time **LightGBM LambdaMART** (`best_iteration=31`)
  with exact **TreeSHAP** (`pred_contrib=True`) feature drivers.
- **Montar Look (Outfit Builder):** Complementary wardrobe-slot outfit engine with
  audience compatibility, style/color harmony, and `Dress` vs `Top + Bottom` exclusivity.
- **Full Python Gradio 6 App:** Available in [`pedrohbenetton/viberank`](https://github.com/pedrohbenetton/viberank).
"""


def _resolve_local_snapshot_dir(
    model_repo_id: str,
    artifacts_dir: Path | None = None,
) -> Path:
    """Resolve model artifacts directory dynamically via explicit path or local HF cache."""
    if artifacts_dir is not None:
        resolved = Path(artifacts_dir).resolve()
        if not resolved.exists():
            raise FileNotFoundError(f"Artifacts directory not found: {resolved}")
        return resolved

    from huggingface_hub import snapshot_download

    snap_path = snapshot_download(
        repo_id=model_repo_id,
        repo_type="model",
        local_files_only=True,
    )
    return Path(snap_path).resolve()


def _serialize_preset(resp: Any) -> dict[str, Any]:
    def _serialize_cand(c: Any) -> dict[str, Any]:
        return {
            "item_idx": int(c.item_idx),
            "title": str(c.title),
            "brand": str(c.brand),
            "category_l2": str(c.category_l2),
            "category_l3": str(c.category_l3),
            "price": round(float(c.price), 2),
            "is_cold_test": bool(c.is_cold_test),
            "is_long_tail": bool(c.is_long_tail),
            "stage1_rank": int(c.stage1_rank),
            "stage2_rank": int(c.stage2_rank),
            "rank_delta": int(c.rank_delta),
            "stage1_score": round(float(c.stage1_score), 4),
            "stage2_score": round(float(c.stage2_score), 4),
            "top_contributions": [
                {
                    "feature_name": str(drv.feature_name),
                    "shap_value": round(float(drv.shap_value), 4),
                    "value": None if drv.value is None else round(float(drv.value), 4),
                }
                for drv in c.top_contributions
            ],
        }

    return {
        "stage1_latency_ms": round(float(resp.stage1_latency_ms), 2),
        "stage2_latency_ms": round(float(resp.stage2_latency_ms), 2),
        "total_latency_ms": round(float(resp.total_latency_ms), 2),
        "recommendations": [_serialize_cand(c) for c in resp.recommendations],
        "xray_candidates": [_serialize_cand(c) for c in resp.xray_candidates],
        "user_2d_trajectory": [
            {
                "step": int(pt.step),
                "x": round(float(pt.x), 4),
                "y": round(float(pt.y), 4),
                "label": str(pt.label),
            }
            for pt in resp.user_2d_trajectory
        ],
    }


def _select_curated_items(
    engine: TwoStageEngine,
    pinned_idxs: set[int] | Sequence[int],
    max_items: int,
    seed: int = 42,
    pinned_order: Sequence[int] | None = None,
) -> list[int]:
    """Select <= ``max_items`` curated items stratified across wearable slots & audiences."""
    rng = np.random.default_rng(seed)
    n_total = engine.num_items
    target = min(n_total, max(0, int(max_items)))
    if target == 0:
        return []

    ordered_pins: list[int] = []
    seen_pins: set[int] = set()
    source_order = list(pinned_order) if pinned_order is not None else sorted(pinned_idxs)
    for idx in source_order:
        i_val = int(idx)
        if 0 <= i_val < n_total and i_val not in seen_pins:
            seen_pins.add(i_val)
            ordered_pins.append(i_val)
    for idx in sorted(pinned_idxs):
        i_val = int(idx)
        if 0 <= i_val < n_total and i_val not in seen_pins:
            seen_pins.add(i_val)
            ordered_pins.append(i_val)

    if len(ordered_pins) >= target:
        return sorted(ordered_pins[:target])

    selected: list[int] = list(ordered_pins)
    selected_set = set(selected)

    cat_df = engine.catalog_df
    slots_all: list[str] = []
    auds_all: list[str] = []
    for row in cat_df.itertuples(index=False):
        slots_all.append(classify_garment_slot(row))
        auds_all.append(classify_audience(row))

    # Prefer wearable, adult/unisex items for curated client showcase & Montar Look
    wearable_adult_mask = np.array(
        [
            slots_all[i] != "excluded" and auds_all[i] != "kids"
            for i in range(n_total)
        ],
        dtype=bool,
    )
    wearable_any_mask = np.array([slots_all[i] != "excluded" for i in range(n_total)], dtype=bool)

    # Reserve a clean kids quota (~18 items) for full builds so "tênis infantil" works cleanly
    # while adult searches/outfits remain 100% kids-free by default.
    if target >= 200 and len(selected) < target:
        kids_quota = min(18, target // 20)
        current_kids = sum(1 for i in selected if auds_all[i] == "kids")
        if current_kids < kids_quota:
            kids_slots = ("footwear", "top", "bottom", "one_piece", "outerwear")
            kids_buckets: dict[str, list[int]] = {s: [] for s in kids_slots}
            rating_cnts = cat_df["rating_count_s1"].to_numpy(dtype=np.float64)
            for i in range(n_total):
                if (
                    i not in selected_set
                    and auds_all[i] == "kids"
                    and slots_all[i] in kids_buckets
                ):
                    kids_buckets[slots_all[i]].append(i)
            for s in kids_slots:
                kids_buckets[s].sort(key=lambda idx: rating_cnts[idx], reverse=True)
            k_cursors = {s: 0 for s in kids_slots}
            while current_kids < kids_quota and len(selected) < target:
                progressed = False
                for s in kids_slots:
                    pos = k_cursors[s]
                    if pos < len(kids_buckets[s]):
                        item_i = kids_buckets[s][pos]
                        k_cursors[s] = pos + 1
                        selected_set.add(item_i)
                        selected.append(item_i)
                        current_kids += 1
                        progressed = True
                        if current_kids >= kids_quota or len(selected) >= target:
                            break
                if not progressed:
                    break

    cold_pool = [
        int(i)
        for i in np.where(engine._is_cold & wearable_adult_mask)[0]
        if int(i) not in selected_set
    ]
    tail_pool = [
        int(i)
        for i in np.where(engine._is_tail & wearable_adult_mask)[0]
        if int(i) not in selected_set
    ]
    for pool, quota in ((cold_pool, max(12, target // 12)), (tail_pool, max(18, target // 8))):
        if pool and len(selected) < target:
            take = min(len(pool), quota, target - len(selected))
            chosen = rng.choice(pool, size=take, replace=False)
            for i in chosen.tolist():
                i_val = int(i)
                if i_val not in selected_set:
                    selected_set.add(i_val)
                    selected.append(i_val)

    # Stratify remaining slots cleanly across wearable OUTFIT_SLOTS & adult/unisex audiences
    if len(selected) < target:
        rating_cnts = cat_df["rating_count_s1"].to_numpy(dtype=np.float64)
        slot_aud_buckets: dict[tuple[str, str], list[int]] = {}
        for i in range(n_total):
            if i in selected_set or not wearable_adult_mask[i]:
                continue
            key = (slots_all[i], auds_all[i])
            slot_aud_buckets.setdefault(key, []).append(i)

        # Within each (slot, aud) bucket, blend top-rated recognizable items + shuffled variety
        for key, bucket in slot_aud_buckets.items():
            bucket_sorted = sorted(bucket, key=lambda idx: rating_cnts[idx], reverse=True)
            head_k = min(len(bucket_sorted), max(12, len(bucket_sorted) // 4))
            head = bucket_sorted[:head_k]
            tail = bucket_sorted[head_k:]
            rng.shuffle(head)
            rng.shuffle(tail)
            slot_aud_buckets[key] = head + tail

        aud_cycle = ("women", "men", "unisex")
        slot_cursors: dict[tuple[str, str], int] = {k: 0 for k in slot_aud_buckets}
        slot_aud_idx = {s: 0 for s in OUTFIT_SLOTS}

        while len(selected) < target:
            progressed = False
            for s in OUTFIT_SLOTS:
                picked_for_slot = False
                for _ in range(len(aud_cycle)):
                    aud = aud_cycle[slot_aud_idx[s] % len(aud_cycle)]
                    slot_aud_idx[s] += 1
                    key = (s, aud)
                    bucket = slot_aud_buckets.get(key)
                    if bucket:
                        pos = slot_cursors[key]
                        if pos < len(bucket):
                            item_i = bucket[pos]
                            slot_cursors[key] = pos + 1
                            selected_set.add(item_i)
                            selected.append(item_i)
                            progressed = True
                            picked_for_slot = True
                            break
                if not picked_for_slot:
                    # Try any audience remaining in this slot
                    for aud in aud_cycle:
                        key = (s, aud)
                        bucket = slot_aud_buckets.get(key)
                        if bucket and slot_cursors[key] < len(bucket):
                            item_i = bucket[slot_cursors[key]]
                            slot_cursors[key] += 1
                            selected_set.add(item_i)
                            selected.append(item_i)
                            progressed = True
                            break
                if len(selected) >= target:
                    break
            if not progressed:
                break

    # Fallback backfill only if target still not met (e.g. tiny synthetic catalogs)
    if len(selected) < target:
        rem_wearable = [
            int(i) for i in np.where(wearable_any_mask)[0] if int(i) not in selected_set
        ]
        rng.shuffle(rem_wearable)
        for i_val in rem_wearable:
            selected_set.add(i_val)
            selected.append(i_val)
            if len(selected) >= target:
                break

    if len(selected) < target:
        rem_all = [i for i in range(n_total) if i not in selected_set]
        rng.shuffle(rem_all)
        for i_val in rem_all:
            selected_set.add(i_val)
            selected.append(i_val)
            if len(selected) >= target:
                break

    return sorted(selected[:target])


def _load_benchmark_rows(
    source: Literal["hf", "local", "tiny"],
    repo_root: Path,
    model_repo_id: str,
    artifacts_dir: Path | None = None,
) -> list[dict[str, Any]]:
    from huggingface_hub import hf_hub_download

    local_snap_dir: Path | None = None
    if artifacts_dir is not None or source == "local":
        try:
            local_snap_dir = _resolve_local_snapshot_dir(
                model_repo_id=model_repo_id,
                artifacts_dir=artifacts_dir,
            )
        except Exception:
            local_snap_dir = None

    rows: list[dict[str, Any]] = []
    for model_name in BENCHMARK_MODELS:
        data: dict[str, Any] | None = None
        if local_snap_dir is not None:
            cand = local_snap_dir / "eval" / f"metrics_{model_name}.json"
            if cand.is_file():
                data = json.loads(cand.read_text(encoding="utf-8"))
        elif source == "hf":
            rel_name = f"eval/metrics_{model_name}.json"
            for local_only in (False, True):
                try:
                    p = hf_hub_download(
                        repo_id=model_repo_id,
                        filename=rel_name,
                        repo_type="model",
                        local_files_only=local_only,
                    )
                    data = json.loads(Path(p).read_text(encoding="utf-8"))
                    break
                except Exception:
                    data = None
        else:
            local_p = repo_root / "artifacts" / "tiny" / "eval" / f"metrics_{model_name}.json"
            if local_p.is_file():
                data = json.loads(local_p.read_text(encoding="utf-8"))

        if data is None:
            continue

        slices = data["slices"]
        ov = slices["overall"]
        wm = slices["warm"]
        cs = slices["item_cold_start"]
        lt = slices["long_tail"]
        pt = slices["ptbr_search"]
        rows.append(
            {
                "model": str(data.get("run_name", model_name)),
                "overall_ndcg_10": float(ov["ndcg_at_10"]),
                "overall_recall_10": float(ov["recall_at_10"]),
                "overall_recall_50": float(ov["recall_at_50"]),
                "overall_mrr_10": float(ov["mrr_at_10"]),
                "warm_ndcg_10": float(wm["ndcg_at_10"]),
                "cold_recall_10": float(cs["recall_at_10"]),
                "long_tail_ndcg_10": float(lt["ndcg_at_10"]),
                "ptbr_recall_10": float(pt["recall_at_10"]),
                "coverage_10": float(ov["coverage_at_10"]),
                "ild_10": float(ov["ild_at_10"]),
                "p50_ms": float(data["latency_ms"]["p50_ms"]),
            }
        )
    return rows


def build_static_space(
    repo_root: Path,
    output_dir: Path,
    source: Literal["hf", "local", "tiny"] = "hf",
    model_repo_id: str = MODEL_REPO_ID,
    run_name: str = DEFAULT_RUN_NAME,
    max_items: int = 720,
    max_umap_bg: int = 2500,
    emb_proj_dim: int = 48,
    jpeg_quality: int = 72,
    artifacts_dir: Path | None = None,
) -> dict[str, Any]:
    """Assemble a ready-to-deploy HF Static Space folder in ``output_dir``."""
    repo_root = Path(repo_root).resolve()
    output_dir = Path(output_dir).resolve()
    static_src = repo_root / "space_static"
    for req in ("index.html", "styles.css", "app.js"):
        if not (static_src / req).is_file():
            raise FileNotFoundError(f"Missing static asset: {static_src / req}")

    if artifacts_dir is not None or source == "local":
        snap_dir = _resolve_local_snapshot_dir(
            model_repo_id=model_repo_id,
            artifacts_dir=artifacts_dir,
        )
        engine = TwoStageEngine(
            paths=ArtifactPaths(snap_dir),
            run_name=run_name,
            encoder_mode="fallback",
        )
    elif source == "hf":
        try:
            engine = TwoStageEngine.from_hf_hub(
                repo_id=model_repo_id,
                run_name=run_name,
                encoder_mode="fallback",
            )
        except Exception:
            snap_dir = _resolve_local_snapshot_dir(model_repo_id=model_repo_id)
            engine = TwoStageEngine(
                paths=ArtifactPaths(snap_dir),
                run_name=run_name,
                encoder_mode="fallback",
            )
    else:
        engine = TwoStageEngine.from_config(
            config_path=repo_root / "configs" / "tiny.yaml",
            run_name="tiny_stub",
            encoder_mode="fallback",
        )

    # Precompute exact full-catalog recommendations & TreeSHAP X-Ray for initial + 5 chips
    presets: dict[str, Any] = {}
    pinned_order: list[int] = []
    pinned_idxs: set[int] = set()

    def _pin(idx: int) -> None:
        i_val = int(idx)
        if i_val not in pinned_idxs:
            pinned_idxs.add(i_val)
            pinned_order.append(i_val)

    preset_resps: list[Any] = []
    for q_text in ("", *EXAMPLE_QUERIES):
        resp = engine.recommend(
            history_item_idxs=(),
            query_text=q_text,
            top_k=12,
            xray_top_k=12,
        )
        presets[q_text] = _serialize_preset(resp)
        preset_resps.append(resp)
        for c in resp.recommendations:
            _pin(c.item_idx)

    # Pin representative showcase items (e.g. white shoes, dresses, jackets) after primary presets
    for extra_q in EXTRA_SHOWCASE_QUERIES:
        extra_resp = engine.recommend(
            history_item_idxs=(),
            query_text=extra_q,
            top_k=6,
            xray_top_k=6,
        )
        for c in extra_resp.recommendations:
            if classify_garment_slot(engine.catalog_df.iloc[int(c.item_idx)]) != "excluded":
                _pin(c.item_idx)

    for resp in preset_resps:
        for c in resp.xray_candidates:
            _pin(c.item_idx)

    selected_idxs = _select_curated_items(
        engine,
        pinned_idxs=pinned_idxs,
        max_items=max_items,
        pinned_order=pinned_order,
    )

    # Shared truncated SVD basis over [item_fused_emb; item_txt_emb] so txt_emb & emb share space
    sub_fused = engine.item_fused_emb[selected_idxs].astype(np.float32)
    sub_txt = engine.item_txt_emb[selected_idxs].astype(np.float32)
    stacked = np.vstack([sub_fused, sub_txt])
    proj_dim = min(int(emb_proj_dim), stacked.shape[0], stacked.shape[1])
    _, _, vt_mat = np.linalg.svd(stacked, full_matrices=False)
    proj_basis = vt_mat[:proj_dim].T.astype(np.float32)
    compact_emb = l2_normalize((sub_fused @ proj_basis).astype(np.float32))
    compact_txt_emb = l2_normalize((sub_txt @ proj_basis).astype(np.float32))

    # Recreate clean output structure
    if output_dir.exists():
        shutil.rmtree(output_dir)
    (output_dir / "data").mkdir(parents=True, exist_ok=True)
    thumbs_dir = output_dir / "thumbs"
    thumbs_dir.mkdir(parents=True, exist_ok=True)

    (output_dir / "README.md").write_text(STATIC_SPACE_README, encoding="utf-8")
    for asset in ("index.html", "styles.css", "app.js"):
        shutil.copy2(static_src / asset, output_dir / asset)

    # Export real item thumbnails + consolidated metadata + outfit tags
    cat_df = engine.catalog_df
    outfit_export = export_static_outfit_tags(cat_df)
    tags_by_idx = {int(t["item_idx"]): t for t in outfit_export["item_tags"]}
    intent_rules = export_static_intent_rules()

    bayes_prior_m = float(engine.feature_extractor.bayes_prior_m)
    global_mean_s1 = float(engine.feature_extractor.global_mean_rating_s1)
    items_payload: list[dict[str, Any]] = []
    for local_pos, item_idx in enumerate(selected_idxs):
        row = cat_df.iloc[item_idx]
        pil_img = engine.get_item_pil_image(item_idx)
        pil_img.save(
            thumbs_dir / f"{item_idx}.jpg",
            format="JPEG",
            quality=int(jpeg_quality),
            optimize=True,
        )

        title = str(row["title"])
        brand = str(row["brand"])
        cat_l2 = str(row["category_l2"])
        cat_l3 = str(row["category_l3"])
        rating_cnt = int(row["rating_count_s1"])
        raw_avg = (
            float(row["avg_rating_s1"]) if np.isfinite(row["avg_rating_s1"]) else global_mean_s1
        )
        bayes = (rating_cnt * raw_avg + bayes_prior_m * global_mean_s1) / (
            rating_cnt + bayes_prior_m
        )

        title_toks = sorted(set(tokenize(title)))
        l2_norm = strip_accents(cat_l2.lower()).strip()
        if l2_norm in COMPOSITE_L2_LABELS:
            cat_toks = sorted(set(tokenize(cat_l3)))
        else:
            cat_toks = sorted(set(tokenize(f"{cat_l2} {cat_l3}")))
        brand_toks = sorted(set(tokenize(brand)))

        ux, uy = engine.umap_coords[item_idx]
        tag = tags_by_idx[int(item_idx)]

        items_payload.append(
            {
                "item_idx": int(item_idx),
                "title": title,
                "brand": brand,
                "cat_l2": cat_l2,
                "cat_l3": cat_l3,
                "price": round(float(row["price"]), 2),
                "is_cold": bool(row["is_cold_test"]),
                "is_tail": bool(row["is_long_tail"]),
                "rating_count_s1_log": round(math.log1p(max(0, rating_cnt)), 4),
                "bayes_rating_s1": round(float(bayes), 4),
                "x": round(float(ux), 4),
                "y": round(float(uy), 4),
                "slot": tag["slot"],
                "aud": tag["aud"],
                "colors": tag["colors"],
                "vibes": tag["vibes"],
                "formality": int(tag["formality"]),
                "title_toks": title_toks,
                "cat_toks": cat_toks,
                "brand_toks": brand_toks,
                "txt_emb": [round(float(v), 3) for v in compact_txt_emb[local_pos].tolist()],
                "emb": [round(float(v), 3) for v in compact_emb[local_pos].tolist()],
            }
        )

    # Background UMAP points (group tail categories into "Other" to keep legend compact)
    umap_df = engine.umap_df
    cat_counts = umap_df["cluster_label"].astype(str).value_counts()
    top_cats = list(cat_counts.index[:8])
    top_cat_set = set(top_cats)
    mapped_labels = [
        lbl if lbl in top_cat_set else "Other"
        for lbl in umap_df["cluster_label"].astype(str).tolist()
    ]
    cat_names = sorted(set(mapped_labels))
    cat_to_id = {name: i for i, name in enumerate(cat_names)}
    categories_payload = [
        {
            "id": i,
            "name": name,
            "color": (
                "#8C847A"
                if name == "Other"
                else CATEGORY_PALETTE.get(name, FALLBACK_PALETTE[i % len(FALLBACK_PALETTE)])
            ),
        }
        for i, name in enumerate(cat_names)
    ]

    rng = np.random.default_rng(42)
    if len(umap_df) > max_umap_bg:
        bg_idxs = np.sort(rng.choice(len(umap_df), size=int(max_umap_bg), replace=False))
    else:
        bg_idxs = np.arange(len(umap_df), dtype=np.int64)

    umap_bg = [
        [
            round(float(umap_df.iloc[i]["x"]), 3),
            round(float(umap_df.iloc[i]["y"]), 3),
            int(cat_to_id[mapped_labels[i]]),
        ]
        for i in bg_idxs.tolist()
    ]

    benchmark_rows = _load_benchmark_rows(
        source=source,
        repo_root=repo_root,
        model_repo_id=model_repo_id,
        artifacts_dir=artifacts_dir,
    )

    payload = {
        "meta": {
            "total_catalog_items": int(engine.num_items),
            "curated_demo_items": len(items_payload),
            "model_repo_id": model_repo_id,
            "dataset_repo_id": DATASET_REPO_ID,
            "run_name": run_name,
            "emb_proj_dim": int(proj_dim),
        },
        "categories": categories_payload,
        "umap_bg": umap_bg,
        "items": items_payload,
        "presets": presets,
        "intent_rules": intent_rules,
        "outfit_rules": outfit_export["outfit_rules"],
        "lexicon": intent_rules["lexicon"],
        "benchmark": benchmark_rows,
    }
    json_path = output_dir / "data" / "demo_data.json"
    json_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")

    total_bytes = sum(p.stat().st_size for p in output_dir.rglob("*") if p.is_file())
    json_bytes = json_path.stat().st_size
    return {
        "output_dir": str(output_dir),
        "num_items": len(items_payload),
        "num_thumbs": len(list(thumbs_dir.glob("*.jpg"))),
        "num_presets": len(presets),
        "num_benchmark_rows": len(benchmark_rows),
        "demo_json_kb": round(json_bytes / 1024.0, 1),
        "total_kb": round(total_bytes / 1024.0, 1),
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build free HF Static Space bundle.")
    parser.add_argument("--source", choices=("hf", "local", "tiny"), default="hf")
    parser.add_argument("--artifacts-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("build/static_space"))
    parser.add_argument("--model-repo-id", type=str, default=MODEL_REPO_ID)
    parser.add_argument("--run-name", type=str, default=DEFAULT_RUN_NAME)
    parser.add_argument("--max-items", type=int, default=720)
    args = parser.parse_args(argv)

    summary = build_static_space(
        repo_root=REPO_ROOT,
        output_dir=args.output_dir,
        source=args.source,
        model_repo_id=args.model_repo_id,
        run_name=args.run_name,
        max_items=args.max_items,
        artifacts_dir=args.artifacts_dir,
    )
    print(f"Built HF Static Space bundle: {json.dumps(summary, indent=2)}")


if __name__ == "__main__":
    main()
