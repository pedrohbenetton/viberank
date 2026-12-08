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
from src.contracts import l2_normalize  # noqa: E402
from src.serving.pipeline import (  # noqa: E402
    TwoStageEngine,
    _build_ptbr_to_en_lexicon,
    _tokenize,
)

MODEL_REPO_ID = "pedrohbenetton/siglip2-fashion-recsys-multilingual"
DATASET_REPO_ID = "pedrohbenetton/fashion-recsys-amazon23-multimodal"
DEFAULT_RUN_NAME = "siglip2_ft_multimodal_hn_ptbr"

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
  (`FAISS IndexFlatIP`, 24,767 catalog items).
- **Stage 2 Reranker:** Out-of-time **LightGBM LambdaMART** (`best_iteration=31`)
  with exact **TreeSHAP** (`pred_contrib=True`) feature drivers.
- **Full Python Gradio 6 App:** Available in [`pedrohbenetton/viberank`](https://github.com/pedrohbenetton/viberank).
"""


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
    pinned_idxs: set[int],
    max_items: int,
    seed: int = 42,
) -> list[int]:
    rng = np.random.default_rng(seed)
    n_total = engine.num_items
    target = min(n_total, max(len(pinned_idxs), int(max_items)))
    selected: list[int] = sorted(pinned_idxs)
    selected_set = set(selected)

    if len(selected) >= target:
        return selected

    # Guarantee cold-start & long-tail representation, then stratify by category_l2
    cat_df = engine.catalog_df
    cold_pool = [int(i) for i in np.where(engine._is_cold)[0] if int(i) not in selected_set]
    tail_pool = [int(i) for i in np.where(engine._is_tail)[0] if int(i) not in selected_set]
    for pool, quota in ((cold_pool, max(20, target // 10)), (tail_pool, max(30, target // 6))):
        if pool and len(selected) < target:
            take = min(len(pool), quota, target - len(selected))
            chosen = rng.choice(pool, size=take, replace=False)
            for i in chosen.tolist():
                if int(i) not in selected_set:
                    selected_set.add(int(i))
                    selected.append(int(i))

    # Stratified sample across category_l2
    remaining = target - len(selected)
    if remaining > 0:
        cat_groups: dict[str, list[int]] = {}
        for idx_val, cat_name in enumerate(cat_df["category_l2"].astype(str).tolist()):
            if idx_val not in selected_set:
                cat_groups.setdefault(cat_name, []).append(idx_val)
        cat_names = sorted(cat_groups.keys())
        for g_list in cat_groups.values():
            rng.shuffle(g_list)
        cursor = {name: 0 for name in cat_names}
        while len(selected) < target:
            progressed = False
            for name in cat_names:
                pos = cursor[name]
                g_list = cat_groups[name]
                if pos < len(g_list):
                    item_i = g_list[pos]
                    cursor[name] = pos + 1
                    selected_set.add(item_i)
                    selected.append(item_i)
                    progressed = True
                    if len(selected) >= target:
                        break
            if not progressed:
                break

    return sorted(selected)


def _load_benchmark_rows(
    source: Literal["hf", "tiny"],
    repo_root: Path,
    model_repo_id: str,
) -> list[dict[str, Any]]:
    from huggingface_hub import hf_hub_download

    rows: list[dict[str, Any]] = []
    for model_name in BENCHMARK_MODELS:
        data: dict[str, Any] | None = None
        if source == "hf":
            try:
                p = hf_hub_download(
                    repo_id=model_repo_id,
                    filename=f"eval/metrics_{model_name}.json",
                    repo_type="model",
                )
                data = json.loads(Path(p).read_text(encoding="utf-8"))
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
    source: Literal["hf", "tiny"] = "hf",
    model_repo_id: str = MODEL_REPO_ID,
    run_name: str = DEFAULT_RUN_NAME,
    max_items: int = 360,
    max_umap_bg: int = 2500,
    emb_proj_dim: int = 32,
    jpeg_quality: int = 74,
) -> dict[str, Any]:
    """Assemble a ready-to-deploy HF Static Space folder in ``output_dir``."""
    repo_root = Path(repo_root).resolve()
    output_dir = Path(output_dir).resolve()
    static_src = repo_root / "space_static"
    for req in ("index.html", "styles.css", "app.js"):
        if not (static_src / req).is_file():
            raise FileNotFoundError(f"Missing static asset: {static_src / req}")

    if source == "hf":
        engine = TwoStageEngine.from_hf_hub(
            repo_id=model_repo_id,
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
    pinned_idxs: set[int] = set()
    for q_text in ("", *EXAMPLE_QUERIES):
        resp = engine.recommend(
            history_item_idxs=(),
            query_text=q_text,
            top_k=12,
            xray_top_k=12,
        )
        presets[q_text] = _serialize_preset(resp)
        for c in resp.recommendations:
            pinned_idxs.add(int(c.item_idx))
        for c in resp.xray_candidates:
            pinned_idxs.add(int(c.item_idx))

    selected_idxs = _select_curated_items(engine, pinned_idxs=pinned_idxs, max_items=max_items)

    # Truncated SVD projection preserving relative cosine geometry in 32-D
    sub_emb = engine.item_fused_emb[selected_idxs].astype(np.float32)
    proj_dim = min(int(emb_proj_dim), sub_emb.shape[0], sub_emb.shape[1])
    u_mat, s_vals, _ = np.linalg.svd(sub_emb, full_matrices=False)
    compact_emb = l2_normalize((u_mat[:, :proj_dim] * s_vals[:proj_dim]).astype(np.float32))

    # Recreate clean output structure
    if output_dir.exists():
        shutil.rmtree(output_dir)
    (output_dir / "data").mkdir(parents=True, exist_ok=True)
    thumbs_dir = output_dir / "thumbs"
    thumbs_dir.mkdir(parents=True, exist_ok=True)

    (output_dir / "README.md").write_text(STATIC_SPACE_README, encoding="utf-8")
    for asset in ("index.html", "styles.css", "app.js"):
        shutil.copy2(static_src / asset, output_dir / asset)

    # Export real item thumbnails + metadata
    cat_df = engine.catalog_df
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

        cat_tokens = sorted(set(_tokenize(f"{cat_l2} {cat_l3}")))
        all_tokens = sorted(set(_tokenize(f"{title} {brand}")) | set(cat_tokens))
        ux, uy = engine.umap_coords[item_idx]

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
                "toks": all_tokens,
                "ctoks": cat_tokens,
                "emb": [round(float(v), 4) for v in compact_emb[local_pos].tolist()],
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

    lexicon = _build_ptbr_to_en_lexicon()
    benchmark_rows = _load_benchmark_rows(
        source=source, repo_root=repo_root, model_repo_id=model_repo_id
    )

    payload = {
        "meta": {
            "total_catalog_items": int(engine.num_items),
            "curated_demo_items": len(items_payload),
            "model_repo_id": model_repo_id,
            "dataset_repo_id": DATASET_REPO_ID,
            "run_name": run_name,
        },
        "categories": categories_payload,
        "umap_bg": umap_bg,
        "items": items_payload,
        "presets": presets,
        "lexicon": lexicon,
        "benchmark": benchmark_rows,
    }
    json_path = output_dir / "data" / "demo_data.json"
    json_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")

    total_bytes = sum(p.stat().st_size for p in output_dir.rglob("*") if p.is_file())
    return {
        "output_dir": str(output_dir),
        "num_items": len(items_payload),
        "num_thumbs": len(list(thumbs_dir.glob("*.jpg"))),
        "num_presets": len(presets),
        "num_benchmark_rows": len(benchmark_rows),
        "total_kb": round(total_bytes / 1024.0, 1),
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build free HF Static Space bundle.")
    parser.add_argument("--source", choices=("hf", "tiny"), default="hf")
    parser.add_argument("--output-dir", type=Path, default=Path("build/static_space"))
    parser.add_argument("--model-repo-id", type=str, default=MODEL_REPO_ID)
    parser.add_argument("--run-name", type=str, default=DEFAULT_RUN_NAME)
    parser.add_argument("--max-items", type=int, default=360)
    args = parser.parse_args(argv)

    summary = build_static_space(
        repo_root=REPO_ROOT,
        output_dir=args.output_dir,
        source=args.source,
        model_repo_id=args.model_repo_id,
        run_name=args.run_name,
        max_items=args.max_items,
    )
    print(f"Built HF Static Space bundle: {json.dumps(summary, indent=2)}")


if __name__ == "__main__":
    main()
