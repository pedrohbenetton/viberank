---
language:
  - en
  - pt
license: apache-2.0
library_name: transformers
base_model: google/siglip2-base-patch16-224
datasets:
  - McAuley-Lab/Amazon-Reviews-2023
tags:
  - recsys
  - recommender-system
  - multimodal
  - fashion
  - siglip2
  - lora
  - faiss
  - lightgbm
  - lambdarank
  - treeshap
  - two-stage-retrieval
  - portuguese
metrics:
  - recall
  - ndcg
  - mrr
---

# SigLIP 2 LoRA Multimodal Fashion RecSys (Two-Stage Retrieval + LambdaMART Reranker)

Multimodal, bilingual (**EN / PT-BR**) two-stage fashion recommender system trained on curated Amazon Reviews 2023 (`Clothing_Shoes_and_Jewelry`) with strict zero-leakage temporal evaluation.

- **Base Vision-Language Backbone:** `google/siglip2-base-patch16-224` (768-D embeddings, LoRA `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, merged via `merge_and_unload()`)
- **Stage 1 Retrieval:** Multimodal fused item embeddings `L2Norm(alpha * item_img + (1 - alpha) * item_txt)` (`alpha = 0.55` default, tuned on `val`) indexed in `faiss.IndexFlatIP(768)`
- **Stage 2 Reranking:** Out-of-time `LightGBM LambdaMART` (`objective="lambdarank"`) trained on 18 shared session, visual-text similarity, price, popularity, and collaborative features (`src/reranker/features.py`) with native `NaN` handling for cold-start entities and exact **TreeSHAP** (`pred_contrib=True`) explanations

---

## Architecture

1. **Stage 1 — Multimodal Candidate Generation (`FAISS IndexFlatIP`):**
   - Encodes user click history via exponential recency decay (`decay = 0.75`) fused with optional PT-BR/EN text query or uploaded reference image (`query_beta = 0.60`).
   - Retrieves top-100 candidates in sub-millisecond latency, supporting cold-start items and zero-history vibe queries natively.
2. **Stage 2 — Feature-Rich LambdaMART Reranker (`LightGBM` + `TreeSHAP`):**
   - Computes 18 canonical features (`RERANKER_FEATURE_NAMES`) covering Stage 1 cosine scores, image/text user alignment, recent-5 click similarities, L2/L3 category & brand affinity, log price & relative price drift, Bayesian-smoothed `train_s1` ratings, and optional ALS / EASE^R collaborative scores (emitted as `NaN` for cold-start users/items).
   - Reranks top-100 candidates and outputs exact per-item top-3 TreeSHAP feature contributions.

---

## Zero-Leakage 4-Way Temporal Split

All interactions are globally ordered by `timestamp` across four non-overlapping time windows:

| Split | Fraction | Role | Leakage Guards |
| --- | --- | --- | --- |
| `train_s1` | 70% | Stage 1 SigLIP 2 LoRA pairs, hard negatives, ALS/EASE^R, catalog `*_s1` stats | Strictly earliest window (`max_ts(train_s1) <= min_ts(train_s2)`) |
| `train_s2` | 10% | Out-of-time Stage 2 LightGBM LambdaMART training | Uses Stage 1 candidates retrieved without future stats |
| `val` | 10% | Fusion `alpha` tuning & early stopping | Strictly after `train_s2` |
| `test` | 10% | Final evaluation (`overall`, `warm`, `item_cold_start`, `long_tail`) | Cold-test items (`10%`) have `rating_count_s1 == 0` & `NaN` `avg_rating_s1` |

PT-BR/EN bilingual search queries (`ptbr_queries.parquet`) enforce **item-disjoint** `train` / `val` / `test` splits (`enforce_item_disjoint_splits: true`).

---

## Benchmark Results (Template — Full Profile)

> Populate after running `notebooks/02_colab_train_and_eval.ipynb` on `configs/full.yaml` (L4 GPU).

| Model / Variant | Type | Recall@10 | Recall@50 | NDCG@10 | MRR@10 | Coverage@10 | ILD@10 | Cold-Start NDCG@10 | PT-BR NDCG@10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `popularity` | Baseline | TBD | TBD | TBD | TBD | TBD | TBD | TBD | N/A |
| `bm25` | Baseline | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| `als` | Baseline | TBD | TBD | TBD | TBD | TBD | TBD | TBD | N/A |
| `ease` | Baseline | TBD | TBD | TBD | TBD | TBD | TBD | TBD | N/A |
| `siglip2_zeroshot` | Baseline | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| `marqo_fashionsiglip_zeroshot` | Baseline | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| `siglip2_ft_text` | Ablation | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| `siglip2_ft_image` | Ablation | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| `siglip2_ft_multimodal_no_hn` | Ablation | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| `siglip2_ft_multimodal_hn_ptbr` | Ablation | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| `two_stage_complete` | **Full System** | **TBD** | **TBD** | **TBD** | **TBD** | **TBD** | **TBD** | **TBD** | **TBD** |

---

## Quickstart (`transformers`)

```python
import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor

MODEL_ID = "pedrohbenetton/siglip2-fashion-recsys-multilingual"  # merged LoRA checkpoint
processor = AutoProcessor.from_pretrained(MODEL_ID)
model = AutoModel.from_pretrained(MODEL_ID).eval()

queries = [
    "tênis minimalista branco casual",
    "tailored black leather boots",
]
text_inputs = processor(
    text=queries,
    padding="max_length",
    max_length=64,
    truncation=True,
    return_tensors="pt",
)

image = Image.open("sample_garment.jpg").convert("RGB")
image_inputs = processor(images=[image], return_tensors="pt")

with torch.no_grad():
    txt_emb = model.get_text_features(**text_inputs)
    txt_emb = torch.nn.functional.normalize(txt_emb, dim=-1)

    img_emb = model.get_image_features(**image_inputs)
    img_emb = torch.nn.functional.normalize(img_emb, dim=-1)

    # Multimodal catalog item fusion (alpha = 0.55)
    fused_emb = torch.nn.functional.normalize(0.55 * img_emb + 0.45 * txt_emb[:1], dim=-1)
```

---

## Bias, Limitations & Responsible Use

- **Catalog & Language Skew:** Product titles and metadata originate from English Amazon Reviews 2023 listings; PT-BR query alignment relies on curated bilingual fashion templates and fine-tuning pairs rather than native Brazilian e-commerce click logs.
- **Popularity & Position Dynamics:** Despite `train_s1`-only metadata isolation and long-tail slice tracking, historical review counts reflect Amazon platform exposure bias.
- **Intended Scope:** Designed for fashion discovery research, cold-start multimodal retrieval benchmarking, and explainable recommendation demos—not automated pricing, demographic profiling, or high-stakes decision making.
