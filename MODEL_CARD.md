---
language:
  - en
  - pt
license: apache-2.0
library_name: transformers
base_model: google/siglip2-base-patch16-224
datasets:
  - pedrohbenetton/fashion-recsys-amazon23-multimodal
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

Multimodal, bilingual (**EN / PT-BR**) two-stage fashion recommender system trained on curated Amazon Reviews 2023 (`Clothing_Shoes_and_Jewelry`: **24,767** items, **433,062** interactions, **8,000** item-disjoint PT-BR queries) with strict zero-leakage temporal evaluation.

- **Base Vision-Language Backbone:** `google/siglip2-base-patch16-224` (768-D embeddings, LoRA `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, merged via `merge_and_unload()`)
- **Stage 1 Retrieval:** Multimodal fused item embeddings `L2Norm(alpha * item_img + (1 - alpha) * item_txt)` with validation-tuned **`alpha = 0.45`** (default `0.55`) indexed in `faiss.IndexFlatIP(768)`
- **Stage 2 Reranking:** Out-of-time `LightGBM LambdaMART` (`objective="lambdarank"`, `num_train_groups=674`, `num_val_groups=665`, `best_iteration=31`) trained on 18 shared session, visual-text similarity, price, popularity, and collaborative features (`src/reranker/features.py`) with native `NaN` handling for cold-start entities and exact **TreeSHAP** (`pred_contrib=True`) explanations

---

## Architecture

1. **Stage 1 — Multimodal Candidate Generation (`FAISS IndexFlatIP`):**
   - Encodes user click history via exponential recency decay (`decay = 0.75`) fused with optional PT-BR/EN text query or uploaded reference image (`query_beta = 0.60`).
   - Retrieves top-100 candidates in ~8 ms P50 latency over all 24,767 items, supporting cold-start items and zero-history vibe queries natively.
2. **Stage 2 — Feature-Rich LambdaMART Reranker (`LightGBM` + `TreeSHAP`):**
   - Computes 18 canonical features (`RERANKER_FEATURE_NAMES`) covering Stage 1 cosine scores, image/text user alignment, recent-5 click similarities, L2/L3 category & brand affinity, log price & relative price drift, Bayesian-smoothed `train_s1` ratings, and optional ALS / EASE^R collaborative scores (emitted as `NaN` for cold-start users/items).
   - Reranks top-100 candidates in ~15 ms P50 E2E and outputs exact per-item top-3 TreeSHAP feature contributions.

---

## Zero-Leakage 4-Way Temporal Split

All **433,062** interactions are globally ordered by `timestamp` across four non-overlapping time windows:

| Split | Fraction | Interactions | Role | Leakage Guards |
| --- | --- | --- | --- | --- |
| `train_s1` | 70% | 305,763 | Stage 1 SigLIP 2 LoRA pairs, hard negatives, ALS/EASE^R, catalog `*_s1` stats | Strictly earliest window (`max_ts(train_s1) <= min_ts(train_s2)`) |
| `train_s2` | 10% | 42,336 | Out-of-time Stage 2 LightGBM LambdaMART training | Uses Stage 1 candidates retrieved without future stats |
| `val` | 10% | 40,606 | Fusion `alpha` tuning (`best_alpha = 0.45`) & early stopping | Strictly after `train_s2` |
| `test` | 10% | 44,357 | Final evaluation (`overall`, `warm`, `item_cold_start`, `long_tail`) | **2,824** cold-test items have `rating_count_s1 == 0` & `NaN` `avg_rating_s1` |

PT-BR/EN bilingual search queries (`ptbr_queries.parquet`: `train=6,000`, `val=1,000`, `test=1,000`) enforce **item-disjoint** splits (`enforce_item_disjoint_splits: true`).

---

## Benchmark Results (Full Profile — `test` Split, 24,767 Items)

Full-catalog ranking across all **24,767** items (`configs/full.yaml`, evaluated on Google Colab T4):

| Model / Variant | Overall NDCG@10 | Recall@10 | Recall@50 | MRR@10 | Warm NDCG@10 | Cold Recall@10 | Cold NDCG@10 | Long-Tail NDCG@10 | PT-BR Recall@10 | Coverage@10 | ILD@10 | P50 (ms) | P95 (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `popularity` | 0.0259 | 0.0261 | 0.0453 | 0.0437 | 0.0318 | 0.0000 | 0.0000 | 0.0000 | 0.0010 | 0.0006 | 0.9406 | 1.71 | 2.49 |
| `bm25` | 0.0051 | 0.0082 | 0.0247 | 0.0066 | 0.0054 | 0.0054 | 0.0028 | 0.0042 | 0.0800 | 0.7630 | 0.8124 | 3.61 | 6.27 |
| `als` | 0.0070 | 0.0101 | 0.0251 | 0.0096 | 0.0085 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.1103 | 0.8643 | 4.37 | 11.97 |
| `ease` | 0.0190 | 0.0228 | 0.0395 | 0.0281 | 0.0232 | 0.0000 | 0.0000 | 0.0005 | 0.0000 | 0.4382 | 0.9201 | 2.76 | 3.80 |
| `siglip2_zeroshot` | 0.0027 | 0.0045 | 0.0140 | 0.0035 | 0.0027 | 0.0030 | 0.0015 | 0.0023 | 0.0140 | 0.4707 | 0.8825 | 7.97 | 16.00 |
| `marqo_fashionsiglip_zeroshot` | 0.0039 | 0.0062 | 0.0195 | 0.0054 | 0.0039 | 0.0060 | 0.0032 | 0.0030 | 0.0200 | 0.5849 | 0.8652 | 7.84 | 15.85 |
| `siglip2_ft_text` | 0.0034 | 0.0051 | 0.0140 | 0.0047 | 0.0035 | 0.0041 | 0.0022 | 0.0027 | 0.0060 | 0.6027 | 0.8259 | 7.96 | 16.22 |
| `siglip2_ft_image` | 0.0025 | 0.0043 | 0.0120 | 0.0033 | 0.0023 | 0.0038 | 0.0020 | 0.0016 | 0.0040 | 0.9208 | 0.8878 | 8.20 | 16.53 |
| `siglip2_ft_multimodal_no_hn` | 0.0041 | 0.0064 | 0.0183 | 0.0054 | 0.0041 | 0.0056 | 0.0027 | 0.0035 | 0.0020 | 0.8851 | 0.8023 | 7.99 | 16.16 |
| `siglip2_ft_multimodal_hn_ptbr` | 0.0030 | 0.0048 | 0.0113 | 0.0041 | 0.0030 | 0.0046 | 0.0023 | 0.0024 | 0.0010 | 0.8450 | 0.7730 | 7.82 | 15.64 |
| `two_stage_complete` | **0.0046** | **0.0067** | 0.0144 | **0.0067** | **0.0055** | 0.0023 | 0.0008 | 0.0016 | 0.0010 | 0.7197 | 0.7876 | 15.33 | 29.58 |

### Key Findings & Ablation Analysis

1. **Warm Concentration vs. Cold-Start / Long-Tail Coverage:** Collaborative and popularity baselines (`popularity`: `0.0259`, `ease`: `0.0190`) excel on repeated warm purchases, but score `0.0000` on `Cold Recall@10` and `0.0000`–`0.0005` on `Long-Tail NDCG@10`. Moreover, `popularity` surfaces only **0.06%** of the catalog (`Coverage@10 = 0.0006`).
2. **Multimodal LoRA Lift Over Zero-Shot SigLIP 2:** Joint image+text fine-tuning (`siglip2_ft_multimodal_no_hn`) improves `Overall NDCG@10` by **+52%** (`0.0027 -> 0.0041`), `Cold Recall@10` by **+87%** (`0.0030 -> 0.0056`), `Long-Tail NDCG@10` by **+52%** (`0.0023 -> 0.0035`, surpassing `marqo_fashionsiglip_zeroshot` at `0.0030`), and catalog coverage from **47.1% to 88.5%**.
3. **Stage 2 LambdaMART Reranker Lift:** Adding the out-of-time LightGBM reranker (`two_stage_complete`) over its Stage 1 retriever (`siglip2_ft_multimodal_hn_ptbr`) boosts `Overall NDCG@10` by **+53%** (`0.0030 -> 0.0046`), `Overall MRR@10` by **+63%** (`0.0041 -> 0.0067`), and `Warm NDCG@10` by **+83%** (`0.0030 -> 0.0055`) at **15.33 ms P50** / **29.58 ms P95** latency. Note: popularity/Bayesian `*_s1` features tilt Stage 2 toward warm items (`Cold Recall@10: 0.0046 -> 0.0023`), highlighting cold-item calibration as an explicit production lever.
4. **Honest Ablation Diagnostics (Hard Negatives & Cross-Lingual Drift):**
   - *False-Negative Collision in Fashion:* `siglip2_ft_multimodal_no_hn` (`0.0041`, `Recall@50 = 0.0183`) outperformed `multimodal_hn_ptbr` (`0.0030`, `Recall@50 = 0.0113`), because nearest-neighbor hard negatives in apparel are frequently valid substitutes (false negatives), over-penalizing candidate recall.
   - *PT-BR Subspace Drift:* Training pairs were 97.8% English item-to-item transitions (`267,625`) vs. 2.2% PT-BR queries (`6,000`), drifting zero-shot multilingual alignment (`PT-BR Recall@10: 0.0140 -> 0.0010`). In the live Gradio Space, `TwoStageEngine` mitigates this via **hybrid bilingual query grounding** (combining SigLIP 2 embeddings with the bilingual PT-BR/EN catalog lexicon centroid).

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

    # Multimodal catalog item fusion (best_alpha = 0.45 tuned on val)
    fused_emb = torch.nn.functional.normalize(0.45 * img_emb + 0.55 * txt_emb[:1], dim=-1)
```

---

## Bias, Limitations & Responsible Use

- **Catalog & Language Skew:** Product titles and metadata originate from English Amazon Reviews 2023 listings; PT-BR query alignment relies on curated bilingual fashion templates and fine-tuning pairs rather than native Brazilian e-commerce click logs.
- **Popularity & Position Dynamics:** Despite `train_s1`-only metadata isolation and long-tail slice tracking, historical review counts reflect Amazon platform exposure bias.
- **Intended Scope:** Designed for fashion discovery research, cold-start multimodal retrieval benchmarking, and explainable recommendation demos—not automated pricing, demographic profiling, or high-stakes decision making.
