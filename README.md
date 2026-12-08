# Two-Stage Multimodal Fashion RecSys (SigLIP 2 LoRA + FAISS + LightGBM LambdaMART)

An end-to-end, zero-leakage **multimodal & bilingual (PT-BR / EN) fashion recommender system** with real-time **TreeSHAP Pipeline X-Ray** explainability and an interactive **Gradio 6 + Plotly 2D UMAP** storefront demo.

- **PT-BR Portfolio Presentation:** [README_PTBR.md](README_PTBR.md)
- **Model Card:** [MODEL_CARD.md](MODEL_CARD.md)
- **GitHub Repository:** https://github.com/pedrohbenetton/viberank
- **Hugging Face Model:** [`pedrohbenetton/siglip2-fashion-recsys-multilingual`](https://huggingface.co/pedrohbenetton/siglip2-fashion-recsys-multilingual)
- **Hugging Face Dataset:** [`pedrohbenetton/fashion-recsys-amazon23-multimodal`](https://huggingface.co/datasets/pedrohbenetton/fashion-recsys-amazon23-multimodal)
- **Hugging Face Space (Demo):** [`pedrohbenetton/fashion-recsys-two-stage-demo`](https://huggingface.co/spaces/pedrohbenetton/fashion-recsys-two-stage-demo)

---

## System Architecture

```mermaid
flowchart LR
    U["User Session: Click History + PT-BR/EN Vibe + Ref Image"] --> ENC["SigLIP 2 LoRA (Merged) + Hybrid PT-BR/EN Grounding"]
    ENC --> UVEC["Recency-Decayed User Vector (768-D L2-Norm)"]
    UVEC --> FAISS["Stage 1: FAISS IndexFlatIP (Top-100 Candidates)"]
    CAT["Catalog & Item Embeddings (Img + Txt + Fused)"] --> FAISS
    FAISS --> FEAT["SharedFeatureExtractor (18 Canonical Features, NaN-Safe)"]
    CAT --> FEAT
    COLLAB["Optional ALS / EASE^R (train_s1 only)"] --> FEAT
    FEAT --> LGBM["Stage 2: LightGBM LambdaMART Reranker"]
    LGBM --> SHAP["TreeSHAP pred_contrib=True (Top-3 Drivers)"]
    FAISS --> UMAP["2D UMAP Barycenter Trajectory"]
    SHAP --> UI["Gradio 6 Editorial Storefront + Pipeline X-Ray"]
    UMAP --> UI
```

### Key Design Highlights
- **Strict Zero-Leakage 4-Way Temporal Split:** `train_s1` (70% · 305,763) -> `train_s2` (10% · 42,336) -> `val` (10% · 40,606) -> `test` (10% · 44,357) across **24,767 items** and **433,062 interactions**. Catalog popularity/rating features (`rating_count_s1`, `avg_rating_s1`, `first_seen_ts_s1`) are computed strictly inside `train_s1`, keeping **2,824** cold-test items genuinely unseen (`NaN` stats).
- **Shared Training & Serving Feature Contract:** Both Stage 2 training and live serving invoke `SharedFeatureExtractor` (`src/reranker/features.py`) over the exact 18 features in `RERANKER_FEATURE_NAMES` (`src/contracts.py`).
- **Zero-Credit Local Development (`--profile tiny`):** Every module, baseline, reranker, and Gradio Space callback runs deterministically on CPU with synthetic/stub fixtures in `artifacts/tiny/` before ever touching a Colab GPU.

---

## Repository Map

```text
├── configs/
│   ├── tiny.yaml                  # Local CPU profile (500 items, 200 users, 0 Colab credits)
│   └── full.yaml                  # Production Colab profile (24,767 items, 433k interactions)
├── scripts/
│   └── deploy_hf.py               # Stage & publish Model Card + Gradio 6 HF Space
├── src/
│   ├── contracts.py               # Canonical schemas, validators, ArtifactPaths, vector math
│   ├── data/                      # Amazon 2023 curation, PT-BR/EN generator, tiny fixtures
│   ├── retrieval/                 # Hard-negative mining, SigLIP 2 LoRA trainer, FAISS + UMAP builder
│   ├── reranker/                  # SharedFeatureExtractor (18 features) & LightGBM LambdaMART trainer
│   ├── baselines/                 # Popularity, vectorized BM25, ALS, in-place EASE^R, Zero-Shot VLM
│   ├── eval/                      # Ranking metrics, bootstrap CIs, slice evaluator, benchmark CLI
│   └── serving/                   # TwoStageEngine (local/HF Hub + TreeSHAP + 2D trajectory)
├── space/
│   ├── app.py                     # Gradio 6 editorial storefront + Plotly UMAP + Pipeline X-Ray
│   └── theme.css                  # Editorial e-commerce styling
├── notebooks/
│   ├── 01_colab_build_dataset.ipynb
│   └── 02_colab_train_and_eval.ipynb
└── tests/                         # Phase 0 contracts + Track A/B/C/D test suites
```

---

## Quickstart

### 1. Local CPU Workflow (`--profile tiny`)

```bash
# Install base + space + dev dependencies via uv
uv sync --extra baselines --extra space --extra dev

# Run full verification suite
uv run ruff check src space tests scripts
uv run pytest -v

# Run CPU benchmark on tiny profile
uv run python -m src.eval.run_benchmark --config configs/tiny.yaml

# Launch the interactive Gradio Space locally
uv run python -m space.app
```

### 2. Full Scale Workflow (`--profile full` on Colab)

1. [`notebooks/01_colab_build_dataset.ipynb`](notebooks/01_colab_build_dataset.ipynb): curated `McAuley-Lab/Amazon-Reviews-2023` (`Clothing_Shoes_and_Jewelry`), generated 8,000 item-disjoint PT-BR/EN queries, validated zero leakage, and pushed `data/*.parquet` to HF Hub.
2. [`notebooks/02_colab_train_and_eval.ipynb`](notebooks/02_colab_train_and_eval.ipynb): mined 2-level hard negatives, fine-tuned `google/siglip2-base-patch16-224` across 4 LoRA ablations, tuned multimodal fusion (`best_alpha = 0.45`), built `FAISS IndexFlatIP(768)` + UMAP 2D, trained Stage 2 LightGBM LambdaMART (`best_iteration = 31`), evaluated all 11 models, and pushed artifacts to HF Hub.

---

## Full-Catalog Benchmark (`test` Split — 24,767 Items)

| Model / Ablation | Overall NDCG@10 | Recall@10 | Recall@50 | MRR@10 | Warm NDCG@10 | Cold Recall@10 | Long-Tail NDCG@10 | PT-BR Recall@10 | Coverage@10 | ILD@10 | P50 (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `popularity` | 0.0259 | 0.0261 | 0.0453 | 0.0437 | 0.0318 | 0.0000 | 0.0000 | 0.0010 | 0.0006 | 0.9406 | 1.71 |
| `bm25` | 0.0051 | 0.0082 | 0.0247 | 0.0066 | 0.0054 | 0.0054 | 0.0042 | 0.0800 | 0.7630 | 0.8124 | 3.61 |
| `als` | 0.0070 | 0.0101 | 0.0251 | 0.0096 | 0.0085 | 0.0000 | 0.0000 | 0.0000 | 0.1103 | 0.8643 | 4.37 |
| `ease` | 0.0190 | 0.0228 | 0.0395 | 0.0281 | 0.0232 | 0.0000 | 0.0005 | 0.0000 | 0.4382 | 0.9201 | 2.76 |
| `siglip2_zeroshot` | 0.0027 | 0.0045 | 0.0140 | 0.0035 | 0.0027 | 0.0030 | 0.0023 | 0.0140 | 0.4707 | 0.8825 | 7.97 |
| `marqo_fashionsiglip_zeroshot` | 0.0039 | 0.0062 | 0.0195 | 0.0054 | 0.0039 | 0.0060 | 0.0030 | 0.0200 | 0.5849 | 0.8652 | 7.84 |
| `siglip2_ft_text` | 0.0034 | 0.0051 | 0.0140 | 0.0047 | 0.0035 | 0.0041 | 0.0027 | 0.0060 | 0.6027 | 0.8259 | 7.96 |
| `siglip2_ft_image` | 0.0025 | 0.0043 | 0.0120 | 0.0033 | 0.0023 | 0.0038 | 0.0016 | 0.0040 | 0.9208 | 0.8878 | 8.20 |
| `siglip2_ft_multimodal_no_hn` | 0.0041 | 0.0064 | 0.0183 | 0.0054 | 0.0041 | 0.0056 | 0.0035 | 0.0020 | 0.8851 | 0.8023 | 7.99 |
| `siglip2_ft_multimodal_hn_ptbr` | 0.0030 | 0.0048 | 0.0113 | 0.0041 | 0.0030 | 0.0046 | 0.0024 | 0.0010 | 0.8450 | 0.7730 | 7.82 |
| `two_stage_complete` | **0.0046** | **0.0067** | 0.0144 | **0.0067** | **0.0055** | 0.0023 | 0.0016 | 0.0010 | 0.7197 | 0.7876 | 15.33 |

### Key Takeaways
- **Cold-Start & Long-Tail Rescue:** `popularity`, `als`, and `ease` score `0.0000` on unseen cold items, whereas multimodal LoRA (`siglip2_ft_multimodal_no_hn`) improves `Overall NDCG@10` by **+52%** (`0.0027 -> 0.0041`), `Cold Recall@10` by **+87%** (`0.0030 -> 0.0056`), and `Long-Tail NDCG@10` by **+52%** (`0.0023 -> 0.0035`, beating `Marqo-FashionSigLIP` zero-shot) across **88.5%** of the catalog.
- **Stage 2 Reranking Gain:** `two_stage_complete` lifts `Overall NDCG@10` by **+53%** (`0.0030 -> 0.0046`) and `Warm NDCG@10` by **+83%** (`0.0030 -> 0.0055`) over its Stage 1 retriever at **15.33 ms P50**.
- **Ablation Insights:** Mining visually close hard negatives (`hn_ptbr`) introduced substitute false negatives that compressed Stage 1 `Recall@50` (`0.0183 -> 0.0113`), while the 2.2% PT-BR training pair ratio drifted cross-lingual alignment — motivating hybrid PT-BR/EN lexicon grounding in `TwoStageEngine` (`src/serving/pipeline.py`).
