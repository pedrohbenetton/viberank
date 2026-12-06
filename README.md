# Two-Stage Multimodal Fashion RecSys (SigLIP 2 LoRA + FAISS + LightGBM LambdaMART)

An end-to-end, zero-leakage **multimodal & bilingual (PT-BR / EN) fashion recommender system** with real-time **TreeSHAP Pipeline X-Ray** explainability and an interactive **Gradio 6 + Plotly 2D UMAP** storefront demo.

- **PT-BR Portfolio Presentation:** [README_PTBR.md](README_PTBR.md)
- **Model Card:** [MODEL_CARD.md](MODEL_CARD.md)
- **GitHub Repository:** https://github.com/pedrohbenetton/viberank
- **Hugging Face Model / Dataset / Space:** `pedrohbenetton/siglip2-fashion-recsys-multilingual` · `pedrohbenetton/fashion-recsys-amazon23-multimodal` · `pedrohbenetton/fashion-recsys-two-stage-demo`

---

## System Architecture

```mermaid
flowchart LR
    U["User Session: Click History + PT-BR/EN Vibe + Ref Image"] --> ENC["SigLIP 2 LoRA (Merged) / Local Fallback Encoder"]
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
- **Strict Zero-Leakage 4-Way Temporal Split:** `train_s1` (70%) -> `train_s2` (10%) -> `val` (10%) -> `test` (10%). Catalog popularity/rating features (`rating_count_s1`, `avg_rating_s1`, `first_seen_ts_s1`) are computed strictly inside `train_s1`, keeping `10%` cold-test items genuinely unseen (`NaN` stats).
- **Shared Training & Serving Feature Contract:** Both Stage 2 training and live serving invoke `SharedFeatureExtractor` (`src/reranker/features.py`) over the exact 18 features in `RERANKER_FEATURE_NAMES` (`src/contracts.py`).
- **Zero-Credit Local Development (`--profile tiny`):** Every module, baseline, reranker, and Gradio Space callback runs deterministically on CPU with synthetic/stub fixtures in `artifacts/tiny/` before ever touching a Colab L4 GPU.

---

## Repository Map

```text
├── configs/
│   ├── tiny.yaml                  # Local CPU profile (500 items, 200 users, 0 Colab credits)
│   └── full.yaml                  # Production Colab L4 profile (25k items, 40k users)
├── src/
│   ├── contracts.py               # Canonical schemas, validators, ArtifactPaths, vector math
│   ├── data/                      # Amazon 2023 curation, PT-BR/EN generator, tiny fixtures
│   ├── retrieval/                 # Hard-negative mining, SigLIP 2 LoRA trainer, FAISS + UMAP builder
│   ├── reranker/                  # SharedFeatureExtractor (18 features) & LightGBM LambdaMART trainer
│   ├── baselines/                 # Popularity, BM25, ALS, EASE^R, Zero-Shot SigLIP 2 / Marqo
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
uv run ruff check src space tests
uv run pytest -v

# Run CPU benchmark on tiny profile
uv run python -m src.eval.run_benchmark --config configs/tiny.yaml

# Launch the interactive Gradio Space locally
uv run python -m space.app
```

### 2. Full Scale Workflow (`--profile full` on Colab L4)

1. Run [`notebooks/01_colab_build_dataset.ipynb`](notebooks/01_colab_build_dataset.ipynb) to curate `McAuley-Lab/Amazon-Reviews-2023` (`Clothing_Shoes_and_Jewelry`), generate item-disjoint PT-BR/EN search queries, validate zero leakage, and push the dataset to Hugging Face Hub.
2. Run [`notebooks/02_colab_train_and_eval.ipynb`](notebooks/02_colab_train_and_eval.ipynb) to mine 2-level hard negatives, fine-tune `google/siglip2-base-patch16-224` with LoRA, run all ablations, build the fused FAISS + UMAP 2D index, train LightGBM LambdaMART, run the full benchmark, and push artifacts to Hugging Face Hub.

---

## Benchmark Table (Placeholder — Full Profile)

| Model / Ablation | Recall@10 | Recall@50 | NDCG@10 | MRR@10 | Coverage@10 | ILD@10 | Cold-Start NDCG@10 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `popularity` | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| `bm25` | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| `als` | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| `ease` | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| `siglip2_zeroshot` | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| `marqo_fashionsiglip_zeroshot` | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| `siglip2_ft_text` | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| `siglip2_ft_image` | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| `siglip2_ft_multimodal_no_hn` | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| `siglip2_ft_multimodal_hn_ptbr` | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| `two_stage_complete` | **TBD** | **TBD** | **TBD** | **TBD** | **TBD** | **TBD** | **TBD** |
