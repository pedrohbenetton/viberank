# Sistema de Recomendação Multimodal em Dois Estágios para Moda (SigLIP 2 LoRA + FAISS + LightGBM LambdaMART)

Projeto de **RecSys Multimodal Bilíngue (PT-BR / EN)** construído com rigor de produção: split temporal estrito com **zero vazamento de dados (zero-leakage)**, recuperação vetorial de baixa latência em **FAISS**, re-ranqueamento **Learning-to-Rank (LightGBM LambdaMART)** e explicabilidade em tempo real via **TreeSHAP** em uma vitrine interativa **Gradio 6 + Plotly**.

- **Documentação Técnica (EN):** [README.md](README.md)
- **Model Card (Hugging Face Hub):** [MODEL_CARD.md](MODEL_CARD.md)
- **Repositório GitHub (VibeRank):** https://github.com/pedrohbenetton/viberank
- **Demo Interativa (Hugging Face Space):** [`pedrohbenetton/fashion-recsys-two-stage-demo`](https://huggingface.co/spaces/pedrohbenetton/fashion-recsys-two-stage-demo)
- **Modelo no Hugging Face Hub:** [`pedrohbenetton/siglip2-fashion-recsys-multilingual`](https://huggingface.co/pedrohbenetton/siglip2-fashion-recsys-multilingual)
- **Dataset Curado no Hugging Face Hub:** [`pedrohbenetton/fashion-recsys-amazon23-multimodal`](https://huggingface.co/datasets/pedrohbenetton/fashion-recsys-amazon23-multimodal)

---

## Por que este projeto importa para Negócio?

Em e-commerce de moda, modelos colaborativos tradicionais (ALS, EASE) sofrem em três cenários críticos de receita:

1. **Cold-Start de Produtos (Novas Coleções):** Peças recém-lançadas têm `0` interações históricas e ficam invisíveis para filtragem colaborativa (`Cold Recall@10 = 0.0000` em `popularity`, `ALS` e `EASE^R`). Aqui, o backbone multimodal (**SigLIP 2 com LoRA**) projeta **imagem + texto** diretamente no espaço vetorial compartilhado, permitindo recomendar itens novos desde o primeiro segundo no catálogo.
2. **Busca Semântica Bilíngue ("Vibe Search" em PT-BR):** Clientes pesquisam por intenção e estilo (*"tênis minimalista branco casual"*, *"jaqueta jeans oversized estilo streetwear"*), mesmo com o catálogo em inglês, usando grounding bilíngue híbrido no serving.
3. **Exposição de Cauda Longa & Conversão via Re-ranqueamento:** O **Stage 1 (FAISS)** garante cobertura de catálogo (até **88,5%** vs. **0,06%** da popularidade) em ~8 ms, enquanto o **Stage 2 (LightGBM LambdaMART)** otimiza NDCG combinando afinidade de categoria/marca, elasticidade de preço relativo ao histórico, popularidade bayesiana e sinais colaborativos — preservando `NaN` nativos para não penalizar itens de cold-start.

---

## Arquitetura em Dois Estágios & Rigor Anti-Leakage

### 1. Split Temporal Global em 4 Janelas (`train_s1 -> train_s2 -> val -> test`)
Catálogo curado: **24.767 itens** (`2.824` itens de *cold-start* no teste), **433.062 interações** e **8.000 queries PT-BR** (*item-disjoint*):
- **`train_s1` (70% · 305.763):** Treina o Stage 1 (SigLIP 2 LoRA + *hard negatives* em 2 níveis), os baselines colaborativos (`ALS`, `EASE^R`) e calcula estatísticas do catálogo (`rating_count_s1`, `avg_rating_s1`, `first_seen_ts_s1`).
- **`train_s2` (10% · 42.336):** Treina o Stage 2 (`LightGBM LambdaMART`) *out-of-time* sobre candidatos recuperados pelo Stage 1 — evitando o sobreajuste clássico de treinar o reranker nos mesmos exemplos do encoder.
- **`val` (10% · 40.606):** Otimiza o peso de fusão multimodal (`alpha * img + (1 - alpha) * txt`, resultado ótimo **`best_alpha = 0.45`**) e *early stopping* (`best_iteration = 31`).
- **`test` (10% · 44.357):** Avalia fatias críticas de negócio: `overall`, `warm`, `item_cold_start`, `long_tail` e `ptbr_search`.

### 2. Stage 1 — Recuperação Multimodal (SigLIP 2 LoRA + FAISS)
- Fine-tuning eficiente (**LoRA `r=16, alpha=32`**) no `google/siglip2-base-patch16-224` usando transições reais de sessão (`item_t -> item_{t+1}`), âncoras bilíngues PT-BR/EN e *hard negatives*.
- Pesos fundidos via `merge_and_unload()` para zero overhead na inferência, indexados em `faiss.IndexFlatIP(768)`.
- Vetor de usuário dinâmico com decaimento exponencial de cliques recentes (`decay=0.75`) combinado a buscas textuais ou upload de imagem de referência (`query_beta=0.60`).

### 3. Stage 2 — Re-ranqueamento & Raio-X com TreeSHAP
- Extrator compartilhado (`SharedFeatureExtractor` em `src/reranker/features.py`) garantindo **paridade 100% entre treino e serving** nas 18 features canônicas.
- Explicações exatas em tempo real via `booster.predict(..., pred_contrib=True)` exibindo os Top-3 fatores que promoveram ou rebaixaram cada item (`+delta` / `-delta` entre Stage 1 e Stage 2).

---

## Resultados do Benchmark (Catálogo Completo — 24.767 itens)

Avaliação completa (*full-catalog ranking*) no split `test`:

| Modelo / Variante | Overall NDCG@10 | Recall@10 | Recall@50 | MRR@10 | Warm NDCG@10 | Cold Recall@10 | Long-Tail NDCG@10 | PT-BR Recall@10 | Coverage@10 | ILD@10 | P50 (ms) |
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

### Principais Achados da Ablação
- **Warm vs. Cold-Start & Cauda Longa:** `popularity` (`0.0259`) e `ease` (`0.0190`) lideram em itens conhecidos, mas zeram em novos produtos (`Cold Recall@10 = 0.0000`) e quase zeram na cauda longa — e `popularity` expõe apenas **0,06%** do catálogo.
- **Ganho Real do Fine-Tuning Multimodal:** O `siglip2_ft_multimodal_no_hn` elevou o **Overall NDCG@10 em +52%**, **Cold Recall@10 em +87%** (`0.0030 -> 0.0056`), **Long-Tail NDCG@10 em +52%** (superando o `Marqo-FashionSigLIP` zero-shot) e a cobertura de catálogo para **88,5%**.
- **Ganho do Stage 2 LightGBM (`two_stage_complete`):** Sobre seu Stage 1 (`siglip2_ft_multimodal_hn_ptbr`), o reranker elevou o **Overall NDCG@10 em +53%** (`0.0030 -> 0.0046`) e **Warm NDCG@10 em +83%** (`0.0030 -> 0.0055`) com latência de **15,33 ms (P50)**.
- **Lições Diagnósticas Reais:** (1) Negativos próximos visualmente em moda colidem com substitutos válidos (*falsos negativos*), comprimindo o `Recall@50` (`0.0183 -> 0.0113`); (2) A proporção de 2,2% de pares PT-BR (`6.000` de `273.625`) causou *drift* cross-lingual no encoder, motivando o grounding bilíngue híbrido no `TwoStageEngine` em produção.

---

## Experiência Interativa no Gradio Space

- **Vitrine Editorial Clicável:** Cada clique em um produto atualiza instantaneamente o vetor do usuário, o ranking e a explicação semântica.
- **Busca PT-BR/EN + Upload Visual:** Teste consultas de estilo com chips prontos ou envie uma foto de referência.
- **Mapa Semântico 2D (Plotly UMAP):** Visualize em tempo real a trajetória numerada (`#1 -> #2 -> #3`) do interesse do usuário navegando entre categorias no catálogo.
- **Pipeline X-Ray:** Compare lado a lado o rank do FAISS vs. LightGBM, badges de `COLD START` / `LONG TAIL`, latência real por estágio (ms) e contribuições TreeSHAP.

---

## Como Rodar Localmente (Zero Créditos de GPU)

```bash
# Instalar dependências com uv
uv sync --extra baselines --extra space --extra dev

# Rodar suíte completa de contratos e testes unitários
uv run pytest -v

# Executar benchmark dos baselines no perfil tiny
uv run python -m src.eval.run_benchmark --config configs/tiny.yaml

# Abrir a aplicação Gradio localmente
uv run python -m space.app
```
