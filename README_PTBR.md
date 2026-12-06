# Sistema de Recomendação Multimodal em Dois Estágios para Moda (SigLIP 2 LoRA + FAISS + LightGBM LambdaMART)

Projeto de **RecSys Multimodal Bilíngue (PT-BR / EN)** construído com rigor de produção: split temporal estrito com **zero vazamento de dados (zero-leakage)**, recuperação vetorial de baixa latência em **FAISS**, re-ranqueamento **Learning-to-Rank (LightGBM LambdaMART)** e explicabilidade em tempo real via **TreeSHAP** em uma vitrine interativa **Gradio 6 + Plotly**.

- **Documentação Técnica (EN):** [README.md](README.md)
- **Model Card (Hugging Face Hub):** [MODEL_CARD.md](MODEL_CARD.md)
- **Repositório GitHub (VibeRank):** https://github.com/pedrohbenetton/viberank
- **Demo Interativa (Hugging Face Space):** `pedrohbenetton/fashion-recsys-two-stage-demo`
- **Modelo no Hugging Face Hub:** `pedrohbenetton/siglip2-fashion-recsys-multilingual`
- **Dataset Curado no Hugging Face Hub:** `pedrohbenetton/fashion-recsys-amazon23-multimodal`

---

## Por que este projeto importa para Negócio?

Em e-commerce de moda, modelos colaborativos tradicionais (ALS, EASE) sofrem em três cenários críticos de receita:

1. **Cold-Start de Produtos (Novas Coleções):** Peças recém-lançadas têm `0` interações históricas e ficam invisíveis para filtragem colaborativa. Aqui, o backbone multimodal (**SigLIP 2 com LoRA**) projeta **imagem + texto** diretamente no espaço vetorial compartilhado, permitindo recomendar itens novos desde o primeiro segundo no catálogo.
2. **Busca Semântica Bilíngue ("Vibe Search" em PT-BR):** Clientes pesquisam por intenção e estilo (*"tênis minimalista branco casual"*, *"jaqueta jeans oversized estilo streetwear"*), mesmo quando o catálogo está em inglês. O alinhamento cross-lingual no Stage 1 dispensa tradutores externos em tempo de inferência.
3. **Exposição de Cauda Longa & Conversão via Re-ranqueamento:** O **Stage 1 (FAISS)** garante recall amplo e diversidade em <1ms, enquanto o **Stage 2 (LightGBM LambdaMART)** otimiza NDCG combinando afinidade de categoria/marca, elasticidade de preço relativo ao histórico, popularidade bayesiana e sinais colaborativos — preservando `NaN` nativos para não penalizar injustamente itens de cold-start.

---

## Arquitetura em Dois Estágios & Rigor Anti-Leakage

### 1. Split Temporal Global em 4 Janelas (`train_s1 -> train_s2 -> val -> test`)
Para evitar *data leakage* temporal e contaminação de metadados futuros:
- **`train_s1` (70%):** Treina o Stage 1 (SigLIP 2 LoRA + *hard negatives* em 2 níveis), os baselines colaborativos (`ALS`, `EASE^R`) e calcula estatísticas do catálogo (`rating_count_s1`, `avg_rating_s1`, `first_seen_ts_s1`).
- **`train_s2` (10%):** Treina o Stage 2 (`LightGBM LambdaMART`) *out-of-time* sobre candidatos recuperados pelo Stage 1 — evitando o sobreajuste clássico de treinar o reranker nos mesmos exemplos do encoder.
- **`val` (10%):** Otimiza o peso de fusão multimodal (`alpha * img + (1 - alpha) * txt`) e *early stopping*.
- **`test` (10%):** Avalia fatias críticas de negócio: `overall`, `warm`, `item_cold_start` (10% dos itens com `0` interações no `train_s1`), `long_tail` e busca PT-BR (`item-disjoint`).

### 2. Stage 1 — Recuperação Multimodal (SigLIP 2 LoRA + FAISS)
- Fine-tuning eficiente (**LoRA `r=16, alpha=32`**) no `google/siglip2-base-patch16-224` usando transições reais de sessão (`item_t -> item_{t+1}`), âncoras bilíngues PT-BR/EN e *hard negatives* (mesma subcategoria + falsos positivos de zero-shot).
- Pesos fundidos via `merge_and_unload()` para zero overhead na inferência, indexados em `faiss.IndexFlatIP(768)`.
- Vetor de usuário dinâmico com decaimento exponencial de cliques recentes (`decay=0.75`) combinado a buscas textuais ou upload de imagem de referência (`query_beta=0.60`).

### 3. Stage 2 — Re-ranqueamento & Raio-X com TreeSHAP
- Extrator compartilhado (`SharedFeatureExtractor` em `src/reranker/features.py`) garantindo **paridade 100% entre treino e serving** nas 18 features canônicas.
- Explicações exatas em tempo real via `booster.predict(..., pred_contrib=True)` exibindo os Top-3 fatores que promoveram ou rebaixaram cada item (`+delta` / `-delta` entre Stage 1 e Stage 2).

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
