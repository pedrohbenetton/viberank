"""Unified benchmark CLI running baselines on ``val``/``test`` and emitting EvalReport JSON + MD."""

from __future__ import annotations

import argparse
import gc
import shutil
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import faiss
import lightgbm as lgb
import numpy as np
import pandas as pd

from src.baselines.als import ALSBaseline
from src.baselines.bm25 import BM25Baseline
from src.baselines.ease import CombinedCollabScoreProvider, EASEBaseline
from src.baselines.popularity import PopularityBaseline
from src.baselines.zeroshot_vlm import (
    MarqoFashionSigLIPExtractor,
    SigLIP2Extractor,
    ZeroShotVLMBaseline,
    has_vlm_dependencies,
)
from src.contracts import (
    RERANKER_FEATURE_NAMES,
    CandidateBatch,
    EvalReport,
    ProjectConfig,
    UserContext,
    compute_user_vector,
    l2_normalize,
    load_config,
)
from src.eval.metrics import RecommenderProtocol, evaluate_recommender
from src.reranker.features import SharedFeatureExtractor
from src.serving.query_grounding import CatalogQueryIndex, score_stage2_with_query

CPU_BASELINES: tuple[str, ...] = ("popularity", "bm25", "als", "ease")


def _parse_baseline_list(raw_baselines: Sequence[str] | None) -> list[str] | None:
    if not raw_baselines:
        return None
    parsed: list[str] = []
    for token in raw_baselines:
        for part in str(token).split(","):
            name = part.strip()
            if name and name not in parsed:
                parsed.append(name)
    return parsed or None


def _resolve_ild_embeddings(cfg: ProjectConfig, stub_run: str | None) -> np.ndarray | None:
    candidates: list[str] = []
    if stub_run:
        candidates.append(stub_run)
    candidates.extend(["siglip2_ft_multimodal_hn_ptbr", "tiny_stub"])
    for run_name in candidates:
        emb_path = cfg.paths.item_fused_emb_path(run_name)
        if emb_path.exists():
            return np.load(emb_path)
    return None


class TwoStageEvalRecommender:
    """Full-catalog evaluator for Two-Stage (FAISS Stage 1 + LightGBM LambdaMART Stage 2)."""

    def __init__(
        self,
        name: str,
        cfg: ProjectConfig,
        stage1_run: str,
        extractor: SigLIP2Extractor | None = None,
        use_collab_features: bool = False,
    ) -> None:
        self.name = name
        self.cfg = cfg
        self.stage1_run = stage1_run
        self.extractor = extractor
        self.use_collab_features = use_collab_features
        self._num_items: int = 0
        self._item_txt: np.ndarray | None = None
        self._item_fused: np.ndarray | None = None
        self._faiss_index: faiss.Index | None = None
        self._feature_extractor: SharedFeatureExtractor | None = None
        self._booster: lgb.Booster | None = None
        self._query_index: CatalogQueryIndex | None = None
        self._query_cache: dict[str, np.ndarray] = {}

    def fit(
        self,
        catalog_df: pd.DataFrame,
        interactions_df: pd.DataFrame,
        embeddings_dir: Path | None = None,
    ) -> TwoStageEvalRecommender:
        paths = self.cfg.paths
        emb_dir = embeddings_dir or paths.embeddings_dir(self.stage1_run)
        item_img = np.load(emb_dir / "item_img.npy").astype(np.float32)
        item_txt = np.load(emb_dir / "item_txt.npy").astype(np.float32)
        item_fused = np.load(emb_dir / "item_fused.npy").astype(np.float32)
        self._num_items = len(catalog_df)
        self._item_txt = item_txt
        self._item_fused = item_fused
        self._faiss_index = faiss.read_index(str(emb_dir / "faiss.index"))
        self._query_index = CatalogQueryIndex(catalog_df)

        collab = None
        if self.use_collab_features:
            als_model = ALSBaseline(random_state=self.cfg.seed).fit(catalog_df, interactions_df)
            ease_model = EASEBaseline().fit(catalog_df, interactions_df)
            collab = CombinedCollabScoreProvider(als_model=als_model, ease_model=ease_model)

        self._feature_extractor = SharedFeatureExtractor(
            catalog_df=catalog_df,
            item_img_emb=item_img,
            item_txt_emb=item_txt,
            item_fused_emb=item_fused,
            bayes_prior_m=self.cfg.data.bayes_prior_m,
            collab_provider=collab,
        )
        self._booster = lgb.Booster(model_file=str(paths.reranker_model_path))
        self._query_cache = {}
        return self

    def _encode_query(self, query_text: str) -> np.ndarray | None:
        if query_text in self._query_cache:
            return self._query_cache[query_text]

        lex_vec: np.ndarray | None = None
        has_match = False
        if self._query_index is not None and self._item_txt is not None:
            lex_vec, has_match = self._query_index.encode_text_centroid(
                query_text=query_text,
                item_txt_emb=self._item_txt,
                top_k=20,
                temperature=0.70,
            )

        sig_vec: np.ndarray | None = None
        if self.extractor is not None:
            try:
                sig_vec = l2_normalize(
                    np.asarray(self.extractor.encode_texts([query_text])[0], dtype=np.float32)
                )
            except Exception:
                sig_vec = None

        vec: np.ndarray | None = None
        if sig_vec is not None and lex_vec is not None and has_match:
            vec = l2_normalize(0.30 * sig_vec + 0.70 * lex_vec)
        elif sig_vec is not None:
            vec = sig_vec
        elif lex_vec is not None and has_match:
            vec = lex_vec

        if vec is not None:
            self._query_cache[query_text] = vec
        return vec

    def recommend(
        self,
        user_idx: int | None,
        history_item_idxs: Sequence[int],
        top_k: int = 50,
        query_text: str | None = None,
        exclude_items: set[int] | frozenset[int] | Sequence[int] | None = None,
    ) -> np.ndarray:
        if (
            self._item_fused is None
            or self._faiss_index is None
            or self._feature_extractor is None
            or self._booster is None
        ):
            raise RuntimeError("TwoStageEvalRecommender must be fitted before recommend().")

        clean_query = query_text.strip() if query_text is not None else ""
        has_text_query = bool(clean_query)
        q_emb = self._encode_query(clean_query) if has_text_query else None
        if len(history_item_idxs) == 0 and q_emb is None:
            return np.empty(0, dtype=np.int64)

        u_vec = compute_user_vector(
            item_fused_emb=self._item_fused,
            history_item_idxs=history_item_idxs,
            query_embedding=q_emb,
            decay=self.cfg.stage1.inference_history_decay,
            query_beta=self.cfg.stage1.inference_query_beta,
        )
        if float(np.linalg.norm(u_vec)) < 1e-12:
            return np.empty(0, dtype=np.int64)

        excl_set = {int(i) for i in exclude_items} if exclude_items else set()
        stage2_k = max(int(top_k), int(self.cfg.stage2.top_k_candidates))

        match_details = None
        if has_text_query and self._query_index is not None:
            match_details = self._query_index.score_details(clean_query)

        if has_text_query and match_details is not None and match_details.has_lexical_match:
            pool_k = min(self._faiss_index.ntotal, max(stage2_k, 200))
            search_k = min(self._faiss_index.ntotal, pool_k + len(excl_set))
            raw_scores, raw_idxs = self._faiss_index.search(u_vec.reshape(1, -1), search_k)
            faiss_idxs = [
                int(idx_val)
                for idx_val in raw_idxs[0]
                if int(idx_val) >= 0 and int(idx_val) not in excl_set
            ][:pool_k]
            lex_idxs, _, _ = self._query_index.search(
                clean_query, top_k=pool_k, exclude_items=excl_set
            )
            merged_arr = np.unique(
                np.concatenate([np.asarray(faiss_idxs, dtype=np.int64), lex_idxs])
            ).astype(np.int64)
            if len(merged_arr) == 0:
                return np.empty(0, dtype=np.int64)
            dense_s = (self._item_fused[merged_arr] @ u_vec).astype(np.float32)
            max_lex = float(np.max(match_details.lexical_scores))
            lex_norm = (match_details.lexical_scores[merged_arr] / max(max_lex, 1e-6)).astype(
                np.float32
            )
            align_norm = (
                np.clip(match_details.alignment_scores[merged_arr], -3.2, 2.5) / 2.5
            ).astype(np.float32)
            hybrid_scores = (0.45 * dense_s + 0.35 * lex_norm + 0.30 * align_norm).astype(
                np.float32
            )
            order_s1 = np.argsort(-hybrid_scores, kind="stable")[:stage2_k]
            cand_arr = merged_arr[order_s1]
            s1_arr = hybrid_scores[order_s1]
        else:
            search_k = min(self._faiss_index.ntotal, stage2_k + len(excl_set))
            raw_scores, raw_idxs = self._faiss_index.search(u_vec.reshape(1, -1), search_k)

            cand_idxs: list[int] = []
            cand_scores: list[float] = []
            for idx_val, score_val in zip(raw_idxs[0], raw_scores[0]):
                c_int = int(idx_val)
                if c_int < 0 or c_int in excl_set:
                    continue
                cand_idxs.append(c_int)
                cand_scores.append(float(score_val))
                if len(cand_idxs) >= stage2_k:
                    break

            if not cand_idxs:
                return np.empty(0, dtype=np.int64)
            cand_arr = np.asarray(cand_idxs, dtype=np.int64)
            s1_arr = np.asarray(cand_scores, dtype=np.float32)

        feats_df = self._feature_extractor.extract(
            UserContext(
                user_idx=user_idx,
                history_item_idxs=tuple(int(i) for i in history_item_idxs),
                u_vec=u_vec,
                query_text=query_text,
                query_embedding=q_emb,
            ),
            CandidateBatch(item_idxs=cand_arr, stage1_scores=s1_arr),
        )
        if has_text_query and self._query_index is not None:
            s2_scores_f32, _ = score_stage2_with_query(
                features_df=feats_df,
                stage1_scores=s1_arr,
                cand_idxs=cand_arr,
                query_text=clean_query,
                query_index=self._query_index,
                history_len=len(history_item_idxs),
                booster=self._booster,
                top_contrib_k=3,
                match_details=match_details,
            )
            s2_scores = s2_scores_f32.astype(np.float64)
        else:
            ordered = feats_df[list(RERANKER_FEATURE_NAMES)].to_numpy(dtype=np.float32)
            s2_scores = np.asarray(self._booster.predict(ordered), dtype=np.float64)

        order = np.argsort(-s2_scores, kind="stable")[: min(top_k, len(cand_arr))]
        return cand_arr[order]


def _resolve_stage1_checkpoint_or_base(cfg: ProjectConfig, run_name: str) -> str:
    ckpt_dir = cfg.paths.root / "checkpoints" / run_name
    if ckpt_dir.exists() and (ckpt_dir / "config.json").exists():
        return str(ckpt_dir)
    # Check if the HF model repo snapshot exists locally with config.json, else fall back
    try:
        from huggingface_hub import snapshot_download

        snap_dir = Path(
            snapshot_download(repo_id=cfg.hf_hub.model_repo_id, local_files_only=True)
        )
        if (snap_dir / "config.json").exists():
            return str(snap_dir)
    except Exception:
        pass
    try:
        from huggingface_hub import snapshot_download

        base_snap = Path(
            snapshot_download(repo_id=cfg.stage1.base_model_id, local_files_only=True)
        )
        if (base_snap / "config.json").exists():
            return str(base_snap)
    except Exception:
        pass
    return cfg.stage1.base_model_id


def _resolve_artifacts_dir_if_needed(
    cfg: ProjectConfig, artifacts_dir: Path | None
) -> ProjectConfig:
    if artifacts_dir is not None:
        return cfg.model_copy(update={"artifacts_dir": artifacts_dir})
    if cfg.paths.catalog_path.exists():
        return cfg
    try:
        from huggingface_hub import snapshot_download

        snap_dir = Path(
            snapshot_download(repo_id=cfg.hf_hub.model_repo_id, local_files_only=True)
        )
        if (snap_dir / "catalog.parquet").exists():
            return cfg.model_copy(update={"artifacts_dir": snap_dir})
    except Exception:
        pass
    return cfg


def _build_baseline(
    name: str,
    cfg: ProjectConfig,
    stub_run: str | None = None,
    stage1_run: str | None = None,
    explicit_request: bool = False,
) -> RecommenderProtocol | None:
    if name == "popularity":
        return PopularityBaseline()
    if name == "bm25":
        return BM25Baseline()
    if name == "als":
        return ALSBaseline(random_state=cfg.seed)
    if name == "ease":
        return EASEBaseline()

    if name == "two_stage_complete":
        target_run = stage1_run or stub_run or "siglip2_ft_multimodal_hn_ptbr"
        emb_dir = cfg.paths.embeddings_dir(target_run)
        if not emb_dir.exists() or not cfg.paths.reranker_model_path.exists():
            if explicit_request:
                raise FileNotFoundError(
                    f"two_stage_complete requires embeddings at {emb_dir} and "
                    f"reranker at {cfg.paths.reranker_model_path}."
                )
            print(
                f"[skip] 'two_stage_complete' skipped: missing {emb_dir} or "
                f"{cfg.paths.reranker_model_path}."
            )
            return None
        extractor = (
            SigLIP2Extractor(
                model_id=_resolve_stage1_checkpoint_or_base(cfg, target_run),
                batch_size=64,
            )
            if has_vlm_dependencies("siglip2")
            else None
        )
        return TwoStageEvalRecommender(
            name=name,
            cfg=cfg,
            stage1_run=target_run,
            extractor=extractor,
        )

    if name in ("siglip2_zeroshot", "marqo_fashionsiglip_zeroshot"):
        backend: Literal["siglip2", "marqo"] = (
            "siglip2" if name == "siglip2_zeroshot" else "marqo"
        )
        run_emb_dir = cfg.paths.embeddings_dir(name)
        stub_emb_dir = cfg.paths.embeddings_dir(stub_run) if stub_run else None

        extractor = None
        if has_vlm_dependencies(backend):
            extractor = (
                SigLIP2Extractor(model_id=cfg.stage1.base_model_id, batch_size=64)
                if backend == "siglip2"
                else MarqoFashionSigLIPExtractor(batch_size=64)
            )

        has_precomputed = run_emb_dir.exists() or (
            stub_emb_dir is not None and stub_emb_dir.exists()
        )
        if extractor is None and not has_precomputed:
            if explicit_request:
                raise ImportError(
                    f"Baseline '{name}' requires GPU/VLM optional dependencies or "
                    f"precomputed embeddings at {run_emb_dir}."
                )
            print(
                f"[skip] '{name}' skipped: optional [train] VLM deps unavailable "
                f"and no precomputed embeddings found at {run_emb_dir}."
            )
            return None

        return ZeroShotVLMBaseline(
            name=name,
            extractor=extractor,
            alpha=cfg.stage1.fusion_alpha_default,
            history_decay=cfg.stage1.inference_history_decay,
            query_beta=cfg.stage1.inference_query_beta,
            allow_missing_query_encoder=True,
        )

    # Support evaluating custom precomputed embedding runs (e.g. ablations)
    custom_dir = cfg.paths.embeddings_dir(name)
    if custom_dir.exists():
        model_ref = _resolve_stage1_checkpoint_or_base(cfg, name)
        extractor = (
            SigLIP2Extractor(model_id=model_ref, batch_size=64)
            if has_vlm_dependencies("siglip2")
            else None
        )
        return ZeroShotVLMBaseline(
            name=name,
            extractor=extractor,
            alpha=cfg.stage1.fusion_alpha_default,
            history_decay=cfg.stage1.inference_history_decay,
            query_beta=cfg.stage1.inference_query_beta,
            allow_missing_query_encoder=True,
        )

    if not explicit_request:
        print(f"[skip] '{name}' skipped: embeddings directory {custom_dir} not found.")
        return None
    raise ValueError(f"Unknown baseline '{name}'.")


def format_markdown_table(reports: Sequence[EvalReport]) -> str:
    """Format a Markdown comparison table across all evaluated ``EvalReport`` runs."""
    headers = [
        "Model",
        "Split",
        "Overall NDCG@10",
        "Overall Recall@10",
        "Overall Recall@50",
        "Warm NDCG@10",
        "Cold Recall@10",
        "Long-Tail NDCG@10",
        "PT-BR Recall@10",
        "Coverage@10",
        "ILD@10",
        "P50 (ms)",
        "P95 (ms)",
    ]
    sep = ["---"] * len(headers)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(sep) + " |",
    ]
    for rep in reports:
        ov = rep.slices["overall"]
        wm = rep.slices["warm"]
        cs = rep.slices["item_cold_start"]
        lt = rep.slices["long_tail"]
        pt = rep.slices["ptbr_search"]
        row = [
            rep.run_name,
            rep.split,
            f"{ov.ndcg_at_10:.4f}",
            f"{ov.recall_at_10:.4f}",
            f"{ov.recall_at_50:.4f}",
            f"{wm.ndcg_at_10:.4f}",
            f"{cs.recall_at_10:.4f}",
            f"{lt.ndcg_at_10:.4f}",
            f"{pt.recall_at_10:.4f}",
            f"{ov.coverage_at_10:.4f}",
            f"{ov.ild_at_10:.4f}",
            f"{rep.latency_ms.p50_ms:.2f}",
            f"{rep.latency_ms.p95_ms:.2f}",
        ]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _maybe_backup_file(src_path: Path, backup_dir: Path | None) -> None:
    if backup_dir is None or not src_path.exists():
        return
    dest_dir = Path(backup_dir)
    if dest_dir.resolve() == src_path.parent.resolve():
        return
    dest_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_path, dest_dir / src_path.name)


def _free_eval_memory() -> None:
    gc.collect()
    if "torch" in sys.modules:
        torch_mod = sys.modules["torch"]
        if torch_mod.cuda.is_available():
            torch_mod.cuda.empty_cache()


def run_benchmark(
    config: ProjectConfig,
    split: Literal["val", "test"] = "test",
    baselines: Sequence[str] | None = None,
    output_dir: Path | None = None,
    stub_run: str | None = None,
    stage1_run: str | None = None,
    include_ablations: bool = False,
    resume: bool = False,
    top_k: int | None = None,
    backup_dir: Path | None = None,
) -> list[EvalReport]:
    """Run selected baselines on ``config.paths`` and emit JSON + Markdown outputs."""
    paths = config.paths
    catalog_df = pd.read_parquet(paths.catalog_path)
    interactions_df = pd.read_parquet(paths.interactions_path)
    ptbr_df = (
        pd.read_parquet(paths.ptbr_queries_path)
        if paths.ptbr_queries_path.exists()
        else None
    )

    out_dir = Path(output_dir) if output_dir is not None else (paths.root / "eval")
    out_dir.mkdir(parents=True, exist_ok=True)

    ild_embeddings = _resolve_ild_embeddings(config, stub_run=stub_run)
    explicit_request = baselines is not None
    if baselines is not None:
        requested_names = list(baselines)
    else:
        requested_names = (
            list(config.eval.baselines) if config.eval.baselines else list(CPU_BASELINES)
        )
        if include_ablations and config.eval.ablations:
            for ab in config.eval.ablations:
                if ab not in requested_names:
                    requested_names.append(ab)
    eval_top_k = int(top_k) if top_k is not None else max([50, *config.eval.ks])

    reports: list[EvalReport] = []
    total_models = len(requested_names)
    for idx, name in enumerate(requested_names, start=1):
        metrics_path = out_dir / f"metrics_{name}.json"
        if resume and metrics_path.exists():
            cached_rep = EvalReport.model_validate_json(metrics_path.read_text(encoding="utf-8"))
            if cached_rep.split == split:
                print(f"[benchmark] ({idx}/{total_models}) Resuming cached {name}", flush=True)
                reports.append(cached_rep)
                continue

        model = _build_baseline(
            name=name,
            cfg=config,
            stub_run=stub_run,
            stage1_run=stage1_run,
            explicit_request=explicit_request,
        )
        if model is None:
            continue

        t0 = time.perf_counter()
        print(f"[benchmark] ({idx}/{total_models}) Evaluating {name}...", flush=True)
        if isinstance(model, ZeroShotVLMBaseline):
            emb_dir = paths.embeddings_dir(name)
            if not emb_dir.exists() and stub_run:
                emb_dir = paths.embeddings_dir(stub_run)
            if emb_dir.exists():
                model.fit(catalog_df, interactions_df, embeddings_dir=emb_dir)
            else:
                model.fit(catalog_df, interactions_df)
        elif isinstance(model, TwoStageEvalRecommender):
            model.fit(catalog_df, interactions_df)
        else:
            model.fit(catalog_df, interactions_df)  # type: ignore[attr-defined]

        report, _ = evaluate_recommender(
            recommender=model,
            catalog_df=catalog_df,
            interactions_df=interactions_df,
            split=split,
            ptbr_queries_df=ptbr_df,
            item_embeddings=ild_embeddings,
            top_k=eval_top_k,
            bootstrap_samples=config.eval.bootstrap_samples,
            min_rating_positive=config.data.min_rating_positive,
            seed=config.seed,
            run_name=name,
        )
        reports.append(report)
        metrics_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        _maybe_backup_file(metrics_path, backup_dir)
        dt = time.perf_counter() - t0
        ov = report.slices["overall"]
        print(
            f"[benchmark] ({idx}/{total_models}) Done {name} in {dt:.1f}s | "
            f"Overall NDCG@10={ov.ndcg_at_10:.4f} | Recall@10={ov.recall_at_10:.4f}",
            flush=True,
        )
        del model
        _free_eval_memory()

    md_table = format_markdown_table(reports)
    md_path = out_dir / f"benchmark_{split}.md"
    md_path.write_text(md_table + "\n", encoding="utf-8")
    _maybe_backup_file(md_path, backup_dir)
    return reports


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run full-catalog benchmark baselines.")
    parser.add_argument("--config", type=Path, default=Path("configs/tiny.yaml"))
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument(
        "--baselines",
        nargs="+",
        default=None,
        help="Optional baseline names (space or comma separated).",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--stub-run",
        type=str,
        default=None,
        help="Optional precomputed embedding run name (e.g. tiny_stub) for VLM/ILD eval.",
    )
    parser.add_argument(
        "--stage1-run",
        type=str,
        default=None,
        help="Stage 1 embedding run name used by two_stage_complete.",
    )
    parser.add_argument(
        "--include-ablations",
        action="store_true",
        default=False,
        help="Include config.eval.ablations alongside config.eval.baselines.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        default=False,
        help="Reuse existing metrics_<run>.json in output-dir when split matches.",
    )
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=None,
        help="Optional override for config.artifacts_dir (falls back to local HF cache if needed).",
    )
    parser.add_argument(
        "--backup-dir",
        type=Path,
        default=None,
        help="Optional directory to back up each metrics JSON immediately.",
    )
    args = parser.parse_args(argv)

    cfg = _resolve_artifacts_dir_if_needed(load_config(args.config), args.artifacts_dir)
    parsed_baselines = _parse_baseline_list(args.baselines)
    reports = run_benchmark(
        config=cfg,
        split=args.split,
        baselines=parsed_baselines,
        output_dir=args.output_dir,
        stub_run=args.stub_run,
        stage1_run=args.stage1_run,
        include_ablations=args.include_ablations,
        resume=args.resume,
        top_k=args.top_k,
        backup_dir=args.backup_dir,
    )
    print(format_markdown_table(reports))


if __name__ == "__main__":
    main()
