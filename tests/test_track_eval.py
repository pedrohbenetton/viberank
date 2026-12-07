"""Track B tests: metrics math, bootstrap CIs, slice partitioning, baselines, and benchmark CLI."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.baselines.als import ALSBaseline
from src.baselines.bm25 import BM25Baseline
from src.baselines.ease import CombinedCollabScoreProvider, EASEBaseline
from src.baselines.popularity import PopularityBaseline
from src.baselines.zeroshot_vlm import ZeroShotVLMBaseline, has_vlm_dependencies
from src.contracts import (
    CandidateBatch,
    CollaborativeScoreProvider,
    EvalReport,
    UserContext,
    load_config,
)
from src.eval.metrics import (
    SLICE_NAMES,
    bootstrap_ci,
    build_eval_queries,
    catalog_coverage_at_k,
    compute_latency_metrics,
    evaluate_recommender,
    ild_at_k,
    mrr_at_k,
    ndcg_at_k,
    paired_bootstrap_test,
    recall_at_k,
)
from src.eval.run_benchmark import main as benchmark_cli_main
from src.eval.run_benchmark import run_benchmark
from src.reranker.features import SharedFeatureExtractor


def test_exact_ranking_metrics_math() -> None:
    ranked = [10, 20, 30, 40, 50]
    relevant = {20, 40, 99}

    # Recall@2: 1 hit ({20}) out of 3 relevant = 1/3
    assert math.isclose(recall_at_k(ranked, relevant, k=2), 1.0 / 3.0, rel_tol=1e-9)
    # Recall@5: 2 hits ({20, 40}) out of 3 relevant = 2/3
    assert math.isclose(recall_at_k(ranked, relevant, k=5), 2.0 / 3.0, rel_tol=1e-9)

    # NDCG@4: hits at rank_idx=1 (20) and rank_idx=3 (40)
    dcg = 1.0 / math.log2(3) + 1.0 / math.log2(5)
    idcg = 1.0 / math.log2(2) + 1.0 / math.log2(3) + 1.0 / math.log2(4)
    assert math.isclose(ndcg_at_k(ranked, relevant, k=4), dcg / idcg, rel_tol=1e-9)

    # MRR@5: first hit at rank_idx=1 -> 1/2
    assert math.isclose(mrr_at_k(ranked, relevant, k=5), 0.5, rel_tol=1e-9)
    assert mrr_at_k([1, 2, 3], relevant, k=3) == 0.0

    # Coverage@2 over 2 queries in 10-item catalog: {10, 20, 30} -> 3/10
    assert math.isclose(
        catalog_coverage_at_k([[10, 20, 99], [20, 30, 88]], num_items=10, k=2),
        0.3,
        rel_tol=1e-9,
    )

    # ILD@2 with orthogonal vs identical unit embeddings
    embs = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    # Pair (0, 1) has cos_sim=0 -> cos_dist=1.0
    assert math.isclose(ild_at_k([[0, 1]], embs, k=2), 1.0, rel_tol=1e-6)
    # Pair (0, 2) is identical -> cos_dist=0.0
    assert math.isclose(ild_at_k([[0, 2]], embs, k=2), 0.0, rel_tol=1e-6)


def test_bootstrap_ci_and_latency_metrics() -> None:
    vals_a = np.array([0.8, 0.9, 0.7, 0.85, 0.95, 0.75, 0.88, 0.92])
    vals_b = np.array([0.2, 0.3, 0.1, 0.25, 0.35, 0.15, 0.28, 0.32])

    lo, hi = bootstrap_ci(vals_a, n_bootstrap=300, seed=42)
    assert lo <= float(np.mean(vals_a)) <= hi

    p_lo, p_hi = bootstrap_ci(vals_a, baseline_values=vals_b, n_bootstrap=300, seed=42)
    assert math.isclose(p_lo, 0.6, abs_tol=1e-9)
    assert math.isclose(p_hi, 0.6, abs_tol=1e-9)

    test_res = paired_bootstrap_test(vals_a, vals_b, n_bootstrap=300, seed=42)
    assert test_res["significant"] is True
    assert math.isclose(float(test_res["mean_diff"]), 0.6, abs_tol=1e-9)

    lat = compute_latency_metrics([1.0, 2.0, 3.0, 4.0, 5.0])
    assert math.isclose(lat.p50_ms, 3.0, rel_tol=1e-6)
    assert lat.p95_ms >= lat.p50_ms


def test_slice_partitioning_zero_leakage_on_tiny() -> None:
    cfg = load_config("configs/tiny.yaml")
    catalog_df = pd.read_parquet(cfg.paths.catalog_path)
    interactions_df = pd.read_parquet(cfg.paths.interactions_path)
    ptbr_df = pd.read_parquet(cfg.paths.ptbr_queries_path)

    slices = build_eval_queries(
        catalog_df=catalog_df,
        interactions_df=interactions_df,
        split="test",
        ptbr_queries_df=ptbr_df,
        min_rating_positive=cfg.data.min_rating_positive,
    )
    assert set(slices.keys()) == set(SLICE_NAMES)
    assert len(slices["overall"]) > 0
    assert len(slices["warm"]) > 0
    assert len(slices["item_cold_start"]) > 0
    assert len(slices["long_tail"]) > 0
    assert len(slices["ptbr_search"]) == int((ptbr_df["split"] == "test").sum())

    cold_items = set(catalog_df.loc[catalog_df["is_cold_test"], "item_idx"].astype(int).tolist())
    long_tail_items = set(
        catalog_df.loc[catalog_df["is_long_tail"], "item_idx"].astype(int).tolist()
    )
    test_items_per_user = (
        interactions_df.loc[interactions_df["split"] == "test"]
        .groupby("user_idx")["item_idx"]
        .apply(set)
        .to_dict()
    )

    for q in slices["item_cold_start"]:
        assert q.relevant_items.issubset(cold_items)
        # History / exclude_items must never contain test items
        assert q.user_idx is not None
        assert not (set(q.history_item_idxs) & test_items_per_user[q.user_idx])
        assert not (set(q.exclude_items) & q.relevant_items)

    for q in slices["warm"]:
        assert not (q.relevant_items & cold_items)

    for q in slices["long_tail"]:
        assert q.relevant_items.issubset(long_tail_items)

    for q in slices["ptbr_search"]:
        assert q.user_idx is None
        assert q.history_item_idxs == ()
        assert q.query_text is not None and len(q.query_text.strip()) > 0


def test_popularity_and_bm25_strict_train_s1() -> None:
    cfg = load_config("configs/tiny.yaml")
    catalog_df = pd.read_parquet(cfg.paths.catalog_path)
    interactions_df = pd.read_parquet(cfg.paths.interactions_path)

    pop = PopularityBaseline().fit(catalog_df, interactions_df)
    top5 = pop.recommend(user_idx=0, history_item_idxs=(), top_k=5)
    assert len(top5) == 5

    # Verify strict train_s1 isolation: mutating `test` rows must not alter popularity scores
    mutated_inter = interactions_df.copy()
    cold_idx = int(catalog_df.loc[catalog_df["is_cold_test"], "item_idx"].iloc[0])
    extra_rows = pd.DataFrame(
        [
            {
                "user_idx": 0,
                "item_idx": cold_idx,
                "timestamp": int(mutated_inter["timestamp"].max()) + 100 + k,
                "rating": 5.0,
                "split": "test",
            }
            for k in range(250)
        ]
    )
    mutated_inter = pd.concat([mutated_inter, extra_rows], ignore_index=True)
    pop_mutated = PopularityBaseline().fit(catalog_df, mutated_inter)
    assert np.array_equal(pop.score_all(), pop_mutated.score_all())

    # Verify tie-break by avg_rating_s1 when rating_count_s1 ties
    s1_agg = (
        interactions_df.loc[interactions_df["split"] == "train_s1"]
        .groupby("item_idx")
        .agg(cnt=("rating", "size"), avg=("rating", "mean"))
    )
    scores = pop.score_all()
    top1 = int(top5[0])
    assert int(s1_agg.loc[top1, "cnt"]) == int(s1_agg["cnt"].max())
    assert int(np.argmax(scores)) == top1

    # Verify tie-break by avg_rating_s1 when counts tie
    tied_rows = [
        {
            "user_idx": uid,
            "item_idx": item_id,
            "timestamp": 10 * (item_id + 1) + uid,
            "rating": rating,
            "split": "train_s1",
        }
        for item_id, rating in [(0, 4.0), (1, 5.0)]
        for uid in (0, 1)
    ]
    tied_pop = PopularityBaseline().fit(catalog_df, pd.DataFrame(tied_rows))
    tied_top = tied_pop.recommend(user_idx=None, history_item_idxs=(), top_k=2)
    assert list(tied_top) == [1, 0]

    # BM25 should rank an item matching its exact title words near the top
    bm25 = BM25Baseline().fit(catalog_df, interactions_df)
    target_row = catalog_df.iloc[42]
    bm25_top = bm25.recommend(
        user_idx=None,
        history_item_idxs=(),
        top_k=5,
        query_text=str(target_row["title"]),
    )
    assert int(target_row["item_idx"]) in set(bm25_top.tolist())


def test_als_and_ease_nan_semantics_and_collab_protocol() -> None:
    cfg = load_config("configs/tiny.yaml")
    catalog_df = pd.read_parquet(cfg.paths.catalog_path)
    interactions_df = pd.read_parquet(cfg.paths.interactions_path)

    cold_items = catalog_df.loc[catalog_df["is_cold_test"], "item_idx"].to_numpy(dtype=np.int64)
    warm_items = catalog_df.loc[~catalog_df["is_cold_test"], "item_idx"].to_numpy(dtype=np.int64)
    s1_users = interactions_df.loc[interactions_df["split"] == "train_s1", "user_idx"].unique()
    warm_user = int(s1_users[0])
    unseen_user = int(interactions_df["user_idx"].max()) + 999

    als = ALSBaseline(factors=16, iterations=5, random_state=42).fit(catalog_df, interactions_df)
    ease = EASEBaseline(reg_lambda=250.0).fit(catalog_df, interactions_df)

    # EASE diagonal must be strictly zero
    assert ease._B is not None
    assert np.allclose(np.diag(ease._B), 0.0, atol=1e-7)

    mixed_cands = np.array(
        [int(warm_items[0]), int(cold_items[0]), int(warm_items[1])], dtype=np.int64
    )

    # ALS NaN checks: cold user -> all NaN; None user -> all NaN; cold item -> NaN
    als_warm = als.score_als(warm_user, mixed_cands)
    assert als_warm.dtype == np.float32
    assert np.isfinite(als_warm[0]) and np.isfinite(als_warm[2])
    assert np.isnan(als_warm[1])
    assert np.isnan(als.score_als(None, mixed_cands)).all()
    assert np.isnan(als.score_als(unseen_user, mixed_cands)).all()

    # EASE NaN checks: empty history -> all NaN; cold-only history -> all NaN; cold item -> NaN
    assert np.isnan(ease.score_ease((), mixed_cands)).all()
    assert np.isnan(ease.score_ease((int(cold_items[0]),), mixed_cands)).all()
    ease_warm = ease.score_ease((int(warm_items[2]), int(warm_items[3])), mixed_cands)
    assert ease_warm.dtype == np.float32
    assert np.isfinite(ease_warm[0]) and np.isfinite(ease_warm[2])
    assert np.isnan(ease_warm[1])

    # Verify CombinedCollabScoreProvider satisfies SharedFeatureExtractor contract
    provider = CombinedCollabScoreProvider(als_model=als, ease_model=ease)
    assert isinstance(provider, CollaborativeScoreProvider)

    emb_dir = cfg.paths.embeddings_dir("tiny_stub")
    item_img = np.load(emb_dir / "item_img.npy")
    item_txt = np.load(emb_dir / "item_txt.npy")
    item_fused = np.load(emb_dir / "item_fused.npy")
    extractor = SharedFeatureExtractor(
        catalog_df=catalog_df,
        item_img_emb=item_img,
        item_txt_emb=item_txt,
        item_fused_emb=item_fused,
        collab_provider=provider,
    )
    feats = extractor.extract(
        UserContext(
            user_idx=warm_user,
            history_item_idxs=(int(warm_items[2]), int(warm_items[3])),
            u_vec=item_fused[int(warm_items[2])],
        ),
        CandidateBatch(
            item_idxs=mixed_cands,
            stage1_scores=np.array([0.9, 0.5, 0.4], dtype=np.float32),
        ),
    )
    assert np.isfinite(feats.loc[0, "als_score"]) and np.isnan(feats.loc[1, "als_score"])
    assert np.isfinite(feats.loc[0, "ease_score"]) and np.isnan(feats.loc[1, "ease_score"])


def test_zeroshot_vlm_lazy_imports_and_precomputed_eval() -> None:
    # Ensure importing zeroshot_vlm did not pull in heavy GPU packages
    assert "torch" not in sys.modules or has_vlm_dependencies("siglip2")
    assert "transformers" not in sys.modules
    assert "open_clip" not in sys.modules

    cfg = load_config("configs/tiny.yaml")
    catalog_df = pd.read_parquet(cfg.paths.catalog_path)
    interactions_df = pd.read_parquet(cfg.paths.interactions_path)
    ptbr_df = pd.read_parquet(cfg.paths.ptbr_queries_path)
    stub_dir = cfg.paths.embeddings_dir("tiny_stub")

    # Deterministic mock encoder mapping PT-BR query strings to target item's text embedding
    item_txt = np.load(stub_dir / "item_txt.npy")
    query_to_target = {
        str(row.query_ptbr): int(row.target_item_idx)
        for row in ptbr_df.itertuples(index=False)
    }

    def mock_text_encoder(texts: list[str]) -> np.ndarray:
        vecs = [item_txt[query_to_target[t]] for t in texts]
        return np.stack(vecs, axis=0)

    vlm = ZeroShotVLMBaseline(
        name="siglip2_zeroshot",
        text_encoder=mock_text_encoder,
        alpha=cfg.stage1.fusion_alpha_default,
        history_decay=cfg.stage1.inference_history_decay,
        query_beta=cfg.stage1.inference_query_beta,
    ).fit(catalog_df, interactions_df, embeddings_dir=stub_dir)

    report, _ = evaluate_recommender(
        recommender=vlm,
        catalog_df=catalog_df,
        interactions_df=interactions_df,
        split="test",
        ptbr_queries_df=ptbr_df,
        item_embeddings=np.load(stub_dir / "item_fused.npy"),
        top_k=50,
        bootstrap_samples=50,
        seed=cfg.seed,
    )
    assert isinstance(report, EvalReport)
    assert report.slices["ptbr_search"].recall_at_10 > 0.5
    assert report.slices["item_cold_start"].num_queries > 0


def test_run_benchmark_end_to_end_into_tmp_path(tmp_path: Path) -> None:
    cfg = load_config("configs/tiny.yaml")
    reports = run_benchmark(
        config=cfg,
        split="test",
        baselines=["popularity", "bm25", "als", "ease"],
        output_dir=tmp_path,
        stub_run="tiny_stub",
    )
    assert [r.run_name for r in reports] == ["popularity", "bm25", "als", "ease"]

    for name in ("popularity", "bm25", "als", "ease"):
        json_path = tmp_path / f"metrics_{name}.json"
        assert json_path.exists()
        parsed = EvalReport.model_validate_json(json_path.read_text(encoding="utf-8"))
        assert set(parsed.slices.keys()) == set(SLICE_NAMES)
        assert parsed.latency_ms.p95_ms >= parsed.latency_ms.p50_ms >= 0.0
        assert parsed.slices["overall"].ci95_ndcg_at_10 is not None

    md_path = tmp_path / "benchmark_test.md"
    assert md_path.exists()
    md_text = md_path.read_text(encoding="utf-8")
    for name in ("popularity", "bm25", "als", "ease"):
        assert f"| {name} |" in md_text

    # Also test CLI entrypoint directly
    cli_dir = tmp_path / "cli_out"
    benchmark_cli_main(
        [
            "--config",
            "configs/tiny.yaml",
            "--split",
            "val",
            "--baselines",
            "popularity,ease",
            "--output-dir",
            str(cli_dir),
            "--stub-run",
            "tiny_stub",
        ]
    )
    assert (cli_dir / "metrics_popularity.json").exists()
    assert (cli_dir / "metrics_ease.json").exists()
    assert (cli_dir / "benchmark_val.md").exists()

    # Verify TwoStageEvalRecommender end-to-end on tiny_stub + real tiny LightGBM reranker
    from src.eval.run_benchmark import TwoStageEvalRecommender

    ts_dir = tmp_path / "two_stage_out"
    ts_dir.mkdir(parents=True, exist_ok=True)
    catalog_df = pd.read_parquet(cfg.paths.catalog_path)
    interactions_df = pd.read_parquet(cfg.paths.interactions_path)
    ptbr_df = pd.read_parquet(cfg.paths.ptbr_queries_path)
    ts_rec = TwoStageEvalRecommender(
        name="two_stage_complete",
        cfg=cfg,
        stage1_run="tiny_stub",
        extractor=None,
    ).fit(catalog_df, interactions_df)
    ts_report, _ = evaluate_recommender(
        recommender=ts_rec,
        catalog_df=catalog_df,
        interactions_df=interactions_df,
        split="test",
        ptbr_queries_df=ptbr_df,
        item_embeddings=np.load(cfg.paths.item_fused_emb_path("tiny_stub")),
        top_k=50,
        bootstrap_samples=50,
        seed=cfg.seed,
        run_name="two_stage_complete",
    )
    assert ts_report.run_name == "two_stage_complete"
    assert ts_report.slices["overall"].num_queries > 0

    # Verify --resume reuses cached metrics_popularity.json without error
    resumed = run_benchmark(
        config=cfg,
        split="test",
        baselines=["popularity"],
        output_dir=tmp_path,
        resume=True,
    )
    assert len(resumed) == 1
    assert resumed[0].run_name == "popularity"
