"""Track D verification suite: TwoStageEngine serving, TreeSHAP X-Ray, Gradio 6 Space, docs."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import gradio as gr
import lightgbm as lgb
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from PIL import Image

from space.app import (
    EXAMPLE_QUERIES,
    build_umap_figure,
    create_demo,
    render_xray_html,
)
from src.contracts import (
    RERANKER_FEATURE_NAMES,
    CandidateBatch,
    RecommendationResponse,
    UserContext,
    load_config,
)
from src.reranker.features import SharedFeatureExtractor, build_feature_spec
from src.serving.pipeline import TwoStageEngine


def _train_temp_reranker(tmp_dir: Path) -> tuple[Path, Path]:
    """Train a tiny deterministic LightGBM lambdarank model into tmp_dir for TreeSHAP tests."""
    cfg = load_config("configs/tiny.yaml")
    paths = cfg.paths
    catalog_df = pd.read_parquet(paths.catalog_path)
    item_img = np.load(paths.item_img_emb_path("tiny_stub"))
    item_txt = np.load(paths.item_txt_emb_path("tiny_stub"))
    item_fused = np.load(paths.item_fused_emb_path("tiny_stub"))

    extractor = SharedFeatureExtractor(
        catalog_df=catalog_df,
        item_img_emb=item_img,
        item_txt_emb=item_txt,
        item_fused_emb=item_fused,
        bayes_prior_m=cfg.data.bayes_prior_m,
    )

    rows: list[pd.DataFrame] = []
    labels: list[np.ndarray] = []
    groups: list[int] = []

    for q_idx in range(6):
        hist = (q_idx, q_idx + 6)
        cand_idxs = np.arange(q_idx * 15, q_idx * 15 + 15, dtype=np.int64) % len(catalog_df)
        u_vec = item_fused[hist[-1]]
        cand_scores = (item_fused[cand_idxs] @ u_vec).astype(np.float32)
        feats = extractor.extract(
            UserContext(user_idx=q_idx, history_item_idxs=hist, u_vec=u_vec),
            CandidateBatch(item_idxs=cand_idxs, stage1_scores=cand_scores),
        )
        rows.append(feats)
        y = np.zeros(len(cand_idxs), dtype=np.int32)
        y[0] = 2
        y[3] = 1
        labels.append(y)
        groups.append(len(cand_idxs))

    x_train = pd.concat(rows, ignore_index=True)
    y_train = np.concatenate(labels)
    ds = lgb.Dataset(x_train, label=y_train, group=groups)
    booster = lgb.train(
        {
            "objective": "lambdarank",
            "metric": "ndcg",
            "num_leaves": 7,
            "learning_rate": 0.1,
            "min_data_in_leaf": 2,
            "verbose": -1,
            "seed": 42,
        },
        ds,
        num_boost_round=12,
    )

    model_path = tmp_dir / "lgbm_reranker.txt"
    spec_path = tmp_dir / "feature_spec.json"
    booster.save_model(str(model_path))
    with spec_path.open("w", encoding="utf-8") as fh:
        json.dump(build_feature_spec(extractor), fh)
    return model_path, spec_path


def test_engine_fallback_cold_start_ptbr_and_en_queries() -> None:
    engine = TwoStageEngine.from_config(
        "configs/tiny.yaml",
        run_name="tiny_stub",
        use_reranker=False,
    )
    assert engine.has_reranker is False

    resp_pt = engine.recommend(
        history_item_idxs=(),
        query_text="tênis minimalista branco casual",
        top_k=5,
        xray_top_k=15,
    )
    validated = RecommendationResponse.model_validate_json(resp_pt.model_dump_json())
    assert len(validated.recommendations) == 5
    assert len(validated.xray_candidates) == 15
    assert len(validated.user_2d_trajectory) == 1
    assert np.isfinite(validated.user_2d_trajectory[0].x)
    assert np.isfinite(validated.user_2d_trajectory[0].y)
    assert validated.stage2_latency_ms == 0.0
    assert validated.recommendations[0].category_l2 == "Footwear"

    for cand in validated.xray_candidates:
        assert cand.rank_delta == 0
        assert cand.stage1_rank == cand.stage2_rank
        assert cand.top_contributions == []

    resp_en = engine.recommend(
        history_item_idxs=(),
        query_text="tailored black leather boots",
        top_k=5,
    )
    assert resp_en.recommendations[0].category_l2 == "Footwear"


def test_engine_reference_image_upload_fallback() -> None:
    engine = TwoStageEngine.from_config(
        "configs/tiny.yaml",
        run_name="tiny_stub",
        use_reranker=False,
    )
    # Use a real catalog thumbnail as an uploaded reference image
    sample_img = engine.get_item_pil_image(0)
    resp = engine.recommend(reference_image=sample_img, top_k=6)
    assert len(resp.recommendations) == 6
    assert len(resp.user_2d_trajectory) == 1
    assert resp.user_2d_trajectory[0].label == "Visual query"

    # Also verify numpy array image input works cleanly
    arr_img = np.asarray(Image.new("RGB", (64, 64), (30, 48, 82)), dtype=np.uint8)
    resp_arr = engine.recommend(reference_image=arr_img, top_k=4)
    assert len(resp_arr.recommendations) == 4


def test_engine_lgbm_treeshap_and_multiclick_trajectory(tmp_path: Path) -> None:
    model_path, spec_path = _train_temp_reranker(tmp_path)
    engine = TwoStageEngine.from_config(
        "configs/tiny.yaml",
        run_name="tiny_stub",
        use_reranker=True,
        reranker_model_path=model_path,
        feature_spec_path=spec_path,
    )
    assert engine.has_reranker is True

    # Pick 3 distinct items across different categories to observe trajectory shift
    cat_df = engine.catalog_df
    footwear_idx = int(cat_df.index[cat_df["category_l2"] == "Footwear"][0])
    outerwear_idx = int(cat_df.index[cat_df["category_l2"] == "Outerwear"][0])
    dress_idx = int(cat_df.index[cat_df["category_l2"] == "Dresses"][0])

    r1 = engine.recommend(history_item_idxs=[footwear_idx], top_k=8, xray_top_k=20)
    r2 = engine.recommend(history_item_idxs=[footwear_idx, outerwear_idx], top_k=8, xray_top_k=20)
    r3 = engine.recommend(
        history_item_idxs=[footwear_idx, outerwear_idx, dress_idx], top_k=8, xray_top_k=20
    )

    assert len(r1.user_2d_trajectory) == 1
    assert len(r2.user_2d_trajectory) == 2
    assert len(r3.user_2d_trajectory) == 3
    assert [pt.step for pt in r3.user_2d_trajectory] == [1, 2, 3]

    # Moving click history must shift the projected 2D user point
    p1 = (r1.user_2d_trajectory[-1].x, r1.user_2d_trajectory[-1].y)
    p2 = (r2.user_2d_trajectory[-1].x, r2.user_2d_trajectory[-1].y)
    p3 = (r3.user_2d_trajectory[-1].x, r3.user_2d_trajectory[-1].y)
    assert p1 != p2
    assert p2 != p3

    # Verify TreeSHAP top-3 FeatureContribution & RecommendationResponse JSON safety (no NaN)
    validated = RecommendationResponse.model_validate_json(r3.model_dump_json())
    assert validated.stage1_latency_ms >= 0.0
    assert validated.feature_latency_ms >= 0.0
    assert validated.stage2_latency_ms > 0.0
    assert validated.total_latency_ms > 0.0

    for idx, cand in enumerate(validated.xray_candidates, start=1):
        assert cand.stage2_rank == idx
        assert cand.rank_delta == cand.stage1_rank - cand.stage2_rank
        assert len(cand.top_contributions) == 3
        for contrib in cand.top_contributions:
            assert contrib.feature_name in RERANKER_FEATURE_NAMES
            assert np.isfinite(contrib.shap_value)
            if contrib.value is not None:
                assert np.isfinite(contrib.value)


def test_engine_from_hf_hub_mocked(tmp_path: Path) -> None:
    cfg = load_config("configs/tiny.yaml")
    local_root = cfg.paths.root

    def _fake_hf_download(
        repo_id: str,
        filename: str,
        repo_type: str = "model",
        cache_dir: str | None = None,
    ) -> str:
        target = local_root / filename
        if not target.exists():
            raise FileNotFoundError(filename)
        return str(target)

    with patch("huggingface_hub.hf_hub_download", side_effect=_fake_hf_download):
        engine = TwoStageEngine.from_hf_hub(
            repo_id="mock-user/mock-model",
            run_name="tiny_stub",
            use_reranker=False,
        )
    assert engine.num_items == len(pd.read_parquet(cfg.paths.catalog_path))


def test_gradio_space_create_demo_and_callbacks(tmp_path: Path) -> None:
    model_path, spec_path = _train_temp_reranker(tmp_path)
    engine = TwoStageEngine.from_config(
        "configs/tiny.yaml",
        run_name="tiny_stub",
        use_reranker=True,
        reranker_model_path=model_path,
        feature_spec_path=spec_path,
    )
    demo = create_demo(engine=engine, top_k=8)
    assert isinstance(demo, gr.Blocks)

    callbacks = demo._recsys_callbacks  # type: ignore[attr-defined]
    gal, g_idxs, hist, fig, xray_html, session_html = callbacks["on_search"](
        EXAMPLE_QUERIES[0], None, []
    )
    assert len(gal) == 8
    assert len(g_idxs) == 8
    assert isinstance(gal[0][0], Image.Image)
    assert isinstance(gal[0][1], str)
    assert hist == []
    assert isinstance(fig, go.Figure)
    assert len(fig.data) >= 3
    assert "Stage 2 Active" in xray_html
    assert "Total E2E" in xray_html
    assert EXAMPLE_QUERIES[0] in session_html

    # Simulate clicking tile index 0 in Gallery
    fake_evt = SimpleNamespace(index=0)
    gal2, g_idxs2, hist2, fig2, xray2, sess2 = callbacks["on_gallery_select"](
        fake_evt, g_idxs, hist, EXAMPLE_QUERIES[0], None
    )
    assert hist2 == [g_idxs[0]]
    assert len(gal2) == 8
    assert isinstance(fig2, go.Figure)
    assert "User Trajectory" in [trace.name for trace in fig2.data]

    # Reset session clears query & history
    q_clr, img_clr, gal3, g_idxs3, hist3, fig3, xray3, sess3 = callbacks["on_clear_session"]()
    assert q_clr == ""
    assert img_clr is None
    assert hist3 == []
    assert len(gal3) == 8

    # Standalone helper sanity check
    resp = engine.recommend(history_item_idxs=hist2, top_k=5)
    standalone_fig = build_umap_figure(engine, resp, hist2)
    assert isinstance(standalone_fig, go.Figure)
    standalone_html = render_xray_html(resp, has_reranker=True)
    assert "xray-card" in standalone_html


def test_documentation_files_present_and_complete() -> None:
    model_card = Path("MODEL_CARD.md").read_text(encoding="utf-8")
    readme_en = Path("README.md").read_text(encoding="utf-8")
    readme_pt = Path("README_PTBR.md").read_text(encoding="utf-8")

    # MODEL_CARD.md checks
    assert model_card.startswith("---\n")
    assert "license: apache-2.0" in model_card
    assert "base_model: google/siglip2-base-patch16-224" in model_card
    assert "AutoModel.from_pretrained" in model_card
    assert "TBD" not in model_card
    for name in (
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
    ):
        assert name in model_card

    # README.md checks
    assert "```mermaid" in readme_en
    assert "--profile tiny" in readme_en or "configs/tiny.yaml" in readme_en
    assert "LightGBM" in readme_en
    assert "TBD" not in readme_en

    # README_PTBR.md checks
    assert "Dois Estágios" in readme_pt
    assert "zero vazamento" in readme_pt.lower() or "zero-leakage" in readme_pt.lower()
    assert "TreeSHAP" in readme_pt
    assert "two_stage_complete" in readme_pt


def test_umap_sampling_and_deploy_space_bundle(tmp_path: Path) -> None:
    from scripts.deploy_hf import stage_space_bundle

    engine = TwoStageEngine.from_config(
        "configs/tiny.yaml",
        run_name="tiny_stub",
        use_reranker=False,
    )
    resp = engine.recommend(
        history_item_idxs=[0, 1],
        query_text="tênis minimalista branco casual",
        top_k=5,
    )
    fig = build_umap_figure(engine, resp, history_item_idxs=[0, 1], max_bg_points=100)
    assert isinstance(fig, go.Figure)
    cat_names = set(engine.umap_df["cluster_label"].astype(str).unique())
    bg_total = sum(len(trace.x) for trace in fig.data if trace.name in cat_names)
    assert bg_total == 100
    assert "Top-K Recs" in [trace.name for trace in fig.data]
    assert "User Trajectory" in [trace.name for trace in fig.data]

    # Verify deploy_hf staging bundle contents and zero artifacts leakage
    bundle_dir = tmp_path / "space_bundle"
    manifest = stage_space_bundle(Path(".").resolve(), bundle_dir)
    for expected in (
        "README.md",
        "app.py",
        "requirements.txt",
        "configs/full.yaml",
        "space/__init__.py",
        "space/app.py",
        "space/theme.css",
        "src/contracts.py",
        "src/data/ptbr_generator.py",
        "src/reranker/features.py",
        "src/serving/pipeline.py",
    ):
        assert expected in manifest
        assert (bundle_dir / expected).is_file()
    assert not (bundle_dir / "artifacts").exists()


def test_build_static_space_tiny_offline(tmp_path: Path) -> None:
    from scripts.build_static_space import build_static_space

    out_dir = tmp_path / "static_space"
    summary = build_static_space(
        repo_root=Path(".").resolve(),
        output_dir=out_dir,
        source="tiny",
        max_items=60,
        max_umap_bg=120,
    )
    assert summary["num_items"] == 60
    assert summary["num_thumbs"] == 60
    assert summary["num_presets"] == 1 + len(EXAMPLE_QUERIES)

    readme = (out_dir / "README.md").read_text(encoding="utf-8")
    assert "sdk: static" in readme
    assert "app_file: index.html" in readme
    for rel in ("index.html", "styles.css", "app.js", "data/demo_data.json"):
        assert (out_dir / rel).is_file()

    payload = json.loads((out_dir / "data" / "demo_data.json").read_text(encoding="utf-8"))
    assert len(payload["items"]) == 60
    assert len(payload["umap_bg"]) == 120
    assert "" in payload["presets"]
    assert EXAMPLE_QUERIES[0] in payload["presets"]
    assert len(payload["lexicon"]) > 0
    assert len(list((out_dir / "thumbs").glob("*.jpg"))) == 60
