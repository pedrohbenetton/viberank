"""Track D verification suite: TwoStageEngine serving, TreeSHAP X-Ray, Gradio 6 Space, docs."""

from __future__ import annotations

import json
import shutil
import subprocess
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
        "src/serving/outfit.py",
        "src/serving/pipeline.py",
        "src/serving/query_grounding.py",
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
    assert "intent_rules" in payload
    assert "outfit_rules" in payload
    assert summary["total_kb"] < 10240.0
    assert len(list((out_dir / "thumbs").glob("*.jpg"))) == 60

    sample_item = payload["items"][0]
    for req_key in (
        "item_idx",
        "title",
        "brand",
        "cat_l2",
        "cat_l3",
        "price",
        "slot",
        "aud",
        "colors",
        "vibes",
        "title_toks",
        "cat_toks",
        "brand_toks",
        "txt_emb",
        "emb",
    ):
        assert req_key in sample_item
    assert "toks" not in sample_item
    assert "ctoks" not in sample_item
    assert len(sample_item["txt_emb"]) == len(sample_item["emb"])
    assert len(sample_item["emb"]) <= 48

    html_text = (out_dir / "index.html").read_text(encoding="utf-8")
    js_text = (out_dir / "app.js").read_text(encoding="utf-8")
    assert "Montar Look (Outfit Builder)" in html_text
    assert '<div class="product-card" role="button"' in js_text
    assert '<button class="product-card"' not in js_text


def _run_node_harness(static_dir: Path, script_body: str) -> dict:
    import pytest

    node_bin = shutil.which("node")
    if not node_bin:
        pytest.skip("node binary not available")

    harness_path = static_dir / "_node_verify.cjs"
    harness_path.write_text(script_body, encoding="utf-8")
    try:
        proc = subprocess.run(
            [node_bin, str(harness_path)],
            capture_output=True,
            text=True,
            check=True,
        )
        return json.loads(proc.stdout)
    finally:
        if harness_path.exists():
            harness_path.unlink()


def test_static_space_node_client_and_look_builder(tmp_path: Path) -> None:
    from scripts.build_static_space import build_static_space

    out_dir = tmp_path / "static_space"
    build_static_space(
        repo_root=Path(".").resolve(),
        output_dir=out_dir,
        source="tiny",
        max_items=60,
        max_umap_bg=100,
    )
    res = _run_node_harness(
        out_dir,
        """
const fs = require("fs");
const path = require("path");
const app = require("./app.js");
const demo = JSON.parse(fs.readFileSync(path.join(__dirname, "data", "demo_data.json"), "utf-8"));
app.setDemoData(demo);

const rShoes = app.runLiveClientTwoStage("white shoes", []);
const rGibberish = app.runLiveClientTwoStage("zzqqxx9988gibberish", []);
const seed = demo.items.find((it) => it.slot === "footwear") || demo.items[0];
const lookSeed = app.buildLookClientSide({ seedItemIdxs: [seed.item_idx] });
const lookQuery = app.buildLookClientSide({ queryText: "boho summer dress" });

console.log(JSON.stringify({
  shoes_count: rShoes.recommendations.length,
  shoes_top_cats: rShoes.recommendations.slice(0, 5).map((c) => c.category_l2),
  gibberish_zero: Boolean(rGibberish.zero_match),
  gibberish_count: rGibberish.recommendations.length,
  look_seed_slots: lookSeed.complete_look.map((p) => p.slot),
  look_query_slots: lookQuery.complete_look.map((p) => p.slot),
}));
""",
    )
    assert res["shoes_count"] > 0
    assert all(cat == "Footwear" for cat in res["shoes_top_cats"])
    assert res["gibberish_zero"] is True
    assert res["gibberish_count"] == 0
    for slots in (res["look_seed_slots"], res["look_query_slots"]):
        assert "excluded" not in slots
        assert not ("one_piece" in slots and ("top" in slots or "bottom" in slots))
        assert len(slots) == len(set(slots))


def test_build_static_space_local_24k_bundle_and_node_parity(tmp_path: Path) -> None:
    import pytest
    from huggingface_hub import snapshot_download

    from scripts.build_static_space import MODEL_REPO_ID, build_static_space

    try:
        snapshot_download(MODEL_REPO_ID, repo_type="model", local_files_only=True)
    except Exception:
        pytest.skip("Full 24k model snapshot not cached locally")

    out_dir = tmp_path / "static_24k"
    summary = build_static_space(
        repo_root=Path(".").resolve(),
        output_dir=out_dir,
        source="local",
        max_items=720,
        max_umap_bg=1500,
    )
    assert summary["num_items"] == 720
    assert summary["total_kb"] < 10240.0
    assert summary["demo_json_kb"] < 2560.0

    res = _run_node_harness(
        out_dir,
        """
const fs = require("fs");
const path = require("path");
const app = require("./app.js");
const demo = JSON.parse(fs.readFileSync(path.join(__dirname, "data", "demo_data.json"), "utf-8"));
app.setDemoData(demo);

const qWhiteShoes = app.runLiveClientTwoStage("white shoes", []);
const qTenis = app.runLiveClientTwoStage("tênis minimalista branco casual", []);
const qBag = app.runLiveClientTwoStage("minimalist black leather crossbody bag", []);
const qBabyBlueDress = app.runLiveClientTwoStage("baby blue dress", []);
const qTenisInfantil = app.runLiveClientTwoStage("tênis infantil", []);
const qGibberish = app.runLiveClientTwoStage("zzqqxx9988gibberish", []);

const itemById = new Map(demo.items.map((it) => [it.item_idx, it]));
const sneakerSeed = demo.items.find((it) => it.slot === "footwear" && it.aud !== "kids");
const bagSeed = demo.items.find((it) => it.slot === "bag" && it.aud === "women");
const lookSneaker = app.buildLookClientSide({ seedItemIdxs: [sneakerSeed.item_idx] });
const lookBag = app.buildLookClientSide({ seedItemIdxs: [bagSeed.item_idx] });
const lookBoho = app.buildLookClientSide({ queryText: "boho summer dress" });
const lookTenisCasual = app.buildLookClientSide({ queryText: "tênis minimalista branco casual" });
const has9083 = itemById.has(9083);
const look9083 = has9083 ? app.buildLookClientSide({ seedItemIdxs: [9083] }) : null;

const onePieceL3s = new Set([
  "jumpsuits",
  "suits",
  "overalls",
  "pant sets",
  "tracksuits",
  "suit sets",
  "rompers",
  "active sweatsuits",
  "short sets",
  "skirt sets",
  "two-piece suits",
  "one-piece suits",
  "clothing sets",
  "sets",
]);
const badPantTrouserGaiter = demo.items.filter(
  (it) =>
    it.cat_l2 === "Clothing" &&
    !onePieceL3s.has((it.cat_l3 || "").toLowerCase()) &&
    /\\b(?:pant|pants|trousers?|gaiters?)\\b/i.test(it.title) &&
    (it.slot === "one_piece" || it.slot === "footwear")
);
const badPurseLight = demo.items.filter(
  (it) => /\\b(?:purse light|bag light)\\b/i.test(it.title) && it.slot === "bag"
);
const badClutter = demo.items.filter(
  (it) =>
    /otterbox/i.test(it.title) ||
    /\\b(?:bifold|wristlet)\\s+wallets?\\b/i.test(it.title) ||
    /\\b2[- ]?pack\\b.*\\beva\\b.*\\brain/i.test(it.title) ||
    /\\b(?:tricorn|colonial)\\b/i.test(it.title) ||
    /\\bbjj\\s+gi\\b/i.test(it.title) ||
    /\\bpadded\\s+bike\\b|\\bcycling\\s+(?:clothes|suit|jersey)\\b/i.test(it.title) ||
    /\\bbathing\\s+suits?\\b/i.test(it.title) ||
    /\\bunion\\s+suits?\\b/i.test(it.title) ||
    /\\b(?:lingerie|cami\\s+sets?)\\b/i.test(it.title)
);
const dressSeeds = demo.items.filter(
  (it) =>
    it.slot === "one_piece" &&
    /\\bdress\\b/i.test(it.title) &&
    !/\\b(men'?s?|unisex)\\b/i.test(it.title)
);
const dressMenLeaks = [];
for (const d of dressSeeds) {
  const lk = app.buildLookClientSide({ seedItemIdxs: [d.item_idx] });
  if (lk.complete_look.some((p) => p.audience === "men")) {
    dressMenLeaks.push({ title: d.title, aud: d.aud, eff: lk.effective_audience });
  }
}
const crossGenderMixes = [];
for (const it of demo.items) {
  if (it.slot === "excluded") continue;
  const lk = app.buildLookClientSide({ seedItemIdxs: [it.item_idx] });
  const lookAuds = new Set(lk.complete_look.map((p) => p.audience));
  if (lookAuds.has("men") && lookAuds.has("women")) {
    crossGenderMixes.push({ seed: it.item_idx, where: "complete_look" });
    continue;
  }
  const slotAuds = new Set();
  for (const cands of Object.values(lk.slots)) {
    for (const c of cands) slotAuds.add(c.audience);
  }
  if (slotAuds.has("men") && slotAuds.has("women")) {
    crossGenderMixes.push({ seed: it.item_idx, where: "slots" });
  }
}
const whiteExp =
  (demo.intent_rules &&
    demo.intent_rules.color_expansions &&
    demo.intent_rules.color_expansions.white) ||
  [];

console.log(JSON.stringify({
  white_shoes: qWhiteShoes.recommendations.slice(0, 5).map((c) => ({
    title: c.title, l2: c.category_l2, l3: c.category_l3,
    aud: (itemById.get(c.item_idx) || {}).aud
  })),
  tenis: qTenis.recommendations.slice(0, 5).map((c) => ({
    title: c.title, l2: c.category_l2, l3: c.category_l3,
    aud: (itemById.get(c.item_idx) || {}).aud
  })),
  bag: qBag.recommendations.slice(0, 5).map((c) => ({
    title: c.title, l2: c.category_l2, l3: c.category_l3
  })),
  baby_blue_dress: qBabyBlueDress.recommendations.slice(0, 5).map((c) => {
    const it = itemById.get(c.item_idx) || {};
    return { title: c.title, l2: c.category_l2, l3: c.category_l3, slot: it.slot, aud: it.aud };
  }),
  tenis_infantil: qTenisInfantil.recommendations.slice(0, 5).map((c) => {
    const it = itemById.get(c.item_idx) || {};
    return { title: c.title, l2: c.category_l2, l3: c.category_l3, slot: it.slot, aud: it.aud };
  }),
  gibberish_zero: Boolean(qGibberish.zero_match),
  gibberish_len: qGibberish.recommendations.length,
  look_sneaker_slots: lookSneaker.complete_look.map((p) => p.slot),
  look_sneaker_auds: lookSneaker.complete_look.map((p) => p.audience),
  look_bag_slots: lookBag.complete_look.map((p) => p.slot),
  look_bag_auds: lookBag.complete_look.map((p) => p.audience),
  look_boho_slots: lookBoho.complete_look.map((p) => p.slot),
  look_tenis_casual_slots: lookTenisCasual.complete_look.map((p) => p.slot),
  look_tenis_casual_excl: lookTenisCasual.excluded_slots,
  has_9083: has9083,
  look_9083_slots: look9083 ? look9083.complete_look.map((p) => p.slot) : [],
  look_9083_excl: look9083 ? look9083.excluded_slots : [],
  bad_pant_trouser_gaiter_count: badPantTrouserGaiter.length,
  bad_purse_light_count: badPurseLight.length,
  bad_clutter_count: badClutter.length,
  dress_seed_count: dressSeeds.length,
  dress_men_leaks: dressMenLeaks,
  cross_gender_mixes: crossGenderMixes,
  has_standalone_off_in_white: whiteExp.includes("off"),
}));
""",
    )
    assert res["has_standalone_off_in_white"] is False
    assert res["bad_pant_trouser_gaiter_count"] == 0
    assert res["bad_purse_light_count"] == 0
    assert res["bad_clutter_count"] == 0
    assert res["dress_seed_count"] > 0
    assert res["dress_men_leaks"] == []
    assert res["cross_gender_mixes"] == []

    if "one_piece" in res["look_tenis_casual_excl"]:
        assert "top" in res["look_tenis_casual_slots"]
        assert "bottom" in res["look_tenis_casual_slots"]
        assert "one_piece" not in res["look_tenis_casual_slots"]
    else:
        assert "top" in res["look_tenis_casual_excl"]
        assert "bottom" in res["look_tenis_casual_excl"]
        assert "one_piece" in res["look_tenis_casual_slots"]
        assert "top" not in res["look_tenis_casual_slots"]
        assert "bottom" not in res["look_tenis_casual_slots"]
    if res["has_9083"]:
        assert "one_piece" in res["look_9083_excl"]
        assert "top" in res["look_9083_slots"]
        assert "bottom" in res["look_9083_slots"]
        assert "one_piece" not in res["look_9083_slots"]

    assert len(res["baby_blue_dress"]) > 0
    for item in res["baby_blue_dress"]:
        low = f"{item['title']} {item['l3']}".lower()
        assert item["slot"] == "one_piece"
        assert item["aud"] != "kids"
        assert "dress pant" not in low
        assert "dress shirt" not in low
        assert "fedora" not in low

    assert len(res["tenis_infantil"]) > 0
    assert any(item["aud"] == "kids" for item in res["tenis_infantil"])
    for item in res["tenis_infantil"]:
        assert item["slot"] == "footwear"

    assert len(res["white_shoes"]) == 5
    for item in res["white_shoes"]:
        low = f"{item['title']} {item['l2']} {item['l3']}".lower()
        assert item["aud"] != "kids"
        assert "earring" not in low
        assert "sunglasses" not in low
        assert "backpack" not in low
        assert "strike off" not in item["title"].lower()

    assert len(res["tenis"]) == 5
    for item in res["tenis"]:
        low = f"{item['title']} {item['l2']} {item['l3']}".lower()
        assert item["aud"] != "kids"
        assert "backpack" not in low
        assert "sackpack" not in low
        assert "clog" not in low

    assert len(res["bag"]) == 5
    for item in res["bag"]:
        low = f"{item['title']} {item['l3']}".lower()
        assert "wallet" not in low
        assert "money clip" not in low
        assert "backpack" not in low

    assert res["gibberish_zero"] is True
    assert res["gibberish_len"] == 0

    for slots in (res["look_sneaker_slots"], res["look_bag_slots"], res["look_boho_slots"]):
        assert "excluded" not in slots
        assert not ("one_piece" in slots and ("top" in slots or "bottom" in slots))
        assert len(slots) == len(set(slots))
    assert "kids" not in res["look_sneaker_auds"]
    assert "men" not in res["look_bag_auds"]
    assert "kids" not in res["look_bag_auds"]
