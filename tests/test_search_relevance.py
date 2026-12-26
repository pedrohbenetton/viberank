"""Tests for bilingual query grounding, composite-L2 guard, reranker guards, and 24k relevance."""

from __future__ import annotations

import io
import json
import subprocess
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.contracts import (
    RERANKER_FEATURE_NAMES,
    CandidateBatch,
    RecommendationResponse,
    UserContext,
    load_config,
)
from src.eval.metrics import evaluate_recommender
from src.eval.run_benchmark import TwoStageEvalRecommender
from src.reranker.features import SharedFeatureExtractor, build_feature_spec
from src.serving.pipeline import TwoStageEngine
from src.serving.query_grounding import (
    CatalogQueryIndex,
    build_precision_bilingual_lexicon,
    export_static_intent_rules,
    parse_fashion_query,
)


def _dummy_jpeg_bytes(rgb: tuple[int, int, int] = (240, 240, 240)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), rgb).save(buf, format="JPEG")
    return buf.getvalue()


def _make_adversarial_catalog() -> pd.DataFrame:
    """Create a small catalog containing the exact failure modes from production."""
    raw_img = _dummy_jpeg_bytes()
    rows = [
        # 0: Real adult white casual sneaker
        {
            "item_idx": 0,
            "parent_asin": "B000SNK01",
            "title": "Minimalist White Canvas Low Top Casual Sneaker for Women",
            "brand": "VeroStep",
            "category_l2": "Shoes",
            "category_l3": "Fashion Sneakers",
            "price": 58.0,
            "avg_rating_s1": 4.6,
            "rating_count_s1": 12,
            "first_seen_ts_s1": 1000,
            "image_url": "https://example.com/0.jpg",
            "image_bytes": raw_img,
            "is_cold_test": False,
            "is_long_tail": False,
        },
        # 1: Composite-L2 jewelry trap ("Clothing, Shoes & Jewelry")
        {
            "item_idx": 1,
            "parent_asin": "B000EAR01",
            "title": "Cubic Zirconia Stud Earrings White Gold Plated Jewelry",
            "brand": "LuxGem",
            "category_l2": "Clothing, Shoes & Jewelry",
            "category_l3": "Stud",
            "price": 19.0,
            "avg_rating_s1": 4.9,
            "rating_count_s1": 400,
            "first_seen_ts_s1": 1000,
            "image_url": "https://example.com/1.jpg",
            "image_bytes": raw_img,
            "is_cold_test": False,
            "is_long_tail": False,
        },
        # 2: Baby/toddler shoe trap
        {
            "item_idx": 2,
            "parent_asin": "B000KID01",
            "title": "Saucony Unisex-child Baby Jazz White Sneaker",
            "brand": "Saucony",
            "category_l2": "Shoes",
            "category_l3": "Sneakers",
            "price": 32.0,
            "avg_rating_s1": 4.8,
            "rating_count_s1": 350,
            "first_seen_ts_s1": 1000,
            "image_url": "https://example.com/2.jpg",
            "image_bytes": raw_img,
            "is_cold_test": False,
            "is_long_tail": False,
        },
        # 3: Backpack / sackpack trap
        {
            "item_idx": 3,
            "parent_asin": "B000BAG99",
            "title": "High Sierra Loop Casual Daypack Backpack White",
            "brand": "High Sierra",
            "category_l2": "Backpacks",
            "category_l3": "Casual Daypacks",
            "price": 45.0,
            "avg_rating_s1": 4.7,
            "rating_count_s1": 500,
            "first_seen_ts_s1": 1000,
            "image_url": "https://example.com/3.jpg",
            "image_bytes": raw_img,
            "is_cold_test": False,
            "is_long_tail": False,
        },
        # 4: Clog trap
        {
            "item_idx": 4,
            "parent_asin": "B000CLG01",
            "title": "Crocs Baya Clogs Casual Slip On White",
            "brand": "Crocs",
            "category_l2": "Shoes",
            "category_l3": "Clogs & Mules",
            "price": 40.0,
            "avg_rating_s1": 4.8,
            "rating_count_s1": 600,
            "first_seen_ts_s1": 1000,
            "image_url": "https://example.com/4.jpg",
            "image_bytes": raw_img,
            "is_cold_test": False,
            "is_long_tail": False,
        },
        # 5: Real black leather crossbody bag
        {
            "item_idx": 5,
            "parent_asin": "B000CRS01",
            "title": "Minimalist Genuine Black Leather Crossbody Bag",
            "brand": "Atelier",
            "category_l2": "Handbags & Wallets",
            "category_l3": "Crossbody Bags",
            "price": 95.0,
            "avg_rating_s1": 4.7,
            "rating_count_s1": 15,
            "first_seen_ts_s1": 1000,
            "image_url": "https://example.com/5.jpg",
            "image_bytes": raw_img,
            "is_cold_test": False,
            "is_long_tail": False,
        },
        # 6: Wallet trap
        {
            "item_idx": 6,
            "parent_asin": "B000WAL01",
            "title": "kinzd Minimalist Black Leather Money Clip Front Pocket Wallet",
            "brand": "kinzd",
            "category_l2": "Accessories",
            "category_l3": "Wallets",
            "price": 22.0,
            "avg_rating_s1": 4.9,
            "rating_count_s1": 480,
            "first_seen_ts_s1": 1000,
            "image_url": "https://example.com/6.jpg",
            "image_bytes": raw_img,
            "is_cold_test": False,
            "is_long_tail": False,
        },
        # 7: Backpack purse trap under Handbags & Wallets
        {
            "item_idx": 7,
            "parent_asin": "B000BKP01",
            "title": "UTO Women Backpack Purse Minimalist Black Leather Rucksack",
            "brand": "UTO",
            "category_l2": "Handbags & Wallets",
            "category_l3": "Fashion Backpacks",
            "price": 49.0,
            "avg_rating_s1": 4.8,
            "rating_count_s1": 420,
            "first_seen_ts_s1": 1000,
            "image_url": "https://example.com/7.jpg",
            "image_bytes": raw_img,
            "is_cold_test": False,
            "is_long_tail": False,
        },
    ]
    return pd.DataFrame(rows)


def _train_tiny_reranker(tmp_dir: Path) -> tuple[Path, Path]:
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
    rows, labels, groups = [], [], []
    for q_idx in range(6):
        hist = (q_idx, q_idx + 6)
        cand_idxs = np.arange(q_idx * 12, q_idx * 12 + 12, dtype=np.int64) % len(catalog_df)
        u_vec = item_fused[hist[-1]]
        cand_scores = (item_fused[cand_idxs] @ u_vec).astype(np.float32)
        feats = extractor.extract(
            UserContext(user_idx=q_idx, history_item_idxs=hist, u_vec=u_vec),
            CandidateBatch(item_idxs=cand_idxs, stage1_scores=cand_scores),
        )
        rows.append(feats)
        y = np.zeros(len(cand_idxs), dtype=np.int32)
        y[0] = 2
        y[2] = 1
        labels.append(y)
        groups.append(len(cand_idxs))

    ds = lgb.Dataset(pd.concat(rows, ignore_index=True), label=np.concatenate(labels), group=groups)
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
        num_boost_round=10,
    )
    model_path = tmp_dir / "lgbm_reranker.txt"
    spec_path = tmp_dir / "feature_spec.json"
    booster.save_model(str(model_path))
    spec_path.write_text(json.dumps(build_feature_spec(extractor)), encoding="utf-8")
    return model_path, spec_path


def test_parse_fashion_query_and_precision_lexicon() -> None:
    lexicon = build_precision_bilingual_lexicon()
    assert "casual" not in lexicon["tenis"]
    assert "sneakers" not in lexicon.get("casual", [])

    q_pt = parse_fashion_query("tênis minimalista branco casual")
    assert q_pt.primary_slot == "footwear"
    assert {"footwear", "sneakers"}.issubset(q_pt.target_slots)
    assert "white" in q_pt.color_terms
    assert {"minimalist", "casual"}.issubset(q_pt.vibe_terms)
    assert q_pt.allow_kids is False

    q_en = parse_fashion_query("white shoes")
    assert q_en.primary_slot == "footwear"
    assert "white" in q_en.color_terms
    assert q_en.allow_kids is False

    q_bag = parse_fashion_query("minimalist black leather crossbody bag")
    assert q_bag.primary_slot == "bag"
    assert {"bag", "crossbody"}.issubset(q_bag.target_slots)
    assert "black" in q_bag.color_terms
    assert "leather" in q_bag.material_terms
    assert "minimalist" in q_bag.vibe_terms
    assert "backpack" in q_bag.excluded_title_keywords

    # Phrase disambiguation: denim jacket is outerwear, oxford shirt is top
    q_jkt = parse_fashion_query("jaqueta jeans oversized estilo streetwear")
    assert q_jkt.primary_slot == "outerwear"
    assert "denim" in q_jkt.material_terms

    q_ox = parse_fashion_query("camisa social oxford")
    assert q_ox.primary_slot == "top"

    q_kids = parse_fashion_query("tênis infantil branco")
    assert q_kids.allow_kids is True
    assert q_kids.audience == "kids"


def test_catalog_query_index_composite_l2_and_category_guards() -> None:
    cat = _make_adversarial_catalog()
    index = CatalogQueryIndex(cat)

    # 1. "tênis minimalista branco casual" picks adult white sneaker (#0) over backpack/clogs
    top_idxs, _, _ = index.search("tênis minimalista branco casual", top_k=3)
    assert int(top_idxs[0]) == 0

    # 2. "white shoes" must NOT let composite-L2 earrings (#1) or Baby Jazz (#2) beat #0
    top_white, _, _ = index.search("white shoes", top_k=3)
    assert int(top_white[0]) == 0
    details_white = index.score_details("white shoes")
    assert bool(details_white.excluded_mask[1]) is True
    assert bool(details_white.kids_mask[2]) is True
    assert details_white.total_scores[0] > details_white.total_scores[1]
    assert details_white.total_scores[0] > details_white.total_scores[2]

    # 3. "minimalist black leather crossbody bag" picks crossbody (#5) over wallet/backpack
    top_bag, _, _ = index.search("minimalist black leather crossbody bag", top_k=3)
    assert int(top_bag[0]) == 5
    details_bag = index.score_details("minimalist black leather crossbody bag")
    assert bool(details_bag.excluded_mask[6]) is True
    assert bool(details_bag.excluded_mask[7]) is True

    # 4. Centroid encoding uses item_txt_emb cleanly without outlier collapse
    rng = np.random.default_rng(7)
    item_txt = rng.normal(size=(len(cat), 16)).astype(np.float32)
    item_txt /= np.linalg.norm(item_txt, axis=1, keepdims=True)
    vec, matched = index.encode_text_centroid("white shoes", item_txt)
    assert matched is True
    assert vec.shape == (16,)
    assert np.isclose(np.linalg.norm(vec), 1.0, atol=1e-4)

    # 5. Exported static rules are JSON-serializable and complete
    rules = export_static_intent_rules()
    serialized = json.dumps(rules)
    assert len(serialized) > 500
    assert "clothing, shoes & jewelry" in rules["composite_l2_labels"]
    assert "tenis" in rules["lexicon"]
    assert "footwear" in rules["slot_exclusions"]


def test_engine_guards_and_query_aware_stage2_on_tiny(tmp_path: Path) -> None:
    # 1. Strict use_reranker=False guard
    eng_no_s2 = TwoStageEngine.from_config(
        "configs/tiny.yaml",
        run_name="tiny_stub",
        use_reranker=False,
    )
    resp_no_s2 = eng_no_s2.recommend(
        history_item_idxs=(),
        query_text="tênis minimalista branco casual",
        top_k=5,
        xray_top_k=10,
    )
    assert resp_no_s2.stage2_latency_ms == 0.0
    assert resp_no_s2.recommendations[0].category_l2 == "Footwear"
    for cand in resp_no_s2.xray_candidates:
        assert cand.rank_delta == 0
        assert cand.stage1_rank == cand.stage2_rank
        assert cand.top_contributions == []

    # 2. Strict image-only guard (no text intent filtering when query_text is empty/None)
    sample_img = eng_no_s2.get_item_pil_image(0)
    resp_img = eng_no_s2.recommend(reference_image=sample_img, query_text="   ", top_k=5)
    assert len(resp_img.recommendations) == 5
    assert resp_img.user_2d_trajectory[0].label == "Visual query"

    # 3. Query-aware Stage 2 with LightGBM reranker enabled on tiny
    model_path, spec_path = _train_tiny_reranker(tmp_path)
    eng_s2 = TwoStageEngine.from_config(
        "configs/tiny.yaml",
        run_name="tiny_stub",
        use_reranker=True,
        reranker_model_path=model_path,
        feature_spec_path=spec_path,
    )
    resp_cold_q = eng_s2.recommend(
        history_item_idxs=(),
        query_text="tênis minimalista branco casual",
        top_k=5,
        xray_top_k=10,
    )
    validated = RecommendationResponse.model_validate_json(resp_cold_q.model_dump_json())
    assert validated.stage2_latency_ms > 0.0
    assert validated.recommendations[0].category_l2 == "Footwear"
    assert validated.recommendations[1].category_l2 == "Footwear"
    for cand in validated.xray_candidates:
        assert len(cand.top_contributions) == 3
        for contrib in cand.top_contributions:
            assert contrib.feature_name in RERANKER_FEATURE_NAMES
            assert np.isfinite(contrib.shap_value)

    # 4. History + text query keeps category grounded while personalizing
    footwear_idx = int(eng_s2.catalog_df.index[eng_s2.catalog_df["category_l2"] == "Footwear"][0])
    resp_warm_q = eng_s2.recommend(
        history_item_idxs=[footwear_idx],
        query_text="minimalist black leather crossbody bag",
        top_k=5,
    )
    assert resp_warm_q.recommendations[0].category_l3 == "Crossbody Bag"


def test_eval_recommender_ptbr_search_parity_on_tiny() -> None:
    cfg = load_config("configs/tiny.yaml")
    catalog_df = pd.read_parquet(cfg.paths.catalog_path)
    interactions_df = pd.read_parquet(cfg.paths.interactions_path)
    ptbr_df = pd.read_parquet(cfg.paths.ptbr_queries_path)

    rec = TwoStageEvalRecommender(
        name="two_stage_complete",
        cfg=cfg,
        stage1_run="tiny_stub",
        extractor=None,
    ).fit(catalog_df, interactions_df)
    report, _ = evaluate_recommender(
        recommender=rec,
        catalog_df=catalog_df,
        interactions_df=interactions_df,
        split="test",
        ptbr_queries_df=ptbr_df,
        item_embeddings=np.load(cfg.paths.item_fused_emb_path("tiny_stub")),
        top_k=50,
        bootstrap_samples=20,
        seed=cfg.seed,
        run_name="two_stage_complete",
    )
    assert report.slices["ptbr_search"].recall_at_10 > 0.25


def test_cached_24k_engine_target_queries_purity() -> None:
    from huggingface_hub import snapshot_download

    try:
        snap = Path(
            snapshot_download(
                repo_id="pedrohbenetton/siglip2-fashion-recsys-multilingual",
                local_files_only=True,
            )
        )
    except Exception:
        pytest.skip("Local HF snapshot siglip2-fashion-recsys-multilingual not cached")

    if not (snap / "catalog.parquet").exists():
        pytest.skip("Cached snapshot missing catalog.parquet")

    # Test CPU fallback mode in-process (keeps sys.modules free of torch/transformers)
    engine = TwoStageEngine.from_hf_hub(
        "pedrohbenetton/siglip2-fashion-recsys-multilingual",
        run_name="siglip2_ft_multimodal_hn_ptbr",
        use_reranker=True,
        encoder_mode="fallback",
    )

    banned_tokens = (
        "backpack",
        "sackpack",
        "earring",
        "sunglass",
        "wallet",
        "money clip",
        "clog",
        "baby",
        "toddler",
        "unisex-child",
    )

    for query_text in ("tênis minimalista branco casual", "white shoes"):
        resp = engine.recommend(history_item_idxs=(), query_text=query_text, top_k=5)
        assert len(resp.recommendations) == 5
        for cand in resp.recommendations:
            assert cand.category_l2 in {"Shoes", "Boot Shop"}, (
                f"Off-category item for {query_text!r}: {cand.title} ({cand.category_l2})"
            )
            title_low = cand.title.lower()
            assert not any(bad in title_low for bad in banned_tokens), (
                f"Banned off-category/kids item in Top-5 for {query_text!r}: {cand.title}"
            )

    resp_bag = engine.recommend(
        history_item_idxs=(),
        query_text="minimalist black leather crossbody bag",
        top_k=5,
    )
    assert len(resp_bag.recommendations) == 5
    for cand in resp_bag.recommendations:
        assert cand.category_l2 in {"Handbags & Wallets", "Handbags & Shoulder Bags"}, (
            f"Off-category item for crossbody query: {cand.title} ({cand.category_l2})"
        )
        assert "crossbody" in cand.category_l3.lower() or "crossbody" in cand.title.lower()
        title_low = cand.title.lower()
        assert not any(bad in title_low for bad in banned_tokens), (
            f"Banned item in Top-5 for crossbody query: {cand.title}"
        )

    # Also verify full auto-mode (SigLIP2 + lexical hybrid) in an isolated subprocess
    subprocess_code = (
        "from src.serving.pipeline import TwoStageEngine\n"
        "eng = TwoStageEngine.from_hf_hub(\n"
        "    'pedrohbenetton/siglip2-fashion-recsys-multilingual',\n"
        "    run_name='siglip2_ft_multimodal_hn_ptbr',\n"
        "    use_reranker=True,\n"
        "    encoder_mode='auto',\n"
        ")\n"
        "banned = ('backpack','sackpack','earring','sunglass','wallet',"
        "'money clip','clog','baby','toddler','unisex-child')\n"
        "for q in ('tênis minimalista branco casual', 'white shoes'):\n"
        "    r = eng.recommend(history_item_idxs=(), query_text=q, top_k=5)\n"
        "    assert len(r.recommendations) == 5\n"
        "    for c in r.recommendations:\n"
        "        assert c.category_l2 in {'Shoes', 'Boot Shop'}, c\n"
        "        assert not any(b in c.title.lower() for b in banned), c\n"
        "rb = eng.recommend(history_item_idxs=(), "
        "query_text='minimalist black leather crossbody bag', top_k=5)\n"
        "assert len(rb.recommendations) == 5\n"
        "for c in rb.recommendations:\n"
        "    assert c.category_l2 in {'Handbags & Wallets', 'Handbags & Shoulder Bags'}, c\n"
        "    assert not any(b in c.title.lower() for b in banned), c\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", subprocess_code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Auto-mode 24k check failed: {proc.stderr}"


def test_regression_white_color_does_not_match_off_token() -> None:
    """Regression test: 'Strike Off' must not receive the white color bonus from 'off'."""
    raw_img = _dummy_jpeg_bytes()
    df = pd.DataFrame(
        [
            {
                "item_idx": 0,
                "parent_asin": "B000WHT01",
                "title": "Taos Footwear Women's Star White/White Sneaker 9.5 M",
                "brand": "Taos",
                "category_l2": "Shoes",
                "category_l3": "Fashion Sneakers",
                "price": 79.95,
                "avg_rating_s1": 4.6,
                "rating_count_s1": 30,
                "first_seen_ts_s1": 1000,
                "image_url": "https://example.com/w.jpg",
                "image_bytes": raw_img,
                "is_cold_test": False,
                "is_long_tail": False,
            },
            {
                "item_idx": 1,
                "parent_asin": "B000OFF01",
                "title": "Skechers Men's After Burn Memory Fit - Strike Off Lace-Up Sneaker",
                "brand": "Skechers",
                "category_l2": "Shoes",
                "category_l3": "Fashion Sneakers",
                "price": 59.95,
                "avg_rating_s1": 4.7,
                "rating_count_s1": 50,
                "first_seen_ts_s1": 1000,
                "image_url": "https://example.com/o.jpg",
                "image_bytes": raw_img,
                "is_cold_test": False,
                "is_long_tail": False,
            },
        ]
    )
    index = CatalogQueryIndex(df)
    details = index.score_details("white shoes")
    assert details.alignment_scores[0] > details.alignment_scores[1]


def test_regression_baby_blue_dress_excludes_mens_dress_shirts_pants_fedoras() -> None:
    """Regression: 'baby blue dress' returns adult dresses, not Dress Shirts/Pants/Fedoras."""
    intent = parse_fashion_query("baby blue dress")
    assert intent.primary_slot == "dress"
    assert intent.allow_kids is False
    assert "blue" in intent.color_terms

    rules = export_static_intent_rules()
    assert "dress_false_pattern" in rules
    assert "dress_false_terms" in rules
    assert "dress_false_l3_labels" in rules

    raw_img = _dummy_jpeg_bytes()
    df = pd.DataFrame(
        [
            {
                "item_idx": 0,
                "parent_asin": "B000DRS01",
                "title": "Women's Baby Blue A-Line Midi Dress Casual Summer",
                "brand": "BohoChic",
                "category_l2": "Clothing",
                "category_l3": "Dresses",
                "price": 42.0,
                "avg_rating_s1": 4.6,
                "rating_count_s1": 15,
                "first_seen_ts_s1": 1000,
                "image_url": "https://example.com/d0.jpg",
                "image_bytes": raw_img,
                "is_cold_test": False,
                "is_long_tail": False,
            },
            {
                "item_idx": 1,
                "parent_asin": "B000FED01",
                "title": "Belfry Crushable Dress Fedora Men's Vintage Hat Blue",
                "brand": "Belfry",
                "category_l2": "Accessories",
                "category_l3": "Fedoras",
                "price": 55.0,
                "avg_rating_s1": 4.8,
                "rating_count_s1": 250,
                "first_seen_ts_s1": 1000,
                "image_url": "https://example.com/d1.jpg",
                "image_bytes": raw_img,
                "is_cold_test": False,
                "is_long_tail": False,
            },
            {
                "item_idx": 2,
                "parent_asin": "B000DSH01",
                "title": "Allsense Men's Regular Fit Short Sleeve Dress Shirts Baby Blue",
                "brand": "Allsense",
                "category_l2": "Clothing",
                "category_l3": "Dress Shirts",
                "price": 24.0,
                "avg_rating_s1": 4.5,
                "rating_count_s1": 300,
                "first_seen_ts_s1": 1000,
                "image_url": "https://example.com/d2.jpg",
                "image_bytes": raw_img,
                "is_cold_test": False,
                "is_long_tail": False,
            },
            {
                "item_idx": 3,
                "parent_asin": "B000DPT01",
                "title": "Calvin Klein Men's Slim Fit Dress Pant Blue",
                "brand": "Calvin Klein",
                "category_l2": "Clothing",
                "category_l3": "Dress",
                "price": 48.0,
                "avg_rating_s1": 4.7,
                "rating_count_s1": 280,
                "first_seen_ts_s1": 1000,
                "image_url": "https://example.com/d3.jpg",
                "image_bytes": raw_img,
                "is_cold_test": False,
                "is_long_tail": False,
            },
            {
                "item_idx": 4,
                "parent_asin": "B000BGD01",
                "title": "Little Girls Baby Blue Ruffle Party Dress Toddler",
                "brand": "KidsStyle",
                "category_l2": "Baby Girls",
                "category_l3": "Dresses",
                "price": 25.0,
                "avg_rating_s1": 4.8,
                "rating_count_s1": 150,
                "first_seen_ts_s1": 1000,
                "image_url": "https://example.com/d4.jpg",
                "image_bytes": raw_img,
                "is_cold_test": False,
                "is_long_tail": False,
            },
        ]
    )
    index = CatalogQueryIndex(df)
    details = index.score_details("baby blue dress")
    assert bool(details.slot_match_mask[0]) is True
    assert bool(details.excluded_mask[1]) is True
    assert bool(details.excluded_mask[2]) is True
    assert bool(details.excluded_mask[3]) is True
    assert bool(details.kids_mask[4]) is True
    assert bool(details.kids_mask[0]) is False
    top_idxs, _, _ = index.search("baby blue dress", top_k=1)
    assert int(top_idxs[0]) == 0

    # Also verify cached 24k TwoStageEngine when locally present
    from huggingface_hub import snapshot_download

    try:
        snap = Path(
            snapshot_download(
                repo_id="pedrohbenetton/siglip2-fashion-recsys-multilingual",
                local_files_only=True,
            )
        )
    except Exception:
        return
    if not (snap / "catalog.parquet").exists():
        return

    engine = TwoStageEngine.from_hf_hub(
        "pedrohbenetton/siglip2-fashion-recsys-multilingual",
        run_name="siglip2_ft_multimodal_hn_ptbr",
        use_reranker=True,
        encoder_mode="fallback",
    )
    resp = engine.recommend(history_item_idxs=(), query_text="baby blue dress", top_k=5)
    assert len(resp.recommendations) == 5
    banned_dress = ("fedora", "dress shirt", "dress pant", "toddler", "baby girls", "little girls")
    for cand in resp.recommendations:
        low = f"{cand.title} {cand.category_l3}".lower()
        assert not any(bad in low for bad in banned_dress), (
            f"Non-dress or kids item for 'baby blue dress': {cand.title} ({cand.category_l3})"
        )
        assert cand.category_l3 in {"Dresses", "Midi Dress", "Maxi Dress", "Wrap Dress"} or (
            "dress" in cand.title.lower()
        )
