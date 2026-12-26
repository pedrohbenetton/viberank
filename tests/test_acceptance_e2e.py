"""Black-box end-to-end acceptance tests covering ORIGINAL_REQUEST.md and SPEC.md §6.2."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from space.app import create_demo
from src.contracts import (
    RERANKER_FEATURE_NAMES,
    ArtifactPaths,
    RecommendationResponse,
)
from src.serving.outfit import (
    OUTFIT_SLOTS,
    OutfitResponse,
    build_outfit,
    classify_audience,
    classify_garment_slot,
)
from src.serving.pipeline import TwoStageEngine

MODEL_REPO_ID = "pedrohbenetton/siglip2-fashion-recsys-multilingual"
DEFAULT_RUN_NAME = "siglip2_ft_multimodal_hn_ptbr"

BANNED_SEARCH_TOKENS: tuple[str, ...] = (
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

NON_OUTFIT_POLLUTION_RE = re.compile(
    r"\b(?:underwear|briefs|panties|bra|bras|lingerie|sock|socks|hosiery|"
    r"nightgown|sleepshirt|pajama|shoe care|shoe polish|shoelace|shoelaces|"
    r"insole|insoles|costume|luggage|suitcase)\b"
)


def _cached_24k_paths() -> ArtifactPaths:
    from huggingface_hub import snapshot_download

    try:
        snap_dir = Path(
            snapshot_download(
                repo_id=MODEL_REPO_ID,
                repo_type="model",
                local_files_only=True,
            )
        )
    except Exception:
        pytest.skip("Full 24k HF model snapshot not cached locally")

    paths = ArtifactPaths(snap_dir)
    if not paths.catalog_path.exists() or not paths.item_fused_emb_path(DEFAULT_RUN_NAME).exists():
        pytest.skip("Cached 24k HF snapshot is incomplete")
    return paths


@pytest.fixture(scope="module")
def cached_24k_engine() -> TwoStageEngine:
    paths = _cached_24k_paths()
    return TwoStageEngine(
        paths=paths,
        run_name=DEFAULT_RUN_NAME,
        use_reranker=True,
        encoder_mode="fallback",
    )


@pytest.mark.parametrize(
    ("query_text", "allowed_l2", "required_any_tokens"),
    [
        (
            "tênis minimalista branco casual",
            {"Shoes", "Boot Shop"},
            ("sneaker", "tennis", "shoe", "trainer", "running", "walking"),
        ),
        (
            "white shoes",
            {"Shoes", "Boot Shop"},
            ("shoe", "sneaker", "boot", "loafer", "flat", "heel", "sandal", "trainer"),
        ),
        (
            "minimalist black leather crossbody bag",
            {"Handbags & Wallets", "Handbags & Shoulder Bags"},
            ("crossbody", "shoulder", "bag", "satchel", "purse"),
        ),
    ],
)
def test_acceptance_24k_engine_target_queries_and_schema(
    cached_24k_engine: TwoStageEngine,
    query_text: str,
    allowed_l2: set[str],
    required_any_tokens: tuple[str, ...],
) -> None:
    resp = cached_24k_engine.recommend(
        history_item_idxs=(),
        query_text=query_text,
        top_k=5,
        xray_top_k=12,
    )
    validated = RecommendationResponse.model_validate_json(resp.model_dump_json())
    assert len(validated.recommendations) == 5
    assert len(validated.user_2d_trajectory) == 1
    assert np.isfinite(validated.user_2d_trajectory[0].x)
    assert np.isfinite(validated.user_2d_trajectory[0].y)

    for cand in validated.recommendations:
        assert cand.category_l2 in allowed_l2, (
            f"Off-category item for {query_text!r}: {cand.title} ({cand.category_l2})"
        )
        haystack = f"{cand.title} {cand.category_l2} {cand.category_l3}".lower()
        assert any(tok in haystack for tok in required_any_tokens), (
            f"Item lacks target token for {query_text!r}: {cand.title} ({cand.category_l3})"
        )
        title_l3 = f"{cand.title} {cand.category_l3}".lower()
        assert not any(bad in title_l3 for bad in BANNED_SEARCH_TOKENS), (
            f"Banned item in Top-5 for {query_text!r}: {cand.title}"
        )
        for contrib in cand.top_contributions:
            assert contrib.feature_name in RERANKER_FEATURE_NAMES
            assert np.isfinite(contrib.shap_value)
            if contrib.value is not None:
                assert np.isfinite(contrib.value)


def test_acceptance_24k_engine_no_reranker_and_image_only_guards() -> None:
    paths = _cached_24k_paths()
    engine = TwoStageEngine(
        paths=paths,
        run_name=DEFAULT_RUN_NAME,
        use_reranker=False,
        encoder_mode="fallback",
    )
    assert engine.has_reranker is False

    resp_txt = engine.recommend(
        history_item_idxs=(),
        query_text="tênis minimalista branco casual",
        top_k=5,
        xray_top_k=10,
    )
    assert resp_txt.stage2_latency_ms == 0.0
    assert len(resp_txt.recommendations) == 5
    for cand in resp_txt.xray_candidates:
        assert cand.rank_delta == 0
        assert cand.stage1_rank == cand.stage2_rank
        assert cand.top_contributions == []
        assert cand.category_l2 in {"Shoes", "Boot Shop"}

    # Image-only query must bypass text-intent filtering and route via visual retrieval
    sample_img = engine.get_item_pil_image(0)
    resp_img = engine.recommend(
        history_item_idxs=(),
        query_text=None,
        reference_image=sample_img,
        top_k=5,
    )
    assert len(resp_img.recommendations) == 5
    assert len(resp_img.user_2d_trajectory) == 1
    assert resp_img.user_2d_trajectory[0].label == "Visual query"


def _find_seed_idx(
    engine: TwoStageEngine,
    slot: str,
    title_terms: tuple[str, ...],
    audience: str | None = None,
) -> int:
    for idx, row in enumerate(engine.catalog_df.itertuples(index=False)):
        if classify_garment_slot(row) != slot:
            continue
        aud = classify_audience(row)
        if audience is not None and aud != audience:
            continue
        if aud == "kids":
            continue
        low = f"{row.title} {row.category_l3}".lower()
        if all(term in low for term in title_terms):
            return idx
    raise AssertionError(f"Seed not found for slot={slot}, terms={title_terms}, aud={audience}")


def _assert_outfit_invariants(
    resp: OutfitResponse,
    expected_disallowed_audiences: set[str],
) -> None:
    assert len(resp.anchor_items) >= 1
    assert len(resp.complete_look) >= 3

    look_slots = [p.slot for p in resp.complete_look]
    assert "excluded" not in look_slots
    assert len(look_slots) == len(set(look_slots)), f"Duplicate slots in look: {look_slots}"
    assert not ("one_piece" in look_slots and ("top" in look_slots or "bottom" in look_slots)), (
        f"one_piece vs top+bottom exclusivity violated: {look_slots}"
    )

    anchor_idxs = {a.item_idx for a in resp.anchor_items}
    for piece in resp.complete_look:
        assert piece.slot in OUTFIT_SLOTS
        assert piece.audience not in expected_disallowed_audiences, (
            f"Incompatible audience {piece.audience!r} in look: {piece.title}"
        )
        assert not NON_OUTFIT_POLLUTION_RE.search(piece.title.lower()), (
            f"Non-outfit pollution in look: {piece.title}"
        )
        if not piece.is_anchor:
            assert piece.item_idx not in anchor_idxs
            assert len(piece.drivers) >= 1


def test_acceptance_24k_outfit_builder_e2e(cached_24k_engine: TwoStageEngine) -> None:
    sneaker_idx = _find_seed_idx(cached_24k_engine, "footwear", ("sneaker", "white"))
    bag_idx = _find_seed_idx(cached_24k_engine, "bag", ("crossbody", "leather"))
    bag_aud = classify_audience(cached_24k_engine.catalog_df.iloc[bag_idx])
    bag_disallowed = {"kids", "men"} if bag_aud == "women" else {"kids"}
    skirt_idx = _find_seed_idx(cached_24k_engine, "bottom", ("skirt",), audience="women")

    cases: list[tuple[tuple[int, ...], str | None, set[str]]] = [
        ((sneaker_idx,), None, {"kids"}),
        ((bag_idx,), None, bag_disallowed),
        ((skirt_idx,), None, {"kids", "men"}),
        ((), "tênis minimalista branco casual", {"kids"}),
        ((), "boho summer dress", {"kids", "men"}),
    ]

    for seeds, q_text, disallowed_auds in cases:
        resp = build_outfit(
            catalog_df=cached_24k_engine.catalog_df,
            item_img_emb=cached_24k_engine.item_img_emb,
            item_fused_emb=cached_24k_engine.item_fused_emb,
            seed_item_idxs=seeds,
            query_text=q_text,
            top_per_slot=4,
            item_txt_emb=cached_24k_engine.item_txt_emb,
            bayes_prior_m=float(cached_24k_engine.feature_extractor.bayes_prior_m),
        )
        validated = OutfitResponse.model_validate_json(resp.model_dump_json())
        _assert_outfit_invariants(validated, expected_disallowed_audiences=disallowed_auds)

        if seeds:
            anchor_slots = {a.slot for a in validated.anchor_items}
            non_anchor_slots = {p.slot for p in validated.complete_look if not p.is_anchor}
            assert anchor_slots.isdisjoint(non_anchor_slots), (
                f"Anchor slot duplicated: {anchor_slots} vs {non_anchor_slots}"
            )


def test_acceptance_gradio_demo_callbacks_smoke() -> None:
    engine = TwoStageEngine.from_config(
        "configs/tiny.yaml",
        run_name="tiny_stub",
        use_reranker=False,
    )
    demo = create_demo(engine=engine, top_k=6)

    recsys_cb = demo._recsys_callbacks  # type: ignore[attr-defined]
    gal, g_idxs, hist, fig, xray_html, sess_html = recsys_cb["on_search"](
        "tênis minimalista branco casual", None, []
    )
    assert len(gal) == 6
    assert len(g_idxs) == 6
    assert isinstance(gal[0][0], Image.Image)
    assert "Pipeline X-Ray" in xray_html
    assert "tênis minimalista branco casual" in sess_html

    fake_evt = SimpleNamespace(index=0)
    gal2, g_idxs2, hist2, fig2, _, _ = recsys_cb["on_gallery_select"](
        fake_evt, g_idxs, hist, "", None
    )
    assert hist2 == [g_idxs[0]]
    assert len(gal2) == 6
    assert len(fig2.data) >= 3

    q_clr, img_clr, gal3, _, hist3, _, _, _ = recsys_cb["on_clear_session"]()
    assert q_clr == ""
    assert img_clr is None
    assert hist3 == []
    assert len(gal3) == 6

    outfit_cb = demo._outfit_callbacks  # type: ignore[attr-defined]
    o_gal, o_anchor, o_brk = outfit_cb["on_build_outfit"](g_idxs2[0], "minimalist casual")
    assert len(o_gal) >= 2
    assert "Montar Look" in o_anchor
    assert "Slot-by-Slot Compatible Pieces" in o_brk

    top1_seed, top1_gal, _, _ = outfit_cb["on_style_top1"](g_idxs, "")
    assert top1_seed == g_idxs[0]
    assert len(top1_gal) >= 2

    last_seed, last_gal, _, _ = outfit_cb["on_style_last_click"](hist2, g_idxs, "")
    assert last_seed == hist2[-1]
    assert len(last_gal) >= 2


def test_acceptance_static_space_24k_and_node_e2e(tmp_path: Path) -> None:
    _cached_24k_paths()
    node_bin = shutil.which("node")
    if not node_bin:
        pytest.skip("node binary not available")

    from scripts.build_static_space import build_static_space

    out_dir = tmp_path / "static_24k_e2e"
    summary = build_static_space(
        repo_root=Path(".").resolve(),
        output_dir=out_dir,
        source="local",
        max_items=720,
        max_umap_bg=1200,
    )
    assert summary["num_items"] <= 720
    assert summary["total_kb"] < 10240.0

    readme = (out_dir / "README.md").read_text(encoding="utf-8")
    assert "sdk: static" in readme
    assert "app_file: index.html" in readme
    assert "gradio" not in readme.lower().split("full python")[0]

    js_text = (out_dir / "app.js").read_text(encoding="utf-8")
    assert '<div class="product-card" role="button"' in js_text
    assert '<button class="btn-look"' in js_text
    assert '<button class="product-card"' not in js_text
    assert "zero-match-card" in js_text

    harness = out_dir / "_e2e_verify.cjs"
    harness.write_text(
        """
const fs = require("fs");
const path = require("path");
const app = require("./app.js");
const demo = JSON.parse(fs.readFileSync(path.join(__dirname, "data", "demo_data.json"), "utf-8"));
app.setDemoData(demo);

const rShoes = app.runLiveClientTwoStage("white shoes", []);
const rTenis = app.runLiveClientTwoStage("tênis minimalista branco casual", []);
const rBag = app.runLiveClientTwoStage("minimalist black leather crossbody bag", []);
const rZero = app.runLiveClientTwoStage("zxq9988nonexistentfashionterm", []);

const sneakerSeed = demo.items.find((it) => it.slot === "footwear" && it.aud !== "kids");
const bagSeed = demo.items.find((it) => it.slot === "bag" && it.aud === "women");
const skirtSeed = demo.items.find((it) => it.slot === "bottom" && it.aud === "women");

const lookSneaker = app.buildLookClientSide({ seedItemIdxs: [sneakerSeed.item_idx] });
const lookBag = app.buildLookClientSide({ seedItemIdxs: [bagSeed.item_idx] });
const lookSkirt = app.buildLookClientSide({ seedItemIdxs: [skirtSeed.item_idx] });
const lookQuery = app.buildLookClientSide({ queryText: "boho summer dress" });

console.log(JSON.stringify({
  shoes: rShoes.recommendations.slice(0, 5),
  tenis: rTenis.recommendations.slice(0, 5),
  bag: rBag.recommendations.slice(0, 5),
  zero: { flag: Boolean(rZero.zero_match), len: rZero.recommendations.length },
  looks: {
    sneaker: lookSneaker,
    bag: lookBag,
    skirt: lookSkirt,
    query: lookQuery,
  },
}));
""",
        encoding="utf-8",
    )
    try:
        proc = subprocess.run(
            [node_bin, str(harness)],
            capture_output=True,
            text=True,
            check=True,
        )
        res = json.loads(proc.stdout)
    finally:
        if harness.exists():
            harness.unlink()

    for key, allowed_l2 in (
        ("shoes", {"Shoes", "Boot Shop"}),
        ("tenis", {"Shoes", "Boot Shop"}),
        ("bag", {"Handbags & Wallets", "Handbags & Shoulder Bags"}),
    ):
        top5 = res[key]
        assert len(top5) == 5, f"Expected 5 items for {key}, got {len(top5)}"
        for item in top5:
            assert item["category_l2"] in allowed_l2, f"Off-category {key}: {item}"
            title_l3 = f"{item['title']} {item['category_l3']}".lower()
            assert not any(bad in title_l3 for bad in BANNED_SEARCH_TOKENS), f"Banned {key}: {item}"

    assert res["zero"]["flag"] is True
    assert res["zero"]["len"] == 0

    for name, disallowed_auds in (
        ("sneaker", {"kids"}),
        ("bag", {"kids", "men"}),
        ("skirt", {"kids", "men"}),
        ("query", {"kids", "men"}),
    ):
        look = res["looks"][name]
        pieces = look["complete_look"]
        assert len(pieces) >= 3, f"Too few pieces in client look {name}"
        slots = [p["slot"] for p in pieces]
        assert "excluded" not in slots
        assert len(slots) == len(set(slots))
        assert not ("one_piece" in slots and ("top" in slots or "bottom" in slots))
        for p in pieces:
            assert p["audience"] not in disallowed_auds
            assert not NON_OUTFIT_POLLUTION_RE.search(p["title"].lower())
