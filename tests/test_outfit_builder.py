"""Unit and integration tests for the Montar Look outfit builder & Gradio tab."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from space.app import create_demo
from src.contracts import l2_normalize, load_config
from src.data.ptbr_generator import CATEGORY_L3_MAP
from src.serving.outfit import (
    OUTFIT_SLOTS,
    are_audiences_compatible,
    build_outfit,
    classify_audience,
    classify_garment_slot,
    export_static_outfit_tags,
    extract_style_profile,
)
from src.serving.pipeline import TwoStageEngine


def _make_synthetic_catalog() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Create a deterministic mini catalog covering valid slots, audiences, and exclusions."""
    rows = [
        # 0: Women's bohemian skirt (seed)
        (
            "B0TEST000",
            "ASHER FASHION Women's Bohemian Linen Maxi Skirt Beige",
            "Asher",
            "Clothing",
            "Skirts",
            42.0,
            4.5,
            40,
        ),
        # 1: Men's hoodie (must NEVER match women's skirt)
        (
            "B0TEST001",
            "Hanes Men's Full-Zip Casual Hoodie Black",
            "Hanes",
            "Clothing",
            "Fashion Hoodies & Sweatshirts",
            22.0,
            4.6,
            500,
        ),
        # 2: Men's tee (must NEVER match women's skirt)
        (
            "B0TEST002",
            "Jerzees Men's Cotton T-Shirt White",
            "Jerzees",
            "Clothing",
            "T-Shirts",
            12.0,
            4.5,
            450,
        ),
        # 3: Women's boho linen blouse (should match women's skirt)
        (
            "B0TEST003",
            "Sakkas Women's Boho Linen Sleeveless Blouse White",
            "Sakkas",
            "Clothing",
            "Blouses & Button-Down Shirts",
            38.0,
            4.6,
            35,
        ),
        # 4: Women's cardigan
        (
            "B0TEST004",
            "EIMIN Women's Classic Knit Cardigan Cream",
            "EIMIN",
            "Clothing",
            "Cardigans",
            34.0,
            4.4,
            25,
        ),
        # 5: Women's sandals / flats
        (
            "B0TEST005",
            "Solstice Women's Leather Ankle Booties Camel",
            "Solstice",
            "Shoes",
            "Ankle & Bootie",
            68.0,
            4.5,
            30,
        ),
        # 6: Women's crossbody bag
        (
            "B0TEST006",
            "Kipling Women's Solid Crossbody Bag Beige",
            "Kipling",
            "Handbags & Wallets",
            "Crossbody Bags",
            55.0,
            4.7,
            60,
        ),
        # 7: Women's scarf accessory
        (
            "B0TEST007",
            "Iristide Women's Linen Boho Scarf Beige",
            "Iristide",
            "Accessories",
            "Fashion Scarves",
            24.0,
            4.5,
            20,
        ),
        # 8: Women's boho dress (one_piece)
        (
            "B0TEST008",
            "TEMOFON Women's Floral Boho Summer Maxi Dress Beige",
            "TEMOFON",
            "Clothing",
            "Dresses",
            45.0,
            4.6,
            55,
        ),
        # 9: Unisex white minimalist sneakers
        (
            "B0TEST009",
            "UrbanLoom Unisex Minimalist White Leather Casual Sneakers",
            "UrbanLoom",
            "Shoes",
            "Casual Sneakers",
            65.0,
            4.7,
            45,
        ),
        # 10: Kids boots (must NEVER match adult women/men/unisex)
        (
            "B0TEST010",
            "DREAM PAIRS Girls Buckle Knee High Boots Black",
            "DreamPairs",
            "Shoes",
            "Boots",
            35.0,
            4.6,
            80,
        ),
        # 11..17: Excluded non-outfit items
        (
            "B0TEST011",
            "POKARLA Women's Cotton Underwear Briefs 5-Pack",
            "POKARLA",
            "Clothing",
            "Briefs",
            18.0,
            4.8,
            300,
        ),
        (
            "B0TEST012",
            "Merino Wool Athletic Crew Socks 6-Pack",
            "Merino",
            "Clothing",
            "Athletic Socks",
            19.0,
            4.7,
            250,
        ),
        (
            "B0TEST013",
            "Satin Women's Nightgown Sleepwear Sleepshirt",
            "LuxeSleep",
            "Clothing",
            "Nightgowns & Sleepshirts",
            26.0,
            4.6,
            120,
        ),
        (
            "B0TEST014",
            "Kiwi Black Shoe Polish & Care Kit",
            "Kiwi",
            "Shoe Care & Accessories",
            "Shoe Polishes",
            12.0,
            4.7,
            200,
        ),
        (
            "B0TEST015",
            "Spooky Halloween Vampire Costume Adult",
            "Rubies",
            "Costumes & Accessories",
            "Scary Halloween Costumes",
            39.0,
            4.2,
            90,
        ),
        (
            "B0TEST016",
            "Samsonite Hardside Carry-On Luggage Suitcase",
            "Samsonite",
            "Luggage & Travel Gear",
            "Suitcases",
            140.0,
            4.7,
            150,
        ),
        (
            "B0TEST017",
            "Totes Compact Travel Umbrella Black",
            "Totes",
            "Umbrellas",
            "Stick Umbrellas",
            22.0,
            4.5,
            110,
        ),
    ]
    df = pd.DataFrame(
        rows,
        columns=[
            "parent_asin",
            "title",
            "brand",
            "category_l2",
            "category_l3",
            "price",
            "avg_rating_s1",
            "rating_count_s1",
        ],
    )
    df.insert(0, "item_idx", np.arange(len(df), dtype=np.int32))
    df["first_seen_ts_s1"] = 1641000000.0
    df["image_url"] = "https://example.invalid/test.jpg"
    df["image_bytes"] = b"stub"
    df["is_cold_test"] = False
    df["is_long_tail"] = False

    rng = np.random.default_rng(7)
    dim = 32
    img_emb = l2_normalize(rng.normal(0.0, 1.0, size=(len(df), dim)).astype(np.float32))
    fused_emb = l2_normalize(rng.normal(0.0, 1.0, size=(len(df), dim)).astype(np.float32))
    # Give men's hoodie & socks high raw cosine similarity to women's skirt to prove filtering works
    fused_emb[1] = fused_emb[0]
    fused_emb[11] = fused_emb[0]
    fused_emb[12] = fused_emb[0]
    fused_emb[10] = fused_emb[0]
    return df, img_emb, fused_emb


def test_slot_classification_tiny_and_exclusions() -> None:
    # 1. Tiny CATEGORY_L3_MAP items & Activewear must be non-excluded
    for cat_l3 in CATEGORY_L3_MAP:
        cat_l2 = "Activewear" if cat_l3 in {"Running Leggings", "Training Shorts"} else "Clothing"
        slot = classify_garment_slot(
            {"title": f"Test {cat_l3}", "category_l2": cat_l2, "category_l3": cat_l3}
        )
        assert slot in OUTFIT_SLOTS, (
            f"Expected non-excluded slot for tiny item {cat_l3}, got {slot}"
        )

    assert (
        classify_garment_slot(
            {
                "title": "FormaFit Minimalist Black Running Leggings",
                "category_l2": "Activewear",
                "category_l3": "Running Leggings",
            }
        )
        == "bottom"
    )
    assert (
        classify_garment_slot(
            {
                "title": "Kinetix Athleisure Navy Training Shorts",
                "category_l2": "Activewear",
                "category_l3": "Training Shorts",
            }
        )
        == "bottom"
    )

    # 2. Tiny catalog has 0 excluded items
    cfg = load_config("configs/tiny.yaml")
    tiny_cat = pd.read_parquet(cfg.paths.catalog_path)
    tags = export_static_outfit_tags(tiny_cat)
    assert len(tags["item_tags"]) == len(tiny_cat)
    assert all(t["slot"] != "excluded" for t in tags["item_tags"])
    assert set(OUTFIT_SLOTS).issubset({t["slot"] for t in tags["item_tags"]})

    # 3. Real exclusions
    df, _, _ = _make_synthetic_catalog()
    slots = [classify_garment_slot(r) for r in df.itertuples(index=False)]
    assert slots[0] == "bottom"  # Women's skirt
    assert slots[3] == "top"  # Blouse
    assert slots[4] == "outerwear"  # Cardigan
    assert slots[5] == "footwear"  # Booties
    assert slots[6] == "bag"  # Crossbody bag
    assert slots[7] == "accessory"  # Scarf
    assert slots[8] == "one_piece"  # Dress
    assert slots[9] == "footwear"  # Sneakers
    for idx in range(11, 18):
        assert slots[idx] == "excluded", (
            f"Expected item {idx} ({df.iloc[idx]['title']}) to be excluded"
        )


def test_audience_compatibility_and_women_skirt_safety() -> None:
    assert are_audiences_compatible("women", "women") is True
    assert are_audiences_compatible("women", "unisex") is True
    assert are_audiences_compatible("women", "men") is False
    assert are_audiences_compatible("women", "kids") is False
    assert are_audiences_compatible("men", "men") is True
    assert are_audiences_compatible("men", "unisex") is True
    assert are_audiences_compatible("men", "women") is False
    assert are_audiences_compatible("unisex", "kids") is False
    assert are_audiences_compatible("kids", "kids") is True
    assert are_audiences_compatible("kids", "women") is False

    df, img_emb, fused_emb = _make_synthetic_catalog()
    assert classify_audience(df.iloc[0]) == "women"
    assert classify_audience(df.iloc[1]) == "men"
    assert classify_audience(df.iloc[10]) == "kids"

    # Even with identical embeddings to men's hoodie, underwear, socks, and kids boots,
    # women's bohemian skirt must NEVER receive men's, kids', or excluded items!
    resp = build_outfit(df, img_emb, fused_emb, seed_item_idxs=[0], top_per_slot=4)
    assert resp.effective_audience == "women"
    assert "one_piece" in resp.excluded_slots

    all_recs = [c for cands in resp.slots.values() for c in cands] + resp.complete_look
    for cand in all_recs:
        assert cand.slot != "excluded"
        assert cand.audience in {"women", "unisex"}
        assert cand.item_idx not in {1, 2, 10, 11, 12, 13, 14, 15, 16, 17}
        assert cand.slot != "one_piece"


def test_one_piece_vs_top_bottom_mutual_exclusivity() -> None:
    df, img_emb, fused_emb = _make_synthetic_catalog()

    # 1. Seeded with one_piece (dress, idx=8) -> top & bottom excluded
    resp_dress = build_outfit(df, img_emb, fused_emb, seed_item_idxs=[8])
    assert "top" not in resp_dress.slots
    assert "bottom" not in resp_dress.slots
    assert "top" in resp_dress.excluded_slots
    assert "bottom" in resp_dress.excluded_slots
    look_slots_dress = {c.slot for c in resp_dress.complete_look}
    assert "one_piece" in look_slots_dress
    assert not (look_slots_dress & {"top", "bottom"})

    # 2. Seeded with top (blouse, idx=3) -> one_piece excluded
    resp_top = build_outfit(df, img_emb, fused_emb, seed_item_idxs=[3])
    assert "one_piece" not in resp_top.slots
    assert "one_piece" in resp_top.excluded_slots
    look_slots_top = {c.slot for c in resp_top.complete_look}
    assert "one_piece" not in look_slots_top

    # 3. Seeded with footwear (idx=9) -> complete_look has EITHER (top/bottom) OR one_piece
    resp_shoe = build_outfit(df, img_emb, fused_emb, seed_item_idxs=[9])
    look_slots_shoe = {c.slot for c in resp_shoe.complete_look}
    has_one_piece = "one_piece" in look_slots_shoe
    has_separates = bool(look_slots_shoe & {"top", "bottom"})
    assert has_one_piece ^ has_separates


def test_query_only_outfit_building() -> None:
    df, img_emb, fused_emb = _make_synthetic_catalog()

    resp_sneaker = build_outfit(
        df,
        img_emb,
        fused_emb,
        seed_item_idxs=(),
        query_text="tênis minimalista branco casual",
    )
    assert len(resp_sneaker.anchor_items) == 1
    assert resp_sneaker.anchor_items[0].slot == "footwear"
    assert resp_sneaker.anchor_items[0].item_idx == 9
    assert all(c.slot != "excluded" for c in resp_sneaker.complete_look)
    assert len({c.item_idx for c in resp_sneaker.complete_look}) == len(resp_sneaker.complete_look)

    resp_boho = build_outfit(
        df,
        img_emb,
        fused_emb,
        seed_item_idxs=(),
        query_text="boho summer dress",
    )
    assert len(resp_boho.anchor_items) == 1
    assert resp_boho.anchor_items[0].slot == "one_piece"
    assert resp_boho.anchor_items[0].item_idx == 8
    assert "top" not in resp_boho.slots and "bottom" not in resp_boho.slots

    prof = extract_style_profile(df.iloc[8])
    assert "boho" in prof.vibes
    assert "beige" in prof.colors


def test_gradio_space_montar_look_callbacks_and_preserve_recsys() -> None:
    engine = TwoStageEngine.from_config(
        "configs/tiny.yaml",
        run_name="tiny_stub",
        use_reranker=False,
    )
    demo = create_demo(engine=engine, top_k=6)

    # Existing _recsys_callbacks preserved intact
    assert set(demo._recsys_callbacks.keys()) == {  # type: ignore[attr-defined]
        "on_search",
        "on_gallery_select",
        "on_clear_session",
    }
    gal, g_idxs, hist, fig, xray_html, sess_html = demo._recsys_callbacks["on_search"](  # type: ignore[attr-defined]
        "tênis minimalista branco casual", None, []
    )
    assert len(gal) == 6

    outfit_cbs = demo._outfit_callbacks  # type: ignore[attr-defined]
    o_gal, o_anch, o_brk = outfit_cbs["on_build_outfit"](None, "tênis minimalista branco casual")
    assert len(o_gal) >= 4
    assert isinstance(o_gal[0][0], Image.Image)
    assert "Footwear" in o_anch
    assert "Slot-by-Slot Compatible Pieces" in o_brk

    top1_idx, t_gal, t_anch, t_brk = outfit_cbs["on_style_top1"](g_idxs, "")
    assert top1_idx == g_idxs[0]
    assert len(t_gal) >= 4

    last_idx, l_gal, l_anch, l_brk = outfit_cbs["on_style_last_click"]([g_idxs[1]], g_idxs, "")
    assert last_idx == g_idxs[1]
    assert len(l_gal) >= 4


def test_cached_24k_outfit_builder_coherence() -> None:
    """Verify real 24,767-item outfit building if HF snapshot is cached locally."""
    from huggingface_hub import snapshot_download

    try:
        snap_dir = snapshot_download(
            "pedrohbenetton/siglip2-fashion-recsys-multilingual",
            local_files_only=True,
        )
    except Exception as exc:
        pytest.skip(f"Cached 24k HF snapshot unavailable: {exc}")

    cat_df = pd.read_parquet(f"{snap_dir}/catalog.parquet")
    img_emb = np.load(f"{snap_dir}/embeddings/siglip2_ft_multimodal_hn_ptbr/item_img.npy")
    fused_emb = np.load(f"{snap_dir}/embeddings/siglip2_ft_multimodal_hn_ptbr/item_fused.npy")
    txt_emb = np.load(f"{snap_dir}/embeddings/siglip2_ft_multimodal_hn_ptbr/item_txt.npy")

    # Find real sneaker, crossbody bag, and bohemian skirt seeds dynamically
    sneaker_idx = int(
        cat_df.index[
            cat_df["title"].str.contains(
                "adidas Originals Men's Superstar Sneaker", case=False, na=False
            )
        ][0]
    )
    bag_idx = int(
        cat_df.index[
            cat_df["title"].str.contains(
                "Kipling Women's Alvar Solid Crossbody Bag", case=False, na=False
            )
        ][0]
    )
    skirt_idx = int(
        cat_df.index[
            cat_df["title"].str.contains("ASHER FASHION Women's Bohemian", case=False, na=False)
        ][0]
    )

    for label, seed_idx in (
        ("sneaker", sneaker_idx),
        ("crossbody_bag", bag_idx),
        ("bohemian_skirt", skirt_idx),
    ):
        resp = build_outfit(
            cat_df,
            img_emb,
            fused_emb,
            seed_item_idxs=[seed_idx],
            item_txt_emb=txt_emb,
            top_per_slot=4,
        )
        look_idxs = [c.item_idx for c in resp.complete_look]
        assert len(look_idxs) == len(set(look_idxs)), f"Duplicate items in {label} look"
        assert len(look_idxs) >= 4
        look_slots = [c.slot for c in resp.complete_look]
        assert "excluded" not in look_slots
        # one_piece vs top+bottom exclusivity
        assert not ("one_piece" in look_slots and ("top" in look_slots or "bottom" in look_slots))
        # Seed slot should appear at most once (only the anchor itself)
        seed_slot = resp.anchor_items[0].slot
        assert seed_slot not in resp.slots
        # Strict audience compatibility
        for cand in resp.complete_look:
            assert are_audiences_compatible(resp.effective_audience, cand.audience)
            assert cand.audience != "kids"

    # Women's bohemian skirt must never get men's hoodies or tees in any slot
    skirt_resp = build_outfit(
        cat_df,
        img_emb,
        fused_emb,
        seed_item_idxs=[skirt_idx],
        item_txt_emb=txt_emb,
        top_per_slot=4,
    )
    for slot_cands in skirt_resp.slots.values():
        for cand in slot_cands:
            assert cand.audience in {"women", "unisex"}
            title_l = cand.title.lower()
            assert re.search(r"\bmen's\b", title_l) is None
            if re.search(r"\bmen\b", title_l):
                assert re.search(r"\bwomen\b|\bunisex\b", title_l) is not None

    # Query-only PT-BR and EN look building
    q_pt = build_outfit(
        cat_df,
        img_emb,
        fused_emb,
        seed_item_idxs=(),
        query_text="tênis minimalista branco casual",
        item_txt_emb=txt_emb,
    )
    assert q_pt.anchor_items[0].slot == "footwear"
    assert len(q_pt.complete_look) >= 4

    q_en = build_outfit(
        cat_df,
        img_emb,
        fused_emb,
        seed_item_idxs=(),
        query_text="boho summer dress",
        item_txt_emb=txt_emb,
    )
    assert q_en.anchor_items[0].slot == "one_piece"
    assert "top" not in q_en.slots and "bottom" not in q_en.slots


def test_regression_slot_audience_and_gadget_exclusions() -> None:
    """Regression tests for Gate 2 empirical failures in slot, audience, and gadget filtering."""
    dress_pant = {
        "title": (
            "Haggar mens Mynx Gabardine Hidden Expandable Waistband "
            "Classic Fit Front Pleated Dress Pant"
        ),
        "category_l2": "Clothing",
        "category_l3": "Dress",
    }
    flat_front_pant = {
        "title": "Haggar Men's Cool 18 Flat Front Pant Reg. and Big & Tall Sizes",
        "category_l2": "Clothing",
        "category_l3": "Dress",
    }
    leg_warmer = {
        "title": "VIGVOG Women Boho Knitted Boot Gaiters Long Leg Warmer",
        "category_l2": "Clothing",
        "category_l3": "Leg Warmers",
    }
    purse_light = {
        "title": (
            "Handbag/Purse Light with Automatic Sensor The Perfect Bag Light "
            "Motion-Activated Purse Light by Wasserstein (1 Pack, White)"
        ),
        "category_l2": "Handbags & Wallets",
        "category_l3": "Shoulder Bags",
    }
    casual_dress = {
        "title": "Sakkas Cotton Crepe Smocked Peasant Gypsy Boho Renaissance Mid Length Dress",
        "category_l2": "Clothing",
        "category_l3": "Casual",
    }

    assert classify_garment_slot(dress_pant) == "bottom"
    assert classify_garment_slot(flat_front_pant) == "bottom"
    assert classify_garment_slot(leg_warmer) != "footwear"
    assert classify_garment_slot(purse_light) == "excluded"
    assert classify_audience(casual_dress) == "women"

    # Regression: phone cases, plural wallets, disposable rain ponchos -> excluded;
    # sneakers mentioning arch support -> footwear.
    otterbox_case = {
        "title": (
            "OtterBox DEFENDER Cell Phone Case for Samsung Galaxy Note5 - "
            "Retail Packaging - INDIGO HARBOR (ROYAL BLUE/ADMIRAL BLUE)"
        ),
        "category_l2": "Clothing",
        "category_l3": "T-Shirts",
    }
    wallets_plural = {
        "title": (
            "TOPKULL Wallets for Women Bifold Small Rfid Soft Leather Ladies Wallets "
            "Trifold Womens Wallets Billfolds Mini Wristlet Clutch Cute Zipper Coin Purse"
        ),
        "category_l2": "Handbags & Wallets",
        "category_l3": "Wristlets",
    }
    eva_raincoat = {
        "title": (
            "HLKZONE Raincoat, [2 Pack] Portable EVA Rain Coats Reusable Rain Poncho "
            "with Hood and Elastic Cuff Sleeves"
        ),
        "category_l2": "Clothing",
        "category_l3": "Raincoats",
    }
    avia_sneaker = {
        "title": (
            "Avia Verge Womens Sneakers - Tennis, Court, Cross Training, or Pickleball "
            "Shoes for Women, Classic Black or Walking White Sneakers with Arch Support"
        ),
        "category_l2": "Shoes",
        "category_l3": "Fitness & Cross-Training",
    }
    assert classify_garment_slot(otterbox_case) == "excluded"
    assert classify_garment_slot(wallets_plural) == "excluded"
    assert classify_garment_slot(eva_raincoat) == "excluded"
    assert classify_garment_slot(avia_sneaker) == "footwear"

    # Regression: Sets/Tuxedos/Tracksuits misclassifications
    tricorn_hat = {
        "title": "Kangaroo Deluxe Colonial Tricorn Hat Black",
        "category_l2": "Clothing",
        "category_l3": "Sets",
    }
    bjj_gi = {
        "title": "Sanabul Essential Brazilian Jiu Jitsu BJJ Gi",
        "category_l2": "Sport Specific Clothing",
        "category_l3": "Sets",
    }
    cycling_outfit = {
        "title": (
            "sponeed Cycling Clothes for Men Long Sleeve Mountain Bike Road Bicycle "
            "Shirt Jeresys Pants Padded Bike Jakcet Outfit"
        ),
        "category_l2": "Sport Specific Clothing",
        "category_l3": "Sets",
    }
    bathing_suit = {
        "title": (
            "RUUHEE Women Criss Cross High Waisted String Floral Printed 2 Piece Bathing Suits"
        ),
        "category_l2": "Clothing",
        "category_l3": "Sets",
    }
    lingerie_set = {
        "title": "Seven Til Midnight Women's Enchanting Two-Piece Cami Set",
        "category_l2": "Clothing",
        "category_l3": "Sets",
    }
    thermal_union = {
        "title": "#followme Women's Thermal Henley Onesie Union Suit",
        "category_l2": "Clothing",
        "category_l3": "Sets",
    }
    tux_blazer = {
        "title": "COOFANDY Mens Floral Tuxedo Blazer Jacket",
        "category_l2": "Clothing",
        "category_l3": "Tuxedos",
    }
    track_hoodie = {
        "title": "Fruit of the Loom Men's Lightweight Cotton Full-Zip Hoodie",
        "category_l2": "Clothing",
        "category_l3": "Active Tracksuits",
    }
    assert classify_garment_slot(tricorn_hat) == "excluded"
    assert classify_garment_slot(bjj_gi) == "excluded"
    assert classify_garment_slot(cycling_outfit) == "excluded"
    assert classify_garment_slot(bathing_suit) == "excluded"
    assert classify_garment_slot(lingerie_set) == "excluded"
    assert classify_garment_slot(thermal_union) == "excluded"
    assert classify_garment_slot(tux_blazer) == "outerwear"
    assert classify_garment_slot(track_hoodie) == "top"


def test_cached_24k_unisex_gender_coherence_and_seasonal_footwear() -> None:
    """Verify 24k non-outfit exclusions, unisex no-men+women mixing, and summer dress footwear."""
    from huggingface_hub import snapshot_download

    try:
        snap_dir = snapshot_download(
            "pedrohbenetton/siglip2-fashion-recsys-multilingual",
            local_files_only=True,
        )
    except Exception as exc:
        pytest.skip(f"Cached 24k HF snapshot unavailable: {exc}")

    cat_df = pd.read_parquet(f"{snap_dir}/catalog.parquet")
    img_emb = np.load(f"{snap_dir}/embeddings/siglip2_ft_multimodal_hn_ptbr/item_img.npy")
    fused_emb = np.load(f"{snap_dir}/embeddings/siglip2_ft_multimodal_hn_ptbr/item_fused.npy")
    txt_emb = np.load(f"{snap_dir}/embeddings/siglip2_ft_multimodal_hn_ptbr/item_txt.npy")

    assert classify_garment_slot(cat_df.iloc[3339]) == "excluded"
    assert classify_garment_slot(cat_df.iloc[21868]) == "excluded"
    assert classify_garment_slot(cat_df.iloc[15529]) == "excluded"
    assert classify_garment_slot(cat_df.iloc[21963]) == "footwear"

    # Unisex seed 5217 must NEVER mix men and women across complete_look or slots
    resp_5217 = build_outfit(
        cat_df,
        img_emb,
        fused_emb,
        seed_item_idxs=[5217],
        item_txt_emb=txt_emb,
        top_per_slot=4,
    )
    all_5217 = list(resp_5217.complete_look) + [
        c for cands in resp_5217.slots.values() for c in cands
    ]
    auds_5217 = {c.audience for c in all_5217}
    assert not ("men" in auds_5217 and "women" in auds_5217)
    assert "kids" not in auds_5217

    # "boho summer dress" footwear must not recommend rain/snow/knee-high boots or shower sandals
    resp_boho = build_outfit(
        cat_df,
        img_emb,
        fused_emb,
        seed_item_idxs=(),
        query_text="boho summer dress",
        item_txt_emb=txt_emb,
        top_per_slot=4,
    )
    bad_footwear_re = re.compile(
        r"\b(rain\s+boots?|snow\s+boots?|winter\s+boots?|knee[\s-]+high|"
        r"over[\s-]+the[\s-]+knee|shower\s+(?:sandals?|shoes?|slides?)|fur[\s-]+lined)\b"
    )
    for fw in resp_boho.slots.get("footwear", []):
        assert bad_footwear_re.search(fw.title.lower()) is None, (
            f"Inappropriate summer dress footwear: {fw.title}"
        )

    # Sets/Tuxedos/Tracksuits 24k slot regression
    for ex_idx in (2503, 14026, 18872, 24464, 24466, 1600, 22491, 4754):
        assert classify_garment_slot(cat_df.iloc[ex_idx]) == "excluded", (
            f"Expected idx={ex_idx} to be excluded"
        )
    assert classify_garment_slot(cat_df.iloc[11784]) == "outerwear"
    assert classify_garment_slot(cat_df.iloc[13771]) == "top"

    # Sneaker seed [9083] & PT-BR casual sneaker query must prefer (top + bottom) separates
    for label, kw in (
        ("sneaker_9083", dict(seed_item_idxs=[9083])),
        (
            "ptbr_casual_sneaker",
            dict(seed_item_idxs=(), query_text="tênis minimalista branco casual"),
        ),
    ):
        resp_sep = build_outfit(
            cat_df,
            img_emb,
            fused_emb,
            item_txt_emb=txt_emb,
            top_per_slot=4,
            **kw,
        )
        look_slots = {c.slot for c in resp_sep.complete_look}
        assert "top" in look_slots and "bottom" in look_slots, (
            f"Expected separates (top + bottom) for {label}, got {look_slots}"
        )
        assert "one_piece" not in look_slots
        assert all(c.slot != "excluded" for c in resp_sep.complete_look)
        assert all(
            "tricorn" not in c.title.lower() and "party dress" not in c.title.lower()
            for c in resp_sep.complete_look
        )
