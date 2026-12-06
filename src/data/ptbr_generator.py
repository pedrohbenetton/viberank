"""Deterministic, zero-external-API EN->PT-BR fashion query & vibe generator.

Reusable across both `--profile tiny` (Phase 0) and `--profile full` (Track A).
Strictly enforces item-disjoint train/val/test partitions over `target_item_idx`.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

from src.contracts import PTBR_QUERIES_REQUIRED_COLUMNS, validate_ptbr_queries_df

CATEGORY_L3_MAP: dict[str, tuple[str, str]] = {
    "Running Sneakers": ("tênis de corrida", "running sneakers"),
    "Casual Sneakers": ("tênis casual", "casual sneakers"),
    "Chelsea Boots": ("bota chelsea", "chelsea boots"),
    "Loafers": ("mocassim", "loafers"),
    "Denim Jacket": ("jaqueta jeans", "denim jacket"),
    "Leather Jacket": ("jaqueta de couro", "leather jacket"),
    "Trench Coat": ("sobretudo", "trench coat"),
    "Puffer Jacket": ("jaqueta puffer", "puffer jacket"),
    "Midi Dress": ("vestido midi", "midi dress"),
    "Maxi Dress": ("vestido longo", "maxi dress"),
    "Wrap Dress": ("vestido envelope", "wrap dress"),
    "Oxford Shirt": ("camisa social oxford", "oxford shirt"),
    "Oversized Hoodie": ("moletom oversized", "oversized hoodie"),
    "Linen Shirt": ("camisa de linho", "linen shirt"),
    "Crossbody Bag": ("bolsa transversal", "crossbody bag"),
    "Leather Belt": ("cinto de couro", "leather belt"),
    "Running Leggings": ("legging esportiva", "running leggings"),
    "Training Shorts": ("shorts de treino", "training shorts"),
}

CATEGORY_L2_FALLBACK_PT: dict[str, str] = {
    "Footwear": "calçado",
    "Outerwear": "casaco",
    "Dresses": "vestido",
    "Tops": "blusa",
    "Accessories": "acessório",
    "Activewear": "roupa esportiva",
}

COLOR_MAP: dict[str, tuple[str, str]] = {
    "black": ("preto", "black"),
    "white": ("branco", "white"),
    "navy": ("azul marinho", "navy"),
    "olive": ("verde oliva", "olive"),
    "beige": ("bege", "beige"),
    "camel": ("caramelo", "camel"),
    "burgundy": ("vinho", "burgundy"),
    "charcoal": ("cinza chumbo", "charcoal"),
    "indigo": ("azul índigo", "indigo"),
    "cream": ("creme", "cream"),
    "terracotta": ("terracota", "terracotta"),
    "emerald": ("verde esmeralda", "emerald"),
    "brown": ("marrom", "brown"),
    "gray": ("cinza", "gray"),
    "red": ("vermelho", "red"),
    "blue": ("azul", "blue"),
    "green": ("verde", "green"),
    "pink": ("rosa", "pink"),
}

MATERIAL_MAP: dict[str, tuple[str, str]] = {
    "leather": ("de couro", "leather"),
    "suede": ("de camurça", "suede"),
    "linen": ("de linho", "linen"),
    "denim": ("jeans", "denim"),
    "cotton": ("de algodão", "cotton"),
    "wool": ("de lã", "wool"),
    "canvas": ("de lona", "canvas"),
    "mesh": ("em mesh respirável", "breathable mesh"),
    "knit": ("em tricô", "knit"),
    "satin": ("de cetim", "satin"),
    "fleece": ("de fleece", "fleece"),
}

VIBE_MAP: dict[str, tuple[str, str]] = {
    "minimalist": ("minimalista", "minimalist"),
    "streetwear": ("streetwear urbano", "urban streetwear"),
    "vintage": ("vintage retrô", "vintage retro"),
    "tailored": ("alfaiataria elegante", "tailored chic"),
    "boho": ("boho leve", "breezy boho"),
    "athleisure": ("esportivo casual", "athleisure"),
    "classic": ("clássico atemporal", "timeless classic"),
    "oversized": ("modelagem oversized", "oversized fit"),
    "slim": ("corte slim", "slim fit"),
    "casual": ("casual para o dia a dia", "everyday casual"),
}

GARMENT_KEYWORD_MAP: tuple[tuple[str, str], ...] = (
    ("sneaker", "tênis"),
    ("boot", "bota"),
    ("loafer", "mocassim"),
    ("sandal", "sandália"),
    ("heel", "salto"),
    ("jacket", "jaqueta"),
    ("coat", "casaco"),
    ("blazer", "blazer"),
    ("hoodie", "moletom"),
    ("sweater", "suéter"),
    ("cardigan", "cardigã"),
    ("dress", "vestido"),
    ("skirt", "saia"),
    ("shirt", "camisa"),
    ("t-shirt", "camiseta"),
    ("tee", "camiseta"),
    ("jeans", "calça jeans"),
    ("pants", "calça"),
    ("trousers", "calça"),
    ("shorts", "shorts"),
    ("leggings", "legging"),
    ("bag", "bolsa"),
    ("backpack", "mochila"),
    ("belt", "cinto"),
    ("sunglasses", "óculos de sol"),
    ("watch", "relógio"),
)

PTBR_TEMPLATES: tuple[str, ...] = (
    "{item_pt} {color_pt} estilo {vibe_pt}",
    "procuro {item_pt} {material_pt} {color_pt} com vibe {vibe_pt}",
    "{item_pt} {vibe_pt} {material_pt} para usar no dia a dia",
    "look {vibe_pt}: {item_pt} {color_pt} {material_pt}",
    "{item_pt} {color_pt} {vibe_pt} confortável",
    "quero um {item_pt} {material_pt} {vibe_pt} parecido com {brand}",
    "peça {vibe_pt} em tom {color_pt}: {item_pt}",
    "{item_pt} {color_pt} versátil e {vibe_pt}",
)

EN_TEMPLATES: tuple[str, ...] = (
    "{vibe_en} {color_en} {material_en} {item_en}",
    "looking for {vibe_en} {color_en} {item_en} for everyday wear",
    "{color_en} {item_en} in {material_en} with {vibe_en} vibe",
    "{vibe_en} style {item_en} {color_en} similar to {brand}",
)


def _find_first_match(text_lower: str, mapping: dict[str, tuple[str, str]]) -> tuple[str, str]:
    for key, pair in mapping.items():
        if re.search(rf"\b{re.escape(key)}\b", text_lower):
            return pair
    return ("", "")


def _infer_item_names(row: dict[str, Any]) -> tuple[str, str]:
    cat_l3 = str(row.get("category_l3", "")).strip()
    if cat_l3 in CATEGORY_L3_MAP:
        return CATEGORY_L3_MAP[cat_l3]

    title_lower = str(row.get("title", "")).lower()
    for en_kw, pt_kw in GARMENT_KEYWORD_MAP:
        if re.search(rf"\b{re.escape(en_kw)}s?\b", title_lower):
            return (pt_kw, en_kw)

    cat_l2 = str(row.get("category_l2", "")).strip()
    pt_fallback = CATEGORY_L2_FALLBACK_PT.get(cat_l2, "peça de moda")
    en_fallback = cat_l3.lower() if cat_l3 else (cat_l2.lower() if cat_l2 else "fashion item")
    return (pt_fallback, en_fallback)


def _clean_spaces(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip(" :,-")


def compose_bilingual_query(row: dict[str, Any], rng: np.random.Generator) -> tuple[str, str]:
    """Compose a natural PT-BR search/vibe query and matching EN query for a catalog row."""
    title_lower = str(row.get("title", "")).lower()
    brand = str(row.get("brand", "")).strip() or "estilo editorial"

    item_pt, item_en = _infer_item_names(row)
    color_pt, color_en = _find_first_match(title_lower, COLOR_MAP)
    material_pt, material_en = _find_first_match(title_lower, MATERIAL_MAP)
    vibe_pt, vibe_en = _find_first_match(title_lower, VIBE_MAP)

    if not vibe_pt:
        vibe_pt, vibe_en = ("casual moderno", "modern casual")
    if not color_pt:
        color_pt, color_en = ("neutro", "neutral")
    if not material_pt:
        material_pt, material_en = ("confortável", "comfortable")

    pt_tmpl = PTBR_TEMPLATES[int(rng.integers(0, len(PTBR_TEMPLATES)))]
    en_tmpl = EN_TEMPLATES[int(rng.integers(0, len(EN_TEMPLATES)))]

    query_ptbr = _clean_spaces(
        pt_tmpl.format(
            item_pt=item_pt,
            color_pt=color_pt,
            material_pt=material_pt,
            vibe_pt=vibe_pt,
            brand=brand,
        )
    )
    query_en = _clean_spaces(
        en_tmpl.format(
            item_en=item_en,
            color_en=color_en,
            material_en=material_en,
            vibe_en=vibe_en,
            brand=brand,
        )
    )
    return query_ptbr, query_en


def _allocate_disjoint_item_pools(
    catalog_df: pd.DataFrame,
    train_n: int,
    val_n: int,
    test_n: int,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    """Partition unique catalog items into strictly disjoint train/val/test pools."""
    n_items = len(catalog_df)
    cold_items = catalog_df.loc[catalog_df["is_cold_test"], "item_idx"].to_numpy(dtype=np.int32)
    warm_items = catalog_df.loc[~catalog_df["is_cold_test"], "item_idx"].to_numpy(dtype=np.int32)

    rng.shuffle(cold_items)
    rng.shuffle(warm_items)

    # Keep cold-test items out of the training query pool so test cold-start stays pure.
    total_requested = train_n + val_n + test_n
    if n_items < 3:
        raise ValueError("Need at least 3 catalog items to form disjoint train/val/test pools")

    # Reserve at least 1 item per split; prioritize test cold-start coverage.
    if total_requested <= n_items:
        target_test_items = min(test_n, max(1, len(warm_items) // 5 + len(cold_items)))
        test_cold_take = min(len(cold_items), max(1, target_test_items // 2))
        test_warm_take = max(0, target_test_items - test_cold_take)
        test_pool = np.concatenate([cold_items[:test_cold_take], warm_items[:test_warm_take]])
        remaining_warm = warm_items[test_warm_take:]
        remaining_cold = cold_items[test_cold_take:]
        val_take = min(val_n, max(1, len(remaining_warm) // 5))
        val_pool = remaining_warm[:val_take]
        train_pool = np.concatenate([remaining_warm[val_take:], remaining_cold[:0]])
    else:
        # Proportional item pool partition when queries > items (multiple query phrasings per item).
        frac_test = test_n / total_requested
        frac_val = val_n / total_requested
        n_test_pool = max(1, int(round(n_items * frac_test)))
        n_val_pool = max(1, int(round(n_items * frac_val)))
        if n_test_pool + n_val_pool >= n_items:
            n_test_pool = max(1, n_items // 5)
            n_val_pool = max(1, n_items // 5)
        test_cold_take = min(len(cold_items), max(1, n_test_pool // 2))
        test_warm_take = max(0, n_test_pool - test_cold_take)
        test_pool = np.concatenate([cold_items[:test_cold_take], warm_items[:test_warm_take]])
        remaining_warm = warm_items[test_warm_take:]
        val_pool = remaining_warm[:n_val_pool]
        train_pool = remaining_warm[n_val_pool:]
        if len(train_pool) == 0:
            # Steal back from val_pool if warm_items was very small, keeping disjointness.
            train_pool = val_pool[:1]
            val_pool = val_pool[1:]

    if len(train_pool) == 0 or len(val_pool) == 0 or len(test_pool) == 0:
        # Fallback uniform split across all items while keeping pools strictly disjoint.
        all_items = catalog_df["item_idx"].to_numpy(dtype=np.int32).copy()
        rng.shuffle(all_items)
        i1 = max(1, int(len(all_items) * 0.70))
        i2 = max(i1 + 1, int(len(all_items) * 0.85))
        train_pool = all_items[:i1]
        val_pool = all_items[i1:i2]
        test_pool = all_items[i2:]

    return {
        "train": train_pool.astype(np.int32),
        "val": val_pool.astype(np.int32),
        "test": test_pool.astype(np.int32),
    }


def generate_ptbr_queries_for_catalog(
    catalog_df: pd.DataFrame,
    train_n: int,
    val_n: int,
    test_n: int,
    seed: int = 42,
    enforce_item_disjoint_splits: bool = True,
) -> pd.DataFrame:
    """Generate deterministic PT-BR/EN search queries with item-disjoint splits."""
    rng = np.random.default_rng(seed)
    pools = _allocate_disjoint_item_pools(
        catalog_df=catalog_df,
        train_n=train_n,
        val_n=val_n,
        test_n=test_n,
        rng=rng,
    )

    records_by_idx = catalog_df.set_index("item_idx").to_dict(orient="index")
    rows: list[dict[str, Any]] = []
    query_id = 0

    for split_name, count in (("train", train_n), ("val", val_n), ("test", test_n)):
        pool = pools[split_name]
        # Sample without replacement while pool suffices, then wrap around deterministically.
        order = np.concatenate(
            [rng.permutation(pool) for _ in range((count // len(pool)) + 1)]
        )[:count]
        for item_idx in order:
            row_dict = records_by_idx[int(item_idx)]
            query_ptbr, query_en = compose_bilingual_query(row_dict, rng)
            rows.append(
                {
                    "query_id": query_id,
                    "query_ptbr": query_ptbr,
                    "query_en": query_en,
                    "target_item_idx": int(item_idx),
                    "split": split_name,
                }
            )
            query_id += 1

    df = pd.DataFrame(rows, columns=list(PTBR_QUERIES_REQUIRED_COLUMNS))
    df["query_id"] = df["query_id"].astype(np.int32)
    df["target_item_idx"] = df["target_item_idx"].astype(np.int32)
    validate_ptbr_queries_df(
        df,
        num_items=len(catalog_df),
        enforce_item_disjoint=enforce_item_disjoint_splits,
    )
    return df
