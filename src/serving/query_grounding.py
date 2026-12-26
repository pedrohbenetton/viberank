"""Bilingual (PT-BR / EN) fashion query intent parsing, field-weighted grounding, and reranking.

Provides deterministic, zero-external-API query parsing and catalog matching shared across:
- Interactive serving (``TwoStageEngine`` in ``src/serving/pipeline.py``)
- Offline evaluation (``TwoStageEvalRecommender`` in ``src/eval/run_benchmark.py``)
- Outfit builder seed resolution (``src/serving/outfit.py``)
- Static Space export (``scripts/build_static_space.py`` & ``space_static/app.js``)
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.contracts import FeatureContribution, l2_normalize
from src.data.ptbr_generator import (
    CATEGORY_L2_FALLBACK_PT,
    CATEGORY_L3_MAP,
    COLOR_MAP,
    GARMENT_KEYWORD_MAP,
    MATERIAL_MAP,
)

# ---------------------------------------------------------------------------
# Normalization & Tokenization Utilities
# ---------------------------------------------------------------------------

QUERY_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "the",
        "and",
        "or",
        "in",
        "on",
        "of",
        "for",
        "to",
        "with",
        "from",
        "style",
        "vibe",
        "looking",
        "everyday",
        "wear",
        "similar",
        "comfortable",
        "neutral",
        "item",
        "fashion",
        "de",
        "do",
        "da",
        "dos",
        "das",
        "em",
        "no",
        "na",
        "nos",
        "nas",
        "com",
        "para",
        "por",
        "um",
        "uma",
        "uns",
        "umas",
        "e",
        "ou",
        "o",
        "os",
        "as",
        "procuro",
        "quero",
        "usar",
        "dia",
        "look",
        "estilo",
        "peca",
        "tom",
        "versatil",
        "confortavel",
        "neutro",
        "neutra",
        "parecido",
        "parecida",
        "leve",
        "breezy",
        "timeless",
        "atemporal",
        "modern",
        "moderno",
        "moderna",
    }
)

# Composite Amazon L2 strings that must NOT match broad category queries (e.g. "shoes")
# unless the item's title or category_l3 also matches the queried category.
COMPOSITE_L2_LABELS: frozenset[str] = frozenset(
    {
        "clothing, shoes & jewelry",
        "shoe, jewelry & watch accessories",
        "amazon fashion deals",
        "fashion under $50",
        "womens must see deals",
        "womens next-gen trends",
        "test w genz all",
        "all-gender fashion",
        "novelty & more",
    }
)

_SINGULAR_OVERRIDES: dict[str, str] = {
    "shoes": "shoe",
    "sneakers": "sneaker",
    "boots": "boot",
    "booties": "bootie",
    "loafers": "loafer",
    "sandals": "sandal",
    "heels": "heel",
    "clogs": "clog",
    "slippers": "slipper",
    "flats": "flat",
    "oxfords": "oxford",
    "bags": "bag",
    "handbags": "handbag",
    "backpacks": "backpack",
    "sackpacks": "sackpack",
    "totes": "tote",
    "wallets": "wallet",
    "clutches": "clutch",
    "earrings": "earring",
    "necklaces": "necklace",
    "bracelets": "bracelet",
    "rings": "ring",
    "watches": "watch",
    "belts": "belt",
    "hats": "hat",
    "caps": "cap",
    "beanies": "beanie",
    "dresses": "dress",
    "skirts": "skirt",
    "shirts": "shirt",
    "blouses": "blouse",
    "tees": "tee",
    "hoodies": "hoodie",
    "sweaters": "sweater",
    "jackets": "jacket",
    "coats": "coat",
    "blazers": "blazer",
    "socks": "sock",
    "tenis": "tenis",
    "botas": "bota",
    "bolsas": "bolsa",
    "mochilas": "mochila",
    "vestidos": "vestido",
    "saias": "saia",
    "camisas": "camisa",
    "camisetas": "camiseta",
    "jaquetas": "jaqueta",
    "casacos": "casaco",
    "calcas": "calca",
    "calcados": "calcado",
    "sapatos": "sapato",
    "cintos": "cinto",
    "brincos": "brinco",
    "relogios": "relogio",
    "sandalias": "sandalia",
    "moletons": "moletom",
    "jeans": "jeans",
    "pants": "pants",
    "shorts": "shorts",
    "leggings": "leggings",
    "sunglasses": "sunglasses",
    "glasses": "glasses",
    "trainers": "trainer",
}


def strip_accents(text: str) -> str:
    """Normalize unicode accents to ASCII equivalents."""
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def tokenize(text: str) -> list[str]:
    """Lowercase, accent-strip, and split alphanumeric fashion tokens."""
    cleaned = strip_accents(text.lower())
    return re.findall(r"[a-z0-9]+", cleaned)


def _stem_token(tok: str) -> str:
    if tok in _SINGULAR_OVERRIDES:
        return _SINGULAR_OVERRIDES[tok]
    if len(tok) > 4 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 4 and tok.endswith("es") and not tok.endswith(("ses", "xes", "zes")):
        return tok[:-1]
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith(("ss", "us", "is")):
        return tok[:-1]
    return tok


# ---------------------------------------------------------------------------
# Precision Bilingual Fashion Lexicon & Intent Rules
# ---------------------------------------------------------------------------

# Maps normalized query token/phrase -> canonical color label
_COLOR_ALIASES: dict[str, str] = {
    "black": "black",
    "noir": "black",
    "jet": "black",
    "ebony": "black",
    "onyx": "black",
    "preto": "black",
    "preta": "black",
    "pretos": "black",
    "pretas": "black",
    "white": "white",
    "ivory": "white",
    "offwhite": "white",
    "branco": "white",
    "branca": "white",
    "brancos": "white",
    "brancas": "white",
    "navy": "navy",
    "marinho": "navy",
    "blue": "blue",
    "azul": "blue",
    "olive": "olive",
    "oliva": "olive",
    "green": "green",
    "verde": "green",
    "beige": "beige",
    "bege": "beige",
    "khaki": "beige",
    "taupe": "beige",
    "cream": "cream",
    "creme": "cream",
    "camel": "camel",
    "caramelo": "camel",
    "brown": "brown",
    "marrom": "brown",
    "burgundy": "burgundy",
    "vinho": "burgundy",
    "red": "red",
    "vermelho": "red",
    "vermelha": "red",
    "gray": "gray",
    "grey": "gray",
    "cinza": "gray",
    "charcoal": "charcoal",
    "chumbo": "charcoal",
    "indigo": "indigo",
    "terracotta": "terracotta",
    "terracota": "terracotta",
    "emerald": "emerald",
    "esmeralda": "emerald",
    "pink": "pink",
    "rosa": "pink",
    "gold": "gold",
    "dourado": "gold",
    "dourada": "gold",
    "silver": "silver",
    "prata": "silver",
    "prateado": "silver",
}

_COLOR_SEARCH_EXPANSIONS: dict[str, tuple[str, ...]] = {
    "black": ("black",),
    "white": ("white", "ivory", "cream", "offwhite"),
    "navy": ("navy", "blue"),
    "blue": ("blue", "navy", "indigo"),
    "olive": ("olive", "green"),
    "green": ("green", "olive", "emerald"),
    "beige": ("beige", "tan", "sand", "cream", "khaki", "taupe"),
    "cream": ("cream", "ivory", "beige", "white"),
    "camel": ("camel", "tan", "brown"),
    "brown": ("brown", "tan", "cognac", "camel"),
    "burgundy": ("burgundy", "wine", "maroon"),
    "red": ("red", "burgundy"),
    "gray": ("gray", "grey", "charcoal"),
    "charcoal": ("charcoal", "gray", "grey"),
    "indigo": ("indigo", "blue", "navy"),
    "terracotta": ("terracotta", "rust", "brown"),
    "emerald": ("emerald", "green"),
    "pink": ("pink", "rose", "blush"),
    "gold": ("gold",),
    "silver": ("silver",),
}

_MATERIAL_ALIASES: dict[str, str] = {
    "leather": "leather",
    "couro": "leather",
    "suede": "suede",
    "camurca": "suede",
    "linen": "linen",
    "linho": "linen",
    "denim": "denim",
    "jeans": "denim",
    "cotton": "cotton",
    "algodao": "cotton",
    "wool": "wool",
    "la": "wool",
    "canvas": "canvas",
    "lona": "canvas",
    "mesh": "mesh",
    "knit": "knit",
    "trico": "knit",
    "satin": "satin",
    "cetim": "satin",
    "fleece": "fleece",
    "nylon": "nylon",
    "silk": "silk",
    "seda": "silk",
}

_VIBE_ALIASES: dict[str, str] = {
    "minimalist": "minimalist",
    "minimalista": "minimalist",
    "minimal": "minimalist",
    "clean": "minimalist",
    "casual": "casual",
    "streetwear": "streetwear",
    "urbano": "streetwear",
    "urbana": "streetwear",
    "urban": "streetwear",
    "vintage": "vintage",
    "retro": "vintage",
    "tailored": "tailored",
    "alfaiataria": "tailored",
    "social": "tailored",
    "elegante": "tailored",
    "formal": "tailored",
    "boho": "boho",
    "bohemian": "boho",
    "athleisure": "athleisure",
    "esportivo": "athleisure",
    "esportiva": "athleisure",
    "athletic": "athleisure",
    "running": "running",
    "corrida": "running",
    "treino": "athleisure",
    "training": "athleisure",
    "classic": "classic",
    "classico": "classic",
    "classica": "classic",
    "oversized": "oversized",
    "slim": "slim",
}

_VIBE_SEARCH_EXPANSIONS: dict[str, tuple[str, ...]] = {
    "minimalist": ("minimalist", "minimal", "clean", "classic", "simple"),
    "casual": ("casual", "everyday"),
    "streetwear": ("streetwear", "urban", "oversized"),
    "vintage": ("vintage", "retro"),
    "tailored": ("tailored", "dress", "classic", "oxford", "blazer"),
    "boho": ("boho", "bohemian", "floral", "maxi", "midi"),
    "athleisure": ("athleisure", "athletic", "sport", "active", "training"),
    "running": ("running", "runner", "athletic", "jogging", "trainer"),
    "classic": ("classic", "timeless"),
    "oversized": ("oversized", "relaxed", "loose"),
    "slim": ("slim", "fitted"),
}

_WOMEN_TOKENS: frozenset[str] = frozenset(
    {"woman", "women", "womens", "ladies", "lady", "female", "feminino", "feminina", "mulher"}
)
_MEN_TOKENS: frozenset[str] = frozenset(
    {"man", "men", "mens", "male", "masculino", "masculina", "homem"}
)
_KIDS_TOKENS: frozenset[str] = frozenset(
    {
        "kid",
        "kids",
        "child",
        "children",
        "childrens",
        "toddler",
        "toddlers",
        "baby",
        "babies",
        "infant",
        "newborn",
        "youth",
        "boys",
        "boy",
        "girls",
        "girl",
        "infantil",
        "crianca",
        "criancas",
        "menino",
        "menina",
        "bebe",
    }
)

# Token -> (primary_slot, sub_slots_to_add)
_SLOT_TRIGGER_MAP: dict[str, tuple[str, tuple[str, ...]]] = {
    # Footwear
    "shoe": ("footwear", ("footwear",)),
    "shoes": ("footwear", ("footwear",)),
    "footwear": ("footwear", ("footwear",)),
    "calcado": ("footwear", ("footwear",)),
    "calcados": ("footwear", ("footwear",)),
    "sapato": ("footwear", ("footwear",)),
    "sapatos": ("footwear", ("footwear",)),
    "tenis": ("footwear", ("footwear", "sneakers")),
    "sneaker": ("footwear", ("footwear", "sneakers")),
    "sneakers": ("footwear", ("footwear", "sneakers")),
    "trainer": ("footwear", ("footwear", "sneakers")),
    "trainers": ("footwear", ("footwear", "sneakers")),
    "boot": ("footwear", ("footwear", "boots")),
    "boots": ("footwear", ("footwear", "boots")),
    "bootie": ("footwear", ("footwear", "boots")),
    "booties": ("footwear", ("footwear", "boots")),
    "bota": ("footwear", ("footwear", "boots")),
    "botas": ("footwear", ("footwear", "boots")),
    "chelsea": ("footwear", ("footwear", "boots")),
    "loafer": ("footwear", ("footwear", "loafers")),
    "loafers": ("footwear", ("footwear", "loafers")),
    "mocassim": ("footwear", ("footwear", "loafers")),
    "oxford": ("footwear", ("footwear",)),
    "sandal": ("footwear", ("footwear", "sandals")),
    "sandals": ("footwear", ("footwear", "sandals")),
    "sandalia": ("footwear", ("footwear", "sandals")),
    "sandalias": ("footwear", ("footwear", "sandals")),
    "heel": ("footwear", ("footwear", "heels")),
    "heels": ("footwear", ("footwear", "heels")),
    "salto": ("footwear", ("footwear", "heels")),
    "clog": ("footwear", ("footwear", "clogs")),
    "clogs": ("footwear", ("footwear", "clogs")),
    "slipper": ("footwear", ("footwear", "slippers")),
    "slippers": ("footwear", ("footwear", "slippers")),
    "chinelo": ("footwear", ("footwear", "sandals")),
    # Bags & Wallets
    "bag": ("bag", ("bag",)),
    "bags": ("bag", ("bag",)),
    "handbag": ("bag", ("bag",)),
    "handbags": ("bag", ("bag",)),
    "purse": ("bag", ("bag",)),
    "bolsa": ("bag", ("bag",)),
    "bolsas": ("bag", ("bag",)),
    "crossbody": ("bag", ("bag", "crossbody")),
    "transversal": ("bag", ("bag", "crossbody")),
    "tiracolo": ("bag", ("bag", "crossbody")),
    "tote": ("bag", ("bag", "tote")),
    "totes": ("bag", ("bag", "tote")),
    "clutch": ("bag", ("bag", "clutch")),
    "clutches": ("bag", ("bag", "clutch")),
    "satchel": ("bag", ("bag", "shoulder_bag")),
    "hobo": ("bag", ("bag", "shoulder_bag")),
    "backpack": ("bag", ("bag", "backpack")),
    "backpacks": ("bag", ("bag", "backpack")),
    "sackpack": ("bag", ("bag", "backpack")),
    "rucksack": ("bag", ("bag", "backpack")),
    "mochila": ("bag", ("bag", "backpack")),
    "mochilas": ("bag", ("bag", "backpack")),
    "wallet": ("accessory", ("wallet",)),
    "wallets": ("accessory", ("wallet",)),
    "carteira": ("accessory", ("wallet",)),
    # Dresses
    "dress": ("dress", ("dress",)),
    "dresses": ("dress", ("dress",)),
    "vestido": ("dress", ("dress",)),
    "vestidos": ("dress", ("dress",)),
    "midi": ("dress", ("dress",)),
    "maxi": ("dress", ("dress",)),
    "sundress": ("dress", ("dress",)),
    # Outerwear
    "jacket": ("outerwear", ("outerwear", "jacket")),
    "jackets": ("outerwear", ("outerwear", "jacket")),
    "jaqueta": ("outerwear", ("outerwear", "jacket")),
    "jaquetas": ("outerwear", ("outerwear", "jacket")),
    "coat": ("outerwear", ("outerwear", "coat")),
    "coats": ("outerwear", ("outerwear", "coat")),
    "casaco": ("outerwear", ("outerwear", "coat")),
    "casacos": ("outerwear", ("outerwear", "coat")),
    "sobretudo": ("outerwear", ("outerwear", "coat")),
    "trench": ("outerwear", ("outerwear", "coat")),
    "puffer": ("outerwear", ("outerwear", "jacket")),
    "parka": ("outerwear", ("outerwear", "coat")),
    "blazer": ("outerwear", ("outerwear", "jacket")),
    "outerwear": ("outerwear", ("outerwear",)),
    # Tops
    "shirt": ("top", ("top", "shirt")),
    "shirts": ("top", ("top", "shirt")),
    "camisa": ("top", ("top", "shirt")),
    "camisas": ("top", ("top", "shirt")),
    "camiseta": ("top", ("top", "shirt")),
    "camisetas": ("top", ("top", "shirt")),
    "tshirt": ("top", ("top", "shirt")),
    "tee": ("top", ("top", "shirt")),
    "tees": ("top", ("top", "shirt")),
    "blouse": ("top", ("top", "shirt")),
    "blusa": ("top", ("top", "shirt")),
    "hoodie": ("top", ("top", "hoodie")),
    "hoodies": ("top", ("top", "hoodie")),
    "sweatshirt": ("top", ("top", "hoodie")),
    "moletom": ("top", ("top", "hoodie")),
    "sweater": ("top", ("top",)),
    "sueter": ("top", ("top",)),
    "cardigan": ("top", ("top",)),
    "cardiga": ("top", ("top",)),
    "pullover": ("top", ("top",)),
    "tunic": ("top", ("top",)),
    "polo": ("top", ("top", "shirt")),
    # Bottoms
    "skirt": ("bottom", ("bottom", "skirt")),
    "skirts": ("bottom", ("bottom", "skirt")),
    "saia": ("bottom", ("bottom", "skirt")),
    "saias": ("bottom", ("bottom", "skirt")),
    "pants": ("bottom", ("bottom", "pants")),
    "trousers": ("bottom", ("bottom", "pants")),
    "calca": ("bottom", ("bottom", "pants")),
    "calcas": ("bottom", ("bottom", "pants")),
    "jeans": ("bottom", ("bottom", "jeans")),
    "denim": ("bottom", ("bottom", "jeans")),
    "shorts": ("bottom", ("bottom", "shorts")),
    "legging": ("bottom", ("bottom", "leggings")),
    "leggings": ("bottom", ("bottom", "leggings")),
    "sweatpants": ("bottom", ("bottom", "pants")),
    "joggers": ("bottom", ("bottom", "pants")),
    # Accessories / Jewelry / Watch
    "belt": ("accessory", ("accessory", "belt")),
    "belts": ("accessory", ("accessory", "belt")),
    "cinto": ("accessory", ("accessory", "belt")),
    "cintos": ("accessory", ("accessory", "belt")),
    "sunglasses": ("accessory", ("accessory", "sunglasses")),
    "oculos": ("accessory", ("accessory", "sunglasses")),
    "hat": ("accessory", ("accessory", "hat")),
    "cap": ("accessory", ("accessory", "hat")),
    "beanie": ("accessory", ("accessory", "hat")),
    "bone": ("accessory", ("accessory", "hat")),
    "chapeu": ("accessory", ("accessory", "hat")),
    "watch": ("watch", ("watch",)),
    "watches": ("watch", ("watch",)),
    "relogio": ("watch", ("watch",)),
    "relogios": ("watch", ("watch",)),
    "earring": ("jewelry", ("jewelry",)),
    "earrings": ("jewelry", ("jewelry",)),
    "brinco": ("jewelry", ("jewelry",)),
    "brincos": ("jewelry", ("jewelry",)),
    "necklace": ("jewelry", ("jewelry",)),
    "colar": ("jewelry", ("jewelry",)),
    "bracelet": ("jewelry", ("jewelry",)),
    "pulseira": ("jewelry", ("jewelry",)),
    "ring": ("jewelry", ("jewelry",)),
    "anel": ("jewelry", ("jewelry",)),
    "jewelry": ("jewelry", ("jewelry",)),
    "joia": ("jewelry", ("jewelry",)),
    "acessorio": ("accessory", ("accessory",)),
    "acessorios": ("accessory", ("accessory",)),
}

# Disambiguation rules when tokens co-occur:
# e.g. "camisa social oxford" or "oxford shirt" -> primary_slot is "top", NOT "footwear".
# "jaqueta jeans" / "denim jacket" -> primary_slot is "outerwear", NOT "bottom".
# "vestido midi" + "couro" -> primary_slot is "dress".
_PHRASE_SLOT_OVERRIDES: tuple[tuple[tuple[str, ...], str, tuple[str, ...]], ...] = (
    (("jaqueta", "jeans"), "outerwear", ("outerwear", "jacket")),
    (("denim", "jacket"), "outerwear", ("outerwear", "jacket")),
    (("camisa", "oxford"), "top", ("top", "shirt")),
    (("oxford", "shirt"), "top", ("top", "shirt")),
    (("camisa", "social"), "top", ("top", "shirt")),
    (("dress", "shirt"), "top", ("top", "shirt")),
    (("dress", "pants"), "bottom", ("bottom", "pants")),
    (("dress", "shoes"), "footwear", ("footwear",)),
    (("calca", "jeans"), "bottom", ("bottom", "jeans")),
    (("bolsa", "transversal"), "bag", ("bag", "crossbody")),
    (("crossbody", "bag"), "bag", ("bag", "crossbody")),
    (("shoulder", "bag"), "bag", ("bag", "shoulder_bag")),
    (("tote", "bag"), "bag", ("bag", "tote")),
    (("running", "shoes"), "footwear", ("footwear", "sneakers")),
    (("running", "sneakers"), "footwear", ("footwear", "sneakers")),
    (("tenis", "corrida"), "footwear", ("footwear", "sneakers")),
    (("tenis", "casual"), "footwear", ("footwear", "sneakers")),
    (("roupa", "esportiva"), "bottom", ("bottom", "top")),
)

# Exclusions triggered per primary slot (used both for lexical penalty and Stage 2 alignment)
_SLOT_EXCLUSIONS: dict[str, dict[str, tuple[str, ...]]] = {
    "footwear": {
        "l2": (
            "backpacks",
            "gym bags",
            "jewelry",
            "watches",
            "handbags & wallets",
            "luggage",
            "umbrellas",
            "shoe care & accessories",
            "shoe, jewelry & watch accessories",
        ),
        "l3": (
            "backpacks",
            "kids' backpacks",
            "fashion backpacks",
            "earrings",
            "stud",
            "hoop",
            "drop & dangle",
            "sunglasses",
            "wallets",
            "socks",
            "athletic socks",
            "crossbody bags",
            "totes",
            "shoe care",
            "shoelaces",
            "insoles",
        ),
        "title": (
            "backpack",
            "sackpack",
            "rucksack",
            "earring",
            "earrings",
            "stud earrings",
            "sunglasses",
            "wallet",
            "money clip",
            "sock",
            "socks",
            "shoelace",
            "shoelaces",
            "insole",
            "insoles",
            "shoe polish",
            "shoe care",
            "shoe horn",
            "shoe tree",
            "umbrella",
        ),
    },
    "bag": {
        "l2": ("shoes", "boot shop", "jewelry", "watches", "clothing"),
        "l3": (
            "wallets",
            "earrings",
            "stud",
            "sunglasses",
            "sneakers",
            "fashion sneakers",
            "boots",
            "belts",
            "socks",
        ),
        "title": (
            "money clip",
            "wallet",
            "card holder",
            "cardholder",
            "billfold",
            "earring",
            "earrings",
            "sunglasses",
            "sneaker",
            "boots",
            "shoes",
            "socks",
            "belt",
        ),
    },
    "dress": {
        "l2": ("shoes", "boot shop", "backpacks", "jewelry", "watches", "accessories"),
        "l3": (
            "dress",
            "dress shirts",
            "dress pants",
            "dress shoes",
            "belts",
            "fedoras",
            "sneakers",
            "boots",
            "wallets",
            "sunglasses",
            "socks",
            "briefs",
            "everyday bras",
        ),
        "title": (
            "dress shirt",
            "dress shirts",
            "dress pant",
            "dress pants",
            "dress trouser",
            "dress trousers",
            "dress chino",
            "dress chinos",
            "dress slack",
            "dress slacks",
            "dress shoe",
            "dress shoes",
            "dress boot",
            "dress boots",
            "dress oxford",
            "dress oxfords",
            "dress loafer",
            "dress loafers",
            "dress sock",
            "dress socks",
            "dress belt",
            "dress belts",
            "dress vest",
            "dress vests",
            "dress watch",
            "dress watches",
            "dress hat",
            "dress hats",
            "dress fedora",
            "dress fedoras",
            "dress cap",
            "dress caps",
            "dress coat",
            "dress coats",
            "dress jacket",
            "dress jackets",
            "dress blazer",
            "dress blazers",
            "dress tuxedo",
            "dress tuxedos",
            "fedora",
            "earring",
            "sunglasses",
            "wallet",
            "backpack",
        ),
    },
    "outerwear": {
        "l2": ("shoes", "boot shop", "jewelry", "watches", "backpacks"),
        "l3": ("sneakers", "boots", "wallets", "sunglasses", "socks", "briefs"),
        "title": ("earring", "sunglasses", "wallet", "backpack", "sneaker"),
    },
    "top": {
        "l2": ("shoes", "boot shop", "jewelry", "watches", "backpacks"),
        "l3": ("sneakers", "boots", "wallets", "sunglasses", "socks"),
        "title": ("earring", "sunglasses", "wallet", "backpack", "sneaker"),
    },
    "bottom": {
        "l2": ("shoes", "boot shop", "jewelry", "watches", "backpacks"),
        "l3": ("sneakers", "boots", "wallets", "sunglasses", "socks"),
        "title": ("earring", "sunglasses", "wallet", "backpack", "sneaker"),
    },
}


def build_precision_bilingual_lexicon() -> dict[str, list[str]]:
    """Build a precision-scoped PT-BR <-> EN token expansion dictionary."""
    lexicon: dict[str, set[str]] = defaultdict(set)

    def _add(src: str, targets: Sequence[str]) -> None:
        src_toks = tokenize(src)
        if not src_toks:
            return
        phrase = " ".join(src_toks)
        for t in targets:
            for w in tokenize(t):
                if w and w not in QUERY_STOPWORDS:
                    lexicon[phrase].add(w)
                    if len(src_toks) == 1:
                        lexicon[src_toks[0]].add(w)

    # Seed from Phase 0 maps, avoiding leaky single-token cross-pollution
    for en_cat3, (pt_cat3, en_phrase) in CATEGORY_L3_MAP.items():
        _add(pt_cat3, (en_cat3, en_phrase))
    for en_cat2, pt_cat2 in CATEGORY_L2_FALLBACK_PT.items():
        _add(pt_cat2, (en_cat2,))
    for _, (pt_val, en_val) in COLOR_MAP.items():
        _add(pt_val, (en_val,))
    for _, (pt_val, en_val) in MATERIAL_MAP.items():
        _add(pt_val, (en_val,))
    for en_kw, pt_kw in GARMENT_KEYWORD_MAP:
        _add(pt_kw, (en_kw,))

    # Precision-scoped single/multi-token fashion synonyms
    curated: dict[str, tuple[str, ...]] = {
        # Footwear (NEVER add "casual" to tenis!)
        "tenis": (
            "sneaker",
            "sneakers",
            "shoe",
            "shoes",
            "tennis",
            "trainer",
            "trainers",
            "running",
            "footwear",
        ),
        "tenis casual": ("casual", "sneaker", "sneakers", "fashion", "shoes"),
        "tenis de corrida": ("running", "sneaker", "sneakers", "road", "athletic", "shoes"),
        "shoe": ("shoe", "shoes", "sneaker", "sneakers", "footwear"),
        "shoes": ("shoe", "shoes", "sneaker", "sneakers", "footwear"),
        "calcado": ("shoe", "shoes", "footwear"),
        "calcados": ("shoe", "shoes", "footwear"),
        "sapato": ("shoe", "shoes", "loafer", "oxford", "footwear"),
        "sapatos": ("shoe", "shoes", "loafer", "oxford", "footwear"),
        "bota": ("boot", "boots", "bootie", "chelsea", "ankle"),
        "botas": ("boot", "boots", "bootie", "chelsea", "ankle"),
        "bota chelsea": ("chelsea", "boot", "boots", "ankle"),
        "mocassim": ("loafer", "loafers", "slip", "moccasin"),
        "sandalia": ("sandal", "sandals", "heeled"),
        "sandalias": ("sandal", "sandals", "heeled"),
        "salto": ("heel", "heels", "pump", "pumps"),
        "chinelo": ("flip", "flop", "sandal", "slide"),
        # Bags
        "bolsa": ("bag", "bags", "handbag", "handbags", "crossbody", "purse", "tote", "shoulder"),
        "bolsas": ("bag", "bags", "handbag", "handbags", "crossbody", "purse", "tote"),
        "bolsa transversal": ("crossbody", "bag", "bags", "shoulder"),
        "transversal": ("crossbody", "messenger", "sling"),
        "tiracolo": ("crossbody", "shoulder"),
        "mochila": ("backpack", "backpacks", "rucksack", "daypack"),
        "mochilas": ("backpack", "backpacks", "rucksack"),
        "carteira": ("wallet", "wallets", "cardholder"),
        # Apparel
        "jaqueta": ("jacket", "jackets", "outerwear"),
        "jaquetas": ("jacket", "jackets", "outerwear"),
        "jaqueta jeans": ("denim", "jacket", "jean", "trucker"),
        "jaqueta de couro": ("leather", "jacket", "moto", "biker"),
        "jaqueta puffer": ("puffer", "jacket", "quilted", "down"),
        "casaco": ("coat", "coats", "jacket", "outerwear"),
        "casacos": ("coat", "coats", "jacket", "outerwear"),
        "sobretudo": ("trench", "coat", "overcoat"),
        "moletom": ("hoodie", "hoodies", "sweatshirt", "fleece"),
        "sueter": ("sweater", "pullover", "knit"),
        "cardiga": ("cardigan", "sweater"),
        "camisa": ("shirt", "shirts", "blouse", "button"),
        "camisas": ("shirt", "shirts", "blouse", "button"),
        "camisa social oxford": ("oxford", "shirt", "button", "dress"),
        "camisa de linho": ("linen", "shirt", "button"),
        "camiseta": ("tee", "shirt", "tshirt"),
        "camisetas": ("tee", "shirt", "tshirt"),
        "blusa": ("blouse", "top", "shirt", "tunic"),
        "vestido": ("dress", "dresses"),
        "vestidos": ("dress", "dresses"),
        "vestido midi": ("midi", "dress"),
        "vestido longo": ("maxi", "dress", "long"),
        "vestido envelope": ("wrap", "dress"),
        "saia": ("skirt", "skirts"),
        "saias": ("skirt", "skirts"),
        "calca": ("pants", "trousers", "jeans"),
        "calcas": ("pants", "trousers", "jeans"),
        "calca jeans": ("jeans", "denim", "pants"),
        "legging esportiva": ("running", "leggings", "athletic", "yoga"),
        "shorts de treino": ("training", "shorts", "active", "athletic"),
        "roupa esportiva": ("activewear", "athletic", "sport", "running", "leggings", "shorts"),
        # Accessories & Jewelry
        "cinto": ("belt", "belts"),
        "cintos": ("belt", "belts"),
        "cinto de couro": ("leather", "belt"),
        "oculos": ("sunglasses", "eyewear"),
        "oculos de sol": ("sunglasses", "polarized", "eyewear"),
        "relogio": ("watch", "watches", "wrist"),
        "relogios": ("watch", "watches", "wrist"),
        "brinco": ("earring", "earrings", "stud", "hoop"),
        "brincos": ("earring", "earrings", "stud", "hoop"),
        "colar": ("necklace", "pendant"),
        "bone": ("cap", "hat", "baseball"),
        "chapeu": ("hat", "sun", "fedora"),
        # Colors & Materials
        "preto": ("black",),
        "preta": ("black",),
        "branco": ("white", "ivory", "cream"),
        "branca": ("white", "ivory", "cream"),
        "azul": ("blue", "navy", "indigo"),
        "marinho": ("navy",),
        "verde": ("green", "olive", "emerald"),
        "oliva": ("olive",),
        "esmeralda": ("emerald",),
        "bege": ("beige", "tan", "sand", "cream", "khaki"),
        "caramelo": ("camel", "tan", "brown"),
        "vinho": ("burgundy", "wine", "maroon"),
        "cinza": ("gray", "grey", "charcoal"),
        "chumbo": ("charcoal", "gray"),
        "marrom": ("brown", "tan"),
        "vermelho": ("red",),
        "vermelha": ("red",),
        "rosa": ("pink", "blush", "rose"),
        "creme": ("cream", "ivory"),
        "terracota": ("terracotta", "rust"),
        "couro": ("leather",),
        "camurca": ("suede",),
        "linho": ("linen",),
        "algodao": ("cotton",),
        "la": ("wool",),
        "lona": ("canvas",),
        "trico": ("knit",),
        "cetim": ("satin",),
        "jeans": ("denim", "jeans"),
        # Vibes (precision-scoped: NEVER expand "casual" -> "sneakers")
        "minimalista": ("minimalist", "minimal", "clean", "classic"),
        "minimalist": ("minimalist", "minimal", "clean", "classic"),
        "casual": ("casual", "everyday"),
        "boho": ("boho", "bohemian", "floral", "maxi", "midi"),
        "alfaiataria": ("tailored", "oxford", "blazer", "dress"),
        "tailored": ("tailored", "blazer", "oxford", "dress"),
        "streetwear": ("streetwear", "urban", "oversized"),
        "urbano": ("streetwear", "urban"),
        "retro": ("vintage", "retro"),
        "vintage": ("vintage", "retro"),
        "esportivo": ("athletic", "running", "sport", "active", "training"),
        "esportiva": ("athletic", "running", "sport", "active", "training"),
        "esportivo casual": ("athleisure", "athletic", "running", "active"),
        "social": ("formal", "dress", "button", "oxford", "collared"),
        "elegante": ("elegant", "formal", "evening", "cocktail", "party"),
        "festa": ("party", "evening", "cocktail", "gala", "prom", "formal"),
        "notebook": ("laptop", "computer", "tech"),
        "cintura alta": ("high", "waist", "rise"),
        "classico": ("classic", "timeless"),
        "corte slim": ("slim", "fitted"),
        "modelagem oversized": ("oversized", "relaxed"),
        # Audience
        "feminino": ("women", "womens", "ladies"),
        "feminina": ("women", "womens", "ladies"),
        "mulher": ("women", "womens", "ladies"),
        "masculino": ("men", "mens"),
        "masculina": ("men", "mens"),
        "homem": ("men", "mens"),
        "infantil": ("kids", "child", "children", "youth", "boys", "girls"),
        "bebe": ("baby", "toddler", "infant"),
    }
    for k, vals in curated.items():
        _add(k, vals)

    # Ensure canonical vibe words add only precision vibe expansions (never cross-category)
    for vibe_key, vibe_vals in _VIBE_SEARCH_EXPANSIONS.items():
        lexicon[vibe_key].update(vibe_vals)
    for color_key, color_vals in _COLOR_SEARCH_EXPANSIONS.items():
        lexicon[color_key].update(color_vals)

    return {k: sorted(v) for k, v in lexicon.items() if v}


_LEXICON_CACHE: dict[str, list[str]] | None = None


def _get_lexicon() -> dict[str, list[str]]:
    global _LEXICON_CACHE
    if _LEXICON_CACHE is None:
        _LEXICON_CACHE = build_precision_bilingual_lexicon()
    return _LEXICON_CACHE


# ---------------------------------------------------------------------------
# Query Intent Parser
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class QueryIntent:
    """Structured bilingual fashion query intent extracted without external APIs."""

    raw_query: str
    normalized_query: str
    raw_tokens: tuple[str, ...]
    target_slots: frozenset[str]
    primary_slot: str | None
    color_terms: frozenset[str]
    material_terms: frozenset[str]
    vibe_terms: frozenset[str]
    audience: str | None
    allow_kids: bool
    excluded_l2_keywords: frozenset[str]
    excluded_l3_keywords: frozenset[str]
    excluded_title_keywords: frozenset[str]
    expanded_en_tokens: tuple[str, ...]
    token_groups: tuple[tuple[str, ...], ...]


def parse_fashion_query(query_text: str) -> QueryIntent:
    """Parse a PT-BR or EN fashion query into structured ``QueryIntent``."""
    raw = str(query_text or "").strip()
    raw_toks = tokenize(raw)
    norm_query = " ".join(raw_toks)
    lexicon = _get_lexicon()

    # 1. Extract attributes & audience
    colors: set[str] = set()
    materials: set[str] = set()
    vibes: set[str] = set()
    audience: str | None = None
    allow_kids = False

    for idx, tok in enumerate(raw_toks):
        if tok in _COLOR_ALIASES:
            colors.add(_COLOR_ALIASES[tok])
        if tok in _MATERIAL_ALIASES:
            materials.add(_MATERIAL_ALIASES[tok])
        if tok in _VIBE_ALIASES:
            vibes.add(_VIBE_ALIASES[tok])
        next_tok = raw_toks[idx + 1] if idx + 1 < len(raw_toks) else ""
        is_baby_color = tok == "baby" and next_tok in {"blue", "pink"}
        if tok in _KIDS_TOKENS and not is_baby_color:
            allow_kids = True
            audience = "kids"
        elif tok in _WOMEN_TOKENS and audience is None:
            audience = "women"
        elif tok in _MEN_TOKENS and audience is None:
            audience = "men"

    # 2. Extract target slots (phrase overrides first, then individual tokens)
    target_slots: set[str] = set()
    primary_slot: str | None = None
    override_matched_tokens: set[str] = set()

    tok_set = set(raw_toks)
    for phrase_toks, ov_primary, ov_slots in _PHRASE_SLOT_OVERRIDES:
        if all(pt in tok_set for pt in phrase_toks):
            primary_slot = ov_primary
            target_slots.update(ov_slots)
            override_matched_tokens.update(phrase_toks)

    for tok in raw_toks:
        if tok in _SLOT_TRIGGER_MAP:
            slot_p, sub_slots = _SLOT_TRIGGER_MAP[tok]
            # Avoid letting "oxford" override "shirt", or "jeans"/"denim" override "jacket"
            if tok in override_matched_tokens and primary_slot is not None:
                continue
            target_slots.update(sub_slots)
            if primary_slot is None:
                primary_slot = slot_p
            elif slot_p != primary_slot and tok not in (
                "midi",
                "maxi",
                "chelsea",
                "denim",
                "oxford",
            ):
                # Prefer concrete garment noun over secondary modifier
                if primary_slot == "dress" and slot_p in ("footwear", "bag", "outerwear"):
                    primary_slot = slot_p

    # Special guard: "running" alone without footwear/apparel slot shouldn't exclude sneakers,
    # while "tenis" -> footwear+sneakers; "crossbody" -> bag+crossbody.
    excl_l2: set[str] = set()
    excl_l3: set[str] = set()
    excl_title: set[str] = set()

    if primary_slot in _SLOT_EXCLUSIONS:
        rules = _SLOT_EXCLUSIONS[primary_slot]
        excl_l2.update(rules.get("l2", ()))
        excl_l3.update(rules.get("l3", ()))
        excl_title.update(rules.get("title", ()))

    # Fine-grained sub-slot exclusions:
    # e.g., when user asks for "sneakers"/"tenis", exclude clogs/slippers/flip-flops/heels
    _footwear_other_subs = {
        "clog",
        "clogs",
        "slipper",
        "slippers",
        "boot",
        "boots",
        "sandal",
        "sandals",
        "heel",
        "heels",
    }
    if "sneakers" in target_slots and not (_footwear_other_subs & tok_set):
        excl_l3.update(
            ("clogs & mules", "mules & clogs", "slippers", "flip-flops", "heeled sandals", "pumps")
        )
        excl_title.update(
            (
                "clog",
                "clogs",
                "mule",
                "mules",
                "slipper",
                "slippers",
                "flip-flop",
                "flip-flops",
                "stiletto",
                "high heel",
            )
        )

    # When user specifically asks for "crossbody" or non-backpack bag, exclude backpacks/sackpacks
    if primary_slot == "bag" and "backpack" not in target_slots:
        excl_l2.update(("backpacks", "gym bags"))
        excl_l3.update(("fashion backpacks", "backpacks", "kids' backpacks"))
        excl_title.update(("backpack", "sackpack", "rucksack", "daypack"))

    # When user asks for a formal / dress / oxford shirt, exclude graphic t-shirts & tees
    if (
        primary_slot == "top"
        and "shirt" in target_slots
        and bool(tok_set & {"social", "oxford", "button", "formal"} or (
            "dress" in tok_set and "shirt" in tok_set
        ))
    ):
        excl_l3.update(("t-shirts", "graphic t-shirts", "tees", "tanks & camis"))
        excl_title.update(("t-shirt", "tshirt", "tee", "tees", "tank top"))

    # 3. Build precision-scoped token groups (excluding stopwords)
    meaningful_tokens = [t for t in raw_toks if t not in QUERY_STOPWORDS]
    if not meaningful_tokens:
        meaningful_tokens = list(raw_toks)

    groups: list[tuple[str, ...]] = []
    expanded_all: list[str] = []
    seen_expanded: set[str] = set()

    # Phrase-level lexicon matches
    for pt_phrase, en_list in lexicon.items():
        if " " in pt_phrase and re.search(rf"\b{re.escape(pt_phrase)}\b", norm_query):
            grp = tuple(sorted(set(en_list)))
            if grp:
                groups.append(grp)
                for w in grp:
                    if w not in seen_expanded:
                        seen_expanded.add(w)
                        expanded_all.append(w)

    for tok in meaningful_tokens:
        grp_set: set[str] = {tok, _stem_token(tok)}
        if tok in lexicon:
            grp_set.update(lexicon[tok])
        stem = _stem_token(tok)
        if stem in lexicon:
            grp_set.update(lexicon[stem])
        # Keep group focused and deduplicated
        grp = tuple(sorted(t for t in grp_set if t and t not in QUERY_STOPWORDS))
        if grp:
            groups.append(grp)
            for w in grp:
                if w not in seen_expanded:
                    seen_expanded.add(w)
                    expanded_all.append(w)

    return QueryIntent(
        raw_query=raw,
        normalized_query=norm_query,
        raw_tokens=tuple(raw_toks),
        target_slots=frozenset(target_slots),
        primary_slot=primary_slot,
        color_terms=frozenset(colors),
        material_terms=frozenset(materials),
        vibe_terms=frozenset(vibes),
        audience=audience,
        allow_kids=allow_kids,
        excluded_l2_keywords=frozenset(excl_l2),
        excluded_l3_keywords=frozenset(excl_l3),
        excluded_title_keywords=frozenset(excl_title),
        expanded_en_tokens=tuple(expanded_all),
        token_groups=tuple(groups),
    )


# ---------------------------------------------------------------------------
# Catalog Slot & Attribute Pre-Indexing (Fast Vectorized Scoring)
# ---------------------------------------------------------------------------

_RE_KIDS = re.compile(
    r"\b(?:baby(?!\s+(?:blue|pink)\b)|toddler|infant|newborn|unisex-child|little kid|big kid|"
    r"kids'?|children'?s?|youth|boys'?|girls'?)\b"
)
_RE_WOMEN = re.compile(r"\b(?:women'?s?|womens|ladies|lady|female)\b")
_RE_MEN = re.compile(r"\b(?:men'?s?|mens|male)\b")

_FOOTWEAR_L2 = frozenset({"shoes", "boot shop", "footwear", "kids shoes", "kids shoes union"})
_FOOTWEAR_L3_EXACT = frozenset(
    {
        "sneakers",
        "fashion sneakers",
        "running sneakers",
        "casual sneakers",
        "road running",
        "walking",
        "athletic",
        "fitness & cross-training",
        "basketball",
        "cycling",
        "golf",
        "racquet sports",
        "boots",
        "chelsea",
        "chelsea boots",
        "ankle & bootie",
        "chukka",
        "combat",
        "motorcycle",
        "motorcycle & combat",
        "hiking boots",
        "hiking shoes",
        "hiking & trekking",
        "backpacking boots",
        "rain boots",
        "equestrian sport boots",
        "fire & safety boots",
        "knee-high",
        "mid-calf",
        "over-the-knee",
        "loafers",
        "loafers & slip-ons",
        "flats",
        "pumps",
        "platforms & wedges",
        "heeled sandals",
        "sandals",
        "flip-flops",
        "slippers",
        "clogs & mules",
        "mules & clogs",
        "oxfords",
        "oxford & derby",
        "ballet & dance",
        "dance",
    }
)
_NON_FOOTWEAR_GUARD_RE = re.compile(
    r"\b(?:sock|socks|shoelace|shoelaces|lace|insole|insoles|polish|shoe care|"
    r"shoe horn|shoe tree|earring|earrings|necklace|bracelet|sunglasses|backpack|"
    r"sackpack|wallet|money clip|umbrella|skirt|dress|shirt|hoodie|jacket)\b"
)
_FOOTWEAR_TITLE_RE = re.compile(
    r"\b(?:sneaker|sneakers|shoe|shoes|boot|boots|bootie|booties|loafer|loafers|"
    r"sandal|sandals|clog|clogs|slipper|slippers|heel|heels|pump|pumps|oxford|"
    r"oxfords|moccasin|espadrille|trainer|trainers|running shoe|tennis shoe|slip-on)\b"
)
_SNEAKER_TITLE_RE = re.compile(
    r"\b(?:sneaker|sneakers|trainer|trainers|running|tennis|cross[- ]?train|"
    r"walking shoe|skate shoe|basketball shoe|fashion sneaker|casual sneaker)\b"
)
_CLOG_MULE_SLIPPER_RE = re.compile(
    r"\b(?:clog|clogs|mule|mules|slipper|slippers|flip[- ]?flop|flip[- ]?flops)\b"
)
_BOOT_RE = re.compile(r"\b(?:boot|boots|bootie|booties|chelsea|chukka|combat boot)\b")
_LOAFER_RE = re.compile(r"\b(?:loafer|loafers|moccasin|slip-on|oxford|derby)\b")
_SANDAL_RE = re.compile(r"\b(?:sandal|sandals|flip[- ]?flop|flip[- ]?flops|slide|slides)\b")
_HEEL_RE = re.compile(r"\b(?:heel|heels|pump|pumps|stiletto|wedge|wedges)\b")

_BAG_L2 = frozenset(
    {
        "handbags & wallets",
        "handbags & shoulder bags",
        "backpacks",
        "gym bags",
        "luggage",
        "luggage & travel gear",
    }
)
_BAG_L3 = frozenset(
    {
        "crossbody bags",
        "crossbody bag",
        "shoulder bags",
        "totes",
        "satchels",
        "hobo bags",
        "clutches",
        "evening bags",
        "wristlets",
        "fashion backpacks",
        "messenger bags",
        "backpacks",
        "kids' backpacks",
    }
)
_BAG_TITLE_RE = re.compile(
    r"\b(?:handbag|handbags|crossbody|cross[- ]?body|tote|satchel|purse|shoulder bag|"
    r"messenger bag|backpack|sackpack|rucksack|daypack|clutch|hobo bag|wristlet|duffel|bag)\b"
)
_WALLET_RE = re.compile(r"\b(?:wallet|wallets|money clip|card ?holder|billfold)\b")
_CROSSBODY_RE = re.compile(r"\b(?:crossbody|cross[- ]?body|messenger|sling)\b")
_BACKPACK_RE = re.compile(r"\b(?:backpack|backpacks|sackpack|rucksack|daypack)\b")
_TOTE_RE = re.compile(r"\b(?:tote|totes)\b")
_CLUTCH_RE = re.compile(r"\b(?:clutch|clutches|wristlet|evening bag)\b")
_SHOULDER_BAG_RE = re.compile(r"\b(?:shoulder bag|hobo|satchel)\b")

_DRESS_TITLE_RE = re.compile(
    r"\b(?:dress|dresses|sundress|maxi dress|midi dress|wrap dress|gown|romper|jumpsuit)\b"
)
_DRESS_FALSE_PATTERN = (
    r"\b(?:dress\s+(?:shirts?|pants?|trousers?|chinos?|slacks?|shoes?|boots?|"
    r"oxfords?|loafers?|socks?|belts?|vests?|watches?|hats?|fedoras?|caps?|"
    r"coats?|jackets?|blazers?|tuxedos?))\b"
)
_DRESS_FALSE_RE = re.compile(_DRESS_FALSE_PATTERN)
_DRESS_FALSE_L3_LABELS: frozenset[str] = frozenset(
    {"dress", "dress shirts", "dress pants", "dress shoes", "fedoras"}
)
_DRESS_FALSE_TERMS: tuple[str, ...] = (
    "dress shirt",
    "dress shirts",
    "dress pant",
    "dress pants",
    "dress trouser",
    "dress trousers",
    "dress chino",
    "dress chinos",
    "dress slack",
    "dress slacks",
    "dress shoe",
    "dress shoes",
    "dress boot",
    "dress boots",
    "dress oxford",
    "dress oxfords",
    "dress loafer",
    "dress loafers",
    "dress sock",
    "dress socks",
    "dress belt",
    "dress belts",
    "dress vest",
    "dress vests",
    "dress watch",
    "dress watches",
    "dress hat",
    "dress hats",
    "dress fedora",
    "dress fedoras",
    "dress cap",
    "dress caps",
    "dress coat",
    "dress coats",
    "dress jacket",
    "dress jackets",
    "dress blazer",
    "dress blazers",
    "dress tuxedo",
    "dress tuxedos",
)
_OUTERWEAR_TITLE_RE = re.compile(
    r"\b(?:jacket|jackets|coat|coats|trench|puffer|parka|blazer|windbreaker|anorak|overcoat)\b"
)
_TOP_TITLE_RE = re.compile(
    r"\b(?:shirt|shirts|t-shirt|tshirt|tee|tees|blouse|tunic|sweater|pullover|hoodie|sweatshirt|tank|camisole|polo|cardigan)\b"
)
_BOTTOM_TITLE_RE = re.compile(
    r"\b(?:jeans|pants|trousers|skirt|skirts|shorts|legging|leggings|sweatpants|joggers|chinos|slacks)\b"
)
_JEWELRY_RE = re.compile(
    r"\b(?:earring|earrings|necklace|bracelet|pendant|brooch|anklet|"
    r"stud earrings?|hoop earrings?|jewelry)\b"
)
_WATCH_RE = re.compile(r"\b(?:watch|watches|wrist watch|smartwatch|timepiece)\b")
_SUNGLASSES_RE = re.compile(r"\b(?:sunglasses|sunglass|eyewear)\b")
_BELT_RE = re.compile(r"\b(?:belt|belts)\b")
_HAT_RE = re.compile(r"\b(?:hat|hats|cap|caps|beanie|beanies|fedora|skullie|skullies)\b")
_EXCLUDED_NON_OUTFIT_RE = re.compile(
    r"\b(?:underwear|briefs|panties|bra|bras|lingerie|sock|socks|hosiery|"
    r"nightgown|sleepshirt|pajama|shoe care|shoe polish|shoelace|shoelaces|"
    r"insole|insoles|shoe horn|shoe tree|costume|umbrella)\b"
)


@dataclass(frozen=True)
class QueryMatchDetails:
    """Detailed per-item lexical + intent alignment breakdown for a query."""

    intent: QueryIntent
    lexical_scores: np.ndarray
    alignment_scores: np.ndarray
    total_scores: np.ndarray
    slot_match_mask: np.ndarray
    excluded_mask: np.ndarray
    kids_mask: np.ndarray
    has_lexical_match: bool


class CatalogQueryIndex:
    """Fast inverted-index field-weighted BM25 + bilingual intent scorer over ``catalog_df``.

    Field weights:
    - ``title``: 1.0
    - ``category_l3``: 1.4
    - ``category_l2``: 0.9 (with composite-L2 guard excluding ``Clothing, Shoes & Jewelry`` etc.)
    - ``brand``: 0.5
    """

    FIELD_WEIGHTS: dict[str, float] = {
        "title": 1.0,
        "category_l3": 1.4,
        "category_l2": 0.9,
        "brand": 0.5,
    }

    def __init__(self, catalog_df: pd.DataFrame) -> None:
        self.num_items = len(catalog_df)
        self._lexicon = _get_lexicon()

        # Inverted postings: token -> np.ndarray(int32) of matching item_idxs
        title_postings_tmp: dict[str, list[int]] = defaultdict(list)
        l3_postings_tmp: dict[str, list[int]] = defaultdict(list)
        l2_postings_tmp: dict[str, list[int]] = defaultdict(list)
        brand_postings_tmp: dict[str, list[int]] = defaultdict(list)
        all_postings_tmp: dict[str, set[int]] = defaultdict(set)

        title_lens = np.ones(self.num_items, dtype=np.float32)

        # Precompute item metadata & slot masks
        self._slot_masks: dict[str, np.ndarray] = {
            slot: np.zeros(self.num_items, dtype=bool)
            for slot in (
                "footwear",
                "sneakers",
                "boots",
                "clogs",
                "sandals",
                "slippers",
                "loafers",
                "heels",
                "bag",
                "crossbody",
                "backpack",
                "tote",
                "clutch",
                "shoulder_bag",
                "wallet",
                "dress",
                "dress_false",
                "outerwear",
                "top",
                "bottom",
                "skirt",
                "pants",
                "jeans",
                "shorts",
                "leggings",
                "jacket",
                "coat",
                "shirt",
                "hoodie",
                "jewelry",
                "watch",
                "sunglasses",
                "belt",
                "hat",
                "accessory",
                "kids",
                "women",
                "men",
                "excluded_non_clothing",
            )
        }
        self._l2_lower: list[str] = []
        self._l3_lower: list[str] = []
        self._title_lower: list[str] = []

        for idx, row in enumerate(catalog_df.itertuples(index=False)):
            title_raw = str(row.title or "")
            brand_raw = str(row.brand or "")
            l2_raw = str(row.category_l2 or "")
            l3_raw = str(row.category_l3 or "")

            title_low = strip_accents(title_raw.lower())
            l2_low = strip_accents(l2_raw.lower()).strip()
            l3_low = strip_accents(l3_raw.lower()).strip()
            self._title_lower.append(title_low)
            self._l2_lower.append(l2_low)
            self._l3_lower.append(l3_low)

            t_toks = tokenize(title_raw)
            title_lens[idx] = float(max(1, len(t_toks)))
            t_set = set(t_toks) | {_stem_token(t) for t in t_toks}
            for tok in t_set:
                title_postings_tmp[tok].append(idx)
                all_postings_tmp[tok].add(idx)

            l3_toks = tokenize(l3_raw)
            l3_set = set(l3_toks) | {_stem_token(t) for t in l3_toks}
            if l3_low in _DRESS_FALSE_L3_LABELS:
                l3_set.discard("dress")
            for tok in l3_set:
                l3_postings_tmp[tok].append(idx)
                all_postings_tmp[tok].add(idx)

            # Composite-L2 Guard: exclude ambiguous composite L2 labels from L2 lexical index
            is_composite_l2 = l2_low in COMPOSITE_L2_LABELS
            if not is_composite_l2:
                l2_toks = tokenize(l2_raw)
                l2_set = set(l2_toks) | {_stem_token(t) for t in l2_toks}
                for tok in l2_set:
                    l2_postings_tmp[tok].append(idx)
                    all_postings_tmp[tok].add(idx)

            b_toks = tokenize(brand_raw)
            b_set = set(b_toks) | {_stem_token(t) for t in b_toks}
            for tok in b_set:
                brand_postings_tmp[tok].append(idx)
                all_postings_tmp[tok].add(idx)

            # ---- Slot & Audience Classification ----
            combined_text = f"{title_low} | {l3_low}"

            is_kids = (
                l2_low
                in {
                    "baby",
                    "baby boys",
                    "baby girls",
                    "boys",
                    "girls",
                    "kids jeans",
                    "kids shoes",
                    "kids shoes union",
                    "kids' clothing",
                    "toddler test",
                    "school uniforms",
                }
                or bool(_RE_KIDS.search(combined_text))
            )
            if is_kids:
                self._slot_masks["kids"][idx] = True

            if l2_low == "women" or _RE_WOMEN.search(combined_text):
                self._slot_masks["women"][idx] = True
            if l2_low == "men" or _RE_MEN.search(combined_text):
                self._slot_masks["men"][idx] = True

            is_wallet = l3_low == "wallets" or bool(_WALLET_RE.search(title_low))
            if is_wallet:
                self._slot_masks["wallet"][idx] = True
                self._slot_masks["accessory"][idx] = True

            _jewelry_l3s = {
                "stud",
                "hoop",
                "drop & dangle",
                "pendant necklaces",
                "diamonds",
                "gemstones",
            }
            is_jewelry = (
                l2_low == "jewelry" or l3_low in _jewelry_l3s
            ) or bool(_JEWELRY_RE.search(title_low))
            if is_jewelry:
                self._slot_masks["jewelry"][idx] = True

            is_watch = (
                l2_low == "watches"
                or l3_low == "wrist watches"
                or bool(_WATCH_RE.search(title_low))
            )
            if is_watch:
                self._slot_masks["watch"][idx] = True

            is_sunglasses = l3_low == "sunglasses" or bool(_SUNGLASSES_RE.search(title_low))
            if is_sunglasses:
                self._slot_masks["sunglasses"][idx] = True
                self._slot_masks["accessory"][idx] = True

            is_belt = l3_low in {"belts", "leather belt"} or bool(_BELT_RE.search(title_low))
            if is_belt:
                self._slot_masks["belt"][idx] = True
                self._slot_masks["accessory"][idx] = True

            is_hat = l3_low in {"skullies & beanies", "baseball caps", "sun hats"} or bool(
                _HAT_RE.search(title_low)
            )
            if is_hat:
                self._slot_masks["hat"][idx] = True
                self._slot_masks["accessory"][idx] = True

            if _EXCLUDED_NON_OUTFIT_RE.search(combined_text) or l2_low in {
                "shoe care & accessories",
                "costumes & accessories",
                "umbrellas",
            }:
                self._slot_masks["excluded_non_clothing"][idx] = True

            # Footwear (guard against socks, shoe care, jewelry, bags, clothes)
            is_footwear_l2 = l2_low in _FOOTWEAR_L2
            is_footwear_l3 = l3_low in _FOOTWEAR_L3_EXACT
            is_footwear_title = bool(_FOOTWEAR_TITLE_RE.search(title_low)) and not bool(
                _NON_FOOTWEAR_GUARD_RE.search(title_low)
            )
            _non_fw_l2 = {"shoe care & accessories", "shoe, jewelry & watch accessories"}
            if (is_footwear_l2 or is_footwear_l3 or is_footwear_title) and not (
                is_jewelry or is_watch or is_wallet or l2_low in _non_fw_l2
            ):
                self._slot_masks["footwear"][idx] = True
                _clog_l3s = {"clogs & mules", "mules & clogs", "slippers", "flip-flops"}
                is_clog = l3_low in _clog_l3s or bool(
                    _CLOG_MULE_SLIPPER_RE.search(combined_text)
                )
                if (
                    "clog" in combined_text
                    or "mule" in combined_text
                    or l3_low in {"clogs & mules", "mules & clogs"}
                ):
                    self._slot_masks["clogs"][idx] = True
                if "slipper" in combined_text or l3_low == "slippers":
                    self._slot_masks["slippers"][idx] = True
                if _SANDAL_RE.search(combined_text) or l3_low in {
                    "sandals",
                    "flip-flops",
                    "heeled sandals",
                }:
                    self._slot_masks["sandals"][idx] = True
                if (
                    _BOOT_RE.search(combined_text)
                    or "boot" in l3_low
                    or l3_low in {"chelsea", "ankle & bootie", "chukka", "combat"}
                ):
                    self._slot_masks["boots"][idx] = True
                if _LOAFER_RE.search(combined_text) or l3_low in {
                    "loafers",
                    "loafers & slip-ons",
                    "oxfords",
                    "oxford & derby",
                }:
                    self._slot_masks["loafers"][idx] = True
                if _HEEL_RE.search(combined_text) or l3_low in {
                    "pumps",
                    "heeled sandals",
                    "platforms & wedges",
                }:
                    self._slot_masks["heels"][idx] = True
                _sneaker_l3s = {
                    "sneakers",
                    "fashion sneakers",
                    "running sneakers",
                    "casual sneakers",
                    "road running",
                    "walking",
                    "athletic",
                    "fitness & cross-training",
                }
                if (
                    (l3_low in _sneaker_l3s or _SNEAKER_TITLE_RE.search(title_low))
                    and not is_clog
                    and not self._slot_masks["boots"][idx]
                    and not self._slot_masks["heels"][idx]
                ):
                    self._slot_masks["sneakers"][idx] = True

            # Bags (excluding wallets unless also bag/handbag)
            is_bag_l2 = l2_low in _BAG_L2
            is_bag_l3 = l3_low in _BAG_L3
            is_bag_title = bool(_BAG_TITLE_RE.search(title_low))
            if (is_bag_l2 or is_bag_l3 or is_bag_title) and not (
                is_wallet and not is_bag_title and not is_bag_l3
            ):
                _bag_words = ("crossbody", "purse", "handbag", "tote")
                if not is_wallet or any(w in title_low for w in _bag_words):
                    self._slot_masks["bag"][idx] = True
                    if _CROSSBODY_RE.search(combined_text) or l3_low in {
                        "crossbody bags",
                        "crossbody bag",
                        "messenger bags",
                    }:
                        self._slot_masks["crossbody"][idx] = True
                    if (
                        _BACKPACK_RE.search(combined_text)
                        or l3_low in {"fashion backpacks", "backpacks", "kids' backpacks"}
                        or l2_low in {"backpacks", "gym bags"}
                    ):
                        self._slot_masks["backpack"][idx] = True
                    if _TOTE_RE.search(combined_text) or l3_low == "totes":
                        self._slot_masks["tote"][idx] = True
                    if _CLUTCH_RE.search(combined_text) or l3_low in {
                        "clutches",
                        "evening bags",
                        "wristlets",
                    }:
                        self._slot_masks["clutch"][idx] = True
                    if _SHOULDER_BAG_RE.search(combined_text) or l3_low in {
                        "shoulder bags",
                        "hobo bags",
                        "satchels",
                    }:
                        self._slot_masks["shoulder_bag"][idx] = True

            # Dresses (guard against Skirts/Bottoms/Tops & menswear Dress Shirts/Pants/Fedoras)
            is_dress_false = bool(_DRESS_FALSE_RE.search(title_low)) or (
                l3_low in _DRESS_FALSE_L3_LABELS
            )
            if is_dress_false:
                self._slot_masks["dress_false"][idx] = True

            _non_dress_l3 = {
                "skirts",
                "pants",
                "jeans",
                "shorts",
                "leggings",
                "sweatpants",
                "active shorts",
                "running leggings",
                "training shorts",
                "t-shirts",
                "blouses & button-down shirts",
                "casual button-down shirts",
                "wallets",
                "socks",
                "athletic socks",
                *_DRESS_FALSE_L3_LABELS,
            }
            if not is_dress_false and (
                l2_low == "dresses"
                or l3_low in {"dresses", "midi dress", "maxi dress", "wrap dress"}
                or (
                    l3_low not in _non_dress_l3
                    and not is_hat
                    and bool(_DRESS_TITLE_RE.search(title_low))
                )
            ):
                self._slot_masks["dress"][idx] = True

            # Outerwear
            _outerwear_l3s = {
                "denim jacket",
                "leather jacket",
                "trench coat",
                "puffer jacket",
                "jackets",
                "coats",
            }
            if (
                l2_low == "outerwear"
                or l3_low in _outerwear_l3s
                or bool(_OUTERWEAR_TITLE_RE.search(title_low))
            ):
                self._slot_masks["outerwear"][idx] = True
                if (
                    "jacket" in combined_text
                    or "blazer" in combined_text
                    or "puffer" in combined_text
                ):
                    self._slot_masks["jacket"][idx] = True
                if "coat" in combined_text or "trench" in combined_text or "parka" in combined_text:
                    self._slot_masks["coat"][idx] = True

            # Tops
            _top_l3s = {
                "t-shirts",
                "blouses & button-down shirts",
                "casual button-down shirts",
                "tanks & camis",
                "fashion hoodies & sweatshirts",
                "pullovers",
                "cardigans",
                "tunics",
                "oxford shirt",
                "oversized hoodie",
                "linen shirt",
            }
            if l2_low == "tops" or l3_low in _top_l3s or bool(_TOP_TITLE_RE.search(title_low)):
                self._slot_masks["top"][idx] = True
                if "hoodie" in combined_text or "sweatshirt" in combined_text:
                    self._slot_masks["hoodie"][idx] = True
                if "shirt" in combined_text or "blouse" in combined_text or "tee" in combined_text:
                    self._slot_masks["shirt"][idx] = True

            # Bottoms
            _bottom_l3s = {
                "jeans",
                "pants",
                "leggings",
                "active shorts",
                "sweatpants",
                "bottoms",
                "skirts",
                "running leggings",
                "training shorts",
            }
            if (
                l3_low in _bottom_l3s
                or bool(_BOTTOM_TITLE_RE.search(title_low))
            ):
                self._slot_masks["bottom"][idx] = True
                if "skirt" in combined_text:
                    self._slot_masks["skirt"][idx] = True
                if "jeans" in combined_text:
                    self._slot_masks["jeans"][idx] = True
                if "shorts" in combined_text:
                    self._slot_masks["shorts"][idx] = True
                if "legging" in combined_text:
                    self._slot_masks["leggings"][idx] = True
                if (
                    "pants" in combined_text
                    or "trouser" in combined_text
                    or "sweatpants" in combined_text
                ):
                    self._slot_masks["pants"][idx] = True

            if (
                l2_low == "accessories"
                or (l2_low == "clothing, shoes & jewelry" and "accessories" in l3_low)
                or is_belt
                or is_hat
                or is_sunglasses
                or is_wallet
            ):
                self._slot_masks["accessory"][idx] = True

        # Convert postings lists to sorted numpy arrays and precompute IDF
        self._title_postings: dict[str, np.ndarray] = {
            k: np.asarray(v, dtype=np.int32) for k, v in title_postings_tmp.items()
        }
        self._l3_postings: dict[str, np.ndarray] = {
            k: np.asarray(v, dtype=np.int32) for k, v in l3_postings_tmp.items()
        }
        self._l2_postings: dict[str, np.ndarray] = {
            k: np.asarray(v, dtype=np.int32) for k, v in l2_postings_tmp.items()
        }
        self._brand_postings: dict[str, np.ndarray] = {
            k: np.asarray(v, dtype=np.int32) for k, v in brand_postings_tmp.items()
        }

        n_docs = max(1, self.num_items)
        self._idf: dict[str, float] = {
            tok: math.log((n_docs + 1.0) / (len(doc_set) + 1.0)) + 1.0
            for tok, doc_set in all_postings_tmp.items()
        }
        avg_title_len = float(np.mean(title_lens)) if self.num_items > 0 else 1.0
        # Gentle BM25-style title length normalization factor
        k1 = 1.2
        b = 0.45
        self._title_len_norm = (
            (k1 + 1.0)
            / (k1 * (1.0 - b + b * (title_lens / max(avg_title_len, 1.0))) + 1.0)
        ).astype(np.float32)

    def parse_query(self, query_text: str) -> QueryIntent:
        """Parse a query string into ``QueryIntent``."""
        return parse_fashion_query(query_text)

    def _accumulate_group_field(
        self,
        group: Sequence[str],
        postings: dict[str, np.ndarray],
        weight: float,
        out_buf: np.ndarray,
        apply_title_norm: bool = False,
    ) -> np.ndarray:
        """Compute max IDF hit per item across tokens in ``group`` for one field."""
        best = np.zeros(self.num_items, dtype=np.float32)
        any_hit = False
        for tok in group:
            arr = postings.get(tok)
            if arr is None or len(arr) == 0:
                continue
            any_hit = True
            idf = float(self._idf.get(tok, 1.0)) * weight
            if apply_title_norm:
                vals = idf * self._title_len_norm[arr]
                np.maximum.at(best, arr, vals)
            else:
                best[arr] = np.maximum(best[arr], idf)
        if any_hit:
            out_buf += best
        return best

    def score_details(self, query_text: str) -> QueryMatchDetails:
        """Score every catalog item with field-weighted lexical BM25 and intent alignment."""
        intent = parse_fashion_query(query_text)
        n = self.num_items
        if n == 0 or not intent.token_groups:
            zeros = np.zeros(n, dtype=np.float32)
            false_mask = np.zeros(n, dtype=bool)
            return QueryMatchDetails(
                intent=intent,
                lexical_scores=zeros,
                alignment_scores=zeros.copy(),
                total_scores=zeros.copy(),
                slot_match_mask=false_mask,
                excluded_mask=false_mask.copy(),
                kids_mask=self._slot_masks["kids"].copy(),
                has_lexical_match=False,
            )

        w_title = self.FIELD_WEIGHTS["title"]
        w_l3 = self.FIELD_WEIGHTS["category_l3"]
        w_l2 = self.FIELD_WEIGHTS["category_l2"]
        w_brand = self.FIELD_WEIGHTS["brand"]

        raw_lex = np.zeros(n, dtype=np.float32)
        matched_group_counts = np.zeros(n, dtype=np.float32)

        for grp in intent.token_groups:
            grp_score = np.zeros(n, dtype=np.float32)
            self._accumulate_group_field(
                grp, self._title_postings, w_title, grp_score, apply_title_norm=True
            )
            self._accumulate_group_field(grp, self._l3_postings, w_l3, grp_score)
            self._accumulate_group_field(grp, self._l2_postings, w_l2, grp_score)
            self._accumulate_group_field(grp, self._brand_postings, w_brand, grp_score)
            hit_mask = grp_score > 0.0
            if np.any(hit_mask):
                raw_lex += grp_score
                matched_group_counts[hit_mask] += 1.0

        n_groups = float(max(1, len(intent.token_groups)))
        coverage = matched_group_counts / n_groups
        # Coverage-weighted lexical score (rewards matching multiple query aspects cleanly)
        lexical_scores = (raw_lex * (0.45 + 0.55 * coverage)).astype(np.float32)
        has_lexical_match = bool(np.any(lexical_scores > 0.0))

        # ---- Slot Alignment & Mismatch Penalties ----
        alignment = np.zeros(n, dtype=np.float32)
        slot_match_mask = np.ones(n, dtype=bool)
        excluded_mask = np.zeros(n, dtype=bool)

        if intent.primary_slot is not None and intent.primary_slot in self._slot_masks:
            p_mask = self._slot_masks[intent.primary_slot]
            slot_match_mask = p_mask.copy()
            alignment[p_mask] += 2.2
            alignment[~p_mask] -= 2.6

            # Fine-grained sub-slot specificity (e.g. sneakers vs clogs, crossbody vs backpack)
            sub_slots = intent.target_slots - {intent.primary_slot}
            for sub in sub_slots:
                if sub in self._slot_masks:
                    s_mask = self._slot_masks[sub]
                    alignment[s_mask] += 1.1
                    # If primary slot matches, gently penalize wrong sub-slots when explicit
                    if sub == "sneakers":
                        wrong_sub = p_mask & (
                            self._slot_masks["clogs"] | self._slot_masks["slippers"]
                        )
                        alignment[wrong_sub] -= 2.4
                        excluded_mask |= wrong_sub
                    elif sub == "crossbody":
                        wrong_sub = self._slot_masks["backpack"]
                        alignment[wrong_sub] -= 2.6
                        excluded_mask |= wrong_sub

            # Hard exclusions based on primary slot rules
            if intent.primary_slot == "footwear":
                bad = (
                    self._slot_masks["bag"]
                    | self._slot_masks["jewelry"]
                    | self._slot_masks["watch"]
                    | self._slot_masks["sunglasses"]
                    | self._slot_masks["wallet"]
                    | self._slot_masks["excluded_non_clothing"]
                )
                alignment[bad] -= 3.2
                excluded_mask |= bad
            elif intent.primary_slot == "bag":
                bad = (
                    self._slot_masks["wallet"]
                    | self._slot_masks["footwear"]
                    | self._slot_masks["jewelry"]
                    | self._slot_masks["sunglasses"]
                )
                if "backpack" not in intent.target_slots:
                    bad = bad | self._slot_masks["backpack"]
                alignment[bad] -= 3.2
                excluded_mask |= bad
            elif intent.primary_slot == "dress":
                bad = (
                    self._slot_masks["footwear"]
                    | self._slot_masks["jewelry"]
                    | self._slot_masks["watch"]
                    | self._slot_masks["sunglasses"]
                    | self._slot_masks["wallet"]
                    | self._slot_masks["backpack"]
                    | self._slot_masks["dress_false"]
                    | self._slot_masks["hat"]
                    | self._slot_masks["accessory"]
                    | (self._slot_masks["shirt"] & ~self._slot_masks["dress"])
                    | (self._slot_masks["pants"] & ~self._slot_masks["dress"])
                    | (self._slot_masks["skirt"] & ~self._slot_masks["dress"])
                )
                alignment[bad] -= 3.2
                excluded_mask |= bad
            elif intent.primary_slot in {"outerwear", "top", "bottom"}:
                bad = (
                    self._slot_masks["footwear"]
                    | self._slot_masks["jewelry"]
                    | self._slot_masks["watch"]
                    | self._slot_masks["sunglasses"]
                    | self._slot_masks["wallet"]
                    | self._slot_masks["backpack"]
                )
                if intent.primary_slot == "top" and (
                    "t-shirt" in intent.excluded_title_keywords
                ):
                    tee_bad = np.zeros(n, dtype=bool)
                    for tok in ("tee", "tshirt", "tshirts"):
                        arr = self._title_postings.get(tok)
                        if arr is not None:
                            tee_bad[arr] = True
                    arr_l3 = self._l3_postings.get("t")
                    arr_sh = self._l3_postings.get("shirt")
                    if arr_l3 is not None and arr_sh is not None:
                        tee_l3 = np.zeros(n, dtype=bool)
                        tee_l3[arr_l3] = True
                        sh_l3 = np.zeros(n, dtype=bool)
                        sh_l3[arr_sh] = True
                        tee_bad |= tee_l3 & sh_l3
                    btn_arr = self._title_postings.get("button")
                    if btn_arr is not None:
                        tee_bad[btn_arr] = False
                    bad = bad | tee_bad
                alignment[bad] -= 2.5
                excluded_mask |= bad

        # ---- Attribute Alignment (Color, Material, Vibe) ----
        for color in intent.color_terms:
            exp_toks = _COLOR_SEARCH_EXPANSIONS.get(color, (color,))
            c_mask = np.zeros(n, dtype=bool)
            for t in exp_toks:
                arr = self._title_postings.get(t)
                if arr is not None:
                    c_mask[arr] = True
            alignment[c_mask] += 0.90

        for mat in intent.material_terms:
            m_mask = np.zeros(n, dtype=bool)
            arr = self._title_postings.get(mat)
            if arr is not None:
                m_mask[arr] = True
            arr_l3 = self._l3_postings.get(mat)
            if arr_l3 is not None:
                m_mask[arr_l3] = True
            alignment[m_mask] += 0.75

        for vibe in intent.vibe_terms:
            exp_toks = _VIBE_SEARCH_EXPANSIONS.get(vibe, (vibe,))
            v_mask = np.zeros(n, dtype=bool)
            for t in exp_toks:
                for post_map in (self._title_postings, self._l3_postings):
                    arr = post_map.get(t)
                    if arr is not None:
                        v_mask[arr] = True
            alignment[v_mask] += 0.45

        # ---- Audience & Adult-by-Default Guard ----
        kids_mask = self._slot_masks["kids"]
        if not intent.allow_kids:
            alignment[kids_mask] -= 2.4
        else:
            alignment[kids_mask] += 1.5

        if intent.audience == "women":
            alignment[self._slot_masks["women"]] += 0.6
            alignment[self._slot_masks["men"] & ~self._slot_masks["women"]] -= 1.2
        elif intent.audience == "men":
            alignment[self._slot_masks["men"]] += 0.6
            alignment[self._slot_masks["women"] & ~self._slot_masks["men"]] -= 1.2

        # Combine normalized lexical + alignment
        max_lex = float(np.max(lexical_scores)) if has_lexical_match else 0.0
        lex_norm = (lexical_scores / max(max_lex, 1e-6)) * 3.0 if max_lex > 0.0 else lexical_scores
        total_scores = (lex_norm + alignment).astype(np.float32)

        return QueryMatchDetails(
            intent=intent,
            lexical_scores=lexical_scores,
            alignment_scores=alignment,
            total_scores=total_scores,
            slot_match_mask=slot_match_mask,
            excluded_mask=excluded_mask,
            kids_mask=kids_mask,
            has_lexical_match=has_lexical_match,
        )

    def score_all(self, query_text: str) -> np.ndarray:
        """Return combined field-weighted lexical + intent alignment score for all items."""
        return self.score_details(query_text).total_scores

    def score_candidates(
        self, query_text: str, item_idxs: np.ndarray | Sequence[int]
    ) -> np.ndarray:
        """Score a candidate subset of item indices."""
        idxs = np.asarray(item_idxs, dtype=np.int64)
        if len(idxs) == 0:
            return np.empty(0, dtype=np.float32)
        return self.score_all(query_text)[idxs]

    def search(
        self,
        query_text: str,
        top_k: int = 50,
        exclude_items: set[int] | frozenset[int] | Sequence[int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, QueryIntent]:
        """Return top-K ``(item_idxs, scores, intent)`` matching ``query_text``."""
        details = self.score_details(query_text)
        scores = details.total_scores.astype(np.float64, copy=True)
        if exclude_items:
            excl = np.fromiter(
                (int(i) for i in exclude_items if 0 <= int(i) < self.num_items),
                dtype=np.int64,
            )
            if len(excl) > 0:
                scores[excl] = -np.inf

        valid = np.flatnonzero(np.isfinite(scores))
        if len(valid) == 0 or top_k <= 0:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32), details.intent

        k = min(int(top_k), len(valid))
        order = np.argsort(-scores[valid], kind="stable")[:k]
        top_idxs = valid[order].astype(np.int64)
        return top_idxs, scores[top_idxs].astype(np.float32), details.intent

    def encode_text_centroid(
        self,
        query_text: str,
        item_txt_emb: np.ndarray,
        top_k: int = 20,
        temperature: float = 0.70,
    ) -> tuple[np.ndarray, bool]:
        """Build an L2-normalized query vector from ``item_txt_emb`` using softmax-tempered weights.

        Never uses ``score ** 3`` outlier collapse and restricts centroid anchors to
        category/non-excluded hits whenever slot-consistent items exist.
        """
        details = self.score_details(query_text)
        if not details.has_lexical_match:
            fallback = l2_normalize(item_txt_emb.mean(axis=0))
            return fallback, False

        scores = details.total_scores
        candidate_mask = details.lexical_scores > 0.0
        # Prefer slot-consistent, non-excluded, adult items as centroid anchors
        pure_mask = candidate_mask & details.slot_match_mask & (~details.excluded_mask)
        if not details.intent.allow_kids:
            pure_adult = pure_mask & (~details.kids_mask)
            if np.any(pure_adult):
                pure_mask = pure_adult
        if np.any(pure_mask):
            candidate_mask = pure_mask

        pos_idxs = np.flatnonzero(candidate_mask)
        if len(pos_idxs) == 0:
            fallback = l2_normalize(item_txt_emb.mean(axis=0))
            return fallback, False

        k = min(int(top_k), len(pos_idxs))
        top_order = pos_idxs[np.argsort(-scores[pos_idxs], kind="stable")[:k]]
        top_s = scores[top_order].astype(np.float64)
        temp = max(float(temperature), 1e-3)
        scaled = (top_s - np.max(top_s)) / temp
        weights = np.exp(scaled).astype(np.float32)
        centroid = (item_txt_emb[top_order] * weights[:, None]).sum(axis=0)
        return l2_normalize(centroid), True


# ---------------------------------------------------------------------------
# Stage 2 Query-Aware Reranking & Truthful FeatureContribution Attribution
# ---------------------------------------------------------------------------


def score_stage2_with_query(
    features_df: pd.DataFrame,
    stage1_scores: np.ndarray,
    cand_idxs: np.ndarray,
    query_text: str,
    query_index: CatalogQueryIndex,
    history_len: int,
    booster: Any | None = None,
    top_contrib_k: int = 3,
    match_details: QueryMatchDetails | None = None,
) -> tuple[np.ndarray, list[list[FeatureContribution]]]:
    """Compute query-aware Stage 2 scores and truthful ``RERANKER_FEATURE_NAMES`` drivers.

    - When ``history_len == 0`` and ``query_text`` is non-empty, prevents raw popularity
      (``rating_count_s1_log``) from hijacking cold-start search while retaining bounded
      Bayesian quality tie-breaking.
    - When ``history_len > 0`` and ``query_text`` is non-empty, fuses calibrated LightGBM
      predictions with query-intent alignment so click history refines style/price within
      the queried category.
    """
    n_cand = len(cand_idxs)
    if n_cand == 0:
        return np.empty(0, dtype=np.float32), []

    details = match_details or query_index.score_details(query_text)
    align_cand = details.alignment_scores[cand_idxs].astype(np.float64)
    lex_cand = details.lexical_scores[cand_idxs].astype(np.float64)
    max_lex = float(np.max(details.lexical_scores)) if details.has_lexical_match else 0.0
    lex_norm = (
        (lex_cand / max(max_lex, 1e-6))
        if max_lex > 0.0
        else np.zeros(n_cand, dtype=np.float64)
    )

    # Normalize query alignment into a bounded, decisive range [-3.5, +2.5]
    query_alignment = np.clip(0.65 * align_cand + 0.90 * lex_norm, -3.8, 3.0)

    s1 = features_df["stage1_score"].to_numpy(dtype=np.float64)
    sim_txt = features_df["sim_txt_uvec"].to_numpy(dtype=np.float64)
    sim_img = features_df["sim_img_uvec"].to_numpy(dtype=np.float64)
    bayes_r = features_df["bayes_rating_s1"].to_numpy(dtype=np.float64)
    pop_log = features_df["rating_count_s1_log"].to_numpy(dtype=np.float64)

    safe_bayes = np.where(np.isfinite(bayes_r), bayes_r, 4.0)
    safe_pop = np.where(np.isfinite(pop_log), pop_log, 0.0)
    safe_s1 = np.where(np.isfinite(s1), s1, stage1_scores.astype(np.float64))
    safe_txt = np.where(np.isfinite(sim_txt), sim_txt, 0.0)
    safe_img = np.where(np.isfinite(sim_img), sim_img, 0.0)

    # Strictly bounded quality & popularity tie-breaker (max total swing <= ~0.11)
    term_bayes = 0.07 * np.clip(safe_bayes - 4.0, -1.0, 1.0)
    term_pop = 0.04 * np.clip(safe_pop / 5.0, 0.0, 1.0)

    feat_names = tuple(features_df.columns.tolist())
    feat_values = features_df.to_numpy(dtype=np.float64)
    name_to_col = {name: i for i, name in enumerate(feat_names)}

    if history_len == 0 or booster is None:
        term_stage1 = 1.25 * safe_s1 + 0.65 * query_alignment
        term_txt = 0.45 * safe_txt + 0.35 * query_alignment
        term_img = 0.25 * safe_img
        stage2_scores = (
            term_stage1 + term_txt + term_img + term_bayes + term_pop
        ).astype(np.float32)

        # Center each active term relative to candidate batch mean for truthful FeatureContributions
        driver_terms: list[tuple[str, np.ndarray]] = [
            ("stage1_score", term_stage1 - float(np.mean(term_stage1))),
            ("sim_txt_uvec", term_txt - float(np.mean(term_txt))),
            ("sim_img_uvec", term_img - float(np.mean(term_img))),
            ("bayes_rating_s1", term_bayes - float(np.mean(term_bayes))),
            ("rating_count_s1_log", term_pop - float(np.mean(term_pop))),
        ]
        per_item_contribs: list[list[FeatureContribution]] = []
        for row_idx in range(n_cand):
            scored_drivers = sorted(
                driver_terms,
                key=lambda pair: abs(float(pair[1][row_idx])),
                reverse=True,
            )[:top_contrib_k]
            row_items: list[FeatureContribution] = []
            for fname, delta_arr in scored_drivers:
                col_idx = name_to_col[fname]
                raw_val = float(feat_values[row_idx, col_idx])
                clean_val: float | None = None if not np.isfinite(raw_val) else raw_val
                row_items.append(
                    FeatureContribution(
                        feature_name=fname,
                        value=clean_val,
                        shap_value=float(delta_arr[row_idx]),
                    )
                )
            per_item_contribs.append(row_items)
        return stage2_scores, per_item_contribs

    # history_len > 0 and booster is not None: fuse TreeSHAP LightGBM with query alignment
    raw_contribs = booster.predict(features_df, pred_contrib=True)
    contribs = np.asarray(raw_contribs, dtype=np.float64)
    lgbm_scores = contribs.sum(axis=1)
    # Bounded personalized signal so click history refines style/price without leaving category
    lgbm_centered = lgbm_scores - float(np.mean(lgbm_scores))
    lgbm_std = float(np.std(lgbm_centered))
    lgbm_norm = np.tanh(lgbm_centered / max(lgbm_std, 0.5))
    personal_term = 0.40 * lgbm_norm

    term_stage1_delta = 1.00 * safe_s1 + 0.70 * query_alignment
    term_txt_delta = 0.35 * query_alignment + 0.25 * safe_txt
    stage2_scores = (
        personal_term + term_stage1_delta + term_txt_delta + term_bayes
    ).astype(np.float32)

    feat_contribs = contribs[:, : len(feat_names)].copy()
    # Fold query-alignment deltas truthfully into stage1_score & sim_txt_uvec columns
    s1_col = name_to_col["stage1_score"]
    txt_col = name_to_col["sim_txt_uvec"]
    scale_factor = 0.40 / max(lgbm_std, 0.5)
    feat_contribs = feat_contribs * scale_factor
    feat_contribs[:, s1_col] += term_stage1_delta - float(np.mean(term_stage1_delta))
    feat_contribs[:, txt_col] += term_txt_delta - float(np.mean(term_txt_delta))

    per_item_contribs = []
    for row_idx in range(n_cand):
        row_shap = feat_contribs[row_idx]
        top_feat_idxs = np.argsort(-np.abs(row_shap))[:top_contrib_k]
        row_items = []
        for f_idx in top_feat_idxs:
            raw_val = float(feat_values[row_idx, f_idx])
            clean_val = None if not np.isfinite(raw_val) else raw_val
            row_items.append(
                FeatureContribution(
                    feature_name=feat_names[int(f_idx)],
                    value=clean_val,
                    shap_value=float(row_shap[int(f_idx)]),
                )
            )
        per_item_contribs.append(row_items)

    return stage2_scores, per_item_contribs


# ---------------------------------------------------------------------------
# Static Space Rules Export (for M3 build_static_space.py & space_static/app.js)
# ---------------------------------------------------------------------------


def export_static_intent_rules() -> dict[str, Any]:
    """Export JSON-serializable bilingual lexicon, slot triggers, exclusions, and weights."""
    return {
        "stopwords": sorted(QUERY_STOPWORDS),
        "composite_l2_labels": sorted(COMPOSITE_L2_LABELS),
        "singular_overrides": dict(_SINGULAR_OVERRIDES),
        "lexicon": _get_lexicon(),
        "color_aliases": dict(_COLOR_ALIASES),
        "color_expansions": {k: list(v) for k, v in _COLOR_SEARCH_EXPANSIONS.items()},
        "material_aliases": dict(_MATERIAL_ALIASES),
        "vibe_aliases": dict(_VIBE_ALIASES),
        "vibe_expansions": {k: list(v) for k, v in _VIBE_SEARCH_EXPANSIONS.items()},
        "kids_tokens": sorted(_KIDS_TOKENS),
        "women_tokens": sorted(_WOMEN_TOKENS),
        "men_tokens": sorted(_MEN_TOKENS),
        "slot_triggers": {
            k: {"primary": v[0], "slots": list(v[1])}
            for k, v in _SLOT_TRIGGER_MAP.items()
        },
        "phrase_slot_overrides": [
            {"tokens": list(toks), "primary": p, "slots": list(slots)}
            for toks, p, slots in _PHRASE_SLOT_OVERRIDES
        ],
        "slot_exclusions": {
            slot: {field: list(kws) for field, kws in rules.items()}
            for slot, rules in _SLOT_EXCLUSIONS.items()
        },
        "dress_false_pattern": _DRESS_FALSE_PATTERN,
        "dress_false_terms": list(_DRESS_FALSE_TERMS),
        "dress_false_l3_labels": sorted(_DRESS_FALSE_L3_LABELS),
        "field_weights": dict(CatalogQueryIndex.FIELD_WEIGHTS),
    }
