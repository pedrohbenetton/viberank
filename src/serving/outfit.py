"""Complementary Outfit Building ("Montar Look") engine for VibeRank.

Classifies catalog items into wardrobe slots and target audiences, extracts style
profiles (colors, materials, vibes, formality, price), and builds stylistically and
visually coherent complementary outfits from seed items and/or PT-BR/EN vibe queries.
"""

from __future__ import annotations

import logging
import math
import re
import unicodedata
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from src.contracts import l2_normalize

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Canonical Taxonomy Constants
# ---------------------------------------------------------------------------

OUTFIT_SLOTS: tuple[str, ...] = (
    "top",
    "bottom",
    "one_piece",
    "outerwear",
    "footwear",
    "bag",
    "accessory",
)

ALL_SLOTS: tuple[str, ...] = (*OUTFIT_SLOTS, "excluded")

SLOT_DISPLAY_LABELS: dict[str, str] = {
    "top": "Top",
    "bottom": "Bottom",
    "one_piece": "Dress / One-Piece",
    "outerwear": "Outerwear",
    "footwear": "Footwear",
    "bag": "Bag",
    "accessory": "Accessory",
}

AUDIENCE_COMPAT_MAP: dict[str, tuple[str, ...]] = {
    "women": ("women", "unisex"),
    "men": ("men", "unisex"),
    "kids": ("kids",),
    "unisex": ("women", "men", "unisex"),
}

CANONICAL_VIBES: tuple[str, ...] = (
    "minimalist",
    "casual",
    "streetwear",
    "tailored",
    "boho",
    "athleisure",
    "vintage",
    "classic",
)

NEUTRAL_COLORS: frozenset[str] = frozenset(
    {"black", "white", "cream", "beige", "camel", "gray", "charcoal", "navy", "brown"}
)

CLASHING_COLOR_PAIRS: frozenset[frozenset[str]] = frozenset(
    {
        frozenset({"orange", "purple"}),
        frozenset({"red", "emerald"}),
        frozenset({"red", "green"}),
        frozenset({"pink", "terracotta"}),
        frozenset({"pink", "orange"}),
        frozenset({"yellow", "purple"}),
    }
)

COMPATIBLE_COLOR_PAIRS: frozenset[frozenset[str]] = frozenset(
    {
        frozenset({"indigo", "camel"}),
        frozenset({"indigo", "terracotta"}),
        frozenset({"indigo", "burgundy"}),
        frozenset({"blue", "camel"}),
        frozenset({"blue", "terracotta"}),
        frozenset({"emerald", "gold"}),
        frozenset({"burgundy", "gold"}),
        frozenset({"olive", "terracotta"}),
        frozenset({"olive", "camel"}),
        frozenset({"olive", "gold"}),
    }
)

INCOMPATIBLE_VIBE_PAIRS: frozenset[frozenset[str]] = frozenset(
    {
        frozenset({"athleisure", "tailored"}),
        frozenset({"athleisure", "boho"}),
    }
)

COMPATIBLE_VIBE_PAIRS: frozenset[frozenset[str]] = frozenset(
    {
        frozenset({"minimalist", "classic"}),
        frozenset({"minimalist", "casual"}),
        frozenset({"minimalist", "tailored"}),
        frozenset({"boho", "casual"}),
        frozenset({"boho", "vintage"}),
        frozenset({"classic", "tailored"}),
        frozenset({"classic", "casual"}),
        frozenset({"streetwear", "casual"}),
        frozenset({"streetwear", "athleisure"}),
        frozenset({"vintage", "casual"}),
        frozenset({"vintage", "classic"}),
    }
)

# ---------------------------------------------------------------------------
# Classification Dictionaries & Regexes
# ---------------------------------------------------------------------------

_EXCLUDED_L2_EXACT: frozenset[str] = frozenset(
    {
        "shoe, jewelry & watch accessories",
        "shoe care & accessories",
        "uniforms, work & safety",
        "school uniforms",
        "costumes & accessories",
        "luggage",
        "luggage & travel gear",
        "travel accessories",
        "umbrellas",
        "gym bags",
        "swimwear test",
        "baby girls",
        "baby boys",
        "baby",
        "novelty & more",
    }
)

_EXCLUDED_L3_EXACT: frozenset[str] = frozenset(
    {
        # Underwear, bras, lingerie, shapewear
        "briefs",
        "boxer briefs",
        "boxers",
        "panties",
        "bras",
        "everyday bras",
        "sports bras",
        "adhesive bras",
        "nursing & maternity bras",
        "training bras",
        "bra extenders",
        "breast petals",
        "pads & enhancers",
        "undershirts",
        "undershirts, tanks & camisoles",
        "undershorts",
        "underwear",
        "active underwear",
        "thermal underwear",
        "control panties",
        "control slips",
        "half slips",
        "slips",
        "thigh slimmers",
        "waist cinchers",
        "belly bands",
        "bustiers & corsets",
        "teddies & bodysuits",
        "baby dolls & chemises",
        "chemises",
        "sheers",
        "athletic supporters",
        "boy shorts",
        "lingerie",
        # Socks & hosiery
        "socks",
        "athletic socks",
        "calf socks",
        "no show & liner socks",
        "liners & ankle socks",
        "slipper socks",
        "casual & dress socks",
        "compression socks",
        "socks & hosiery",
        "tights",
        "compression arm sleeves",
        "compression leg sleeves",
        "arm warmers",
        # Sleepwear & robes
        "nightgowns",
        "nightgowns & sleepshirts",
        "pajama bottoms",
        "pajama sets",
        "one-piece pajamas",
        "sleep & lounge",
        "sleep bottoms",
        "sleep sets",
        "sleep tops",
        "robes",
        "robes, capes & jackets",
        "blanket sleepers",
        "union suits",
        # Swimwear
        "bikinis",
        "tankinis",
        "swim",
        "swimwear",
        "swimsuits & cover ups",
        "women's swimwear",
        "cover-ups",
        "board shorts",
        "swim diapers",
        "swim pants",
        "rash guard sets",
        "rash guard shirts",
        "sunsuits",
        # Costumes, uniforms & work safety
        "costumes",
        "costumes & accessories",
        "scary halloween costumes",
        "weapons & armor",
        "wigs",
        "applique patches",
        "scrub tops",
        "scrub bottoms",
        "scrub sets",
        "scrub jackets",
        "chef jackets",
        "chef pants",
        "aprons",
        "work & safety",
        "work utility & safety",
        "work & utility",
        "balaclavas",
        "neck gaiters",
        "novelty",
        # Shoe care, watch/eyeglass parts, non-wearable organizers & wallets
        "shoelaces",
        "shoe care & accessories",
        "shoe care kits",
        "shoe care treatments & dyes",
        "shoe brushes",
        "shoe cleaners",
        "shoe dryers",
        "shoe horns & boot jacks",
        "shoe polishes",
        "shoe treatments & polishes",
        "shoe decoration charms",
        "shoe & boot trees",
        "shoe bags",
        "water & stain treatments",
        "cleaning & care",
        "repair tools & kits",
        "watch bands",
        "watch winders",
        "eyeglass cases",
        "eyeglass chains",
        "replacement sunglass lenses",
        "handbag organizers",
        "checkbook covers",
        "passport covers",
        "passport wallets",
        "card cases",
        "card & id cases",
        "business card cases",
        "wallets",
        "wallets, card cases & money organizers",
        "coin purses & pouches",
        "keyrings, keychains & charms",
        "cabinets & cases",
        "children's jewelry boxes",
        "collar stays",
        "retainers",
        "screws",
        "clasp",
        "tapers",
        "plugs",
        "barbells",
        "earmuffs",
        # Specialized sport/dance equipment shoes, leg warmers/gaiters & house slippers
        "ballet & dance",
        "soccer",
        "golf",
        "wrestling",
        "softball & baseball",
        "slippers",
        "water shoes",
        "leg warmers",
        # Luggage, duffels, umbrellas, backpacks
        "stick umbrellas",
        "umbrellas",
        "packing organizers",
        "packing organizers under $50",
        "suitcases",
        "carry-ons",
        "sports duffels",
        "travel duffels",
        "drawstring bags",
        "travel wallets",
        "kids' backpacks",
        "casual daypacks",
    }
)

_ELECTRONICS_CASE_RE = re.compile(
    r"\b("
    r"cell phone case|phone case|waterproof case|tablet case|kindle case|airpods? case|"
    r"screen protector|otterbox|lifeproof|"
    r"(?:iphone|ipad|samsung galaxy|galaxy s\d+|galaxy note\d*)\s+.*?\b(?:case|cover)\b"
    r")\b"
)
_ARCH_SUPPORT_INSERT_RE = re.compile(
    r"\b(insoles?|inserts?|orthotics?|heel pads?|cushions?|sleeves?|braces?|gel pads?)\b"
)
_SHOE_NOUN_RE = re.compile(
    r"\b(sneakers?|shoes?|boots?|sandals?|loafers?|oxfords?|running|walking|cross[\s-]+training)\b"
)
_EXCLUDED_TITLE_RE = re.compile(
    r"\b("
    r"underwear|underpants|briefs|boxer briefs|boxers|panties|thong|thongs|"
    r"bra|bras|bralette|lingerie|shapewear|petticoat|pettipants|half slip|"
    r"garter belt|socks?|hosiery|pantyhose|stockings|leg warmers?|"
    r"pajamas?|pjs|pj|nightgown|sleepshirt|sleepwear|nightshirt|bathrobe|"
    r"sleep\s+(?:tee|shirt|top|pant|pants|short|shorts|set|sets|dress)|"
    r"swimsuit|swimwear|bikini|tankini|monokini|swim trunks|boardshorts|"
    r"board shorts|bathing\s*suits?|swim\s*suits?|rash guard|"
    r"halloween|costume|cosplay|mascot|wigs?|tricorn|colonial|pirate|deluxe\s+.*?\bcostume|"
    r"bjj|jiu[\s-]*jitsu|karate|judo|martial arts|"
    r"padded bike|cycling clothes|cycling suit|cycling jersey|"
    r"union\s*suits?|thermal underwear|thermal set|thermal onesie|long johns?|onesies?|"
    r"cami sets?|chemises?|babydolls?|seven til midnight|"
    r"scrubs|scrub top|scrub pant|chef jacket|chef coat|work uniform|"
    r"safety vest|steel toe|composite toe|for agriculture|hi-vis|"
    r"shoe polish|shoe cleaner|shoe brush|"
    r"shoelaces?|shoe laces?|boot laces?|insoles?|shoe tree|shoe horn|"
    r"waterproofer|suitcase|luggage|duffel|duffle|carry-on|"
    r"garment bag|packing cube|umbrellas?|parasol|wallets?|bifolds?|trifolds?|billfolds?|"
    r"cardholders?|card\s+cases?|money clip|card holder|keychain|key ring|"
    r"eyeglass case|watch band|watch strap|replacement lens|jewelry box|"
    r"laundry bag|shoe bag|slippers?|"
    r"tap shoe|jazz shoe|pointe shoe|cleats?|bowling shoe|wrestling shoe|"
    r"boot gaiters?|gaiters?|boot cuffs?|purse light|bag light|handbag light|"
    r"handbag organizer|purse organizer|bag organizer|purse insert|bag insert|"
    r"replacement strap|bag strap|purse strap|dust bag|bag charm|purse hook|"
    r"purse hanger|rubber chicken|gag gift|"
    r"disposable|emergency rain|poncho pack|eva rain\s*coats?|rain ponchos? in bulk|"
    r"balaclavas?|ski mask|tactical .*?mask|"
    r"[2-9][\s-]*piece|two[\s-]*piece|tracksuit|sweatsuit|jogger\s+set|outfit\s+set|"
    r"backpack\s+purse|convertible\s+backpack|"
    r"\b(?:multipack|multi[\s-]*pack|(?:[2-9]|1[0-9])[\s-]*pack)\b|"
    r"classic\s+tv|barber\s+shop|andy\s+griffith|star\s+trek|captain\s+america|"
    r"best\s+dad\s+ever|funny\s+unisex|"
    r"graphic\s+t[\s-]*shirt|novelty\s+t[\s-]*shirt|funny\s+t[\s-]*shirt"
    r")\b"
)
_DISPOSABLE_PACK_RAIN_RE = re.compile(r"\b\d+[\s-]*pack\b.*\brain\b")

_ONE_PIECE_L3: frozenset[str] = frozenset(
    {
        "dresses",
        "midi dress",
        "maxi dress",
        "wrap dress",
        "wedding dresses",
        "one-pieces",
        "one pieces",
        "rompers",
        "jumpsuits",
        "jumpsuits, rompers & overalls",
        "overalls",
        "overalls & coveralls",
        "one-piece suits",
        "leotards",
        "cocktail",
        "special occasion",
    }
)

_FOOTWEAR_L3: frozenset[str] = frozenset(
    {
        "running sneakers",
        "casual sneakers",
        "chelsea boots",
        "loafers",
        "fashion sneakers",
        "sneakers",
        "loafers & slip-ons",
        "flats",
        "road running",
        "walking",
        "flip-flops",
        "mules & clogs",
        "clogs & mules",
        "sport sandals & slides",
        "sport sandals",
        "sandals",
        "slides",
        "ankle & bootie",
        "platforms & wedges",
        "pumps",
        "oxfords",
        "oxford & derby",
        "oxford & loafer",
        "hiking boots",
        "hiking shoes",
        "trail running",
        "fitness & cross-training",
        "boots",
        "mid-calf",
        "knee-high",
        "over-the-knee",
        "heeled sandals",
        "running",
        "rain footwear",
        "rain boots",
        "snow boots",
        "chukka",
        "chelsea",
        "combat",
        "riding",
        "western",
        "shearling",
        "backpacking boots",
        "tennis & racquet sports",
        "skateboarding",
        "shoes",
        "women's shoes",
        "boys shoes",
        "womens genz shoes",
        "test w genz shoes",
        "motorcycle",
        "athletic",
        "tennis",
        "basketball",
        "volleyball",
        "track & field & cross country",
    }
)

_OUTERWEAR_L3: frozenset[str] = frozenset(
    {
        "denim jacket",
        "leather jacket",
        "trench coat",
        "puffer jacket",
        "coats, jackets & vests",
        "casual jackets",
        "blazers",
        "sport coats & blazers",
        "suit jackets",
        "jackets",
        "outerwear",
        "anoraks",
        "raincoats",
        "rain jackets",
        "trench & rain",
        "trench coats",
        "varsity jackets",
        "windbreakers",
        "wind & rain",
        "wool & pea coats",
        "quilted lightweight jackets",
        "track & active jackets",
        "vests",
        "active vests",
        "cardigans",
        "cardigan",
        "fleece",
        "shrugs",
        "snow & cold weather",
    }
)

_BAG_L3: frozenset[str] = frozenset(
    {
        "crossbody bag",
        "crossbody bags",
        "cross-body sling bags",
        "totes",
        "women's spring-ready style: totes",
        "travel totes",
        "shoulder bags",
        "satchels",
        "fashion backpacks",
        "hobo bags",
        "evening bags",
        "wristlets",
        "top-handle bags",
        "clutches",
        "briefcases",
        "waist packs",
        "bags & wallets",
        "bags, wallets & accessories",
        "gym totes",
    }
)

_BOTTOM_L3: frozenset[str] = frozenset(
    {
        "running leggings",
        "training shorts",
        "jeans",
        "leggings",
        "pants",
        "pants & capris",
        "capris",
        "sweatpants",
        "bottoms",
        "skirts",
        "shorts",
        "active shorts",
        "active pants",
        "active skirts",
        "active skorts",
        "skorts",
        "skirts & skorts",
        "skirts, scooters & skorts",
        "skirts, skooters & skorts",
        "track pants",
        "cargo",
        "training pants",
        "compression pants & tights",
        "compression shorts",
        "tights & pants",
        "snow pants & bibs",
        "rain pants",
        "breeches",
        "yoga",
    }
)

_TOP_L3: frozenset[str] = frozenset(
    {
        "oxford shirt",
        "oversized hoodie",
        "linen shirt",
        "t-shirts",
        "tees",
        "tunics",
        "blouses & button-down shirts",
        "blouses",
        "tanks & camis",
        "tank tops",
        "tanks tops",
        "camisoles & tanks",
        "fashion hoodies & sweatshirts",
        "pullovers",
        "pullover",
        "casual button-down shirts",
        "button-down shirts",
        "button-down & dress shirts",
        "dress shirts",
        "polos",
        "tops",
        "tops & corsets",
        "tops, tees & blouses",
        "active shirts & tees",
        "active sweatshirts",
        "active hoodies",
        "sweaters",
        "hoodies",
        "sweatshirts",
        "shirts",
        "shells",
        "tuxedo shirts",
        "active base layers",
        "base layers & compression",
        "jerseys",
    }
)

_ACCESSORY_L3: frozenset[str] = frozenset(
    {
        "leather belt",
        "belts",
        "belt buckles",
        "sunglasses",
        "sunglasses & eyewear",
        "wrist watches",
        "smartwatches",
        "smart watches",
        "sport watches",
        "pocket watches",
        "watches",
        "skullies & beanies",
        "beanies",
        "beanies & knit hats",
        "baseball caps",
        "sun hats",
        "hats & caps",
        "caps",
        "newsboy caps",
        "fedoras",
        "cowboy hats",
        "bucket hats",
        "berets",
        "bomber hats",
        "visors",
        "fashion scarves",
        "scarves",
        "scarves & wraps",
        "cold weather scarves",
        "cold weather scarves & wraps",
        "wraps & pashminas",
        "cold weather gloves",
        "gloves",
        "special occasion gloves",
        "neckties",
        "bow ties",
        "tie sets",
        "bolo ties",
        "pocket squares",
        "suspenders",
        "headbands",
        "sport headbands",
        "cold weather headbands",
        "bandanas",
        "neck gaiters",
        "necklaces",
        "necklaces & pendants",
        "pendant necklaces",
        "pendants",
        "pendants & coins",
        "pendants only",
        "chains",
        "chokers",
        "y-necklaces",
        "pearl strands",
        "strand",
        "strands",
        "earrings",
        "drop & dangle",
        "stud",
        "studs",
        "hoop",
        "clip-ons",
        "bracelets",
        "charm bracelets",
        "charm",
        "charms",
        "bangle",
        "cuff",
        "cuffs & wraps",
        "link",
        "wrap",
        "anklets",
        "rings",
        "bands",
        "statement",
        "stacking",
        "promise rings",
        "wedding bands",
        "wedding rings",
        "anniversary rings",
        "wedding & engagement",
        "bridal sets",
        "toe rings",
        "brooches & pins",
        "cuff links",
        "tie clips",
        "tie pins",
        "accessory sets",
        "accessories",
        "all adult accessories v1",
        "body chains",
        "stretch",
        "bead",
        "snake",
    }
)

_DRESS_COMPOUND_RE = re.compile(
    r"\bdress\s+(?:[\w-]+\s+){0,2}?"
    r"(?:pants?|trousers?|chinos?|slacks|shirts?|shoes?|socks?|belts?|vests?)\b"
)
_FOOTWEAR_FALSE_CUE_RE = re.compile(
    r"\b(?:flat[\s-]+front|flat\s+(?:bermuda|chino|khaki|twill|fit)|"
    r"boot[\s-]*(?:gaiters?|cuffs?|cut)|knee[\s-]+length)\b"
)
_TITLE_ONE_PIECE_RE = re.compile(
    r"\b(dress|dresses|sundress|sundresses|maxi dress|midi dress|wrap dress|"
    r"gown|gowns|jumpsuit|jumpsuits|romper|rompers|overalls)\b"
)
_TITLE_OUTERWEAR_RE = re.compile(
    r"\b(jacket|jackets|coat|coats|blazer|blazers|trench|parka|windbreaker|"
    r"puffer|anorak|cardigan|cardigans|overcoat|peacoat|bomber|vest|vests)\b"
)
_TITLE_BOTTOM_RE = re.compile(
    r"\b(jeans|pants?|trousers?|chinos?|slacks|leggings|joggers?|sweatpants|"
    r"skirts?|skorts?|shorts|capris|culottes)\b|"
    r"\bshort\b(?!\s*(?:-|sleeve|sleeved|length|cut|dress|skirt|coat|jacket|"
    r"top|blouse|sweater|cardigan|zip))"
)
_TITLE_TOP_RE = re.compile(
    r"\b(shirts?|t-shirts?|tees?|blouses?|tunics?|hoodies?|sweatshirts?|"
    r"sweaters?|pullovers?|polos?|tank tops?|camisoles?|camis?|crop tops?|henleys?)\b"
)
_TITLE_FOOTWEAR_RE = re.compile(
    r"\b(sneakers?|shoes?|boots?|booties?|loafers?|oxfords?|sandals?|heels?|"
    r"pumps?|flats?|mules?|clogs?|espadrilles?|moccasins?)\b"
)
_TITLE_BAG_RE = re.compile(
    r"\b(crossbody|handbags?|tote bags?|shoulder bags?|satchels?|hobo bags?|"
    r"clutch|clutches|messenger bags?|bucket bags?|sling bags?|purses?|fanny packs?|waist packs?)\b"
)
_TITLE_ACCESSORY_RE = re.compile(
    r"\b(belts?|sunglasses|watch|watches|scarf|scarves|hats?|caps?|beanies?|"
    r"fedoras?|gloves?|neckties?|bow ties?|necklaces?|earrings?|bracelets?|"
    r"bangles?|rings?|brooches?|headbands?)\b"
)

_KIDS_L2: frozenset[str] = frozenset(
    {
        "baby girls",
        "baby boys",
        "baby",
        "boys",
        "girls",
        "toddler test",
        "kids shoes",
        "kids shoes union",
        "kids' clothing",
        "kids jeans",
        "school uniforms",
    }
)
_KIDS_L3: frozenset[str] = frozenset(
    {
        "baby",
        "baby boys",
        "baby girls",
        "boys",
        "boys shoes",
        "girls",
        "kids' backpacks",
        "top-rated kids and baby",
        "baby boys shoes union",
    }
)
_KIDS_RE = re.compile(
    r"\b(toddler|toddlers|toddler's|infant|newborn|little boy|little girl|big boy|big girl|"
    r"flower girl|boys|boys'|girls|girls'|kids|kid's|kids'|children|child|youth|big kid|"
    r"little kid|unisex big kid|baby boy|baby girl)\b"
)
_WOMEN_RE = re.compile(
    r"\b(women|woman|women's|womens|female|ladies|lady|maternity|missy|petite|juniors)\b"
)
_MEN_RE = re.compile(r"\b(men|man|men's|mens|male|gentleman|gentlemen)\b")
_UNISEX_RE = re.compile(r"\b(unisex|all-gender|all gender)\b")
_WOMEN_STYLE_CUE_RE = re.compile(
    r"\b(tassel|rhinestone|glitter|sequin|floral|lace trim|clutch|wristlet|"
    r"hobo bag|satchel|purse)\b"
)
_WOMEN_SILHOUETTE_RE = re.compile(
    r"\b(dress|dresses|sundress|sundresses|skirts?|skorts?|gowns?|"
    r"blouses?|camisoles?|camis?|bralettes?|kaftans?|caftans?|tunics?|"
    r"rompers?|maxi dress|midi dress|wrap dress|peasant dress|sheath dress)\b"
)

_WOMEN_ONLY_L3: frozenset[str] = frozenset(
    {
        "dresses",
        "midi dress",
        "maxi dress",
        "wrap dress",
        "wedding dresses",
        "skirts",
        "skorts",
        "active skirts",
        "active skorts",
        "skirts & skorts",
        "skirts, scooters & skorts",
        "skirts, skooters & skorts",
        "blouses",
        "blouses & button-down shirts",
        "tunics",
        "tanks & camis",
        "camisoles & tanks",
        "pumps",
        "heeled sandals",
        "platforms & wedges",
        "hobo bags",
        "clutches",
        "wristlets",
        "evening bags",
        "top-handle bags",
        "shoulder bags",
        "satchels",
        "totes",
        "wraps & pashminas",
        "women's shoes",
        "women's plus-size apparel",
        "women's customer-loved styles",
        "women's spring-ready style: totes",
        "womens genz shoes",
        "women",
    }
)

_EXTRA_COLORS: dict[str, tuple[str, ...]] = {
    "black": ("black", "noir", "jet", "ebony", "onyx", "preto", "preta"),
    "white": ("white", "ivory", "snow", "chalk", "branco", "branca"),
    "navy": ("navy", "midnight", "marinho"),
    "olive": ("olive", "moss", "sage", "khaki", "army green", "oliva"),
    "beige": ("beige", "sand", "oat", "taupe", "stone", "tan", "bege"),
    "camel": ("camel", "cognac", "saddle", "caramel", "caramelo"),
    "burgundy": ("burgundy", "maroon", "wine", "oxblood", "vinho"),
    "charcoal": ("charcoal", "graphite", "slate"),
    "indigo": ("indigo", "denim blue"),
    "cream": ("cream", "off-white", "ecru", "vanilla", "creme"),
    "terracotta": ("terracotta", "rust", "burnt orange", "terracota"),
    "emerald": ("emerald", "forest green", "esmeralda"),
    "brown": ("brown", "espresso", "chocolate", "chestnut", "mocha", "marrom"),
    "gray": ("gray", "grey", "heather", "silver", "ash", "cinza"),
    "red": ("red", "crimson", "scarlet", "vermelho", "vermelha"),
    "blue": ("blue", "cobalt", "sky blue", "royal blue", "azul"),
    "green": ("green", "mint", "lime", "verde"),
    "pink": ("pink", "blush", "rose", "magenta", "coral", "rosa"),
    "gold": ("gold", "brass", "dourado"),
    "yellow": ("yellow", "mustard", "amber", "amarelo"),
    "purple": ("purple", "lavender", "plum", "violet", "roxo"),
    "orange": ("orange", "peach", "tangerine", "laranja"),
}

_EXTRA_MATERIALS: dict[str, tuple[str, ...]] = {
    "leather": ("leather", "faux leather", "vegan leather", "couro"),
    "suede": ("suede", "nubuck", "camurca"),
    "linen": ("linen", "flax", "linho"),
    "denim": ("denim", "jean", "jeans", "chambray"),
    "cotton": ("cotton", "organic cotton", "algodao"),
    "wool": ("wool", "merino", "cashmere", "la"),
    "canvas": ("canvas", "lona"),
    "mesh": ("mesh", "breathable mesh"),
    "knit": ("knit", "knitted", "ribbed", "crochet", "trico"),
    "satin": ("satin", "silk", "silky", "cetim", "seda"),
    "fleece": ("fleece", "sherpa"),
    "velvet": ("velvet", "velour", "corduroy"),
    "chiffon": ("chiffon", "crepe", "rayon", "viscose"),
}

_VIBE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "minimalist": (
        "minimalist",
        "minimalista",
        "minimal",
        "clean",
        "sleek",
        "essential",
        "solid",
        "monochrome",
        "simple",
    ),
    "casual": (
        "casual",
        "everyday",
        "relaxed",
        "comfortable",
        "comfy",
        "weekend",
        "easy",
        "dia a dia",
    ),
    "streetwear": (
        "streetwear",
        "urban",
        "urbano",
        "oversized",
        "hoodie",
        "cargo",
        "skate",
        "bomber",
        "jogger",
        "graphic",
        "bucket hat",
    ),
    "tailored": (
        "tailored",
        "alfaiataria",
        "blazer",
        "oxford",
        "loafer",
        "loafers",
        "trousers",
        "dress shirt",
        "button-down",
        "trench",
        "structured",
        "formal",
        "elegant",
        "chic",
        "cocktail",
        "pumps",
        "satchel",
    ),
    "boho": (
        "boho",
        "bohemian",
        "peasant",
        "floral",
        "embroidered",
        "crochet",
        "linen",
        "linho",
        "smocked",
        "tiered",
        "ruffle",
        "fringe",
        "hippie",
        "flowing",
        "gypsy",
        "maxi",
        "midi",
        "wrap",
    ),
    "athleisure": (
        "athleisure",
        "esportivo",
        "esportiva",
        "running",
        "training",
        "athletic",
        "sport",
        "sporty",
        "active",
        "gym",
        "yoga",
        "leggings",
        "sweatpants",
        "track",
        "fitness",
        "workout",
        "trail",
        "cross-training",
    ),
    "vintage": (
        "vintage",
        "retro",
        "distressed",
        "washed",
        "heritage",
        "90s",
        "80s",
        "renaissance",
        "victorian",
    ),
    "classic": (
        "classic",
        "classico",
        "timeless",
        "traditional",
        "preppy",
        "polo",
        "cardigan",
        "chelsea",
        "pearl",
    ),
}


# Precompiled token/phrase lookup tables for fast catalog indexing
def _compile_alias_lookup(
    mapping: dict[str, tuple[str, ...]],
) -> tuple[dict[str, str], list[tuple[str, str]]]:
    single_word: dict[str, str] = {}
    multi_word: list[tuple[str, str]] = []
    for canon, aliases in mapping.items():
        if canon not in single_word:
            single_word[canon] = canon
        for alias in aliases:
            a = alias.lower().strip()
            if " " in a or "-" in a:
                multi_word.append((a, canon))
            else:
                single_word.setdefault(a, canon)
    return single_word, multi_word


_COLOR_SINGLE, _COLOR_MULTI = _compile_alias_lookup(_EXTRA_COLORS)
_MAT_SINGLE, _MAT_MULTI = _compile_alias_lookup(_EXTRA_MATERIALS)
_VIBE_SINGLE, _VIBE_MULTI = _compile_alias_lookup(_VIBE_KEYWORDS)

_FORMALITY_HIGH_RE = re.compile(
    r"\b(tuxedo|evening|cocktail|gown|pumps|stiletto|heeled sandals?|"
    r"suit jacket|blazer|dress shirt|clutch)\b"
)
_FORMALITY_LOW_RE = re.compile(
    r"\b(flip-flops?|slides?|clogs?|sweatpants?|joggers?|gym|running|workout|yoga)\b"
)
_ULTRA_CASUAL_SHOE_RE = re.compile(r"\b(flip-flops?|crocs|clog|clogs)\b")
_SHOWER_POOL_SHOE_RE = re.compile(
    r"\b(shower\s+(?:sandals?|shoes?|slides?)|pool\s+(?:slides?|sandals?|shoes?)|"
    r"aqua\s+shoes?|water\s+shoes?|beach\s+clogs?)\b"
)
_WINTER_HEAVY_BOOT_RE = re.compile(
    r"\b(rain\s+boots?|snow\s+boots?|winter\s+boots?|fur[\s-]+lined|faux[\s-]+fur|"
    r"shearling|knee[\s-]+high|over[\s-]+the[\s-]+knee|fall\s+weather|cold\s+weather)\b"
)
_WINTER_BOOT_L3: frozenset[str] = frozenset(
    {
        "snow boots",
        "rain boots",
        "rain footwear",
        "snow & cold weather",
        "knee-high",
        "over-the-knee",
        "shearling",
        "mid-calf",
        "rain",
    }
)
_SUMMER_SEED_CUE_RE = re.compile(
    r"\b(summer|sundress|boho|bohemian|floral|sleeveless|chiffon|linen|"
    r"short[\s-]+sleeve|t-shirt|tee|tank\s+top|cami|camisole|sandal)\b"
)
_WINTER_SEED_CUE_RE = re.compile(
    r"\b(winter|snow|rain|cold|puffer|parka|wool|coat|fleece|shearling|beanie|gloves)\b"
)
_OUTDOOR_RUGGED_SHOE_RE = re.compile(
    r"\b(hiking|trail running|waterproof|snow boot|rain boot|work boot|"
    r"backpacking|thermator|moab)\b"
)
_FORMAL_HEEL_RE = re.compile(r"\b(stiletto|pumps)\b")

_QUERY_SLOT_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "footwear",
        (
            "tenis",
            "sneaker",
            "sneakers",
            "shoe",
            "shoes",
            "calcado",
            "calcados",
            "sapato",
            "sapatos",
            "boot",
            "boots",
            "bota",
            "botas",
            "loafer",
            "loafers",
            "mocassim",
            "sandal",
            "sandals",
            "sandalia",
            "heels",
            "salto",
            "flats",
            "oxford",
        ),
    ),
    (
        "bag",
        (
            "crossbody",
            "bolsa",
            "bolsas",
            "bag",
            "bags",
            "handbag",
            "handbags",
            "tote",
            "satchel",
            "clutch",
            "purse",
            "transversal",
        ),
    ),
    (
        "one_piece",
        (
            "vestido",
            "vestidos",
            "dress",
            "dresses",
            "macacao",
            "jumpsuit",
            "romper",
            "sundress",
        ),
    ),
    (
        "outerwear",
        (
            "jaqueta",
            "jaquetas",
            "casaco",
            "casacos",
            "sobretudo",
            "jacket",
            "jackets",
            "coat",
            "coats",
            "blazer",
            "trench",
            "cardigan",
            "puffer",
        ),
    ),
    (
        "bottom",
        (
            "saia",
            "saias",
            "skirt",
            "skirts",
            "calca",
            "calcas",
            "jeans",
            "pants",
            "trousers",
            "legging",
            "leggings",
            "shorts",
            "bermuda",
        ),
    ),
    (
        "top",
        (
            "camisa",
            "camisas",
            "camiseta",
            "camisetas",
            "blusa",
            "blusas",
            "moletom",
            "sueter",
            "shirt",
            "shirts",
            "tshirt",
            "tee",
            "blouse",
            "hoodie",
            "sweater",
            "tunic",
            "top",
        ),
    ),
    (
        "accessory",
        (
            "cinto",
            "belt",
            "oculos",
            "sunglasses",
            "relogio",
            "watch",
            "chapeu",
            "hat",
            "beanie",
            "gorro",
            "lenco",
            "scarf",
            "colar",
            "necklace",
            "brinco",
            "earring",
            "pulseira",
            "bracelet",
        ),
    ),
)

_QUERY_AUDIENCE_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "kids",
        (
            "kids",
            "kid",
            "child",
            "children",
            "toddler",
            "baby",
            "infantil",
            "crianca",
            "menino",
            "menina",
        ),
    ),
    ("women", ("women", "woman", "womens", "feminino", "feminina", "mulher", "senhora")),
    ("men", ("men", "man", "mens", "masculino", "masculina", "homem")),
)


# ---------------------------------------------------------------------------
# Pydantic Schemas
# ---------------------------------------------------------------------------


class StyleProfile(BaseModel):
    """Extracted wearable style profile for a catalog garment."""

    model_config = ConfigDict(extra="forbid")

    colors: tuple[str, ...] = ()
    materials: tuple[str, ...] = ()
    vibes: tuple[str, ...] = ()
    price: float = 0.0
    formality: int = 2


class OutfitCandidate(BaseModel):
    """Single recommended or anchor piece in an outfit slot."""

    model_config = ConfigDict(extra="forbid")

    item_idx: int
    slot: str
    audience: str
    title: str
    brand: str
    category_l2: str
    category_l3: str
    price: float
    image_url: str
    score: float
    multimodal_sim: float
    is_anchor: bool = False
    colors: list[str] = Field(default_factory=list)
    vibes: list[str] = Field(default_factory=list)
    drivers: list[str] = Field(default_factory=list)


class OutfitResponse(BaseModel):
    """Structured complementary outfit recommendation payload."""

    model_config = ConfigDict(extra="forbid")

    anchor_items: list[OutfitCandidate]
    effective_audience: str
    query_text: str | None = None
    slots: dict[str, list[OutfitCandidate]]
    complete_look: list[OutfitCandidate]
    excluded_slots: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Normalization & Row Helpers
# ---------------------------------------------------------------------------


def _strip_accents(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def _tokenize(text: str) -> list[str]:
    cleaned = _strip_accents(text.lower())
    return re.findall(r"[a-z0-9]+", cleaned)


def _row_get(row: Mapping[str, Any] | Any, key: str, default: Any = "") -> Any:
    if isinstance(row, Mapping):
        val = row.get(key, default)
    elif hasattr(row, key):
        val = getattr(row, key)
    else:
        try:
            val = row[key]
        except Exception:
            val = default
    if val is None:
        return default
    if isinstance(val, float) and math.isnan(val):
        return default
    return val


def _clean_lower(val: Any) -> str:
    return re.sub(r"\s+", " ", str(val).strip().lower())


# ---------------------------------------------------------------------------
# Slot, Audience, and Style Extraction
# ---------------------------------------------------------------------------


def classify_garment_slot(row: Mapping[str, Any] | Any) -> str:
    """Map a catalog item into an outfit slot or ``'excluded'``."""
    cat_l2 = _clean_lower(_row_get(row, "category_l2", ""))
    cat_l3 = _clean_lower(_row_get(row, "category_l3", ""))
    title = _clean_lower(_row_get(row, "title", ""))

    # 1. Tiny-profile & standard Activewear bottom rule (unless underwear/bra/socks/swim)
    if cat_l2 == "activewear" or cat_l3 in {"running leggings", "training shorts"}:
        if not _EXCLUDED_TITLE_RE.search(title):
            return "bottom"

    # 2. Strict non-outfit exclusions
    if cat_l2 in _EXCLUDED_L2_EXACT or cat_l3 in _EXCLUDED_L3_EXACT:
        return "excluded"

    if cat_l2 == "backpacks" and not re.search(r"\b(leather|mini|fashion)\b", title):
        return "excluded"

    if (
        _ELECTRONICS_CASE_RE.search(title)
        or _DISPOSABLE_PACK_RAIN_RE.search(title)
        or (
            "arch support" in title
            and (_ARCH_SUPPORT_INSERT_RE.search(title) or not _SHOE_NOUN_RE.search(title))
        )
    ):
        return "excluded"

    if _EXCLUDED_TITLE_RE.search(title):
        if not (
            cat_l3 in {"leggings", "running leggings", "tights & pants"}
            and not re.search(r"\b(pantyhose|stockings?|socks?)\b", title)
        ):
            return "excluded"

    # 3. Specific category_l3 / category_l2 slot mappings
    if cat_l3 in _BOTTOM_L3 or cat_l2 == "kids jeans":
        return "bottom"
    if cat_l3 in _ONE_PIECE_L3 or cat_l2 == "dresses":
        return "one_piece"
    if cat_l3 in _FOOTWEAR_L3 or cat_l2 in {
        "footwear",
        "shoes",
        "boot shop",
        "kids shoes",
        "kids shoes union",
    }:
        return "footwear"
    if cat_l3 in _OUTERWEAR_L3 or cat_l2 == "outerwear":
        return "outerwear"
    if cat_l3 in _BAG_L3 or cat_l2 in {"handbags & wallets", "handbags & shoulder bags"}:
        return "bag"
    if cat_l3 in _TOP_L3 or cat_l2 == "tops":
        return "top"
    if cat_l3 in _ACCESSORY_L3 or cat_l2 in {"accessories", "jewelry", "watches"}:
        if _TITLE_BAG_RE.search(title):
            return "bag"
        return "accessory"

    # 4. Generic / composite Amazon L2/L3 fallback via title cues
    title_no_dress_compound = _DRESS_COMPOUND_RE.sub(" ", title)
    title_for_footwear = _FOOTWEAR_FALSE_CUE_RE.sub(" ", title)
    if (
        _TITLE_ONE_PIECE_RE.search(title_no_dress_compound)
        and not re.search(r"\bskirt\b", title)
        and not (
            _TITLE_BOTTOM_RE.search(title)
            and not re.search(r"\b(?:jumpsuit|romper|overalls)\b", title)
        )
    ):
        return "one_piece"
    if _TITLE_OUTERWEAR_RE.search(title):
        return "outerwear"
    if _TITLE_BOTTOM_RE.search(title):
        return "bottom"
    if _TITLE_TOP_RE.search(title):
        return "top"
    if _TITLE_FOOTWEAR_RE.search(title_for_footwear):
        return "footwear"
    if _TITLE_BAG_RE.search(title):
        return "bag"
    if _TITLE_ACCESSORY_RE.search(title):
        return "accessory"

    return "excluded"


def classify_audience(row: Mapping[str, Any] | Any) -> str:
    """Classify target audience as ``'women'``, ``'men'``, ``'kids'``, or ``'unisex'``."""
    cat_l2 = _clean_lower(_row_get(row, "category_l2", ""))
    cat_l3 = _clean_lower(_row_get(row, "category_l3", ""))
    title = _clean_lower(_row_get(row, "title", ""))
    combined = f"{cat_l2} {cat_l3} {title}"

    if cat_l2 in _KIDS_L2 or cat_l3 in _KIDS_L3 or _KIDS_RE.search(combined):
        return "kids"
    if re.search(r"\bbaby\b(?!\s+(?:blue|pink|yellow|green|doll|terry|soft))", title):
        return "kids"

    has_unisex = bool(_UNISEX_RE.search(combined))
    has_women = bool(_WOMEN_RE.search(combined))
    has_men = bool(_MEN_RE.search(combined))

    if has_unisex or (has_women and has_men):
        return "unisex"
    if has_women:
        return "women"
    if has_men:
        return "men"

    if cat_l2 == "dresses" or cat_l3 in _WOMEN_ONLY_L3:
        return "women"
    title_no_dress_compound = _DRESS_COMPOUND_RE.sub(" ", title)
    if _WOMEN_STYLE_CUE_RE.search(title) or _WOMEN_SILHOUETTE_RE.search(title_no_dress_compound):
        return "women"
    if cat_l3 in {"tuxedos", "tuxedo shirts", "neckties", "bow ties", "tie sets", "bolo ties"}:
        return "men"

    return "unisex"


def are_audiences_compatible(seed_aud: str, cand_aud: str) -> bool:
    """Return True iff ``cand_aud`` can be paired with ``seed_aud`` in the same outfit."""
    allowed = AUDIENCE_COMPAT_MAP.get(seed_aud, ("women", "men", "unisex"))
    return cand_aud in allowed


def _match_aliases_fast(
    tok_set: set[str],
    combined_norm: str,
    single_map: dict[str, str],
    multi_list: list[tuple[str, str]],
) -> tuple[str, ...]:
    found: list[str] = []
    seen: set[str] = set()
    for tok in tok_set:
        canon = single_map.get(tok)
        if canon is not None and canon not in seen:
            seen.add(canon)
            found.append(canon)
    for phrase, canon in multi_list:
        if canon not in seen and phrase in combined_norm:
            seen.add(canon)
            found.append(canon)
    return tuple(found)


def extract_style_profile(row: Mapping[str, Any] | Any) -> StyleProfile:
    """Extract normalized colors, materials, vibes, price, and formality (1..4)."""
    cat_l2 = _clean_lower(_row_get(row, "category_l2", ""))
    cat_l3 = _clean_lower(_row_get(row, "category_l3", ""))
    title = _clean_lower(_row_get(row, "title", ""))
    combined_norm = _strip_accents(f"{title} {cat_l3} {cat_l2}")
    tok_set = set(re.findall(r"[a-z0-9]+", combined_norm))

    colors = _match_aliases_fast(tok_set, combined_norm, _COLOR_SINGLE, _COLOR_MULTI)
    materials = _match_aliases_fast(tok_set, combined_norm, _MAT_SINGLE, _MAT_MULTI)
    vibe_list = list(_match_aliases_fast(tok_set, combined_norm, _VIBE_SINGLE, _VIBE_MULTI))

    if not vibe_list:
        if cat_l2 in {"activewear", "sport specific clothing"} or cat_l3 in {
            "road running",
            "trail running",
            "fitness & cross-training",
            "yoga",
            "leggings",
            "sweatpants",
            "running sneakers",
            "training shorts",
            "running leggings",
        }:
            vibe_list.append("athleisure")
        elif cat_l3 in {
            "blazers",
            "suit jackets",
            "dress shirts",
            "oxford shirt",
            "pumps",
            "loafers",
        }:
            vibe_list.append("tailored")
        elif cat_l3 in {"trench coat", "chelsea boots", "leather jacket", "satchels"}:
            vibe_list.append("classic")
        else:
            vibe_list.append("casual")

    # Formality (1=athletic, 2=casual/boho/street, 3=smart-casual/classic, 4=tailored/formal)
    formality = 2
    if (
        "athleisure" in vibe_list
        or cat_l2 in {"activewear", "sport specific clothing"}
        or _FORMALITY_LOW_RE.search(combined_norm)
    ):
        formality = 1
    elif _FORMALITY_HIGH_RE.search(combined_norm):
        formality = 4
    elif "tailored" in vibe_list or cat_l3 in {
        "oxford shirt",
        "loafers",
        "loafers & slip-ons",
        "oxfords",
        "chelsea boots",
        "chelsea",
        "trench coat",
        "trench & rain",
        "satchels",
        "blouses & button-down shirts",
        "casual button-down shirts",
        "flats",
    }:
        formality = 3

    raw_price = _row_get(row, "price", 0.0)
    try:
        price = max(0.0, float(raw_price))
    except (TypeError, ValueError):
        price = 0.0

    return StyleProfile(
        colors=colors[:4],
        materials=materials[:4],
        vibes=tuple(vibe_list[:4]),
        price=round(price, 2),
        formality=formality,
    )


def export_static_outfit_tags(catalog_df: pd.DataFrame) -> dict[str, Any]:
    """Export compact per-item outfit tags & client rules for ``build_static_space.py``."""
    item_tags: list[dict[str, Any]] = []
    for row in catalog_df.itertuples(index=False):
        slot = classify_garment_slot(row)
        aud = classify_audience(row)
        prof = extract_style_profile(row)
        item_tags.append(
            {
                "item_idx": int(row.item_idx),
                "slot": slot,
                "aud": aud,
                "colors": list(prof.colors),
                "vibes": list(prof.vibes),
                "formality": int(prof.formality),
            }
        )

    outfit_rules = {
        "slots": list(OUTFIT_SLOTS),
        "slot_labels": dict(SLOT_DISPLAY_LABELS),
        "audience_compat": {k: list(v) for k, v in AUDIENCE_COMPAT_MAP.items()},
        "neutrals": sorted(NEUTRAL_COLORS),
        "clashing_color_pairs": [sorted(p) for p in CLASHING_COLOR_PAIRS],
        "compatible_color_pairs": [sorted(p) for p in COMPATIBLE_COLOR_PAIRS],
        "incompatible_vibe_pairs": [sorted(p) for p in INCOMPATIBLE_VIBE_PAIRS],
        "compatible_vibe_pairs": [sorted(p) for p in COMPATIBLE_VIBE_PAIRS],
        "mutually_exclusive_slots": {
            "one_piece": ["top", "bottom"],
            "top": ["one_piece"],
            "bottom": ["one_piece"],
        },
        "query_slot_keywords": {slot: list(kws) for slot, kws in _QUERY_SLOT_PATTERNS},
        "query_audience_keywords": {aud: list(kws) for aud, kws in _QUERY_AUDIENCE_PATTERNS},
    }
    return {"item_tags": item_tags, "outfit_rules": outfit_rules}


# ---------------------------------------------------------------------------
# Fast Cached Catalog Index for Sub-100ms Outfit Building
# ---------------------------------------------------------------------------


class _OutfitCatalogIndex:
    def __init__(
        self,
        catalog_df: pd.DataFrame,
        bayes_prior_m: float = 5.0,
    ) -> None:
        n = len(catalog_df)
        self.num_items = n
        self.slots: list[str] = []
        self.audiences: list[str] = []
        self.profiles: list[StyleProfile] = []
        self.titles: list[str] = catalog_df["title"].astype(str).tolist()
        self.brands: list[str] = catalog_df["brand"].astype(str).tolist()
        self.cat_l2s: list[str] = catalog_df["category_l2"].astype(str).tolist()
        self.cat_l3s: list[str] = catalog_df["category_l3"].astype(str).tolist()
        self.prices = catalog_df["price"].to_numpy(dtype=np.float64)
        self.image_urls: list[str] = catalog_df["image_url"].astype(str).tolist()
        self.token_sets: list[set[str]] = []

        for row in catalog_df.itertuples(index=False):
            self.slots.append(classify_garment_slot(row))
            self.audiences.append(classify_audience(row))
            self.profiles.append(extract_style_profile(row))
            self.token_sets.append(
                set(_tokenize(f"{row.title} {row.brand} {row.category_l2} {row.category_l3}"))
            )

        self.slots_arr = np.array(self.slots, dtype=object)
        self.auds_arr = np.array(self.audiences, dtype=object)

        rating_counts = catalog_df["rating_count_s1"].to_numpy(dtype=np.float64)
        avg_ratings = catalog_df["avg_rating_s1"].to_numpy(dtype=np.float64)
        valid_avg = avg_ratings[np.isfinite(avg_ratings)]
        global_mean = float(valid_avg.mean()) if len(valid_avg) > 0 else 4.2
        safe_avg = np.where(np.isfinite(avg_ratings), avg_ratings, global_mean)
        bayes = (rating_counts * safe_avg + bayes_prior_m * global_mean) / (
            rating_counts + bayes_prior_m
        )
        self.quality_bonus = (
            0.04 * np.clip(bayes - 4.0, -1.0, 1.0)
            + 0.02 * np.minimum(1.0, np.log1p(np.maximum(0.0, rating_counts)) / 6.0)
        ).astype(np.float64)

        self.slot_to_idxs: dict[str, np.ndarray] = {}
        for s in ALL_SLOTS:
            self.slot_to_idxs[s] = np.where(self.slots_arr == s)[0].astype(np.int64)

        # Optional M1 CatalogQueryIndex attached lazily
        self.query_index: Any = None


_OUTFIT_INDEX_CACHE: dict[tuple[int, str, str], _OutfitCatalogIndex] = {}


def _get_outfit_index(catalog_df: pd.DataFrame, bayes_prior_m: float = 5.0) -> _OutfitCatalogIndex:
    n = len(catalog_df)
    first_asin = str(catalog_df["parent_asin"].iloc[0]) if n > 0 else ""
    last_asin = str(catalog_df["parent_asin"].iloc[-1]) if n > 0 else ""
    key = (n, first_asin, last_asin)
    cached = _OUTFIT_INDEX_CACHE.get(key)
    if cached is not None:
        return cached
    idx = _OutfitCatalogIndex(catalog_df, bayes_prior_m=bayes_prior_m)
    if len(_OUTFIT_INDEX_CACHE) >= 4:
        _OUTFIT_INDEX_CACHE.clear()
    _OUTFIT_INDEX_CACHE[key] = idx
    return idx


def _ensure_query_index(
    catalog_df: pd.DataFrame, idx_data: _OutfitCatalogIndex, query_index: Any | None
) -> Any | None:
    if query_index is not None:
        return query_index
    if idx_data.query_index is not None:
        return idx_data.query_index
    try:
        from src.serving.query_grounding import CatalogQueryIndex

        idx_data.query_index = CatalogQueryIndex(catalog_df)
    except Exception:
        idx_data.query_index = None
    return idx_data.query_index


# ---------------------------------------------------------------------------
# Query Parsing & Anchor Resolution
# ---------------------------------------------------------------------------


def _parse_outfit_query(query_text: str | None) -> dict[str, Any]:
    """Extract target slot, audience, colors, materials, and vibes from a PT-BR/EN query."""
    if not query_text or not query_text.strip():
        return {
            "target_slots": [],
            "audience": None,
            "colors": (),
            "materials": (),
            "vibes": (),
            "tokens": [],
            "prefer_one_piece": False,
            "prefer_separates": False,
        }

    tokens = _tokenize(query_text)
    tok_set = set(tokens)
    norm_str = " ".join(tokens)

    grounding_intent: Any = None
    try:
        from src.serving.query_grounding import parse_fashion_query

        grounding_intent = parse_fashion_query(query_text)
    except Exception:
        grounding_intent = None

    target_slots: list[str] = []
    for slot, kws in _QUERY_SLOT_PATTERNS:
        if any(kw in tok_set for kw in kws):
            target_slots.append(slot)

    if grounding_intent is not None and hasattr(grounding_intent, "target_slots"):
        for s in getattr(grounding_intent, "target_slots", ()):
            s_norm = str(s).lower()
            mapped = {
                "sneakers": "footwear",
                "boots": "footwear",
                "sandals": "footwear",
                "crossbody": "bag",
                "dress": "one_piece",
                "skirt": "bottom",
                "pants": "bottom",
                "jeans": "bottom",
                "shorts": "bottom",
                "leggings": "bottom",
                "belt": "accessory",
                "sunglasses": "accessory",
                "hat": "accessory",
                "watch": "accessory",
                "jewelry": "accessory",
            }.get(s_norm, s_norm)
            if mapped in OUTFIT_SLOTS and mapped not in target_slots:
                target_slots.append(mapped)

    audience: str | None = None
    for aud, kws in _QUERY_AUDIENCE_PATTERNS:
        if any(kw in tok_set for kw in kws):
            audience = aud
            break
    if audience is None and grounding_intent is not None:
        g_aud = getattr(grounding_intent, "audience", None)
        if g_aud in AUDIENCE_COMPAT_MAP:
            audience = g_aud

    prof = extract_style_profile({"title": norm_str, "category_l2": "", "category_l3": ""})
    explicit_vibes = _match_aliases_fast(tok_set, norm_str, _VIBE_SINGLE, _VIBE_MULTI)

    prefer_one_piece = "one_piece" in target_slots or bool(
        tok_set & {"vestido", "dress", "dresses", "jumpsuit", "macacao", "romper"}
    )
    prefer_separates = bool(
        tok_set & {"saia", "skirt", "calca", "jeans", "pants", "blusa", "shirt", "top"}
    )

    return {
        "target_slots": target_slots,
        "audience": audience,
        "colors": prof.colors,
        "materials": prof.materials,
        "vibes": explicit_vibes,
        "tokens": tokens,
        "prefer_one_piece": prefer_one_piece,
        "prefer_separates": prefer_separates,
    }


def _query_lexical_scores(
    idx_data: _OutfitCatalogIndex,
    query_text: str,
    parsed: dict[str, Any],
    query_index: Any | None = None,
) -> np.ndarray:
    """Compute normalized [0, 1] query relevance scores across the catalog."""
    n = idx_data.num_items
    if query_index is not None:
        for method_name in ("score_all", "score_items", "score", "score_query"):
            fn = getattr(query_index, method_name, None)
            if callable(fn):
                try:
                    raw = np.asarray(fn(query_text), dtype=np.float64)
                    if raw.shape == (n,):
                        raw = np.maximum(0.0, raw)
                        mx = float(np.max(raw))
                        return raw / mx if mx > 1e-8 else raw
                except Exception:
                    pass

    expansions: dict[str, tuple[str, ...]] = {
        "tenis": ("sneaker", "sneakers", "shoes", "running", "casual"),
        "branco": ("white", "cream", "ivory"),
        "branca": ("white", "cream", "ivory"),
        "preto": ("black",),
        "preta": ("black",),
        "minimalista": ("minimalist", "clean", "simple"),
        "couro": ("leather",),
        "linho": ("linen",),
        "vestido": ("dress", "dresses", "midi", "maxi"),
        "saia": ("skirt", "skirts"),
        "bolsa": ("bag", "bags", "crossbody", "tote", "satchel", "handbag"),
        "jaqueta": ("jacket", "jackets", "denim", "leather"),
        "bota": ("boot", "boots", "chelsea"),
        "botas": ("boot", "boots", "chelsea"),
        "camisa": ("shirt", "shirts", "blouse", "oxford"),
        "camiseta": ("shirt", "tee", "t"),
        "bege": ("beige", "cream", "tan"),
        "azul": ("blue", "navy", "indigo"),
        "verao": ("summer", "linen", "breezy"),
        "summer": ("summer", "linen", "floral", "breezy"),
        "boho": ("boho", "bohemian", "floral", "peasant"),
    }

    groups: list[set[str]] = []
    for tok in parsed["tokens"]:
        grp = {tok}
        if tok in expansions:
            grp.update(expansions[tok])
        groups.append(grp)
    for c in parsed["colors"]:
        groups.append({c})
    for m in parsed["materials"]:
        groups.append({m})
    for v in parsed["vibes"]:
        groups.append({v})

    if not groups:
        return np.zeros(n, dtype=np.float64)

    scores = np.zeros(n, dtype=np.float64)
    n_grp = float(len(groups))
    for i, tset in enumerate(idx_data.token_sets):
        hits = sum(1 for g in groups if g & tset)
        if hits > 0:
            scores[i] = hits / n_grp
    return scores


def _resolve_query_anchor(
    idx_data: _OutfitCatalogIndex,
    item_fused_emb: np.ndarray,
    item_txt_emb: np.ndarray | None,
    query_text: str,
    parsed: dict[str, Any],
    query_index: Any | None = None,
) -> tuple[int, np.ndarray | None]:
    """Select the primary anchor item matching a query-only request."""
    lex_scores = _query_lexical_scores(idx_data, query_text, parsed, query_index=query_index)

    non_excl = idx_data.slots_arr != "excluded"
    cand_mask = non_excl.copy()

    target_slots = parsed["target_slots"]
    if target_slots:
        slot_mask = np.isin(idx_data.slots_arr, target_slots)
        if np.any(slot_mask & non_excl):
            cand_mask &= slot_mask

    req_aud = parsed["audience"]
    if req_aud in AUDIENCE_COMPAT_MAP:
        allowed = set(AUDIENCE_COMPAT_MAP[req_aud])
        aud_mask = np.isin(idx_data.auds_arr, list(allowed))
        if np.any(cand_mask & aud_mask):
            cand_mask &= aud_mask
    else:
        adult_mask = idx_data.auds_arr != "kids"
        if np.any(cand_mask & adult_mask):
            cand_mask &= adult_mask

    cand_idxs = np.where(cand_mask)[0]
    if len(cand_idxs) == 0:
        cand_idxs = np.where(non_excl)[0]
    if len(cand_idxs) == 0:
        cand_idxs = np.arange(idx_data.num_items, dtype=np.int64)

    # Dense query centroid (M1 encode_text_centroid if available, else linear top-match centroid)
    emb_space = item_txt_emb if item_txt_emb is not None else item_fused_emb
    query_vec: np.ndarray | None = None
    if query_index is not None and hasattr(query_index, "encode_text_centroid"):
        try:
            q_vec, has_match = query_index.encode_text_centroid(query_text, emb_space)
            if has_match:
                query_vec = np.asarray(q_vec, dtype=np.float32)
        except Exception:
            query_vec = None

    if query_vec is None:
        cand_lex = lex_scores[cand_idxs]
        pos_mask = cand_lex > 0
        if np.any(pos_mask):
            pos_idxs = cand_idxs[pos_mask]
            pos_scores = cand_lex[pos_mask]
            top_n = min(15, len(pos_idxs))
            top_pos = np.argsort(-pos_scores)[:top_n]
            weights = np.maximum(pos_scores[top_pos], 1e-3).astype(np.float32)
            query_vec = l2_normalize((emb_space[pos_idxs[top_pos]] * weights[:, None]).sum(axis=0))

    cand_lex = lex_scores[cand_idxs]
    attr_bonus = np.zeros(len(cand_idxs), dtype=np.float64)
    q_colors = set(parsed["colors"])
    q_mats = set(parsed["materials"])
    q_vibes = set(parsed["vibes"])
    for local_i, item_i in enumerate(cand_idxs):
        prof = idx_data.profiles[int(item_i)]
        if q_colors:
            if q_colors & set(prof.colors):
                attr_bonus[local_i] += 0.24
            elif prof.colors:
                attr_bonus[local_i] -= 0.08
        if q_mats and (q_mats & set(prof.materials)):
            attr_bonus[local_i] += 0.14
        if q_vibes and (q_vibes & set(prof.vibes)):
            attr_bonus[local_i] += 0.14

    dense_sim = (
        (item_fused_emb[cand_idxs] @ query_vec).astype(np.float64)
        if query_vec is not None
        else np.zeros(len(cand_idxs), dtype=np.float64)
    )
    total = (
        0.55 * cand_lex + 0.30 * dense_sim + attr_bonus + 0.5 * idx_data.quality_bonus[cand_idxs]
    )
    best_local = int(np.argmax(total))
    return int(cand_idxs[best_local]), query_vec


# ---------------------------------------------------------------------------
# Style Compatibility Scoring
# ---------------------------------------------------------------------------


def _color_harmony_score(
    seed_colors: set[str],
    cand_colors: tuple[str, ...],
) -> tuple[float, str | None]:
    if not seed_colors or not cand_colors:
        return 0.02, None

    cand_set = set(cand_colors)
    shared = seed_colors & cand_set
    if shared:
        c_label = next(iter(sorted(shared))).title()
        return 0.10, f"Tonal {c_label} color harmony"

    seed_neutrals = seed_colors & NEUTRAL_COLORS
    cand_neutrals = cand_set & NEUTRAL_COLORS
    if seed_neutrals and cand_neutrals:
        s_c = next(iter(sorted(seed_neutrals))).title()
        c_c = next(iter(sorted(cand_neutrals))).title()
        return 0.09, f"Neutral palette match ({s_c} + {c_c})"

    if (seed_neutrals and not cand_neutrals) or (cand_neutrals and not seed_neutrals):
        return 0.07, "Balanced neutral + accent palette"

    for sc in seed_colors:
        for cc in cand_set:
            pair = frozenset({sc, cc})
            if pair in COMPATIBLE_COLOR_PAIRS:
                return 0.06, f"Complementary colors ({sc.title()} + {cc.title()})"
            if pair in CLASHING_COLOR_PAIRS:
                return -0.05, None

    return 0.01, None


def _vibe_formality_score(
    seed_vibes: set[str],
    seed_formality: float,
    cand_prof: StyleProfile,
    cand_title_lower: str,
    cand_cat_l3_lower: str,
    query_vibes: set[str],
    query_tokens: set[str],
    is_summer_or_light_look: bool = False,
    is_winter_look: bool = False,
) -> tuple[float, str | None]:
    target_vibes = seed_vibes | query_vibes
    cand_vibe_set = set(cand_prof.vibes)
    score = 0.0
    driver: str | None = None

    shared = target_vibes & cand_vibe_set
    if shared:
        score += 0.10 + 0.03 * min(2, len(shared) - 1)
        v_labels = " / ".join(v.title() for v in sorted(shared)[:2])
        driver = f"Aligned {v_labels} vibe"
    else:
        compat_hit = False
        incompat_hit = False
        for tv in target_vibes:
            for cv in cand_vibe_set:
                pair = frozenset({tv, cv})
                if pair in COMPATIBLE_VIBE_PAIRS:
                    compat_hit = True
                if pair in INCOMPATIBLE_VIBE_PAIRS:
                    incompat_hit = True
        if incompat_hit:
            score -= 0.14
        elif compat_hit:
            score += 0.05
            driver = "Compatible aesthetic tone"

    f_gap = abs(seed_formality - float(cand_prof.formality))
    if f_gap <= 0.5:
        score += 0.06
        if driver is None:
            driver = "Matching formality level"
    elif f_gap <= 1.2:
        score += 0.02
    elif f_gap >= 2.5:
        score -= 0.20
    else:
        score -= 0.08

    # Targeted cross-style & seasonal shoe clash guards
    if _SHOWER_POOL_SHOE_RE.search(cand_title_lower):
        score -= 0.35

    is_ultra_casual_shoe = bool(
        cand_cat_l3_lower
        in {"flip-flops", "mules & clogs", "clogs & mules", "water shoes", "slides"}
        or _ULTRA_CASUAL_SHOE_RE.search(cand_title_lower)
    )
    if is_ultra_casual_shoe and (
        target_vibes & {"tailored", "boho", "minimalist"} or seed_formality >= 2.5
    ):
        score -= 0.18

    is_winter_heavy_boot = bool(
        cand_cat_l3_lower in _WINTER_BOOT_L3 or _WINTER_HEAVY_BOOT_RE.search(cand_title_lower)
    )
    if is_winter_heavy_boot and not is_winter_look:
        if is_summer_or_light_look:
            score -= 0.36
        elif (
            cand_cat_l3_lower
            in {"snow boots", "rain boots", "rain footwear", "rain", "snow & cold weather"}
            or re.search(
                r"\b(snow\s+boots?|rain\s+boots?|winter\s+boots?|fur[\s-]+lined|shearling)\b",
                cand_title_lower,
            )
        ):
            score -= 0.35

    is_outdoor_rugged_shoe = bool(
        cand_cat_l3_lower
        in {
            "hiking boots",
            "hiking shoes",
            "trail running",
            "snow boots",
            "rain boots",
            "backpacking boots",
            "snow & cold weather",
        }
        or _OUTDOOR_RUGGED_SHOE_RE.search(cand_title_lower)
    )
    if is_outdoor_rugged_shoe and (
        (target_vibes & {"boho", "tailored", "minimalist"})
        or is_summer_or_light_look
        or bool(query_tokens & {"summer", "verao", "boho", "dress", "vestido", "minimalista"})
    ):
        score -= 0.28

    is_formal_heel = bool(
        cand_cat_l3_lower in {"pumps", "heeled sandals"} or _FORMAL_HEEL_RE.search(cand_title_lower)
    )
    if is_formal_heel and ("athleisure" in target_vibes or seed_formality <= 1.3):
        score -= 0.18

    return score, driver


def _price_coherence_score(seed_price: float, cand_price: float) -> tuple[float, str | None]:
    if seed_price <= 0.0 or cand_price <= 0.0:
        return 0.0, None
    diff = abs(math.log1p(seed_price) - math.log1p(cand_price))
    if diff <= 0.70:
        return 0.04, f"Coherent price tier (${cand_price:.0f})"
    if diff <= 1.35:
        return 0.0, None
    return -0.04 * min(2.0, diff - 1.35), None


def _build_candidate(
    idx_data: _OutfitCatalogIndex,
    item_idx: int,
    score: float,
    multimodal_sim: float,
    is_anchor: bool,
    drivers: list[str],
) -> OutfitCandidate:
    prof = idx_data.profiles[item_idx]
    return OutfitCandidate(
        item_idx=int(item_idx),
        slot=idx_data.slots[item_idx],
        audience=idx_data.audiences[item_idx],
        title=idx_data.titles[item_idx],
        brand=idx_data.brands[item_idx],
        category_l2=idx_data.cat_l2s[item_idx],
        category_l3=idx_data.cat_l3s[item_idx],
        price=float(idx_data.prices[item_idx]),
        image_url=idx_data.image_urls[item_idx],
        score=round(float(score), 4),
        multimodal_sim=round(float(multimodal_sim), 4),
        is_anchor=is_anchor,
        colors=list(prof.colors),
        vibes=list(prof.vibes),
        drivers=drivers,
    )


# ---------------------------------------------------------------------------
# Public Outfit Builder Entrypoint
# ---------------------------------------------------------------------------


def build_outfit(
    catalog_df: pd.DataFrame,
    item_img_emb: np.ndarray,
    item_fused_emb: np.ndarray,
    seed_item_idxs: Sequence[int] = (),
    query_text: str | None = None,
    target_slots: Sequence[str] | None = None,
    top_per_slot: int = 4,
    query_index: Any | None = None,
    item_txt_emb: np.ndarray | None = None,
    bayes_prior_m: float = 5.0,
) -> OutfitResponse:
    """Build complementary slot-by-slot outfit recommendations from seed(s) and/or query."""
    n_items = len(catalog_df)
    if n_items == 0:
        raise ValueError("catalog_df cannot be empty")

    idx_data = _get_outfit_index(catalog_df, bayes_prior_m=bayes_prior_m)
    parsed = _parse_outfit_query(query_text)

    # 1. Resolve anchor items (either from seed_item_idxs or query-only resolution)
    clean_seeds = [int(i) for i in seed_item_idxs if 0 <= int(i) < n_items]
    seen_s: set[int] = set()
    anchor_idxs: list[int] = []
    for i in clean_seeds:
        if i not in seen_s:
            seen_s.add(i)
            anchor_idxs.append(i)

    query_vec: np.ndarray | None = None
    if not anchor_idxs:
        if query_text and query_text.strip():
            resolved_qindex = _ensure_query_index(catalog_df, idx_data, query_index)
            anchor_idx, query_vec = _resolve_query_anchor(
                idx_data=idx_data,
                item_fused_emb=item_fused_emb,
                item_txt_emb=item_txt_emb,
                query_text=query_text.strip(),
                parsed=parsed,
                query_index=resolved_qindex,
            )
            anchor_idxs = [anchor_idx]
        else:
            non_excl = np.where((idx_data.slots_arr != "excluded") & (idx_data.auds_arr != "kids"))[
                0
            ]
            if len(non_excl) == 0:
                non_excl = np.arange(n_items, dtype=np.int64)
            best = int(non_excl[np.argmax(idx_data.quality_bonus[non_excl])])
            anchor_idxs = [best]

    anchor_set = set(anchor_idxs)
    anchor_items = [
        _build_candidate(
            idx_data=idx_data,
            item_idx=i,
            score=1.0,
            multimodal_sim=1.0,
            is_anchor=True,
            drivers=[
                "Selected anchor piece"
                if not (query_text and not clean_seeds)
                else "Query anchor piece"
            ],
        )
        for i in anchor_idxs
    ]

    # 2. Effective audience & seed profile aggregation
    seed_auds = [idx_data.audiences[i] for i in anchor_idxs]
    if "kids" in seed_auds and not any(a in {"women", "men"} for a in seed_auds):
        effective_aud = "kids"
    elif "women" in seed_auds and "men" not in seed_auds:
        effective_aud = "women"
    elif "men" in seed_auds and "women" not in seed_auds:
        effective_aud = "men"
    else:
        effective_aud = (
            parsed["audience"] if parsed["audience"] in AUDIENCE_COMPAT_MAP else "unisex"
        )

    seed_colors: set[str] = set()
    seed_vibes: set[str] = set()
    seed_formalities: list[int] = []
    seed_prices: list[float] = []
    for i in anchor_idxs:
        prof = idx_data.profiles[i]
        seed_colors.update(prof.colors)
        seed_vibes.update(prof.vibes)
        seed_formalities.append(prof.formality)
        if prof.price > 0:
            seed_prices.append(prof.price)

    seed_colors.update(parsed["colors"])
    query_vibes = set(parsed["vibes"])
    query_tokens = set(parsed["tokens"])
    seed_formality = float(np.mean(seed_formalities)) if seed_formalities else 2.0
    seed_price = float(np.mean(seed_prices)) if seed_prices else 0.0

    anchor_text_norm = _strip_accents(
        " ".join(
            f"{idx_data.titles[i]} {idx_data.cat_l3s[i]}".lower() for i in anchor_idxs
        )
    )
    summer_q_tokens = {
        "summer",
        "verao",
        "boho",
        "sundress",
        "floral",
        "linen",
        "linho",
        "beach",
        "praia",
    }
    is_summer_or_light_look = bool(
        (query_tokens & summer_q_tokens)
        or ("boho" in (seed_vibes | query_vibes))
        or _SUMMER_SEED_CUE_RE.search(anchor_text_norm)
    )
    is_winter_look = bool(
        (query_tokens & {"winter", "inverno", "snow", "cold", "rain"})
        or _WINTER_SEED_CUE_RE.search(anchor_text_norm)
    )

    # 3. Determine open slots and enforce one_piece vs (top + bottom) exclusivity
    seed_slots = {idx_data.slots[i] for i in anchor_idxs if idx_data.slots[i] != "excluded"}
    requested_slots = (
        [s for s in target_slots if s in OUTFIT_SLOTS] if target_slots else list(OUTFIT_SLOTS)
    )

    excluded_slots: list[str] = []
    if "one_piece" in seed_slots:
        excluded_slots.extend(["top", "bottom"])
    elif "top" in seed_slots or "bottom" in seed_slots:
        excluded_slots.append("one_piece")

    open_slots = [
        s for s in requested_slots if s not in seed_slots and s not in set(excluded_slots)
    ]

    anchor_img_vec = l2_normalize(item_img_emb[anchor_idxs].mean(axis=0))
    anchor_fused_vec = l2_normalize(item_fused_emb[anchor_idxs].mean(axis=0))
    if query_vec is not None:
        target_fused_vec = l2_normalize(0.75 * anchor_fused_vec + 0.25 * query_vec)
    else:
        target_fused_vec = anchor_fused_vec

    # 4. Score complementary candidates per open slot
    allowed_auds = list(AUDIENCE_COMPAT_MAP.get(effective_aud, ("women", "men", "unisex")))
    slot_raw_scored: dict[str, list[tuple[float, int, float, list[str], str]]] = {}

    for slot in open_slots:
        slot_pool = idx_data.slot_to_idxs.get(slot, np.empty(0, dtype=np.int64))
        if len(slot_pool) == 0:
            continue

        aud_mask = np.isin(idx_data.auds_arr[slot_pool], allowed_auds)
        if anchor_set:
            not_anchor = np.array([int(i) not in anchor_set for i in slot_pool], dtype=bool)
            mask = aud_mask & not_anchor
        else:
            mask = aud_mask

        cand_idxs = slot_pool[mask]
        if len(cand_idxs) == 0:
            continue

        img_sims = (item_img_emb[cand_idxs] @ anchor_img_vec).astype(np.float64)
        fused_sims = (item_fused_emb[cand_idxs] @ target_fused_vec).astype(np.float64)
        mm_sims = 0.45 * img_sims + 0.55 * fused_sims

        scored: list[tuple[float, int, float, list[str], str]] = []
        for local_i, item_i in enumerate(cand_idxs):
            i_int = int(item_i)
            prof = idx_data.profiles[i_int]
            mm = float(mm_sims[local_i])

            c_score, c_drv = _color_harmony_score(seed_colors, prof.colors)
            v_score, v_drv = _vibe_formality_score(
                seed_vibes=seed_vibes,
                seed_formality=seed_formality,
                cand_prof=prof,
                cand_title_lower=idx_data.titles[i_int].lower(),
                cand_cat_l3_lower=idx_data.cat_l3s[i_int].lower(),
                query_vibes=query_vibes,
                query_tokens=query_tokens,
                is_summer_or_light_look=is_summer_or_light_look,
                is_winter_look=is_winter_look,
            )
            p_score, p_drv = _price_coherence_score(seed_price, prof.price)
            q_score = float(idx_data.quality_bonus[i_int])

            total_score = mm + c_score + v_score + p_score + q_score

            drivers: list[str] = [f"Visual & style match ({mm:.2f})"]
            if c_drv:
                drivers.append(c_drv)
            if v_drv:
                drivers.append(v_drv)
            if p_drv:
                drivers.append(p_drv)
            cand_aud = idx_data.audiences[i_int]
            drivers.append(f"Compatible {cand_aud.title()} fit")

            scored.append((total_score, i_int, mm, drivers[:4], cand_aud))

        scored.sort(key=lambda x: x[0], reverse=True)
        slot_raw_scored[slot] = scored

    # Enforce strict no-(men+women) mixing when effective_aud == "unisex":
    # choose coherent gender preference from primary garment tracks and restrict all slots.
    if effective_aud == "unisex" and slot_raw_scored:
        def _best_for_track(slot_name: str, track_aud: str) -> float | None:
            allowed_track = {track_aud, "unisex"}
            for sc, _, _, _, c_aud in slot_raw_scored.get(slot_name, ()):
                if c_aud in allowed_track:
                    return sc
            return None

        women_parts = [
            s
            for s in (
                _best_for_track("top", "women"),
                _best_for_track("bottom", "women"),
                _best_for_track("footwear", "women"),
                _best_for_track("one_piece", "women"),
            )
            if s is not None
        ]
        men_parts = [
            s
            for s in (
                _best_for_track("top", "men"),
                _best_for_track("bottom", "men"),
                _best_for_track("footwear", "men"),
            )
            if s is not None
        ]
        women_track_score = float(np.mean(women_parts)) if women_parts else -1e9
        men_track_score = float(np.mean(men_parts)) if men_parts else -1e9
        look_gender_pref = "women" if women_track_score >= men_track_score else "men"
        coherent_auds = {look_gender_pref, "unisex"}
    else:
        coherent_auds = set(allowed_auds)

    slots_out: dict[str, list[OutfitCandidate]] = {}
    for slot, scored in slot_raw_scored.items():
        filtered_scored = [entry for entry in scored if entry[4] in coherent_auds]
        if not filtered_scored:
            continue
        chosen: list[OutfitCandidate] = []
        brand_counts: dict[str, int] = {}
        top_pool = filtered_scored[: max(top_per_slot * 4, 24)]
        remaining_pool = list(top_pool)
        while remaining_pool and len(chosen) < top_per_slot:
            best_pos = 0
            best_adj = -1e9
            for pos, (sc, i_int, _, _, _) in enumerate(remaining_pool):
                b = idx_data.brands[i_int].lower()
                adj = sc - 0.03 * brand_counts.get(b, 0)
                if adj > best_adj:
                    best_adj = adj
                    best_pos = pos
            sc, i_int, mm, drvs, _ = remaining_pool.pop(best_pos)
            b = idx_data.brands[i_int].lower()
            brand_counts[b] = brand_counts.get(b, 0) + 1
            chosen.append(
                _build_candidate(
                    idx_data=idx_data,
                    item_idx=i_int,
                    score=sc,
                    multimodal_sim=mm,
                    is_anchor=False,
                    drivers=drvs,
                )
            )
        if chosen:
            slots_out[slot] = chosen

    # 5. Assemble complete_look enforcing one_piece vs (top + bottom) exclusivity
    chosen_slots_for_look = set(slots_out.keys())
    if "one_piece" in chosen_slots_for_look and (
        "top" in chosen_slots_for_look or "bottom" in chosen_slots_for_look
    ):
        one_score = slots_out["one_piece"][0].score
        if parsed["prefer_one_piece"]:
            one_score += 0.12
        sep_parts = []
        if "top" in slots_out:
            sep_parts.append(slots_out["top"][0].score)
        if "bottom" in slots_out:
            sep_parts.append(slots_out["bottom"][0].score)
        sep_score = float(np.mean(sep_parts)) if sep_parts else -1e9
        if parsed["prefer_separates"]:
            sep_score += 0.12
        if not parsed["prefer_one_piece"] and not (
            query_tokens & {"dress", "vestido", "jumpsuit", "romper", "boho", "cocktail"}
        ):
            vibe_union = seed_vibes | query_vibes
            if (
                vibe_union & {"casual", "minimalist", "streetwear", "athleisure"}
                or "footwear" in seed_slots
            ):
                sep_score += 0.08

        if one_score >= sep_score:
            chosen_slots_for_look.discard("top")
            chosen_slots_for_look.discard("bottom")
            if "top" not in excluded_slots:
                excluded_slots.append("top")
            if "bottom" not in excluded_slots:
                excluded_slots.append("bottom")
        else:
            chosen_slots_for_look.discard("one_piece")
            if "one_piece" not in excluded_slots:
                excluded_slots.append("one_piece")

    slot_to_look_item: dict[str, OutfitCandidate] = {}
    extra_anchors: list[OutfitCandidate] = []
    for anch in anchor_items:
        if anch.slot in OUTFIT_SLOTS and anch.slot not in slot_to_look_item:
            slot_to_look_item[anch.slot] = anch
        else:
            extra_anchors.append(anch)

    for slot in OUTFIT_SLOTS:
        if slot in slot_to_look_item:
            continue
        if slot in chosen_slots_for_look and slot in slots_out and slots_out[slot]:
            slot_to_look_item[slot] = slots_out[slot][0]

    complete_look: list[OutfitCandidate] = []
    seen_look_idxs: set[int] = set()
    for slot in OUTFIT_SLOTS:
        cand = slot_to_look_item.get(slot)
        if cand is not None and cand.item_idx not in seen_look_idxs:
            seen_look_idxs.add(cand.item_idx)
            complete_look.append(cand)
    for anch in extra_anchors:
        if anch.item_idx not in seen_look_idxs:
            seen_look_idxs.add(anch.item_idx)
            complete_look.append(anch)

    return OutfitResponse(
        anchor_items=anchor_items,
        effective_audience=effective_aud,
        query_text=query_text.strip() if query_text and query_text.strip() else None,
        slots=slots_out,
        complete_look=complete_look,
        excluded_slots=excluded_slots,
    )
