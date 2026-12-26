/* Client-side Two-Stage Multimodal RecSys + Bilingual Intent Grounding + TreeSHAP X-Ray + Montar Look */

const FEATURE_LABELS = {
  stage1_score: "Stage 1 Cosine",
  sim_img_uvec: "Visual-User Sim",
  sim_txt_uvec: "Text-User Sim",
  sim_last_click: "Last-Click Sim",
  sim_max_hist5: "Max Recent-5 Sim",
  sim_mean_hist5: "Mean Recent-5 Sim",
  sim_img_last_click: "Visual Last-Click",
  cat_l2_match_rate: "L2 Category Affinity",
  cat_l3_match_last: "L3 Subcat Match",
  brand_match_rate: "Brand Affinity",
  price_log: "Log Price",
  price_rel_diff: "Price vs History",
  rating_count_s1_log: "Train Popularity",
  avg_rating_s1: "Train Avg Rating",
  bayes_rating_s1: "Bayesian Rating",
  als_score: "ALS Collab Score",
  ease_score: "EASE^R Collab Score",
  history_len: "Session Clicks",
};

const EXAMPLE_QUERIES = [
  "tênis minimalista branco casual",
  "jaqueta jeans oversized estilo streetwear",
  "tailored black leather boots",
  "vestido midi de linho bege boho",
  "minimalist black leather crossbody bag",
];

const OUTFIT_EXAMPLE_QUERIES = [
  "tênis minimalista branco casual",
  "boho summer dress",
  "minimalist black leather crossbody bag",
  "tailored office blazer",
];

let DEMO = null;
let ITEM_BY_IDX = new Map();
let INDEX = null;
let STATE = {
  queryText: "",
  history: [],
  activeTab: "storefront",
  lastResp: null,
  lookSeedIdx: null,
  lookQuery: "",
  lookSwaps: {},
};
let BENCHMARK_RENDERED = false;

function nowMs() {
  if (typeof globalThis !== "undefined" && globalThis.performance && typeof globalThis.performance.now === "function") {
    return globalThis.performance.now();
  }
  return Date.now();
}

function escapeHtml(text) {
  return String(text ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function stripAccents(str) {
  return String(str || "")
    .normalize("NFKD")
    .replace(/[\u0300-\u036f]/g, "");
}

function tokenize(str) {
  const cleaned = stripAccents(String(str || "").toLowerCase());
  return cleaned.match(/[a-z0-9]+/g) || [];
}

function stemToken(tok, singularOverrides) {
  if (singularOverrides && singularOverrides[tok]) return singularOverrides[tok];
  if (tok.length > 4 && tok.endsWith("ies")) return `${tok.slice(0, -3)}y`;
  if (tok.length > 4 && tok.endsWith("es") && !/(ses|xes|zes)$/.test(tok)) return tok.slice(0, -1);
  if (tok.length > 3 && tok.endsWith("s") && !/(ss|us|is)$/.test(tok)) return tok.slice(0, -1);
  return tok;
}

function clamp(val, lo, hi) {
  return Math.max(lo, Math.min(hi, val));
}

function l2Normalize(vec) {
  let normSq = 0;
  for (let i = 0; i < vec.length; i += 1) {
    normSq += vec[i] * vec[i];
  }
  const norm = Math.sqrt(normSq);
  const out = new Float32Array(vec.length);
  if (norm < 1e-12) return out;
  for (let i = 0; i < vec.length; i += 1) {
    out[i] = vec[i] / norm;
  }
  return out;
}

function dotProd(a, b) {
  if (!a || !b) return 0;
  const n = Math.min(a.length, b.length);
  let sum = 0;
  for (let i = 0; i < n; i += 1) {
    sum += a[i] * b[i];
  }
  return sum;
}

// Regexes mirroring src/serving/query_grounding.py for sub-slot accuracy
const RE_KIDS = /\b(?:baby(?!\s+(?:blue|pink|yellow|green|doll|terry|soft)\b)|toddler|infant|newborn|unisex-child|little kid|big kid|kids'?|children'?s?|youth|boys'?|girls'?)\b/;
const RE_WOMEN = /\b(?:women'?s?|womens|ladies|lady|female)\b/;
const RE_MEN = /\b(?:men'?s?|mens|male)\b/;
const RE_NON_FOOTWEAR_GUARD = /\b(?:sock|socks|shoelace|shoelaces|lace|insole|insoles|polish|shoe care|shoe horn|shoe tree|earring|earrings|necklace|bracelet|sunglasses|backpack|sackpack|wallet|money clip|umbrella|skirt|dress|shirt|hoodie|jacket)\b/;
const RE_FOOTWEAR_TITLE = /\b(?:sneaker|sneakers|shoe|shoes|boot|boots|bootie|booties|loafer|loafers|sandal|sandals|clog|clogs|slipper|slippers|heel|heels|pump|pumps|oxford|oxfords|moccasin|espadrille|trainer|trainers|running shoe|tennis shoe|slip-on)\b/;
const RE_SNEAKER_TITLE = /\b(?:sneaker|sneakers|trainer|trainers|running|tennis|cross[- ]?train|walking shoe|skate shoe|basketball shoe|fashion sneaker|casual sneaker)\b/;
const RE_CLOG_MULE_SLIPPER = /\b(?:clog|clogs|mule|mules|slipper|slippers|flip[- ]?flop|flip[- ]?flops)\b/;
const RE_BOOT = /\b(?:boot|boots|bootie|booties|chelsea|chukka|combat boot)\b/;
const RE_LOAFER = /\b(?:loafer|loafers|moccasin|slip-on|oxford|derby)\b/;
const RE_SANDAL = /\b(?:sandal|sandals|flip[- ]?flop|flip[- ]?flops|slide|slides)\b/;
const RE_HEEL = /\b(?:heel|heels|pump|pumps|stiletto|wedge|wedges)\b/;
const RE_BAG_TITLE = /\b(?:handbag|handbags|crossbody|cross[- ]?body|tote|satchel|purse|shoulder bag|messenger bag|backpack|sackpack|rucksack|daypack|clutch|hobo bag|wristlet|duffel|bag)\b/;
const RE_WALLET = /\b(?:wallet|wallets|money clip|card ?holder|billfold)\b/;
const RE_CROSSBODY = /\b(?:crossbody|cross[- ]?body|messenger|sling)\b/;
const RE_BACKPACK = /\b(?:backpack|backpacks|sackpack|rucksack|daypack)\b/;
const RE_TOTE = /\b(?:tote|totes)\b/;
const RE_CLUTCH = /\b(?:clutch|clutches|wristlet|evening bag)\b/;
const RE_SHOULDER_BAG = /\b(?:shoulder bag|hobo|satchel)\b/;
const RE_DRESS_TITLE = /\b(?:dress|dresses|sundress|maxi dress|midi dress|wrap dress|gown|romper|jumpsuit)\b/;
const DEFAULT_DRESS_FALSE_PATTERN = "\\b(?:dress\\s+(?:shirts?|pants?|trousers?|chinos?|slacks?|shoes?|boots?|oxfords?|loafers?|socks?|belts?|vests?|watches?|hats?|fedoras?|caps?|coats?|jackets?|blazers?|tuxedos?))\\b";
const DEFAULT_DRESS_FALSE_L3 = ["dress", "dress shirts", "dress pants", "dress shoes", "fedoras"];
const RE_OUTERWEAR_TITLE = /\b(?:jacket|jackets|coat|coats|trench|puffer|parka|blazer|windbreaker|anorak|overcoat)\b/;
const RE_TOP_TITLE = /\b(?:shirt|shirts|t-shirt|tshirt|tee|tees|blouse|tunic|sweater|pullover|hoodie|sweatshirt|tank|camisole|polo|cardigan)\b/;
const RE_BOTTOM_TITLE = /\b(?:jeans|pants|trousers|skirt|skirts|shorts|legging|leggings|sweatpants|joggers|chinos|slacks)\b/;
const RE_JEWELRY = /\b(?:earring|earrings|necklace|bracelet|pendant|brooch|anklet|stud earrings?|hoop earrings?|jewelry)\b/;
const RE_WATCH = /\b(?:watch|watches|wrist watch|smartwatch|timepiece)\b/;
const RE_SUNGLASSES = /\b(?:sunglasses|sunglass|eyewear)\b/;
const RE_BELT = /\b(?:belt|belts)\b/;
const RE_HAT = /\b(?:hat|hats|cap|caps|beanie|beanies|fedora|skullie|skullies)\b/;
const RE_EXCLUDED_NON_OUTFIT = /\b(?:underwear|briefs|panties|bra|bras|lingerie|sock|socks|hosiery|nightgown|sleepshirt|pajama|shoe care|shoe polish|shoelace|shoelaces|insole|insoles|shoe horn|shoe tree|costume|umbrella)\b/;
const RE_EXCLUDED_OUTFIT_COMBO = /\b(?:[2-9][\s-]*piece|two[\s-]*piece|tracksuit|sweatsuit|jogger\s+set|outfit\s+set|backpack\s+purse|convertible\s+backpack|multipack|multi[\s-]*pack|(?:[2-9]|1[0-9])[\s-]*pack|classic\s+tv|barber\s+shop|andy\s+griffith|star\s+trek|captain\s+america|best\s+dad\s+ever|funny\s+unisex|graphic\s+t[\s-]*shirt|novelty\s+t[\s-]*shirt|funny\s+t[\s-]*shirt)\b/;
const RE_ULTRA_CASUAL_SHOE = /\b(?:flip[- ]?flops?|clogs?|mules?|slides?|slippers?|crocs|water shoes?)\b/;
const RE_SHOWER_POOL_SHOE = /\b(?:shower\s+(?:sandals?|shoes?|slides?)|pool\s+(?:slides?|sandals?|shoes?)|aqua\s+shoes?|water\s+shoes?|beach\s+clogs?)\b/;
const RE_WINTER_HEAVY_BOOT = /\b(?:rain\s+boots?|snow\s+boots?|winter\s+boots?|fur[\s-]+lined|faux[\s-]+fur|shearling|knee[\s-]+high|over[\s-]+the[\s-]+knee|fall\s+weather|cold\s+weather)\b/;
const WINTER_BOOT_L3 = new Set([
  "snow boots", "rain boots", "rain footwear", "snow & cold weather",
  "knee-high", "over-the-knee", "shearling", "mid-calf", "rain",
]);
const RE_SUMMER_SEED_CUE = /\b(?:summer|sundress|boho|bohemian|floral|sleeveless|chiffon|linen|short[\s-]+sleeve|t-shirt|tee|tank\s+top|cami|camisole|sandal)\b/;
const RE_WINTER_SEED_CUE = /\b(?:winter|snow|rain|cold|puffer|parka|wool|coat|fleece|shearling|beanie|gloves)\b/;
const RE_OUTDOOR_RUGGED_SHOE = /\b(?:hiking|trail running|backpacking|snow boot|rain boot|work boot|steel toe|combat boot)\b/;
const RE_FORMAL_HEEL = /\b(?:stiletto|high heel|pump|pumps|heeled sandal|platform)\b/;

const FOOTWEAR_L2 = new Set(["shoes", "boot shop", "footwear", "kids shoes", "kids shoes union"]);
const FOOTWEAR_L3_EXACT = new Set([
  "sneakers", "fashion sneakers", "running sneakers", "casual sneakers", "road running",
  "walking", "athletic", "fitness & cross-training", "basketball", "cycling", "golf",
  "racquet sports", "boots", "chelsea", "chelsea boots", "ankle & bootie", "chukka",
  "combat", "motorcycle", "motorcycle & combat", "hiking boots", "hiking shoes",
  "hiking & trekking", "backpacking boots", "rain boots", "equestrian sport boots",
  "fire & safety boots", "knee-high", "mid-calf", "over-the-knee", "loafers",
  "loafers & slip-ons", "flats", "pumps", "platforms & wedges", "heeled sandals",
  "sandals", "flip-flops", "slippers", "clogs & mules", "mules & clogs", "oxfords",
  "oxford & derby", "ballet & dance", "dance",
]);
const BAG_L2 = new Set(["handbags & wallets", "handbags & shoulder bags", "backpacks", "gym bags", "luggage", "luggage & travel gear"]);
const BAG_L3 = new Set([
  "crossbody bags", "crossbody bag", "shoulder bags", "totes", "satchels",
  "hobo bags", "clutches", "evening bags", "wristlets", "fashion backpacks",
  "messenger bags", "backpacks", "kids' backpacks",
]);

function buildClientIndex() {
  if (!DEMO || !Array.isArray(DEMO.items)) {
    INDEX = null;
    return;
  }
  const rules = DEMO.intent_rules || {};
  const singularOverrides = rules.singular_overrides || {};
  const compositeL2 = new Set(rules.composite_l2_labels || []);
  const dressFalseRe = new RegExp(rules.dress_false_pattern || DEFAULT_DRESS_FALSE_PATTERN);
  const dressFalseL3 = new Set(rules.dress_false_l3_labels || DEFAULT_DRESS_FALSE_L3);

  const n = DEMO.items.length;
  const titlePostings = new Map();
  const l3Postings = new Map();
  const l2Postings = new Map();
  const brandPostings = new Map();
  const allDocSets = new Map();
  const titleLens = new Float32Array(n);

  const slotNames = [
    "footwear", "sneakers", "boots", "clogs", "sandals", "slippers", "loafers", "heels",
    "bag", "crossbody", "backpack", "tote", "clutch", "shoulder_bag", "wallet",
    "dress", "dress_false", "outerwear", "top", "bottom", "skirt", "pants", "jeans", "shorts", "leggings",
    "jacket", "coat", "shirt", "hoodie", "jewelry", "watch", "sunglasses", "belt", "hat",
    "accessory", "kids", "women", "men", "excluded_non_clothing",
  ];
  const slotMasks = {};
  for (const s of slotNames) {
    slotMasks[s] = new Uint8Array(n);
  }

  const addPost = (map, tok, idx) => {
    let arr = map.get(tok);
    if (!arr) {
      arr = [];
      map.set(tok, arr);
    }
    arr.push(idx);
    let docSet = allDocSets.get(tok);
    if (!docSet) {
      docSet = new Set();
      allDocSets.set(tok, docSet);
    }
    docSet.add(idx);
  };

  for (let idx = 0; idx < n; idx += 1) {
    const it = DEMO.items[idx];
    const titleLow = stripAccents(String(it.title || "").toLowerCase());
    const l2Low = stripAccents(String(it.cat_l2 || "").toLowerCase()).trim();
    const l3Low = stripAccents(String(it.cat_l3 || "").toLowerCase()).trim();
    const combinedText = `${titleLow} | ${l3Low}`;

    const tToks = it.title_toks && it.title_toks.length ? it.title_toks : tokenize(titleLow);
    titleLens[idx] = Math.max(1, tToks.length);
    const tSet = new Set();
    for (const t of tToks) {
      tSet.add(t);
      tSet.add(stemToken(t, singularOverrides));
    }
    for (const tok of tSet) addPost(titlePostings, tok, idx);

    const l3Toks = tokenize(l3Low);
    const l3Set = new Set();
    for (const t of l3Toks) {
      l3Set.add(t);
      l3Set.add(stemToken(t, singularOverrides));
    }
    for (const tok of l3Set) addPost(l3Postings, tok, idx);

    if (!compositeL2.has(l2Low)) {
      const l2Toks = tokenize(l2Low);
      const l2Set = new Set();
      for (const t of l2Toks) {
        l2Set.add(t);
        l2Set.add(stemToken(t, singularOverrides));
      }
      for (const tok of l2Set) addPost(l2Postings, tok, idx);
    }

    const bToks = it.brand_toks && it.brand_toks.length ? it.brand_toks : tokenize(it.brand || "");
    const bSet = new Set();
    for (const t of bToks) {
      bSet.add(t);
      bSet.add(stemToken(t, singularOverrides));
    }
    for (const tok of bSet) addPost(brandPostings, tok, idx);

    // Audience masks
    if (it.aud === "kids" || RE_KIDS.test(combinedText)) slotMasks.kids[idx] = 1;
    if (it.aud === "women" || l2Low === "women" || RE_WOMEN.test(combinedText)) slotMasks.women[idx] = 1;
    if (it.aud === "men" || l2Low === "men" || RE_MEN.test(combinedText)) slotMasks.men[idx] = 1;

    const isWallet = l3Low === "wallets" || RE_WALLET.test(titleLow);
    if (isWallet) {
      slotMasks.wallet[idx] = 1;
      slotMasks.accessory[idx] = 1;
    }

    const isJewelry =
      l2Low === "jewelry" ||
      ["stud", "hoop", "drop & dangle", "pendant necklaces", "diamonds", "gemstones"].includes(l3Low) ||
      RE_JEWELRY.test(titleLow);
    if (isJewelry) slotMasks.jewelry[idx] = 1;

    const isWatch = l2Low === "watches" || l3Low === "wrist watches" || RE_WATCH.test(titleLow);
    if (isWatch) slotMasks.watch[idx] = 1;

    const isSunglasses = l3Low === "sunglasses" || RE_SUNGLASSES.test(titleLow);
    if (isSunglasses) {
      slotMasks.sunglasses[idx] = 1;
      slotMasks.accessory[idx] = 1;
    }

    const isBelt = l3Low === "belts" || l3Low === "leather belt" || RE_BELT.test(titleLow);
    if (isBelt) {
      slotMasks.belt[idx] = 1;
      slotMasks.accessory[idx] = 1;
    }

    const isHat = ["skullies & beanies", "baseball caps", "sun hats"].includes(l3Low) || RE_HAT.test(titleLow);
    if (isHat) {
      slotMasks.hat[idx] = 1;
      slotMasks.accessory[idx] = 1;
    }

    if (
      RE_EXCLUDED_NON_OUTFIT.test(combinedText) ||
      ["shoe care & accessories", "costumes & accessories", "umbrellas"].includes(l2Low)
    ) {
      slotMasks.excluded_non_clothing[idx] = 1;
    }

    // Footwear
    const isFootwearL2 = FOOTWEAR_L2.has(l2Low);
    const isFootwearL3 = FOOTWEAR_L3_EXACT.has(l3Low);
    const isFootwearTitle = RE_FOOTWEAR_TITLE.test(titleLow) && !RE_NON_FOOTWEAR_GUARD.test(titleLow);
    const isNonFwL2 = l2Low === "shoe care & accessories" || l2Low === "shoe, jewelry & watch accessories";
    if ((isFootwearL2 || isFootwearL3 || isFootwearTitle) && !(isJewelry || isWatch || isWallet || isNonFwL2)) {
      slotMasks.footwear[idx] = 1;
      const isClog = ["clogs & mules", "mules & clogs", "slippers", "flip-flops"].includes(l3Low) || RE_CLOG_MULE_SLIPPER.test(combinedText);
      if (combinedText.includes("clog") || combinedText.includes("mule") || l3Low === "clogs & mules" || l3Low === "mules & clogs") {
        slotMasks.clogs[idx] = 1;
      }
      if (combinedText.includes("slipper") || l3Low === "slippers") slotMasks.slippers[idx] = 1;
      if (RE_SANDAL.test(combinedText) || ["sandals", "flip-flops", "heeled sandals"].includes(l3Low)) {
        slotMasks.sandals[idx] = 1;
      }
      if (RE_BOOT.test(combinedText) || l3Low.includes("boot") || ["chelsea", "ankle & bootie", "chukka", "combat"].includes(l3Low)) {
        slotMasks.boots[idx] = 1;
      }
      if (RE_LOAFER.test(combinedText) || ["loafers", "loafers & slip-ons", "oxfords", "oxford & derby"].includes(l3Low)) {
        slotMasks.loafers[idx] = 1;
      }
      if (RE_HEEL.test(combinedText) || ["pumps", "heeled sandals", "platforms & wedges"].includes(l3Low)) {
        slotMasks.heels[idx] = 1;
      }
      const isSneakerL3 = [
        "sneakers", "fashion sneakers", "running sneakers", "casual sneakers",
        "road running", "walking", "athletic", "fitness & cross-training",
      ].includes(l3Low);
      if ((isSneakerL3 || RE_SNEAKER_TITLE.test(titleLow)) && !isClog && !slotMasks.boots[idx] && !slotMasks.heels[idx]) {
        slotMasks.sneakers[idx] = 1;
      }
    }

    // Bags
    const isBagL2 = BAG_L2.has(l2Low);
    const isBagL3 = BAG_L3.has(l3Low);
    const isBagTitle = RE_BAG_TITLE.test(titleLow);
    if ((isBagL2 || isBagL3 || isBagTitle) && !(isWallet && !isBagTitle && !isBagL3)) {
      if (!isWallet || ["crossbody", "purse", "handbag", "tote"].some((w) => titleLow.includes(w))) {
        slotMasks.bag[idx] = 1;
        if (RE_CROSSBODY.test(combinedText) || ["crossbody bags", "crossbody bag", "messenger bags"].includes(l3Low)) {
          slotMasks.crossbody[idx] = 1;
        }
        if (RE_BACKPACK.test(combinedText) || ["fashion backpacks", "backpacks", "kids' backpacks"].includes(l3Low) || ["backpacks", "gym bags"].includes(l2Low)) {
          slotMasks.backpack[idx] = 1;
        }
        if (RE_TOTE.test(combinedText) || l3Low === "totes") slotMasks.tote[idx] = 1;
        if (RE_CLUTCH.test(combinedText) || ["clutches", "evening bags", "wristlets"].includes(l3Low)) {
          slotMasks.clutch[idx] = 1;
        }
        if (RE_SHOULDER_BAG.test(combinedText) || ["shoulder bags", "hobo bags", "satchels"].includes(l3Low)) {
          slotMasks.shoulder_bag[idx] = 1;
        }
      }
    }

    // Dresses (guard against Skirts/Bottoms/Tops & menswear Dress Shirts/Pants/Fedoras)
    const isDressFalse = dressFalseRe.test(titleLow) || dressFalseL3.has(l3Low);
    if (isDressFalse) {
      slotMasks.dress_false[idx] = 1;
    }
    const nonDressL3 = new Set([
      "skirts", "pants", "jeans", "shorts", "leggings", "sweatpants", "active shorts",
      "running leggings", "training shorts", "t-shirts", "blouses & button-down shirts",
      "casual button-down shirts", "wallets", "socks", "athletic socks",
      ...dressFalseL3,
    ]);
    if (
      !isDressFalse &&
      (it.slot === "one_piece" ||
        l2Low === "dresses" ||
        ["dresses", "midi dress", "maxi dress", "wrap dress"].includes(l3Low) ||
        (!nonDressL3.has(l3Low) && !isHat && RE_DRESS_TITLE.test(titleLow)))
    ) {
      slotMasks.dress[idx] = 1;
    }

    // Outerwear
    const outerwearL3 = new Set(["denim jacket", "leather jacket", "trench coat", "puffer jacket", "jackets", "coats"]);
    if (it.slot === "outerwear" || l2Low === "outerwear" || outerwearL3.has(l3Low) || RE_OUTERWEAR_TITLE.test(titleLow)) {
      slotMasks.outerwear[idx] = 1;
      if (combinedText.includes("jacket") || combinedText.includes("blazer") || combinedText.includes("puffer")) {
        slotMasks.jacket[idx] = 1;
      }
      if (combinedText.includes("coat") || combinedText.includes("trench") || combinedText.includes("parka")) {
        slotMasks.coat[idx] = 1;
      }
    }

    // Tops
    const topL3 = new Set([
      "t-shirts", "blouses & button-down shirts", "casual button-down shirts", "tanks & camis",
      "fashion hoodies & sweatshirts", "pullovers", "cardigans", "tunics",
      "oxford shirt", "oversized hoodie", "linen shirt",
    ]);
    if (it.slot === "top" || l2Low === "tops" || topL3.has(l3Low) || RE_TOP_TITLE.test(titleLow)) {
      slotMasks.top[idx] = 1;
      if (combinedText.includes("hoodie") || combinedText.includes("sweatshirt")) slotMasks.hoodie[idx] = 1;
      if (combinedText.includes("shirt") || combinedText.includes("blouse") || combinedText.includes("tee")) {
        slotMasks.shirt[idx] = 1;
      }
    }

    // Bottoms
    const bottomL3 = new Set([
      "jeans", "pants", "leggings", "active shorts", "sweatpants", "bottoms",
      "skirts", "running leggings", "training shorts",
    ]);
    if (it.slot === "bottom" || bottomL3.has(l3Low) || RE_BOTTOM_TITLE.test(titleLow)) {
      slotMasks.bottom[idx] = 1;
      if (combinedText.includes("skirt")) slotMasks.skirt[idx] = 1;
      if (combinedText.includes("jeans")) slotMasks.jeans[idx] = 1;
      if (combinedText.includes("shorts")) slotMasks.shorts[idx] = 1;
      if (combinedText.includes("legging")) slotMasks.leggings[idx] = 1;
      if (combinedText.includes("pants") || combinedText.includes("trouser") || combinedText.includes("sweatpants")) {
        slotMasks.pants[idx] = 1;
      }
    }

    if (
      l2Low === "accessories" ||
      (l2Low === "clothing, shoes & jewelry" && l3Low.includes("accessories")) ||
      isBelt || isHat || isSunglasses || isWallet
    ) {
      slotMasks.accessory[idx] = 1;
    }
  }

  const idf = new Map();
  const nDocs = Math.max(1, n);
  for (const [tok, docSet] of allDocSets.entries()) {
    idf.set(tok, Math.log((nDocs + 1) / (docSet.size + 1)) + 1.0);
  }

  let avgTitleLen = 1.0;
  if (n > 0) {
    let sum = 0;
    for (let i = 0; i < n; i += 1) sum += titleLens[i];
    avgTitleLen = Math.max(1.0, sum / n);
  }
  const k1 = 1.2;
  const b = 0.45;
  const titleLenNorm = new Float32Array(n);
  for (let i = 0; i < n; i += 1) {
    titleLenNorm[i] = (k1 + 1.0) / (k1 * (1.0 - b + b * (titleLens[i] / avgTitleLen)) + 1.0);
  }

  INDEX = {
    n,
    titlePostings,
    l3Postings,
    l2Postings,
    brandPostings,
    idf,
    titleLenNorm,
    slotMasks,
  };
}

function setDemoData(demoObj) {
  DEMO = demoObj;
  ITEM_BY_IDX = new Map((DEMO?.items || []).map((it) => [it.item_idx, it]));
  buildClientIndex();
}

function parseFashionQuery(queryText) {
  const rules = (DEMO && DEMO.intent_rules) || {};
  const stopwords = new Set(rules.stopwords || []);
  const singularOverrides = rules.singular_overrides || {};
  const lexicon = rules.lexicon || (DEMO && DEMO.lexicon) || {};
  const colorAliases = rules.color_aliases || {};
  const materialAliases = rules.material_aliases || {};
  const vibeAliases = rules.vibe_aliases || {};
  const kidsTokens = new Set(rules.kids_tokens || []);
  const womenTokens = new Set(rules.women_tokens || []);
  const menTokens = new Set(rules.men_tokens || []);
  const slotTriggers = rules.slot_triggers || {};
  const phraseOverrides = rules.phrase_slot_overrides || [];
  const slotExclusions = rules.slot_exclusions || {};

  const raw = String(queryText || "").trim();
  const rawTokens = tokenize(raw);
  const normQuery = rawTokens.join(" ");
  const tokSet = new Set(rawTokens);

  const colorTerms = new Set();
  const materialTerms = new Set();
  const vibeTerms = new Set();
  let audience = null;
  let allowKids = false;

  for (let i = 0; i < rawTokens.length; i += 1) {
    const tok = rawTokens[i];
    const nextTok = i + 1 < rawTokens.length ? rawTokens[i + 1] : "";
    const isBabyColor = tok === "baby" && (nextTok === "blue" || nextTok === "pink");
    if (colorAliases[tok]) colorTerms.add(colorAliases[tok]);
    if (materialAliases[tok]) materialTerms.add(materialAliases[tok]);
    if (vibeAliases[tok]) vibeTerms.add(vibeAliases[tok]);
    if (kidsTokens.has(tok) && !isBabyColor) {
      allowKids = true;
      audience = "kids";
    } else if (womenTokens.has(tok) && audience === null) {
      audience = "women";
    } else if (menTokens.has(tok) && audience === null) {
      audience = "men";
    }
  }

  const targetSlots = new Set();
  let primarySlot = null;
  const overrideMatched = new Set();

  for (const ov of phraseOverrides) {
    const ovToks = ov.tokens || [];
    if (ovToks.length && ovToks.every((pt) => tokSet.has(pt))) {
      primarySlot = ov.primary;
      for (const s of ov.slots || []) targetSlots.add(s);
      for (const pt of ovToks) overrideMatched.add(pt);
    }
  }

  for (const tok of rawTokens) {
    const trig = slotTriggers[tok];
    if (!trig) continue;
    if (overrideMatched.has(tok) && primarySlot !== null) continue;
    for (const s of trig.slots || []) targetSlots.add(s);
    if (primarySlot === null) {
      primarySlot = trig.primary;
    } else if (
      trig.primary !== primarySlot &&
      !["midi", "maxi", "chelsea", "denim", "oxford"].includes(tok)
    ) {
      if (primarySlot === "dress" && ["footwear", "bag", "outerwear"].includes(trig.primary)) {
        primarySlot = trig.primary;
      }
    }
  }

  const excludedL2 = new Set();
  const excludedL3 = new Set();
  const excludedTitle = new Set();
  if (primarySlot && slotExclusions[primarySlot]) {
    const r = slotExclusions[primarySlot];
    for (const x of r.l2 || []) excludedL2.add(x);
    for (const x of r.l3 || []) excludedL3.add(x);
    for (const x of r.title || []) excludedTitle.add(x);
  }

  const meaningful = rawTokens.filter((t) => !stopwords.has(t));
  const activeToks = meaningful.length ? meaningful : rawTokens;
  const tokenGroups = [];

  for (const [phrase, vals] of Object.entries(lexicon)) {
    if (phrase.includes(" ")) {
      const escaped = phrase.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
      if (new RegExp(`\\b${escaped}\\b`).test(normQuery)) {
        const grp = [...new Set(vals)].filter((w) => w && !stopwords.has(w));
        if (grp.length) tokenGroups.push(grp);
      }
    }
  }

  for (const tok of activeToks) {
    const stem = stemToken(tok, singularOverrides);
    const gSet = new Set([tok, stem]);
    if (lexicon[tok]) lexicon[tok].forEach((w) => gSet.add(w));
    if (lexicon[stem]) lexicon[stem].forEach((w) => gSet.add(w));
    const grp = [...gSet].filter((w) => w && !stopwords.has(w));
    if (grp.length) tokenGroups.push(grp);
  }

  return {
    rawQuery: raw,
    normQuery,
    rawTokens,
    targetSlots,
    primarySlot,
    colorTerms,
    materialTerms,
    vibeTerms,
    audience,
    allowKids,
    excludedL2,
    excludedL3,
    excludedTitle,
    tokenGroups,
  };
}

function accumulateGroupField(group, postings, weight, outBuf, lenNorm) {
  if (!INDEX) return;
  const best = new Float32Array(INDEX.n);
  let anyHit = false;
  for (const tok of group) {
    const arr = postings.get(tok);
    if (!arr || !arr.length) continue;
    anyHit = true;
    const idfVal = (INDEX.idf.get(tok) || 1.0) * weight;
    if (lenNorm) {
      for (let i = 0; i < arr.length; i += 1) {
        const docIdx = arr[i];
        const v = idfVal * lenNorm[docIdx];
        if (v > best[docIdx]) best[docIdx] = v;
      }
    } else {
      for (let i = 0; i < arr.length; i += 1) {
        const docIdx = arr[i];
        if (idfVal > best[docIdx]) best[docIdx] = idfVal;
      }
    }
  }
  if (anyHit) {
    for (let i = 0; i < INDEX.n; i += 1) {
      outBuf[i] += best[i];
    }
  }
}

function scoreCatalogQuery(queryText) {
  const intent = parseFashionQuery(queryText);
  const n = INDEX ? INDEX.n : 0;
  const zeros = new Float32Array(n);
  const slotMatchMask = new Uint8Array(n);
  const excludedMask = new Uint8Array(n);
  const kidsMask = INDEX ? INDEX.slotMasks.kids : new Uint8Array(n);

  if (n === 0 || !intent.tokenGroups.length) {
    return {
      intent,
      lexicalScores: zeros,
      alignmentScores: new Float32Array(n),
      totalScores: new Float32Array(n),
      slotMatchMask,
      excludedMask,
      kidsMask,
      hasLexicalMatch: false,
    };
  }

  const rules = (DEMO && DEMO.intent_rules) || {};
  const fw = rules.field_weights || { title: 1.0, category_l3: 1.4, category_l2: 0.9, brand: 0.5 };
  const colorExpansions = rules.color_expansions || {};
  const vibeExpansions = rules.vibe_expansions || {};

  const rawLex = new Float32Array(n);
  const matchedCounts = new Float32Array(n);

  for (const grp of intent.tokenGroups) {
    const grpScore = new Float32Array(n);
    accumulateGroupField(grp, INDEX.titlePostings, fw.title ?? 1.0, grpScore, INDEX.titleLenNorm);
    accumulateGroupField(grp, INDEX.l3Postings, fw.category_l3 ?? 1.4, grpScore, null);
    accumulateGroupField(grp, INDEX.l2Postings, fw.category_l2 ?? 0.9, grpScore, null);
    accumulateGroupField(grp, INDEX.brandPostings, fw.brand ?? 0.5, grpScore, null);
    for (let i = 0; i < n; i += 1) {
      if (grpScore[i] > 0) {
        rawLex[i] += grpScore[i];
        matchedCounts[i] += 1;
      }
    }
  }

  const nGroups = Math.max(1, intent.tokenGroups.length);
  const lexicalScores = new Float32Array(n);
  let maxLex = 0;
  for (let i = 0; i < n; i += 1) {
    if (rawLex[i] > 0) {
      const cov = matchedCounts[i] / nGroups;
      const val = rawLex[i] * (0.45 + 0.55 * cov);
      lexicalScores[i] = val;
      if (val > maxLex) maxLex = val;
    }
  }
  const hasLexicalMatch = maxLex > 0;

  const alignmentScores = new Float32Array(n);
  slotMatchMask.fill(1);

  if (intent.primarySlot && INDEX.slotMasks[intent.primarySlot]) {
    const pMask = INDEX.slotMasks[intent.primarySlot];
    for (let i = 0; i < n; i += 1) {
      slotMatchMask[i] = pMask[i];
      alignmentScores[i] += pMask[i] ? 2.2 : -2.6;
    }

    for (const sub of intent.targetSlots) {
      if (sub === intent.primarySlot) continue;
      const sMask = INDEX.slotMasks[sub];
      if (!sMask) continue;
      for (let i = 0; i < n; i += 1) {
        if (sMask[i]) alignmentScores[i] += 1.1;
        if (sub === "sneakers" && pMask[i] && (INDEX.slotMasks.clogs[i] || INDEX.slotMasks.slippers[i])) {
          alignmentScores[i] -= 2.4;
          excludedMask[i] = 1;
        } else if (sub === "crossbody" && INDEX.slotMasks.backpack[i]) {
          alignmentScores[i] -= 2.6;
          excludedMask[i] = 1;
        }
      }
    }

    if (intent.primarySlot === "footwear") {
      for (let i = 0; i < n; i += 1) {
        if (
          INDEX.slotMasks.bag[i] ||
          INDEX.slotMasks.jewelry[i] ||
          INDEX.slotMasks.watch[i] ||
          INDEX.slotMasks.sunglasses[i] ||
          INDEX.slotMasks.wallet[i] ||
          INDEX.slotMasks.excluded_non_clothing[i]
        ) {
          alignmentScores[i] -= 3.2;
          excludedMask[i] = 1;
        }
      }
    } else if (intent.primarySlot === "bag") {
      const allowBackpack = intent.targetSlots.has("backpack");
      for (let i = 0; i < n; i += 1) {
        if (
          INDEX.slotMasks.wallet[i] ||
          INDEX.slotMasks.footwear[i] ||
          INDEX.slotMasks.jewelry[i] ||
          INDEX.slotMasks.sunglasses[i] ||
          (!allowBackpack && INDEX.slotMasks.backpack[i])
        ) {
          alignmentScores[i] -= 3.2;
          excludedMask[i] = 1;
        }
      }
    } else if (intent.primarySlot === "dress") {
      for (let i = 0; i < n; i += 1) {
        if (
          INDEX.slotMasks.footwear[i] ||
          INDEX.slotMasks.jewelry[i] ||
          INDEX.slotMasks.watch[i] ||
          INDEX.slotMasks.sunglasses[i] ||
          INDEX.slotMasks.wallet[i] ||
          INDEX.slotMasks.backpack[i] ||
          INDEX.slotMasks.dress_false[i] ||
          INDEX.slotMasks.hat[i] ||
          (INDEX.slotMasks.shirt[i] && !INDEX.slotMasks.dress[i]) ||
          (INDEX.slotMasks.pants[i] && !INDEX.slotMasks.dress[i]) ||
          (INDEX.slotMasks.skirt[i] && !INDEX.slotMasks.dress[i])
        ) {
          alignmentScores[i] -= 3.2;
          excludedMask[i] = 1;
        }
      }
    } else if (["outerwear", "top", "bottom"].includes(intent.primarySlot)) {
      for (let i = 0; i < n; i += 1) {
        if (
          INDEX.slotMasks.footwear[i] ||
          INDEX.slotMasks.jewelry[i] ||
          INDEX.slotMasks.watch[i] ||
          INDEX.slotMasks.sunglasses[i] ||
          INDEX.slotMasks.wallet[i] ||
          INDEX.slotMasks.backpack[i]
        ) {
          alignmentScores[i] -= 2.5;
          excludedMask[i] = 1;
        }
      }
    }
  }

  for (const color of intent.colorTerms) {
    const exp = colorExpansions[color] || [color];
    const hitMask = new Uint8Array(n);
    for (const t of exp) {
      const arr = INDEX.titlePostings.get(t);
      if (arr) for (let j = 0; j < arr.length; j += 1) hitMask[arr[j]] = 1;
    }
    for (let i = 0; i < n; i += 1) {
      if (hitMask[i] || (DEMO.items[i].colors || []).includes(color)) {
        alignmentScores[i] += 0.9;
      }
    }
  }

  for (const mat of intent.materialTerms) {
    const hitMask = new Uint8Array(n);
    for (const pMap of [INDEX.titlePostings, INDEX.l3Postings]) {
      const arr = pMap.get(mat);
      if (arr) for (let j = 0; j < arr.length; j += 1) hitMask[arr[j]] = 1;
    }
    for (let i = 0; i < n; i += 1) {
      if (hitMask[i]) alignmentScores[i] += 0.75;
    }
  }

  for (const vibe of intent.vibeTerms) {
    const exp = vibeExpansions[vibe] || [vibe];
    const hitMask = new Uint8Array(n);
    for (const t of exp) {
      for (const pMap of [INDEX.titlePostings, INDEX.l3Postings]) {
        const arr = pMap.get(t);
        if (arr) for (let j = 0; j < arr.length; j += 1) hitMask[arr[j]] = 1;
      }
    }
    for (let i = 0; i < n; i += 1) {
      if (hitMask[i] || (DEMO.items[i].vibes || []).includes(vibe)) {
        alignmentScores[i] += 0.45;
      }
    }
  }

  for (let i = 0; i < n; i += 1) {
    if (!intent.allowKids) {
      if (kidsMask[i]) alignmentScores[i] -= 2.4;
    } else if (kidsMask[i]) {
      alignmentScores[i] += 1.5;
    }
    if (intent.audience === "women") {
      if (INDEX.slotMasks.women[i]) alignmentScores[i] += 0.6;
      if (INDEX.slotMasks.men[i] && !INDEX.slotMasks.women[i]) alignmentScores[i] -= 1.2;
    } else if (intent.audience === "men") {
      if (INDEX.slotMasks.men[i]) alignmentScores[i] += 0.6;
      if (INDEX.slotMasks.women[i] && !INDEX.slotMasks.men[i]) alignmentScores[i] -= 1.2;
    }
  }

  const totalScores = new Float32Array(n);
  for (let i = 0; i < n; i += 1) {
    const lexNorm = maxLex > 0 ? (lexicalScores[i] / maxLex) * 3.0 : 0;
    totalScores[i] = lexNorm + alignmentScores[i];
  }

  return {
    intent,
    lexicalScores,
    alignmentScores,
    totalScores,
    slotMatchMask,
    excludedMask,
    kidsMask,
    hasLexicalMatch,
    maxLex,
  };
}

function encodeQueryClientSide(queryText, precomputedDetails = null) {
  if (!DEMO || !DEMO.items.length) return null;
  const details = precomputedDetails || scoreCatalogQuery(queryText);
  if (!details.hasLexicalMatch) return null;

  const n = DEMO.items.length;
  const candidates = [];
  for (let i = 0; i < n; i += 1) {
    if (details.lexicalScores[i] <= 0) continue;
    const isPure = details.slotMatchMask[i] && !details.excludedMask[i];
    const isAdultOk = details.intent.allowKids || !details.kidsMask[i];
    if (isPure && isAdultOk) candidates.push({ pos: i, score: details.totalScores[i] });
  }
  if (!candidates.length) {
    for (let i = 0; i < n; i += 1) {
      if (details.lexicalScores[i] > 0 && details.slotMatchMask[i] && !details.excludedMask[i]) {
        candidates.push({ pos: i, score: details.totalScores[i] });
      }
    }
  }
  if (!candidates.length) {
    for (let i = 0; i < n; i += 1) {
      if (details.lexicalScores[i] > 0) candidates.push({ pos: i, score: details.totalScores[i] });
    }
  }
  if (!candidates.length) return null;

  candidates.sort((a, b) => b.score - a.score);
  const top = candidates.slice(0, 20);
  const maxS = top[0].score;
  const temp = 0.7;

  const sampleVec = DEMO.items[0].txt_emb || DEMO.items[0].emb;
  const dim = sampleVec.length;
  const acc = new Float32Array(dim);

  for (const hit of top) {
    const w = Math.exp((hit.score - maxS) / temp);
    const vec = DEMO.items[hit.pos].txt_emb || DEMO.items[hit.pos].emb;
    for (let d = 0; d < dim; d += 1) {
      acc[d] += w * vec[d];
    }
  }
  return l2Normalize(acc);
}

function computeUserVectorClientSide(historyIdxs, queryVec) {
  if (!DEMO || !DEMO.items.length) return null;
  const dim = DEMO.items[0].emb.length;
  const decay = 0.75;
  const queryBeta = 0.6;
  const acc = new Float32Array(dim);

  let histNormed = null;
  if (historyIdxs.length > 0) {
    const rev = [...historyIdxs].reverse();
    for (let age = 0; age < rev.length; age += 1) {
      const it = ITEM_BY_IDX.get(rev[age]);
      if (!it) continue;
      const w = Math.pow(decay, age);
      for (let d = 0; d < dim; d += 1) {
        acc[d] += w * it.emb[d];
      }
    }
    histNormed = l2Normalize(acc);
  }

  if (histNormed && queryVec) {
    const fused = new Float32Array(dim);
    for (let d = 0; d < dim; d += 1) {
      fused[d] = (1 - queryBeta) * histNormed[d] + queryBeta * queryVec[d];
    }
    return l2Normalize(fused);
  }
  if (histNormed) return histNormed;
  if (queryVec) return queryVec;
  return null;
}

function makeZeroMatchResponse(queryText, t0) {
  const t1 = nowMs();
  return {
    mode: "live",
    zero_match: true,
    query_text: queryText,
    stage1_latency_ms: Math.max(0.2, t1 - t0),
    stage2_latency_ms: 0.0,
    total_latency_ms: Math.max(0.2, t1 - t0),
    recommendations: [],
    xray_candidates: [],
    user_2d_trajectory: [],
    suggestions: EXAMPLE_QUERIES,
  };
}

function runLiveClientTwoStage(queryText, historyIdxs = []) {
  const t0 = nowMs();
  const cleanQuery = String(queryText || "").trim();
  const hasTextQuery = cleanQuery.length > 0;

  if (!hasTextQuery && (!historyIdxs || historyIdxs.length === 0)) {
    return { ...DEMO.presets[""], mode: "exact", zero_match: false };
  }

  const details = hasTextQuery ? scoreCatalogQuery(cleanQuery) : null;
  if (
    hasTextQuery &&
    (!historyIdxs || historyIdxs.length === 0) &&
    !details.hasLexicalMatch &&
    !details.intent.primarySlot &&
    details.intent.colorTerms.size === 0 &&
    details.intent.materialTerms.size === 0 &&
    details.intent.vibeTerms.size === 0
  ) {
    return makeZeroMatchResponse(cleanQuery, t0);
  }

  const qVec = hasTextQuery ? encodeQueryClientSide(cleanQuery, details) : null;
  const uVec = computeUserVectorClientSide(historyIdxs, qVec);
  if (!uVec && !hasTextQuery) {
    return { ...DEMO.presets[""], mode: "exact", zero_match: false };
  }

  const excluded = new Set(historyIdxs);
  const stage1Scored = [];

  const strictSlotActive = Boolean(hasTextQuery && details.intent.primarySlot);
  const strictAdultActive = Boolean(hasTextQuery && !details.intent.allowKids);

  for (let pos = 0; pos < DEMO.items.length; pos += 1) {
    const it = DEMO.items[pos];
    if (excluded.has(it.item_idx)) continue;

    if (strictSlotActive) {
      if (!details.slotMatchMask[pos] || details.excludedMask[pos]) continue;
    }
    if (strictAdultActive && details.kidsMask[pos]) {
      continue;
    }

    const denseFused = uVec ? dotProd(it.emb, uVec) : 0;
    const denseTxt = qVec ? dotProd(it.txt_emb || it.emb, qVec) : 0;
    let s1 = denseFused;
    if (hasTextQuery) {
      const lexNorm = details.maxLex > 0 ? details.lexicalScores[pos] / details.maxLex : 0;
      const alignNorm = clamp(details.alignmentScores[pos], -3.2, 2.5) / 2.5;
      s1 = 0.45 * denseFused + 0.35 * lexNorm + 0.30 * alignNorm;
    }
    stage1Scored.push({ pos, it, s1, denseFused, denseTxt });
  }

  if (hasTextQuery && stage1Scored.length === 0) {
    return makeZeroMatchResponse(cleanQuery, t0);
  }

  // Also detect zero-match when query had no primary slot AND zero lexical/attribute hits
  if (
    hasTextQuery &&
    !details.hasLexicalMatch &&
    !details.intent.primarySlot &&
    (!historyIdxs || historyIdxs.length === 0)
  ) {
    return makeZeroMatchResponse(cleanQuery, t0);
  }

  stage1Scored.sort((a, b) => b.s1 - a.s1);
  const t1 = nowMs();

  const histItems = (historyIdxs || []).map((id) => ITEM_BY_IDX.get(id)).filter(Boolean);
  const lastItem = histItems.length ? histItems[histItems.length - 1] : null;
  const meanHistPrice = histItems.length
    ? histItems.reduce((s, x) => s + x.price, 0) / histItems.length
    : null;

  const pool = stage1Scored.slice(0, 60);
  const rawRows = pool.map((entry, idx) => {
    const { pos, it, s1, denseTxt } = entry;
    const s1Rank = idx + 1;
    const simLast = lastItem ? dotProd(it.emb, lastItem.emb) : 0;
    const l2Rate = histItems.length
      ? histItems.filter((h) => h.cat_l2 === it.cat_l2).length / histItems.length
      : 0;
    const l3Match = lastItem && lastItem.cat_l3 === it.cat_l3 ? 1 : 0;
    const brandRate = histItems.length
      ? histItems.filter((h) => h.brand === it.brand).length / histItems.length
      : 0;
    const priceDiff =
      meanHistPrice && meanHistPrice > 0 ? (it.price - meanHistPrice) / meanHistPrice : 0;

    // Strictly bounded quality & popularity tie-breaker (max swing <= 0.11)
    const safeBayes = Number.isFinite(it.bayes_rating_s1) ? it.bayes_rating_s1 : 4.0;
    const safePop = Number.isFinite(it.rating_count_s1_log) ? it.rating_count_s1_log : 0;
    const termBayes = 0.07 * clamp(safeBayes - 4.0, -1.0, 1.0);
    const termPop = 0.04 * clamp(safePop / 5.0, 0.0, 1.0);

    let termStage1 = s1 * 1.35;
    let termTxt = denseTxt * 0.45;
    let termLast = simLast * 0.55;
    let termPrice = -Math.min(2.0, Math.abs(priceDiff)) * 0.12;
    let termL2 = l2Rate * 0.35;
    let termL3 = l3Match * 0.30;
    let termBrand = brandRate * 0.20;

    if (hasTextQuery) {
      const lexNorm = details.maxLex > 0 ? details.lexicalScores[pos] / details.maxLex : 0;
      const queryAlign = clamp(0.65 * details.alignmentScores[pos] + 0.90 * lexNorm, -3.8, 3.0);
      termStage1 = 1.25 * s1 + 0.65 * queryAlign;
      termTxt = 0.45 * denseTxt + 0.35 * queryAlign;
      termLast = lastItem ? 0.30 * simLast : 0;
      termL2 = l2Rate * 0.12;
      termL3 = l3Match * 0.12;
      termBrand = brandRate * 0.10;
    }

    const s2Score =
      termStage1 + termTxt + termLast + termL2 + termL3 + termBrand + termBayes + termPop + termPrice;

    return {
      it,
      s1Rank,
      s1,
      s2Score,
      denseTxt,
      simLast,
      l2Rate,
      l3Match,
      brandRate,
      priceDiff,
      terms: {
        stage1_score: { val: s1, contrib: termStage1 },
        sim_txt_uvec: { val: denseTxt, contrib: termTxt },
        sim_last_click: { val: simLast, contrib: termLast },
        cat_l2_match_rate: { val: l2Rate, contrib: termL2 },
        cat_l3_match_last: { val: l3Match, contrib: termL3 },
        brand_match_rate: { val: brandRate, contrib: termBrand },
        bayes_rating_s1: { val: safeBayes, contrib: termBayes },
        rating_count_s1_log: { val: safePop, contrib: termPop },
        price_rel_diff: { val: priceDiff, contrib: termPrice },
      },
    };
  });

  // Mean-center each driver across candidate batch for truthful TreeSHAP-style display
  const activeFeatures = histItems.length
    ? [
        "stage1_score", "sim_txt_uvec", "sim_last_click", "cat_l2_match_rate",
        "cat_l3_match_last", "brand_match_rate", "bayes_rating_s1", "rating_count_s1_log", "price_rel_diff",
      ]
    : ["stage1_score", "sim_txt_uvec", "bayes_rating_s1", "rating_count_s1_log"];

  const means = {};
  for (const fname of activeFeatures) {
    means[fname] = rawRows.length
      ? rawRows.reduce((s, r) => s + r.terms[fname].contrib, 0) / rawRows.length
      : 0;
  }

  const candidates = rawRows.map((r) => {
    const drivers = activeFeatures.map((fname) => ({
      feature_name: fname,
      shap_value: Number((r.terms[fname].contrib - means[fname]).toFixed(4)),
      value: Number(r.terms[fname].val.toFixed(4)),
    }));
    drivers.sort((a, b) => Math.abs(b.shap_value) - Math.abs(a.shap_value));
    return {
      item_idx: r.it.item_idx,
      title: r.it.title,
      brand: r.it.brand,
      category_l2: r.it.cat_l2,
      category_l3: r.it.cat_l3,
      price: r.it.price,
      is_cold_test: r.it.is_cold,
      is_long_tail: r.it.is_tail,
      stage1_rank: r.s1Rank,
      stage2_rank: r.s1Rank,
      rank_delta: 0,
      stage1_score: Number(r.s1.toFixed(4)),
      stage2_score: Number(r.s2Score.toFixed(4)),
      top_contributions: drivers.slice(0, 3),
    };
  });

  candidates.sort((a, b) => b.stage2_score - a.stage2_score);
  candidates.forEach((c, idx) => {
    c.stage2_rank = idx + 1;
    c.rank_delta = c.stage1_rank - c.stage2_rank;
  });

  const trajectory = [];
  if (!historyIdxs.length) {
    const top10 = candidates.slice(0, 10);
    if (top10.length) {
      let sx = 0;
      let sy = 0;
      let wsum = 0;
      top10.forEach((c, rank) => {
        const it = ITEM_BY_IDX.get(c.item_idx);
        const w = 1 / (rank + 1);
        sx += w * it.x;
        sy += w * it.y;
        wsum += w;
      });
      trajectory.push({
        step: 1,
        x: sx / Math.max(1e-9, wsum),
        y: sy / Math.max(1e-9, wsum),
        label: `Search: ${cleanQuery.slice(0, 28)}`,
      });
    }
  } else {
    for (let s = 1; s <= historyIdxs.length; s += 1) {
      const prefix = historyIdxs.slice(0, s);
      const clicked = ITEM_BY_IDX.get(prefix[prefix.length - 1]);
      if (s === historyIdxs.length && candidates.length) {
        const top10 = candidates.slice(0, 10);
        let sx = 0;
        let sy = 0;
        let wsum = 0;
        top10.forEach((c, rank) => {
          const it = ITEM_BY_IDX.get(c.item_idx);
          const w = 1 / (rank + 1);
          sx += w * it.x;
          sy += w * it.y;
          wsum += w;
        });
        trajectory.push({
          step: s,
          x: sx / Math.max(1e-9, wsum),
          y: sy / Math.max(1e-9, wsum),
          label: clicked ? clicked.title.slice(0, 26) : `Click #${s}`,
        });
      } else if (clicked) {
        trajectory.push({
          step: s,
          x: clicked.x,
          y: clicked.y,
          label: clicked.title.slice(0, 26),
        });
      }
    }
  }

  const t2 = nowMs();
  return {
    mode: "live",
    zero_match: false,
    stage1_latency_ms: Math.max(0.2, t1 - t0),
    stage2_latency_ms: Math.max(0.2, t2 - t1),
    total_latency_ms: Math.max(0.4, t2 - t0),
    recommendations: candidates.slice(0, 12),
    xray_candidates: candidates.slice(0, 6),
    user_2d_trajectory: trajectory,
  };
}

// ---------------------------------------------------------------------------
// Montar Look (Complementary Client-Side Outfit Builder)
// ---------------------------------------------------------------------------

function titleCase(s) {
  return String(s || "").replace(/\b\w/g, (ch) => ch.toUpperCase());
}

function parseOutfitQueryClient(queryText) {
  const rules = (DEMO && DEMO.outfit_rules) || {};
  const slotKwMap = rules.query_slot_keywords || {};
  const audKwMap = rules.query_audience_keywords || {};

  const clean = String(queryText || "").trim();
  if (!clean) {
    return {
      targetSlots: [],
      audience: null,
      colors: [],
      vibes: [],
      tokens: [],
      preferOnePiece: false,
      preferSeparates: false,
      intent: null,
    };
  }

  const intent = parseFashionQuery(clean);
  const tokSet = new Set(intent.rawTokens);
  const targetSlots = [];

  for (const [slot, kws] of Object.entries(slotKwMap)) {
    if ((kws || []).some((kw) => tokSet.has(kw))) {
      targetSlots.push(slot);
    }
  }
  const slotMap = {
    sneakers: "footwear",
    boots: "footwear",
    sandals: "footwear",
    crossbody: "bag",
    dress: "one_piece",
    skirt: "bottom",
    pants: "bottom",
    jeans: "bottom",
    shorts: "bottom",
    leggings: "bottom",
    belt: "accessory",
    sunglasses: "accessory",
    hat: "accessory",
    watch: "accessory",
    jewelry: "accessory",
  };
  for (const s of intent.targetSlots) {
    const mapped = slotMap[s] || s;
    if ((rules.slots || []).includes(mapped) && !targetSlots.includes(mapped)) {
      targetSlots.push(mapped);
    }
  }

  let audience = null;
  for (const [aud, kws] of Object.entries(audKwMap)) {
    if ((kws || []).some((kw) => tokSet.has(kw))) {
      audience = aud;
      break;
    }
  }
  if (!audience && intent.audience) audience = intent.audience;

  const preferOnePiece =
    targetSlots.includes("one_piece") ||
    ["vestido", "dress", "dresses", "jumpsuit", "macacao", "romper"].some((w) => tokSet.has(w));
  const preferSeparates = ["saia", "skirt", "calca", "jeans", "pants", "blusa", "shirt", "top"].some((w) =>
    tokSet.has(w)
  );

  return {
    targetSlots,
    audience,
    colors: [...intent.colorTerms],
    vibes: [...intent.vibeTerms],
    tokens: intent.rawTokens,
    preferOnePiece,
    preferSeparates,
    intent,
  };
}

function pairKey(a, b) {
  return a < b ? `${a}|${b}` : `${b}|${a}`;
}

function colorHarmonyScore(seedColors, candColors, outfitRules) {
  if (!seedColors.size || !candColors.length) return { score: 0.02, driver: null };
  const neutrals = new Set(outfitRules.neutrals || ["black", "white", "cream", "beige", "camel", "gray", "charcoal", "navy", "brown"]);
  const clashing = new Set((outfitRules.clashing_color_pairs || []).map(([a, b]) => pairKey(a, b)));
  const compat = new Set((outfitRules.compatible_color_pairs || []).map(([a, b]) => pairKey(a, b)));

  const candSet = new Set(candColors);
  for (const c of candSet) {
    if (seedColors.has(c)) {
      return { score: 0.1, driver: `Tonal ${titleCase(c)} color harmony` };
    }
  }
  const seedNeutrals = [...seedColors].filter((c) => neutrals.has(c));
  const candNeutrals = [...candSet].filter((c) => neutrals.has(c));
  if (seedNeutrals.length && candNeutrals.length) {
    return {
      score: 0.09,
      driver: `Neutral palette match (${titleCase(seedNeutrals[0])} + ${titleCase(candNeutrals[0])})`,
    };
  }
  if ((seedNeutrals.length && !candNeutrals.length) || (candNeutrals.length && !seedNeutrals.length)) {
    return { score: 0.07, driver: "Balanced neutral + accent palette" };
  }
  for (const sc of seedColors) {
    for (const cc of candSet) {
      const k = pairKey(sc, cc);
      if (compat.has(k)) {
        return { score: 0.06, driver: `Complementary colors (${titleCase(sc)} + ${titleCase(cc)})` };
      }
      if (clashing.has(k)) {
        return { score: -0.05, driver: null };
      }
    }
  }
  return { score: 0.01, driver: null };
}

function vibeFormalityScore(
  seedVibes,
  seedFormality,
  candItem,
  queryVibes,
  queryTokens,
  outfitRules,
  isSummerOrLightLook = false,
  isWinterLook = false
) {
  const compatVibes = new Set((outfitRules.compatible_vibe_pairs || []).map(([a, b]) => pairKey(a, b)));
  const incompatVibes = new Set((outfitRules.incompatible_vibe_pairs || []).map(([a, b]) => pairKey(a, b)));
  const targetVibes = new Set([...seedVibes, ...queryVibes]);
  const candVibes = candItem.vibes || [];

  let score = 0;
  let driver = null;
  const shared = candVibes.filter((v) => targetVibes.has(v));
  if (shared.length) {
    score += 0.1 + 0.03 * Math.min(2, shared.length - 1);
    driver = `Aligned ${shared.slice(0, 2).map(titleCase).join(" / ")} vibe`;
  } else {
    let compatHit = false;
    let incompatHit = false;
    for (const tv of targetVibes) {
      for (const cv of candVibes) {
        const k = pairKey(tv, cv);
        if (compatVibes.has(k)) compatHit = true;
        if (incompatVibes.has(k)) incompatHit = true;
      }
    }
    if (incompatHit) score -= 0.14;
    else if (compatHit) {
      score += 0.05;
      driver = "Compatible aesthetic tone";
    }
  }

  const candForm = Number.isFinite(candItem.formality) ? candItem.formality : 2;
  const fGap = Math.abs(seedFormality - candForm);
  if (fGap <= 0.5) {
    score += 0.06;
    if (!driver) driver = "Matching formality level";
  } else if (fGap <= 1.2) {
    score += 0.02;
  } else if (fGap >= 2.5) {
    score -= 0.2;
  } else {
    score -= 0.08;
  }

  const titleLow = stripAccents(String(candItem.title || "").toLowerCase());
  const l3Low = stripAccents(String(candItem.cat_l3 || "").toLowerCase());
  const hasFormalVibe = ["tailored", "boho", "minimalist"].some((v) => targetVibes.has(v));

  if (RE_SHOWER_POOL_SHOE.test(titleLow)) {
    score -= 0.35;
  }

  if (
    (["flip-flops", "mules & clogs", "clogs & mules", "water shoes", "slides"].includes(l3Low) ||
      RE_ULTRA_CASUAL_SHOE.test(titleLow)) &&
    (hasFormalVibe || seedFormality >= 2.5)
  ) {
    score -= 0.18;
  }

  const isWinterHeavyBoot = WINTER_BOOT_L3.has(l3Low) || RE_WINTER_HEAVY_BOOT.test(titleLow);
  if (isWinterHeavyBoot && !isWinterLook) {
    if (isSummerOrLightLook) {
      score -= 0.36;
    } else if (
      ["snow boots", "rain boots", "rain footwear", "rain", "snow & cold weather"].includes(l3Low) ||
      /\b(?:snow\s+boots?|rain\s+boots?|winter\s+boots?|fur[\s-]+lined|shearling)\b/.test(titleLow)
    ) {
      score -= 0.35;
    }
  }

  if (
    (["hiking boots", "hiking shoes", "trail running", "snow boots", "rain boots", "backpacking boots"].includes(l3Low) ||
      RE_OUTDOOR_RUGGED_SHOE.test(titleLow)) &&
    (hasFormalVibe ||
      isSummerOrLightLook ||
      ["summer", "verao", "boho", "dress", "vestido", "minimalista"].some((w) => queryTokens.has(w)))
  ) {
    score -= 0.28;
  }

  if (
    (["pumps", "heeled sandals"].includes(l3Low) || RE_FORMAL_HEEL.test(titleLow)) &&
    (targetVibes.has("athleisure") || seedFormality <= 1.3)
  ) {
    score -= 0.18;
  }

  return { score, driver };
}

function resolveQueryAnchorClient(queryText, parsed) {
  const rules = (DEMO && DEMO.outfit_rules) || {};
  const audCompat = rules.audience_compat || {
    women: ["women", "unisex"],
    men: ["men", "unisex"],
    kids: ["kids"],
    unisex: ["women", "men", "unisex"],
  };

  const details = scoreCatalogQuery(queryText);
  const qVec = encodeQueryClientSide(queryText, details);

  let candIdxs = [];
  for (let i = 0; i < DEMO.items.length; i += 1) {
    const it = DEMO.items[i];
    if (it.slot === "excluded") continue;
    if (parsed.targetSlots.length && !parsed.targetSlots.includes(it.slot)) continue;
    if (parsed.audience && audCompat[parsed.audience]) {
      if (!audCompat[parsed.audience].includes(it.aud)) continue;
    } else if (it.aud === "kids") {
      continue;
    }
    candIdxs.push(i);
  }
  if (!candIdxs.length) {
    for (let i = 0; i < DEMO.items.length; i += 1) {
      if (DEMO.items[i].slot !== "excluded") candIdxs.push(i);
    }
  }
  if (!candIdxs.length) {
    candIdxs = DEMO.items.map((_, i) => i);
  }

  let maxTotal = 0;
  for (const pos of candIdxs) {
    if (details.totalScores[pos] > maxTotal) maxTotal = details.totalScores[pos];
  }

  let bestPos = candIdxs[0];
  let bestScore = -1e9;
  const qColors = new Set(parsed.colors);
  const qVibes = new Set(parsed.vibes);

  for (const pos of candIdxs) {
    const it = DEMO.items[pos];
    const lexNorm = details.maxLex > 0 ? details.lexicalScores[pos] / details.maxLex : 0;
    const totalNorm =
      maxTotal > 0
        ? clamp(details.totalScores[pos] / maxTotal, -1.0, 1.0)
        : clamp(details.totalScores[pos] / 3.0, -1.0, 1.0);
    const intentNorm = 0.50 * lexNorm + 0.50 * totalNorm;
    const denseSim = qVec ? dotProd(it.emb, qVec) : 0;
    let attrBonus = 0;
    if (qColors.size) {
      if ((it.colors || []).some((c) => qColors.has(c))) attrBonus += 0.24;
      else if ((it.colors || []).length) attrBonus -= 0.08;
    }
    if (qVibes.size && (it.vibes || []).some((v) => qVibes.has(v))) attrBonus += 0.14;
    const qBonus =
      0.04 * clamp((it.bayes_rating_s1 || 4.0) - 4.0, -1.0, 1.0) +
      0.02 * Math.min(1.0, (it.rating_count_s1_log || 0) / 6.0);

    const total = 0.55 * intentNorm + 0.30 * denseSim + attrBonus + 0.5 * qBonus;
    if (total > bestScore) {
      bestScore = total;
      bestPos = pos;
    }
  }
  return { anchorItem: DEMO.items[bestPos], queryVec: qVec };
}

function buildLookClientSide(options = {}) {
  if (!DEMO || !DEMO.items.length) return null;
  const {
    seedItemIdxs = [],
    queryText = "",
    targetSlots = null,
    topPerSlot = 4,
    slotSwaps = {},
  } = options;

  const outfitRules = DEMO.outfit_rules || {};
  const allSlots = outfitRules.slots || ["top", "bottom", "one_piece", "outerwear", "footwear", "bag", "accessory"];
  const audCompat = outfitRules.audience_compat || {
    women: ["women", "unisex"],
    men: ["men", "unisex"],
    kids: ["kids"],
    unisex: ["women", "men", "unisex"],
  };

  const parsed = parseOutfitQueryClient(queryText);
  const cleanSeeds = [];
  const seenSeed = new Set();
  for (const id of seedItemIdxs) {
    const it = ITEM_BY_IDX.get(Number(id));
    if (it && !seenSeed.has(it.item_idx)) {
      seenSeed.add(it.item_idx);
      cleanSeeds.push(it);
    }
  }

  let queryVec = null;
  let anchors = cleanSeeds;
  if (!anchors.length) {
    if (String(queryText || "").trim()) {
      const resolved = resolveQueryAnchorClient(queryText, parsed);
      anchors = [resolved.anchorItem];
      queryVec = resolved.queryVec;
    } else {
      const adultWearable = DEMO.items.filter((it) => it.slot !== "excluded" && it.aud !== "kids");
      const fallbackPool = adultWearable.length ? adultWearable : DEMO.items;
      const best = [...fallbackPool].sort((a, b) => (b.bayes_rating_s1 || 0) - (a.bayes_rating_s1 || 0))[0];
      anchors = [best];
    }
  }

  const anchorSet = new Set(anchors.map((a) => a.item_idx));
  const anchorItems = anchors.map((it) => ({
    item_idx: it.item_idx,
    slot: it.slot,
    audience: it.aud,
    title: it.title,
    brand: it.brand,
    category_l2: it.cat_l2,
    category_l3: it.cat_l3,
    price: it.price,
    score: 1.0,
    multimodal_sim: 1.0,
    is_anchor: true,
    colors: it.colors || [],
    vibes: it.vibes || [],
    drivers: [String(queryText || "").trim() && !cleanSeeds.length ? "Query anchor piece" : "Selected anchor piece"],
  }));

  const seedAuds = anchors.map((a) => {
    if (
      a.aud === "unisex" &&
      a.slot === "one_piece" &&
      /\b(?:dress|dresses|sundress|gown|cocktail)\b/i.test(`${a.title} ${a.cat_l3}`) &&
      !/\b(?:men'?s?|unisex)\b/i.test(`${a.title} ${a.cat_l3}`)
    ) {
      return "women";
    }
    return a.aud;
  });
  let effectiveAudience = "unisex";
  if (seedAuds.includes("kids") && !seedAuds.some((a) => a === "women" || a === "men")) {
    effectiveAudience = "kids";
  } else if (seedAuds.includes("women") && !seedAuds.includes("men")) {
    effectiveAudience = "women";
  } else if (seedAuds.includes("men") && !seedAuds.includes("women")) {
    effectiveAudience = "men";
  } else if (parsed.audience && audCompat[parsed.audience]) {
    effectiveAudience = parsed.audience;
  }

  const seedColors = new Set(parsed.colors);
  const seedVibes = new Set();
  let sumFormality = 0;
  let sumPrice = 0;
  let priceCnt = 0;

  for (const a of anchors) {
    (a.colors || []).forEach((c) => seedColors.add(c));
    (a.vibes || []).forEach((v) => seedVibes.add(v));
    sumFormality += Number.isFinite(a.formality) ? a.formality : 2;
    if (a.price > 0) {
      sumPrice += a.price;
      priceCnt += 1;
    }
  }
  const seedFormality = anchors.length ? sumFormality / anchors.length : 2.0;
  const seedPrice = priceCnt > 0 ? sumPrice / priceCnt : 0.0;
  const queryVibes = new Set(parsed.vibes);
  const queryTokens = new Set(parsed.tokens);

  const seedSlots = new Set(anchors.map((a) => a.slot).filter((s) => s !== "excluded"));
  const requestedSlots = targetSlots ? targetSlots.filter((s) => allSlots.includes(s)) : allSlots;

  const excludedSlots = [];
  if (seedSlots.has("one_piece")) {
    excludedSlots.push("top", "bottom");
  } else if (seedSlots.has("top") || seedSlots.has("bottom")) {
    excludedSlots.push("one_piece");
  }
  const openSlots = requestedSlots.filter((s) => !seedSlots.has(s) && !excludedSlots.includes(s));

  const dim = anchors[0].emb.length;
  const anchorAcc = new Float32Array(dim);
  for (const a of anchors) {
    for (let d = 0; d < dim; d += 1) anchorAcc[d] += a.emb[d];
  }
  const anchorVec = l2Normalize(anchorAcc);
  let targetVec = anchorVec;
  if (queryVec) {
    const blend = new Float32Array(dim);
    for (let d = 0; d < dim; d += 1) {
      blend[d] = 0.75 * anchorVec[d] + 0.25 * queryVec[d];
    }
    targetVec = l2Normalize(blend);
  }

  const anchorTextNorm = stripAccents(
    anchors.map((a) => `${String(a.title || "").toLowerCase()} ${String(a.cat_l3 || "").toLowerCase()}`).join(" ")
  );
  const summerQTokens = ["summer", "verao", "boho", "sundress", "floral", "linen", "linho", "beach", "praia"];
  const isSummerOrLightLook =
    summerQTokens.some((w) => queryTokens.has(w)) ||
    seedVibes.has("boho") ||
    queryVibes.has("boho") ||
    RE_SUMMER_SEED_CUE.test(anchorTextNorm);
  const isWinterLook =
    ["winter", "inverno", "snow", "cold", "rain"].some((w) => queryTokens.has(w)) ||
    RE_WINTER_SEED_CUE.test(anchorTextNorm);

  const allowedAuds = new Set(audCompat[effectiveAudience] || ["women", "men", "unisex"]);
  const slotRawScored = {};

  for (const slot of openSlots) {
    const pool = DEMO.items.filter((it) => {
      if (it.slot !== slot || !allowedAuds.has(it.aud) || anchorSet.has(it.item_idx)) return false;
      const tLow = String(it.title || "").toLowerCase();
      if (RE_EXCLUDED_OUTFIT_COMBO.test(tLow)) return false;
      return true;
    });
    if (!pool.length) continue;

    const scored = pool.map((it) => {
      const mm = dotProd(it.emb, targetVec);
      const { score: cScore, driver: cDrv } = colorHarmonyScore(seedColors, it.colors || [], outfitRules);
      const { score: vScore, driver: vDrv } = vibeFormalityScore(
        seedVibes,
        seedFormality,
        it,
        queryVibes,
        queryTokens,
        outfitRules,
        isSummerOrLightLook,
        isWinterLook
      );

      let pScore = 0;
      let pDrv = null;
      if (seedPrice > 0 && it.price > 0) {
        const diff = Math.abs(Math.log1p(seedPrice) - Math.log1p(it.price));
        if (diff <= 0.7) {
          pScore = 0.04;
          pDrv = `Coherent price tier ($${it.price.toFixed(0)})`;
        } else if (diff > 1.35) {
          pScore = -0.04 * Math.min(2.0, diff - 1.35);
        }
      }

      const qScore =
        0.04 * clamp((it.bayes_rating_s1 || 4.0) - 4.0, -1.0, 1.0) +
        0.02 * Math.min(1.0, (it.rating_count_s1_log || 0) / 6.0);
      const totalScore = mm + cScore + vScore + pScore + qScore;

      const drivers = [`Visual & style match (${mm.toFixed(2)})`];
      if (cDrv) drivers.push(cDrv);
      if (vDrv) drivers.push(vDrv);
      if (pDrv) drivers.push(pDrv);
      drivers.push(`Compatible ${titleCase(it.aud)} fit`);

      return { it, score: totalScore, mm, drivers: drivers.slice(0, 4) };
    });

    scored.sort((a, b) => b.score - a.score);
    slotRawScored[slot] = scored;
  }

  // Enforce strict no-(men+women) mixing across ALL slotsOut and complete_look when effectiveAudience === "unisex"
  let coherentAuds = allowedAuds;
  if (effectiveAudience === "unisex" && Object.keys(slotRawScored).length > 0) {
    const bestForTrack = (slotName, trackAud) => {
      const list = slotRawScored[slotName] || [];
      const found = list.find((e) => e.it.aud === trackAud || e.it.aud === "unisex");
      return found ? found.score : null;
    };
    const womenParts = ["top", "bottom", "footwear", "one_piece"]
      .map((s) => bestForTrack(s, "women"))
      .filter((v) => v !== null);
    const menParts = ["top", "bottom", "footwear"]
      .map((s) => bestForTrack(s, "men"))
      .filter((v) => v !== null);
    const womenScore = womenParts.length ? womenParts.reduce((a, b) => a + b, 0) / womenParts.length : -1e9;
    const menScore = menParts.length ? menParts.reduce((a, b) => a + b, 0) / menParts.length : -1e9;
    const lookGenderPref = womenScore >= menScore ? "women" : "men";
    coherentAuds = new Set([lookGenderPref, "unisex"]);
  }

  const slotsOut = {};
  for (const [slot, scored] of Object.entries(slotRawScored)) {
    const filteredScored = scored.filter((e) => {
      if (!coherentAuds.has(e.it.aud)) return false;
      const tLow = String(e.it.title || "").toLowerCase();
      // Never put jewelry ("tennis bracelet") in the footwear slot
      if (slot === "footwear" && /\b(?:bracelet|necklace|earring|ring|pendant|jewelry)\b/.test(tLow)) {
        return false;
      }
      // Avoid overtly floral/feminine items when a look is on the men's track
      if (coherentAuds.has("men") && !coherentAuds.has("women")) {
        if (slot === "bag" && /\b(?:floral|rose print|flower print|purse)\b/.test(tLow)) {
          return false;
        }
        if (/\b(?:tummy\s+control|cascading\s+cardigan|duster|yoga\s+pilates|maternity)\b/.test(tLow)) {
          return false;
        }
      }
      return true;
    });
    if (!filteredScored.length) continue;

    const topPool = filteredScored.slice(0, Math.max(topPerSlot * 4, 24));
    const chosen = [];
    const brandCounts = {};

    while (topPool.length && chosen.length < topPerSlot) {
      let bestPos = 0;
      let bestAdj = -1e9;
      for (let p = 0; p < topPool.length; p += 1) {
        const b = String(topPool[p].it.brand || "").toLowerCase();
        const adj = topPool[p].score - 0.03 * (brandCounts[b] || 0);
        if (adj > bestAdj) {
          bestAdj = adj;
          bestPos = p;
        }
      }
      const picked = topPool.splice(bestPos, 1)[0];
      const b = String(picked.it.brand || "").toLowerCase();
      brandCounts[b] = (brandCounts[b] || 0) + 1;
      chosen.push({
        item_idx: picked.it.item_idx,
        slot: picked.it.slot,
        audience: picked.it.aud,
        title: picked.it.title,
        brand: picked.it.brand,
        category_l2: picked.it.cat_l2,
        category_l3: picked.it.cat_l3,
        price: picked.it.price,
        score: Number(picked.score.toFixed(4)),
        multimodal_sim: Number(picked.mm.toFixed(4)),
        is_anchor: false,
        colors: picked.it.colors || [],
        vibes: picked.it.vibes || [],
        drivers: picked.drivers,
      });
    }
    if (chosen.length) slotsOut[slot] = chosen;
  }

  // Enforce one_piece vs (top + bottom) exclusivity when assembling complete_look
  const chosenSlotsForLook = new Set(Object.keys(slotsOut));
  if (chosenSlotsForLook.has("one_piece") && (chosenSlotsForLook.has("top") || chosenSlotsForLook.has("bottom"))) {
    let oneScore = slotsOut.one_piece[0].score;
    if (parsed.preferOnePiece) oneScore += 0.12;
    const sepParts = [];
    if (slotsOut.top) sepParts.push(slotsOut.top[0].score);
    if (slotsOut.bottom) sepParts.push(slotsOut.bottom[0].score);
    let sepScore = sepParts.length ? sepParts.reduce((a, b) => a + b, 0) / sepParts.length : -1e9;
    if (parsed.preferSeparates) sepScore += 0.12;
    if (
      !parsed.preferOnePiece &&
      !["dress", "vestido", "jumpsuit", "romper", "boho", "cocktail"].some((w) => queryTokens.has(w))
    ) {
      const vibeUnion = new Set([...seedVibes, ...queryVibes]);
      if (
        ["casual", "minimalist", "streetwear", "athleisure"].some((v) => vibeUnion.has(v)) ||
        seedSlots.has("footwear")
      ) {
        sepScore += 0.08;
      }
    }

    if (oneScore >= sepScore) {
      chosenSlotsForLook.delete("top");
      chosenSlotsForLook.delete("bottom");
      if (!excludedSlots.includes("top")) excludedSlots.push("top");
      if (!excludedSlots.includes("bottom")) excludedSlots.push("bottom");
    } else {
      chosenSlotsForLook.delete("one_piece");
      if (!excludedSlots.includes("one_piece")) excludedSlots.push("one_piece");
    }
  }

  const slotToLookItem = {};
  const extraAnchors = [];
  for (const anch of anchorItems) {
    if (allSlots.includes(anch.slot) && !slotToLookItem[anch.slot]) {
      slotToLookItem[anch.slot] = anch;
    } else {
      extraAnchors.push(anch);
    }
  }

  for (const slot of allSlots) {
    if (slotToLookItem[slot]) continue;
    if (chosenSlotsForLook.has(slot) && slotsOut[slot] && slotsOut[slot].length) {
      const cands = slotsOut[slot];
      const swapPos = Number.isInteger(slotSwaps[slot]) ? clamp(slotSwaps[slot], 0, cands.length - 1) : 0;
      slotToLookItem[slot] = cands[swapPos];
    }
  }

  const completeLook = [];
  const seenLook = new Set();
  for (const slot of allSlots) {
    const cand = slotToLookItem[slot];
    if (cand && !seenLook.has(cand.item_idx)) {
      seenLook.add(cand.item_idx);
      completeLook.push(cand);
    }
  }
  for (const anch of extraAnchors) {
    if (!seenLook.has(anch.item_idx)) {
      seenLook.add(anch.item_idx);
      completeLook.push(anch);
    }
  }

  return {
    anchor_items: anchorItems,
    effective_audience: effectiveAudience,
    query_text: String(queryText || "").trim() || null,
    slots: slotsOut,
    complete_look: completeLook,
    excluded_slots: excludedSlots,
  };
}

// ---------------------------------------------------------------------------
// DOM Rendering (Browser Only)
// ---------------------------------------------------------------------------

function resolveCurrentResponse() {
  const q = STATE.queryText.trim();
  if (STATE.history.length === 0 && DEMO.presets && DEMO.presets[q]) {
    return { ...DEMO.presets[q], mode: "exact", zero_match: false };
  }
  return runLiveClientTwoStage(q, STATE.history);
}

function renderChips() {
  const bar = document.getElementById("chip-bar");
  if (!bar) return;
  bar.innerHTML = EXAMPLE_QUERIES.map((q) => {
    const active = STATE.queryText.trim() === q ? "active" : "";
    return `<button class="chip-btn ${active}" type="button" data-query="${escapeHtml(q)}">${escapeHtml(q)}</button>`;
  }).join("");

  bar.querySelectorAll(".chip-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const q = btn.getAttribute("data-query") || "";
      STATE.queryText = q;
      const inp = document.getElementById("query-input");
      if (inp) inp.value = q;
      renderAll();
    });
  });
}

function renderSessionStrip() {
  const strip = document.getElementById("session-strip");
  if (!strip) return;
  const pills = [];
  if (STATE.queryText.trim()) {
    pills.push(`<span class="session-pill query">Query: "${escapeHtml(STATE.queryText.trim())}"</span>`);
  }
  STATE.history.forEach((idx, pos) => {
    const it = ITEM_BY_IDX.get(idx);
    const label = it ? it.title.slice(0, 32) : `Item #${idx}`;
    pills.push(`<span class="session-pill"><b>#${pos + 1}</b> ${escapeHtml(label)}</span>`);
  });
  if (!pills.length) {
    pills.push('<span class="session-pill muted">Cold start — click any card or search a PT-BR/EN vibe</span>');
  }
  strip.innerHTML = `<span class="session-label">Active Session:</span>${pills.join("")}`;
}

function openLookWithSeed(itemIdx) {
  STATE.lookSeedIdx = Number.isFinite(itemIdx) ? itemIdx : null;
  STATE.lookSwaps = {};
  const selectEl = document.getElementById("look-seed-select");
  if (selectEl) {
    selectEl.value = STATE.lookSeedIdx !== null ? String(STATE.lookSeedIdx) : "";
  }
  switchTab("look");
  renderLookView();
}

function renderGallery(resp) {
  const grid = document.getElementById("gallery-grid");
  const sub = document.getElementById("gallery-sub");
  if (!grid || !sub) return;

  if (resp.zero_match || !resp.recommendations || !resp.recommendations.length) {
    sub.textContent = "Zero category/lexical matches — no unrelated fallback items injected";
    const chipBtns = EXAMPLE_QUERIES.map(
      (q) => `<button class="chip-btn zero-sug-btn" type="button" data-query="${escapeHtml(q)}">${escapeHtml(q)}</button>`
    ).join("");
    grid.innerHTML = `
      <div class="zero-match-card">
        <h3>No matching fashion items found for "${escapeHtml(resp.query_text || STATE.queryText)}"</h3>
        <p>
          Try broadening color, material, or garment terms in PT-BR or EN—or test one of these curated queries:
        </p>
        <div class="zero-match-chips">${chipBtns}</div>
      </div>
    `;
    grid.querySelectorAll(".zero-sug-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const q = btn.getAttribute("data-query") || "";
        STATE.queryText = q;
        const inp = document.getElementById("query-input");
        if (inp) inp.value = q;
        renderAll();
      });
    });
    return;
  }

  sub.textContent =
    resp.mode === "exact"
      ? "Exact 24,767-item FAISS + LightGBM results (Click card to refine · Montar Look to style)"
      : "Live interactive client re-ranking (Click card to refine · Montar Look to style)";

  grid.innerHTML = resp.recommendations
    .map((c) => {
      const badges = [];
      if (c.is_cold_test) badges.push('<span class="badge cold">Cold Start</span>');
      if (c.is_long_tail) badges.push('<span class="badge tail">Long Tail</span>');
      if (c.rank_delta > 0) badges.push(`<span class="badge delta-up">▲+${c.rank_delta}</span>`);
      else if (c.rank_delta < 0) badges.push(`<span class="badge delta-down">▼${c.rank_delta}</span>`);

      return `
        <div class="product-card" role="button" tabindex="0" data-item-idx="${c.item_idx}">
          <div class="product-thumb-wrap">
            <span class="rank-badge">#${c.stage2_rank}</span>
            <img src="./thumbs/${c.item_idx}.jpg" alt="${escapeHtml(c.title)}" loading="lazy" />
          </div>
          <div class="product-body">
            <div class="product-title">${escapeHtml(c.title)}</div>
            <div class="product-meta">
              <span>${escapeHtml(c.brand)}</span>
              <span class="product-price">$${Number(c.price).toFixed(2)}</span>
            </div>
            <div class="product-card-footer">
              <div class="product-badges">${badges.join("")}</div>
              <button class="btn-look" type="button" data-look-idx="${c.item_idx}">Montar Look</button>
            </div>
          </div>
        </div>
      `;
    })
    .join("");

  const handleCardActivate = (card) => {
    const itemIdx = Number(card.getAttribute("data-item-idx"));
    if (Number.isFinite(itemIdx) && !STATE.history.includes(itemIdx)) {
      STATE.history = [...STATE.history, itemIdx];
      renderAll();
    }
  };

  grid.querySelectorAll(".product-card").forEach((card) => {
    card.addEventListener("click", (e) => {
      if (e.target.closest(".btn-look")) return;
      handleCardActivate(card);
    });
    card.addEventListener("keydown", (e) => {
      if (e.target.closest(".btn-look")) return;
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        handleCardActivate(card);
      }
    });
  });

  grid.querySelectorAll(".btn-look").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      const idx = Number(btn.getAttribute("data-look-idx"));
      openLookWithSeed(idx);
    });
  });
}

function renderXRay(resp) {
  const container = document.getElementById("xray-panel");
  if (!container) return;

  if (resp.zero_match || !resp.xray_candidates || !resp.xray_candidates.length) {
    container.innerHTML = `
      <div class="xray-shell">
        <div class="xray-header">
          <div>
            <div class="xray-title">Pipeline X-Ray — Intent Gate</div>
            <div class="xray-sub">Strict category &amp; lexical grounding blocked unrelated items</div>
          </div>
          <div class="latency-row">
            <span class="lat-pill">S1 ${resp.stage1_latency_ms.toFixed(1)} ms</span>
            <span class="lat-pill total">Total ${resp.total_latency_ms.toFixed(1)} ms</span>
          </div>
        </div>
        <div class="mode-banner live">
          <b>Zero-Match Guard Active:</b> No catalog items satisfied the query's lexical or fashion-slot constraints. Rather than backfilling with popular off-category items, results are left empty.
        </div>
      </div>
    `;
    return;
  }

  const isExact = resp.mode === "exact";
  const bannerHtml = isExact
    ? '<div class="mode-banner"><b>Exact Server Snapshot:</b> Precomputed over all 24,767 items with bilingual intent grounding &amp; LightGBM TreeSHAP drivers.</div>'
    : '<div class="mode-banner live"><b>Live Session Interactive Mode:</b> Real-time browser BM25 + bilingual intent alignment + 48-D cosine reranking.</div>';

  const cardsHtml = resp.xray_candidates
    .slice(0, 6)
    .map((c) => {
      const flags = [];
      if (c.is_cold_test) flags.push('<span class="badge cold">Cold Start</span>');
      if (c.is_long_tail) flags.push('<span class="badge tail">Long Tail</span>');

      let deltaBadge = '<span class="badge delta-eq">= Stage 1</span>';
      if (c.rank_delta > 0) deltaBadge = `<span class="badge delta-up">▲ +${c.rank_delta}</span>`;
      else if (c.rank_delta < 0) deltaBadge = `<span class="badge delta-down">▼ ${c.rank_delta}</span>`;

      const contribs = c.top_contributions || [];
      const maxAbs = Math.max(0.01, ...contribs.map((x) => Math.abs(x.shap_value)));
      const barsHtml = contribs
        .map((drv) => {
          const fname = FEATURE_LABELS[drv.feature_name] || drv.feature_name;
          const pos = drv.shap_value >= 0;
          const cls = pos ? "pos" : "neg";
          const sign = pos ? "+" : "";
          const widthPct = Math.min(100, Math.round((Math.abs(drv.shap_value) / maxAbs) * 100));
          return `
            <div class="contrib-row">
              <span class="contrib-name">${escapeHtml(fname)}</span>
              <div class="contrib-track"><div class="contrib-fill ${cls}" style="width:${widthPct}%"></div></div>
              <span class="contrib-val ${cls}">${sign}${drv.shap_value.toFixed(3)}</span>
            </div>
          `;
        })
        .join("");

      return `
        <div class="xray-card">
          <div class="xray-card-top">
            <div>
              <div class="xray-rank">#${c.stage2_rank} <span class="xray-meta">(Stage 1: #${c.stage1_rank})</span></div>
              <div class="xray-name">${escapeHtml(c.title.slice(0, 56))}</div>
              <div class="xray-meta">${escapeHtml(c.brand)} · ${escapeHtml(c.category_l3)} · $${Number(c.price).toFixed(2)}</div>
            </div>
            <div>${deltaBadge} ${flags.join(" ")}</div>
          </div>
          <div class="contrib-list">${barsHtml}</div>
        </div>
      `;
    })
    .join("");

  container.innerHTML = `
    <div class="xray-shell">
      <div class="xray-header">
        <div>
          <div class="xray-title">Pipeline X-Ray — TreeSHAP Contributions</div>
          <div class="xray-sub">Stage 1 Retrieval vs. Stage 2 Query-Grounded Reranker</div>
        </div>
        <div class="latency-row">
          <span class="lat-pill">S1 ${resp.stage1_latency_ms.toFixed(1)} ms</span>
          <span class="lat-pill">S2 ${resp.stage2_latency_ms.toFixed(1)} ms</span>
          <span class="lat-pill total">Total ${resp.total_latency_ms.toFixed(1)} ms</span>
        </div>
      </div>
      ${bannerHtml}
      ${cardsHtml}
    </div>
  `;
}

function buildUmapTraces(highlightGroups) {
  const traces = [];
  const catGroups = DEMO.categories.map((cat) => ({ name: cat.name, color: cat.color, x: [], y: [] }));
  for (const [x, y, cid] of DEMO.umap_bg) {
    if (catGroups[cid]) {
      catGroups[cid].x.push(x);
      catGroups[cid].y.push(y);
    }
  }
  for (const grp of catGroups) {
    if (!grp.x.length) continue;
    traces.push({
      x: grp.x,
      y: grp.y,
      mode: "markers",
      type: "scatter",
      name: grp.name,
      hovertemplate: `Category: ${grp.name}<extra></extra>`,
      marker: { size: 5.5, color: grp.color, opacity: 0.42 },
    });
  }
  for (const tr of highlightGroups) traces.push(tr);
  return traces;
}

function renderUmap(resp) {
  const chartEl = document.getElementById("umap-chart");
  if (!chartEl || typeof window === "undefined" || !window.Plotly) return;

  const extra = [];
  if (STATE.history.length > 0) {
    const hx = [];
    const hy = [];
    const htext = [];
    STATE.history.forEach((idx, step) => {
      const it = ITEM_BY_IDX.get(idx);
      if (!it) return;
      hx.push(it.x);
      hy.push(it.y);
      htext.push(`<b>Clicked #${step + 1}:</b> ${escapeHtml(it.title)}`);
    });
    if (hx.length) {
      extra.push({
        x: hx,
        y: hy,
        mode: "markers",
        type: "scatter",
        name: "Clicked Items",
        text: htext,
        hovertemplate: "%{text}<extra>History</extra>",
        marker: { size: 11, symbol: "square", color: "#FAF8F5", line: { color: "#181615", width: 2 } },
      });
    }
  }

  const rx = [];
  const ry = [];
  const rtext = [];
  (resp.recommendations || []).forEach((c) => {
    const it = ITEM_BY_IDX.get(c.item_idx);
    if (!it) return;
    rx.push(it.x);
    ry.push(it.y);
    rtext.push(`<b>S2 #${c.stage2_rank} (S1 #${c.stage1_rank})</b><br>${escapeHtml(c.title)}<br>${escapeHtml(c.brand)} · $${Number(c.price).toFixed(2)}`);
  });
  if (rx.length) {
    extra.push({
      x: rx,
      y: ry,
      mode: "markers",
      type: "scatter",
      name: "Top-K Recs",
      text: rtext,
      hovertemplate: "%{text}<extra>Recommended</extra>",
      marker: { size: 10, symbol: "diamond", color: "#D94F30", opacity: 0.9, line: { color: "#181615", width: 1.2 } },
    });
  }

  if (resp.user_2d_trajectory && resp.user_2d_trajectory.length > 0) {
    const traj = resp.user_2d_trajectory;
    extra.push({
      x: traj.map((p) => p.x),
      y: traj.map((p) => p.y),
      mode: "lines+markers+text",
      type: "scatter",
      name: "User Trajectory",
      text: traj.map((p) => String(p.step)),
      textposition: "top right",
      textfont: { size: 12, color: "#181615" },
      customdata: traj.map((p) => `<b>Step ${p.step}</b>: ${escapeHtml(p.label)}`),
      hovertemplate: "%{customdata}<extra>User Position</extra>",
      line: { color: "#181615", width: 3 },
      marker: { size: 16, color: "#F5B841", line: { color: "#181615", width: 2 } },
    });
  }

  const traces = buildUmapTraces(extra);
  const layout = {
    template: "plotly_white",
    autosize: true,
    paper_bgcolor: "#FAF8F5",
    plot_bgcolor: "#FFFFFF",
    margin: { l: 44, r: 18, t: 48, b: 102 },
    height: 490,
    title: {
      text: "Catalog Semantic Space (UMAP 2D) & Live User Trajectory",
      font: { size: 15, family: "Georgia, serif", color: "#181615" },
      x: 0.01,
      y: 0.97,
    },
    legend: { orientation: "h", yanchor: "top", y: -0.18, xanchor: "left", x: 0, font: { size: 11 } },
    xaxis: { showgrid: true, gridcolor: "#F0ECE4", zeroline: false, title: "UMAP-1" },
    yaxis: { showgrid: true, gridcolor: "#F0ECE4", zeroline: false, title: "UMAP-2" },
  };
  window.Plotly.react(chartEl, traces, layout, { responsive: true, displayModeBar: false });
}

function populateLookSeedDropdown() {
  const sel = document.getElementById("look-seed-select");
  if (!sel || !DEMO) return;
  const wearable = DEMO.items.filter((it) => it.slot !== "excluded" && it.aud !== "kids");
  const pool = wearable.length ? wearable : DEMO.items;
  const sorted = [...pool].sort((a, b) => (b.rating_count_s1_log || 0) - (a.rating_count_s1_log || 0)).slice(0, 120);
  const opts = ['<option value="">(Query-Only / Auto Anchor)</option>'];
  for (const it of sorted) {
    opts.push(
      `<option value="${it.item_idx}">[${escapeHtml(it.slot.toUpperCase())} · ${escapeHtml(it.aud)}] ${escapeHtml(it.title.slice(0, 58))} ($${Number(it.price).toFixed(0)})</option>`
    );
  }
  sel.innerHTML = opts.join("");
  if (STATE.lookSeedIdx !== null && ITEM_BY_IDX.has(STATE.lookSeedIdx)) {
    if (!sorted.some((it) => it.item_idx === STATE.lookSeedIdx)) {
      const anch = ITEM_BY_IDX.get(STATE.lookSeedIdx);
      sel.insertAdjacentHTML(
        "beforeend",
        `<option value="${anch.item_idx}">[${escapeHtml(anch.slot.toUpperCase())} · ${escapeHtml(anch.aud)}] ${escapeHtml(anch.title.slice(0, 58))}</option>`
      );
    }
    sel.value = String(STATE.lookSeedIdx);
  }
}

function renderLookView() {
  if (!DEMO) return;
  const chipBar = document.getElementById("look-chip-bar");
  if (chipBar) {
    chipBar.innerHTML = OUTFIT_EXAMPLE_QUERIES.map((q) => {
      const active = STATE.lookQuery.trim() === q && STATE.lookSeedIdx === null ? "active" : "";
      return `<button class="chip-btn look-chip-btn ${active}" type="button" data-look-query="${escapeHtml(q)}">${escapeHtml(q)}</button>`;
    }).join("");
    chipBar.querySelectorAll(".look-chip-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        STATE.lookSeedIdx = null;
        STATE.lookQuery = btn.getAttribute("data-look-query") || "";
        STATE.lookSwaps = {};
        const sel = document.getElementById("look-seed-select");
        const inp = document.getElementById("look-query-input");
        if (sel) sel.value = "";
        if (inp) inp.value = STATE.lookQuery;
        renderLookView();
      });
    });
  }

  const look = buildLookClientSide({
    seedItemIdxs: STATE.lookSeedIdx !== null ? [STATE.lookSeedIdx] : [],
    queryText: STATE.lookQuery,
    slotSwaps: STATE.lookSwaps,
    topPerSlot: 4,
  });
  if (!look) return;

  const slotLabels = (DEMO.outfit_rules && DEMO.outfit_rules.slot_labels) || {};
  const anchorStrip = document.getElementById("look-anchor-strip");
  if (anchorStrip) {
    const anch = look.anchor_items[0];
    const qPill = look.query_text
      ? `<span class="session-pill query">Vibe: "${escapeHtml(look.query_text)}"</span>`
      : "";
    const exclNote = look.excluded_slots.length
      ? `<span class="session-pill muted">Exclusive guard: skips ${escapeHtml(look.excluded_slots.join(", "))}</span>`
      : "";
    anchorStrip.innerHTML = `
      <span class="session-label">Look Anchor:</span>
      <span class="session-pill"><b>${escapeHtml(slotLabels[anch.slot] || anch.slot)}</b> · ${escapeHtml(anch.title.slice(0, 44))}</span>
      <span class="session-pill">Audience: <b>${escapeHtml(titleCase(look.effective_audience))}</b></span>
      ${qPill}
      ${exclNote}
    `;
  }

  const metaPills = document.getElementById("look-meta-pills");
  if (metaPills) {
    metaPills.innerHTML = `
      <span class="lat-pill">${look.complete_look.length} Pieces</span>
      <span class="lat-pill total">${escapeHtml(titleCase(look.effective_audience))} Look</span>
    `;
  }

  const completeGrid = document.getElementById("look-complete-grid");
  if (completeGrid) {
    completeGrid.innerHTML = look.complete_look
      .map((piece) => {
        const slotLbl = slotLabels[piece.slot] || piece.slot;
        const drvHtml = (piece.drivers || [])
          .slice(0, 3)
          .map((d) => `<div class="look-driver-tag">${escapeHtml(d)}</div>`)
          .join("");
        return `
          <div class="look-piece-card ${piece.is_anchor ? "anchor" : ""}">
            <div class="product-thumb-wrap">
              <span class="slot-badge">${escapeHtml(slotLbl)}</span>
              ${piece.is_anchor ? '<span class="anchor-badge">Anchor</span>' : ""}
              <img src="./thumbs/${piece.item_idx}.jpg" alt="${escapeHtml(piece.title)}" loading="lazy" />
            </div>
            <div class="product-body">
              <div class="product-title">${escapeHtml(piece.title)}</div>
              <div class="product-meta">
                <span>${escapeHtml(piece.brand)} · ${escapeHtml(titleCase(piece.audience))}</span>
                <span class="product-price">$${Number(piece.price).toFixed(2)}</span>
              </div>
              <div class="look-driver-list">${drvHtml}</div>
            </div>
          </div>
        `;
      })
      .join("");
  }

  const slotsPanel = document.getElementById("look-slots-panel");
  if (slotsPanel) {
    const selectedBySlot = new Map(look.complete_look.map((p) => [p.slot, p.item_idx]));
    const slotGroupsHtml = Object.entries(look.slots)
      .map(([slot, cands]) => {
        const isExcluded = look.excluded_slots.includes(slot);
        const slotLbl = slotLabels[slot] || slot;
        const activeId = selectedBySlot.get(slot);
        const btns = cands
          .map((c, altIdx) => {
            const isSel = activeId === c.item_idx;
            return `
              <button class="look-alt-btn ${isSel ? "selected" : ""}" type="button" data-slot="${escapeHtml(slot)}" data-alt-idx="${altIdx}" ${isExcluded ? "disabled" : ""}>
                <img src="./thumbs/${c.item_idx}.jpg" alt="${escapeHtml(c.title)}" loading="lazy" />
                <div class="look-alt-info">
                  <div class="look-alt-title">${escapeHtml(c.title)}</div>
                  <div class="look-alt-meta">${escapeHtml(c.brand)} · $${Number(c.price).toFixed(2)} · score ${c.score.toFixed(2)}</div>
                </div>
              </button>
            `;
          })
          .join("");
        return `
          <div class="look-slot-group ${isExcluded ? "excluded" : ""}">
            <div class="look-slot-header">
              <span>${escapeHtml(slotLbl)}</span>
              <span class="xray-meta">${isExcluded ? "Excluded by Dress/Separates rule" : `${cands.length} compatible`}</span>
            </div>
            <div class="look-alt-list">${btns}</div>
          </div>
        `;
      })
      .join("");
    slotsPanel.innerHTML = slotGroupsHtml || '<div class="loading-box">No open complementary slots for this anchor.</div>';

    slotsPanel.querySelectorAll(".look-alt-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const slot = btn.getAttribute("data-slot");
        const altIdx = Number(btn.getAttribute("data-alt-idx"));
        if (slot && Number.isFinite(altIdx)) {
          STATE.lookSwaps = { ...STATE.lookSwaps, [slot]: altIdx };
          renderLookView();
        }
      });
    });
  }

  const lookUmap = document.getElementById("look-umap-chart");
  if (lookUmap && typeof window !== "undefined" && window.Plotly) {
    const ax = [];
    const ay = [];
    const atext = [];
    const px = [];
    const py = [];
    const ptext = [];
    for (const piece of look.complete_look) {
      const it = ITEM_BY_IDX.get(piece.item_idx);
      if (!it) continue;
      const lbl = `<b>${escapeHtml(slotLabels[piece.slot] || piece.slot)}</b><br>${escapeHtml(piece.title)}<br>$${Number(piece.price).toFixed(2)}`;
      if (piece.is_anchor) {
        ax.push(it.x);
        ay.push(it.y);
        atext.push(lbl);
      } else {
        px.push(it.x);
        py.push(it.y);
        ptext.push(lbl);
      }
    }
    const extra = [];
    if (px.length) {
      extra.push({
        x: px,
        y: py,
        mode: "markers+text",
        type: "scatter",
        name: "Complementary Look Pieces",
        text: look.complete_look.filter((p) => !p.is_anchor).map((p) => slotLabels[p.slot] || p.slot),
        textposition: "top center",
        customdata: ptext,
        hovertemplate: "%{customdata}<extra>Look Piece</extra>",
        marker: { size: 12, symbol: "diamond", color: "#1E6B52", line: { color: "#181615", width: 1.5 } },
      });
    }
    if (ax.length) {
      extra.push({
        x: ax,
        y: ay,
        mode: "markers+text",
        type: "scatter",
        name: "Anchor Piece",
        text: ["Anchor"],
        textposition: "top center",
        customdata: atext,
        hovertemplate: "%{customdata}<extra>Anchor</extra>",
        marker: { size: 16, symbol: "star", color: "#B85A3A", line: { color: "#181615", width: 2 } },
      });
    }
    const traces = buildUmapTraces(extra);
    window.Plotly.react(
      lookUmap,
      traces,
      {
        template: "plotly_white",
        autosize: true,
        paper_bgcolor: "#FAF8F5",
        plot_bgcolor: "#FFFFFF",
        margin: { l: 44, r: 18, t: 48, b: 102 },
        height: 460,
        title: {
          text: "Montar Look — Outfit Pieces in Catalog Semantic Space (UMAP 2D)",
          font: { size: 15, family: "Georgia, serif", color: "#181615" },
          x: 0.01,
          y: 0.97,
        },
        legend: { orientation: "h", yanchor: "top", y: -0.18, xanchor: "left", x: 0, font: { size: 11 } },
        xaxis: { showgrid: true, gridcolor: "#F0ECE4", zeroline: false, title: "UMAP-1" },
        yaxis: { showgrid: true, gridcolor: "#F0ECE4", zeroline: false, title: "UMAP-2" },
      },
      { responsive: true, displayModeBar: false }
    );
  }
}

function renderBenchmarkView() {
  if (BENCHMARK_RENDERED || !DEMO || !DEMO.benchmark) return;
  BENCHMARK_RENDERED = true;

  const tbody = document.getElementById("bench-tbody");
  if (tbody) {
    tbody.innerHTML = DEMO.benchmark
      .map((r) => {
        const cls = r.model === "two_stage_complete" || r.model === "siglip2_ft_multimodal_no_hn" ? "highlight-row" : "";
        return `
          <tr class="${cls}">
            <td><code>${escapeHtml(r.model)}</code></td>
            <td>${r.overall_ndcg_10.toFixed(4)}</td>
            <td>${r.overall_recall_10.toFixed(4)}</td>
            <td>${r.overall_recall_50.toFixed(4)}</td>
            <td>${r.overall_mrr_10.toFixed(4)}</td>
            <td>${r.warm_ndcg_10.toFixed(4)}</td>
            <td>${r.cold_recall_10.toFixed(4)}</td>
            <td>${r.long_tail_ndcg_10.toFixed(4)}</td>
            <td>${r.ptbr_recall_10.toFixed(4)}</td>
            <td>${r.coverage_10.toFixed(4)}</td>
            <td>${r.ild_10.toFixed(4)}</td>
            <td>${r.p50_ms.toFixed(2)}</td>
          </tr>
        `;
      })
      .join("");
  }

  const chartEl = document.getElementById("bench-chart");
  if (chartEl && typeof window !== "undefined" && window.Plotly) {
    const models = DEMO.benchmark.map((r) => r.model);
    const traces = [
      {
        name: "Overall NDCG@10",
        x: models,
        y: DEMO.benchmark.map((r) => r.overall_ndcg_10),
        type: "bar",
        marker: { color: "#1c1917" },
      },
      {
        name: "Cold Recall@10",
        x: models,
        y: DEMO.benchmark.map((r) => r.cold_recall_10),
        type: "bar",
        marker: { color: "#234b6e" },
      },
      {
        name: "Long-Tail NDCG@10",
        x: models,
        y: DEMO.benchmark.map((r) => r.long_tail_ndcg_10),
        type: "bar",
        marker: { color: "#b85a3a" },
      },
      {
        name: "Coverage@10 (÷10 scale)",
        x: models,
        y: DEMO.benchmark.map((r) => r.coverage_10 / 10),
        type: "bar",
        marker: { color: "#1e6b52" },
      },
    ];
    window.Plotly.newPlot(
      chartEl,
      traces,
      {
        barmode: "group",
        autosize: true,
        paper_bgcolor: "#FAF8F5",
        plot_bgcolor: "#FFFFFF",
        margin: { l: 48, r: 20, t: 52, b: 132 },
        height: 440,
        title: {
          text: "Accuracy vs. Cold-Start, Long-Tail & Catalog Coverage Across 11 Models",
          font: { size: 15, family: "Georgia, serif", color: "#181615" },
          x: 0.01,
          y: 0.96,
        },
        xaxis: { tickangle: -25 },
        legend: { orientation: "h", yanchor: "top", y: -0.34, xanchor: "center", x: 0.5 },
      },
      { responsive: true, displayModeBar: false }
    );
  }
}

function renderAll() {
  if (!DEMO) return;
  const resp = resolveCurrentResponse();
  STATE.lastResp = resp;
  renderChips();
  renderSessionStrip();
  renderGallery(resp);
  renderXRay(resp);
  renderUmap(resp);
}

function fitPlotlyWidth(elId) {
  const el = document.getElementById(elId);
  if (!el || typeof window === "undefined" || !window.Plotly || !el.data) return;
  const targetW = Math.floor(el.clientWidth || (el.parentElement ? el.parentElement.clientWidth - 28 : 0));
  if (targetW > 120) {
    window.Plotly.relayout(el, { width: targetW });
    window.Plotly.Plots.resize(el);
  }
}

function switchTab(target) {
  STATE.activeTab = target;
  document.querySelectorAll(".view-tab").forEach((b) => {
    const active = b.getAttribute("data-view") === target;
    b.classList.toggle("active", active);
    b.setAttribute("aria-selected", active ? "true" : "false");
  });
  const vs = document.getElementById("view-storefront");
  const vl = document.getElementById("view-look");
  const vb = document.getElementById("view-benchmark");
  if (vs) vs.hidden = target !== "storefront";
  if (vl) vl.hidden = target !== "look";
  if (vb) vb.hidden = target !== "benchmark";

  if (target === "benchmark") {
    renderBenchmarkView();
    requestAnimationFrame(() => fitPlotlyWidth("bench-chart"));
  } else if (target === "look") {
    renderLookView();
    requestAnimationFrame(() => fitPlotlyWidth("look-umap-chart"));
  } else {
    requestAnimationFrame(() => fitPlotlyWidth("umap-chart"));
  }
}

function wireEvents() {
  const searchBtn = document.getElementById("search-btn");
  if (searchBtn) {
    searchBtn.addEventListener("click", () => {
      STATE.queryText = document.getElementById("query-input").value || "";
      renderAll();
    });
  }

  const queryInp = document.getElementById("query-input");
  if (queryInp) {
    queryInp.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        STATE.queryText = e.target.value || "";
        renderAll();
      }
    });
  }

  const clearBtn = document.getElementById("clear-btn");
  if (clearBtn) {
    clearBtn.addEventListener("click", () => {
      STATE.queryText = "";
      STATE.history = [];
      if (queryInp) queryInp.value = "";
      renderAll();
    });
  }

  const lookBuildBtn = document.getElementById("look-build-btn");
  const lookSeedSel = document.getElementById("look-seed-select");
  const lookQueryInp = document.getElementById("look-query-input");
  const lookTop1Btn = document.getElementById("look-style-top1-btn");
  const lookLastBtn = document.getElementById("look-style-last-btn");
  const lookClearBtn = document.getElementById("look-clear-btn");

  const readLookInputs = () => {
    const rawVal = lookSeedSel ? lookSeedSel.value : "";
    STATE.lookSeedIdx = rawVal !== "" && Number.isFinite(Number(rawVal)) ? Number(rawVal) : null;
    STATE.lookQuery = lookQueryInp ? lookQueryInp.value || "" : "";
    STATE.lookSwaps = {};
    renderLookView();
  };

  if (lookBuildBtn) lookBuildBtn.addEventListener("click", readLookInputs);
  if (lookSeedSel) lookSeedSel.addEventListener("change", readLookInputs);
  if (lookQueryInp) {
    lookQueryInp.addEventListener("keydown", (e) => {
      if (e.key === "Enter") readLookInputs();
    });
  }
  if (lookTop1Btn) {
    lookTop1Btn.addEventListener("click", () => {
      const top1 = STATE.lastResp && STATE.lastResp.recommendations && STATE.lastResp.recommendations[0];
      if (top1) openLookWithSeed(top1.item_idx);
    });
  }
  if (lookLastBtn) {
    lookLastBtn.addEventListener("click", () => {
      const last = STATE.history.length ? STATE.history[STATE.history.length - 1] : null;
      if (last !== null) openLookWithSeed(last);
      else {
        const top1 = STATE.lastResp && STATE.lastResp.recommendations && STATE.lastResp.recommendations[0];
        if (top1) openLookWithSeed(top1.item_idx);
      }
    });
  }
  if (lookClearBtn) {
    lookClearBtn.addEventListener("click", () => {
      STATE.lookSeedIdx = null;
      STATE.lookQuery = "";
      STATE.lookSwaps = {};
      if (lookSeedSel) lookSeedSel.value = "";
      if (lookQueryInp) lookQueryInp.value = "";
      renderLookView();
    });
  }

  document.querySelectorAll(".view-tab").forEach((tabBtn) => {
    tabBtn.addEventListener("click", () => {
      switchTab(tabBtn.getAttribute("data-view"));
    });
  });

  let resizeTimer = null;
  const scheduleFit = () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => {
      if (STATE.activeTab === "benchmark" && BENCHMARK_RENDERED) fitPlotlyWidth("bench-chart");
      else if (STATE.activeTab === "look") fitPlotlyWidth("look-umap-chart");
      else if (STATE.activeTab === "storefront") fitPlotlyWidth("umap-chart");
    }, 60);
  };
  window.addEventListener("resize", scheduleFit);
  if (typeof ResizeObserver !== "undefined") {
    const ro = new ResizeObserver(scheduleFit);
    ["umap-chart", "look-umap-chart", "bench-chart"].forEach((id) => {
      const el = document.getElementById(id);
      if (el) ro.observe(el);
    });
  }
}

async function init() {
  wireEvents();
  const res = await fetch("./data/demo_data.json");
  if (!res.ok) throw new Error(`Failed to fetch demo_data.json: ${res.status}`);
  const payload = await res.json();
  setDemoData(payload);

  const pill = document.getElementById("pill-catalog-count");
  if (pill && DEMO.meta && DEMO.meta.total_catalog_items) {
    pill.textContent = `${DEMO.meta.total_catalog_items.toLocaleString("en-US")} Catalog Items`;
  }
  populateLookSeedDropdown();
  renderAll();
  renderLookView();
}

if (typeof document !== "undefined" && typeof window !== "undefined") {
  init().catch((err) => {
    console.error(err);
    const grid = document.getElementById("gallery-grid");
    if (grid) {
      grid.innerHTML = `<div class="loading-box">Error loading demo data: ${escapeHtml(err.message)}</div>`;
    }
  });
}

if (typeof module !== "undefined" && module.exports) {
  module.exports = {
    setDemoData,
    parseFashionQuery,
    scoreCatalogQuery,
    encodeQueryClientSide,
    runLiveClientTwoStage,
    buildLookClientSide,
    parseOutfitQueryClient,
    tokenize,
    stripAccents,
  };
}
