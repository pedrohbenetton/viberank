/* Client-side Two-Stage Multimodal RecSys + TreeSHAP X-Ray + Plotly UMAP */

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

let DEMO = null;
let ITEM_BY_IDX = new Map();
let TOKEN_IDF = new Map();
let STATE = {
  queryText: "",
  history: [],
  activeTab: "storefront",
};
let BENCHMARK_RENDERED = false;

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
  const cleaned = stripAccents(str.toLowerCase());
  return cleaned.match(/[a-z0-9]+/g) || [];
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
  let sum = 0;
  for (let i = 0; i < a.length; i += 1) {
    sum += a[i] * b[i];
  }
  return sum;
}

function buildTokenIdf() {
  TOKEN_IDF = new Map();
  if (!DEMO || !DEMO.items.length) return;
  const df = new Map();
  for (const it of DEMO.items) {
    const uniq = new Set(it.toks || []);
    for (const tok of uniq) {
      df.set(tok, (df.get(tok) || 0) + 1);
    }
  }
  const nDocs = DEMO.items.length;
  for (const [tok, cnt] of df.entries()) {
    TOKEN_IDF.set(tok, Math.log((nDocs + 1) / (cnt + 1)) + 1.0);
  }
}

function encodeQueryClientSide(queryText) {
  const rawTokens = tokenize(queryText);
  if (!rawTokens.length) return null;

  const groups = [];
  const phrase = rawTokens.join(" ");
  const lexicon = DEMO.lexicon || {};
  for (const [k, vals] of Object.entries(lexicon)) {
    if (k.includes(" ") && phrase.includes(k)) {
      groups.push(new Set(vals));
    }
  }
  for (const tok of rawTokens) {
    const grp = new Set([tok]);
    if (lexicon[tok]) {
      lexicon[tok].forEach((t) => grp.add(t));
    }
    groups.push(grp);
  }

  const nGroups = Math.max(1, groups.length);
  const scored = [];
  for (let pos = 0; pos < DEMO.items.length; pos += 1) {
    const it = DEMO.items[pos];
    const itToks = new Set(it.toks || []);
    const itCtoks = new Set(it.ctoks || []);
    let groupSum = 0;
    let matchedGroups = 0;
    for (const grp of groups) {
      let bestTok = 0;
      let bestCat = 0;
      let hit = false;
      for (const t of grp) {
        if (itToks.has(t)) {
          hit = true;
          const idf = TOKEN_IDF.get(t) || 1.0;
          if (idf > bestTok) bestTok = idf;
        }
        if (itCtoks.has(t)) {
          const idf = TOKEN_IDF.get(t) || 1.0;
          if (idf > bestCat) bestCat = idf;
        }
      }
      if (hit) {
        matchedGroups += 1;
        groupSum += bestTok + 1.5 * bestCat;
      }
    }
    if (matchedGroups > 0) {
      scored.push({ pos, score: groupSum * (matchedGroups / nGroups) });
    }
  }

  if (!scored.length) return null;
  scored.sort((a, b) => b.score - a.score);
  const top = scored.slice(0, 15);
  const dim = DEMO.items[0].emb.length;
  const acc = new Float32Array(dim);
  for (const hit of top) {
    const w = Math.pow(hit.score, 3);
    const emb = DEMO.items[hit.pos].emb;
    for (let d = 0; d < dim; d += 1) {
      acc[d] += w * emb[d];
    }
  }
  return l2Normalize(acc);
}

function computeUserVectorClientSide(historyIdxs, queryVec) {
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

function runLiveClientTwoStage(queryText, historyIdxs) {
  const t0 = performance.now();
  const qVec = queryText.trim() ? encodeQueryClientSide(queryText.trim()) : null;
  const uVec = computeUserVectorClientSide(historyIdxs, qVec);

  if (!uVec) {
    return DEMO.presets[""];
  }

  const excluded = new Set(historyIdxs);
  const stage1Scored = [];
  for (const it of DEMO.items) {
    if (excluded.has(it.item_idx)) continue;
    stage1Scored.push({ it, s1: dotProd(it.emb, uVec) });
  }
  stage1Scored.sort((a, b) => b.s1 - a.s1);
  const t1 = performance.now();

  const histItems = historyIdxs.map((id) => ITEM_BY_IDX.get(id)).filter(Boolean);
  const lastItem = histItems.length ? histItems[histItems.length - 1] : null;
  const meanHistPrice = histItems.length
    ? histItems.reduce((s, x) => s + x.price, 0) / histItems.length
    : null;

  const candidates = stage1Scored.slice(0, 60).map((entry, idx) => {
    const it = entry.it;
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
    const bayesCenter = Math.max(0, (it.bayes_rating_s1 - 4.0) / 1.0);
    const popCenter = it.rating_count_s1_log / 4.0;

    // Interpretive Stage-2 linear feature combination matching RERANKER_FEATURE_NAMES
    const drivers = [
      { feature_name: "stage1_score", shap_value: entry.s1 * 1.45, value: entry.s1 },
      { feature_name: "sim_last_click", shap_value: simLast * 0.55, value: simLast },
      { feature_name: "cat_l2_match_rate", shap_value: l2Rate * 0.42, value: l2Rate },
      { feature_name: "cat_l3_match_last", shap_value: l3Match * 0.36, value: l3Match },
      { feature_name: "brand_match_rate", shap_value: brandRate * 0.25, value: brandRate },
      {
        feature_name: "bayes_rating_s1",
        shap_value: (bayesCenter - 0.15) * 0.3,
        value: it.bayes_rating_s1,
      },
      {
        feature_name: "rating_count_s1_log",
        shap_value: (popCenter - 0.3) * 0.22,
        value: it.rating_count_s1_log,
      },
      {
        feature_name: "price_rel_diff",
        shap_value: -Math.abs(priceDiff) * 0.18,
        value: priceDiff,
      },
    ];
    const s2Score = drivers.reduce((acc, d) => acc + d.shap_value, 0);
    drivers.sort((a, b) => Math.abs(b.shap_value) - Math.abs(a.shap_value));

    return {
      item_idx: it.item_idx,
      title: it.title,
      brand: it.brand,
      category_l2: it.cat_l2,
      category_l3: it.cat_l3,
      price: it.price,
      is_cold_test: it.is_cold,
      is_long_tail: it.is_tail,
      stage1_rank: s1Rank,
      stage2_rank: s1Rank,
      rank_delta: 0,
      stage1_score: entry.s1,
      stage2_score: s2Score,
      top_contributions: drivers.slice(0, 3),
    };
  });

  candidates.sort((a, b) => b.stage2_score - a.stage2_score);
  candidates.forEach((c, idx) => {
    c.stage2_rank = idx + 1;
    c.rank_delta = c.stage1_rank - c.stage2_rank;
  });

  // Build trajectory points from real UMAP barycenters
  const trajectory = [];
  if (!historyIdxs.length) {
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
      step: 1,
      x: sx / Math.max(1e-9, wsum),
      y: sy / Math.max(1e-9, wsum),
      label: `Search: ${queryText.trim().slice(0, 28)}`,
    });
  } else {
    for (let s = 1; s <= historyIdxs.length; s += 1) {
      const prefix = historyIdxs.slice(0, s);
      const clicked = ITEM_BY_IDX.get(prefix[prefix.length - 1]);
      if (s === historyIdxs.length) {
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

  const t2 = performance.now();
  return {
    mode: "live",
    stage1_latency_ms: Math.max(0.2, t1 - t0),
    stage2_latency_ms: Math.max(0.2, t2 - t1),
    total_latency_ms: Math.max(0.4, t2 - t0),
    recommendations: candidates.slice(0, 12),
    xray_candidates: candidates.slice(0, 6),
    user_2d_trajectory: trajectory,
  };
}

function resolveCurrentResponse() {
  const q = STATE.queryText.trim();
  if (STATE.history.length === 0 && DEMO.presets && DEMO.presets[q]) {
    return { ...DEMO.presets[q], mode: "exact" };
  }
  return runLiveClientTwoStage(q, STATE.history);
}

function renderChips() {
  const bar = document.getElementById("chip-bar");
  bar.innerHTML = EXAMPLE_QUERIES.map((q) => {
    const active = STATE.queryText.trim() === q ? "active" : "";
    return `<button class="chip-btn ${active}" type="button" data-query="${escapeHtml(q)}">${escapeHtml(q)}</button>`;
  }).join("");

  bar.querySelectorAll(".chip-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const q = btn.getAttribute("data-query") || "";
      STATE.queryText = q;
      document.getElementById("query-input").value = q;
      renderAll();
    });
  });
}

function renderSessionStrip() {
  const strip = document.getElementById("session-strip");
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

function renderGallery(resp) {
  const grid = document.getElementById("gallery-grid");
  const sub = document.getElementById("gallery-sub");
  sub.textContent =
    resp.mode === "exact"
      ? "Exact 24,767-item FAISS + LightGBM results (Click any item to refine session)"
      : "Live interactive client re-ranking (Click another item to update trajectory)";

  grid.innerHTML = resp.recommendations
    .map((c) => {
      const badges = [];
      if (c.is_cold_test) badges.push('<span class="badge cold">Cold Start</span>');
      if (c.is_long_tail) badges.push('<span class="badge tail">Long Tail</span>');
      if (c.rank_delta > 0) badges.push(`<span class="badge delta-up">▲+${c.rank_delta}</span>`);
      else if (c.rank_delta < 0) badges.push(`<span class="badge delta-down">▼${c.rank_delta}</span>`);

      return `
        <button class="product-card" type="button" data-item-idx="${c.item_idx}">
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
            <div class="product-badges">${badges.join("")}</div>
          </div>
        </button>
      `;
    })
    .join("");

  grid.querySelectorAll(".product-card").forEach((card) => {
    card.addEventListener("click", () => {
      const itemIdx = Number(card.getAttribute("data-item-idx"));
      if (Number.isFinite(itemIdx) && !STATE.history.includes(itemIdx)) {
        STATE.history = [...STATE.history, itemIdx];
        renderAll();
      }
    });
  });
}

function renderXRay(resp) {
  const container = document.getElementById("xray-panel");
  const isExact = resp.mode === "exact";
  const bannerHtml = isExact
    ? '<div class="mode-banner"><b>Exact Server Snapshot:</b> Precomputed over all 24,767 items with exact LightGBM <code>pred_contrib=True</code> TreeSHAP drivers.</div>'
    : '<div class="mode-banner live"><b>Live Session Interactive Mode:</b> Real-time browser re-ranking across curated catalog vectors + feature contributions.</div>';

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
          <div class="xray-sub">Stage 1 Cosine Retrieval vs. Stage 2 LambdaMART Reranker</div>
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

function renderUmap(resp) {
  const chartEl = document.getElementById("umap-chart");
  if (!window.Plotly) return;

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
      traces.push({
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
  resp.recommendations.forEach((c) => {
    const it = ITEM_BY_IDX.get(c.item_idx);
    if (!it) return;
    rx.push(it.x);
    ry.push(it.y);
    rtext.push(`<b>S2 #${c.stage2_rank} (S1 #${c.stage1_rank})</b><br>${escapeHtml(c.title)}<br>${escapeHtml(c.brand)} · $${Number(c.price).toFixed(2)}`);
  });
  if (rx.length) {
    traces.push({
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
    traces.push({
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
    legend: {
      orientation: "h",
      yanchor: "top",
      y: -0.18,
      xanchor: "left",
      x: 0,
      font: { size: 11 },
    },
    xaxis: { showgrid: true, gridcolor: "#F0ECE4", zeroline: false, title: "UMAP-1" },
    yaxis: { showgrid: true, gridcolor: "#F0ECE4", zeroline: false, title: "UMAP-2" },
  };
  Plotly.react(chartEl, traces, layout, { responsive: true, displayModeBar: false });
}

function renderBenchmarkView() {
  if (BENCHMARK_RENDERED || !DEMO || !DEMO.benchmark) return;
  BENCHMARK_RENDERED = true;

  const tbody = document.getElementById("bench-tbody");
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

  const chartEl = document.getElementById("bench-chart");
  if (window.Plotly) {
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
    Plotly.newPlot(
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
        legend: {
          orientation: "h",
          yanchor: "top",
          y: -0.34,
          xanchor: "center",
          x: 0.5,
        },
      },
      { responsive: true, displayModeBar: false }
    );
  }
}

function renderAll() {
  if (!DEMO) return;
  const resp = resolveCurrentResponse();
  renderChips();
  renderSessionStrip();
  renderGallery(resp);
  renderXRay(resp);
  renderUmap(resp);
}

function fitPlotlyWidth(elId) {
  const el = document.getElementById(elId);
  if (!el || !window.Plotly || !el.data) return;
  const targetW = Math.floor(el.clientWidth || (el.parentElement ? el.parentElement.clientWidth - 28 : 0));
  if (targetW > 120) {
    Plotly.relayout(el, { width: targetW });
    Plotly.Plots.resize(el);
  }
}

function wireEvents() {
  document.getElementById("search-btn").addEventListener("click", () => {
    STATE.queryText = document.getElementById("query-input").value || "";
    renderAll();
  });

  document.getElementById("query-input").addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      STATE.queryText = e.target.value || "";
      renderAll();
    }
  });

  document.getElementById("clear-btn").addEventListener("click", () => {
    STATE.queryText = "";
    STATE.history = [];
    document.getElementById("query-input").value = "";
    renderAll();
  });

  document.querySelectorAll(".view-tab").forEach((tabBtn) => {
    tabBtn.addEventListener("click", () => {
      const target = tabBtn.getAttribute("data-view");
      STATE.activeTab = target;
      document.querySelectorAll(".view-tab").forEach((b) => {
        const active = b === tabBtn;
        b.classList.toggle("active", active);
        b.setAttribute("aria-selected", active ? "true" : "false");
      });
      document.getElementById("view-storefront").hidden = target !== "storefront";
      document.getElementById("view-benchmark").hidden = target !== "benchmark";
      if (target === "benchmark") {
        renderBenchmarkView();
        requestAnimationFrame(() => fitPlotlyWidth("bench-chart"));
      } else {
        requestAnimationFrame(() => fitPlotlyWidth("umap-chart"));
      }
    });
  });

  let resizeTimer = null;
  const scheduleFit = () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => {
      if (STATE.activeTab === "benchmark" && BENCHMARK_RENDERED) {
        fitPlotlyWidth("bench-chart");
      } else if (STATE.activeTab === "storefront") {
        fitPlotlyWidth("umap-chart");
      }
    }, 60);
  };
  window.addEventListener("resize", scheduleFit);
  if (typeof ResizeObserver !== "undefined") {
    const ro = new ResizeObserver(scheduleFit);
    const umapWrap = document.getElementById("umap-chart");
    const benchWrap = document.getElementById("bench-chart");
    if (umapWrap) ro.observe(umapWrap);
    if (benchWrap) ro.observe(benchWrap);
  }
}

async function init() {
  wireEvents();
  const res = await fetch("./data/demo_data.json");
  if (!res.ok) throw new Error(`Failed to fetch demo_data.json: ${res.status}`);
  DEMO = await res.json();
  ITEM_BY_IDX = new Map(DEMO.items.map((it) => [it.item_idx, it]));
  buildTokenIdf();

  const pill = document.getElementById("pill-catalog-count");
  if (pill && DEMO.meta && DEMO.meta.total_catalog_items) {
    pill.textContent = `${DEMO.meta.total_catalog_items.toLocaleString("en-US")} Catalog Items`;
  }
  renderAll();
}

init().catch((err) => {
  console.error(err);
  const grid = document.getElementById("gallery-grid");
  if (grid) {
    grid.innerHTML = `<div class="loading-box">Error loading demo data: ${escapeHtml(err.message)}</div>`;
  }
});
