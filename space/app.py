"""Editorial Two-Stage Multimodal Fashion RecSys Gradio Space (Gradio 6 + Plotly).

Features:
- Clickable product gallery decoded from ``catalog.parquet`` (``image_bytes``)
- PT-BR & EN cold-start vibe search with one-click example chips
- Optional reference image upload for visual similarity retrieval
- Interactive Plotly 2D UMAP catalog map with moving numbered user trajectory
- Pipeline X-Ray panel comparing Stage 1 (FAISS) vs Stage 2 (LightGBM + TreeSHAP)
"""

from __future__ import annotations

import html
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import gradio as gr
import numpy as np
import plotly.graph_objects as go
from PIL import Image

from src.contracts import RecommendationResponse, XRayCandidate
from src.serving.outfit import (
    OUTFIT_SLOTS,
    SLOT_DISPLAY_LABELS,
    OutfitResponse,
    build_outfit,
    classify_garment_slot,
)
from src.serving.pipeline import TwoStageEngine

APP_DIR = Path(__file__).resolve().parent
THEME_CSS_PATH = APP_DIR / "theme.css"

EXAMPLE_QUERIES: tuple[str, ...] = (
    "tênis minimalista branco casual",
    "jaqueta jeans oversized estilo streetwear",
    "tailored black leather boots",
    "vestido midi de linho bege boho",
    "minimalist black leather crossbody bag",
)

CATEGORY_PALETTE: dict[str, str] = {
    "Footwear": "#B85A3A",
    "Outerwear": "#234B6E",
    "Dresses": "#8E4B6E",
    "Tops": "#2E7D64",
    "Accessories": "#A37828",
    "Activewear": "#5C6470",
}
FALLBACK_PALETTE: tuple[str, ...] = (
    "#B85A3A",
    "#234B6E",
    "#8E4B6E",
    "#2E7D64",
    "#A37828",
    "#5C6470",
    "#6B4E3D",
)

FEATURE_LABELS: dict[str, str] = {
    "stage1_score": "Stage 1 Cosine",
    "sim_img_uvec": "Visual-User Sim",
    "sim_txt_uvec": "Text-User Sim",
    "sim_last_click": "Last-Click Sim",
    "sim_max_hist5": "Max Recent-5 Sim",
    "sim_mean_hist5": "Mean Recent-5 Sim",
    "sim_img_last_click": "Visual Last-Click",
    "cat_l2_match_rate": "L2 Category Affinity",
    "cat_l3_match_last": "L3 Subcat Match",
    "brand_match_rate": "Brand Affinity",
    "price_log": "Log Price",
    "price_rel_diff": "Price vs History",
    "rating_count_s1_log": "Train Popularity",
    "avg_rating_s1": "Train Avg Rating",
    "bayes_rating_s1": "Bayesian Rating",
    "als_score": "ALS Collab Score",
    "ease_score": "EASE^R Collab Score",
    "history_len": "Session Clicks",
}


def format_gallery_items(
    engine: TwoStageEngine,
    candidates: Sequence[XRayCandidate],
) -> tuple[list[tuple[Image.Image, str]], list[int]]:
    """Build Gradio Gallery tuples ``(PIL.Image, caption)`` and aligned ``item_idx`` list."""
    gallery_items: list[tuple[Image.Image, str]] = []
    item_idxs: list[int] = []
    for cand in candidates:
        pil_img = engine.get_item_pil_image(cand.item_idx)
        badges: list[str] = []
        if cand.is_cold_test:
            badges.append("COLD")
        if cand.is_long_tail:
            badges.append("TAIL")
        if cand.rank_delta > 0:
            badges.append(f"▲+{cand.rank_delta}")
        elif cand.rank_delta < 0:
            badges.append(f"▼{cand.rank_delta}")
        badge_suffix = f" [{' · '.join(badges)}]" if badges else ""
        caption = (
            f"#{cand.stage2_rank} {cand.title} · {cand.brand} · ${cand.price:.2f}{badge_suffix}"
        )
        gallery_items.append((pil_img, caption))
        item_idxs.append(cand.item_idx)
    return gallery_items, item_idxs


def build_umap_figure(
    engine: TwoStageEngine,
    response: RecommendationResponse,
    history_item_idxs: Sequence[int] = (),
    max_bg_points: int = 3000,
) -> go.Figure:
    """Render 2D UMAP catalog map with Top-K recommendations and moving user trajectory."""
    fig = go.Figure()
    umap_df = engine.umap_df
    cat_df = engine.catalog_df

    if len(umap_df) > max_bg_points > 0:
        rng = np.random.default_rng(42)
        sample_idx = np.sort(rng.choice(len(umap_df), size=int(max_bg_points), replace=False))
        plot_umap_df = umap_df.iloc[sample_idx]
    else:
        plot_umap_df = umap_df

    categories = list(dict.fromkeys(plot_umap_df["cluster_label"].astype(str).tolist()))
    for idx, cat_name in enumerate(categories):
        mask = plot_umap_df["cluster_label"].astype(str) == cat_name
        sub_u = plot_umap_df.loc[mask]
        sub_c = cat_df.iloc[sub_u["item_idx"].to_numpy(dtype=np.int64)]
        color = CATEGORY_PALETTE.get(cat_name, FALLBACK_PALETTE[idx % len(FALLBACK_PALETTE)])
        hover_texts = [
            f"<b>{html.escape(str(r.title))}</b><br>"
            f"{html.escape(str(r.brand))} · {html.escape(str(r.category_l3))} · ${r.price:.2f}"
            for r in sub_c.itertuples(index=False)
        ]
        fig.add_trace(
            go.Scatter(
                x=sub_u["x"].to_numpy(dtype=np.float32),
                y=sub_u["y"].to_numpy(dtype=np.float32),
                mode="markers",
                name=cat_name,
                text=hover_texts,
                hovertemplate="%{text}<extra>" + html.escape(cat_name) + "</extra>",
                marker=dict(size=6, color=color, opacity=0.48),
            )
        )

    # Clicked history items
    if len(history_item_idxs) > 0:
        hist_arr = np.asarray(history_item_idxs, dtype=np.int64)
        hist_xy = engine.umap_coords[hist_arr]
        hist_hover = [
            f"<b>Clicked #{step + 1}:</b> {html.escape(engine._titles[int(item_i)])}"
            for step, item_i in enumerate(hist_arr)
        ]
        fig.add_trace(
            go.Scatter(
                x=hist_xy[:, 0],
                y=hist_xy[:, 1],
                mode="markers",
                name="Clicked Items",
                text=hist_hover,
                hovertemplate="%{text}<extra>History</extra>",
                marker=dict(
                    size=11,
                    symbol="square",
                    color="#FAF8F5",
                    line=dict(color="#181615", width=2),
                ),
            )
        )

    # Highlighted Top-K recommendations
    if response.recommendations:
        rec_idxs = np.asarray([c.item_idx for c in response.recommendations], dtype=np.int64)
        rec_xy = engine.umap_coords[rec_idxs]
        rec_hover = [
            f"<b>S2 #{c.stage2_rank} (S1 #{c.stage1_rank})</b><br>"
            f"{html.escape(c.title)}<br>{html.escape(c.brand)} · ${c.price:.2f}"
            for c in response.recommendations
        ]
        fig.add_trace(
            go.Scatter(
                x=rec_xy[:, 0],
                y=rec_xy[:, 1],
                mode="markers",
                name="Top-K Recs",
                text=rec_hover,
                hovertemplate="%{text}<extra>Recommended</extra>",
                marker=dict(
                    size=10,
                    symbol="diamond",
                    color="#D94F30",
                    opacity=0.85,
                    line=dict(color="#181615", width=1.2),
                ),
            )
        )

    # User moving 2D trajectory
    if response.user_2d_trajectory:
        traj = response.user_2d_trajectory
        traj_x = [pt.x for pt in traj]
        traj_y = [pt.y for pt in traj]
        traj_nums = [str(pt.step) for pt in traj]
        traj_hover = [f"<b>Step {pt.step}</b>: {html.escape(pt.label)}" for pt in traj]
        fig.add_trace(
            go.Scatter(
                x=traj_x,
                y=traj_y,
                mode="lines+markers+text",
                name="User Trajectory",
                text=traj_nums,
                textposition="top right",
                textfont=dict(size=12, color="#181615", family="Inter, sans-serif"),
                customdata=traj_hover,
                hovertemplate="%{customdata}<extra>User Position</extra>",
                line=dict(color="#181615", width=3.0, dash="solid"),
                marker=dict(
                    size=17,
                    color="#F5B841",
                    line=dict(color="#181615", width=2.2),
                ),
            )
        )

    fig.update_layout(
        template="plotly_white",
        autosize=True,
        paper_bgcolor="#FAF8F5",
        plot_bgcolor="#FFFFFF",
        margin=dict(l=28, r=18, t=54, b=28),
        height=440,
        title=dict(
            text="Catalog Semantic Space (UMAP 2D) & Live User Trajectory",
            font=dict(size=15, family="Georgia, serif", color="#181615"),
            x=0.01,
            y=0.96,
        ),
        legend=dict(
            orientation="v",
            yanchor="top",
            y=0.98,
            xanchor="left",
            x=1.02,
            font=dict(size=11, color="#181615"),
            bgcolor="rgba(255, 255, 255, 0.88)",
            bordercolor="#E2DAD0",
            borderwidth=1,
        ),
        xaxis=dict(title="UMAP-1", showgrid=True, gridcolor="#F0EBE3", zeroline=False),
        yaxis=dict(title="UMAP-2", showgrid=True, gridcolor="#F0EBE3", zeroline=False),
        uirevision="umap-catalog",
    )
    return fig


def render_session_strip_html(
    engine: TwoStageEngine,
    history_item_idxs: Sequence[int],
    query_text: str | None,
    has_image: bool,
) -> str:
    """Render HTML summary strip for the active session clicks and query signals."""
    parts: list[str] = ['<div class="session-strip">']
    parts.append('<div class="session-strip-title">Active Session Signals</div>')
    parts.append('<div class="session-clicks">')

    if query_text and query_text.strip():
        parts.append(
            f'<span class="click-tag"><strong>Query:</strong> '
            f"{html.escape(query_text.strip())}</span>"
        )
    if has_image:
        parts.append('<span class="click-tag"><strong>Visual Ref:</strong> Uploaded Image</span>')

    if history_item_idxs:
        for step_idx, item_idx in enumerate(history_item_idxs, start=1):
            title = html.escape(engine._titles[int(item_idx)])
            price = engine._prices[int(item_idx)]
            parts.append(f'<span class="click-tag">#{step_idx} {title} (${price:.0f})</span>')
    elif not (query_text and query_text.strip()) and not has_image:
        parts.append(
            '<span class="click-tag">Cold-Start Showcase — Click any product tile '
            "or enter a PT-BR/EN vibe query</span>"
        )

    parts.append("</div></div>")
    return "".join(parts)


def render_xray_html(response: RecommendationResponse, has_reranker: bool) -> str:
    """Render the Pipeline X-Ray panel with latency breakdown, rank deltas, and TreeSHAP drivers."""
    mode_cls = "xray-mode-active" if has_reranker else "xray-mode-fallback"
    mode_label = (
        "Stage 2 Active: LightGBM LambdaMART + TreeSHAP"
        if has_reranker
        else "Stage 1 Fallback: FAISS Cosine (Reranker Not Loaded)"
    )

    cards_html: list[str] = []
    for cand in response.xray_candidates[:12]:
        if cand.rank_delta > 0:
            delta_html = f'<span class="delta-pos">▲ +{cand.rank_delta}</span>'
        elif cand.rank_delta < 0:
            delta_html = f'<span class="delta-neg">▼ {cand.rank_delta}</span>'
        else:
            delta_html = '<span class="delta-zero">• 0</span>'

        badges: list[str] = []
        if cand.is_cold_test:
            badges.append('<span class="badge-cold">COLD START</span>')
        if cand.is_long_tail:
            badges.append('<span class="badge-tail">LONG TAIL</span>')
        badge_row = f'<div class="badge-row">{"".join(badges)}</div>' if badges else ""

        if cand.top_contributions:
            shap_chips: list[str] = []
            for contrib in cand.top_contributions:
                label = FEATURE_LABELS.get(contrib.feature_name, contrib.feature_name)
                sign = "+" if contrib.shap_value >= 0 else ""
                cls = "shap-pos" if contrib.shap_value >= 0 else "shap-neg"
                val_str = f"={contrib.value:.2f}" if contrib.value is not None else "=NaN"
                shap_chips.append(
                    f'<span class="shap-chip {cls}">'
                    f"{html.escape(label)}{val_str} ({sign}{contrib.shap_value:.3f})</span>"
                )
            shap_row = f'<div class="shap-row">{"".join(shap_chips)}</div>'
        else:
            shap_row = (
                f'<div class="shap-row"><span class="shap-chip">'
                f"Stage 1 Cosine = {cand.stage1_score:.3f}</span></div>"
            )

        cards_html.append(
            f"""
            <div class="xray-card">
              <div class="xray-card-head">
                <div>
                  <div class="xray-title">#{cand.stage2_rank} {html.escape(cand.title)}</div>
                  <div class="xray-meta">
                    {html.escape(cand.brand)} · {html.escape(cand.category_l2)}
                    / {html.escape(cand.category_l3)} · ${cand.price:.2f}
                  </div>
                </div>
                <div class="xray-ranks">
                  <span>S1 #{cand.stage1_rank} → S2 #{cand.stage2_rank}</span>
                  {delta_html}
                </div>
              </div>
              {badge_row}
              {shap_row}
            </div>
            """
        )

    return f"""
    <div class="xray-panel">
      <div class="xray-section-header">
        <div class="xray-section-title">Pipeline X-Ray (Stage 1 vs Stage 2)</div>
        <div class="xray-mode-badge {mode_cls}">{mode_label}</div>
      </div>
      <div class="latency-bar">
        <div class="latency-card">
          <div class="lbl">Stage 1 FAISS</div>
          <div class="val">{response.stage1_latency_ms:.2f} ms</div>
        </div>
        <div class="latency-card">
          <div class="lbl">Features (18)</div>
          <div class="val">{response.feature_latency_ms:.2f} ms</div>
        </div>
        <div class="latency-card">
          <div class="lbl">Stage 2 LGBM</div>
          <div class="val">{response.stage2_latency_ms:.2f} ms</div>
        </div>
        <div class="latency-card">
          <div class="lbl">Total E2E</div>
          <div class="val">{response.total_latency_ms:.2f} ms</div>
        </div>
      </div>
      <div class="xray-list">
        {"".join(cards_html)}
      </div>
    </div>
    """


def run_recommendation_step(
    engine: TwoStageEngine,
    history_item_idxs: Sequence[int],
    query_text: str | None,
    reference_image: Image.Image | np.ndarray | None,
    top_k: int = 12,
) -> tuple[
    list[tuple[Image.Image, str]],
    list[int],
    list[int],
    go.Figure,
    str,
    str,
]:
    """Execute one recommendation step and return all updated UI component values."""
    clean_history = [int(i) for i in history_item_idxs]
    response = engine.recommend(
        history_item_idxs=clean_history,
        query_text=query_text,
        reference_image=reference_image,
        top_k=top_k,
        xray_top_k=max(20, top_k),
    )
    gallery_items, gallery_item_idxs = format_gallery_items(engine, response.recommendations)
    umap_fig = build_umap_figure(engine, response, clean_history)
    xray_html = render_xray_html(response, has_reranker=engine.has_reranker)
    session_html = render_session_strip_html(
        engine,
        history_item_idxs=clean_history,
        query_text=query_text,
        has_image=reference_image is not None,
    )
    return gallery_items, gallery_item_idxs, clean_history, umap_fig, xray_html, session_html


OUTFIT_EXAMPLE_QUERIES: tuple[str, ...] = (
    "tênis minimalista branco casual",
    "boho summer dress",
    "casual streetwear black jacket",
    "tailored classic neutral look",
)


def build_outfit_seed_choices(
    engine: TwoStageEngine,
    max_choices: int = 120,
) -> list[tuple[str, int]]:
    """Build balanced wearable dropdown choices ``(label, item_idx)`` across garment slots."""
    cat_df = engine.catalog_df
    slot_buckets: dict[str, list[tuple[int, int]]] = {s: [] for s in OUTFIT_SLOTS}
    for row in cat_df.itertuples(index=False):
        slot = classify_garment_slot(row)
        if slot in slot_buckets:
            pop = int(row.rating_count_s1) if hasattr(row, "rating_count_s1") else 0
            slot_buckets[slot].append((pop, int(row.item_idx)))

    for s in OUTFIT_SLOTS:
        slot_buckets[s].sort(key=lambda x: (-x[0], x[1]))

    selected_idxs: list[int] = []
    cursors = {s: 0 for s in OUTFIT_SLOTS}
    while len(selected_idxs) < max_choices:
        progressed = False
        for s in OUTFIT_SLOTS:
            pos = cursors[s]
            bucket = slot_buckets[s]
            if pos < len(bucket):
                selected_idxs.append(bucket[pos][1])
                cursors[s] = pos + 1
                progressed = True
                if len(selected_idxs) >= max_choices:
                    break
        if not progressed:
            break

    choices: list[tuple[str, int]] = []
    for item_i in selected_idxs:
        row = cat_df.iloc[item_i]
        slot = classify_garment_slot(row)
        slot_lbl = SLOT_DISPLAY_LABELS.get(slot, slot.title())
        title = str(row["title"])[:52]
        price = float(row["price"])
        choices.append((f"[{slot_lbl}] {title} · ${price:.0f} (#{item_i})", item_i))
    return choices


def render_outfit_anchor_html(response: OutfitResponse) -> str:
    """Render HTML summary banner for the outfit anchor piece(s), audience, and rules."""
    anchor_tags: list[str] = []
    for anch in response.anchor_items:
        slot_lbl = SLOT_DISPLAY_LABELS.get(anch.slot, anch.slot.title())
        anchor_tags.append(
            f'<span class="click-tag"><strong>{html.escape(slot_lbl)}:</strong> '
            f"{html.escape(anch.title[:64])} (${anch.price:.0f})</span>"
        )

    aud_label = response.effective_audience.title()
    rule_pills = [f'<span class="outfit-pill">Audience: {html.escape(aud_label)}</span>']
    if response.query_text:
        rule_pills.append(
            f'<span class="outfit-pill">Vibe: {html.escape(response.query_text)}</span>'
        )
    if response.excluded_slots:
        excl_names = ", ".join(SLOT_DISPLAY_LABELS.get(s, s) for s in response.excluded_slots)
        rule_pills.append(
            f'<span class="outfit-pill outfit-pill-muted">'
            f"Mutually exclusive skipped: {html.escape(excl_names)}</span>"
        )

    return f"""
    <div class="session-strip outfit-anchor-strip">
      <div class="outfit-anchor-top">
        <div class="session-strip-title">Montar Look · Anchor &amp; Styling Rules</div>
        <div class="outfit-pill-row">{"".join(rule_pills)}</div>
      </div>
      <div class="session-clicks">{"".join(anchor_tags)}</div>
    </div>
    """


def render_outfit_breakdown_html(response: OutfitResponse) -> str:
    """Render the slot-by-slot compatible wardrobe breakdown with compatibility drivers."""
    anchors_by_slot: dict[str, list[Any]] = {}
    for anch in response.anchor_items:
        anchors_by_slot.setdefault(anch.slot, []).append(anch)

    display_groups: list[tuple[str, str]] = [
        ("top", "Top"),
        ("bottom_or_dress", "Bottom / Dress"),
        ("outerwear", "Outerwear"),
        ("footwear", "Footwear"),
        ("bag", "Bag"),
        ("accessory", "Accessory"),
    ]

    cards: list[str] = []
    for group_key, group_title in display_groups:
        if group_key == "bottom_or_dress":
            has_one_piece = (
                "one_piece" in anchors_by_slot
                or "one_piece" in response.slots
                and ("bottom" not in response.slots and "bottom" not in anchors_by_slot)
            )
            # Check complete_look choice first
            look_slots = {c.slot for c in response.complete_look}
            if "one_piece" in look_slots:
                active_slot = "one_piece"
            elif "bottom" in look_slots or "bottom" in response.slots:
                active_slot = "bottom"
            elif has_one_piece:
                active_slot = "one_piece"
            else:
                active_slot = "bottom"
            slot_heading = SLOT_DISPLAY_LABELS.get(active_slot, group_title)
        else:
            active_slot = group_key
            slot_heading = group_title

        anch_list = anchors_by_slot.get(active_slot, [])
        cand_list = response.slots.get(active_slot, [])

        if anch_list:
            rows_html = []
            for a in anch_list:
                rows_html.append(
                    f"""
                    <div class="outfit-item-row outfit-item-anchor">
                      <div class="outfit-item-main">
                        <span class="outfit-item-title">{html.escape(a.title)}</span>
                        <span class="outfit-item-meta">
                          {html.escape(a.brand)} · {html.escape(a.category_l3)} · ${a.price:.2f}
                        </span>
                      </div>
                      <span class="badge-cold">ANCHOR</span>
                    </div>
                    """
                )
            cards.append(
                f"""
                <div class="xray-card outfit-slot-card">
                  <div class="outfit-slot-head">{html.escape(slot_heading)}</div>
                  {"".join(rows_html)}
                </div>
                """
            )
        elif active_slot in response.excluded_slots and not cand_list:
            cards.append(
                f"""
                <div class="xray-card outfit-slot-card outfit-slot-muted">
                  <div class="outfit-slot-head">{html.escape(slot_heading)}</div>
                  <div class="outfit-item-meta">
                    Skipped to preserve Dress / One-Piece vs Top + Bottom exclusivity.
                  </div>
                </div>
                """
            )
        elif cand_list:
            rows_html = []
            for rank_i, cand in enumerate(cand_list[:3], start=1):
                driver_chips = "".join(
                    f'<span class="shap-chip shap-pos">{html.escape(d)}</span>'
                    for d in cand.drivers[:3]
                )
                rows_html.append(
                    f"""
                    <div class="outfit-item-row">
                      <div class="outfit-item-top">
                        <div class="outfit-item-main">
                          <div class="outfit-item-title">#{rank_i} {html.escape(cand.title)}</div>
                          <div class="outfit-item-meta">
                            {html.escape(cand.brand)} · {html.escape(cand.category_l3)}
                            · ${cand.price:.2f} · {html.escape(cand.audience.title())}
                          </div>
                        </div>
                        <span class="delta-pos">Compat {cand.score:.2f}</span>
                      </div>
                      <div class="shap-row">{driver_chips}</div>
                    </div>
                    """
                )
            cards.append(
                f"""
                <div class="xray-card outfit-slot-card">
                  <div class="outfit-slot-head">{html.escape(slot_heading)}</div>
                  {"".join(rows_html)}
                </div>
                """
            )

    return f"""
    <div class="xray-panel outfit-breakdown-panel">
      <div class="xray-section-header">
        <div class="xray-section-title">Slot-by-Slot Compatible Pieces</div>
        <div class="xray-mode-badge xray-mode-active">{len(response.complete_look)}-Piece Look</div>
      </div>
      <div class="xray-list outfit-slot-list">
        {"".join(cards)}
      </div>
    </div>
    """


def run_outfit_step(
    engine: TwoStageEngine,
    seed_item_idxs: Sequence[int] = (),
    query_text: str | None = None,
    top_per_slot: int = 4,
) -> tuple[list[tuple[Image.Image, str]], str, str]:
    """Build a complementary outfit and return gallery tuples, anchor HTML, and breakdown HTML."""
    response = build_outfit(
        catalog_df=engine.catalog_df,
        item_img_emb=engine.item_img_emb,
        item_fused_emb=engine.item_fused_emb,
        seed_item_idxs=seed_item_idxs,
        query_text=query_text,
        top_per_slot=top_per_slot,
        item_txt_emb=engine.item_txt_emb,
        bayes_prior_m=float(engine.feature_extractor.bayes_prior_m),
    )
    gallery_items: list[tuple[Image.Image, str]] = []
    for cand in response.complete_look:
        pil_img = engine.get_item_pil_image(cand.item_idx)
        slot_lbl = SLOT_DISPLAY_LABELS.get(cand.slot, cand.slot.title())
        prefix = "ANCHOR · " if cand.is_anchor else ""
        caption = f"[{prefix}{slot_lbl}] {cand.title} · {cand.brand} · ${cand.price:.2f}"
        gallery_items.append((pil_img, caption))

    anchor_html = render_outfit_anchor_html(response)
    breakdown_html = render_outfit_breakdown_html(response)
    return gallery_items, anchor_html, breakdown_html


def _load_theme_css() -> str:
    if THEME_CSS_PATH.exists():
        return THEME_CSS_PATH.read_text(encoding="utf-8")
    return ""


def create_demo(
    config_path: str | Path = "configs/tiny.yaml",
    run_name: str = "tiny_stub",
    engine: TwoStageEngine | None = None,
    hf_repo_id: str | None = None,
    top_k: int = 12,
) -> gr.Blocks:
    """Build and wire the Gradio 6 Blocks application without launching a server."""
    active_engine = engine or TwoStageEngine.from_config(
        config_path=config_path,
        run_name=run_name,
        hf_repo_id=hf_repo_id,
    )
    css_text = _load_theme_css()

    (
        init_gallery,
        init_gallery_idxs,
        init_history,
        init_umap,
        init_xray,
        init_session_html,
    ) = run_recommendation_step(
        engine=active_engine,
        history_item_idxs=[],
        query_text="",
        reference_image=None,
        top_k=top_k,
    )

    def on_search(
        query: str,
        ref_img: Image.Image | np.ndarray | None,
        history: list[int],
    ) -> tuple[Any, list[int], list[int], go.Figure, str, str]:
        return run_recommendation_step(
            engine=active_engine,
            history_item_idxs=history or [],
            query_text=query,
            reference_image=ref_img,
            top_k=top_k,
        )

    def on_gallery_select(
        evt: gr.SelectData,
        gallery_idxs: list[int],
        history: list[int],
        query: str,
        ref_img: Image.Image | np.ndarray | None,
    ) -> tuple[Any, list[int], list[int], go.Figure, str, str]:
        sel_idx = int(evt.index[0] if isinstance(evt.index, (list, tuple)) else evt.index)
        new_history = list(history or [])
        if 0 <= sel_idx < len(gallery_idxs):
            clicked_item = int(gallery_idxs[sel_idx])
            if not new_history or new_history[-1] != clicked_item:
                new_history.append(clicked_item)
        return run_recommendation_step(
            engine=active_engine,
            history_item_idxs=new_history,
            query_text=query,
            reference_image=ref_img,
            top_k=top_k,
        )

    def on_clear_session() -> tuple[str, None, Any, list[int], list[int], go.Figure, str, str]:
        gal, g_idxs, hist, fig, xray, sess = run_recommendation_step(
            engine=active_engine,
            history_item_idxs=[],
            query_text="",
            reference_image=None,
            top_k=top_k,
        )
        return "", None, gal, g_idxs, hist, fig, xray, sess

    def _make_chip_handler(chip_query: str) -> Any:
        def _handler(
            history: list[int],
            ref_img: Image.Image | np.ndarray | None,
        ) -> tuple[str, Any, list[int], list[int], go.Figure, str, str]:
            gal, g_idxs, hist, fig, xray, sess = run_recommendation_step(
                engine=active_engine,
                history_item_idxs=history or [],
                query_text=chip_query,
                reference_image=ref_img,
                top_k=top_k,
            )
            return chip_query, gal, g_idxs, hist, fig, xray, sess

        return _handler

    seed_choices = build_outfit_seed_choices(active_engine)
    default_seed = seed_choices[0][1] if seed_choices else None
    init_outfit_gal, init_outfit_anchor, init_outfit_breakdown = run_outfit_step(
        engine=active_engine,
        seed_item_idxs=[default_seed] if default_seed is not None else (),
        query_text="",
    )

    def on_build_outfit(
        seed_idx: int | None,
        outfit_query: str,
    ) -> tuple[list[tuple[Image.Image, str]], str, str]:
        q_clean = (outfit_query or "").strip()
        if q_clean and seed_idx is None:
            seeds: Sequence[int] = ()
        elif seed_idx is not None:
            seeds = [int(seed_idx)]
        else:
            seeds = ()
        return run_outfit_step(
            engine=active_engine,
            seed_item_idxs=seeds,
            query_text=q_clean or None,
        )

    def on_style_top1(
        gallery_idxs: list[int],
        outfit_query: str,
    ) -> tuple[int | None, list[tuple[Image.Image, str]], str, str]:
        if gallery_idxs:
            top_idx = int(gallery_idxs[0])
            gal, anch, brk = run_outfit_step(
                engine=active_engine,
                seed_item_idxs=[top_idx],
                query_text=(outfit_query or "").strip() or None,
            )
            return top_idx, gal, anch, brk
        gal, anch, brk = run_outfit_step(
            engine=active_engine,
            seed_item_idxs=(),
            query_text=(outfit_query or "").strip() or None,
        )
        return None, gal, anch, brk

    def on_style_last_click(
        history: list[int],
        gallery_idxs: list[int],
        outfit_query: str,
    ) -> tuple[int | None, list[tuple[Image.Image, str]], str, str]:
        target_idx: int | None = None
        if history:
            target_idx = int(history[-1])
        elif gallery_idxs:
            target_idx = int(gallery_idxs[0])
        gal, anch, brk = run_outfit_step(
            engine=active_engine,
            seed_item_idxs=[target_idx] if target_idx is not None else (),
            query_text=(outfit_query or "").strip() or None,
        )
        return target_idx, gal, anch, brk

    def _make_outfit_chip_handler(chip_q: str) -> Any:
        def _handler() -> tuple[None, str, list[tuple[Image.Image, str]], str, str]:
            gal, anch, brk = run_outfit_step(
                engine=active_engine,
                seed_item_idxs=(),
                query_text=chip_q,
            )
            return None, chip_q, gal, anch, brk

        return _handler

    with gr.Blocks(title="Atelier Multimodal RecSys · Two-Stage Fashion Search") as demo:
        if css_text:
            gr.HTML(f"<style>{css_text}</style>")

        gr.HTML(
            """
            <div class="editorial-hero">
              <div class="eyebrow">Two-Stage Multimodal Fashion Discovery</div>
              <h1>SigLIP 2 LoRA + FAISS Retrieval &amp; LightGBM LambdaMART Reranker</h1>
              <p>
                Search by PT-BR or EN vibe, upload a reference look, click items in the editorial
                gallery to watch your semantic preference vector travel across the 2D UMAP catalog,
                or build a complete complementary outfit in Montar Look.
              </p>
              <div class="editorial-pill-row">
                <span class="editorial-pill">Stage 1: SigLIP 2 + FAISS IndexFlatIP</span>
                <span class="editorial-pill">Stage 2: LightGBM LambdaMART (18 Features)</span>
                <span class="editorial-pill">Explainability: Exact TreeSHAP</span>
                <span class="editorial-pill">Complementary Montar Look Engine</span>
              </div>
            </div>
            """
        )

        history_state = gr.State(value=init_history)
        gallery_idxs_state = gr.State(value=init_gallery_idxs)

        main_outputs: list[Any] = []
        with gr.Tabs():
            with gr.Tab("Storefront Search & X-Ray"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=7):
                        query_box = gr.Textbox(
                            label="PT-BR / EN Vibe Search",
                            placeholder=(
                                'Ex: "tênis minimalista branco casual" '
                                'ou "tailored black leather boots"'
                            ),
                            value="",
                            lines=1,
                        )
                    with gr.Column(scale=3):
                        gr.HTML('<div class="field-heading">Reference Look (Optional)</div>')
                        ref_image = gr.Image(
                            label="Reference Look (Optional)",
                            show_label=False,
                            type="pil",
                            sources=["upload", "clipboard"],
                            height=135,
                            elem_classes=["ref-upload"],
                        )
                    with gr.Column(scale=2):
                        search_btn = gr.Button(
                            "Discover",
                            variant="primary",
                            elem_classes=["search-primary"],
                        )
                        clear_btn = gr.Button("Reset Session", variant="secondary")

                with gr.Row(elem_classes=["chip-row"]):
                    chip_buttons = [
                        gr.Button(q, size="sm", elem_classes=["chip-btn"]) for q in EXAMPLE_QUERIES
                    ]

                session_strip = gr.HTML(value=init_session_html)

                with gr.Row(equal_height=False):
                    with gr.Column(scale=7):
                        gr.HTML(
                            '<div class="gallery-heading">Recommended Collection '
                            "<span>Click any item to refine session</span></div>"
                        )
                        gallery = gr.Gallery(
                            label="Recommended Collection (Click any item to refine session)",
                            show_label=False,
                            value=init_gallery,
                            columns=3,
                            rows=4,
                            height=600,
                            allow_preview=False,
                            object_fit="contain",
                            elem_classes=["rec-gallery"],
                        )
                    with gr.Column(scale=5):
                        xray_panel = gr.HTML(value=init_xray)

                with gr.Row():
                    umap_plot = gr.Plot(value=init_umap, show_label=False)

                main_outputs = [
                    gallery,
                    gallery_idxs_state,
                    history_state,
                    umap_plot,
                    xray_panel,
                    session_strip,
                ]

                search_btn.click(
                    fn=on_search,
                    inputs=[query_box, ref_image, history_state],
                    outputs=main_outputs,
                )
                query_box.submit(
                    fn=on_search,
                    inputs=[query_box, ref_image, history_state],
                    outputs=main_outputs,
                )
                ref_image.change(
                    fn=on_search,
                    inputs=[query_box, ref_image, history_state],
                    outputs=main_outputs,
                )
                gallery.select(
                    fn=on_gallery_select,
                    inputs=[gallery_idxs_state, history_state, query_box, ref_image],
                    outputs=main_outputs,
                )
                clear_btn.click(
                    fn=on_clear_session,
                    inputs=[],
                    outputs=[query_box, ref_image, *main_outputs],
                )
                for chip_btn, chip_q in zip(chip_buttons, EXAMPLE_QUERIES):
                    chip_btn.click(
                        fn=_make_chip_handler(chip_q),
                        inputs=[history_state, ref_image],
                        outputs=[query_box, *main_outputs],
                    )

            with gr.Tab("Montar Look (Outfit Builder)"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=5):
                        seed_dropdown = gr.Dropdown(
                            label="Seed Garment (Optional if Vibe Query entered)",
                            choices=seed_choices,
                            value=default_seed,
                            allow_custom_value=False,
                        )
                    with gr.Column(scale=4):
                        outfit_query_box = gr.Textbox(
                            label="Outfit Vibe / Query-Only Prompt (PT-BR or EN)",
                            placeholder=(
                                'Ex: "tênis minimalista branco casual" ou "boho summer dress"'
                            ),
                            value="",
                            lines=1,
                        )
                    with gr.Column(scale=3):
                        build_look_btn = gr.Button(
                            "Montar Look",
                            variant="primary",
                            elem_classes=["search-primary"],
                        )
                        with gr.Row():
                            style_top1_btn = gr.Button(
                                "Style Current #1 Result", size="sm", variant="secondary"
                            )
                            style_last_click_btn = gr.Button(
                                "Style Last Clicked Item", size="sm", variant="secondary"
                            )

                with gr.Row(elem_classes=["chip-row"]):
                    outfit_chip_buttons = [
                        gr.Button(q, size="sm", elem_classes=["chip-btn"])
                        for q in OUTFIT_EXAMPLE_QUERIES
                    ]

                outfit_anchor_html = gr.HTML(value=init_outfit_anchor)

                with gr.Row(equal_height=False):
                    with gr.Column(scale=6):
                        gr.HTML(
                            '<div class="gallery-heading">Complete Look '
                            "<span>Complementary wardrobe slots "
                            "(Dress vs Top+Bottom exclusive)</span></div>"
                        )
                        outfit_gallery = gr.Gallery(
                            label="Complete Look",
                            show_label=False,
                            value=init_outfit_gal,
                            columns=3,
                            rows=2,
                            height=480,
                            allow_preview=False,
                            object_fit="contain",
                            elem_classes=["rec-gallery", "outfit-gallery"],
                        )
                    with gr.Column(scale=6):
                        outfit_breakdown_html = gr.HTML(value=init_outfit_breakdown)

                outfit_outputs = [outfit_gallery, outfit_anchor_html, outfit_breakdown_html]

                build_look_btn.click(
                    fn=on_build_outfit,
                    inputs=[seed_dropdown, outfit_query_box],
                    outputs=outfit_outputs,
                )
                outfit_query_box.submit(
                    fn=on_build_outfit,
                    inputs=[seed_dropdown, outfit_query_box],
                    outputs=outfit_outputs,
                )
                style_top1_btn.click(
                    fn=on_style_top1,
                    inputs=[gallery_idxs_state, outfit_query_box],
                    outputs=[seed_dropdown, *outfit_outputs],
                )
                style_last_click_btn.click(
                    fn=on_style_last_click,
                    inputs=[history_state, gallery_idxs_state, outfit_query_box],
                    outputs=[seed_dropdown, *outfit_outputs],
                )
                for ochip_btn, ochip_q in zip(outfit_chip_buttons, OUTFIT_EXAMPLE_QUERIES):
                    ochip_btn.click(
                        fn=_make_outfit_chip_handler(ochip_q),
                        inputs=[],
                        outputs=[seed_dropdown, outfit_query_box, *outfit_outputs],
                    )

    # Expose structured callbacks for headless unit tests
    demo._recsys_engine = active_engine  # type: ignore[attr-defined]
    demo._recsys_callbacks = {  # type: ignore[attr-defined]
        "on_search": on_search,
        "on_gallery_select": on_gallery_select,
        "on_clear_session": on_clear_session,
    }
    demo._outfit_callbacks = {  # type: ignore[attr-defined]
        "on_build_outfit": on_build_outfit,
        "on_style_top1": on_style_top1,
        "on_style_last_click": on_style_last_click,
    }
    return demo


def main() -> None:
    has_env_override = any(
        os.environ.get(k) for k in ("RECSYS_CONFIG", "RECSYS_RUN_NAME", "RECSYS_HF_REPO_ID")
    )
    if has_env_override or Path("artifacts/tiny/catalog.parquet").exists():
        config_path = os.environ.get("RECSYS_CONFIG", "configs/tiny.yaml")
        run_name = os.environ.get("RECSYS_RUN_NAME", "tiny_stub")
        hf_repo_id = os.environ.get("RECSYS_HF_REPO_ID") or None
    else:
        config_path = "configs/full.yaml"
        run_name = "siglip2_ft_multimodal_hn_ptbr"
        hf_repo_id = "pedrohbenetton/siglip2-fashion-recsys-multilingual"
    demo = create_demo(config_path=config_path, run_name=run_name, hf_repo_id=hf_repo_id)
    css_text = _load_theme_css()
    light_theme = gr.themes.Soft(primary_hue="stone", neutral_hue="stone")
    demo.launch(css=css_text or None, theme=light_theme)


if __name__ == "__main__":
    main()
