"""Stage 1 contrastive pair construction and 2-level hard negative mining.

Strictly consumes ``train_s1`` interactions and ``ptbr_queries[split == "train"]``
to prevent any temporal or evaluation leakage into Stage 1 representation learning.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import faiss
import numpy as np
import pandas as pd

from src.contracts import (
    ProjectConfig,
    l2_normalize,
    load_config,
    validate_catalog_df,
    validate_interactions_df,
    validate_ptbr_queries_df,
)

PAIR_OUTPUT_COLUMNS: tuple[str, ...] = (
    "pair_id",
    "pair_type",
    "user_idx",
    "anchor_item_idx",
    "anchor_text",
    "pos_item_idx",
    "hard_neg_cat_idxs",
    "hard_neg_zs_idxs",
    "hard_neg_idxs",
)


@dataclass(frozen=True)
class HardNegativeConfig:
    """Parameters controlling Stage 1 positive pair generation and hard negative mining."""

    pair_mode: Literal["item_transition", "user_prefix"] = "item_transition"
    num_hard_negatives_category: int = 2
    num_hard_negatives_zeroshot: int = 2
    include_ptbr_queries: bool = True
    seed: int = 42


def _build_user_s1_histories(
    interactions_df: pd.DataFrame,
) -> dict[int, list[int]]:
    """Extract chronologically ordered ``train_s1`` item sequences per user."""
    s1 = interactions_df.loc[interactions_df["split"] == "train_s1"]
    if len(s1) == 0:
        raise ValueError("No interactions found in split 'train_s1'")
    s1_sorted = s1.sort_values(["user_idx", "timestamp", "item_idx"], kind="mergesort")
    histories: dict[int, list[int]] = {}
    for user_idx, group in s1_sorted.groupby("user_idx", sort=True):
        histories[int(user_idx)] = [int(x) for x in group["item_idx"].tolist()]
    return histories


def _build_category_pools(
    catalog_df: pd.DataFrame,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Pre-index catalog item indices by ``category_l3`` and ``category_l2``."""
    l3_pools: dict[str, np.ndarray] = {}
    for key, group in catalog_df.groupby(catalog_df["category_l3"].astype(str), sort=False):
        l3_pools[str(key)] = group["item_idx"].to_numpy(dtype=np.int64)

    l2_pools: dict[str, np.ndarray] = {}
    for key, group in catalog_df.groupby(catalog_df["category_l2"].astype(str), sort=False):
        l2_pools[str(key)] = group["item_idx"].to_numpy(dtype=np.int64)

    return l3_pools, l2_pools


def _sample_category_hard_negatives(
    pos_item_idx: int,
    forbidden: set[int],
    num_neg: int,
    cat_l3_arr: np.ndarray,
    cat_l2_arr: np.ndarray,
    l3_pools: dict[str, np.ndarray],
    l2_pools: dict[str, np.ndarray],
    all_item_idxs: np.ndarray,
    rng: np.random.Generator,
) -> list[int]:
    """Sample up to ``num_neg`` non-interacted negatives from same L3 then L2 category."""
    if num_neg <= 0:
        return []

    chosen: list[int] = []
    chosen_set: set[int] = set()

    def _pick_from_pool(pool: np.ndarray) -> None:
        if len(chosen) >= num_neg or len(pool) == 0:
            return
        candidates = [
            int(idx) for idx in pool if int(idx) not in forbidden and int(idx) not in chosen_set
        ]
        if not candidates:
            return
        need = min(num_neg - len(chosen), len(candidates))
        sampled = rng.choice(np.asarray(candidates, dtype=np.int64), size=need, replace=False)
        for item in sampled.tolist():
            chosen.append(int(item))
            chosen_set.add(int(item))

    l3_key = str(cat_l3_arr[pos_item_idx])
    l2_key = str(cat_l2_arr[pos_item_idx])
    _pick_from_pool(l3_pools.get(l3_key, np.empty(0, dtype=np.int64)))
    _pick_from_pool(l2_pools.get(l2_key, np.empty(0, dtype=np.int64)))
    if len(chosen) < num_neg:
        _pick_from_pool(all_item_idxs)
    return chosen


def _mine_zeroshot_hard_negatives(
    query_vec: np.ndarray,
    faiss_index: faiss.Index,
    forbidden: set[int],
    already_chosen: set[int],
    num_neg: int,
    search_k: int,
) -> list[int]:
    """Retrieve top zero-shot FAISS false positives excluding user's ``train_s1`` history."""
    if num_neg <= 0:
        return []

    q = l2_normalize(query_vec).reshape(1, -1)
    k = min(search_k, faiss_index.ntotal)
    if k <= 0:
        return []

    _, idxs = faiss_index.search(q, k)
    chosen: list[int] = []
    for raw_idx in idxs[0]:
        cand = int(raw_idx)
        if cand < 0 or cand in forbidden or cand in already_chosen:
            continue
        chosen.append(cand)
        already_chosen.add(cand)
        if len(chosen) >= num_neg:
            break
    return chosen


def build_stage1_training_pairs(
    catalog_df: pd.DataFrame,
    interactions_df: pd.DataFrame,
    ptbr_queries_df: pd.DataFrame | None = None,
    zeroshot_item_emb: np.ndarray | None = None,
    config: HardNegativeConfig | None = None,
) -> pd.DataFrame:
    """Build Stage 1 positive pairs + 2-level hard negatives strictly from ``train_s1``.

    Pair types:
    - ``item_transition``: consecutive within-user ``item_t -> item_{t+1}`` in ``train_s1``.
    - ``ptbr_query``: ``ptbr_queries[split == "train"]`` mapping ``query_ptbr -> target_item_idx``.
    """
    cfg = config or HardNegativeConfig()
    validate_catalog_df(catalog_df)
    num_items = len(catalog_df)
    validate_interactions_df(interactions_df, num_items=num_items)

    if ptbr_queries_df is not None and cfg.include_ptbr_queries:
        validate_ptbr_queries_df(ptbr_queries_df, num_items=num_items, enforce_item_disjoint=True)

    rng = np.random.default_rng(cfg.seed)
    titles = catalog_df["title"].astype(str).to_numpy()
    cat_l3_arr = catalog_df["category_l3"].astype(str).to_numpy()
    cat_l2_arr = catalog_df["category_l2"].astype(str).to_numpy()
    all_item_idxs = catalog_df["item_idx"].to_numpy(dtype=np.int64)
    l3_pools, l2_pools = _build_category_pools(catalog_df)

    faiss_index: faiss.Index | None = None
    norm_zeroshot: np.ndarray | None = None
    if zeroshot_item_emb is not None and cfg.num_hard_negatives_zeroshot > 0:
        emb = np.asarray(zeroshot_item_emb, dtype=np.float32)
        if emb.ndim != 2 or emb.shape[0] != num_items:
            raise ValueError(
                f"zeroshot_item_emb shape {emb.shape} must have {num_items} rows"
            )
        norm_zeroshot = l2_normalize(emb)
        faiss_index = faiss.IndexFlatIP(int(norm_zeroshot.shape[1]))
        faiss_index.add(norm_zeroshot)

    user_histories = _build_user_s1_histories(interactions_df)
    rows: list[dict[str, Any]] = []
    pair_id = 0

    for user_idx, seq in user_histories.items():
        if len(seq) < 2:
            continue
        user_s1_set = set(seq)
        for pos_step in range(len(seq) - 1):
            anchor_idx = seq[pos_step]
            pos_idx = seq[pos_step + 1]
            if cfg.pair_mode == "user_prefix":
                prefix_titles = [titles[i] for i in seq[max(0, pos_step - 2) : pos_step + 1]]
                anchor_text = " | ".join(prefix_titles)
            else:
                anchor_text = str(titles[anchor_idx])

            # Strictly exclude all user's train_s1 items (includes anchor_idx and pos_idx)
            forbidden = set(user_s1_set)
            forbidden.add(anchor_idx)
            forbidden.add(pos_idx)

            cat_negs = _sample_category_hard_negatives(
                pos_item_idx=pos_idx,
                forbidden=forbidden,
                num_neg=cfg.num_hard_negatives_category,
                cat_l3_arr=cat_l3_arr,
                cat_l2_arr=cat_l2_arr,
                l3_pools=l3_pools,
                l2_pools=l2_pools,
                all_item_idxs=all_item_idxs,
                rng=rng,
            )

            zs_negs: list[int] = []
            if faiss_index is not None and norm_zeroshot is not None:
                need_total = (
                    len(forbidden)
                    + cfg.num_hard_negatives_category
                    + cfg.num_hard_negatives_zeroshot
                    + 16
                )
                search_k = max(40, need_total)
                zs_negs = _mine_zeroshot_hard_negatives(
                    query_vec=norm_zeroshot[anchor_idx],
                    faiss_index=faiss_index,
                    forbidden=forbidden,
                    already_chosen=set(cat_negs),
                    num_neg=cfg.num_hard_negatives_zeroshot,
                    search_k=search_k,
                )

            combined_negs = cat_negs + [n for n in zs_negs if n not in set(cat_negs)]
            rows.append(
                {
                    "pair_id": pair_id,
                    "pair_type": "item_transition",
                    "user_idx": int(user_idx),
                    "anchor_item_idx": int(anchor_idx),
                    "anchor_text": anchor_text,
                    "pos_item_idx": int(pos_idx),
                    "hard_neg_cat_idxs": cat_negs,
                    "hard_neg_zs_idxs": zs_negs,
                    "hard_neg_idxs": combined_negs,
                }
            )
            pair_id += 1

    if ptbr_queries_df is not None and cfg.include_ptbr_queries:
        train_ptbr = ptbr_queries_df.loc[ptbr_queries_df["split"] == "train"]
        for row in train_ptbr.itertuples(index=False):
            pos_idx = int(row.target_item_idx)
            forbidden = {pos_idx}
            cat_negs = _sample_category_hard_negatives(
                pos_item_idx=pos_idx,
                forbidden=forbidden,
                num_neg=cfg.num_hard_negatives_category,
                cat_l3_arr=cat_l3_arr,
                cat_l2_arr=cat_l2_arr,
                l3_pools=l3_pools,
                l2_pools=l2_pools,
                all_item_idxs=all_item_idxs,
                rng=rng,
            )

            zs_negs = []
            if faiss_index is not None and norm_zeroshot is not None:
                search_k = max(
                    30,
                    cfg.num_hard_negatives_category + cfg.num_hard_negatives_zeroshot + 16,
                )
                zs_negs = _mine_zeroshot_hard_negatives(
                    query_vec=norm_zeroshot[pos_idx],
                    faiss_index=faiss_index,
                    forbidden=forbidden,
                    already_chosen=set(cat_negs),
                    num_neg=cfg.num_hard_negatives_zeroshot,
                    search_k=search_k,
                )

            combined_negs = cat_negs + [n for n in zs_negs if n not in set(cat_negs)]
            rows.append(
                {
                    "pair_id": pair_id,
                    "pair_type": "ptbr_query",
                    "user_idx": -1,
                    "anchor_item_idx": -1,
                    "anchor_text": str(row.query_ptbr),
                    "pos_item_idx": pos_idx,
                    "hard_neg_cat_idxs": cat_negs,
                    "hard_neg_zs_idxs": zs_negs,
                    "hard_neg_idxs": combined_negs,
                }
            )
            pair_id += 1

    if not rows:
        return pd.DataFrame(columns=list(PAIR_OUTPUT_COLUMNS))

    return pd.DataFrame(rows, columns=list(PAIR_OUTPUT_COLUMNS))


def build_hard_negatives_from_config(
    cfg: ProjectConfig,
    zeroshot_run_name: str | None = "tiny_stub",
    include_ptbr_queries: bool = True,
    output_path: Path | None = None,
) -> pd.DataFrame:
    """Load artifacts from ``cfg.paths``, mine Stage 1 pairs/negatives, and optionally save."""
    paths = cfg.paths
    catalog_df = pd.read_parquet(paths.catalog_path)
    interactions_df = pd.read_parquet(paths.interactions_path)
    ptbr_df = (
        pd.read_parquet(paths.ptbr_queries_path)
        if include_ptbr_queries and paths.ptbr_queries_path.exists()
        else None
    )

    zeroshot_emb: np.ndarray | None = None
    if zeroshot_run_name:
        fused_path = paths.item_fused_emb_path(zeroshot_run_name)
        txt_path = paths.item_txt_emb_path(zeroshot_run_name)
        if fused_path.exists():
            zeroshot_emb = np.load(fused_path)
        elif txt_path.exists():
            zeroshot_emb = np.load(txt_path)

    hn_cfg = HardNegativeConfig(
        pair_mode=cfg.stage1.pair_mode,
        num_hard_negatives_category=cfg.stage1.num_hard_negatives_category,
        num_hard_negatives_zeroshot=cfg.stage1.num_hard_negatives_zeroshot,
        include_ptbr_queries=include_ptbr_queries,
        seed=cfg.seed,
    )
    pairs_df = build_stage1_training_pairs(
        catalog_df=catalog_df,
        interactions_df=interactions_df,
        ptbr_queries_df=ptbr_df,
        zeroshot_item_emb=zeroshot_emb,
        config=hn_cfg,
    )

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        pairs_df.to_parquet(output_path, index=False)

    return pairs_df


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Build Stage 1 contrastive pairs and 2-level hard negatives strictly from train_s1."
        )
    )
    parser.add_argument("--config", type=Path, default=Path("configs/tiny.yaml"))
    parser.add_argument("--zeroshot-run-name", type=str, default="tiny_stub")
    parser.add_argument("--no-ptbr", action="store_true", default=False)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    out = args.output or (cfg.paths.root / "stage1_pairs.parquet")
    pairs_df = build_hard_negatives_from_config(
        cfg=cfg,
        zeroshot_run_name=args.zeroshot_run_name,
        include_ptbr_queries=not args.no_ptbr,
        output_path=out,
    )
    counts = pairs_df["pair_type"].value_counts().to_dict() if len(pairs_df) > 0 else {}
    print(f"Built {len(pairs_df)} Stage 1 contrastive pairs ({counts}) -> {out}")


if __name__ == "__main__":
    main()
