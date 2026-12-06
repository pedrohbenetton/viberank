"""Unit and integration tests for Track C (Stage 1 retrieval + Stage 2 LightGBM reranker)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import faiss
import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from src.contracts import (
    RERANKER_FEATURE_NAMES,
    UMAP_2D_REQUIRED_COLUMNS,
    CandidateBatch,
    FeatureContribution,
    UserContext,
    compute_user_vector,
    load_config,
    validate_embeddings_alignment,
)
from src.reranker.features import SharedFeatureExtractor
from src.reranker.train_lgbm import (
    explain_candidates_treeshap,
    predict_with_treeshap,
    train_reranker_from_config,
)
from src.retrieval.build_index import build_index_from_config
from src.retrieval.hard_negatives import (
    HardNegativeConfig,
    build_hard_negatives_from_config,
    build_stage1_training_pairs,
)
from src.retrieval.train_siglip2 import (
    prepare_siglip2_training_data,
    resolve_ablation_spec,
    run_dry_run,
)


def test_hard_negatives_strictly_train_s1_and_no_positive_leakage(tmp_path: Path) -> None:
    cfg = load_config("configs/tiny.yaml")
    paths = cfg.paths
    catalog_df = pd.read_parquet(paths.catalog_path)
    interactions_df = pd.read_parquet(paths.interactions_path)
    ptbr_df = pd.read_parquet(paths.ptbr_queries_path)
    zeroshot_emb = np.load(paths.item_fused_emb_path("tiny_stub"))

    out_parquet = tmp_path / "stage1_pairs.parquet"
    pairs_df = build_hard_negatives_from_config(
        cfg=cfg,
        zeroshot_run_name="tiny_stub",
        include_ptbr_queries=True,
        output_path=out_parquet,
    )
    assert out_parquet.exists()
    assert len(pairs_df) > 0

    # Verify both pair types are present
    pair_types = set(pairs_df["pair_type"].unique())
    assert pair_types == {"item_transition", "ptbr_query"}

    # Build strict train_s1 per-user positive sets and item-disjoint PT-BR train targets
    s1_df = interactions_df.loc[interactions_df["split"] == "train_s1"]
    s1_user_items: dict[int, set[int]] = {
        int(u): set(g["item_idx"].astype(int).tolist())
        for u, g in s1_df.groupby("user_idx", sort=False)
    }
    non_train_ptbr_targets = set(
        ptbr_df.loc[ptbr_df["split"] != "train", "target_item_idx"].astype(int).tolist()
    )
    cat_l2_map = catalog_df.set_index("item_idx")["category_l2"].to_dict()

    trans_rows = pairs_df.loc[pairs_df["pair_type"] == "item_transition"]
    assert len(trans_rows) > 0
    for row in trans_rows.itertuples(index=False):
        u_idx = int(row.user_idx)
        anchor = int(row.anchor_item_idx)
        pos = int(row.pos_item_idx)
        user_s1 = s1_user_items[u_idx]
        # Must strictly come from train_s1
        assert anchor in user_s1
        assert pos in user_s1

        negs = [int(n) for n in row.hard_neg_idxs]
        cat_negs = [int(n) for n in row.hard_neg_cat_idxs]
        zs_negs = [int(n) for n in row.hard_neg_zs_idxs]
        assert len(cat_negs) == cfg.stage1.num_hard_negatives_category
        assert len(zs_negs) == cfg.stage1.num_hard_negatives_zeroshot
        # Zero positive / user train_s1 history leakage into hard negatives
        assert set(negs).isdisjoint(user_s1)
        assert pos not in negs
        assert anchor not in negs
        assert all(cat_l2_map[n] == cat_l2_map[pos] for n in cat_negs)

    ptbr_rows = pairs_df.loc[pairs_df["pair_type"] == "ptbr_query"]
    assert len(ptbr_rows) == int((ptbr_df["split"] == "train").sum())
    for row in ptbr_rows.itertuples(index=False):
        pos = int(row.pos_item_idx)
        assert pos not in non_train_ptbr_targets
        assert pos not in [int(n) for n in row.hard_neg_idxs]

    # Verify non-train_s1 interactions for a user are never included in item_transition pairs
    s2_only = interactions_df.loc[interactions_df["split"] != "train_s1"]
    s2_only_map: dict[int, set[int]] = {}
    for u, g in s2_only.groupby("user_idx", sort=False):
        u_int = int(u)
        s2_only_map[u_int] = set(g["item_idx"].astype(int).tolist()) - s1_user_items.get(
            u_int, set()
        )
    for row in trans_rows.itertuples(index=False):
        future_only = s2_only_map.get(int(row.user_idx), set())
        assert int(row.anchor_item_idx) not in future_only
        assert int(row.pos_item_idx) not in future_only

    # Verify user_prefix mode also works cleanly
    prefix_df = build_stage1_training_pairs(
        catalog_df=catalog_df,
        interactions_df=interactions_df,
        ptbr_queries_df=None,
        zeroshot_item_emb=zeroshot_emb,
        config=HardNegativeConfig(pair_mode="user_prefix", include_ptbr_queries=False),
    )
    assert len(prefix_df) == len(trans_rows)


def test_train_siglip2_ablations_and_dry_run_without_torch(tmp_path: Path) -> None:
    # Ensure importing train_siglip2 never forces torch/transformers/peft import on CPU
    import_probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, src.retrieval.train_siglip2; "
                "assert 'torch' not in sys.modules; "
                "assert 'transformers' not in sys.modules; "
                "assert 'peft' not in sys.modules"
            ),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert import_probe.returncode == 0

    cfg = load_config("configs/tiny.yaml")

    for name in ("text_only", "image_only", "multimodal_no_hn", "multimodal_hn_ptbr"):
        prepared = prepare_siglip2_training_data(
            cfg=cfg,
            ablation=name,
            zeroshot_run_name="tiny_stub",
        )
        summary = prepared["summary"]
        pairs_df = prepared["pairs_df"]
        assert summary["num_pairs"] > 0
        assert summary["lora_config"]["r"] == cfg.stage1.lora_r

        if name == "text_only":
            assert summary["train_text"] and not summary["train_vision"]
            assert not summary["use_ptbr_queries"]
            assert all(len(n) == 0 for n in pairs_df["hard_neg_idxs"])
        elif name == "image_only":
            assert summary["train_vision"] and not summary["train_text"]
            assert (pairs_df["anchor_item_idx"] >= 0).all()
        elif name == "multimodal_no_hn":
            assert summary["train_vision"] and summary["train_text"]
            assert not summary["use_hard_negatives"]
            assert not summary["use_ptbr_queries"]
        elif name == "multimodal_hn_ptbr":
            assert summary["train_vision"] and summary["train_text"]
            assert summary["use_hard_negatives"]
            assert summary["use_ptbr_queries"]
            assert "ptbr_query" in summary["pair_type_counts"]
            assert any(len(n) > 0 for n in pairs_df["hard_neg_idxs"])

    # Alias resolution
    assert resolve_ablation_spec("siglip2_ft_multimodal_hn_ptbr").name == "multimodal_hn_ptbr"
    with pytest.raises(ValueError, match="Unknown ablation"):
        resolve_ablation_spec("invalid_mode")

    # Dry-run writes manifest without touching GPU or torch
    manifest_dir = tmp_path / "siglip2_dry_run"
    dry_summary = run_dry_run(
        cfg=cfg,
        ablation="multimodal_hn_ptbr",
        zeroshot_run_name="tiny_stub",
        output_dir=manifest_dir,
    )
    manifest_file = manifest_dir / "dry_run_manifest.json"
    assert manifest_file.exists()
    loaded = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert loaded["ablation"] == "multimodal_hn_ptbr"
    assert loaded["num_pairs"] == dry_summary["num_pairs"]

    # CLI dry-run smoke test
    cli_dir = tmp_path / "cli_dry"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.retrieval.train_siglip2",
            "--config",
            "configs/tiny.yaml",
            "--ablation",
            "multimodal_hn_ptbr",
            "--output-dir",
            str(cli_dir),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "multimodal_hn_ptbr" in proc.stdout
    assert (cli_dir / "dry_run_manifest.json").exists()


def test_build_index_faiss_umap_and_alpha_tuning(tmp_path: Path) -> None:
    cfg = load_config("configs/tiny.yaml")
    catalog_df = pd.read_parquet(cfg.paths.catalog_path)
    out_dir = tmp_path / "embeddings_test"

    result = build_index_from_config(
        cfg=cfg,
        run_name="tiny_test_build",
        source_dir=cfg.paths.embeddings_dir("tiny_stub"),
        output_dir=out_dir,
        tune_alpha=True,
    )
    assert result["faiss_ntotal"] == len(catalog_df)
    assert 0.0 <= result["best_alpha"] <= 1.0
    assert len(result["tuning_results"]) > 0

    item_img = np.load(out_dir / "item_img.npy")
    item_txt = np.load(out_dir / "item_txt.npy")
    item_fused = np.load(out_dir / "item_fused.npy")
    validate_embeddings_alignment(
        item_img=item_img,
        item_txt=item_txt,
        item_fused=item_fused,
        num_items=len(catalog_df),
        embedding_dim=cfg.stage1.embedding_dim,
    )

    index = faiss.read_index(str(out_dir / "faiss.index"))
    assert index.ntotal == len(catalog_df)
    scores, idxs = index.search(item_fused[:8], 5)
    assert np.array_equal(idxs[:, 0], np.arange(8))
    assert np.allclose(scores[:, 0], 1.0, atol=1e-4)

    umap_df = pd.read_parquet(out_dir / "umap_2d.parquet")
    assert tuple(umap_df.columns) == UMAP_2D_REQUIRED_COLUMNS
    assert len(umap_df) == len(catalog_df)
    assert np.isfinite(umap_df[["x", "y"]].to_numpy()).all()

    meta = json.loads((out_dir / "index_meta.json").read_text(encoding="utf-8"))
    assert meta["best_alpha"] == result["best_alpha"]


def test_train_lgbm_reranker_and_treeshap_shapes(tmp_path: Path) -> None:
    cfg = load_config("configs/tiny.yaml")
    out_dir = tmp_path / "reranker_out"

    result = train_reranker_from_config(
        cfg=cfg,
        run_name="tiny_stub",
        output_dir=out_dir,
    )
    assert result["num_train_groups"] > 0
    assert result["num_val_groups"] > 0

    model_path = out_dir / "lgbm_reranker.txt"
    spec_path = out_dir / "feature_spec.json"
    assert model_path.exists()
    assert spec_path.exists()

    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    assert tuple(spec["feature_names"]) == RERANKER_FEATURE_NAMES
    assert spec["embedding_dim"] == cfg.stage1.embedding_dim

    # Load booster and verify exact TreeSHAP pred_contrib=True output shape (K, 19)
    booster = lgb.Booster(model_file=str(model_path))
    catalog_df = pd.read_parquet(cfg.paths.catalog_path)
    item_img = np.load(cfg.paths.item_img_emb_path("tiny_stub"))
    item_txt = np.load(cfg.paths.item_txt_emb_path("tiny_stub"))
    item_fused = np.load(cfg.paths.item_fused_emb_path("tiny_stub"))

    extractor = SharedFeatureExtractor(
        catalog_df=catalog_df,
        item_img_emb=item_img,
        item_txt_emb=item_txt,
        item_fused_emb=item_fused,
        bayes_prior_m=cfg.data.bayes_prior_m,
    )
    k = 12
    hist = (0, 1, 2)
    u_vec = compute_user_vector(item_fused, hist, decay=cfg.stage1.inference_history_decay)
    cand_idxs = np.arange(10, 10 + k, dtype=np.int64)
    cand_scores = (item_fused[cand_idxs] @ u_vec).astype(np.float32)
    feats_df = extractor.extract(
        UserContext(user_idx=0, history_item_idxs=hist, u_vec=u_vec),
        CandidateBatch(item_idxs=cand_idxs, stage1_scores=cand_scores),
    )

    scores, shap_matrix = predict_with_treeshap(booster, feats_df)
    assert scores.shape == (k,)
    assert shap_matrix.shape == (k, len(RERANKER_FEATURE_NAMES) + 1)
    assert shap_matrix.shape == (k, 19)
    assert np.allclose(shap_matrix.sum(axis=1), scores, atol=1e-4)

    _, _, drivers_list = explain_candidates_treeshap(booster, feats_df, top_n=3)
    assert len(drivers_list) == k
    assert all(len(d) == 3 for d in drivers_list)
    assert all(isinstance(fc, FeatureContribution) for d in drivers_list for fc in d)

    # Verify populated tiny artifacts exist for Track D and Verifier
    assert cfg.paths.reranker_model_path.exists()
    assert cfg.paths.feature_spec_path.exists()


def test_colab_train_and_eval_notebook_valid_json() -> None:
    nb_path = Path("notebooks/02_colab_train_and_eval.ipynb")
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))

    assert nb["nbformat"] == 4
    assert isinstance(nb["cells"], list) and len(nb["cells"]) >= 5

    all_source = "\n".join("".join(cell["source"]) for cell in nb["cells"])
    for expected in (
        "configs/full.yaml",
        "src.retrieval.hard_negatives",
        "src.retrieval.train_siglip2",
        "src.retrieval.build_index",
        "src.reranker.train_lgbm",
        "src.eval.run_benchmark",
    ):
        assert expected in all_source
