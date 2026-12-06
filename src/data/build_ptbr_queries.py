"""PT-BR search & vibe query builder wrapping `ptbr_generator.py`.

Supports deterministic offline `dictionary_template` mode (default) and an
optional `nmt_local` mode (lazy-importing `transformers` on GPU with clean
fallback), strictly enforcing item-disjoint train/val/test partitions.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from src.contracts import (
    PTBR_SPLIT_NAMES,
    ProjectConfig,
    load_config,
    validate_catalog_df,
    validate_ptbr_queries_df,
)
from src.data.ptbr_generator import generate_ptbr_queries_for_catalog

logger = logging.getLogger(__name__)

BatchTranslator = Callable[[list[str]], list[str]]
DEFAULT_NMT_MODEL_ID = "Helsinki-NLP/opus-mt-tc-big-en-pt"


def translate_en_to_ptbr_nmt(
    texts: list[str],
    model_id: str = DEFAULT_NMT_MODEL_ID,
    batch_size: int = 64,
) -> list[str]:
    """Translate English queries to PT-BR with lazy-imported `transformers` + `torch`."""
    if not texts:
        return []

    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_id).to(device)
    model.eval()

    outputs: list[str] = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            encoded = tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=128,
            ).to(device)
            generated = model.generate(**encoded, max_new_tokens=96)
            decoded = tokenizer.batch_decode(generated, skip_special_tokens=True)
            outputs.extend(str(item).strip() for item in decoded)
    return outputs


def build_ptbr_queries(
    catalog_df: pd.DataFrame,
    cfg: ProjectConfig,
    mode_override: str | None = None,
    translator: BatchTranslator | None = None,
    nmt_model_id: str = DEFAULT_NMT_MODEL_ID,
) -> pd.DataFrame:
    """Build and validate item-disjoint PT-BR/EN queries for `catalog_df`."""
    validate_catalog_df(catalog_df)

    mode = mode_override or cfg.ptbr_queries.mode
    if mode not in ("dictionary_template", "nmt_local"):
        raise ValueError(f"Unsupported ptbr_queries mode: {mode}")

    df = generate_ptbr_queries_for_catalog(
        catalog_df=catalog_df,
        train_n=cfg.ptbr_queries.train_queries,
        val_n=cfg.ptbr_queries.val_queries,
        test_n=cfg.ptbr_queries.test_queries,
        seed=cfg.seed,
        enforce_item_disjoint_splits=cfg.ptbr_queries.enforce_item_disjoint_splits,
    )

    if mode == "nmt_local":
        en_texts = df["query_en"].astype(str).tolist()
        fallback_ptbr = df["query_ptbr"].astype(str).tolist()
        try:
            translate_fn = translator or (
                lambda batch: translate_en_to_ptbr_nmt(batch, model_id=nmt_model_id)
            )
            translated = translate_fn(en_texts)
            if len(translated) != len(en_texts):
                raise ValueError(
                    f"NMT translator returned {len(translated)} rows for {len(en_texts)} inputs"
                )
            merged_ptbr = [
                cand.strip() if isinstance(cand, str) and cand.strip() else fb
                for cand, fb in zip(translated, fallback_ptbr)
            ]
            df["query_ptbr"] = merged_ptbr
        except Exception as exc:
            logger.warning(
                "nmt_local translation unavailable (%s); falling back to dictionary_template.",
                exc,
            )

    validate_ptbr_queries_df(
        df,
        num_items=len(catalog_df),
        enforce_item_disjoint=cfg.ptbr_queries.enforce_item_disjoint_splits,
    )
    return df


def run_build_ptbr_queries(
    cfg: ProjectConfig,
    mode_override: str | None = None,
    translator: BatchTranslator | None = None,
    nmt_model_id: str = DEFAULT_NMT_MODEL_ID,
    push_to_hub: bool = False,
    repo_id_override: str | None = None,
    private_repo: bool = False,
) -> Path:
    """Load `catalog.parquet`, generate PT-BR queries, and write `ptbr_queries.parquet`."""
    paths = cfg.paths
    if not paths.catalog_path.exists():
        raise FileNotFoundError(
            f"Catalog parquet not found at {paths.catalog_path}. Run build_dataset.py first."
        )

    catalog_df = pd.read_parquet(paths.catalog_path)
    ptbr_df = build_ptbr_queries(
        catalog_df=catalog_df,
        cfg=cfg,
        mode_override=mode_override,
        translator=translator,
        nmt_model_id=nmt_model_id,
    )
    paths.root.mkdir(parents=True, exist_ok=True)
    ptbr_df.to_parquet(paths.ptbr_queries_path, index=False)

    if push_to_hub:
        from huggingface_hub import HfApi

        target_repo = repo_id_override or cfg.hf_hub.dataset_repo_id
        api = HfApi()
        api.create_repo(
            repo_id=target_repo, repo_type="dataset", private=private_repo, exist_ok=True
        )
        api.upload_file(
            path_or_fileobj=str(paths.ptbr_queries_path),
            path_in_repo=f"data/{paths.ptbr_queries_path.name}",
            repo_id=target_repo,
            repo_type="dataset",
        )

    return paths.ptbr_queries_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate item-disjoint PT-BR/EN search queries for curated catalog."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/full.yaml"))
    parser.add_argument("--artifacts-dir", type=Path, default=None)
    parser.add_argument(
        "--mode",
        type=str,
        choices=["dictionary_template", "nmt_local"],
        default=None,
    )
    parser.add_argument("--nmt-model-id", type=str, default=DEFAULT_NMT_MODEL_ID)
    parser.add_argument("--push-to-hub", action="store_true", default=False)
    parser.add_argument("--repo-id", type=str, default=None)
    parser.add_argument("--private", action="store_true", default=False)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.artifacts_dir is not None:
        cfg = cfg.model_copy(update={"artifacts_dir": args.artifacts_dir})

    out_path = run_build_ptbr_queries(
        cfg=cfg,
        mode_override=args.mode,
        nmt_model_id=args.nmt_model_id,
        push_to_hub=args.push_to_hub,
        repo_id_override=args.repo_id,
        private_repo=args.private,
    )
    ptbr_df = pd.read_parquet(out_path)
    split_counts = {s: int((ptbr_df["split"] == s).sum()) for s in PTBR_SPLIT_NAMES}
    print(f"PT-BR queries saved to: {out_path}")
    print(f"Total queries: {len(ptbr_df)} | splits={split_counts}")


if __name__ == "__main__":
    main()
