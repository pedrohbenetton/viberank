"""SigLIP 2 LoRA fine-tuning pipeline with ablations and CPU-safe dry-run mode.

Supports 4 canonical ablation modes:
- ``text_only`` (``siglip2_ft_text``)
- ``image_only`` (``siglip2_ft_image``)
- ``multimodal_no_hn`` (``siglip2_ft_multimodal_no_hn``)
- ``multimodal_hn_ptbr`` (``siglip2_ft_multimodal_hn_ptbr``)

Heavy GPU dependencies (``torch``, ``transformers``, ``peft``) are strictly
lazy-imported inside GPU functions so this module imports and validates cleanly
in CPU-only environments.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from src.contracts import ProjectConfig, l2_normalize, load_config
from src.retrieval.hard_negatives import (
    HardNegativeConfig,
    build_stage1_training_pairs,
)

AblationName = Literal[
    "text_only",
    "image_only",
    "multimodal_no_hn",
    "multimodal_hn_ptbr",
]


@dataclass(frozen=True)
class AblationSpec:
    """Configuration for a Stage 1 SigLIP 2 ablation run."""

    name: AblationName
    run_name: str
    train_vision: bool
    train_text: bool
    use_hard_negatives: bool
    use_ptbr_queries: bool
    target_modules: tuple[str, ...] | str


ABLATION_SPECS: dict[AblationName, AblationSpec] = {
    "text_only": AblationSpec(
        name="text_only",
        run_name="siglip2_ft_text",
        train_vision=False,
        train_text=True,
        use_hard_negatives=False,
        use_ptbr_queries=False,
        target_modules=r".*text_model.*(q_proj|k_proj|v_proj|out_proj)$",
    ),
    "image_only": AblationSpec(
        name="image_only",
        run_name="siglip2_ft_image",
        train_vision=True,
        train_text=False,
        use_hard_negatives=False,
        use_ptbr_queries=False,
        target_modules=r".*vision_model.*(q_proj|k_proj|v_proj|out_proj)$",
    ),
    "multimodal_no_hn": AblationSpec(
        name="multimodal_no_hn",
        run_name="siglip2_ft_multimodal_no_hn",
        train_vision=True,
        train_text=True,
        use_hard_negatives=False,
        use_ptbr_queries=False,
        target_modules=("q_proj", "k_proj", "v_proj", "out_proj"),
    ),
    "multimodal_hn_ptbr": AblationSpec(
        name="multimodal_hn_ptbr",
        run_name="siglip2_ft_multimodal_hn_ptbr",
        train_vision=True,
        train_text=True,
        use_hard_negatives=True,
        use_ptbr_queries=True,
        target_modules=("q_proj", "k_proj", "v_proj", "out_proj"),
    ),
}

ABLATION_ALIASES: dict[str, AblationName] = {
    "text_only": "text_only",
    "siglip2_ft_text": "text_only",
    "image_only": "image_only",
    "siglip2_ft_image": "image_only",
    "multimodal_no_hn": "multimodal_no_hn",
    "siglip2_ft_multimodal_no_hn": "multimodal_no_hn",
    "multimodal_hn_ptbr": "multimodal_hn_ptbr",
    "siglip2_ft_multimodal_hn_ptbr": "multimodal_hn_ptbr",
}


def resolve_ablation_spec(ablation: str) -> AblationSpec:
    """Resolve short or config ablation name into its canonical ``AblationSpec``."""
    canonical = ABLATION_ALIASES.get(ablation)
    if canonical is None:
        valid = sorted(ABLATION_SPECS.keys()) + sorted(ABLATION_ALIASES.keys())
        raise ValueError(f"Unknown ablation '{ablation}'. Valid options: {sorted(set(valid))}")
    return ABLATION_SPECS[canonical]


def build_lora_config_dict(cfg: ProjectConfig, spec: AblationSpec) -> dict[str, Any]:
    """Build a serializable LoRA configuration dict without requiring ``peft``."""
    target_modules: list[str] | str
    if isinstance(spec.target_modules, tuple):
        target_modules = list(spec.target_modules)
    else:
        target_modules = spec.target_modules

    return {
        "r": int(cfg.stage1.lora_r),
        "lora_alpha": int(cfg.stage1.lora_alpha),
        "lora_dropout": float(cfg.stage1.lora_dropout),
        "bias": "none",
        "target_modules": target_modules,
    }


def prepare_siglip2_training_data(
    cfg: ProjectConfig,
    ablation: str = "multimodal_hn_ptbr",
    zeroshot_run_name: str | None = "tiny_stub",
    catalog_df: pd.DataFrame | None = None,
    interactions_df: pd.DataFrame | None = None,
    ptbr_queries_df: pd.DataFrame | None = None,
    zeroshot_item_emb: np.ndarray | None = None,
) -> dict[str, Any]:
    """Validate config and prepare CPU-safe training pairs for the given ablation.

    Uses strictly ``train_s1`` interactions and ``ptbr_queries[split == "train"]``.
    """
    spec = resolve_ablation_spec(ablation)
    paths = cfg.paths

    if catalog_df is None:
        catalog_df = pd.read_parquet(paths.catalog_path)
    if interactions_df is None:
        interactions_df = pd.read_parquet(paths.interactions_path)
    if ptbr_queries_df is None and spec.use_ptbr_queries and paths.ptbr_queries_path.exists():
        ptbr_queries_df = pd.read_parquet(paths.ptbr_queries_path)

    if zeroshot_item_emb is None and spec.use_hard_negatives and zeroshot_run_name:
        fused_path = paths.item_fused_emb_path(zeroshot_run_name)
        txt_path = paths.item_txt_emb_path(zeroshot_run_name)
        if fused_path.exists():
            zeroshot_item_emb = np.load(fused_path)
        elif txt_path.exists():
            zeroshot_item_emb = np.load(txt_path)

    hn_cfg = HardNegativeConfig(
        pair_mode=cfg.stage1.pair_mode,
        num_hard_negatives_category=(
            cfg.stage1.num_hard_negatives_category if spec.use_hard_negatives else 0
        ),
        num_hard_negatives_zeroshot=(
            cfg.stage1.num_hard_negatives_zeroshot if spec.use_hard_negatives else 0
        ),
        include_ptbr_queries=spec.use_ptbr_queries,
        seed=cfg.seed,
    )
    pairs_df = build_stage1_training_pairs(
        catalog_df=catalog_df,
        interactions_df=interactions_df,
        ptbr_queries_df=ptbr_queries_df if spec.use_ptbr_queries else None,
        zeroshot_item_emb=zeroshot_item_emb if spec.use_hard_negatives else None,
        config=hn_cfg,
    )

    # image_only requires valid anchor_item_idx so each anchor has an image
    if not spec.train_text and spec.train_vision:
        pairs_df = pairs_df.loc[pairs_df["anchor_item_idx"] >= 0].reset_index(drop=True)

    lora_dict = build_lora_config_dict(cfg, spec)
    pair_counts = pairs_df["pair_type"].value_counts().to_dict() if len(pairs_df) > 0 else {}
    return {
        "ablation_spec": spec,
        "lora_config": lora_dict,
        "pairs_df": pairs_df,
        "catalog_df": catalog_df,
        "summary": {
            "base_model_id": cfg.stage1.base_model_id,
            "ablation": spec.name,
            "run_name": spec.run_name,
            "train_vision": spec.train_vision,
            "train_text": spec.train_text,
            "use_hard_negatives": spec.use_hard_negatives,
            "use_ptbr_queries": spec.use_ptbr_queries,
            "num_pairs": int(len(pairs_df)),
            "pair_type_counts": {str(k): int(v) for k, v in pair_counts.items()},
            "lora_config": lora_dict,
        },
    }


def run_dry_run(
    cfg: ProjectConfig,
    ablation: str = "multimodal_hn_ptbr",
    zeroshot_run_name: str | None = "tiny_stub",
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute config validation and training-pair preparation without importing torch."""
    prepared = prepare_siglip2_training_data(
        cfg=cfg,
        ablation=ablation,
        zeroshot_run_name=zeroshot_run_name,
    )
    summary = prepared["summary"]
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = output_dir / "dry_run_manifest.json"
        with manifest_path.open("w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)
    return summary


def _extract_feature_tensor(feat_output: Any) -> Any:
    """Normalize Hugging Face SigLIP feature output across transformers versions."""
    if hasattr(feat_output, "pooler_output") and feat_output.pooler_output is not None:
        return feat_output.pooler_output
    if hasattr(feat_output, "image_embeds") and feat_output.image_embeds is not None:
        return feat_output.image_embeds
    if hasattr(feat_output, "text_embeds") and feat_output.text_embeds is not None:
        return feat_output.text_embeds
    return feat_output


def train_siglip2(
    cfg: ProjectConfig,
    ablation: str = "multimodal_hn_ptbr",
    output_dir: Path | None = None,
    zeroshot_run_name: str | None = None,
    epochs: int = 2,
    batch_size: int = 32,
    learning_rate: float = 2e-5,
    max_steps: int | None = None,
    max_batch_hard_negs: int = 32,
    grad_checkpointing: bool = False,
    log_every: int = 100,
    warmup_ratio: float = 0.05,
    push_to_hub: bool = False,
) -> Path:
    """Fine-tune SigLIP 2 with LoRA, merge adapters via ``merge_and_unload()``, and export.

    Lazy-imports ``torch``, ``transformers``, and ``peft`` so CPU environments
    without GPU dependencies never fail at module import time.
    """
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModel, AutoProcessor

    prepared = prepare_siglip2_training_data(
        cfg=cfg,
        ablation=ablation,
        zeroshot_run_name=zeroshot_run_name,
    )
    spec: AblationSpec = prepared["ablation_spec"]
    pairs_df: pd.DataFrame = prepared["pairs_df"]
    catalog_df: pd.DataFrame = prepared["catalog_df"]
    lora_dict: dict[str, Any] = prepared["lora_config"]

    if len(pairs_df) == 0:
        raise ValueError("Cannot train SigLIP 2 on 0 training pairs")

    save_dir = output_dir or (cfg.paths.root / "checkpoints" / spec.run_name)
    save_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    processor = AutoProcessor.from_pretrained(cfg.stage1.base_model_id)
    base_model = AutoModel.from_pretrained(cfg.stage1.base_model_id)

    if grad_checkpointing and hasattr(base_model, "gradient_checkpointing_enable"):
        try:
            base_model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        except TypeError:
            base_model.gradient_checkpointing_enable()
        if hasattr(base_model, "enable_input_require_grads"):
            base_model.enable_input_require_grads()

    if not spec.train_vision and hasattr(base_model, "vision_model"):
        for param in base_model.vision_model.parameters():
            param.requires_grad = False
    if not spec.train_text and hasattr(base_model, "text_model"):
        for param in base_model.text_model.parameters():
            param.requires_grad = False

    lora_cfg = LoraConfig(
        r=lora_dict["r"],
        lora_alpha=lora_dict["lora_alpha"],
        lora_dropout=lora_dict["lora_dropout"],
        bias=lora_dict["bias"],
        target_modules=lora_dict["target_modules"],
    )
    model = get_peft_model(base_model, lora_cfg)
    model.to(device)
    model.train()

    titles = catalog_df["title"].astype(str).tolist()
    image_bytes_list = catalog_df["image_bytes"].tolist()

    def _decode_image(idx: int) -> Image.Image:
        with Image.open(io.BytesIO(image_bytes_list[idx])) as img:
            return img.convert("RGB")

    class _PairDataset(Dataset):
        def __init__(self, df: pd.DataFrame) -> None:
            self.rows = df.to_dict(orient="records")

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, index: int) -> dict[str, Any]:
            return self.rows[index]

    def _collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "pair_type": [r["pair_type"] for r in batch],
            "anchor_item_idx": [int(r["anchor_item_idx"]) for r in batch],
            "anchor_text": [str(r["anchor_text"]) for r in batch],
            "pos_item_idx": [int(r["pos_item_idx"]) for r in batch],
            "hard_neg_idxs": [list(r["hard_neg_idxs"]) for r in batch],
        }

    loader = DataLoader(
        _PairDataset(pairs_df),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=_collate,
        pin_memory=(device.type == "cuda"),
    )

    total_planned_steps = epochs * max(1, len(loader))
    if max_steps is not None:
        total_planned_steps = min(total_planned_steps, int(max_steps))
    warmup_steps = (
        max(1, int(total_planned_steps * warmup_ratio)) if total_planned_steps > 10 else 0
    )

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=learning_rate,
        weight_decay=1e-2,
    )

    def _lr_lambda(curr_step: int) -> float:
        if warmup_steps > 0 and curr_step < warmup_steps:
            return float(curr_step + 1) / float(warmup_steps)
        denom = max(1, total_planned_steps - warmup_steps)
        progress = min(1.0, float(curr_step - warmup_steps) / float(denom))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    def _encode_texts(texts: list[str]) -> torch.Tensor:
        inputs = processor(
            text=texts,
            padding="max_length",
            max_length=64,
            truncation=True,
            return_tensors="pt",
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}
        feats = _extract_feature_tensor(model.get_text_features(**inputs))
        return F.normalize(feats, p=2, dim=-1)

    def _encode_images(item_idxs: list[int]) -> torch.Tensor:
        imgs = [_decode_image(i) for i in item_idxs]
        inputs = processor(images=imgs, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        feats = _extract_feature_tensor(model.get_image_features(**inputs))
        return F.normalize(feats, p=2, dim=-1)

    def _encode_items_multimodal(item_idxs: list[int]) -> torch.Tensor:
        alpha = cfg.stage1.fusion_alpha_default
        img_f = _encode_images(item_idxs)
        txt_f = _encode_texts([titles[i] for i in item_idxs])
        return F.normalize(alpha * img_f + (1.0 - alpha) * txt_f, p=2, dim=-1)

    step = 0
    t_start = time.perf_counter()
    running_loss = 0.0
    print(
        f"[train_siglip2] ablation={spec.name} | pairs={len(pairs_df)} | "
        f"planned_steps={total_planned_steps} | device={device} | bf16={use_bf16} | "
        f"grad_ckpt={grad_checkpointing} | max_batch_hard_negs={max_batch_hard_negs}",
        flush=True,
    )
    for epoch in range(epochs):
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)

            autocast_ctx = (
                torch.amp.autocast("cuda", dtype=torch.bfloat16)
                if use_bf16
                else contextlib.nullcontext()
            )
            with autocast_ctx:
                if spec.name == "text_only":
                    q_emb = _encode_texts(batch["anchor_text"])
                    pos_emb = _encode_texts([titles[i] for i in batch["pos_item_idx"]])
                elif spec.name == "image_only":
                    q_emb = _encode_images(batch["anchor_item_idx"])
                    pos_emb = _encode_images(batch["pos_item_idx"])
                else:
                    # Multimodal: encode anchors (item multimodal or PT-BR text) and positive items
                    anchor_item_idxs = batch["anchor_item_idx"]
                    has_img = [idx >= 0 for idx in anchor_item_idxs]
                    q_txt = _encode_texts(batch["anchor_text"])
                    if all(has_img):
                        q_img = _encode_images(anchor_item_idxs)
                        alpha = cfg.stage1.fusion_alpha_default
                        q_emb = F.normalize(alpha * q_img + (1.0 - alpha) * q_txt, p=2, dim=-1)
                    elif any(has_img):
                        img_positions = [p for p, flag in enumerate(has_img) if flag]
                        q_img_sub = _encode_images([anchor_item_idxs[p] for p in img_positions])
                        q_emb = q_txt.clone()
                        alpha = cfg.stage1.fusion_alpha_default
                        for sub_i, pos_i in enumerate(img_positions):
                            q_emb[pos_i] = F.normalize(
                                alpha * q_img_sub[sub_i] + (1.0 - alpha) * q_txt[pos_i],
                                p=2,
                                dim=-1,
                            )
                    else:
                        q_emb = q_txt
                    pos_emb = _encode_items_multimodal(batch["pos_item_idx"])

                key_pool = pos_emb
                key_item_idxs = list(batch["pos_item_idx"])
                if spec.use_hard_negatives:
                    flat_negs = [neg for neg_list in batch["hard_neg_idxs"] for neg in neg_list]
                    if flat_negs:
                        unique_negs = sorted(set(flat_negs))
                        if max_batch_hard_negs > 0 and len(unique_negs) > max_batch_hard_negs:
                            chosen = rng.choice(
                                unique_negs, size=max_batch_hard_negs, replace=False
                            )
                            unique_negs = sorted(int(x) for x in chosen)
                        neg_emb = _encode_items_multimodal(unique_negs)
                        key_pool = torch.cat([pos_emb, neg_emb], dim=0)
                        key_item_idxs.extend(unique_negs)

                base_ref = model.get_base_model() if hasattr(model, "get_base_model") else model
                logit_scale = getattr(base_ref, "logit_scale", None)
                logit_bias = getattr(base_ref, "logit_bias", None)
                scale = (
                    logit_scale.exp().to(q_emb.dtype)
                    if logit_scale is not None
                    else torch.tensor(10.0, device=device, dtype=q_emb.dtype)
                )
                bias = (
                    logit_bias.to(q_emb.dtype)
                    if logit_bias is not None
                    else torch.tensor(-10.0, device=device, dtype=q_emb.dtype)
                )

                logits = (q_emb @ key_pool.T) * scale + bias
                pos_t = torch.tensor(batch["pos_item_idx"], device=device).unsqueeze(1)
                key_t = torch.tensor(key_item_idxs, device=device).unsqueeze(0)
                labels = torch.where(pos_t == key_t, 1.0, -1.0).to(logits.dtype)

                loss = -F.logsigmoid(labels * logits).mean()

            loss.backward()
            optimizer.step()
            scheduler.step()

            step += 1
            running_loss += float(loss.detach().cpu().item())

            if log_every > 0 and (
                step % log_every == 0 or step == 1 or step == total_planned_steps
            ):
                avg_loss = running_loss / (log_every if step % log_every == 0 and step > 1 else 1)
                if step % log_every == 0:
                    running_loss = 0.0
                elapsed = time.perf_counter() - t_start
                eta_s = (elapsed / step) * max(0, total_planned_steps - step)
                cur_lr = float(scheduler.get_last_lr()[0])
                vram_msg = ""
                if device.type == "cuda":
                    vram_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
                    vram_msg = f" | peak_vram={vram_gb:.2f}GB"
                print(
                    f"[{spec.run_name}] step {step}/{total_planned_steps} | "
                    f"loss={avg_loss:.4f} | lr={cur_lr:.2e} | "
                    f"elapsed={elapsed:.1f}s | eta={eta_s:.0f}s{vram_msg}",
                    flush=True,
                )

            if max_steps is not None and step >= max_steps:
                break
        if max_steps is not None and step >= max_steps:
            break

    merged_model = model.merge_and_unload()
    merged_model.save_pretrained(save_dir)
    processor.save_pretrained(save_dir)

    meta_path = save_dir / "training_meta.json"
    with meta_path.open("w", encoding="utf-8") as fh:
        json.dump(
            {
                **prepared["summary"],
                "epochs": epochs,
                "steps": step,
                "batch_size": batch_size,
                "learning_rate": learning_rate,
            },
            fh,
            indent=2,
        )

    if push_to_hub:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(repo_id=cfg.hf_hub.model_repo_id, exist_ok=True)
        api.upload_folder(
            folder_path=str(save_dir),
            repo_id=cfg.hf_hub.model_repo_id,
            commit_message=f"Upload merged SigLIP2 LoRA ({spec.run_name})",
        )

    return save_dir


def run_model_smoke_test(
    cfg: ProjectConfig,
    ablation: str = "multimodal_hn_ptbr",
    zeroshot_run_name: str | None = "tiny_stub",
    sample_batch_size: int = 4,
) -> dict[str, Any]:
    """Run a real CPU/GPU smoke test loading SigLIP 2, LoRA, 1 backward step, merge, and reload."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModel, AutoProcessor

    prepared = prepare_siglip2_training_data(
        cfg=cfg,
        ablation=ablation,
        zeroshot_run_name=zeroshot_run_name,
    )
    spec: AblationSpec = prepared["ablation_spec"]
    catalog_df: pd.DataFrame = prepared["catalog_df"]
    lora_dict: dict[str, Any] = prepared["lora_config"]

    processor = AutoProcessor.from_pretrained(cfg.stage1.base_model_id)
    sample_texts = catalog_df["title"].astype(str).head(sample_batch_size).tolist()
    tok_check = processor(
        text=sample_texts,
        padding="max_length",
        max_length=64,
        truncation=True,
        return_tensors="pt",
    )
    input_ids_shape = tuple(int(x) for x in tok_check["input_ids"].shape)
    if input_ids_shape != (len(sample_texts), 64):
        raise AssertionError(
            f"Expected SigLIP2 tokenized shape ({len(sample_texts)}, 64), got {input_ids_shape}"
        )

    # Verify LoRA target_modules match real SigLIP 2 parameters for all requested ablations
    base_probe = AutoModel.from_pretrained(cfg.stage1.base_model_id)
    probe_cfg = LoraConfig(
        r=lora_dict["r"],
        lora_alpha=lora_dict["lora_alpha"],
        lora_dropout=lora_dict["lora_dropout"],
        bias=lora_dict["bias"],
        target_modules=lora_dict["target_modules"],
    )
    peft_probe = get_peft_model(base_probe, probe_cfg)
    trainable_params = sum(p.numel() for p in peft_probe.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in peft_probe.parameters())
    if trainable_params == 0:
        raise AssertionError(f"No LoRA parameters attached for ablation '{spec.name}'")
    del peft_probe, base_probe

    # Run 1 real step of train_siglip2 (including backward + merge_and_unload) into temp dir
    with tempfile.TemporaryDirectory() as tmp_dir:
        saved_dir = train_siglip2(
            cfg=cfg,
            ablation=ablation,
            output_dir=Path(tmp_dir) / spec.run_name,
            zeroshot_run_name=zeroshot_run_name,
            epochs=1,
            batch_size=sample_batch_size,
            max_steps=1,
            max_batch_hard_negs=4,
            grad_checkpointing=True,
            log_every=1,
            push_to_hub=False,
        )
        reloaded_model = AutoModel.from_pretrained(str(saved_dir))
        reloaded_proc = AutoProcessor.from_pretrained(str(saved_dir))
        reloaded_model.eval()
        with torch.no_grad():
            txt_in = reloaded_proc(
                text=["tênis minimalista branco casual", sample_texts[0]],
                padding="max_length",
                max_length=64,
                truncation=True,
                return_tensors="pt",
            )
            txt_feats = _extract_feature_tensor(reloaded_model.get_text_features(**txt_in))
            if not torch.isfinite(txt_feats).all():
                raise AssertionError("Reloaded model returned non-finite text features")

    return {
        **prepared["summary"],
        "verified_input_ids_shape": list(input_ids_shape),
        "trainable_lora_params": int(trainable_params),
        "total_params": int(total_params),
        "reloaded_text_shape": [int(x) for x in txt_feats.shape],
    }


def extract_siglip2_embeddings(
    catalog_df: pd.DataFrame,
    model_name_or_path: str | Path,
    batch_size: int = 64,
    device_str: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract L2-normalized ``(N, D)`` float32 image & text embeddings using SigLIP 2."""
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from transformers import AutoModel, AutoProcessor

    device = torch.device(device_str or ("cuda" if torch.cuda.is_available() else "cpu"))
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    processor = AutoProcessor.from_pretrained(str(model_name_or_path))
    model = AutoModel.from_pretrained(str(model_name_or_path)).to(device)
    model.eval()

    titles = catalog_df["title"].astype(str).tolist()
    img_bytes = catalog_df["image_bytes"].tolist()

    img_chunks: list[np.ndarray] = []
    txt_chunks: list[np.ndarray] = []
    n_total = len(catalog_df)
    with torch.no_grad():
        for step_idx, start in enumerate(range(0, n_total, batch_size), start=1):
            end = min(start + batch_size, n_total)
            batch_titles = titles[start:end]
            batch_imgs = []
            for raw in img_bytes[start:end]:
                with Image.open(io.BytesIO(raw)) as img:
                    batch_imgs.append(img.convert("RGB"))

            autocast_ctx = (
                torch.amp.autocast("cuda", dtype=torch.bfloat16)
                if use_bf16
                else contextlib.nullcontext()
            )
            with autocast_ctx:
                img_inputs = processor(images=batch_imgs, return_tensors="pt")
                img_inputs = {k: v.to(device) for k, v in img_inputs.items()}
                img_feats = _extract_feature_tensor(model.get_image_features(**img_inputs))
                img_norm = F.normalize(img_feats.float(), p=2, dim=-1)
                img_chunks.append(img_norm.cpu().numpy().astype(np.float32))

                txt_inputs = processor(
                    text=batch_titles,
                    padding="max_length",
                    max_length=64,
                    truncation=True,
                    return_tensors="pt",
                )
                txt_inputs = {k: v.to(device) for k, v in txt_inputs.items()}
                txt_feats = _extract_feature_tensor(model.get_text_features(**txt_inputs))
                txt_norm = F.normalize(txt_feats.float(), p=2, dim=-1)
                txt_chunks.append(txt_norm.cpu().numpy().astype(np.float32))

            if end == n_total or step_idx % 40 == 0:
                print(f"[extract_siglip2_embeddings] encoded {end}/{n_total} items", flush=True)

    item_img = l2_normalize(np.vstack(img_chunks))
    item_txt = l2_normalize(np.vstack(txt_chunks))
    return item_img, item_txt


def main() -> None:
    parser = argparse.ArgumentParser(description="SigLIP 2 LoRA Stage 1 fine-tuning CLI.")
    parser.add_argument("--config", type=Path, default=Path("configs/tiny.yaml"))
    parser.add_argument(
        "--ablation",
        type=str,
        default="multimodal_hn_ptbr",
        help="Ablation mode: text_only, image_only, multimodal_no_hn, multimodal_hn_ptbr",
    )
    parser.add_argument("--zeroshot-run-name", type=str, default="tiny_stub")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--max-batch-hard-negs", type=int, default=32)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--grad-checkpointing", action="store_true", default=False)
    parser.add_argument("--dry-run", action="store_true", default=False)
    parser.add_argument(
        "--verify-model",
        action="store_true",
        default=False,
        help="With --dry-run, load real SigLIP 2, run 1 LoRA backward step, merge, and reload.",
    )
    parser.add_argument("--push-to-hub", action="store_true", default=False)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.dry_run:
        if args.verify_model:
            summary = run_model_smoke_test(
                cfg=cfg,
                ablation=args.ablation,
                zeroshot_run_name=args.zeroshot_run_name,
            )
        else:
            summary = run_dry_run(
                cfg=cfg,
                ablation=args.ablation,
                zeroshot_run_name=args.zeroshot_run_name,
                output_dir=args.output_dir,
            )
        print(json.dumps(summary, indent=2))
        return

    out_dir = train_siglip2(
        cfg=cfg,
        ablation=args.ablation,
        output_dir=args.output_dir,
        zeroshot_run_name=args.zeroshot_run_name,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        max_steps=args.max_steps,
        max_batch_hard_negs=args.max_batch_hard_negs,
        grad_checkpointing=args.grad_checkpointing,
        log_every=args.log_every,
        push_to_hub=args.push_to_hub,
    )
    print(f"Saved merged SigLIP 2 model to: {out_dir}")


if __name__ == "__main__":
    main()
