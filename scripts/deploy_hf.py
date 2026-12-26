"""Stage and publish the VibeRank Model Card & HF Space (free Static by default) to HF Hub."""

from __future__ import annotations

import argparse
import os
import shutil
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from scripts.build_static_space import build_static_space

MODEL_REPO_ID = "pedrohbenetton/siglip2-fashion-recsys-multilingual"
SPACE_REPO_ID = "pedrohbenetton/fashion-recsys-two-stage-demo"
DATASET_REPO_ID = "pedrohbenetton/fashion-recsys-amazon23-multimodal"
DEFAULT_RUN_NAME = "siglip2_ft_multimodal_hn_ptbr"

SPACE_README_TEXT = f"""---
title: VibeRank — Two-Stage Multimodal Fashion RecSys
emoji: 👗
colorFrom: gray
colorTo: yellow
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
models:
  - {MODEL_REPO_ID}
datasets:
  - {DATASET_REPO_ID}
license: apache-2.0
pinned: false
---

# VibeRank — Two-Stage Multimodal Fashion Recommender

Interactive Gradio 6 demo powered by a fine-tuned bilingual **SigLIP 2 LoRA** retriever
(`FAISS IndexFlatIP`, 24,767 catalog items) and an out-of-time **LightGBM LambdaMART**
reranker with real-time **TreeSHAP** Pipeline X-Ray and a **Plotly 2D UMAP** trajectory map.

- **Model Repo:** [`{MODEL_REPO_ID}`](https://huggingface.co/{MODEL_REPO_ID})
- **Dataset Repo:** [`{DATASET_REPO_ID}`](https://huggingface.co/datasets/{DATASET_REPO_ID})
- **GitHub Source:** https://github.com/pedrohbenetton/viberank
"""

SPACE_APP_ENTRYPOINT = f'''"""Hugging Face Spaces root entrypoint for VibeRank Gradio 6 app."""

from __future__ import annotations

import os

os.environ.setdefault("RECSYS_CONFIG", "configs/full.yaml")
os.environ.setdefault("RECSYS_RUN_NAME", "{DEFAULT_RUN_NAME}")
os.environ.setdefault("RECSYS_HF_REPO_ID", "{MODEL_REPO_ID}")

from space.app import main

if __name__ == "__main__":
    main()
'''

SPACE_REQUIREMENTS_TXT = """gradio==6.33.0
plotly>=5.24
faiss-cpu>=1.8
lightgbm>=4.5
pandas>=2.2
pyarrow>=16.0
numpy>=1.26
pillow>=10.0
pydantic>=2.7,<3
pyyaml>=6.0
huggingface-hub>=0.25
torch>=2.4
transformers>=4.49
sentencepiece>=0.2
protobuf>=4.25
"""

SPACE_REQUIRED_FILES: tuple[str, ...] = (
    "configs/full.yaml",
    "space/app.py",
    "space/theme.css",
    "src/__init__.py",
    "src/contracts.py",
    "src/data/__init__.py",
    "src/data/ptbr_generator.py",
    "src/reranker/__init__.py",
    "src/reranker/features.py",
    "src/serving/__init__.py",
    "src/serving/outfit.py",
    "src/serving/pipeline.py",
    "src/serving/query_grounding.py",
)


def stage_space_bundle(repo_root: Path, staging_dir: Path) -> list[str]:
    """Assemble a minimal, self-contained Gradio Space directory into ``staging_dir``."""
    repo_root = Path(repo_root).resolve()
    staging_dir = Path(staging_dir).resolve()
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)

    (staging_dir / "README.md").write_text(SPACE_README_TEXT, encoding="utf-8")
    (staging_dir / "app.py").write_text(SPACE_APP_ENTRYPOINT, encoding="utf-8")
    (staging_dir / "requirements.txt").write_text(SPACE_REQUIREMENTS_TXT, encoding="utf-8")

    created_rel: list[str] = ["README.md", "app.py", "requirements.txt"]

    # Ensure space/__init__.py exists so `from space.app import main` works cleanly.
    space_init_src = repo_root / "space" / "__init__.py"
    space_init_dst = staging_dir / "space" / "__init__.py"
    space_init_dst.parent.mkdir(parents=True, exist_ok=True)
    if space_init_src.exists():
        shutil.copy2(space_init_src, space_init_dst)
    else:
        space_init_dst.write_text('"""VibeRank Gradio Space package."""\n', encoding="utf-8")
    created_rel.append("space/__init__.py")

    for rel_path in SPACE_REQUIRED_FILES:
        src = repo_root / rel_path
        if not src.is_file():
            raise FileNotFoundError(f"Required Space file missing: {src}")
        dst = staging_dir / rel_path
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        created_rel.append(rel_path)

    return sorted(created_rel)


def _resolve_hf_token(explicit_token: str | None) -> str:
    from huggingface_hub import HfApi, get_token

    token = explicit_token or os.environ.get("HF_TOKEN") or get_token()
    if not token:
        raise RuntimeError(
            "HF_TOKEN not found. Pass --token hf_..., set HF_TOKEN env var, "
            "or run `hf auth login` with a Write token."
        )
    info = HfApi(token=token).whoami()
    role = info.get("auth", {}).get("accessToken", {}).get("role", "unknown")
    if role == "read":
        raise RuntimeError("HF_TOKEN has read-only role; a Write token is required to deploy.")
    print(f"Authenticated with HF Hub as '{info.get('name')}' (role={role}).")
    return token


def deploy(
    repo_root: Path,
    model_repo_id: str = MODEL_REPO_ID,
    space_repo_id: str = SPACE_REPO_ID,
    sdk: Literal["static", "gradio"] = "static",
    source: Literal["hf", "local", "tiny"] = "hf",
    dry_run: bool = False,
    skip_model_card: bool = False,
    skip_space: bool = False,
    staging_dir: Path | None = None,
    token: str | None = None,
    artifacts_dir: Path | None = None,
) -> None:
    """Publish ``MODEL_CARD.md`` and/or the staged Space (Static by default) to Hugging Face Hub."""
    temp_ctx: tempfile.TemporaryDirectory[str] | None = None
    if staging_dir is None:
        temp_ctx = tempfile.TemporaryDirectory(prefix="viberank_space_")
        active_staging = Path(temp_ctx.name)
    else:
        active_staging = Path(staging_dir)

    try:
        if not skip_space:
            if sdk == "static":
                summary = build_static_space(
                    repo_root=repo_root,
                    output_dir=active_staging,
                    source=source,
                    model_repo_id=model_repo_id,
                    artifacts_dir=artifacts_dir,
                )
                print(
                    f"Staged FREE Static Space ({summary['num_items']} items, "
                    f"{summary['num_thumbs']} thumbs, {summary['total_kb']} KB) at {active_staging}"
                )
            else:
                manifest = stage_space_bundle(repo_root=repo_root, staging_dir=active_staging)
                total_bytes = sum((active_staging / rel).stat().st_size for rel in manifest)
                print(
                    f"Staged Gradio Space bundle ({len(manifest)} files, "
                    f"{total_bytes / 1024:.1f} KB) at {active_staging}"
                )

        if dry_run:
            print("[dry-run] Skipping Hugging Face Hub uploads.")
            return

        from huggingface_hub import HfApi

        resolved_token = _resolve_hf_token(token)
        api = HfApi(token=resolved_token)

        if not skip_model_card:
            card_path = repo_root / "MODEL_CARD.md"
            if not card_path.is_file():
                raise FileNotFoundError(f"MODEL_CARD.md not found at {card_path}")
            api.create_repo(repo_id=model_repo_id, repo_type="model", exist_ok=True)
            api.upload_file(
                path_or_fileobj=str(card_path),
                path_in_repo="README.md",
                repo_id=model_repo_id,
                repo_type="model",
                commit_message="Update MODEL_CARD.md with full-catalog benchmark and analysis",
            )
            print(f"Updated Model Card: https://huggingface.co/{model_repo_id}")

        if not skip_space:
            try:
                api.create_repo(
                    repo_id=space_repo_id,
                    repo_type="space",
                    space_sdk=sdk,
                    exist_ok=True,
                )
                api.upload_folder(
                    folder_path=str(active_staging),
                    repo_id=space_repo_id,
                    repo_type="space",
                    delete_patterns=["*"],
                    commit_message=f"Deploy VibeRank {sdk} Space",
                )
            except Exception as exc:
                print(
                    f"ERROR deploying HF Space '{space_repo_id}' (sdk={sdk}): {exc}\n"
                    "If using a fine-grained HF token, ensure it has 'Write' permission on "
                    "Spaces / repositories."
                )
                raise
            print(f"Deployed HF Space: https://huggingface.co/spaces/{space_repo_id}")
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Deploy VibeRank Model Card and HF Space (free Static by default)."
    )
    parser.add_argument("--sdk", choices=("static", "gradio"), default="static")
    parser.add_argument("--source", choices=("hf", "local", "tiny"), default="hf")
    parser.add_argument(
        "--artifacts-dir", type=Path, default=None, help="Optional local snapshot dir."
    )
    parser.add_argument("--dry-run", action="store_true", help="Stage bundle without uploading.")
    parser.add_argument("--skip-model-card", action="store_true", help="Skip MODEL_CARD.md upload.")
    parser.add_argument("--skip-space", action="store_true", help="Skip Space upload.")
    parser.add_argument("--staging-dir", type=Path, default=None, help="Optional staging dir.")
    parser.add_argument("--model-repo-id", type=str, default=MODEL_REPO_ID)
    parser.add_argument("--space-repo-id", type=str, default=SPACE_REPO_ID)
    parser.add_argument("--token", type=str, default=None, help="Explicit HF write token.")
    args = parser.parse_args(argv)

    repo_root = Path(__file__).resolve().parents[1]
    deploy(
        repo_root=repo_root,
        model_repo_id=args.model_repo_id,
        space_repo_id=args.space_repo_id,
        sdk=args.sdk,
        source=args.source,
        dry_run=args.dry_run,
        skip_model_card=args.skip_model_card,
        skip_space=args.skip_space,
        staging_dir=args.staging_dir,
        token=args.token,
        artifacts_dir=args.artifacts_dir,
    )


if __name__ == "__main__":
    main()
