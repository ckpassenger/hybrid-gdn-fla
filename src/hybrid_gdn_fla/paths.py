"""Portable repository path, dataset, checkpoint, and accelerator resolution (`CUDA` / `MPS` / `CPU`).

Contains zero machine-specific hardcoded paths; every path resolves relative to the repository root or standard
environment variables (`HYBRID_DEVICE`, `HYBRID_DATA_DIR`, `HYBRID_QWEN35_4B_DIR`, `HYBRID_QWEN35_9B_DIR`, `HF_HOME`).
"""
from __future__ import annotations

import os
from pathlib import Path
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("HYBRID_DATA_DIR", str(REPO_ROOT / "data")))
RESULTS_DIR = Path(os.environ.get("HYBRID_RESULTS_DIR", str(REPO_ROOT / "results")))
MODELS_DIR = Path(os.environ.get("HYBRID_MODELS_DIR", str(DATA_DIR / "models")))


def get_device(preferred: str | None = None) -> torch.device:
    """Selects best available PyTorch accelerator (`preferred` -> `HYBRID_DEVICE` -> `cuda` -> `mps` -> `cpu`)."""
    req = (preferred or os.environ.get("HYBRID_DEVICE", "auto")).strip().lower()
    if req and req != "auto":
        if req == "cuda" and not torch.cuda.is_available():
            return torch.device("cpu")
        if req == "mps" and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            return torch.device("cpu")
        return torch.device(req)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_qwen35_dir(scale: str = "4B") -> Path:
    """Resolves local `Qwen/Qwen3.5-{4B,9B}` snapshot directory before falling back to resumable download."""
    scale_u = scale.upper()
    if scale_u not in ("4B", "9B"):
        raise ValueError(f"Unsupported Qwen3.5 scale={scale!r}; expected '4B' or '9B'.")

    env_key = f"HYBRID_QWEN35_{scale_u}_DIR"
    if os.environ.get(env_key):
        p = Path(os.environ[env_key]).expanduser().resolve()
        if p.exists():
            return p

    slug = f"qwen3_5_{scale_u.lower()}_cache"
    candidates = [
        MODELS_DIR / slug,
        MODELS_DIR / f"Qwen3.5-{scale_u}",
        REPO_ROOT.parent / "hybrid_9page_experiments" / slug,
    ]
    hf_home = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface")))
    hf_snapshots = hf_home / "hub" / f"models--Qwen--Qwen3.5-{scale_u}" / "snapshots"
    if hf_snapshots.exists():
        snaps = sorted(hf_snapshots.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True)
        candidates.extend(snaps)

    for cand in candidates:
        if (cand / "config.json").exists() and (cand / "model.safetensors.index.json").exists():
            return cand
    return MODELS_DIR / slug
