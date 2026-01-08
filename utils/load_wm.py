#!/usr/bin/env python3
"""
Utilities for loading world model checkpoints.

This module provides functions to load trained world models from checkpoints,
handling ts_args configuration and model instantiation.
"""

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

# Add parent directory to path to import world model
sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    from world_model import WorldModel
except ImportError:
    # Fallback: try importing directly
    from mywm.world_model import WorldModel


def create_ts_args(
    input_len: int = 336,
    pred_len: int = 24,  # Default to 24 as requested
    d_model: int = 512,
    n_heads: int = 8,
    e_layers: int = 2,
    d_layers: int = 1,
    d_ff: int = 2048,
    dropout: float = 0.1,
    head_dropout: float = 0.1,
    patch_len: int = 12,
    stride: int = 12,
    time_steps: int = 1000,
    scheduler: str = "cosine",
    task_name: str = "finetune",
    use_norm: int = 1,
    label_len: int = 0,  # Default to 0 (same as finetune_wm.py)
    device: str = "cuda",
):
    """Create ts_args namespace for WorldModel initialization."""
    args = SimpleNamespace()
    args.input_len = input_len
    args.pred_len = pred_len
    args.d_model = d_model
    args.n_heads = n_heads
    args.e_layers = e_layers
    args.d_layers = d_layers
    args.d_ff = d_ff
    args.dropout = dropout
    args.head_dropout = head_dropout
    args.patch_len = patch_len
    args.stride = stride
    args.time_steps = time_steps
    args.scheduler = scheduler
    args.task_name = task_name
    args.use_norm = use_norm
    args.device = device
    args.label_len = label_len
    return args


def load_ts_args_from_checkpoint(checkpoint: dict, device: str = "cuda"):
    """Load ts_args from checkpoint dictionary (aligned with finetune_wm.py save_ts_args)."""
    if "ts_args" in checkpoint:
        ts_args_dict = checkpoint["ts_args"]
        # Recreate ts_args from saved dictionary
        # Note: save_ts_args in finetune_wm.py does NOT save label_len, so use default 0
        ts_args = create_ts_args(
            input_len=ts_args_dict["input_len"],
            pred_len=ts_args_dict["pred_len"],
            d_model=ts_args_dict.get("d_model", 512),
            n_heads=ts_args_dict.get("n_heads", 8),
            e_layers=ts_args_dict.get("e_layers", 2),
            d_layers=ts_args_dict.get("d_layers", 1),
            d_ff=ts_args_dict.get("d_ff", 2048),
            dropout=ts_args_dict.get("dropout", 0.1),
            head_dropout=ts_args_dict.get("head_dropout", 0.1),
            patch_len=ts_args_dict.get("patch_len", 12),
            stride=ts_args_dict.get("stride", 12),
            time_steps=ts_args_dict.get("time_steps", 1000),
            scheduler=ts_args_dict.get("scheduler", "cosine"),
            task_name=ts_args_dict.get("task_name", "finetune"),
            use_norm=ts_args_dict.get("use_norm", 1),
            label_len=ts_args_dict.get("label_len", 24),  # Default to 0 if not saved
            device=device,
        )
        return ts_args
    return None


def load_world_model(checkpoint_path: str, pred_len: int = 24, device: str = "cuda"):
    """
    Load trained world model from checkpoint.

    Args:
        checkpoint_path: Path to the checkpoint file
        pred_len: Prediction length (default: 24)
        device: Device to load the model on (default: "cuda")

    Returns:
        wm: Loaded WorldModel instance
        ts_args: Configuration arguments
    """
    print(f"Loading world model from: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # Extract model state dict
    if "world_model" in checkpoint:
        state_dict = checkpoint["world_model"]
    else:
        # If checkpoint is just the state dict
        state_dict = checkpoint

    # Try to load ts_args from checkpoint
    ts_args = load_ts_args_from_checkpoint(checkpoint, device)

    # Try to load dimensions from checkpoint (same keys as finetune_wm.py)
    metadata_dim = checkpoint.get("metadata_dim", None)
    cgm_dim = checkpoint.get("cgm_dim", None)
    action_dim = checkpoint.get("action_dim", None)
    pred_dim = checkpoint.get("pred_dim", None)

    # If ts_args not found in checkpoint, create from provided/default values
    if ts_args is None:
        print("Warning: ts_args not found in checkpoint, using default values")
        # Use pred_dim from dataset or provided pred_len
        if pred_dim is not None:
            pred_len = pred_dim
        else:
            pred_len = pred_len  # use provided default

        # Infer input_len from cgm_dim if available, otherwise use default
        if cgm_dim is not None:
            input_len = cgm_dim
        else:
            input_len = 336  # default

        ts_args = create_ts_args(
            input_len=input_len,
            pred_len=pred_len,
            device=device,
            task_name="finetune",
            label_len=0,  # Default to 0 (same as finetune_wm.py)
        )
    else:
        print("Successfully loaded ts_args from checkpoint")

    # Validate dimensions are available
    if metadata_dim is None or cgm_dim is None or action_dim is None:
        raise ValueError(
            f"Missing required dimensions in checkpoint. Please ensure checkpoint contains "
            f"'metadata_dim', 'cgm_dim', 'action_dim'. "
            f"Found: metadata_dim={metadata_dim}, cgm_dim={cgm_dim}, action_dim={action_dim}"
        )

    # Create model with same architecture as training (same as finetune_wm.py)
    wm = WorldModel(
        metadata_dim=metadata_dim,
        cgm_dim=cgm_dim,
        action_dim=action_dim,
        ts_args=ts_args,
    ).to(device)

    # Load state dict
    wm.load_state_dict(state_dict)
    wm.eval()

    print(f"World model loaded with {sum(p.numel() for p in wm.parameters()):,} parameters")
    print(f"Model config: input_len={ts_args.input_len}, pred_len={ts_args.pred_len}, "
          f"label_len={ts_args.label_len}, cgm_dim={cgm_dim}")

    return wm, ts_args