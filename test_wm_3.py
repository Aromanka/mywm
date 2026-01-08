#!/usr/bin/env python3
"""
Test script for World Model inference and visualization (aligned with finetune_wm.py).

This script loads a trained world model from finetune_wm.py, uses Dataset_WM to load data 
(same as training), performs multi-step inference to predict future CGM values, and 
visualizes the results.

Usage:
    python test_wm_3.py \
        --data encoded_data/dataset_2.pt \
        --checkpoint checkpoints/finetune/wm_final.pt \
        --output-dir logs \
        --num-samples 3 \
        --horizon 1
"""

import argparse
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for server environments
import matplotlib.pyplot as plt
import numpy as np
from torch.utils.data import DataLoader

# Add parent directory to path to import PWM utilities
sys.path.insert(0, str(Path(__file__).parent.parent))

# Import mywm modules (same as finetune_wm.py)
try:
    from mywm.world_model import WorldModel
except ImportError:
    # Fallback: try importing directly
    from world_model import WorldModel

# Import Dataset_WM and tools (same as finetune_wm.py)
from utils.dataloader import Dataset_WM
from utils.tools import CGMDataScaler


def create_ts_args(
    input_len: int = 336,
    pred_len: int = 96,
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


def load_world_model_from_checkpoint(
    checkpoint_path: str,
    metadata_dim: int = None,
    cgm_dim: int = None,
    action_dim: int = None,
    pred_dim: int = None,
    device: str = "cuda",
    input_len: int = None,
    pred_len: int = None,
):
    """Load trained world model from checkpoint (aligned with finetune_wm.py)."""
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
    if metadata_dim is None and "metadata_dim" in checkpoint:
        metadata_dim = checkpoint["metadata_dim"]
    if cgm_dim is None and "cgm_dim" in checkpoint:
        cgm_dim = checkpoint["cgm_dim"]
    if action_dim is None and "action_dim" in checkpoint:
        action_dim = checkpoint["action_dim"]
    if pred_dim is None and "pred_dim" in checkpoint:
        pred_dim = checkpoint["pred_dim"]
    
    # If ts_args not found in checkpoint, create from provided/default values
    if ts_args is None:
        print("Warning: ts_args not found in checkpoint, using provided/default values")
        # Use pred_dim from dataset or provided pred_len
        if pred_len is None:
            if pred_dim is not None:
                pred_len = pred_dim
            else:
                pred_len = 96  # default
        
        # Infer input_len from cgm_dim if not provided
        if input_len is None:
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
            f"Missing required dimensions. Please provide metadata_dim, cgm_dim, action_dim. "
            f"Got: metadata_dim={metadata_dim}, cgm_dim={cgm_dim}, action_dim={action_dim}"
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


def _prepare_cgm_input(x: torch.Tensor) -> torch.Tensor:
    """
    Prepare CGM input for encoding.
    
    Args:
        x: (cgm_len,) or (batch_size, cgm_len) or (batch_size, cgm_len, 2)
           If 2D with shape (batch_size, cgm_len), assumes only CGM feature
           If 3D with shape (batch_size, cgm_len, 2), extracts CGM feature (index 0)
    
    Returns:
        x: (batch_size, cgm_len, 1) - CGM feature only
    """
    if len(x.shape) == 1:
        x = x.unsqueeze(0)  # (1, cgm_len)
    
    if len(x.shape) == 2:
        # (batch_size, cgm_len) - add feature dimension
        x = x.unsqueeze(-1)  # (batch_size, cgm_len, 1)
    elif len(x.shape) == 3:
        # (batch_size, cgm_len, 2) - extract CGM feature (index 0)
        x = x[:, :, 0:1]  # (batch_size, cgm_len, 1)
    
    return x


def predict_with_world_model(
    wm: WorldModel,
    cgm: torch.Tensor,
    action: torch.Tensor,
    pred_len: int,
    horizon: int = 1,
    batch_size: int = 1,
):
    """
    Perform multi-step inference with world model to predict future CGM values.
    
    Args:
        wm: WorldModel instance
        cgm: (cgm_len,) or (batch_size, cgm_len) or (batch_size, cgm_len, 2) - past CGM values
        action: (action_dim,) or (horizon, action_dim) - actions
        pred_len: prediction length (pred_dim from ts_args)
        horizon: number of steps to predict
        batch_size: batch size for prediction
    
    Returns:
        pred_cgm: (horizon, pred_len) or (pred_len,) if horizon=1 - predicted CGM values
        zs: (horizon+1, ...) - latent states
    """
    device = cgm.device
    
    # Prepare CGM input - handle both (cgm_len,) and (cgm_len, 2) formats
    cgm_input = _prepare_cgm_input(cgm)  # (batch_size, cgm_len, 1)
    
    if cgm_input.shape[0] != batch_size:
        # Reshape if needed
        if cgm_input.shape[0] == 1 and batch_size > 1:
            cgm_input = cgm_input.repeat(batch_size, 1, 1)
        elif cgm_input.shape[0] > 1 and batch_size == 1:
            cgm_input = cgm_input[:1]
    
    # Encode initial observation
    z = wm.encode(None, cgm_input)  # (batch_size * num_features, seq_len, d_model)
    
    # Handle action - if single action, repeat for horizon
    if action.ndim == 1:
        if horizon > 1:
            # Repeat action for horizon steps
            action = action.unsqueeze(0).repeat(horizon, 1)  # (horizon, action_dim)
        else:
            action = action.unsqueeze(0)  # (1, action_dim)
    
    # Rollout latent states
    zs = [z]
    for t in range(horizon):
        # Get action for this step
        if action.ndim == 2 and action.shape[0] > 1:
            act_t = action[t:t+1]  # (1, action_dim)
        else:
            act_t = action  # (1, action_dim)
        
        # Dynamics prediction
        z_next = wm.next(z, act_t)  # (batch_size * num_features, seq_len, d_model)
        zs.append(z_next)
        z = z_next
    
    # Predict CGM values for each step
    pred_cgm_list = []
    for t in range(horizon):
        z_t = zs[t]
        if action.ndim == 2 and action.shape[0] > 1:
            act_t = action[t:t+1]
        else:
            act_t = action
        
        # Predict future CGM values
        print(f"z_t shape: {z_t.shape}")
        print(f"act_t shape: {act_t.shape}")
        print(f"batch_size: {batch_size}")
        pred_t = wm.predict(z_t, act_t, batch_size)  # (batch_size, pred_len, n_vars)
        # Extract last pred_len time steps and squeeze last dimension
        # If n_vars=1, squeeze(-1) works; otherwise take first feature
        if pred_t.shape[-1] == 1:
            pred_t = pred_t[:, -pred_len:, :].squeeze(-1)  # (batch_size, pred_len)
        else:
            pred_t = pred_t[:, -pred_len:, 0]  # (batch_size, pred_len) - take first feature
        pred_cgm_list.append(pred_t)
    
    pred_cgm = torch.stack(pred_cgm_list, dim=0)  # (horizon, batch_size, pred_len)
    
    # Remove batch dimension if batch_size=1
    if batch_size == 1:
        pred_cgm = pred_cgm.squeeze(1)  # (horizon, pred_len)
        if horizon == 1:
            pred_cgm = pred_cgm.squeeze(0)  # (pred_len,)
    
    return pred_cgm, zs


def visualize_predictions(
    cgm: torch.Tensor,
    pred_gt: torch.Tensor,
    pred_pred: torch.Tensor,
    save_path: str,
    episode_idx: int = 0,
    horizon: int = 1,
):
    """
    Visualize ground truth and predicted CGM values.
    
    Args:
        cgm: (cgm_dim,) - past CGM values (cgm_dim time steps)
        pred_gt: (horizon, pred_dim) or (pred_dim,) - ground truth predictions
        pred_pred: (horizon, pred_len) or (pred_len,) - model predictions
        save_path: Path to save the figure
        episode_idx: Episode index for title
        horizon: Number of prediction steps
    """
    cgm_dim = cgm.shape[0]
    
    # Handle different shapes
    if pred_gt.ndim == 1:
        pred_gt = pred_gt.unsqueeze(0)  # (1, pred_dim)
    if pred_pred.ndim == 1:
        pred_pred = pred_pred.unsqueeze(0)  # (1, pred_len)
    
    # Use first horizon step for visualization
    pred_gt = pred_gt[0]  # (pred_dim,)
    pred_pred = pred_pred[0]  # (pred_len,)
    
    pred_dim = pred_gt.shape[0]
    pred_len = pred_pred.shape[0]
    
    # Extract CGM values
    if cgm.ndim > 1:
        cgm_values = cgm[:, 0].cpu().numpy()  # (cgm_dim,)
    else:
        cgm_values = cgm.cpu().numpy()  # (cgm_dim,)
    
    # Extract pred_gt values
    if pred_gt.ndim > 1:
        pred_gt_values = pred_gt[:, 0].cpu().numpy()  # (pred_dim,)
    else:
        pred_gt_values = pred_gt.cpu().numpy()  # (pred_dim,)
    
    # Extract pred_pred values
    if pred_pred.ndim > 1:
        pred_pred_values = pred_pred[:, 0].cpu().numpy()  # (pred_len,)
    else:
        pred_pred_values = pred_pred.cpu().numpy()  # (pred_len,)
    
    # Create time steps
    # Past CGM: negative time steps (past)
    time_steps_past = np.arange(-cgm_dim, 0)
    # Future predictions: positive time steps (future)
    # Align pred_gt and pred_pred to same length
    min_len = min(pred_dim, pred_len)
    time_steps_future = np.arange(0, min_len)
    
    # Concatenate past CGM and future GT for continuous red line (真实值)
    time_steps_gt = np.concatenate([time_steps_past, time_steps_future])
    gt_values = np.concatenate([cgm_values, pred_gt_values[:min_len]])
    
    # Create figure
    fig, ax = plt.subplots(1, 1, figsize=(15, 8))
    
    # Plot cgm + pred_gt as red line (真实值)
    ax.plot(time_steps_gt, gt_values, 'r-', label='真实值 (CGM + Pred GT)', linewidth=2, alpha=0.8, marker='o', markersize=5)
    
    # Plot predicted future values as blue dots (预测值)
    ax.plot(time_steps_future, pred_pred_values[:min_len], 'b.', label='预测值 (Pred)', markersize=10, alpha=0.8)
    
    # Add vertical line at t=0 to separate past and future
    ax.axvline(x=0, color='gray', linestyle='--', linewidth=1, alpha=0.5)
    
    ax.set_xlabel('Time Step', fontsize=12)
    ax.set_ylabel('CGM Value', fontsize=12)
    ax.set_title(f'Episode {episode_idx}: CGM Past (真实值) vs Future Predictions (预测值)', fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Saved visualization to: {save_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Test World Model inference and visualization (aligned with finetune_wm.py)")
    parser.add_argument("--data", required=True, help="Path to preprocessed dataset .pt file")
    parser.add_argument("--checkpoint", required=True, help="Path to trained world model checkpoint")
    parser.add_argument("--output-dir", default="logs", help="Output directory for visualizations")
    parser.add_argument("--num-samples", type=int, default=3, help="Number of samples to visualize")
    parser.add_argument("--device", default="cuda", help="Device (cuda/cpu)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sampling")
    parser.add_argument("--horizon", type=int, default=1, help="Number of steps to predict")
    parser.add_argument("--batch-size", type=int, default=1, help="Batch size for Dataset_WM (should be 1 for testing)")
    
    # TimeDART config (same as finetune_wm.py)
    parser.add_argument("--input-len", type=int, default=None, help="Input sequence length (default: infer from checkpoint)")
    parser.add_argument("--pred-len", type=int, default=None, help="Prediction length (default: infer from checkpoint)")
    parser.add_argument("--label-len", type=int, default=0, help="Label length (default: 0, same as finetune_wm.py)")
    
    args = parser.parse_args()
    
    # Set random seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    # Setup device
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load checkpoint first to get ts_args and dimensions
    print(f"Loading checkpoint from: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    
    # Load ts_args from checkpoint
    ts_args = load_ts_args_from_checkpoint(checkpoint, device)
    if ts_args is None:
        # Create ts_args from provided arguments
        if args.input_len is None:
            args.input_len = 336  # default
        if args.pred_len is None:
            args.pred_len = 96  # default
        
        ts_args = create_ts_args(
            input_len=args.input_len,
            pred_len=args.pred_len,
            label_len=args.label_len,
            device=device,
            task_name="finetune",
        )
        print("Warning: ts_args not found in checkpoint, using provided/default values")
    else:
        print("Successfully loaded ts_args from checkpoint")
        # Override label_len if provided via command line
        if args.label_len != 0:
            ts_args.label_len = args.label_len
            print(f"Using label_len={ts_args.label_len} from command line argument")
    
    # Load dimensions from checkpoint (same keys as finetune_wm.py)
    metadata_dim = checkpoint.get("metadata_dim", None)
    cgm_dim = checkpoint.get("cgm_dim", None)
    action_dim = checkpoint.get("action_dim", None)
    pred_dim = checkpoint.get("pred_dim", None)
    
    # Create Dataset_WM (same as finetune_wm.py)
    print("Creating Dataset_WM (finetune mode)...")
    pred_len_for_dataset = ts_args.pred_len + ts_args.label_len
    print(f"Using pred_len={pred_len_for_dataset} for Dataset_WM (pred_len={ts_args.pred_len} + label_len={ts_args.label_len})")
    
    test_dataset = Dataset_WM(
        data_path=args.data,
        mode='finetune',
        batch_size=args.batch_size,
        horizon=args.horizon,
        cgm_len=ts_args.input_len,
        pred_len=pred_len_for_dataset,
        scale=True,  # Same as training
    )
    
    # Infer dimensions from dataset if not in checkpoint
    if metadata_dim is None:
        metadata_dim = test_dataset.metadata.shape[-1]
    if cgm_dim is None:
        cgm_dim = test_dataset.obs.shape[2]
    if action_dim is None:
        action_dim = test_dataset.action.shape[-1]
    if pred_dim is None:
        pred_dim = test_dataset.pred.shape[-2]
    
    print(f"Dimensions: metadata={metadata_dim}, cgm={cgm_dim}, action={action_dim}, pred={pred_dim}")
    print(f"Dataset: {test_dataset.N} episodes, {test_dataset.segments_per_episode} segments per episode")
    
    # Load world model
    wm, _ = load_world_model_from_checkpoint(
        checkpoint_path=args.checkpoint,
        metadata_dim=metadata_dim,
        cgm_dim=cgm_dim,
        action_dim=action_dim,
        pred_dim=pred_dim,
        device=device,
        input_len=ts_args.input_len,
        pred_len=ts_args.pred_len,
    )
    
    # Use pred_len from ts_args (this is pred_dim, not pred_len_for_dataset)
    pred_len = ts_args.pred_len
    
    # Get scaler from dataset (same as training)
    scaler = test_dataset.scaler
    print("Using CGMDataScaler from Dataset_WM (same as training)")
    
    # Create DataLoader
    test_loader = DataLoader(
        test_dataset,
        batch_size=1,  # Always 1 for testing
        shuffle=False,
        num_workers=0,
        pin_memory=True if device.type == 'cuda' else False,
    )
    
    # Sample random batches
    num_samples = min(args.num_samples, len(test_loader))
    sample_indices = torch.randperm(len(test_loader))[:num_samples].tolist()
    
    print(f"\nSampling {num_samples} batches: {sample_indices}")
    print("=" * 80)
    
    # Process each sampled batch
    for i, batch_idx in enumerate(sample_indices):
        print(f"\nProcessing batch {batch_idx} ({i+1}/{num_samples})...")
        
        # Get batch from dataset
        batch = test_dataset[batch_idx]
        metadata_batch, obs_batch, action_batch, pred_batch = batch
        
        # Dataset returns shapes:
        # metadata: (batch, window, metadata_dim)
        # obs: (batch, window, cgm_len, 2) - first feature: CGM, second feature: normalized time
        # action: (batch, window, act_dim)
        # pred: (batch, window, pred_len, 1)
        
        # Use first sample in batch and first time step (t=0) as starting point
        # We'll predict from t=0 to t=horizon
        metadata_0 = metadata_batch[0, 0].to(device)  # (metadata_dim,)
        obs_0 = obs_batch[0, 0].to(device)  # (cgm_len, 2) - CGM + time features
        action_0 = action_batch[0, 0].to(device)  # (act_dim,)
        
        # Ground truth: pred[0, 1] is the prediction target for step 1
        # For horizon=1, we predict from t=0 to t=1
        if args.horizon == 1:
            pred_gt = pred_batch[0, 1].to(device)  # (pred_len, 1)
            pred_gt = pred_gt.squeeze(-1)  # (pred_len,)
        else:
            # For multi-step, use predictions from t=1 to t=horizon+1
            pred_gt = pred_batch[0, 1:args.horizon+1].to(device)  # (horizon, pred_len, 1)
            pred_gt = pred_gt.squeeze(-1)  # (horizon, pred_len)
        
        # Extract CGM feature from obs_0 (index 0)
        cgm_past = obs_0[:, 0]  # (cgm_len,) - CGM feature only
        
        # Debug output
        print(f"  [DEBUG] Data dimensions:")
        print(f"    obs_0: {obs_0.shape} (cgm_len={ts_args.input_len}, 2 features)")
        print(f"    cgm_past: {cgm_past.shape}")
        print(f"    action_0: {action_0.shape}")
        print(f"    pred_gt: {pred_gt.shape}")
        
        # Perform inference with normalized input (dataset is already normalized)
        with torch.no_grad():
            pred_pred_scaled, zs = predict_with_world_model(
                wm=wm,
                cgm=obs_0,  # Pass full obs with both features
                action=action_0,
                pred_len=pred_len,
                horizon=args.horizon,
                batch_size=1,
            )
        
        # pred_pred_scaled is already in normalized scale
        # Denormalize prediction output (inverse transform)
        if pred_pred_scaled.ndim == 1:
            pred_pred_scaled = pred_pred_scaled.unsqueeze(0)  # (1, pred_len)
        
        # Denormalize each horizon step
        pred_pred_list = []
        for h in range(pred_pred_scaled.shape[0]):
            pred_h_scaled = pred_pred_scaled[h].cpu().numpy().reshape(-1, 1)  # (pred_len, 1)
            pred_h = scaler.inverse_transform(pred_h_scaled)  # (pred_len, 1)
            pred_pred_list.append(torch.from_numpy(pred_h).squeeze(-1))  # (pred_len,)
        
        pred_pred = torch.stack(pred_pred_list, dim=0)  # (horizon, pred_len)
        if args.horizon == 1:
            pred_pred = pred_pred.squeeze(0)  # (pred_len,)
        
        # Denormalize ground truth for fair comparison
        if pred_gt.ndim == 1:
            pred_gt_np = pred_gt.cpu().numpy().reshape(-1, 1)  # (pred_len, 1)
            pred_gt_denorm = scaler.inverse_transform(pred_gt_np)  # (pred_len, 1)
            pred_gt_denorm = torch.from_numpy(pred_gt_denorm).squeeze(-1)  # (pred_len,)
        else:
            pred_gt_list = []
            for h in range(pred_gt.shape[0]):
                pred_h_np = pred_gt[h].cpu().numpy().reshape(-1, 1)  # (pred_len, 1)
                pred_h_denorm = scaler.inverse_transform(pred_h_np)  # (pred_len, 1)
                pred_gt_list.append(torch.from_numpy(pred_h_denorm).squeeze(-1))  # (pred_len,)
            pred_gt_denorm = torch.stack(pred_gt_list, dim=0)  # (horizon, pred_len)
        
        # Debug: Output inference results dimensions
        print(f"  [DEBUG] Inference results dimensions:")
        print(f"    pred_pred: {pred_pred.shape}")
        print(f"    pred_gt_denorm: {pred_gt_denorm.shape}")
        print(f"    zs: {len(zs)} latent states")
        
        # Calculate MSE for each prediction dimension (using denormalized values)
        pred_pred_first = pred_pred[0] if pred_pred.ndim > 1 else pred_pred  # (pred_len,)
        pred_gt_first = pred_gt_denorm[0] if pred_gt_denorm.ndim > 1 else pred_gt_denorm  # (pred_len,)
        
        mse_per_dim = []
        for dim in range(min(pred_len, len(pred_gt_first))):
            if torch.isfinite(pred_gt_first[dim]) and torch.isfinite(pred_pred_first[dim]):
                mse = ((pred_pred_first[dim] - pred_gt_first[dim]) ** 2).item()
                mse_per_dim.append(mse)
            else:
                mse_per_dim.append(float('nan'))
        
        print(f"  MSE per dimension (denormalized): {[f'{m:.4f}' if not np.isnan(m) else 'N/A' for m in mse_per_dim[:10]]}...")
        print(f"  Average MSE (denormalized): {np.nanmean(mse_per_dim):.4f}")
        
        # Denormalize CGM past for visualization
        cgm_past_np = cgm_past.cpu().numpy().reshape(-1, 1)  # (cgm_len, 1)
        cgm_past_denorm = scaler.inverse_transform(cgm_past_np)  # (cgm_len, 1)
        cgm_past_denorm = torch.from_numpy(cgm_past_denorm).squeeze(-1)  # (cgm_len,)
        
        # Visualize with denormalized values (original scale)
        save_path = os.path.join(args.output_dir, f"batch_{batch_idx}_prediction.png")
        visualize_predictions(
            cgm=cgm_past_denorm,
            pred_gt=pred_gt_denorm,
            pred_pred=pred_pred,
            save_path=save_path,
            episode_idx=batch_idx,
            horizon=args.horizon,
        )
    
    print("\n" + "=" * 80)
    print(f"Visualization complete! Results saved to: {args.output_dir}")


if __name__ == "__main__":
    main()

"""
python test_wm_3.py \
    --data encoded_data/dataset_3.pt \
    --checkpoint checkpoints/v3/finetune/wm_final.pt \
    --output-dir logs \
    --num-samples 3 \
    --horizon 1
"""