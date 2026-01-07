#!/usr/bin/env python3
"""
Test script for World Model inference and visualization (new version).

This script loads a trained world model, samples data from the dataset,
performs multi-step inference to predict future CGM values, and visualizes the results.

The model predicts the next pred_dim time steps given:
- Past cgm_dim time steps of CGM values
- Current action (optional, ignored in new version)

Usage:
    python test_wm_2.py \
        --data encoded_data/dataset_2.pt \
        --checkpoint checkpoints/wm_final.pt \
        --output-dir logs \
        --num-samples 3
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
from tensordict import TensorDict

# Add parent directory to path to import PWM utilities
sys.path.insert(0, str(Path(__file__).parent.parent))

# Import mywm modules
try:
    from world_model import WorldModel
except ImportError:
    # Fallback: try importing as module
    from mywm.world_model import WorldModel

# Import data scaler for normalization
try:
    from utils.tools import CGMDataScaler
except ImportError:
    # Fallback: try importing from current directory
    try:
        sys.path.insert(0, str(Path(__file__).parent))
        from utils.tools import CGMDataScaler
    except ImportError:
        # Last fallback: try from parent directory
        sys.path.insert(0, str(Path(__file__).parent.parent))
        from utils.tools import CGMDataScaler


def load_dataset(path: str):
    """Load preprocessed dataset."""
    print(f"Loading dataset from: {path}")
    dataset = torch.load(path, weights_only=False)
    print(f"Dataset keys: {list(dataset.keys())}")
    if isinstance(dataset, TensorDict):
        metadata = dataset["metadata"]
        cgm = dataset["cgm"]
        action = dataset["action"]
        pred = dataset["pred"]
    else:
        metadata = dataset["metadata"]
        cgm = dataset["cgm"]
        action = dataset["action"]
        pred = dataset["pred"]
    
    print(f"Shapes: metadata={metadata.shape}, cgm={cgm.shape}, action={action.shape}, pred={pred.shape}")
    return metadata, cgm, action, pred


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
    return args


def load_ts_args_from_checkpoint(checkpoint: dict, device: str = "cuda"):
    """Load ts_args from checkpoint dictionary."""
    if "ts_args" in checkpoint:
        ts_args_dict = checkpoint["ts_args"]
        # Recreate ts_args from saved dictionary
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
    """Load trained world model from checkpoint."""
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
    
    # Try to load dimensions from checkpoint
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
        )
    else:
        print("Successfully loaded ts_args from checkpoint")
    
    # Validate dimensions are available
    if metadata_dim is None or cgm_dim is None or action_dim is None:
        raise ValueError(
            f"Missing required dimensions. Please provide metadata_dim, cgm_dim, action_dim. "
            f"Got: metadata_dim={metadata_dim}, cgm_dim={cgm_dim}, action_dim={action_dim}"
        )
    
    # Create model with same architecture as training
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
    print(f"Model config: input_len={ts_args.input_len}, pred_len={ts_args.pred_len}, cgm_dim={cgm_dim}")
    
    return wm, ts_args


def _prepare_cgm_input(x: torch.Tensor) -> torch.Tensor:
    """Prepare CGM input for encoding."""
    if len(x.shape) == 2:
        a, b = x.shape
        x = x.reshape(a, b, 1)
    elif len(x.shape) == 3:
        a, b, c = x.shape
        x = x.reshape(a*b, c, 1)
    return x  # (batch_size, cgm_dim, 1) or (batch_size * num_features, cgm_dim, 1)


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
        cgm: (cgm_dim,) or (batch_size, cgm_dim) - past CGM values
        action: (action_dim,) or (horizon, action_dim) - actions
        pred_len: prediction length
        horizon: number of steps to predict
        batch_size: batch size for prediction
    
    Returns:
        pred_cgm: (horizon, pred_len) - predicted CGM values
        zs: (horizon+1, ...) - latent states
    """
    device = cgm.device
    
    # Ensure inputs are 2D for batch processing
    if cgm.ndim == 1:
        cgm = cgm.unsqueeze(0)  # (1, cgm_dim)
    
    # Prepare CGM input
    cgm_input = _prepare_cgm_input(cgm)  # (1, cgm_dim, 1)
    
    # Encode initial observation
    z = wm.encode(None, cgm_input)  # (1 * num_features, seq_len, d_model)
    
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
        
        # Dynamics prediction (action is ignored in new version)
        z_next = wm.next(z, act_t)  # (1 * num_features, seq_len, d_model)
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
    parser = argparse.ArgumentParser(description="Test World Model inference and visualization (new version)")
    parser.add_argument("--data", required=True, help="Path to preprocessed dataset .pt file")
    parser.add_argument("--checkpoint", required=True, help="Path to trained world model checkpoint")
    parser.add_argument("--output-dir", default="logs", help="Output directory for visualizations")
    parser.add_argument("--num-samples", type=int, default=3, help="Number of episodes to sample and visualize")
    parser.add_argument("--device", default="cuda", help="Device (cuda/cpu)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sampling")
    parser.add_argument("--horizon", type=int, default=1, help="Number of steps to predict")
    parser.add_argument("--input-len", type=int, default=None, help="Input sequence length (default: infer from cgm_dim)")
    parser.add_argument("--pred-len", type=int, default=None, help="Prediction length (default: infer from dataset)")
    
    args = parser.parse_args()
    
    # Set random seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    # Setup device
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load dataset
    metadata, cgm, action, pred = load_dataset(args.data)
    
    # Infer dimensions - handle both 3D and 4D shapes
    N, _, metadata_dim = metadata.shape
    
    # Handle cgm: could be (N, T, cgm_dim) or (N, T, cgm_dim, 1)
    if cgm.ndim == 4:
        _, _, cgm_dim, _ = cgm.shape
        # Squeeze last dimension for easier handling
        cgm = cgm.squeeze(-1)  # (N, T, cgm_dim)
    else:
        _, _, cgm_dim = cgm.shape
    
    # Handle action: (N, T, act_dim)
    _, _, act_dim = action.shape
    
    # Handle pred: could be (N, T, pred_dim) or (N, T, pred_dim, 1)
    if pred.ndim == 4:
        _, _, pred_dim, _ = pred.shape
        # Squeeze last dimension for easier handling
        pred = pred.squeeze(-1)  # (N, T, pred_dim)
    else:
        _, _, pred_dim = pred.shape
    
    print(f"Dataset: {N} episodes")
    print(f"Dimensions: metadata={metadata_dim}, cgm={cgm_dim}, action={act_dim}, pred={pred_dim}")
    
    # Load world model
    # Dimensions can be loaded from checkpoint if available
    wm, ts_args = load_world_model_from_checkpoint(
        checkpoint_path=args.checkpoint,
        metadata_dim=metadata_dim,
        cgm_dim=cgm_dim,
        action_dim=act_dim,
        pred_dim=pred_dim,
        device=device,
        input_len=args.input_len,
        pred_len=args.pred_len,
    )
    
    # Use pred_len from ts_args
    pred_len = ts_args.pred_len
    
    # Initialize data scaler for normalization (same as training)
    scaler = CGMDataScaler()
    print("Initialized CGMDataScaler for data normalization")
    
    # Sample random episodes
    num_samples = min(args.num_samples, N)
    sample_indices = torch.randperm(N)[:num_samples].tolist()
    
    print(f"\nSampling {num_samples} episodes: {sample_indices}")
    print("=" * 80)
    
    # Process each sampled episode
    for i, episode_idx in enumerate(sample_indices):
        print(f"\nProcessing episode {episode_idx} ({i+1}/{num_samples})...")
        
        # Extract episode data
        metadata_ep = metadata[episode_idx].to(device)
        cgm_ep = cgm[episode_idx].to(device)
        action_ep = action[episode_idx].to(device)
        pred_ep = pred[episode_idx].to(device)
        
        # Use default time step index 1
        t = 1
        
        # Extract current observation at time step 1:
        # - cgm[1] is past cgm_dim time steps of CGM values (shape: cgm_dim)
        # - action[1] is current action
        # - pred[1] is ground truth prediction for next pred_dim time steps
        
        # Get past CGM values: cgm[1] already contains past cgm_dim time steps
        # Note: Dataset data is already normalized if scale=True was used during training
        cgm_past = cgm_ep[t]  # (cgm_dim,) - already normalized
        
        # Get current action
        action_curr = action_ep[t]  # (action_dim,)
        pred_gt = pred_ep[t]  # (pred_dim,) - already normalized
        
        # Debug output
        print(f"  [DEBUG] Data dimensions:")
        print(f"    cgm_past: {cgm_past.shape}")
        print(f"    action_curr: {action_curr.shape}")
        print(f"    pred_gt: {pred_gt.shape}")
        
        # Perform inference with normalized input (dataset is already normalized)
        with torch.no_grad():
            pred_pred_scaled, zs = predict_with_world_model(
                wm=wm,
                cgm=cgm_past,
                action=action_curr,
                pred_len=pred_len,
                horizon=args.horizon,
                batch_size=1,
            )
        
        # Denormalize prediction output (inverse transform)
        # pred_pred_scaled: (horizon, pred_len) or (pred_len,)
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
        
        # Also denormalize ground truth for fair comparison and visualization
        pred_gt_np = pred_gt.cpu().numpy().reshape(-1, 1)  # (pred_dim, 1)
        pred_gt_denorm = scaler.inverse_transform(pred_gt_np)  # (pred_dim, 1)
        pred_gt_denorm = torch.from_numpy(pred_gt_denorm).squeeze(-1)  # (pred_dim,)
        
        # Debug: Output inference results dimensions
        print(f"  [DEBUG] Inference results dimensions:")
        print(f"    pred_pred: {pred_pred.shape}")
        print(f"    zs: {len(zs)} latent states")
        
        # Calculate MSE for each prediction dimension (using denormalized values)
        # Use first horizon step for comparison
        pred_pred_first = pred_pred[0] if pred_pred.ndim > 1 else pred_pred  # (pred_len,)
        min_len = min(pred_dim, pred_len)
        
        mse_per_dim = []
        for dim in range(min_len):
            # Only compare where ground truth is valid (not padding)
            # Note: pred_gt_denorm is already denormalized
            if pred_gt_denorm[dim] != -1.0 and torch.isfinite(pred_gt_denorm[dim]) and torch.isfinite(pred_pred_first[dim]):
                mse = ((pred_pred_first[dim] - pred_gt_denorm[dim]) ** 2).item()
                mse_per_dim.append(mse)
            else:
                mse_per_dim.append(float('nan'))
        
        print(f"  MSE per dimension (denormalized): {[f'{m:.4f}' if not np.isnan(m) else 'N/A' for m in mse_per_dim[:10]]}...")
        print(f"  Average MSE (denormalized): {np.nanmean(mse_per_dim):.4f}")
        
        # Denormalize CGM past for visualization (dataset is already normalized)
        cgm_past_np = cgm_past.cpu().numpy().reshape(-1, 1)  # (cgm_dim, 1)
        cgm_past_denorm = scaler.inverse_transform(cgm_past_np)  # (cgm_dim, 1)
        cgm_past_denorm = torch.from_numpy(cgm_past_denorm).squeeze(-1)  # (cgm_dim,)
        
        # Visualize with denormalized values (original scale)
        save_path = os.path.join(args.output_dir, f"episode_{episode_idx}_prediction.png")
        visualize_predictions(
            cgm=cgm_past_denorm,
            pred_gt=pred_gt_denorm,
            pred_pred=pred_pred,
            save_path=save_path,
            episode_idx=episode_idx,
            horizon=args.horizon,
        )
    
    print("\n" + "=" * 80)
    print(f"Visualization complete! Results saved to: {args.output_dir}")


if __name__ == "__main__":
    main()

