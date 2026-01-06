#!/usr/bin/env python3
"""
Test script for World Model inference and visualization.

This script loads a trained world model, samples data from the dataset,
performs inference to predict CGM values, and visualizes the results.

Usage:
    python test_wm.py \
        --data encoded_data/dataset_2.pt \
        --checkpoint checkpoints/wm_final.pt \
        --output-dir logs \
        --num-samples 3 \
        --horizon 32
"""

import argparse
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for server environments
import matplotlib.pyplot as plt
import numpy as np
from tensordict import TensorDict

# Add parent directory to path to import PWM utilities
sys.path.insert(0, str(Path(__file__).parent.parent))

# Import PWM utilities
from pwm.utils.running_mean_std import RunningMeanStd

# Import mywm modules
# test_wm.py is in mywm directory, so we can import directly
try:
    from world_model import WorldModel
except ImportError:
    # Fallback: try importing as module
    from mywm.world_model import WorldModel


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


def load_world_model(checkpoint_path: str, device: str = "cuda"):
    """Load trained world model from checkpoint."""
    print(f"Loading world model from: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    # Extract model state dict
    if "world_model" in checkpoint:
        state_dict = checkpoint["world_model"]
    else:
        # If checkpoint is just the state dict
        state_dict = checkpoint
    
    # Extract normalization stats if available
    metadata_rms = checkpoint.get("metadata_rms", None)
    cgm_rms = checkpoint.get("cgm_rms", None)
    
    # Extract dimensions from state dict
    # Infer dimensions from encoder input size
    encoder_weight = None
    for key in state_dict.keys():
        if "_encoder.0.weight" in key or "_encoder.0.0.weight" in key:
            encoder_weight = state_dict[key]
            break
    
    if encoder_weight is None:
        raise ValueError("Could not infer model dimensions from checkpoint")
    
    # Encoder input size = metadata_dim + cgm_dim
    encoder_input_dim = encoder_weight.shape[1]
    
    # Infer other dimensions from state dict
    # Find dynamics input size
    dynamics_weight = None
    for key in state_dict.keys():
        if "_dynamics.0.weight" in key or "_dynamics.0.0.weight" in key:
            dynamics_weight = state_dict[key]
            break
    
    if dynamics_weight is None:
        raise ValueError("Could not infer action dimension from checkpoint")
    
    # Dynamics input size = latent_dim + action_dim
    latent_dim = None
    for key in state_dict.keys():
        if "_encoder" in key and "weight" in key and len(state_dict[key].shape) == 2:
            # Last encoder layer output is latent_dim
            if "weight" in key and state_dict[key].shape[0] < encoder_input_dim:
                latent_dim = state_dict[key].shape[0]
                break
    
    if latent_dim is None:
        # Try to infer from dynamics
        if dynamics_weight is not None:
            dynamics_input = dynamics_weight.shape[1]
            # Assume action_dim is known or can be inferred
            # For now, we'll need to get it from the dataset
            pass
    
    # Find predict output size (last layer of predict network)
    predict_weight = None
    predict_keys = [k for k in state_dict.keys() if "_predict" in k and "weight" in k and len(state_dict[k].shape) == 2]
    if predict_keys:
        # Find the last layer (highest index or the one with smallest output size)
        # Usually the last layer has the smallest output size (pred_dim)
        predict_keys_sorted = sorted(predict_keys, key=lambda k: state_dict[k].shape[0])
        predict_weight = state_dict[predict_keys_sorted[0]]
    
    pred_dim = predict_weight.shape[0] if predict_weight is not None else 5
    
    # We'll need to get actual dimensions from the dataset
    # For now, return None and let the caller provide dimensions
    return state_dict, metadata_rms, cgm_rms, pred_dim


def create_world_model_from_checkpoint(
    checkpoint_path: str,
    metadata_dim: int,
    cgm_dim: int,
    action_dim: int,
    pred_dim: int,
    device: str = "cuda",
):
    """Create and load world model from checkpoint."""
    state_dict, metadata_rms, cgm_rms, inferred_pred_dim = load_world_model(checkpoint_path, device)
    
    # Use provided pred_dim or inferred
    if pred_dim is None:
        pred_dim = inferred_pred_dim
    
    # Create model with same architecture as training
    wm = WorldModel(
        metadata_dim=metadata_dim,
        cgm_dim=cgm_dim,
        action_dim=action_dim,
        latent_dim=512,
        predict_dim=pred_dim,
        units=[512, 512, 512],
        encoder_units=[512, 512],
        encoder={"last_layer": "linear", "last_layer_kwargs": {}},
        dynamics={"last_layer": "linear", "last_layer_kwargs": {}},
        predict={"last_layer": "linear", "last_layer_kwargs": {}},
        num_bins=None,
        vmin=None,
        vmax=None,
        multitask=False,
    ).to(device)
    
    # Load state dict
    wm.load_state_dict(state_dict)
    wm.eval()
    
    print(f"World model loaded with {sum(p.numel() for p in wm.parameters()):,} parameters")
    
    return wm, metadata_rms, cgm_rms


def predict_with_world_model(
    wm: WorldModel,
    metadata: torch.Tensor,
    cgm: torch.Tensor,
    action: torch.Tensor,
    metadata_rms: RunningMeanStd = None,
    cgm_rms: RunningMeanStd = None,
    task=None,
):
    """
    Perform inference with world model to predict CGM values.
    
    Args:
        wm: WorldModel instance
        metadata: (T, metadata_dim) - metadata sequence (T = horizon+1)
        cgm: (T, cgm_dim) - CGM sequence (T = horizon+1)
        action: (T, action_dim) - action sequence (action[0] is NaN placeholder)
        metadata_rms: Optional normalization for metadata
        cgm_rms: Optional normalization for cgm
        task: Optional task ID (for multitask)
    
    Returns:
        pred_cgm: (T-1, pred_dim) - predicted CGM values for transitions
        zs: (T, latent_dim) - latent states
    """
    T = metadata.shape[0]  # T = horizon + 1
    device = metadata.device
    
    # Normalize inputs if normalization is available
    if metadata_rms is not None:
        metadata = metadata_rms.normalize(metadata)
    if cgm_rms is not None:
        cgm = cgm_rms.normalize(cgm)
    
    # Encode initial observation
    z = wm.encode(metadata[0:1], cgm[0:1], task=task)  # (1, latent_dim)
    
    # Store latent states
    zs = [z]
    pred_cgm_list = []
    
    # Rollout: T observations means T-1 transitions
    # action[0] is NaN placeholder, so we use action[1:] for transitions
    horizon = T - 1
    
    for t in range(horizon):
        # Get action at time t+1 (skip action[0] which is NaN placeholder)
        action_idx = t + 1
        if action_idx < action.shape[0]:
            a_t = action[action_idx:action_idx+1]  # (1, action_dim)
            # Check if action is NaN (placeholder)
            if torch.isnan(a_t).any():
                # Use zero action if NaN
                a_t = torch.zeros(1, action.shape[1], device=device, dtype=action.dtype)
        else:
            # Use zero action if beyond action sequence
            a_t = torch.zeros(1, action.shape[1], device=device, dtype=action.dtype)
        
        # Predict CGM from current state and action (before transition)
        pred_cgm_t = wm.predict(z, a_t, task=task)  # (1, pred_dim)
        pred_cgm_list.append(pred_cgm_t)
        
        # Predict next latent state
        z_next = wm.next(z, a_t, task=task)
        
        # Update latent state
        z = z_next
        zs.append(z)
    
    # Concatenate predictions
    pred_cgm = torch.cat(pred_cgm_list, dim=0)  # (horizon, pred_dim) = (T-1, pred_dim)
    zs = torch.cat(zs, dim=0)  # (T, latent_dim)
    
    return pred_cgm, zs


def visualize_predictions(
    metadata: torch.Tensor,
    cgm: torch.Tensor,
    action: torch.Tensor,
    pred_gt: torch.Tensor,
    pred_pred: torch.Tensor,
    save_path: str,
    episode_idx: int = 0,
):
    """
    Visualize ground truth and predicted CGM values.
    
    Args:
        metadata: (T, metadata_dim) - metadata (T = horizon+1)
        cgm: (T, cgm_dim) - ground truth CGM (T = horizon+1)
        action: (T, action_dim) - actions
        pred_gt: (H, pred_dim) - ground truth predictions (H = horizon, no placeholder)
        pred_pred: (H, pred_dim) - model predictions (H = horizon)
        save_path: Path to save the figure
        episode_idx: Episode index for title
    """
    T = cgm.shape[0]  # T = horizon + 1
    H = pred_gt.shape[0]  # H = horizon (number of transitions)
    pred_dim = pred_gt.shape[1]
    
    # Extract CGM values (first dimension of CGM vector)
    cgm_values = cgm[:, 0].cpu().numpy()  # (T,)
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 1, figsize=(15, 10))
    
    # Plot 1: CGM sequence and predictions
    ax1 = axes[0]
    time_steps_obs = np.arange(T)  # Time steps for observations
    time_steps_trans = np.arange(1, T)  # Time steps for transitions (skip t=0)
    
    # Plot ground truth CGM
    ax1.plot(time_steps_obs, cgm_values, 'b-', label='Ground Truth CGM', linewidth=2, alpha=0.7, marker='o', markersize=4)
    
    # Plot predicted CGM (first value of prediction)
    # pred_pred[t] predicts cgm[t+1], so we align predictions with cgm[1:]
    if pred_dim > 0 and H > 0:
        pred_cgm_first = pred_pred[:, 0].cpu().numpy()  # First predicted value, shape (H,)
        # pred_pred[i] corresponds to prediction for cgm[i+1]
        ax1.plot(time_steps_trans[:H], pred_cgm_first, 'r--', label='Predicted CGM (1-step ahead)', linewidth=2, alpha=0.7, marker='s', markersize=4)
    
    ax1.set_xlabel('Time Step', fontsize=12)
    ax1.set_ylabel('CGM Value', fontsize=12)
    ax1.set_title(f'Episode {episode_idx}: CGM Ground Truth vs Predictions', fontsize=14)
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Prediction targets vs predictions
    ax2 = axes[1]
    
    # Plot all prediction dimensions
    for dim in range(min(pred_dim, 5)):  # Limit to 5 dimensions for clarity
        pred_gt_dim = pred_gt[:, dim].cpu().numpy()
        pred_pred_dim = pred_pred[:, dim].cpu().numpy()
        
        # Filter out padding values
        valid_mask = (pred_gt_dim != -1.0) & np.isfinite(pred_gt_dim) & np.isfinite(pred_pred_dim)
        
        if np.any(valid_mask):
            # Use transition time steps (starting from 1)
            valid_indices = np.where(valid_mask)[0]
            valid_time_steps = time_steps_trans[valid_indices]
            
            ax2.plot(
                valid_time_steps,
                pred_gt_dim[valid_mask],
                'o-',
                label=f'GT Pred Dim {dim}',
                alpha=0.6,
                markersize=4
            )
            ax2.plot(
                valid_time_steps,
                pred_pred_dim[valid_mask],
                's--',
                label=f'Pred Dim {dim}',
                alpha=0.6,
                markersize=4
            )
    
    ax2.set_xlabel('Time Step', fontsize=12)
    ax2.set_ylabel('Prediction Value', fontsize=12)
    ax2.set_title(f'Episode {episode_idx}: Prediction Targets vs Model Predictions', fontsize=14)
    ax2.legend(fontsize=9, ncol=2)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Saved visualization to: {save_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Test World Model inference and visualization")
    parser.add_argument("--data", required=True, help="Path to preprocessed dataset .pt file")
    parser.add_argument("--checkpoint", required=True, help="Path to trained world model checkpoint")
    parser.add_argument("--output-dir", default="logs", help="Output directory for visualizations")
    parser.add_argument("--num-samples", type=int, default=3, help="Number of episodes to sample and visualize")
    parser.add_argument("--horizon", type=int, default=None, help="Horizon for inference (default: use full episode)")
    parser.add_argument("--device", default="cuda", help="Device (cuda/cpu)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sampling")
    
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
    
    # Infer dimensions
    N, T, metadata_dim = metadata.shape
    _, _, cgm_dim = cgm.shape
    _, _, act_dim = action.shape
    _, _, pred_dim = pred.shape
    
    print(f"Dataset: {N} episodes, {T} timesteps per episode")
    print(f"Dimensions: metadata={metadata_dim}, cgm={cgm_dim}, action={act_dim}, pred={pred_dim}")
    
    # Load world model
    wm, metadata_rms, cgm_rms = create_world_model_from_checkpoint(
        checkpoint_path=args.checkpoint,
        metadata_dim=metadata_dim,
        cgm_dim=cgm_dim,
        action_dim=act_dim,
        pred_dim=pred_dim,
        device=device,
    )
    
    # Sample random episodes
    num_samples = min(args.num_samples, N)
    sample_indices = torch.randperm(N)[:num_samples].tolist()
    
    print(f"\nSampling {num_samples} episodes: {sample_indices}")
    print("=" * 80)
    
    # Process each sampled episode
    for i, episode_idx in enumerate(sample_indices):
        print(f"\nProcessing episode {episode_idx} ({i+1}/{num_samples})...")
        
        # Extract episode data
        metadata_ep = metadata[episode_idx].to(device)  # (T, metadata_dim)
        cgm_ep = cgm[episode_idx].to(device)  # (T, cgm_dim)
        action_ep = action[episode_idx].to(device)  # (T, action_dim)
        pred_ep = pred[episode_idx].to(device)  # (T, pred_dim)
        
        # Debug: Output all data dimensions
        print(f"  [DEBUG] Original episode data dimensions:")
        print(f"    metadata_ep: {metadata_ep.shape}")
        print(f"    cgm_ep: {cgm_ep.shape}")
        print(f"    action_ep: {action_ep.shape}")
        print(f"    pred_ep: {pred_ep.shape}")
        
        # Determine horizon
        horizon = args.horizon if args.horizon is not None else T
        horizon = min(horizon, T)
        
        # Truncate to horizon
        # Note: metadata and cgm have T timesteps, action and pred have T timesteps
        # For horizon H, we need H+1 observations and H transitions
        horizon_obs = horizon + 1  # Need one extra observation for initial state
        horizon_obs = min(horizon_obs, T)
        horizon_trans = horizon_obs - 1
        
        metadata_ep = metadata_ep[:horizon_obs]
        cgm_ep = cgm_ep[:horizon_obs]
        action_ep = action_ep[:horizon_obs]  # Keep action[0] as placeholder
        pred_ep = pred_ep[:horizon_obs]  # pred[0] is also placeholder
        
        # Debug: Output truncated data dimensions
        print(f"  [DEBUG] After truncation to horizon={horizon} (horizon_obs={horizon_obs}, horizon_trans={horizon_trans}):")
        print(f"    metadata_ep: {metadata_ep.shape}")
        print(f"    cgm_ep: {cgm_ep.shape}")
        print(f"    action_ep: {action_ep.shape}")
        print(f"    pred_ep: {pred_ep.shape}")
        
        # Perform inference
        with torch.no_grad():
            pred_pred, zs = predict_with_world_model(
                wm=wm,
                metadata=metadata_ep,
                cgm=cgm_ep,
                action=action_ep,
                metadata_rms=metadata_rms,
                cgm_rms=cgm_rms,
                task=None,
            )
        
        # Debug: Output inference results dimensions
        print(f"  [DEBUG] Inference results dimensions:")
        print(f"    pred_pred: {pred_pred.shape}")
        print(f"    zs (latent states): {zs.shape}")
        
        # Align predictions with ground truth
        # pred_ep[0] is placeholder, so we compare pred_ep[1:] with pred_pred
        # pred_pred has shape (horizon_trans, pred_dim)
        # pred_ep[1:horizon_trans+1] has shape (horizon_trans, pred_dim)
        pred_len = min(horizon_trans, pred_pred.shape[0])
        pred_gt_aligned = pred_ep[1:pred_len+1]  # Skip placeholder at index 0
        pred_pred = pred_pred[:pred_len]  # Ensure same length
        
        # Debug: Output aligned predictions dimensions
        print(f"  [DEBUG] Aligned predictions dimensions (pred_len={pred_len}):")
        print(f"    pred_gt_aligned: {pred_gt_aligned.shape}")
        print(f"    pred_pred (aligned): {pred_pred.shape}")
        
        # Calculate MSE for each prediction dimension
        mse_per_dim = []
        for dim in range(pred_dim):
            # Only compare where ground truth is valid (not padding)
            valid_mask = (pred_gt_aligned[:, dim] != -1.0) & torch.isfinite(pred_gt_aligned[:, dim])
            if torch.any(valid_mask):
                mse = torch.mean((pred_pred[valid_mask, dim] - pred_gt_aligned[valid_mask, dim]) ** 2).item()
                mse_per_dim.append(mse)
            else:
                mse_per_dim.append(float('nan'))
        
        print(f"  MSE per dimension: {[f'{m:.4f}' if not np.isnan(m) else 'N/A' for m in mse_per_dim]}")
        print(f"  Average MSE: {np.nanmean(mse_per_dim):.4f}")
        
        # Visualize
        save_path = os.path.join(args.output_dir, f"episode_{episode_idx}_prediction.png")
        visualize_predictions(
            metadata=metadata_ep,
            cgm=cgm_ep,
            action=action_ep,
            pred_gt=pred_gt_aligned,
            pred_pred=pred_pred,
            save_path=save_path,
            episode_idx=episode_idx,
        )
    
    print("\n" + "=" * 80)
    print(f"Visualization complete! Results saved to: {args.output_dir}")


if __name__ == "__main__":
    main()

