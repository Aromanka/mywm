#!/usr/bin/env python3
"""
Test script for World Model inference and visualization.

This script loads a trained world model, samples data from the dataset,
performs single-step inference to predict future CGM values, and visualizes the results.

The model predicts the next pred_dim time steps given:
- Current metadata
- Past cgm_dim time steps of CGM values
- Current action

Usage:
    python test_wm_1.py \
        --data encoded_data/dataset_2.pt \
        --checkpoint checkpoints/wm_final.pt \
        --output-dir logs \
        --num-samples 3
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
    Perform single-step inference with world model to predict future CGM values.
    
    Args:
        wm: WorldModel instance
        metadata: (metadata_dim,) - current metadata
        cgm: (cgm_dim,) - past CGM values (cgm_dim time steps)
        action: (action_dim,) - current action
        metadata_rms: Optional normalization for metadata
        cgm_rms: Optional normalization for cgm
        task: Optional task ID (for multitask)
    
    Returns:
        pred_cgm: (pred_dim,) - predicted CGM values for next pred_dim time steps
        z: (latent_dim,) - latent state
    """
    device = metadata.device
    
    # Ensure inputs are 2D for batch processing
    if metadata.ndim == 1:
        metadata = metadata.unsqueeze(0)  # (1, metadata_dim)
    if cgm.ndim == 1:
        cgm = cgm.unsqueeze(0)  # (1, cgm_dim)
    if action.ndim == 1:
        action = action.unsqueeze(0)  # (1, action_dim)
    
    # Normalize inputs if normalization is available
    if metadata_rms is not None:
        metadata = metadata_rms.normalize(metadata)
    if cgm_rms is not None:
        cgm = cgm_rms.normalize(cgm)
    
    # Encode current observation
    z = wm.encode(metadata, cgm, task=task)  # (1, latent_dim)
    
    # Handle NaN action (use zero action if NaN)
    if torch.isnan(action).any():
        action = torch.zeros_like(action)
    
    # Predict future CGM values (next pred_dim time steps)
    pred_cgm = wm.predict(z, action, task=task)  # (1, pred_dim)
    
    # Remove batch dimension
    pred_cgm = pred_cgm.squeeze(0)  # (pred_dim,)
    z = z.squeeze(0)  # (latent_dim,)
    
    return pred_cgm, z


def visualize_predictions(
    cgm: torch.Tensor,
    pred_gt: torch.Tensor,
    pred_pred: torch.Tensor,
    save_path: str,
    episode_idx: int = 0,
):
    """
    Visualize ground truth and predicted CGM values.
    
    Args:
        cgm: (cgm_dim,) - past CGM values (cgm_dim time steps)
        pred_gt: (pred_dim,) - ground truth predictions for next pred_dim time steps
        pred_pred: (pred_dim,) - model predictions for next pred_dim time steps
        save_path: Path to save the figure
        episode_idx: Episode index for title
    """
    cgm_dim = cgm.shape[0]
    pred_dim = pred_gt.shape[0]
    
    # Extract CGM values (first dimension of CGM vector if it's multi-dimensional)
    if cgm.ndim > 1:
        cgm_values = cgm[:, 0].cpu().numpy()  # (cgm_dim,)
    else:
        cgm_values = cgm.cpu().numpy()  # (cgm_dim,)
    
    # Extract pred_gt values (first dimension if multi-dimensional)
    if pred_gt.ndim > 1:
        pred_gt_values = pred_gt[:, 0].cpu().numpy()  # (pred_dim,)
    else:
        pred_gt_values = pred_gt.cpu().numpy()  # (pred_dim,)
    
    # Extract pred_pred values (first dimension if multi-dimensional)
    if pred_pred.ndim > 1:
        pred_pred_values = pred_pred[:, 0].cpu().numpy()  # (pred_dim,)
    else:
        pred_pred_values = pred_pred.cpu().numpy()  # (pred_dim,)
    
    # Create time steps
    # Past CGM: negative time steps (past)
    time_steps_past = np.arange(-cgm_dim, 0)
    # Future predictions: positive time steps (future)
    time_steps_future = np.arange(0, pred_dim)
    
    # Concatenate past CGM and future GT for continuous red line (真实值)
    time_steps_gt = np.concatenate([time_steps_past, time_steps_future])
    gt_values = np.concatenate([cgm_values, pred_gt_values])
    
    # Create figure
    fig, ax = plt.subplots(1, 1, figsize=(15, 8))
    
    # Plot cgm + pred_gt as red line (真实值)
    ax.plot(time_steps_gt, gt_values, 'r-', label='真实值 (CGM + Pred GT)', linewidth=2, alpha=0.8, marker='o', markersize=5)
    
    # Plot predicted future values as blue dots (预测值)
    ax.plot(time_steps_future, pred_pred_values, 'b.', label='预测值 (Pred)', markersize=10, alpha=0.8)
    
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
    parser = argparse.ArgumentParser(description="Test World Model inference and visualization")
    parser.add_argument("--data", required=True, help="Path to preprocessed dataset .pt file")
    parser.add_argument("--checkpoint", required=True, help="Path to trained world model checkpoint")
    parser.add_argument("--output-dir", default="logs", help="Output directory for visualizations")
    parser.add_argument("--num-samples", type=int, default=3, help="Number of episodes to sample and visualize")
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
    N, _, metadata_dim = metadata.shape
    _, _, cgm_dim = cgm.shape
    _, _, act_dim = action.shape
    _, _, pred_dim = pred.shape
    
    print(f"Dataset: {N} episodes")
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
        metadata_ep = metadata[episode_idx].to(device)
        cgm_ep = cgm[episode_idx].to(device)
        action_ep = action[episode_idx].to(device)
        pred_ep = pred[episode_idx].to(device)
        
        # Use default time step index 1
        t = 1
        
        # Extract current observation at time step 1:
        # - metadata[1] is current metadata
        # - cgm[1] is past cgm_dim time steps of CGM values (shape: cgm_dim)
        # - action[1] is current action
        # - pred[1] is ground truth prediction for next pred_dim time steps
        
        # Get past CGM values: cgm[1] already contains past cgm_dim time steps
        cgm_past = cgm_ep[t]  # (cgm_dim,)
        
        # Get current metadata and action
        metadata_curr = metadata_ep[t]  # (metadata_dim,)
        action_curr = action_ep[t]  # (action_dim,)
        pred_gt = pred_ep[t]  # (pred_dim,)
        
        # Debug output
        print(f"  [DEBUG] Data dimensions:")
        print(f"    metadata_curr: {metadata_curr.shape}")
        print(f"    cgm_past: {cgm_past.shape}")
        print(f"    action_curr: {action_curr.shape}")
        print(f"    pred_gt: {pred_gt.shape}")
        
        # Perform single-step inference
        with torch.no_grad():
            pred_pred, z = predict_with_world_model(
                wm=wm,
                metadata=metadata_curr,
                cgm=cgm_past,
                action=action_curr,
                metadata_rms=metadata_rms,
                cgm_rms=cgm_rms,
                task=None,
            )
        
        # Debug: Output inference results dimensions
        print(f"  [DEBUG] Inference results dimensions:")
        print(f"    pred_pred: {pred_pred.shape}")
        print(f"    z (latent state): {z.shape}")
        
        # Calculate MSE for each prediction dimension
        mse_per_dim = []
        for dim in range(pred_dim):
            # Only compare where ground truth is valid (not padding)
            if pred_gt[dim] != -1.0 and torch.isfinite(pred_gt[dim]) and torch.isfinite(pred_pred[dim]):
                mse = ((pred_pred[dim] - pred_gt[dim]) ** 2).item()
                mse_per_dim.append(mse)
            else:
                mse_per_dim.append(float('nan'))
        
        print(f"  MSE per dimension: {[f'{m:.4f}' if not np.isnan(m) else 'N/A' for m in mse_per_dim]}")
        print(f"  Average MSE: {np.nanmean(mse_per_dim):.4f}")
        
        # Visualize
        save_path = os.path.join(args.output_dir, f"episode_{episode_idx}_prediction.png")
        visualize_predictions(
            cgm=cgm_past,
            pred_gt=pred_gt,
            pred_pred=pred_pred,
            save_path=save_path,
            episode_idx=episode_idx,
        )
    
    print("\n" + "=" * 80)
    print(f"Visualization complete! Results saved to: {args.output_dir}")


if __name__ == "__main__":
    main()

