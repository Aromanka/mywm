#!/usr/bin/env python3
"""
Test script for World Model inference and visualization.

This script loads a trained world model, samples data from the dataset,
performs inference to predict CGM values, and visualizes the results.

Usage (from preprocessed .pt file):
    python test_wm_2.py \
        --data encoded_data/dataset_2.pt \
        --checkpoint checkpoints/wm_final.pt \
        --output-dir logs \
        --num-samples 3 \
        --horizon 32

Usage (from raw jsonl file):
    python test_wm_2.py \
        --jsonl path/to/data.jsonl \
        --checkpoint checkpoints/wm_final.pt \
        --output-dir logs \
        --num-samples 3 \
        --horizon 32 \
        --vision-model path/to/vision_model \
        --device cuda \
        --save-csv

Output files:
    - episode_{idx}_prediction.png: Visualization plot
    - episode_{idx}_predictions.json: Predict results in JSON format
    - episode_{idx}_predictions.npy: Predict results in numpy format
    - episode_{idx}_predictions.csv: Predict results in CSV format (if --save-csv is used)
"""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn as nn
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for server environments
import matplotlib.pyplot as plt
import numpy as np
from tensordict import TensorDict
import yaml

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

# Import data processing utilities from build_fwm_dataset
# Add project root to path for imports
project_root = os.path.dirname(os.path.abspath(__file__))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

try:
    from food_encoder import ImageEncoder, SAVED_SFT_PATH, VAE_CHECKPOINT_PATH, VAE_CONFIG_PATH
    from ge_data.build_fwm_dataset import (
        build_long_trajectory_from_record,
        chunk_long_trajectory_with_metadata_cgm,
    )
    HAS_FOOD_ENCODER = True
except ImportError as e:
    print(f"[WARN] Failed to import food encoder or data processing utilities: {e}")
    HAS_FOOD_ENCODER = False


def load_config_from_yaml(config_path: str = None):
    """Load configuration from YAML file."""
    if config_path is None:
        config_path = os.path.join(project_root, 'config.yaml')
    
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    required_keys = [
        'METADATA_DIM', 'CGM_DIM', 'ACTION_DIM', 'PRED_DIM',
        'METADATA_PAD_VALUE', 'CGM_PAD_VALUE', 'ACTION_PAD_VALUE', 'PRED_PAD_VALUE'
    ]
    missing_keys = [key for key in required_keys if key not in config]
    if missing_keys:
        raise ValueError(f"Missing required config keys: {missing_keys}")
    return config


def load_dataset(path: str):
    """Load preprocessed dataset from .pt file."""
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


def load_sample_from_jsonl(
    jsonl_path: str,
    sample_idx: int = 0,
    image_encoder=None,
    temp_dir=None,
    config=None,
):
    """
    Load a single sample from jsonl file and process it using the same pipeline as build_fwm_dataset.
    
    Args:
        jsonl_path: Path to jsonl file
        sample_idx: Index of the record to load (0-based)
        image_encoder: ImageEncoder instance for encoding food images
        temp_dir: Temporary directory for resized images
        config: Configuration dictionary (if None, loads from config.yaml)
    
    Returns:
        Tuple of (metadata, cgm, action, pred) tensors for a single episode
        Shapes: (T, metadata_dim), (T, cgm_dim), (T, action_dim), (T, pred_dim)
    """
    if config is None:
        config = load_config_from_yaml()
    
    METADATA_DIM = config['METADATA_DIM']
    CGM_DIM = config['CGM_DIM']
    ACTION_DIM = config['ACTION_DIM']
    PRED_DIM = config['PRED_DIM']
    
    print(f"Loading sample {sample_idx} from jsonl: {jsonl_path}")
    
    # Read the specified line from jsonl
    with open(jsonl_path, 'r', encoding='utf-8') as f:
        lines = [line.strip() for line in f if line.strip()]
        if sample_idx >= len(lines):
            raise ValueError(f"Sample index {sample_idx} out of range (total: {len(lines)} records)")
        
        record = json.loads(lines[sample_idx])
    
    # Build long trajectory using the same function as build_fwm_dataset
    metadata_long, cgm_long, action_long, pred_long = build_long_trajectory_from_record(
        record=record,
        future_window_minutes=180,  # Default value
        image_encoder=image_encoder,
        temp_dir=temp_dir,
        encoding_stats=None,
        pred_dim=PRED_DIM,
    )
    
    # Convert to episode format: add placeholder at index 0 for action and pred
    M = metadata_long.shape[0]  # Number of observations
    L = action_long.shape[0]    # Number of transitions
    
    # Create episode tensors with placeholder at index 0
    metadata_ep = metadata_long  # (M, metadata_dim)
    cgm_ep = cgm_long  # (M, cgm_dim)
    
    # Action: add NaN placeholder at index 0
    action_ep = torch.full((M, ACTION_DIM), float('nan'), dtype=torch.float32)
    action_ep[1:1+L] = action_long  # (M, action_dim)
    
    # Pred: add NaN placeholder at index 0
    pred_ep = torch.full((M, PRED_DIM), float('nan'), dtype=torch.float32)
    pred_ep[1:1+L] = pred_long  # (M, pred_dim)
    
    print(f"Loaded sample: M={M}, L={L}")
    print(f"Shapes: metadata={metadata_ep.shape}, cgm={cgm_ep.shape}, action={action_ep.shape}, pred={pred_ep.shape}")
    
    return metadata_ep, cgm_ep, action_ep, pred_ep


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
    
    # Data source: either --data (preprocessed .pt) or --jsonl (raw jsonl)
    data_group = parser.add_mutually_exclusive_group(required=True)
    data_group.add_argument("--data", help="Path to preprocessed dataset .pt file")
    data_group.add_argument("--jsonl", help="Path to raw jsonl file")
    
    parser.add_argument("--checkpoint", required=True, help="Path to trained world model checkpoint")
    parser.add_argument("--output-dir", default="logs", help="Output directory for visualizations")
    parser.add_argument("--num-samples", type=int, default=3, help="Number of episodes to sample and visualize")
    parser.add_argument("--horizon", type=int, default=None, help="Horizon for inference (default: use full episode)")
    parser.add_argument("--device", default="cuda", help="Device (cuda/cpu)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sampling")
    
    # Arguments for jsonl processing (same as build_fwm_dataset.sh)
    parser.add_argument("--vision-model", type=str, default=None,
                       help="Path to vision model for image encoding (required for --jsonl)")
    parser.add_argument("--vae-config", type=str, default=None,
                       help="Path to VAE config file (default: from food_encoder config)")
    parser.add_argument("--vae-checkpoint", type=str, default=None,
                       help="Path to VAE checkpoint file (default: from food_encoder config)")
    parser.add_argument("--temp-dir", type=str, default=None,
                       help="Temporary directory for resized images (default: system temp)")
    parser.add_argument("--config", type=str, default=None,
                       help="Path to YAML config file (default: config.yaml in project root)")
    parser.add_argument("--save-csv", action="store_true",
                       help="Save predict results as CSV file in addition to JSON")
    
    args = parser.parse_args()
    
    # Set random seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    # Setup device
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load configuration
    config = load_config_from_yaml(args.config) if args.config else load_config_from_yaml()
    METADATA_DIM = config['METADATA_DIM']
    CGM_DIM = config['CGM_DIM']
    ACTION_DIM = config['ACTION_DIM']
    PRED_DIM = config['PRED_DIM']
    
    print(f"Configuration: metadata_dim={METADATA_DIM}, cgm_dim={CGM_DIM}, action_dim={ACTION_DIM}, pred_dim={PRED_DIM}")
    
    # Initialize image encoder if loading from jsonl
    image_encoder = None
    temp_dir = args.temp_dir
    if args.jsonl:
        if not HAS_FOOD_ENCODER:
            raise ImportError("Cannot load from jsonl: food_encoder module not available")
        
        if args.vision_model is None:
            args.vision_model = SAVED_SFT_PATH
        if args.vae_config is None:
            args.vae_config = VAE_CONFIG_PATH
        if args.vae_checkpoint is None:
            args.vae_checkpoint = VAE_CHECKPOINT_PATH
        
        print("Initializing ImageEncoder...")
        try:
            image_encoder = ImageEncoder(
                vision_model_path=args.vision_model,
                vae_config_path=args.vae_config,
                vae_checkpoint_path=args.vae_checkpoint,
                device=args.device
            )
            print("ImageEncoder initialized successfully!")
        except Exception as e:
            print(f"[WARN] Failed to initialize ImageEncoder: {e}")
            print("[WARN] Will use zero vectors for actions (no image encoding).")
            image_encoder = None
        
        if temp_dir is not None:
            os.makedirs(temp_dir, exist_ok=True)
    
    # Load data
    if args.data:
        # Load from preprocessed .pt file
        metadata, cgm, action, pred = load_dataset(args.data)
        
        # Infer dimensions
        N, T, metadata_dim = metadata.shape
        _, _, cgm_dim = cgm.shape
        _, _, act_dim = action.shape
        _, _, pred_dim = pred.shape
        
        print(f"Dataset: {N} episodes, {T} timesteps per episode")
        print(f"Dimensions: metadata={metadata_dim}, cgm={cgm_dim}, action={act_dim}, pred={pred_dim}")
        
        # Sample random episodes
        num_samples = min(args.num_samples, N)
        sample_indices = torch.randperm(N)[:num_samples].tolist()
        
        print(f"\nSampling {num_samples} episodes: {sample_indices}")
        print("=" * 80)
        
        episodes_data = []
        for episode_idx in sample_indices:
            metadata_ep = metadata[episode_idx]  # (T, metadata_dim)
            cgm_ep = cgm[episode_idx]  # (T, cgm_dim)
            action_ep = action[episode_idx]  # (T, action_dim)
            pred_ep = pred[episode_idx]  # (T, pred_dim)
            episodes_data.append((metadata_ep, cgm_ep, action_ep, pred_ep, episode_idx))
        
    else:
        # Load from jsonl file
        print(f"Loading samples from jsonl: {args.jsonl}")
        
        # Count total lines in jsonl
        with open(args.jsonl, 'r', encoding='utf-8') as f:
            total_lines = sum(1 for line in f if line.strip())
        
        num_samples = min(args.num_samples, total_lines)
        
        # Sample random indices
        if num_samples < total_lines:
            sample_indices = torch.randperm(total_lines)[:num_samples].tolist()
        else:
            sample_indices = list(range(num_samples))
        
        print(f"\nSampling {num_samples} records: {sample_indices}")
        print("=" * 80)
        
        episodes_data = []
        for i, record_idx in enumerate(sample_indices):
            print(f"\nLoading record {record_idx} ({i+1}/{num_samples})...")
            try:
                metadata_ep, cgm_ep, action_ep, pred_ep = load_sample_from_jsonl(
                    jsonl_path=args.jsonl,
                    sample_idx=record_idx,
                    image_encoder=image_encoder,
                    temp_dir=temp_dir,
                    config=config,
                )
                episodes_data.append((metadata_ep, cgm_ep, action_ep, pred_ep, record_idx))
            except Exception as e:
                print(f"[WARN] Failed to load record {record_idx}: {e}")
                continue
    
    if not episodes_data:
        raise ValueError("No valid episodes loaded!")
    
    # Infer dimensions from first episode
    metadata_ep, cgm_ep, action_ep, pred_ep, _ = episodes_data[0]
    T = metadata_ep.shape[0]
    metadata_dim = metadata_ep.shape[1]
    cgm_dim = cgm_ep.shape[1]
    act_dim = action_ep.shape[1]
    pred_dim = pred_ep.shape[1]
    
    print(f"\nEpisode dimensions: metadata={metadata_dim}, cgm={cgm_dim}, action={act_dim}, pred={pred_dim}")
    
    # Load world model
    wm, metadata_rms, cgm_rms = create_world_model_from_checkpoint(
        checkpoint_path=args.checkpoint,
        metadata_dim=metadata_dim,
        cgm_dim=cgm_dim,
        action_dim=act_dim,
        pred_dim=pred_dim,
        device=device,
    )
    
    # Process each episode
    for i, (metadata_ep, cgm_ep, action_ep, pred_ep, episode_idx) in enumerate(episodes_data):
        print(f"\nProcessing episode {episode_idx} ({i+1}/{len(episodes_data)})...")
        
        # Move to device
        metadata_ep = metadata_ep.to(device)  # (T, metadata_dim)
        cgm_ep = cgm_ep.to(device)  # (T, cgm_dim)
        action_ep = action_ep.to(device)  # (T, action_dim)
        pred_ep = pred_ep.to(device)  # (T, pred_dim)
        
        # Determine horizon
        horizon = args.horizon if args.horizon is not None else T - 1
        horizon = min(horizon, T - 1)
        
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
        
        # Align predictions with ground truth
        # pred_ep[0] is placeholder, so we compare pred_ep[1:] with pred_pred
        # pred_pred has shape (horizon_trans, pred_dim)
        # pred_ep[1:horizon_trans+1] has shape (horizon_trans, pred_dim)
        pred_len = min(horizon_trans, pred_pred.shape[0])
        pred_gt_aligned = pred_ep[1:pred_len+1]  # Skip placeholder at index 0
        pred_pred = pred_pred[:pred_len]  # Ensure same length
        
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
        
        # Output predict results
        print(f"\n  Predict Results Summary:")
        print(f"    Shape: {pred_pred.shape} (timesteps x pred_dim)")
        print(f"    Valid predictions: {pred_len} timesteps")
        
        # Print summary statistics for each dimension
        print(f"\n  Per-dimension Statistics:")
        print(f"    {'Dim':<6} {'MSE':<12} {'MAE':<12} {'Max Error':<12} {'Valid Count':<12}")
        print(f"    {'-'*6} {'-'*12} {'-'*12} {'-'*12} {'-'*12}")
        
        for dim in range(pred_dim):
            # Calculate statistics for this dimension
            valid_mask = (pred_gt_aligned[:, dim] != -1.0) & torch.isfinite(pred_gt_aligned[:, dim]) & torch.isfinite(pred_pred[:, dim])
            if torch.any(valid_mask):
                valid_gt = pred_gt_aligned[valid_mask, dim]
                valid_pred = pred_pred[valid_mask, dim]
                mse = torch.mean((valid_pred - valid_gt) ** 2).item()
                mae = torch.mean(torch.abs(valid_pred - valid_gt)).item()
                max_error = torch.max(torch.abs(valid_pred - valid_gt)).item()
                valid_count = torch.sum(valid_mask).item()
                print(f"    {dim:<6} {mse:>10.6f}  {mae:>10.6f}  {max_error:>10.6f}  {valid_count:>12}")
            else:
                print(f"    {dim:<6} {'N/A':<12} {'N/A':<12} {'N/A':<12} {'0':<12}")
        
        # Print detailed predictions for first few timesteps and dimensions
        print(f"\n  Detailed Predictions (first 10 timesteps, first 3 dimensions):")
        print(f"    {'Time':<6} ", end="")
        for dim in range(min(pred_dim, 3)):
            print(f"GT[{dim}]{'':<8} Pred[{dim}]{'':<7} Err[{dim}]{'':<7}", end="")
        print()
        print(f"    {'-'*6} ", end="")
        for dim in range(min(pred_dim, 3)):
            print(f"{'-'*15} {'-'*15} {'-'*15}", end="")
        print()
        
        printed_count = 0
        for t in range(pred_len):
            if printed_count >= 10:
                break
            
            # Check if at least one dimension is valid
            has_valid = False
            for dim in range(min(pred_dim, 3)):
                gt_val = pred_gt_aligned[t, dim].item()
                if gt_val != -1.0 and np.isfinite(gt_val):
                    has_valid = True
                    break
            
            if not has_valid:
                continue
            
            print(f"    t={t+1:<4} ", end="")
            for dim in range(min(pred_dim, 3)):
                gt_val = pred_gt_aligned[t, dim].item()
                pred_val = pred_pred[t, dim].item()
                
                if gt_val == -1.0 or not np.isfinite(gt_val) or not np.isfinite(pred_val):
                    print(f"{'N/A':<15} {'N/A':<15} {'N/A':<15}", end="")
                else:
                    error = abs(pred_val - gt_val)
                    print(f"{gt_val:>10.4f}     {pred_val:>10.4f}     {error:>10.4f}     ", end="")
            print()
            printed_count += 1
        
        # Save predict results to file
        results_dict = {
            'episode_idx': episode_idx,
            'horizon': horizon_trans,
            'pred_dim': pred_dim,
            'mse_per_dim': [float(m) if not np.isnan(m) else None for m in mse_per_dim],
            'average_mse': float(np.nanmean(mse_per_dim)) if not np.all(np.isnan(mse_per_dim)) else None,
            'predictions': {
                'ground_truth': pred_gt_aligned.cpu().numpy().tolist(),
                'predicted': pred_pred.cpu().numpy().tolist(),
            }
        }
        
        # Save as JSON
        results_json_path = os.path.join(args.output_dir, f"episode_{episode_idx}_predictions.json")
        with open(results_json_path, 'w', encoding='utf-8') as f:
            json.dump(results_dict, f, indent=2, ensure_ascii=False)
        print(f"\n  Saved predict results to: {results_json_path}")
        
        # Save as numpy array (.npy)
        results_npy_path = os.path.join(args.output_dir, f"episode_{episode_idx}_predictions.npy")
        np.savez(
            results_npy_path,
            ground_truth=pred_gt_aligned.cpu().numpy(),
            predicted=pred_pred.cpu().numpy(),
            mse_per_dim=np.array(mse_per_dim),
        )
        print(f"  Saved predict results (numpy) to: {results_npy_path}")
        
        # Save as CSV if requested
        if args.save_csv:
            import csv
            results_csv_path = os.path.join(args.output_dir, f"episode_{episode_idx}_predictions.csv")
            with open(results_csv_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                # Header
                header = ['timestep']
                for dim in range(pred_dim):
                    header.extend([f'gt_dim_{dim}', f'pred_dim_{dim}', f'error_dim_{dim}'])
                writer.writerow(header)
                
                # Data rows
                for t in range(pred_len):
                    row = [t + 1]  # timestep (1-indexed)
                    for dim in range(pred_dim):
                        gt_val = pred_gt_aligned[t, dim].item()
                        pred_val = pred_pred[t, dim].item()
                        
                        # Check if valid (not padding)
                        if gt_val == -1.0 or not np.isfinite(gt_val) or not np.isfinite(pred_val):
                            row.extend(['N/A', 'N/A', 'N/A'])
                        else:
                            error = abs(pred_val - gt_val)
                            row.extend([f'{gt_val:.6f}', f'{pred_val:.6f}', f'{error:.6f}'])
                    writer.writerow(row)
            print(f"  Saved predict results (CSV) to: {results_csv_path}")
        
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

