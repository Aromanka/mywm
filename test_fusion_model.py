#!/usr/bin/env python3
"""
Test script for Fusion Model inference and visualization (aligned with train_fusion_model.py).

This script loads a trained fusion model, uses Dataset_WM_ALL to load data (same as training),
performs inference to predict future CGM values, and visualizes the results.

Usage:
    python test_fusion_model.py \
        --data encoded_data/dataset_2.pt \
        --checkpoint checkpoints/fuswm_final.pt \
        --output-dir logs \
        --num-samples 3 \
        --input-len 288 \
        --pred-len 60 \
        --label-len 24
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
from torch.utils.data import DataLoader

# Add parent directory to path to import PWM utilities
sys.path.insert(0, str(Path(__file__).parent.parent))

# Import mywm modules
from mywm.fusion_model import FusionModel
from utils.dataloader import Dataset_WM_ALL
from utils.tools import CGMDataScaler


def visualize_predictions(
    cgm: np.ndarray,
    pred_gt: np.ndarray,
    pred_pred: np.ndarray,
    save_path: str,
    sample_idx: int = 0,
    input_len: int = 288,
    label_len: int = 24,
):
    """
    Visualize ground truth and predicted CGM values.
    
    Args:
        cgm: (input_len,) - past CGM values
        pred_gt: (pred_total_len,) - ground truth predictions (includes label_len overlap)
        pred_pred: (pred_len,) - model predictions (only future, no overlap)
        save_path: Path to save the figure
        sample_idx: Sample index for title
        input_len: Input sequence length
        label_len: Label overlap length
    """
    pred_total_len = pred_gt.shape[0]
    pred_len = pred_pred.shape[0]
    
    # Create time steps
    # Past CGM: [0, input_len)
    time_steps_past = np.arange(0, input_len)
    
    # Ground truth starts at input_len - label_len (overlap region)
    start_pred = input_len - label_len
    time_steps_gt = np.arange(start_pred, start_pred + pred_total_len)
    
    # Prediction starts at input_len (no overlap)
    time_steps_pred = np.arange(input_len, input_len + pred_len)
    
    # Create figure
    fig, ax = plt.subplots(1, 1, figsize=(15, 8))
    
    # 1. Plot past CGM values (黑色实线)
    ax.plot(time_steps_past, cgm, 'k-', label='Observation (History)', linewidth=2, alpha=0.8, marker='o', markersize=4)
    
    # 2. Plot ground truth (绿色实线) - includes overlap region
    ax.plot(time_steps_gt, pred_gt, 'g-', label='Ground Truth', linewidth=2, alpha=0.8, marker='s', markersize=4)
    
    # 3. Plot predicted values (红色虚线) - only future part
    ax.plot(time_steps_pred, pred_pred, 'r--', label='Prediction', linewidth=2, alpha=0.8, marker='x', markersize=6)
    
    # 4. Add vertical line at t=input_len to separate past and future
    ax.axvline(x=input_len, color='blue', linestyle=':', linewidth=2, alpha=0.6, label='Current Time T')
    
    # 5. Highlight overlap region (label_len)
    if label_len > 0:
        ax.axvspan(start_pred, input_len, color='yellow', alpha=0.15, label='Overlap/Label Region')
    
    ax.set_xlabel('Time Step', fontsize=12)
    ax.set_ylabel('CGM Value', fontsize=12)
    ax.set_title(f'Sample #{sample_idx}: CGM Past vs Future Predictions', fontsize=14)
    ax.legend(fontsize=10, loc='best')
    ax.grid(True, alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Saved visualization to: {save_path}")
    plt.close()


def visualize_multiple_samples(
    cgm_list: list,
    pred_gt_list: list,
    pred_pred_list: list,
    save_path: str,
    sample_indices: list,
    input_len: int = 288,
    label_len: int = 24,
):
    """
    Visualize multiple samples in a grid layout.
    
    Args:
        cgm_list: List of (input_len,) arrays - past CGM values
        pred_gt_list: List of (pred_total_len,) arrays - ground truth predictions
        pred_pred_list: List of (pred_len,) arrays - model predictions
        save_path: Path to save the figure
        sample_indices: List of sample indices for titles
        input_len: Input sequence length
        label_len: Label overlap length
    """
    num_samples = len(cgm_list)
    cols = 2
    rows = (num_samples + 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(15, 4 * rows))
    if num_samples == 1:
        axes = [axes]
    else:
        axes = axes.flatten()
    
    start_pred = input_len - label_len
    
    for i, (cgm, pred_gt, pred_pred, idx) in enumerate(zip(cgm_list, pred_gt_list, pred_pred_list, sample_indices)):
        ax = axes[i]
        
        # Time steps
        time_steps_past = np.arange(0, input_len)
        time_steps_gt = np.arange(start_pred, start_pred + len(pred_gt))
        time_steps_pred = np.arange(input_len, input_len + len(pred_pred))
        
        # Plot
        ax.plot(time_steps_past, cgm, 'k-', label='Observation', linewidth=1.5, alpha=0.7, marker='o', markersize=3)
        ax.plot(time_steps_gt, pred_gt, 'g-', label='Ground Truth', linewidth=2, alpha=0.8, marker='s', markersize=3)
        ax.plot(time_steps_pred, pred_pred, 'r--', label='Prediction', linewidth=2, alpha=0.8, marker='x', markersize=5)
        
        # Vertical line and overlap region
        ax.axvline(x=input_len, color='blue', linestyle=':', linewidth=1.5, alpha=0.5)
        if label_len > 0:
            ax.axvspan(start_pred, input_len, color='yellow', alpha=0.1)
        
        ax.set_title(f'Sample #{idx}', fontsize=12)
        ax.grid(True, linestyle='--', alpha=0.3)
        
        # Only show legend on first subplot
        if i == 0:
            ax.legend(loc='upper left', fontsize='small')
    
    # Hide unused subplots
    for i in range(num_samples, len(axes)):
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Saved multi-sample visualization to: {save_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Test Fusion Model inference and visualization (aligned with train_fusion_model.py)")
    parser.add_argument("--data", required=True, help="Path to preprocessed dataset .pt file")
    parser.add_argument("--checkpoint", required=True, help="Path to trained fusion model checkpoint")
    parser.add_argument("--output-dir", default="logs", help="Output directory for visualizations")
    parser.add_argument("--num-samples", type=int, default=6, help="Number of samples to visualize")
    parser.add_argument("--device", default="cuda", help="Device (cuda/cpu)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sampling")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size for inference")
    
    # Data config (same as train_fusion_model.py)
    parser.add_argument("--input-len", type=int, default=288, help="Input sequence length (cgm_len)")
    parser.add_argument("--pred-len", type=int, default=60, help="Prediction length (pure future)")
    parser.add_argument("--label-len", type=int, default=24, help="Label overlap length")
    
    args = parser.parse_args()
    
    # Set random seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    # Setup device
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Create Dataset_WM_ALL (same as train_fusion_model.py)
    print("Creating Dataset_WM_ALL (same as training)...")
    pred_len_for_dataset = args.pred_len + args.label_len
    print(f"Using pred_len={pred_len_for_dataset} for Dataset_WM_ALL (pred={args.pred_len} + label={args.label_len})")
    
    test_dataset = Dataset_WM_ALL(
        data_path=args.data,
        batch_size=args.batch_size,
        cgm_len=args.input_len,
        pred_len=pred_len_for_dataset,
        scale=True,  # Same as training
    )
    
    # Infer dimensions from dataset
    metadata_dim = test_dataset.metadata.shape[-1]
    obs_dim = test_dataset.obs.shape[2]
    action_fd_dim = test_dataset.action_fd.shape[-1]
    action_ex_dim = test_dataset.action_ex.shape[-1]
    pred_dim = test_dataset.pred.shape[-2]
    
    print(f"Dimensions: metadata={metadata_dim}, obs={obs_dim}, action_fd={action_fd_dim}, action_ex={action_ex_dim}, pred={pred_dim}")
    
    # Load fusion model
    print(f"Loading fusion model from: {args.checkpoint}")
    try:
        # Model is saved as complete object (torch.save(model, path))
        model = torch.load(args.checkpoint, map_location=device, weights_only=False)
        model.to(device)
        model.eval()
        print(f"Model loaded successfully with {sum(p.numel() for p in model.parameters()):,} parameters")
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Make sure 'FusionModel' class is importable and path structure matches training environment.")
        return
    
    # Get scaler from dataset (same as training)
    scaler = test_dataset.scaler
    print("Using CGMDataScaler from Dataset_WM_ALL (same as training)")
    
    # Create DataLoader
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=True,  # Shuffle to get random samples
        num_workers=0,
        pin_memory=True if device.type == 'cuda' else False,
    )
    
    # Collect samples for visualization
    obs_list = []
    pred_gt_list = []
    pred_pred_list = []
    sample_indices = []
    
    total_samples_collected = 0
    
    print(f"\nCollecting {args.num_samples} samples for visualization...")
    print("=" * 80)
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(test_loader):
            if total_samples_collected >= args.num_samples:
                break
            
            metadata_batch, obs_batch, action_fd_batch, action_ex_batch, pred_batch = batch
            
            # Move to device
            metadata_batch = metadata_batch.to(device)
            obs_batch = obs_batch.to(device)
            action_fd_batch = action_fd_batch.to(device)
            action_ex_batch = action_ex_batch.to(device)
            
            # Forward pass
            pred_hat = model(obs_batch, action_fd_batch, action_ex_batch, metadata_batch)
            
            # Collect data (move back to CPU and convert to numpy)
            # Obs: [batch_size, input_len, 2] -> extract CGM feature (index 0)
            batch_obs = obs_batch[:, :, 0].cpu().numpy()  # [batch_size, input_len]
            
            # Ground Truth: [batch_size, pred_total_len, 1] -> squeeze to [batch_size, pred_total_len]
            batch_gt = pred_batch.squeeze(-1).cpu().numpy()  # [batch_size, pred_total_len]
            
            # Prediction: [batch_size, pred_len] -> numpy
            batch_pred = pred_hat.cpu().numpy()  # [batch_size, pred_len]
            
            # Denormalize using scaler
            for i in range(batch_obs.shape[0]):
                if total_samples_collected >= args.num_samples:
                    break
                
                # Denormalize obs
                obs_norm = batch_obs[i].reshape(-1, 1)  # [input_len, 1]
                obs_denorm = scaler.inverse_transform(obs_norm).squeeze(-1)  # [input_len]
                
                # Denormalize ground truth
                gt_norm = batch_gt[i].reshape(-1, 1)  # [pred_total_len, 1]
                gt_denorm = scaler.inverse_transform(gt_norm).squeeze(-1)  # [pred_total_len]
                
                # Denormalize prediction
                pred_norm = batch_pred[i].reshape(-1, 1)  # [pred_len, 1]
                pred_denorm = scaler.inverse_transform(pred_norm).squeeze(-1)  # [pred_len]
                
                obs_list.append(obs_denorm)
                pred_gt_list.append(gt_denorm)
                pred_pred_list.append(pred_denorm)
                
                sample_idx = batch_idx * args.batch_size + i
                sample_indices.append(sample_idx)
                
                total_samples_collected += 1
                
                # Calculate MSE for this sample
                # Align lengths: use only the future part of GT (no overlap)
                gt_future = gt_denorm[args.label_len:]  # [pred_len]
                mse = np.mean((pred_denorm - gt_future) ** 2)
                print(f"Sample #{sample_idx}: MSE = {mse:.4f}")
    
    print("=" * 80)
    
    # Visualize individual samples
    print(f"\nGenerating individual visualizations...")
    for i, (obs, gt, pred, idx) in enumerate(zip(obs_list, pred_gt_list, pred_pred_list, sample_indices)):
        save_path = os.path.join(args.output_dir, f"sample_{idx}_prediction.png")
        visualize_predictions(
            cgm=obs,
            pred_gt=gt,
            pred_pred=pred,
            save_path=save_path,
            sample_idx=idx,
            input_len=args.input_len,
            label_len=args.label_len,
        )
    
    # Visualize all samples in one grid
    print(f"\nGenerating multi-sample visualization...")
    save_path = os.path.join(args.output_dir, "all_samples_prediction.png")
    visualize_multiple_samples(
        cgm_list=obs_list,
        pred_gt_list=pred_gt_list,
        pred_pred_list=pred_pred_list,
        save_path=save_path,
        sample_indices=sample_indices,
        input_len=args.input_len,
        label_len=args.label_len,
    )
    
    # Calculate overall statistics
    print(f"\nCalculating overall statistics...")
    mse_list = []
    for gt, pred in zip(pred_gt_list, pred_pred_list):
        gt_future = gt[args.label_len:]  # Remove overlap
        mse = np.mean((pred - gt_future) ** 2)
        mse_list.append(mse)
    
    print(f"Average MSE: {np.mean(mse_list):.4f}")
    print(f"Std MSE: {np.std(mse_list):.4f}")
    print(f"Min MSE: {np.min(mse_list):.4f}")
    print(f"Max MSE: {np.max(mse_list):.4f}")
    
    print("\n" + "=" * 80)
    print(f"Visualization complete! Results saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
