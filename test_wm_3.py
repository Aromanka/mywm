#!/usr/bin/env python3
"""
Test script for World Model inference and visualization (aligned with finetune_wm.py).

This script loads a trained world model from finetune_wm.py, uses Dataset_WM to load data 
(same as training), performs multi-step inference to predict future CGM values, and 
visualizes the results.

Usage:
    python test_wm_3.py \
        --data encoded_data/dataset_3.pt \
        --checkpoint checkpoints/v3/finetune/wm_final.pt \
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
from utils.load_wm import load_world_model


def test_forward_single_step(wm, obs_0, action_0, pred_gt):
    """
    单步测试用 Forward 函数
    
    Args:
        wm: WorldModel 实例
        obs_0: torch.Size([288, 2]) - 当前的 observation (CGM + Time)
        action_0: torch.Size([12]) - 当前采取的 action
        pred_gt: torch.Size([84]) - 未来的 ground truth (预测目标)
        
    Returns:
        loss: 计算出的 MSE Loss
        pred_hat: 模型预测的序列 (Shape: [84])
    """
    
    # 1. 维度预处理：增加 Batch 维度 [1, ...]
    # obs_0: [288, 2] -> [1, 288, 2]
    cgm_input = obs_0.unsqueeze(0)
    
    # action_0: [12] -> [1, 12]
    act_input = action_0.unsqueeze(0)
    
    # pred_gt: [84] -> [1, 84]
    target = pred_gt.unsqueeze(0)
    
    # 获取预测长度
    pred_len = target.shape[1]

    # 2. 模型推理 (Forward)
    # 编码: 将 observation 编码为隐变量 z
    # 对应原代码: z = wm.encode(None, cgm_0)
    z = wm.encode(None, cgm_input)

    # 预测: 基于隐变量 z 和当前动作 action 预测未来
    # 对应原代码: pred_t = wm.predict(zs[t], act[t], batch_size)
    # 注意: 这里不需要调用 wm.next，因为 wm.next 是用于推演 t+1 时刻的 z，
    # 而 wm.predict 是基于当前 t 时刻的 z 和 a 进行预测。
    pred_raw = wm.predict(z, act_input, batch_size=1)

    # 3. 后处理预测结果
    # 对应原代码: [:, -pred_len: , 0].squeeze(-1)
    # 取最后 pred_len 长度，且通常取第0个特征 (CGM数值)
    pred_hat = pred_raw[:, -pred_len:, 0] # Shape 变为 [1, 84]

    # 4. 计算损失
    # 简单计算 MSE Loss
    loss = torch.nn.functional.mse_loss(pred_hat, target)

    # 返回 loss 和 去除 batch 维度的预测结果
    return loss, pred_hat.squeeze(0)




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
    ax.plot(time_steps_future, pred_pred_values[:min_len], 'b-', label='预测值 (Pred)', markersize=10, alpha=0.8)
    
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
    
    # Load world model first (this will validate dimensions in checkpoint)
    wm, ts_args = load_world_model(
        checkpoint_path=args.checkpoint,
        pred_len=args.pred_len if args.pred_len is not None else 24,
        device=device,
    )

    # Override label_len if provided via command line
    if args.label_len != 0:
        ts_args.label_len = args.label_len
        print(f"Using label_len={ts_args.label_len} from command line argument")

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

    print(f"Dataset: {test_dataset.N} episodes, {test_dataset.segments_per_episode} segments per episode")
    
    # Use pred_len from ts_args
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
            pred_gt_all = pred_batch[0, 1:args.horizon+1].to(device)  # (horizon, pred_len, 1)
            pred_gt_all = pred_gt_all.squeeze(-1)  # (horizon, pred_len)
            # For test_forward_single_step, use only first step
            pred_gt = pred_gt_all[0]  # (pred_len,)
        
        # Extract CGM feature from obs_0 (index 0)
        cgm_past = obs_0[:, 0]  # (cgm_len,) - CGM feature only
        
        # Debug output
        print(f"  [DEBUG] Data dimensions:")
        print(f"    obs_0: {obs_0.shape} (cgm_len={ts_args.input_len}, 2 features)")
        print(f"    cgm_past: {cgm_past.shape}")
        print(f"    action_0: {action_0.shape}")
        print(f"    pred_gt: {pred_gt.shape}")
        
        # Perform inference with normalized input (dataset is already normalized)
        # Use test_forward_single_step function for prediction
        with torch.no_grad():
            loss_scaled, pred_pred_scaled = test_forward_single_step(
                wm=wm,
                obs_0=obs_0,  # (cgm_len, 2) - CGM + time features
                action_0=action_0,  # (act_dim,)
                pred_gt=pred_gt,  # (pred_len,) - single step ground truth
            )
        
        # pred_pred_scaled is already in normalized scale and has shape (pred_len,)
        # For multi-step horizon, we only predict the first step here
        if args.horizon > 1:
            print(f"  Warning: horizon={args.horizon} > 1, but test_forward_single_step only predicts single step")
            print(f"  Using first step prediction only")
        
        # Denormalize prediction output (inverse transform)
        pred_pred_scaled_np = pred_pred_scaled.cpu().numpy().reshape(-1, 1)  # (pred_len, 1)
        pred_pred_denorm = scaler.inverse_transform(pred_pred_scaled_np)  # (pred_len, 1)
        pred_pred = torch.from_numpy(pred_pred_denorm).squeeze(-1)  # (pred_len,)
        
        # Print loss for debugging
        print(f"  [DEBUG] Prediction loss (normalized): {loss_scaled.item():.6f}")
        
        # Denormalize ground truth for fair comparison
        # pred_gt is already (pred_len,) from above
        pred_gt_np = pred_gt.cpu().numpy().reshape(-1, 1)  # (pred_len, 1)
        pred_gt_denorm = scaler.inverse_transform(pred_gt_np)  # (pred_len, 1)
        pred_gt_denorm = torch.from_numpy(pred_gt_denorm).squeeze(-1)  # (pred_len,)
        
        # If we had multi-step ground truth, store it for visualization
        if args.horizon > 1:
            # Get full ground truth for visualization
            pred_gt_all = pred_batch[0, 1:args.horizon+1].to(device)  # (horizon, pred_len, 1)
            pred_gt_all = pred_gt_all.squeeze(-1)  # (horizon, pred_len)
            pred_gt_all_list = []
            for h in range(pred_gt_all.shape[0]):
                pred_h_np = pred_gt_all[h].cpu().numpy().reshape(-1, 1)  # (pred_len, 1)
                pred_h_denorm = scaler.inverse_transform(pred_h_np)  # (pred_len, 1)
                pred_gt_all_list.append(torch.from_numpy(pred_h_denorm).squeeze(-1))  # (pred_len,)
            pred_gt_denorm_all = torch.stack(pred_gt_all_list, dim=0)  # (horizon, pred_len)
        else:
            pred_gt_denorm_all = pred_gt_denorm  # (pred_len,)
        
        # Debug: Output inference results dimensions
        print(f"  [DEBUG] Inference results dimensions:")
        print(f"    pred_pred: {pred_pred.shape}")
        print(f"    pred_gt_denorm: {pred_gt_denorm.shape}")
        
        # Calculate MSE for each prediction dimension (using denormalized values)
        # pred_pred is already (pred_len,) from test_forward_single_step
        pred_pred_first = pred_pred  # (pred_len,)
        pred_gt_first = pred_gt_denorm  # (pred_len,)
        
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
        # For visualization, ensure pred_pred has the same shape as pred_gt_denorm_all
        if args.horizon > 1:
            # If multi-step, only visualize first step (we only predicted first step)
            pred_pred_viz = pred_pred.unsqueeze(0)  # (1, pred_len)
            pred_gt_viz = pred_gt_denorm_all  # (horizon, pred_len)
        else:
            pred_pred_viz = pred_pred  # (pred_len,)
            pred_gt_viz = pred_gt_denorm  # (pred_len,)
        
        save_path = os.path.join(args.output_dir, f"batch_{batch_idx}_prediction.png")
        visualize_predictions(
            cgm=cgm_past_denorm,
            pred_gt=pred_gt_viz,
            pred_pred=pred_pred_viz,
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