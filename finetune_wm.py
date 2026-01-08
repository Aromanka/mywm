#!/usr/bin/env python3
"""
Simplified training script for World Model using mywm modules.

This script trains a world model on preprocessed data without requiring Hydra configs.
It uses only files from mywm/ directory.

Usage:
    python train_wm.py \
        --data encoded_data/dataset.pt \
        --output-dir checkpoints \
        --pretrain-steps 1000 \
        --epochs 100 \
        --horizon 32
"""

import argparse
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.nn.utils.clip_grad import clip_grad_norm_

# Add parent directory to path to import PWM utilities
sys.path.insert(0, str(Path(__file__).parent.parent))

# Import mywm modules
from mywm.world_model import WorldModel
from mywm.model_utils import Ensemble
from mywm.utils.tools import transfer_weights
from utils.dataloader import Dataset_WM
from utils.tools import format_time
from torch.utils.data import DataLoader


def load_dataset(path: str):
    """Load preprocessed dataset."""
    print(f"Loading dataset from: {path}")
    dataset = torch.load(path, weights_only=False)
    print(f"Dataset keys: {list(dataset.keys())}")
    print(f"Shapes: metadata={dataset['metadata'].shape}, cgm={dataset['obs'].shape}, action={dataset['action'].shape}, predict={dataset['pred'].shape}")
    return dataset


def save_ts_args(ts_args):
    """Convert ts_args (SimpleNamespace) to dictionary for saving."""
    return {
        "input_len": ts_args.input_len,
        "pred_len": ts_args.pred_len,
        "d_model": ts_args.d_model,
        "n_heads": ts_args.n_heads,
        "e_layers": ts_args.e_layers,
        "d_layers": ts_args.d_layers,
        "d_ff": ts_args.d_ff,
        "dropout": ts_args.dropout,
        "head_dropout": ts_args.head_dropout,
        "patch_len": ts_args.patch_len,
        "stride": ts_args.stride,
        "time_steps": ts_args.time_steps,
        "scheduler": ts_args.scheduler,
        "task_name": ts_args.task_name,
        "use_norm": ts_args.use_norm,
    }


def create_world_model(
    ts_args,
    metadata_dim: int,
    cgm_dim: int,
    action_dim: int,
    device: str = "cuda",
) -> WorldModel:
    """Create world model using mywm.world_model.WorldModel."""
    print(f"Creating WorldModel: metadata_dim={metadata_dim}, cgm_dim={cgm_dim}, action_dim={action_dim}")
    if ts_args.task_name != "finetune":
        raise ValueError(f"ts_args.task_name must be 'finetune', but got {ts_args.task_name}")
    else:
        print(f"[DEBUG]: ts_args.task_name = {ts_args.task_name}")
    
    wm = WorldModel(
        metadata_dim=metadata_dim,
        cgm_dim=cgm_dim,
        action_dim=action_dim,
        ts_args=ts_args,
    ).to(device)
    
    print(f"WorldModel created with {sum(p.numel() for p in wm.parameters()):,} parameters")
    return wm


def compute_wm_loss(
    wm: WorldModel,
    metadata: torch.Tensor,
    cgm: torch.Tensor,
    act: torch.Tensor,
    pred: torch.Tensor,
    pred_len:int,
    gamma: float = 0.99,
):
    """
    Compute world model loss (dynamics + reward prediction).
    
    Args:
        wm: WorldModel instance
        metadata: (horizon+1, batch_size, metadata_dim) - metadata
        cgm: (horizon+1, batch_size, cgm_dim, num_features) - cgm
        act: (horizon, batch_size, act_dim) - actions
        pred: (horizon, batch_size, pred_dim) - predicted cgm values
        gamma: discount factor
    
    Returns:
        total_loss, dynamics_loss, reward_loss
    """
    # Timer checkpoint: function start
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t_start = time.time()
    
    # todo: 检查累积loss
    # obs = torch.cat([metadata, cgm], dim=-1)
    horizon_full, batch_size, _, cgm_features = cgm.shape
    assert horizon_full >= 2, "Need at least horizon+1 observations"
    horizon = horizon_full - 1  # Actual horizon for transitions
    if torch.isnan(cgm).any():
        raise ValueError(f"cgm contains NaN values")
    if torch.isnan(act).any():
        raise ValueError(f"act contains NaN values")
    if torch.isnan(pred).any():
        raise ValueError(f"pred contains NaN values")
    
    discount = (
        (gamma ** torch.arange(horizon, device=cgm.device))
        .view((horizon, 1, 1))
    )
    
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t_after_init = time.time()
    print(f"[TIMING] Initialization: {t_after_init - t_start:.4f}s")
    
    def _prepare_cgm_input(x: torch.Tensor) -> torch.Tensor:
        if len(x.shape) == 2:
            a, b = x.shape
            x = x.reshape(a, b, 1)
        return x  # (a*b, c, 1)
    
    # Compute targets: encode next observations（保持原逻辑，只编码起点和后续整体）
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t_encode_start = time.time()
    
    with torch.no_grad():
        next_z = []
        for metadata_i, cgm_i in zip(metadata[1:], cgm[1:]):
            cgm_i = _prepare_cgm_input(cgm_i)
            next_z.append(wm.encode(None, cgm_i))
        next_z = torch.stack(next_z, dim=0)
    
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t_encode_end = time.time()
    print(f"[TIMING] Encode next observations (horizon={horizon}): {t_encode_end - t_encode_start:.4f}s")
    
    # Latent rollout（保持原逻辑，仅编码首步）
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t_encode_0_start = time.time()
    
    cgm_0 = _prepare_cgm_input(cgm[0])
    z = wm.encode(None, cgm_0)
    
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t_encode_0_end = time.time()
    print(f"[TIMING] Encode initial cgm_0: {t_encode_0_end - t_encode_0_start:.4f}s")
    
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t_dynamics_start = time.time()
    
    dynamics_loss = 0.0
    for t in range(horizon):
        # print(f"[DEBUG]: z.shape = {z.shape}, next_z[t].shape = {next_z[t].shape}")
        z_next_pred = wm.next(z, act[t])
        dynamics_loss += torch.nn.functional.mse_loss(z_next_pred, next_z[t]) * (gamma ** t)
        z = z_next_pred
    
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t_dynamics_end = time.time()
    print(f"[TIMING] Dynamics loss computation (horizon={horizon}): {t_dynamics_end - t_dynamics_start:.4f}s")
    
    # prediction: need to reconstruct zs for prediction computation
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t_reconstruct_zs_start = time.time()
    
    zs = torch.empty(horizon + 1, batch_size*cgm_features, next_z.shape[-2], next_z.shape[-1], device=cgm.device)
    z_encoded_0 = wm.encode(None, cgm_0)
    zs[0] = z_encoded_0
    for t in range(horizon):
        zs[t + 1] = wm.next(zs[t], act[t])
    
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t_reconstruct_zs_end = time.time()
    print(f"[TIMING] Reconstruct zs (horizon={horizon}): {t_reconstruct_zs_end - t_reconstruct_zs_start:.4f}s")
    
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t_predict_start = time.time()
    
    pred_hat = []
    for t in range(horizon):
        pred_t = wm.predict(zs[t], act[t], batch_size)[:, -pred_len: , 0].squeeze(-1)
        pred_hat.append(pred_t)
    pred_hat = torch.stack(pred_hat, dim=0)

    predict_loss = ((pred_hat - pred[1:]) ** 2 * discount).mean()
    # print(f"[DEBUG]: discount = {discount}, discount_mean = {discount.mean()}")
    
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t_predict_end = time.time()
    print(f"[TIMING] Prediction computation (horizon={horizon}): {t_predict_end - t_predict_start:.4f}s")
    
    total_loss = dynamics_loss + predict_loss
    total_loss /= horizon
    
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t_end = time.time()
    print(f"[TIMING] Total compute_wm_loss time: {t_end - t_start:.4f}s")
    print(f"[TIMING] Breakdown - Encode: {t_encode_end - t_encode_start:.4f}s, "
          f"Dynamics: {t_dynamics_end - t_dynamics_start:.4f}s, "
          f"Reconstruct zs: {t_reconstruct_zs_end - t_reconstruct_zs_start:.4f}s, "
          f"Predict: {t_predict_end - t_predict_start:.4f}s")
    
    return total_loss, dynamics_loss / horizon, predict_loss.item() / horizon


def train_world_model(
    ts_args,
    dataset_path: str,
    output_dir: str,
    train_epochs: int = 10,
    batch_size: int = 256,
    horizon: int = 32,
    lr: float = 2e-3,
    grad_norm: float = 20.0,
    device: str = "cuda",
    save_interval: int = 1,
    scheduler_gamma: float = 1.0,
    scheduler_step_size: int = 100,
):
    """Train world model on preprocessed dataset."""
    
    # Setup
    pretrain_checkpoint_dir = os.path.join(output_dir, "pretrain")
    finetune_checkpoint_dir = os.path.join(output_dir, "finetune")
    # os.makedirs(pretrain_checkpoint_dir, exist_ok=True)
    os.makedirs(finetune_checkpoint_dir, exist_ok=True)
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Create dataset for finetune
    print("Creating Dataset_WM (finetune mode)...")
    pred_len_for_dataset = ts_args.pred_len + ts_args.label_len
    print(f"Using pred_len={pred_len_for_dataset} for Dataset_WM (should match --pred-dim from data generation)")
    train_dataset = Dataset_WM(
        data_path=dataset_path,
        mode='finetune',
        batch_size=batch_size,
        horizon=horizon,
        cgm_len=ts_args.input_len,
        # pred_len=pred_len_for_dataset,  # Pass pred_len to extract only future predictions (pred_dim), excluding label_len overlap
        scale=True,
    )
    # Infer dimensions from dataset
    metadata_dim = train_dataset.metadata.shape[-1]
    cgm_dim = train_dataset.obs.shape[2]
    act_dim = train_dataset.action.shape[-1]
    pred_dim = train_dataset.pred.shape[-2]
    print(f"metadata_dim={metadata_dim}, cgm_dim={cgm_dim}, act_dim={act_dim}, pred_dim={pred_dim}")
    
    # Create world model
    wm = create_world_model(
        metadata_dim=metadata_dim,
        cgm_dim=cgm_dim,
        action_dim=act_dim,
        ts_args=ts_args,
        device=device,
    )
    
    # default_pretrain_path = "./outputs/pretrain_checkpoints/ckpt_best.pth"
    default_pretrain_path = os.path.join(pretrain_checkpoint_dir, "ckpt_best.pth")
    if os.path.exists(default_pretrain_path):
        print(f"Loading pretrain weights from default path: {default_pretrain_path}")
        wm = transfer_weights(default_pretrain_path, wm, exclude_head=True, device=device)
        print("Pretrain weights loaded successfully!")
    else:
        print(f"Default pretrain checkpoint not found at: {default_pretrain_path}")
        print("Continuing training without pretrain weights...")
    
    # DataLoader: Dataset_WM already batches internally, so use batch_size=1 here
    train_loader = DataLoader(
        train_dataset,
        batch_size=1,
        shuffle=True,
        num_workers=0,
        pin_memory=True if device.type == 'cuda' else False,
    )
    
    # Optimizer
    optimizer = torch.optim.Adam(wm.parameters(), lr=lr)
    print(f"learning rate = {lr}")
    
    # Learning rate scheduler
    if scheduler_gamma < 1.0:
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=scheduler_step_size, gamma=scheduler_gamma
        )
        print(f"Learning rate scheduler enabled: gamma={scheduler_gamma}, step_size={scheduler_step_size}")
    else:
        scheduler = None
        print("Learning rate scheduler disabled (scheduler_gamma >= 1.0)")
    
    # Calculate number of batches per epoch
    num_batches = len(train_loader)
    total_steps = train_epochs * num_batches
    
    # Training loop
    print(f"\nStarting training for {train_epochs} epochs ({num_batches} batches per epoch, {total_steps} total steps)...")
    print("=" * 80)
    
    step = 0
    # Timing variables
    training_start_time = time.time()
    last_log_time = training_start_time
    step_times = []  # Store time for each 10-step interval

    for epoch in range(train_epochs):
        epoch_loss = 0.0
        epoch_dyn_loss = 0.0
        epoch_pred_loss = 0.0
        num_batches_in_epoch = 0
        
        for batch_idx, batch in enumerate(train_loader):
            # Dataset returns shapes:
            # metadata: (1, batch, window, metadata_dim)
            # cgm: (1, batch, window, cgm_len, 1)
            # action: (1, batch, window, act_dim)
            # pred: (1, batch, window, pred_len, 1)
            metadata_batch, cgm_batch, act_batch, pred_batch = batch
            metadata_batch = metadata_batch.squeeze(0)  # (batch, window, metadata_dim)
            cgm_batch = cgm_batch.squeeze(0)  # (batch, window, cgm_len, 1)
            act_batch = act_batch.squeeze(0)  # (batch, window, act_dim)
            pred_batch = pred_batch.squeeze(0)  # (batch, window, pred_len, 1)
            
            # Permute to (window, batch, dim)
            metadata_batch = metadata_batch.permute(1, 0, 2).to(device)  # (window, batch, metadata_dim)
            cgm_batch = cgm_batch.permute(1, 0, 2, 3).to(device)  # (window, batch, cgm_dim, num_features)
            act_batch = act_batch.permute(1, 0, 2).to(device)  # (window, batch, act_dim)
            pred_batch = pred_batch.squeeze(-1).permute(1, 0, 2).to(device)  # (window, batch, pred_len)
            
            # Forward pass
            optimizer.zero_grad()
            with torch.autograd.set_detect_anomaly(True):
                loss, dyn_loss, pred_loss = compute_wm_loss(wm,
                    metadata_batch,
                    cgm_batch,
                    act_batch,
                    pred_batch,
                    pred_len=pred_dim,
                )
                
                # Backward pass
                loss.backward()
                grad_norm_val = clip_grad_norm_(wm.parameters(), grad_norm)
                optimizer.step()
            
            # Get current learning rate (scheduler will be updated at end of epoch)
            if scheduler is not None and step % scheduler_step_size == 0 and step>0:
                scheduler.step()
                current_lr = optimizer.param_groups[0]['lr']
            
            step += 1
            epoch_loss += loss.item()
            epoch_dyn_loss += dyn_loss
            epoch_pred_loss += pred_loss
            num_batches_in_epoch += 1
            
            # Logging
            if step % 10 == 0:
                # Calculate timing
                current_time = time.time()
                elapsed_since_last = current_time - last_log_time
                step_times.append(elapsed_since_last)
                
                # Calculate average time per 10 steps
                avg_time_per_10steps = sum(step_times) / len(step_times) if step_times else elapsed_since_last
                avg_time_per_step = avg_time_per_10steps / 10.0
                
                # Calculate remaining steps and estimated time
                remaining_steps = total_steps - step
                estimated_remaining_time = remaining_steps * avg_time_per_step
                
                print(
                    f"Epoch {epoch+1}/{train_epochs} | "
                    f"Step {step:5d}/{total_steps} | "
                    f"Loss: {loss.item():.4f} | "
                    f"Dyn: {dyn_loss:.4f} | "
                    f"Pred: {pred_loss:.4f} | "
                    f"Grad: {grad_norm_val:.2f} | "
                    f"LR: {current_lr:.2e} | "
                    f"Time: {format_time(elapsed_since_last)}/10steps | "
                    f"Avg: {format_time(avg_time_per_step)}/step | "
                    f"ETA: {format_time(estimated_remaining_time)}"
                )
                
                last_log_time = current_time
        
            # Update learning rate scheduler at end of epoch (not per batch!)
            if scheduler is not None and step % scheduler_step_size == 0 and step>0:
                scheduler.step()
                current_lr = optimizer.param_groups[0]['lr']
                # print(f"Epoch {epoch+1} completed - Learning rate updated to: {current_lr:.2e}")
        
        # Epoch summary
        avg_epoch_loss = epoch_loss / num_batches_in_epoch
        avg_epoch_dyn_loss = epoch_dyn_loss / num_batches_in_epoch
        avg_epoch_pred_loss = epoch_pred_loss / num_batches_in_epoch
        print(
            f"Epoch {epoch+1}/{train_epochs} completed | "
            f"Avg Loss: {avg_epoch_loss:.4f} | "
            f"Avg Dyn: {avg_epoch_dyn_loss:.4f} | "
            f"Avg Pred: {avg_epoch_pred_loss:.4f}"
        )
        
        # Save checkpoint
        if (epoch + 1) % save_interval == 0:
            checkpoint_path = os.path.join(finetune_checkpoint_dir, f"wm_epoch_{epoch+1}.pt")
            checkpoint_dict = {
                "world_model": wm.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch + 1,
                "step": step,
                "loss": avg_epoch_loss,
                "ts_args": save_ts_args(ts_args),
                "metadata_dim": metadata_dim,
                "cgm_dim": cgm_dim,
                "action_dim": act_dim,
                "pred_dim": pred_dim,
            }
            if scheduler is not None:
                checkpoint_dict["scheduler"] = scheduler.state_dict()
            torch.save(checkpoint_dict, checkpoint_path)
            print(f"Saved checkpoint: {checkpoint_path}")
    
    # Final save
    final_path = os.path.join(finetune_checkpoint_dir, "wm_final.pt")
    final_dict = {
        "world_model": wm.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": train_epochs,
        "step": step,
        "ts_args": save_ts_args(ts_args),
        "metadata_dim": metadata_dim,
        "cgm_dim": cgm_dim,
        "action_dim": act_dim,
        "pred_dim": pred_dim,
    }
    if scheduler is not None:
        final_dict["scheduler"] = scheduler.state_dict()
    torch.save(final_dict, final_path)
    print(f"\nTraining complete! Final model saved to: {final_path}")
    
    return wm


def main():
    parser = argparse.ArgumentParser(description="Train World Model on preprocessed data")
    parser.add_argument("--data", required=True, help="Path to preprocessed dataset .pt file")
    parser.add_argument("--output-dir", default="checkpoints", help="Output directory for checkpoints")
    parser.add_argument("--train-epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=256, help="Batch size")
    parser.add_argument("--horizon", type=int, default=32, help="Horizon for world model training")
    parser.add_argument("--lr", type=float, default=2e-3, help="Learning rate")
    parser.add_argument("--grad-norm", type=float, default=20.0, help="Gradient clipping norm")
    parser.add_argument("--device", default="cuda", help="Device (cuda/cpu)")
    parser.add_argument("--save-interval", type=int, default=1, help="Save checkpoint every N epochs")
    parser.add_argument("--scheduler-gamma", type=float, default=1.0, help="Learning rate decay factor (1.0 = no decay, <1.0 = decay)")
    parser.add_argument("--scheduler-step-size", type=int, default=1, help="Number of steps between learning rate decay")

    # TimeDART config:
    parser.add_argument(
        "--task_name",
        type=str,
        required=True,
        default="pretrain",
        help="task name, options:[pretrain, finetune]",
    )
    parser.add_argument("--downstream_task", type=str, default="forecast", help="downstream task, options:[forecasting, classification]")
    parser.add_argument("--is_training", type=int, default=1, help="status")
    # parser.add_argument(
    #     "--model_id", type=str, required=True, default="TimeDART", help="model id"
    # )
    # parser.add_argument(
    #     "--model", type=str, required=True, default="TimeDART", help="model name"
    # )
    # parser.add_argument(
    #     "--llm_path", type=str, default="Qwen/Qwen2.5-0.5B", help="llm model path"
    # )
    # parser.add_argument(
    #     "--backbone", type=str, default="Qwen2.5-0.5B", help="backbone model name"
    # )
    # data loader
    # parser.add_argument(
    #     "--data", type=str, required=True, default="ETTh1", help="dataset type"
    # )
    parser.add_argument(
        "--root_path", type=str, default="./datasets", help="root path of the data file"
    )
    # parser.add_argument("--data_path", type=str, default="ETTh1.csv", help="data file")
    parser.add_argument(
        "--features",
        type=str,
        default="M",
        help="forecasting task, options:[M, S, MS]; M:multivariate predict multivariate, S:univariate predict univariate, MS:multivariate predict univariate",
    )
    parser.add_argument(
        "--target", type=str, default="OT", help="target feature in S or MS task"
    )
    parser.add_argument(
        "--freq",
        type=str,
        default="h",
        help="freq for time features encoding, options:[s:secondly, t:minutely, h:hourly, d:daily, b:business days, w:weekly, m:monthly], you can also use more detailed freq like 15min or 3h",
    )
    parser.add_argument(
        "--checkpoints",
        type=str,
        default="./outputs/checkpoints/",
        help="location of model fine-tuning checkpoints",
    )
    parser.add_argument(
        "--pretrain_checkpoints",
        type=str,
        default="./outputs/pretrain_checkpoints/",
        help="location of model pre-training checkpoints",
    )
    parser.add_argument(
        "--transfer_checkpoints",
        type=str,
        default="ckpt_best.pth",
        help="checkpoints we will use to finetune, options:[ckpt_best.pth, ckpt10.pth, ckpt20.pth...]",
    )
    parser.add_argument(
        "--load_checkpoints", type=str, default=None, help="location of model checkpoints"
    )
    parser.add_argument(
        "--select_channels",
        type=float,
        default=1,
        help="select the rate of channels to train",
    )
    parser.add_argument(
        "--use_norm",
        type=int,
        default=1,
        help="use normalization",
    )
    parser.add_argument(
        "--accumulation_steps",
        type=int,
        default=4,
        help="number of accumulation steps",
    )

    # forecasting task
    parser.add_argument("--seq_len", type=int, default=336, help="input sequence length")
    parser.add_argument("--input_len", type=int, default=336, help="input sequence length")
    parser.add_argument("--label_len", type=int, default=0, help="start token length")
    parser.add_argument(
        "--pred_len", type=int, default=96, help="prediction sequence length"
    )
    parser.add_argument(
        "--cgm_len", type=int, default=96, help="CGM sequence length"
    )
    parser.add_argument(
        "--test_pred_len", type=int, default=96, help="test prediction sequence length"
    )
    parser.add_argument(
        "--seasonal_patterns", type=str, default="Monthly", help="subset for M4"
    )

    # model define
    parser.add_argument("--top_k", type=int, default=5, help="for TimesBlock")
    parser.add_argument("--num_kernels", type=int, default=3, help="for Inception")
    parser.add_argument("--enc_in", type=int, default=7, help="encoder input size")
    parser.add_argument("--dec_in", type=int, default=7, help="decoder input size")
    parser.add_argument("--c_out", type=int, default=7, help="output size")
    parser.add_argument("--d_model", type=int, default=512, help="dimension of model")
    parser.add_argument("--n_heads", type=int, default=8, help="num of heads")
    parser.add_argument("--e_layers", type=int, default=2, help="num of encoder layers")
    parser.add_argument("--d_layers", type=int, default=1, help="num of decoder layers")
    parser.add_argument("--d_ff", type=int, default=2048, help="dimension of fcn")
    parser.add_argument(
        "--moving_avg", type=int, default=25, help="window size of moving average"
    )
    parser.add_argument("--factor", type=int, default=1, help="attn factor")
    parser.add_argument(
        "--distil",
        action="store_false",
        help="whether to use distilling in encoder, using this argument means not using distilling",
        default=True,
    )
    parser.add_argument("--dropout", type=float, default=0.1, help="dropout")
    parser.add_argument(
        "--fc_dropout", type=float, default=0, help="fully connected dropout"
    )
    parser.add_argument("--head_dropout", type=float, default=0.1, help="head dropout")
    parser.add_argument(
        "--embed",
        type=str,
        default="timeF",
        help="time features encoding, options:[timeF, fixed, learned]",
    )
    parser.add_argument("--activation", type=str, default="gelu", help="activation")
    parser.add_argument(
        "--output_attention",
        action="store_true",
        help="whether to output attention in ecoder",
    )
    parser.add_argument(
        "--individual", type=int, default=0, help="individual head; True 1 False 0"
    )
    parser.add_argument("--pct_start", type=float, default=0.3, help="pct_start")
    parser.add_argument("--patch_len", type=int, default=12, help="path length")
    parser.add_argument("--stride", type=int, default=12, help="stride")

    # optimization
    parser.add_argument(
        "--num_workers", type=int, default=5, help="data loader num workers"
    )
    parser.add_argument("--itr", type=int, default=1, help="experiments times")
    # parser.add_argument(
    #     "--batch_size", type=int, default=32, help="batch size of train input data"
    # )
    parser.add_argument("--patience", type=int, default=3, help="early stopping patience")
    # parser.add_argument(
    #     "--learning_rate", type=float, default=0.0001, help="optimizer learning rate"
    # )
    parser.add_argument("--des", type=str, default="test", help="exp description")
    parser.add_argument("--loss", type=str, default="MSE", help="loss function")
    parser.add_argument("--lradj", type=str, default="decay", help="adjust learning rate")
    parser.add_argument(
        "--use_amp",
        action="store_true",
        help="use automatic mixed precision training",
        default=False,
    )

    # GPU
    parser.add_argument("--use_gpu", type=bool, default=True, help="use gpu")
    parser.add_argument("--gpu", type=int, default=0, help="gpu")
    parser.add_argument(
        "--use_multi_gpu", action="store_true", help="use multiple gpus", default=False
    )
    # parser.add_argument(
    #     "--devices", type=str, default="0", help="device ids of multile gpus"
    # )

    # Pre-train
    # parser.add_argument(
    #     "--time_steps", type=int, default=1000, help="time steps in diffusion"
    # )
    parser.add_argument(
        "--scheduler", type=str, default="cosine", help="scheduler in diffusion"
    )

    # parser.add_argument("--lr_decay", type=float, default=0.5, help="learning rate decay")
    parser.add_argument("--mask_ratio", type=float, default=1.0, help="mask ratio")

    # Classification
    parser.add_argument("--num_classes", type=int, default=6, help="number of classes")

    ## SimMTM 
    # Pre-train
    parser.add_argument('--lm', type=int, default=3, help='average masking length')
    parser.add_argument('--positive_nums', type=int, default=3, help='masking series numbers')
    parser.add_argument('--rbtp', type=int, default=1, help='0: rebuild the embedding of oral series; 1: rebuild oral series')
    parser.add_argument('--temperature', type=float, default=0.2, help='temperature')
    parser.add_argument('--masked_rule', type=str, default='geometric', help='geometric, random, masked tail, masked head')
    parser.add_argument('--mask_rate', type=float, default=0.5, help='mask ratio')


    args = parser.parse_args()
    args.use_gpu = True if torch.cuda.is_available() and args.use_gpu else False

    if args.use_gpu and args.use_multi_gpu:
        args.devices = args.devices.replace(" ", "")
        device_ids = args.devices.split(",")
        args.device_ids = [int(id_) for id_ in device_ids]

    print("Args in experiment:")
    print(args)
    
    # Use train_epochs from args (supports both --train-epochs and --train_epochs)
    train_epochs = getattr(args, 'train_epochs', 10)
    
    train_world_model(
        ts_args=args,
        dataset_path=args.data,
        output_dir=args.output_dir,
        train_epochs=train_epochs,
        batch_size=args.batch_size,
        horizon=args.horizon,
        lr=args.lr,
        grad_norm=args.grad_norm,
        device=args.device,
        save_interval=args.save_interval,
        scheduler_gamma=args.scheduler_gamma,
        scheduler_step_size=args.scheduler_step_size,
    )

if __name__ == "__main__":
    main()

