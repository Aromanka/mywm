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
from pathlib import Path

import torch
import numpy as np
import torch.nn as nn
from torch.nn.utils.clip_grad import clip_grad_norm_

# Add parent directory to path to import PWM utilities
sys.path.insert(0, str(Path(__file__).parent.parent))

# Import PWM utilities (these are shared)
from pwm.utils.running_mean_std import RunningMeanStd
from torch.utils.data import DataLoader

# Import mywm modules
from mywm.world_model import WorldModel
from mywm.model_utils import Ensemble
from utils.dataloader import Dataset_WM


def load_dataset(path: str):
    """Load preprocessed dataset."""
    print(f"Loading dataset from: {path}")
    dataset = torch.load(path, weights_only=False)
    print(f"Dataset keys: {list(dataset.keys())}")
    print(f"Shapes: metadata={dataset['metadata'].shape}, cgm={dataset['obs'].shape}, action={dataset['action'].shape}, predict={dataset['pred'].shape}")
    return dataset


def create_world_model(
    ts_args,
    metadata_dim: int,
    cgm_dim: int,
    action_dim: int,
    device: str = "cuda",
) -> WorldModel:
    """Create world model using mywm.world_model.WorldModel."""
    print(f"Creating WorldModel: metadata_dim={metadata_dim}, cgm_dim={cgm_dim}, action_dim={action_dim}")
    if ts_args.task_name != "pretrain":
        raise ValueError(f"ts_args.task_name must be 'pretrain', but got {ts_args.task_name}")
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
    metadata: torch.Tensor = None,
    cgm: torch.Tensor = None,
    act: torch.Tensor = None,
    pred: torch.Tensor = None,
    gamma: float = 0.99,
):
    """
    Compute world model loss for pretraining (reconstruction loss).
    
    Args:
        wm: WorldModel instance
        metadata: Optional - not used in pretrain
        cgm: (batch_size, cgm_len, 1) - CGM sequence for pretraining
        act: Optional - not used in pretrain
        pred: Optional - not used in pretrain
        gamma: discount factor (not used in pretrain)
    
    Returns:
        total_loss, diff_loss, None
    """
    pred_cgm = wm.pretrain(cgm)
    diff_loss = torch.nn.functional.mse_loss(pred_cgm, cgm)
    
    total_loss = diff_loss
    
    return total_loss, diff_loss, None


def train_world_model(
    ts_args,
    dataset_path: str,
    output_dir: str,
    train_steps: int = 1000,
    batch_size: int = 256,
    horizon: int = 1,
    lr: float = 2e-3,
    grad_norm: float = 20.0,
    device: str = "cuda",
    save_interval: int = 100,
    scheduler_gamma: float = 1.0,
    scheduler_step_size: int = 1,
):
    """Train world model on preprocessed dataset."""
    
    # Setup checkpoint directory for pretrain
    pretrain_checkpoint_dir = "./outputs/pretrain_checkpoints"
    os.makedirs(pretrain_checkpoint_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Pretrain checkpoints will be saved to: {pretrain_checkpoint_dir}")
    
    # Load dataset to infer dimensions
    dataset_raw = load_dataset(dataset_path)
    metadata = dataset_raw["metadata"]  # (N, T, metadata_dim)
    cgm = dataset_raw["obs"]  # (N, T, cgm_dim, 1)
    action = dataset_raw["action"]  # (N, T, act_dim)
    pred = dataset_raw["pred"]  # (N, T, pred_total_dim, 1)
    
    # Infer dimensions
    N, T, metadata_dim = metadata.shape
    _, _, cgm_dim, _ = cgm.shape
    _, _, act_dim = action.shape
    # pred is 4D: (N, T, pred_total_dim, 1)
    pred_total_dim = pred.shape[-2]
    print(f"metadata_dim={metadata_dim}, cgm_dim={cgm_dim}, act_dim={act_dim}, pred_total_dim={pred_total_dim}")
    
    # Create world model
    wm = create_world_model(
        metadata_dim=metadata_dim,
        cgm_dim=cgm_dim,
        action_dim=act_dim,
        ts_args=ts_args,
    )
    
    # Create Dataset_WM for pretrain (use finetune mode but only use CGM)
    # For pretrain, we only need CGM data, so we use finetune mode but ignore pred
    print("Creating Dataset_WM...")
    train_dataset = Dataset_WM(
        data_path=dataset_path,
        mode='pretrain',
        batch_size=batch_size,
        cgm_len=cgm_dim,
        pred_len=None,  # Not used in pretrain, but required for Dataset_WM
        scale=True,
    )
    
    # Create DataLoader
    # Note: Dataset_WM.__getitem__ already returns batches, so we set DataLoader batch_size=1
    # and shuffle the dataset indices
    train_loader = DataLoader(
        train_dataset,
        batch_size=1,  # Dataset_WM already returns batches
        shuffle=True,
        num_workers=0,  # Set to 0 to avoid multiprocessing issues
        pin_memory=True if device.type == 'cuda' else False,
    )
    
    print(f"Dataset contains {len(train_dataset)} batches")
    
    # Optimizer
    optimizer = torch.optim.Adam(wm.parameters(), lr=lr)
    
    # Learning rate scheduler
    if scheduler_gamma < 1.0:
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=scheduler_step_size, gamma=scheduler_gamma
        )
        print(f"Learning rate scheduler enabled: gamma={scheduler_gamma}, step_size={scheduler_step_size}")
    else:
        scheduler = None
        print("Learning rate scheduler disabled (scheduler_gamma >= 1.0)")
    
    # Training loop
    print(f"\nStarting training for {train_steps} steps...")
    print("=" * 80)
    
    # Track best loss for saving best checkpoint
    best_loss = float('inf')
    
    # Create iterator for DataLoader
    data_iter = iter(train_loader)
    step = 0

    last_loss = 100
    
    while step < train_steps:
        try:
            # Get next batch from DataLoader
            batch = next(data_iter)
            # Dataset_WM returns (cgm_batch, pred_batch)
            # DataLoader with batch_size=1 adds an extra dimension, so we need to squeeze it
            # batch is a tuple: (cgm_batch, pred_batch) where each is (1, batch_size, cgm_len, 1)
            # cgm_batch, _ = batch  # cgm_batch: (1, batch_size, cgm_len, 1)
            cgm_batch = batch  # cgm_batch: (1, batch_size, cgm_len, 1)
            cgm_batch = cgm_batch.squeeze(0)  # Remove first dimension: (batch_size, cgm_len, 1)
            cgm_batch = cgm_batch.to(device)
            
            # Reshape for pretrain: (batch_size, cgm_len, 1) -> (batch_size, cgm_len)
            # The pretrain function expects (batch_size, input_len, num_features)
            # where num_features=1 for CGM
            # Actually, looking at world_model.py, pretrain expects (batch_size, input_len, num_features)
            # So (batch_size, cgm_len, 1) should be correct
            
        except StopIteration:
            # Restart iterator if we've exhausted the dataset
            data_iter = iter(train_loader)
            continue
        
        # Forward pass
        optimizer.zero_grad()
        # For pretrain, we only pass cgm_batch
        # compute_wm_loss expects (metadata, cgm, act, pred), but for pretrain we only use cgm
        loss, dyn_loss, pred_loss = compute_wm_loss(
            wm, 
            None,  # metadata not used in pretrain
            cgm_batch, 
            None,  # action not used in pretrain
            None   # pred not used in pretrain
        )
        
        # Backward pass
        loss.backward()
        grad_norm_val = clip_grad_norm_(wm.parameters(), grad_norm)
        optimizer.step()
        
        # Update learning rate
        if scheduler is not None:
            scheduler.step()
            current_lr = optimizer.param_groups[0]['lr']
        else:
            current_lr = lr
        
        # Increment step counter
        step += 1
        
        # Logging
        if step % 1 == 0:
            if dyn_loss > last_loss * 3.5:
                print(f"Abnormal Loss!")
                debug_log_dir = "logs"
                debug_log_path = os.path.join(debug_log_dir, "debug.log")
                os.makedirs(debug_log_dir, exist_ok=True)
                with open(debug_log_path, "a") as debug_log_f:
                    debug_log_f.write(
                        f"Step: {step}, "
                        f"Loss: {loss.item():.6f}, "
                        f"Dyn_loss: {dyn_loss:.6f}, "
                        f"Pred_loss: {None}, "
                        f"GradNorm: {grad_norm_val:.4f}, "
                        f"LR: {current_lr:.5e}\n")
                    
                    for i in range(cgm_batch.shape[0]):
                        cgm_arr = cgm_batch[i].detach().cpu().numpy()
                        debug_log_f.write(
                            f"  cgm_batch[{i}]: {np.array2string(cgm_arr, precision=3, separator=', ')}\n"
                        )
                input("# please check abnormal:")

            print(
                f"Step {step:5d}/{train_steps} | "
                f"Loss: {loss.item():.4f} | "
                f"Dyn: {dyn_loss:.4f} | "
                f"Pred: {None} | "
                f"Grad: {grad_norm_val:.2f} | "
                f"LR: {current_lr:.2e}"
            )

            last_loss = dyn_loss
        
        # Update best loss and save best checkpoint
        current_loss = loss.item()
        if current_loss < best_loss:
            best_loss = current_loss
            best_checkpoint_path = os.path.join(pretrain_checkpoint_dir, "ckpt_best.pth")
            # Save in format compatible with transfer_weights
            torch.save(wm.state_dict(), best_checkpoint_path)
            print(f"Saved best checkpoint (loss={best_loss:.4f}): {best_checkpoint_path}")
        
        # Save periodic checkpoint
        if step % save_interval == 0:
            # Save to pretrain_checkpoints directory with ckpt{step}.pth format
            checkpoint_path = os.path.join(pretrain_checkpoint_dir, f"ckpt{step}.pth")
            # Save in format compatible with transfer_weights
            torch.save(wm.state_dict(), checkpoint_path)
            print(f"Saved periodic checkpoint: {checkpoint_path}")
            
            # Also save full checkpoint to output_dir for backup
            full_checkpoint_path = os.path.join(output_dir, f"wm_step_{step}.pt")
            checkpoint_dict = {
                "world_model": wm.state_dict(),
                "optimizer": optimizer.state_dict(),
                "step": step,
                "loss": loss.item(),
            }
            if scheduler is not None:
                checkpoint_dict["scheduler"] = scheduler.state_dict()
            torch.save(checkpoint_dict, full_checkpoint_path)
    
    # Final save
    final_path = os.path.join(output_dir, "wm_final.pt")
    final_dict = {
        "world_model": wm.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": train_steps,
    }
    if scheduler is not None:
        final_dict["scheduler"] = scheduler.state_dict()
    torch.save(final_dict, final_path)
    print(f"\nTraining complete! Final model saved to: {final_path}")
    
    # Save final checkpoint to pretrain_checkpoints as well
    final_checkpoint_path = os.path.join(pretrain_checkpoint_dir, f"ckpt{train_steps}.pth")
    torch.save(wm.state_dict(), final_checkpoint_path)
    print(f"Final checkpoint saved to: {final_checkpoint_path}")
    print(f"Best checkpoint (loss={best_loss:.4f}) saved to: {os.path.join(pretrain_checkpoint_dir, 'ckpt_best.pth')}")
    
    return wm


# def build_setting(args):
#     setting = "{}_{}_{}_{}_il{}_ll{}_pl{}_dm{}_df{}_nh{}_el{}_dl{}_fc{}_dp{}_hdp{}_ep{}_bs{}_lr{}_ts{}_sc{}".format(
#         args.task_name,
#         args.model,
#         args.data,
#         args.features,
#         args.input_len,
#         args.label_len,
#         args.pred_len,
#         args.d_model,
#         args.d_ff,
#         args.n_heads,
#         args.e_layers,
#         args.d_layers,
#         args.factor,
#         args.dropout,
#         args.head_dropout,
#         args.train_epochs,
#         args.batch_size,
#         args.learning_rate,
#         args.time_steps,
#         args.scheduler,
#     )
#     return setting


def main():
    parser = argparse.ArgumentParser(description="Train World Model on preprocessed data")
    parser.add_argument("--data", required=True, help="Path to preprocessed dataset .pt file")
    parser.add_argument("--output-dir", default="checkpoints", help="Output directory for checkpoints")
    parser.add_argument("--train-steps", type=int, default=1000, help="Number of training steps")
    parser.add_argument("--batch-size", type=int, default=256, help="Batch size")
    parser.add_argument("--horizon", type=int, default=32, help="Horizon for world model training")
    parser.add_argument("--lr", type=float, default=2e-3, help="Learning rate")
    parser.add_argument("--grad-norm", type=float, default=20.0, help="Gradient clipping norm")
    parser.add_argument("--device", default="cuda", help="Device (cuda/cpu)")
    parser.add_argument("--save-interval", type=int, default=100, help="Save checkpoint every N steps")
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
    # parser.add_argument("--train_epochs", type=int, default=10, help="train epochs")
    # parser.add_argument(
    #     "--batch_size", type=int, default=32, help="batch size of train input data"
    # )
    parser.add_argument("--patience", type=int, default=3, help="early stopping patience")
    parser.add_argument(
        "--learning_rate", type=float, default=0.0001, help="optimizer learning rate"
    )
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
    parser.add_argument(
        "--time_steps", type=int, default=1000, help="time steps in diffusion"
    )
    parser.add_argument(
        "--scheduler", type=str, default="cosine", help="scheduler in diffusion"
    )

    parser.add_argument("--lr_decay", type=float, default=0.5, help="learning rate decay")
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

    
    args = parser.parse_args()
    
    train_world_model(
        ts_args=args,
        dataset_path=args.data,
        output_dir=args.output_dir,
        train_steps=args.train_steps,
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

