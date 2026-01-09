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
from mywm.fusion_model import FusionModel
from mywm.model_utils import Ensemble
from mywm.utils.tools import transfer_weights
from utils.dataloader import Dataset_WM_ALL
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
    metadata_dim: int,
    obs_dim: int,
    action_fd_dim: int,
    action_ex_dim: int,
    pred_dim: int,
    latent_dim: int,
    fwm_path: str,
    ewm_path: str,
    device: str = "cuda",
) -> FusionModel:
    units = [512, 512, 512]
    fusion_model = FusionModel(
        metadata_dim=metadata_dim,
        obs_dim=obs_dim,
        action_fd_dim=action_fd_dim,
        action_ex_dim=action_ex_dim,
        pred_dim=pred_dim,
        latent_dim=latent_dim,
        fwm_path=fwm_path,
        ewm_path=ewm_path,
        units=units,
    ).to(device)
    
    print(f"WorldModel created with {sum(p.numel() for p in fusion_model.parameters()):,} parameters")
    return fusion_model


def train_world_model(
    dataset_path: str,
    output_dir: str,
    fwm_path: str,
    ewm_path: str,
    train_epochs: int = 10,
    batch_size: int = 256,
    lr: float = 2e-3,
    grad_norm: float = 20.0,
    device: str = "cuda",
    save_interval: int = 1,
    scheduler_gamma: float = 1.0,
    scheduler_step_size: int = 100,
    input_len: int=288,
    pred_len: int=60,
    label_len: int=24
):
    """Train world model on preprocessed dataset."""
    
    # Setup
    pretrain_checkpoint_dir = os.path.join(output_dir, "pretrain")
    finetune_checkpoint_dir = os.path.join(output_dir, "finetune")
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Create dataset for finetune
    print("Creating Dataset_WM (finetune mode)...")
    pred_len_for_dataset = pred_len + label_len
    print(f"Using pred_len={pred_len_for_dataset} for Dataset_WM (should match --pred-dim from data generation)")
    train_dataset = Dataset_WM_ALL(
        data_path=dataset_path,
        batch_size=batch_size,
        cgm_len=input_len,
        pred_len=pred_len_for_dataset,  # Pass pred_len to extract only future predictions (pred_dim), excluding label_len overlap
        scale=True,
        device='cuda'
    )
    # Infer dimensions from dataset
    metadata_dim = train_dataset.metadata.shape[-1]
    obs_dim = train_dataset.obs.shape[2]
    action_fd_dim = train_dataset.action_fd.shape[-1]
    action_ex_dim = train_dataset.action_ex.shape[-1]
    pred_dim = train_dataset.pred.shape[-2]
    print(f"metadata_dim={metadata_dim}, obs_dim={obs_dim}, action_fd_dim={action_fd_dim}, action_ex_dim={action_ex_dim}, pred_dim={pred_dim}")
    
    # Create world model
    fusion_model = create_world_model(
        metadata_dim=metadata_dim,
        obs_dim=obs_dim,
        action_fd_dim=action_fd_dim,
        action_ex_dim=action_ex_dim,
        pred_dim=pred_dim,
        fwm_path=fwm_path,
        ewm_path=ewm_path,
        device=device,
    )
    
    # DataLoader: Dataset_WM already batches internally, so use batch_size=1 here
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True if device.type == 'cuda' else False,
    )
    
    # Optimizer
    optimizer = torch.optim.Adam(fusion_model.parameters(), lr=lr)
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
    current_lr = lr

    for epoch in range(train_epochs):
        epoch_loss = 0.0
        epoch_dyn_loss = 0.0
        epoch_pred_loss = 0.0
        num_batches_in_epoch = 0
        
        for batch_idx, batch in enumerate(train_loader):
            metadata_batch, obs_batch, action_fd_batch, action_ex_batch, pred_batch = batch

            metadata_batch = metadata_batch.squeeze(0)  # (batch, window, metadata_dim)
            obs_batch = obs_batch.squeeze(0)  # (batch, window, obs_dim, 2)
            action_fd_batch = action_fd_batch.squeeze(0)  # (batch, window, action_fd_dim)
            action_ex_batch = action_ex_batch.squeeze(0)  # (batch, window, action_ex_dim)
            pred_batch = pred_batch.squeeze(0)  # (batch, window, pred_len, 1)
            
            criterion = nn.MSELoss()
            pred_fwm, pred_ewm, pred_hat = fusion_model.forward(obs_batch, action_fd_batch, action_ex_batch, metadata_batch)
            with torch.no_grad():
                loss_fwm = nn.functional.mse_loss(pred_fwm, pred_batch)
                loss_ewm = nn.functional.mse_loss(pred_ewm, pred_batch)
            loss = criterion(pred_hat, pred_batch)
            loss.backward()
            # grad_norm_val = clip_grad_norm_(fusion_model.parameters(), grad_norm)
            optimizer.step()
            
            if step % 10 == 0:
                print(f"Epoch {epoch+1}/{train_epochs}"
                f"| Step {step:5d}/{total_steps}"
                f"| Loss: {loss.item():.4f}"
                f"| FWM Loss: {loss_fwm.item():.4f}"
                f"| EWM Loss: {loss_ewm.item():.4f}"
                )
            step += 1
            if scheduler is not None:
                scheduler.step()
            epoch_loss += loss.item()
            num_batches_in_epoch += 1
        
        # Epoch summary
        avg_epoch_loss = epoch_loss / num_batches_in_epoch
        print(
            f"Epoch {epoch+1}/{train_epochs} completed | "
            f"Avg Loss: {avg_epoch_loss:.4f}"
        )
        
        # Save checkpoint
        if (epoch + 1) % save_interval == 0:
            checkpoint_path = os.path.join(finetune_checkpoint_dir, f"wm_epoch_{epoch+1}.pt")
            checkpoint_dict = {
                "fusion_model": fusion_model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch + 1,
                "step": step,
                "loss": avg_epoch_loss,
            }
            if scheduler is not None:
                checkpoint_dict["scheduler"] = scheduler.state_dict()
            torch.save(checkpoint_dict, checkpoint_path)
            print(f"Saved checkpoint: {checkpoint_path}")
    
    # Final save
    final_path = os.path.join(finetune_checkpoint_dir, "wm_final.pt")
    final_dict = {
        "fusion_model": fusion_model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": train_epochs,
        "step": step,
    }
    if scheduler is not None:
        final_dict["scheduler"] = scheduler.state_dict()
    torch.save(final_dict, final_path)
    print(f"\nTraining complete! Final model saved to: {final_path}")
    
    return fusion_model


def main():
    parser = argparse.ArgumentParser(description="Train World Model on preprocessed data")
    parser.add_argument("--data", required=True, help="Path to preprocessed dataset .pt file")
    parser.add_argument("--output-dir", default="checkpoints", help="Output directory for checkpoints")
    parser.add_argument("--fwm-dir", default="diet world model checkpoints", help="Output directory for checkpoints")
    parser.add_argument("--ewm-dir", default="exercise world model checkpoints", help="Output directory for checkpoints")
    parser.add_argument("--train-epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=256, help="Batch size")
    parser.add_argument("--horizon", type=int, default=32, help="Horizon for world model training")
    parser.add_argument("--lr", type=float, default=2e-3, help="Learning rate")
    parser.add_argument("--grad-norm", type=float, default=20.0, help="Gradient clipping norm")
    parser.add_argument("--device", default="cuda", help="Device (cuda/cpu)")
    parser.add_argument("--save-interval", type=int, default=1, help="Save checkpoint every N epochs")
    parser.add_argument("--scheduler-gamma", type=float, default=1.0, help="Learning rate decay factor (1.0 = no decay, <1.0 = decay)")
    parser.add_argument("--scheduler-step-size", type=int, default=1, help="Number of steps between learning rate decay")
    # parser.add_argument("--latent-dim", type=int, default=128, help="Number of steps between learning rate decay")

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

    parser.add_argument('--fwm', type=str, required=True, help='mask ratio')
    
    train_world_model(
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
        scheduler_step_size=args.scheduler_step_size
    )

if __name__ == "__main__":
    main()

