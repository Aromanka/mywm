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
import torch.nn as nn
from torch.nn.utils.clip_grad import clip_grad_norm_

# Add parent directory to path to import PWM utilities
sys.path.insert(0, str(Path(__file__).parent.parent))

# Import PWM utilities (these are shared)
from pwm.utils.buffer import Buffer
from pwm.utils.running_mean_std import RunningMeanStd

# Import mywm modules
from mywm.world_model import WorldModel
from mywm.model_utils import Ensemble


def load_dataset(path: str):
    """Load preprocessed dataset."""
    print(f"Loading dataset from: {path}")
    dataset = torch.load(path, weights_only=False)
    print(f"Dataset keys: {list(dataset.keys())}")
    print(f"Shapes: obs={dataset['obs'].shape}, action={dataset['action'].shape}, reward={dataset['reward'].shape}")
    return dataset


def create_world_model(
    obs_dim: int,
    action_dim: int,
    latent_dim: int = 512,
    units: list = [512, 512, 512],
    encoder_units: list = [512, 512],
    device: str = "cuda",
) -> WorldModel:
    """Create world model using mywm.world_model.WorldModel."""
    print(f"Creating WorldModel: obs_dim={obs_dim}, action_dim={action_dim}, latent_dim={latent_dim}")
    
    # Default encoder config
    encoder_cfg = {
        "last_layer": "linear",
        "last_layer_kwargs": {},
    }
    
    # Default dynamics config
    dynamics_cfg = {
        "last_layer": "linear",
        "last_layer_kwargs": {},
    }
    
    # Default reward config (scalar output, no bins)
    reward_cfg = {
        "last_layer": "linear",
        "last_layer_kwargs": {},
    }
    
    wm = WorldModel(
        observation_dim=obs_dim,
        action_dim=action_dim,
        latent_dim=latent_dim,
        units=units,
        encoder_units=encoder_units,
        encoder=encoder_cfg,
        dynamics=dynamics_cfg,
        reward=reward_cfg,
        num_bins=None,  # Scalar reward
        vmin=None,
        vmax=None,
        multitask=False,
    ).to(device)
    
    print(f"WorldModel created with {sum(p.numel() for p in wm.parameters()):,} parameters")
    return wm


def compute_wm_loss(wm: WorldModel, obs: torch.Tensor, act: torch.Tensor, rew: torch.Tensor, gamma: float = 0.99):
    """
    Compute world model loss (dynamics + reward prediction).
    
    Args:
        wm: WorldModel instance
        obs: (horizon+1, batch_size, obs_dim) - observations
        act: (horizon, batch_size, act_dim) - actions
        rew: (horizon, batch_size) - rewards
        gamma: discount factor
    
    Returns:
        total_loss, dynamics_loss, reward_loss
    """
    horizon_full, batch_size, _ = obs.shape
    assert horizon_full >= 2, "Need at least horizon+1 observations"
    horizon = horizon_full - 1  # Actual horizon for transitions
    
    discount = (
        (gamma ** torch.arange(horizon, device=obs.device))
        .view((horizon, 1, 1))
    )
    
    # Compute targets: encode next observations
    with torch.no_grad():
        next_z = wm.encode(obs[1:], task=None)
    
    # Latent rollout
    z = wm.encode(obs[0], task=None)
    dynamics_loss = 0.0
    
    for t in range(horizon):
        z_next_pred = wm.next(z, act[t], task=None)
        dynamics_loss += torch.nn.functional.mse_loss(z_next_pred, next_z[t]) * (gamma ** t)
        z = z_next_pred
    
    # Reward prediction: need to reconstruct zs for reward computation
    zs = torch.empty(horizon + 1, batch_size, next_z.shape[-1], device=obs.device)
    zs[0] = wm.encode(obs[0], task=None)
    for t in range(horizon):
        zs[t + 1] = wm.next(zs[t], act[t], task=None)
    
    rew_hat = wm.reward(zs[:-1], act, task=None)
    # Convert to scalar if using bins
    if wm.num_bins is not None and wm.num_bins > 1:
        rew_hat = wm.almost_two_hot_inv(rew_hat)
    
    # Ensure reward shapes match: rew is (horizon, batch_size)
    # rew_hat might be (horizon, batch_size, 1) or (horizon, batch_size)
    if rew_hat.dim() == 3:
        rew_hat = rew_hat.squeeze(-1)  # (horizon, batch_size)
    
    # rew should be (horizon, batch_size)
    if rew.dim() == 1:
        # If rew is (horizon,), expand to (horizon, batch_size)
        rew = rew.unsqueeze(1).expand(horizon, batch_size)
    
    # Now both should be (horizon, batch_size)
    assert rew_hat.shape == rew.shape, f"Reward shape mismatch: rew_hat={rew_hat.shape}, rew={rew.shape}"
    
    reward_loss = ((rew_hat - rew) ** 2 * discount.squeeze(-1)).mean()
    
    total_loss = dynamics_loss + reward_loss
    total_loss /= horizon
    
    return total_loss, dynamics_loss / horizon, reward_loss.item() / horizon


def train_world_model(
    dataset_path: str,
    output_dir: str,
    pretrain_steps: int = 1000,
    batch_size: int = 256,
    horizon: int = 32,
    lr: float = 2e-3,
    grad_norm: float = 20.0,
    device: str = "cuda",
    save_interval: int = 100,
):
    """Train world model on preprocessed dataset."""
    
    # Setup
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load dataset
    dataset = load_dataset(dataset_path)
    obs = dataset["obs"]  # (N, T, obs_dim)
    action = dataset["action"]  # (N, T, act_dim)
    reward = dataset["reward"]  # (N, T)
    
    # Infer dimensions
    N, T, obs_dim = obs.shape
    _, _, act_dim = action.shape
    print(f"Dataset: {N} episodes, {T} timesteps per episode")
    print(f"obs_dim={obs_dim}, act_dim={act_dim}")
    
    # Create world model
    wm = create_world_model(
        obs_dim=obs_dim,
        action_dim=act_dim,
        latent_dim=512,
        units=[512, 512, 512],
        encoder_units=[512, 512],
        device=device,
    )
    
    # Create buffer
    buffer = Buffer(
        buffer_size=min(1_000_000, N * T),
        batch_size=batch_size,
        horizon=horizon,
        device=device,
    )
    
    # Add all episodes to buffer
    print("Adding episodes to buffer...")
    from tensordict import TensorDict
    
    for i in range(N):
        td = TensorDict(
            {
                "obs": obs[i],
                "action": action[i],
                "reward": reward[i].unsqueeze(-1),
            },
            batch_size=[T],
        )
        buffer.add(td)
    
    print(f"Buffer contains {buffer.num_eps} episodes")
    
    # Optimizer
    optimizer = torch.optim.Adam(
        [
            {"params": wm._encoder.parameters()},
            {"params": wm._dynamics.parameters()},
            {"params": wm._reward.parameters()},
        ],
        lr=lr,
    )
    
    # Optional: observation normalization
    obs_rms = RunningMeanStd(shape=(obs_dim,), device=device)
    obs_rms.update(obs.reshape(-1, obs_dim))
    
    # Training loop
    print(f"\nStarting training for {pretrain_steps} steps...")
    print("=" * 80)
    
    for step in range(pretrain_steps):
        # Sample batch
        obs_batch, act_batch, rew_batch = buffer.sample()
        
        # Normalize observations
        obs_batch = obs_rms.normalize(obs_batch)
        
        # Forward pass
        optimizer.zero_grad()
        loss, dyn_loss, rew_loss = compute_wm_loss(wm, obs_batch, act_batch, rew_batch)
        
        # Backward pass
        loss.backward()
        grad_norm_val = clip_grad_norm_(wm.parameters(), grad_norm)
        optimizer.step()
        
        # Logging
        if (step + 1) % 10 == 0:
            print(
                f"Step {step+1:5d}/{pretrain_steps} | "
                f"Loss: {loss.item():.4f} | "
                f"Dyn: {dyn_loss:.4f} | "
                f"Rew: {rew_loss:.4f} | "
                f"Grad: {grad_norm_val:.2f}"
            )
        
        # Save checkpoint
        if (step + 1) % save_interval == 0:
            checkpoint_path = os.path.join(output_dir, f"wm_step_{step+1}.pt")
            torch.save(
                {
                    "world_model": wm.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "step": step + 1,
                    "loss": loss.item(),
                },
                checkpoint_path,
            )
            print(f"Saved checkpoint: {checkpoint_path}")
    
    # Final save
    final_path = os.path.join(output_dir, "wm_final.pt")
    torch.save(
        {
            "world_model": wm.state_dict(),
            "optimizer": optimizer.state_dict(),
            "step": pretrain_steps,
            "obs_rms": obs_rms,
        },
        final_path,
    )
    print(f"\nTraining complete! Final model saved to: {final_path}")
    
    return wm


def main():
    parser = argparse.ArgumentParser(description="Train World Model on preprocessed data")
    parser.add_argument("--data", required=True, help="Path to preprocessed dataset .pt file")
    parser.add_argument("--output-dir", default="checkpoints", help="Output directory for checkpoints")
    parser.add_argument("--pretrain-steps", type=int, default=1000, help="Number of training steps")
    parser.add_argument("--batch-size", type=int, default=256, help="Batch size")
    parser.add_argument("--horizon", type=int, default=32, help="Horizon for world model training")
    parser.add_argument("--lr", type=float, default=2e-3, help="Learning rate")
    parser.add_argument("--grad-norm", type=float, default=20.0, help="Gradient clipping norm")
    parser.add_argument("--device", default="cuda", help="Device (cuda/cpu)")
    parser.add_argument("--save-interval", type=int, default=100, help="Save checkpoint every N steps")
    
    args = parser.parse_args()
    
    train_world_model(
        dataset_path=args.data,
        output_dir=args.output_dir,
        pretrain_steps=args.pretrain_steps,
        batch_size=args.batch_size,
        horizon=args.horizon,
        lr=args.lr,
        grad_norm=args.grad_norm,
        device=args.device,
        save_interval=args.save_interval,
    )


if __name__ == "__main__":
    main()

