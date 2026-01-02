#!/usr/bin/env python3
"""
Check and validate the generated dataset for World Model training.

Usage:
    python check_dataset.py --input encoded_data/dataset.pt
    python check_dataset.py --input encoded_data/dataset.pt --plot  # with visualization
"""

import argparse
import sys
from pathlib import Path
from typing import Any, Dict

import torch
import numpy as np


def load_dataset(path: str) -> Dict[str, torch.Tensor]:
    """Load dataset with PyTorch 2.6+ compatibility."""
    try:
        # PyTorch 2.6+ requires explicit weights_only=False for TensorDict
        dataset = torch.load(path, weights_only=False)
        return dataset
    except Exception as e:
        print(f"Error loading dataset: {e}")
        sys.exit(1)


def check_basic_info(dataset: Dict[str, torch.Tensor]) -> None:
    """Check basic dataset information."""
    print("=" * 80)
    print("BASIC INFORMATION")
    print("=" * 80)
    
    keys = list(dataset.keys())
    print(f"Keys: {keys}")
    
    if "_batch_size" in keys:
        print(f"Batch size metadata: {dataset['_batch_size']}")
    
    print(f"\nShapes:")
    for key in ['obs', 'action', 'reward']:
        if key in dataset:
            shape = tuple(dataset[key].shape)
            dtype = dataset[key].dtype
            print(f"  {key:8s}: {shape} ({dtype})")
    
    if 'obs' in dataset:
        N, T, state_dim = dataset['obs'].shape[:3] if len(dataset['obs'].shape) >= 3 else (0, 0, 0)
        print(f"\nInterpretation:")
        print(f"  N = {N:,} episodes")
        print(f"  T = {T} timesteps per episode (chunk_transitions + 1)")
        print(f"  STATE_DIM = {state_dim} (future CGM window size)")
        if 'action' in dataset:
            action_dim = dataset['action'].shape[-1]
            print(f"  ACTION_DIM = {action_dim} (meal nutrition vector)")


def check_data_quality(dataset: Dict[str, torch.Tensor]) -> None:
    """Check for NaN, Inf, and value ranges."""
    print("\n" + "=" * 80)
    print("DATA QUALITY CHECK")
    print("=" * 80)
    
    for key in ['obs', 'action', 'reward']:
        if key not in dataset:
            continue
        
        data = dataset[key]
        print(f"\n{key.upper()}:")
        
        # NaN check
        nan_count = torch.isnan(data).sum().item()
        nan_pct = 100.0 * nan_count / data.numel()
        print(f"  NaN values: {nan_count:,} ({nan_pct:.2f}%)")
        
        # Inf check
        inf_count = torch.isinf(data).sum().item()
        inf_pct = 100.0 * inf_count / data.numel()
        print(f"  Inf values: {inf_count:,} ({inf_pct:.2f}%)")
        
        # Valid data statistics (excluding NaN/Inf/-1 padding for obs)
        if key == 'obs':
            valid_mask = (data != -1.0) & torch.isfinite(data)
            valid_data = data[valid_mask]
        else:
            valid_mask = torch.isfinite(data)
            valid_data = data[valid_mask]
        
        if valid_data.numel() > 0:
            print(f"  Valid data range: [{valid_data.min().item():.3f}, {valid_data.max().item():.3f}]")
            print(f"  Valid data mean: {valid_data.mean().item():.3f}")
            print(f"  Valid data std: {valid_data.std().item():.3f}")
            
            # Percentiles - use numpy for large tensors (more robust)
            percentiles = [0, 25, 50, 75, 100]
            try:
                # Try torch.quantile first (faster for small tensors)
                if valid_data.numel() < 1e6:
                    values = [torch.quantile(valid_data.float(), q/100.0).item() for q in percentiles]
                else:
                    # For large tensors, use numpy (more memory efficient)
                    valid_np = valid_data.cpu().numpy()
                    values = [np.percentile(valid_np, q).item() for q in percentiles]
            except RuntimeError:
                # Fallback: sample if still too large
                max_samples = 1000000
                if valid_data.numel() > max_samples:
                    indices = torch.randperm(valid_data.numel())[:max_samples]
                    sampled = valid_data.flatten()[indices].cpu().numpy()
                    values = [np.percentile(sampled, q).item() for q in percentiles]
                else:
                    valid_np = valid_data.cpu().numpy()
                    values = [np.percentile(valid_np, q).item() for q in percentiles]
            print(f"  Percentiles (0/25/50/75/100): {[f'{v:.3f}' for v in values]}")


def check_obs_padding(dataset: Dict[str, torch.Tensor]) -> None:
    """Check observation padding (-1 values for future CGM window)."""
    print("\n" + "=" * 80)
    print("OBSERVATION PADDING CHECK (Future CGM Window)")
    print("=" * 80)
    
    if 'obs' not in dataset:
        print("No 'obs' key found.")
        return
    
    obs = dataset['obs']
    N, T, state_dim = obs.shape[:3] if len(obs.shape) >= 3 else (0, 0, 0)
    
    # Count -1 (padding) values
    padding_mask = (obs == -1.0)
    total_padding = padding_mask.sum().item()
    total_elements = obs.numel()
    padding_pct = 100.0 * total_padding / total_elements
    
    print(f"Total padding (-1) values: {total_padding:,} / {total_elements:,} ({padding_pct:.1f}%)")
    
    # Check padding per timestep (later timesteps should have more padding)
    padding_per_timestep = padding_mask.float().mean(dim=(0, 2))  # Average over episodes and state_dim
    
    print(f"\nPadding distribution across timesteps:")
    print(f"  First timestep (t=0): {padding_per_timestep[0].item()*100:.1f}% padding")
    print(f"  Middle timestep (t={T//2}): {padding_per_timestep[T//2].item()*100:.1f}% padding")
    print(f"  Last timestep (t={T-1}): {padding_per_timestep[-1].item()*100:.1f}% padding")
    
    # Average valid CGM points per observation
    valid_per_obs = (obs != -1.0).sum(dim=2).float().mean().item()
    print(f"\nAverage valid CGM points per observation: {valid_per_obs:.1f} / {state_dim}")


def check_action_distribution(dataset: Dict[str, torch.Tensor]) -> None:
    """Check action distribution (meal events)."""
    print("\n" + "=" * 80)
    print("ACTION DISTRIBUTION (Meal Events)")
    print("=" * 80)
    
    if 'action' not in dataset:
        print("No 'action' key found.")
        return
    
    action = dataset['action']
    N, T, action_dim = action.shape
    
    # Find timesteps with non-zero actions (meals)
    has_meal = (action.abs().sum(dim=2) > 0)  # (N, T)
    
    # Statistics
    total_meal_events = has_meal.sum().item()
    meals_per_episode = has_meal.sum(dim=1).float()
    
    print(f"Total meal events across all episodes: {total_meal_events:,}")
    print(f"Meals per episode:")
    print(f"  Mean: {meals_per_episode.mean().item():.2f}")
    print(f"  Std: {meals_per_episode.std().item():.2f}")
    print(f"  Min: {meals_per_episode.min().item():.0f}")
    print(f"  Max: {meals_per_episode.max().item():.0f}")
    
    # Check if meals are sparse (most timesteps should be zero)
    meal_density = 100.0 * total_meal_events / (N * T)
    print(f"\nMeal event density: {meal_density:.2f}% of timesteps have meals")
    print(f"Expected: ~1-3 meals per episode (B/L/D) depending on chunk length")
    
    # Check action magnitude distribution (for non-zero actions)
    meal_actions = action[has_meal]  # (num_meals, action_dim)
    if meal_actions.numel() > 0:
        print(f"\nMeal action statistics (nutrition vectors):")
        print(f"  Total nutrition sum (avg per meal): {meal_actions.sum(dim=1).mean().item():.1f}")
        print(f"  Calories (dim 3, avg): {meal_actions[:, 3].mean().item():.1f}")
        print(f"  Carbs (dim 5, avg): {meal_actions[:, 5].mean().item():.1f}")
        print(f"  Protein (dim 6, avg): {meal_actions[:, 6].mean().item():.1f}")


def check_reward_distribution(dataset: Dict[str, torch.Tensor]) -> None:
    """Check reward distribution (blood glucose quality scores)."""
    print("\n" + "=" * 80)
    print("REWARD DISTRIBUTION (Blood Glucose Quality Score)")
    print("=" * 80)
    
    if 'reward' not in dataset:
        print("No 'reward' key found.")
        return
    
    reward = dataset['reward']
    
    # Filter out NaN/Inf values for statistics
    valid_mask = torch.isfinite(reward)
    valid_reward = reward[valid_mask]
    nan_count = (~valid_mask).sum().item()
    total = reward.numel()
    
    if valid_reward.numel() > 0:
        print(f"Reward range: [{valid_reward.min().item():.3f}, {valid_reward.max().item():.3f}]")
        print(f"Reward mean: {valid_reward.mean().item():.3f}")
        print(f"Reward std: {valid_reward.std().item():.3f}")
        print(f"Reward median: {valid_reward.median().item():.3f}")
        if nan_count > 0:
            print(f"Warning: {nan_count:,} NaN/Inf values found ({100.0*nan_count/total:.2f}%)")
    else:
        print("Warning: All reward values are NaN/Inf!")
        return
    
    # Score interpretation (only count valid values)
    print(f"\nReward distribution by quality (valid values only):")
    excellent = ((reward >= 0.9) & valid_mask).sum().item()
    good = ((reward >= 0.7) & (reward < 0.9) & valid_mask).sum().item()
    fair = ((reward >= 0.5) & (reward < 0.7) & valid_mask).sum().item()
    poor = ((reward >= 0.3) & (reward < 0.5) & valid_mask).sum().item()
    bad = ((reward < 0.3) & valid_mask).sum().item()
    valid_total = valid_reward.numel()
    
    print(f"  Excellent (≥0.9): {excellent:,} ({100.0*excellent/valid_total:.1f}% of valid)")
    print(f"  Good (0.7-0.9): {good:,} ({100.0*good/valid_total:.1f}% of valid)")
    print(f"  Fair (0.5-0.7): {fair:,} ({100.0*fair/valid_total:.1f}% of valid)")
    print(f"  Poor (0.3-0.5): {poor:,} ({100.0*poor/valid_total:.1f}% of valid)")
    print(f"  Bad (<0.3): {bad:,} ({100.0*bad/valid_total:.1f}% of valid)")
    if nan_count > 0:
        print(f"  Invalid (NaN/Inf): {nan_count:,} ({100.0*nan_count/total:.1f}% of total)")
    
    print(f"\nInterpretation:")
    print(f"  Reward = 1.0: glucose = 5.0 mmol/L (optimal)")
    print(f"  Reward > 0.7: glucose ∈ [4.3, 6.1] mmol/L (healthy range)")
    print(f"  Reward = 0.0: glucose < 3.9 or > 7.8 mmol/L (unhealthy)")


def plot_visualizations(dataset: Dict[str, torch.Tensor]) -> None:
    """Generate visualization plots."""
    print("\n" + "=" * 80)
    print("GENERATING VISUALIZATIONS")
    print("=" * 80)
    
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed. Skipping visualizations.")
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Plot 1: Reward distribution histogram
    if 'reward' in dataset:
        ax = axes[0, 0]
        reward = dataset['reward'].flatten().numpy()
        ax.hist(reward, bins=50, edgecolor='black', alpha=0.7)
        ax.axvline(0.5, color='red', linestyle='--', label='threshold')
        ax.set_xlabel('Reward (Blood Glucose Quality Score)')
        ax.set_ylabel('Frequency')
        ax.set_title('Reward Distribution')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    # Plot 2: Meal density across timesteps
    if 'action' in dataset:
        ax = axes[0, 1]
        action = dataset['action']
        has_meal = (action.abs().sum(dim=2) > 0).float()  # (N, T)
        meal_rate = has_meal.mean(dim=0).numpy()  # (T,)
        ax.plot(meal_rate)
        ax.set_xlabel('Timestep in Episode')
        ax.set_ylabel('Proportion of Episodes with Meal')
        ax.set_title('Meal Event Distribution Across Timesteps')
        ax.grid(True, alpha=0.3)
    
    # Plot 3: Observation padding per timestep
    if 'obs' in dataset:
        ax = axes[1, 0]
        obs = dataset['obs']
        padding_mask = (obs == -1.0)
        padding_rate = padding_mask.float().mean(dim=(0, 2)).numpy()  # (T,)
        ax.plot(padding_rate * 100)
        ax.set_xlabel('Timestep in Episode')
        ax.set_ylabel('Padding Rate (%)')
        ax.set_title('CGM Padding (Future Window Availability)')
        ax.grid(True, alpha=0.3)
    
    # Plot 4: Reward vs meal presence
    if 'action' in dataset and 'reward' in dataset:
        ax = axes[1, 1]
        action = dataset['action']
        reward = dataset['reward']
        has_meal = (action.abs().sum(dim=2) > 0)  # (N, T)
        
        meal_rewards = reward[has_meal].flatten().numpy()
        no_meal_rewards = reward[~has_meal].flatten().numpy()
        
        # Sample to avoid too many points
        max_points = 5000
        if len(meal_rewards) > max_points:
            meal_rewards = np.random.choice(meal_rewards, max_points, replace=False)
        if len(no_meal_rewards) > max_points:
            no_meal_rewards = np.random.choice(no_meal_rewards, max_points, replace=False)
        
        ax.hist([no_meal_rewards, meal_rewards], bins=30, label=['No Meal', 'With Meal'], alpha=0.7)
        ax.set_xlabel('Reward')
        ax.set_ylabel('Frequency')
        ax.set_title('Reward Distribution: Meal vs No Meal Timesteps')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('dataset_check.png', dpi=150, bbox_inches='tight')
    print("Saved visualization to: dataset_check.png")
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="Check and validate World Model dataset")
    parser.add_argument("--input", required=True, help="Path to dataset .pt file")
    parser.add_argument("--plot", action="store_true", help="Generate visualization plots")
    args = parser.parse_args()
    
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: File not found: {input_path}")
        sys.exit(1)
    
    print(f"Loading dataset: {input_path}")
    dataset = load_dataset(str(input_path))
    
    # Run all checks
    check_basic_info(dataset)
    check_data_quality(dataset)
    check_obs_padding(dataset)
    check_action_distribution(dataset)
    check_reward_distribution(dataset)
    
    if args.plot:
        plot_visualizations(dataset)
    
    print("\n" + "=" * 80)
    print("CHECK COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()

