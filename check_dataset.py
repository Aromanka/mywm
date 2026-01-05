#!/usr/bin/env python3
"""
Check and validate the generated dataset for World Model training.

The dataset should contain:
- metadata: (N, T, METADATA_DIM) - metadata vectors
- cgm: (N, T, CGM_DIM=1) - CGM values
- action: (N, T, ACTION_DIM) - meal action vectors
- pred: (N, T, PRED_DIM) - future CGM prediction targets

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
    for key in ['metadata', 'cgm', 'action', 'pred']:
        if key in dataset:
            shape = tuple(dataset[key].shape)
            dtype = dataset[key].dtype
            print(f"  {key:8s}: {shape} ({dtype})")
    
    # Extract dimensions
    if 'metadata' in dataset and 'cgm' in dataset:
        N, T = dataset['metadata'].shape[:2]
        metadata_dim = dataset['metadata'].shape[2] if len(dataset['metadata'].shape) >= 3 else 0
        cgm_dim = dataset['cgm'].shape[2] if len(dataset['cgm'].shape) >= 3 else 0
        
        print(f"\nInterpretation:")
        print(f"  N = {N:,} episodes")
        print(f"  T = {T} timesteps per episode (chunk_transitions + 1)")
        print(f"  METADATA_DIM = {metadata_dim}")
        print(f"  CGM_DIM = {cgm_dim}")
        
        if 'action' in dataset:
            action_dim = dataset['action'].shape[-1]
            print(f"  ACTION_DIM = {action_dim} (VAE latent code for meals)")
        
        if 'pred' in dataset:
            pred_dim = dataset['pred'].shape[-1] if len(dataset['pred'].shape) >= 3 else 1
            print(f"  PRED_DIM = {pred_dim} (future CGM prediction horizon)")


def check_data_quality(dataset: Dict[str, torch.Tensor]) -> None:
    """Check for NaN, Inf, and value ranges."""
    print("\n" + "=" * 80)
    print("DATA QUALITY CHECK")
    print("=" * 80)
    
    for key in ['metadata', 'cgm', 'action', 'pred']:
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
        
        # Valid data statistics
        # For cgm and pred, exclude padding values (-1.0)
        if key in ['cgm', 'pred']:
            valid_mask = (data != -1.0) & torch.isfinite(data)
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


def check_cgm_distribution(dataset: Dict[str, torch.Tensor]) -> None:
    """Check CGM value distribution."""
    print("\n" + "=" * 80)
    print("CGM DISTRIBUTION CHECK")
    print("=" * 80)
    
    if 'cgm' not in dataset:
        print("No 'cgm' key found.")
        return
    
    cgm = dataset['cgm']
    N, T = cgm.shape[:2]
    
    # Flatten CGM values (excluding padding)
    cgm_flat = cgm.flatten()
    valid_mask = (cgm_flat != -1.0) & torch.isfinite(cgm_flat)
    valid_cgm = cgm_flat[valid_mask]
    
    if valid_cgm.numel() > 0:
        print(f"Valid CGM values: {valid_cgm.numel():,} / {cgm_flat.numel():,}")
        print(f"CGM range: [{valid_cgm.min().item():.2f}, {valid_cgm.max().item():.2f}] mmol/L")
        print(f"CGM mean: {valid_cgm.mean().item():.2f} mmol/L")
        print(f"CGM std: {valid_cgm.std().item():.2f} mmol/L")
        print(f"CGM median: {valid_cgm.median().item():.2f} mmol/L")
        
        # Clinical ranges
        normal = ((valid_cgm >= 3.9) & (valid_cgm <= 5.6)).sum().item()
        prediabetic = ((valid_cgm > 5.6) & (valid_cgm <= 7.0)).sum().item()
        diabetic = (valid_cgm > 7.0).sum().item()
        hypoglycemic = (valid_cgm < 3.9).sum().item()
        total_valid = valid_cgm.numel()
        
        print(f"\nClinical interpretation:")
        print(f"  Normal (3.9-5.6): {normal:,} ({100.0*normal/total_valid:.1f}%)")
        print(f"  Prediabetic (5.6-7.0): {prediabetic:,} ({100.0*prediabetic/total_valid:.1f}%)")
        print(f"  Diabetic (>7.0): {diabetic:,} ({100.0*diabetic/total_valid:.1f}%)")
        print(f"  Hypoglycemic (<3.9): {hypoglycemic:,} ({100.0*hypoglycemic/total_valid:.1f}%)")
    else:
        print("Warning: No valid CGM values found!")


def check_metadata_distribution(dataset: Dict[str, torch.Tensor]) -> None:
    """Check metadata distribution."""
    print("\n" + "=" * 80)
    print("METADATA DISTRIBUTION CHECK")
    print("=" * 80)
    
    if 'metadata' not in dataset:
        print("No 'metadata' key found.")
        return
    
    metadata = dataset['metadata']
    N, T, metadata_dim = metadata.shape
    
    # Check if metadata is all zeros (placeholder)
    metadata_flat = metadata.flatten()
    non_zero = (metadata_flat != 0.0).sum().item()
    zero_pct = 100.0 * (metadata_flat == 0.0).sum().item() / metadata_flat.numel()
    
    print(f"Metadata shape: {metadata.shape}")
    print(f"Non-zero values: {non_zero:,} / {metadata_flat.numel():,} ({100.0-zero_pct:.2f}%)")
    
    if zero_pct > 99.9:
        print("  Note: Metadata appears to be placeholder (all zeros).")
        print("  This is expected if extract_metadata() is not yet implemented.")
    else:
        valid_mask = torch.isfinite(metadata_flat)
        valid_metadata = metadata_flat[valid_mask]
        if valid_metadata.numel() > 0:
            print(f"  Valid metadata range: [{valid_metadata.min().item():.3f}, {valid_metadata.max().item():.3f}]")
            print(f"  Valid metadata mean: {valid_metadata.mean().item():.3f}")
            print(f"  Valid metadata std: {valid_metadata.std().item():.3f}")


def check_action_distribution(dataset: Dict[str, torch.Tensor]) -> None:
    """Check action distribution (meal events encoded as VAE latent codes)."""
    print("\n" + "=" * 80)
    print("ACTION DISTRIBUTION (Meal Events - VAE Latent Codes)")
    print("=" * 80)
    
    if 'action' not in dataset:
        print("No 'action' key found.")
        return
    
    action = dataset['action']
    N, T, action_dim = action.shape
    
    # Find timesteps with non-zero actions (meals)
    # Note: action[:, 0] should be NaN (placeholder), so we check from index 1
    has_meal = (action.abs().sum(dim=2) > 1e-6)  # (N, T)
    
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
        print(f"\nMeal action statistics (VAE latent codes, {action_dim}-dim):")
        print(f"  Mean magnitude (L2 norm): {torch.norm(meal_actions, dim=1).mean().item():.3f}")
        print(f"  Mean value per dimension: {meal_actions.mean(dim=0).abs().mean().item():.3f}")
        print(f"  Std per dimension: {meal_actions.std(dim=0).mean().item():.3f}")
        print(f"  Min value: {meal_actions.min().item():.3f}")
        print(f"  Max value: {meal_actions.max().item():.3f}")


def check_pred_distribution(dataset: Dict[str, torch.Tensor]) -> None:
    """Check prediction target distribution (future CGM values)."""
    print("\n" + "=" * 80)
    print("PREDICTION TARGET DISTRIBUTION (Future CGM Values)")
    print("=" * 80)
    
    if 'pred' not in dataset:
        print("No 'pred' key found.")
        return
    
    pred = dataset['pred']
    N, T, pred_dim = pred.shape
    
    print(f"Prediction shape: {pred.shape}")
    print(f"  PRED_DIM = {pred_dim} (predicting {pred_dim} future CGM values)")
    
    # Filter out NaN/Inf and padding values for statistics
    valid_mask = (pred != -1.0) & torch.isfinite(pred)
    valid_pred = pred[valid_mask]
    nan_count = (~torch.isfinite(pred)).sum().item()
    padding_count = ((pred == -1.0) & torch.isfinite(pred)).sum().item()
    total = pred.numel()
    
    if valid_pred.numel() > 0:
        print(f"\nValid predictions: {valid_pred.numel():,} / {total:,}")
        print(f"  Padding (-1): {padding_count:,} ({100.0*padding_count/total:.2f}%)")
        if nan_count > 0:
            print(f"  NaN/Inf: {nan_count:,} ({100.0*nan_count/total:.2f}%)")
        
        print(f"\nPrediction statistics (valid values only):")
        print(f"  Range: [{valid_pred.min().item():.2f}, {valid_pred.max().item():.2f}] mmol/L")
        print(f"  Mean: {valid_pred.mean().item():.2f} mmol/L")
        print(f"  Std: {valid_pred.std().item():.2f} mmol/L")
        print(f"  Median: {valid_pred.median().item():.2f} mmol/L")
        
        # Check each prediction horizon
        print(f"\nPer-horizon statistics (cgm_{t+1}, cgm_{t+2}, ..., cgm_{t+pred_dim}):")
        for i in range(pred_dim):
            pred_i = pred[:, :, i]  # (N, T)
            valid_i = pred_i[(pred_i != -1.0) & torch.isfinite(pred_i)]
            if valid_i.numel() > 0:
                print(f"  Horizon {i+1} (cgm_{{t+{i+1}}}): "
                      f"mean={valid_i.mean().item():.2f}, "
                      f"std={valid_i.std().item():.2f}, "
                      f"range=[{valid_i.min().item():.2f}, {valid_i.max().item():.2f}]")
    else:
        print("Warning: No valid prediction values found!")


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
    
    # Plot 1: CGM distribution histogram
    if 'cgm' in dataset:
        ax = axes[0, 0]
        cgm = dataset['cgm']
        cgm_flat = cgm.flatten().numpy()
        valid_cgm = cgm_flat[(cgm_flat != -1.0) & np.isfinite(cgm_flat)]
        if len(valid_cgm) > 0:
            ax.hist(valid_cgm, bins=50, edgecolor='black', alpha=0.7)
            ax.axvline(5.0, color='green', linestyle='--', label='optimal (5.0)')
            ax.axvline(3.9, color='orange', linestyle='--', label='hypoglycemic')
            ax.axvline(7.8, color='red', linestyle='--', label='hyperglycemic')
            ax.set_xlabel('CGM (mmol/L)')
            ax.set_ylabel('Frequency')
            ax.set_title('CGM Distribution')
            ax.legend()
            ax.grid(True, alpha=0.3)
    
    # Plot 2: Meal density across timesteps
    if 'action' in dataset:
        ax = axes[0, 1]
        action = dataset['action']
        has_meal = (action.abs().sum(dim=2) > 1e-6).float()  # (N, T)
        meal_rate = has_meal.mean(dim=0).numpy()  # (T,)
        ax.plot(meal_rate)
        ax.set_xlabel('Timestep in Episode')
        ax.set_ylabel('Proportion of Episodes with Meal')
        ax.set_title('Meal Event Distribution Across Timesteps')
        ax.grid(True, alpha=0.3)
    
    # Plot 3: Prediction padding per timestep
    if 'pred' in dataset:
        ax = axes[1, 0]
        pred = dataset['pred']
        padding_mask = (pred == -1.0)
        padding_rate = padding_mask.float().mean(dim=(0, 2)).numpy()  # (T,)
        ax.plot(padding_rate * 100)
        ax.set_xlabel('Timestep in Episode')
        ax.set_ylabel('Padding Rate (%)')
        ax.set_title('Prediction Padding (Future CGM Availability)')
        ax.grid(True, alpha=0.3)
    
    # Plot 4: CGM vs meal presence
    if 'action' in dataset and 'cgm' in dataset:
        ax = axes[1, 1]
        action = dataset['action']
        cgm = dataset['cgm']
        has_meal = (action.abs().sum(dim=2) > 1e-6)  # (N, T)
        
        meal_cgm = cgm[has_meal].flatten().numpy()
        no_meal_cgm = cgm[~has_meal].flatten().numpy()
        
        # Filter out padding
        meal_cgm = meal_cgm[(meal_cgm != -1.0) & np.isfinite(meal_cgm)]
        no_meal_cgm = no_meal_cgm[(no_meal_cgm != -1.0) & np.isfinite(no_meal_cgm)]
        
        # Sample to avoid too many points
        max_points = 5000
        if len(meal_cgm) > max_points:
            meal_cgm = np.random.choice(meal_cgm, max_points, replace=False)
        if len(no_meal_cgm) > max_points:
            no_meal_cgm = np.random.choice(no_meal_cgm, max_points, replace=False)
        
        ax.hist([no_meal_cgm, meal_cgm], bins=30, label=['No Meal', 'With Meal'], alpha=0.7)
        ax.set_xlabel('CGM (mmol/L)')
        ax.set_ylabel('Frequency')
        ax.set_title('CGM Distribution: Meal vs No Meal Timesteps')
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
    check_metadata_distribution(dataset)
    check_cgm_distribution(dataset)
    check_action_distribution(dataset)
    check_pred_distribution(dataset)
    
    if args.plot:
        plot_visualizations(dataset)
    
    print("\n" + "=" * 80)
    print("CHECK COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()

