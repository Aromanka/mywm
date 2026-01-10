import torch
import torch.nn as nn
from src.cgm_emb_model import CGM_EMB_MODEL
from utils.dataloader import Dataset_WM_ALL
# from torch.utils.data import DataLoader
import random
import matplotlib.pyplot as plt
import os


def plot_debug(obs, pred, pred_hat, indices, log_dir='logs', label_len=24):
    """
    Plot debugging visualization for predictions.
    
    Args:
        obs (torch.Tensor): Original observation history, shape (N, input_len)
        pred (torch.Tensor): Ground truth prediction target, shape (N, pred_len, 1) or (N, pred_len)
        pred_hat (torch.Tensor): Predicted values from model, shape (bs, pred_len, 1) or (bs, pred_len)
        indices (list): List of sample indices that were selected (length k)
        log_dir (str): Directory to save plots
        label_len (int): Overlap length between CGM history and prediction (default=24)
    """
    # Ensure directory exists
    os.makedirs(log_dir, exist_ok=True)
    
    # Convert tensors to numpy arrays on CPU
    obs_np = obs.detach().cpu().numpy()
    pred_np = pred.detach().cpu().numpy()
    pred_hat_np = pred_hat.detach().cpu().numpy()
    
    # If pred has shape (N, pred_len, 1), squeeze last dimension
    if pred_np.ndim == 3 and pred_np.shape[-1] == 1:
        pred_np = pred_np.squeeze(-1)
    if pred_hat_np.ndim == 3 and pred_hat_np.shape[-1] == 1:
        pred_hat_np = pred_hat_np.squeeze(-1)
    
    k = len(indices)
    pred_len = pred_np.shape[1]
    input_len = obs_np.shape[1]
    
    for i, idx in enumerate(indices):
        fig, axes = plt.subplots(2, 1, figsize=(12, 8))
        fig.suptitle(f'Sample Index {idx}', fontsize=14)
        
        # Plot 1: Combined plot - CGM history + predictions on same canvas
        ax1 = axes[0]
        # CGM history (full sequence)
        cgm_x = list(range(input_len))
        ax1.plot(cgm_x, obs_np[idx], 'b-', label='CGM history', linewidth=2)
        
        # Ground truth prediction aligned with overlap
        pred_x = list(range(input_len - label_len, input_len + (pred_len - label_len)))
        ax1.plot(pred_x, pred_np[idx], 'g-', label='Ground truth pred', linewidth=2)
        
        # Predicted values aligned with overlap
        ax1.plot(pred_x, pred_hat_np[i], 'r--', label='Predicted pred_hat', linewidth=2)
        
        # Add vertical line at the boundary between history and future prediction
        ax1.axvline(x=input_len - label_len, color='k', linestyle=':', alpha=0.7, label='Overlap start')
        ax1.axvline(x=input_len, color='k', linestyle='--', alpha=0.7, label='History end')
        
        ax1.set_xlabel('Time step')
        ax1.set_ylabel('CGM (normalized)')
        ax1.set_title(f'CGM History + Predictions (overlap={label_len}, pred_len={pred_len})')
        ax1.grid(True)
        ax1.legend()
        
        # Plot 2: Prediction vs Ground Truth (only predictions)
        ax2 = axes[1]
        # Ground truth
        ax2.plot(range(pred_len), pred_np[idx], 'g-', label='Ground truth pred', linewidth=2)
        # Predicted
        ax2.plot(range(pred_len), pred_hat_np[i], 'r--', label='Predicted pred_hat', linewidth=2)
        ax2.set_xlabel('Time step')
        ax2.set_ylabel('CGM (normalized)')
        ax2.set_title(f'Prediction Comparison (pred_len={pred_len})')
        ax2.grid(True)
        ax2.legend()
        
        plt.tight_layout()
        save_path = os.path.join(log_dir, f'sample_{idx}.png')
        plt.savefig(save_path, dpi=150)
        plt.close(fig)
        print(f"Saved plot to {save_path}")
    
    # Also create a summary plot with all samples in one figure (small multiples)
    fig2, axes2 = plt.subplots(k, 2, figsize=(15, 4 * k))
    if k == 1:
        axes2 = axes2.reshape(1, 2)
    fig2.suptitle(f'Debug Visualization for {k} Random Samples (overlap={label_len})', fontsize=16)
    
    for i, idx in enumerate(indices):
        # Left column: Combined plot (CGM history + predictions)
        ax_comb = axes2[i, 0]
        # CGM history
        cgm_x = list(range(input_len))
        ax_comb.plot(cgm_x, obs_np[idx], 'b-', label='CGM history', linewidth=1.5)
        # Ground truth prediction aligned with overlap
        pred_x = list(range(input_len - label_len, input_len + (pred_len - label_len)))
        ax_comb.plot(pred_x, pred_np[idx], 'g-', label='Ground truth', linewidth=1.5)
        # Predicted values aligned with overlap
        ax_comb.plot(pred_x, pred_hat_np[i], 'r--', label='Predicted', linewidth=1.5)
        # Vertical lines for boundaries
        ax_comb.axvline(x=input_len - label_len, color='k', linestyle=':', alpha=0.5)
        ax_comb.axvline(x=input_len, color='k', linestyle='--', alpha=0.5)
        
        ax_comb.set_title(f'Sample {idx}: CGM + Predictions')
        ax_comb.set_xlabel('Time step')
        ax_comb.set_ylabel('CGM')
        ax_comb.grid(True)
        ax_comb.legend(loc='upper right', fontsize='small')
        
        # Right column: Prediction comparison (only predictions)
        ax_pred = axes2[i, 1]
        ax_pred.plot(range(pred_len), pred_np[idx], 'g-', label='Ground truth', linewidth=1.5)
        ax_pred.plot(range(pred_len), pred_hat_np[i], 'r--', label='Predicted', linewidth=1.5)
        ax_pred.set_title(f'Sample {idx}: Prediction (len={pred_len})')
        ax_pred.set_xlabel('Time step')
        ax_pred.set_ylabel('CGM')
        ax_pred.grid(True)
        ax_pred.legend(loc='upper right', fontsize='small')
    
    plt.tight_layout()
    summary_path = os.path.join(log_dir, 'summary.png')
    plt.savefig(summary_path, dpi=150)
    plt.close(fig2)
    print(f"Saved summary plot to {summary_path}")


def main():
    dataset_path = 'encoded_data/dataset_all.pt'
    input_len = 288
    pred_len_for_dataset = 60 + 24
    train_dataset = Dataset_WM_ALL(
        data_path=dataset_path,
        batch_size=1,
        cgm_len=input_len,
        pred_len=pred_len_for_dataset,  # Pass pred_len to extract only future predictions (pred_dim), excluding label_len overlap
        scale=False,  # We'll do normalization inside the model
    )
    train_N = int(train_dataset.N * 0.9)
    train_obs = train_dataset.obs[:train_N, :, 0].squeeze(-1).to(torch.float16)
    test_obs = train_dataset.obs[train_N:, :, 0].to(torch.float16)
    train_pred = train_dataset.pred[:train_N, :].to(torch.float16) # (N, pred_len, 1)
    test_pred = train_dataset.pred[train_N:].to(torch.float16) # (N, pred_len, 1)
    test_N = test_obs.shape[0]
    model = CGM_EMB_MODEL(train_obs, train_pred, freeze=True)
    # batch_size = train_obs.shape[0]

    k = 5
    idx = random.sample(range(0, test_N), k)
    print(f"randomly picked {k} unique indices: {idx}")

    input_x = test_obs[idx]
    print(f"    picked input_x.shape={input_x.shape}")
    pred_hat = model(input_x)

    log_dir = 'logs'
    plot_debug(test_obs, test_pred, pred_hat, idx, log_dir)


if __name__ == "__main__":
    main()
