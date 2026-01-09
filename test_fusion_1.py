import argparse
import os
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from torch.utils.data import DataLoader

# ==========================================
# 环境设置
# ==========================================
project_root = str(Path(__file__).parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from mywm.fusion_model import FusionModel
from utils.dataloader import Dataset_WM_ALL

def parse_args():
    parser = argparse.ArgumentParser(description="Test and Visualize World Model Predictions")
    
    # 路径参数
    parser.add_argument("--model-path", required=True, help="Path to the trained model (.pt file)")
    parser.add_argument("--data", required=True, help="Path to the test dataset (.pt file)")
    parser.add_argument("--output-dir", default="test_results_single", help="Directory to save visualization results")
    
    # 数据维度参数
    parser.add_argument("--input-len", type=int, default=288, help="Length of input CGM sequence (obs)")
    parser.add_argument("--pred-len", type=int, default=60, help="Length of pure future prediction")
    parser.add_argument("--label-len", type=int, default=24, help="Length of overlapping label")
    parser.add_argument("--batch-size", type=int, default=1, help="Batch size for inference (recommend 1 or small number for detailed plotting)")
    
    # 可视化参数
    parser.add_argument("--num-samples", type=int, default=10, help="Total number of samples to visualize")
    parser.add_argument("--device", default="cuda", help="Device to run inference on")
    
    return parser.parse_args()

def inverse_transform(data, scaler):
    """
    将归一化后的数据还原为原始血糖数值。
    data shape: (N, T) or (T,)
    """
    if scaler is None:
        return data
    
    # 记录原始形状
    original_shape = data.shape
    
    # 展平为 (N*T, 1) 以适配 scaler
    data_flat = data.reshape(-1, 1)
    
    # 反归一化
    data_inv = scaler.inverse_transform(data_flat)
    
    # 恢复形状
    return data_inv.reshape(original_shape)

def plot_single_sample(obs, gt, fwm_pred, ewm_pred, fusion_pred, args, sample_id, save_dir):
    """
    绘制单个样本的详细预测图
    """
    plt.figure(figsize=(12, 6))
    
    # 1. 准备时间轴
    # Obs range: [0, input_len]
    # Pred range: [input_len - label_len, input_len - label_len + pred_total_len]
    x_obs = np.arange(args.input_len)
    
    pred_total_len = gt.shape[0]
    start_pred = args.input_len - args.label_len
    x_pred = np.arange(start_pred, start_pred + pred_total_len)
    
    # 2. 绘制历史观测 (Obs) - 黑色
    plt.plot(x_obs, obs, label='History (Obs)', color='black', alpha=0.6, linewidth=1.5)
    
    # 3. 绘制 Ground Truth (GT) - 绿色粗线
    plt.plot(x_pred, gt, label='Ground Truth', color='green', linewidth=2.5, alpha=0.5)
    
    # 4. 绘制三个模型的预测值
    # FWM (Diet) - 蓝色虚线
    plt.plot(x_pred, fwm_pred, label='FWM Pred (Diet)', color='blue', linestyle='--', linewidth=1.5, alpha=0.8)
    
    # EWM (Exercise) - 橙色虚线
    plt.plot(x_pred, ewm_pred, label='EWM Pred (Exercise)', color='orange', linestyle='--', linewidth=1.5, alpha=0.8)
    
    # Fusion (Final) - 红色实线
    plt.plot(x_pred, fusion_pred, label='Fusion Pred (Final)', color='red', linestyle='-', linewidth=2.0)
    
    # 5. 辅助区域与标注
    # 标记当前时刻 T
    plt.axvline(x=args.input_len, color='gray', linestyle=':', label='Current Time T')
    
    # 标记 Overlap 区域
    if args.label_len > 0:
        plt.axvspan(start_pred, args.input_len, color='yellow', alpha=0.1, label='Overlap Region')

    plt.title(f"Prediction Analysis - Sample ID: {sample_id}")
    plt.xlabel("Time Steps")
    plt.ylabel("CGM Value (mmol/L or mg/dL)")
    plt.legend(loc='upper left', bbox_to_anchor=(1, 1)) # 图例放在外侧
    plt.grid(True, linestyle='--', alpha=0.3)
    
    plt.tight_layout()
    
    # 保存图片
    filename = f"sample_{sample_id:04d}.png"
    save_path = os.path.join(save_dir, filename)
    plt.savefig(save_path, dpi=100)
    plt.close()
    print(f"Saved plot: {save_path}")

def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)

    # ==========================================
    # 1. 加载数据集
    # ==========================================
    dataset_pred_len = args.pred_len + args.label_len
    print(f"Loading dataset from {args.data}...")
    
    test_dataset = Dataset_WM_ALL(
        data_path=args.data,
        batch_size=args.batch_size,
        cgm_len=args.input_len,
        pred_len=dataset_pred_len,
        scale=True
    )
    scaler = getattr(test_dataset, 'scaler', None)
    if scaler:
        print("Data scaler found. Predictions will be inverse transformed.")
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=True, # 随机打乱以查看不同样本
        num_workers=0
    )

    # ==========================================
    # 2. 加载模型
    # ==========================================
    print(f"Loading model from {args.model_path}...")
    try:
        # weights_only=False 是必须的，因为我们要加载整个对象结构
        model = torch.load(args.model_path, map_location=device, weights_only=False)
        model.to(device)
        model.eval()
        print("Model loaded successfully.")
    except Exception as e:
        print(f"\n[CRITICAL ERROR] Failed to load model: {e}")
        print("Tip: If you are seeing 'weights_only' errors, ensure your PyTorch version supports simple loading or the safe globals are configured.")
        return

    # ==========================================
    # 3. 逐批次推理并绘图
    # ==========================================
    samples_processed = 0
    
    print(f"Starting inference. Will visualize {args.num_samples} samples...")
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(test_loader):
            if samples_processed >= args.num_samples:
                break
                
            metadata, obs, action_fd, action_ex, gt = batch
            
            # Move to device
            metadata = metadata.to(device)
            obs_dev = obs.to(device)
            action_fd = action_fd.to(device)
            action_ex = action_ex.to(device)
            
            # === Inference ===
            # 模型返回: fwm_out, ewm_out, fusion_out
            fwm_pred, ewm_pred, fusion_pred = model.forward(obs_dev, action_fd, action_ex, metadata)
            
            # === Post-process (CPU & Inverse Transform) ===
            # 获取 numpy 数组
            # obs: [B, T, 2] -> 取 index 0 为 CGM 值
            batch_obs = obs[:, :, 0].numpy()
            batch_gt = gt.squeeze(-1).numpy()
            
            batch_fwm = fwm_pred.cpu().numpy()
            batch_ewm = ewm_pred.cpu().numpy()
            batch_fusion = fusion_pred.cpu().numpy()
            
            # 执行反归一化 (还原为真实血糖值)
            if scaler:
                batch_obs = inverse_transform(batch_obs, scaler)
                batch_gt = inverse_transform(batch_gt, scaler)
                batch_fwm = inverse_transform(batch_fwm, scaler)
                batch_ewm = inverse_transform(batch_ewm, scaler)
                batch_fusion = inverse_transform(batch_fusion, scaler)
            
            # === Plotting Loop (Per sample in batch) ===
            current_batch_size = batch_obs.shape[0]
            
            for i in range(current_batch_size):
                if samples_processed >= args.num_samples:
                    break
                
                # 绘制该样本
                plot_single_sample(
                    obs=batch_obs[i],
                    gt=batch_gt[i],
                    fwm_pred=batch_fwm[i],
                    ewm_pred=batch_ewm[i],
                    fusion_pred=batch_fusion[i],
                    args=args,
                    sample_id=samples_processed,
                    save_dir=args.output_dir
                )
                
                samples_processed += 1

    print(f"\nDone. Processed {samples_processed} samples.")
    print(f"Results saved in: {os.path.abspath(args.output_dir)}")

if __name__ == "__main__":
    main()