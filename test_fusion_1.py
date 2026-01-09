import argparse
import os
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from torch.utils.data import DataLoader

# ==========================================
# 环境设置：确保能导入项目根目录下的模块
# ==========================================
# 假设脚本位于 experiments/ 目录下，向上两级是项目根目录
project_root = str(Path(__file__).parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# 导入必要的模块 (加载模型对象时 pickle 需要找到这些类的定义)
from mywm.fusion_model import FusionModel
from utils.dataloader import Dataset_WM_ALL

def parse_args():
    parser = argparse.ArgumentParser(description="Test and Visualize World Model Predictions")
    
    # 路径参数
    parser.add_argument("--model-path", required=True, help="Path to the trained model (.pt file)")
    parser.add_argument("--data", required=True, help="Path to the test dataset (.pt file)")
    parser.add_argument("--output-dir", default="test_results", help="Directory to save visualization results")
    
    # 数据维度参数 (需与训练时保持一致)
    parser.add_argument("--input-len", type=int, default=288, help="Length of input CGM sequence (obs)")
    parser.add_argument("--pred-len", type=int, default=60, help="Length of pure future prediction")
    parser.add_argument("--label-len", type=int, default=24, help="Length of overlapping label")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size for inference")
    
    # 可视化参数
    parser.add_argument("--num-samples", type=int, default=6, help="Number of samples to visualize")
    parser.add_argument("--device", default="cuda", help="Device to run inference on")
    
    return parser.parse_args()

def plot_predictions(obs, gt, pred, args, sample_indices):
    """
    绘制结果图
    obs: [N, input_len]
    gt:  [N, pred_total_len]
    pred:[N, pred_total_len]
    """
    os.makedirs(args.output_dir, exist_ok=True)
    
    num_plots = len(sample_indices)
    cols = 2
    rows = (num_plots + 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(15, 4 * rows))
    axes = axes.flatten()
    
    # 计算时间轴
    # T = Current Time (End of Observation)
    # Obs range: [0, input_len]
    # Pred range starts at: input_len - label_len
    
    x_obs = np.arange(args.input_len)
    start_pred = args.input_len - args.label_len
    x_pred = np.arange(start_pred, start_pred + gt.shape[1])
    
    for i, idx in enumerate(sample_indices):
        ax = axes[i]
        
        # 1. 绘制历史观测 (黑色)
        ax.plot(x_obs, obs[i], label='Observation (History)', color='black', alpha=0.7, linewidth=1.5)
        
        # 2. 绘制 Ground Truth (绿色)
        # 包含了 label_len 的重叠部分
        ax.plot(x_pred, gt[i], label='Ground Truth', color='green', linewidth=2, alpha=0.8)
        
        # 3. 绘制 预测值 (红色虚线)
        ax.plot(x_pred, pred[i], label='Prediction', color='red', linestyle='--', linewidth=2)
        
        # 4. 辅助线：当前时刻 T
        ax.axvline(x=args.input_len, color='blue', linestyle=':', alpha=0.5, label='Current Time T')
        
        # 5. 辅助区域：标注 Overlap 区域
        if args.label_len > 0:
            ax.axvspan(start_pred, args.input_len, color='yellow', alpha=0.1, label='Overlap/Label Region')

        ax.set_title(f"Sample #{idx}")
        ax.grid(True, linestyle='--', alpha=0.3)
        
        # 只在第一个图显示图例，避免遮挡
        if i == 0:
            ax.legend(loc='upper left', fontsize='small')

    # 隐藏多余的子图
    for i in range(num_plots, len(axes)):
        axes[i].axis('off')
    
    plt.tight_layout()
    save_path = os.path.join(args.output_dir, "prediction_vis.png")
    plt.savefig(save_path, dpi=150)
    print(f"Visualization saved to: {save_path}")
    plt.close()

def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # ==========================================
    # 1. 加载数据集
    # ==========================================
    # 训练脚本中的逻辑：pred_len_for_dataset = pred_len + label_len
    dataset_pred_len = args.pred_len + args.label_len
    print(f"Loading dataset from {args.data}...")
    print(f"Config: input_len={args.input_len}, total_pred_len={dataset_pred_len} (pred={args.pred_len} + label={args.label_len})")
    
    test_dataset = Dataset_WM_ALL(
        data_path=args.data,
        batch_size=args.batch_size,
        cgm_len=args.input_len,
        pred_len=dataset_pred_len,
        scale=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=True, # Shuffle to get random samples for visualization
        num_workers=0
    )

    # ==========================================
    # 2. 加载模型
    # ==========================================
    print(f"Loading model from {args.model_path}...")
    try:
        # 因为训练时使用的是 torch.save(model_object)，所以直接 load
        model = torch.load(args.model_path, map_location=device, weights_only=False)
        model.to(device)
        model.eval()
        print("Model loaded successfully.")
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Make sure 'FusionModel' class is importable and path structure matches training environment.")
        return

    # ==========================================
    # 3. 推理与收集数据
    # ==========================================
    obs_list = []
    gt_list = []
    pred_list = []
    sample_indices = []
    
    total_samples_collected = 0
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(test_loader):
            if total_samples_collected >= args.num_samples:
                break
                
            metadata, obs, action_fd, action_ex, gt = batch
            
            # 移动到 GPU
            metadata = metadata.to(device)
            obs_dev = obs.to(device)
            action_fd = action_fd.to(device)
            action_ex = action_ex.to(device)
            
            # 前向传播
            # 模型输出 pred_hat 形状通常为 [Batch, Pred_Len]
            pred_hat = model(obs_dev, action_fd, action_ex, metadata)
            
            # 收集数据 (转回 CPU numpy)
            # Obs: [Batch, Len, 2] -> 取 index 0 (CGM数值)
            batch_obs = obs[:, :, 0].numpy()
            
            # Ground Truth: [Batch, Len, 1] -> Squeeze 为 [Batch, Len]
            batch_gt = gt.squeeze(-1).numpy()
            
            # Pred: [Batch, Len] -> numpy
            batch_pred = pred_hat.cpu().numpy()
            
            # 存入列表
            current_batch_size = batch_obs.shape[0]
            needed = args.num_samples - total_samples_collected
            take = min(current_batch_size, needed)
            
            obs_list.append(batch_obs[:take])
            gt_list.append(batch_gt[:take])
            pred_list.append(batch_pred[:take])
            
            # 记录简单的索引用于展示
            start_idx = batch_idx * args.batch_size
            sample_indices.extend(list(range(start_idx, start_idx + take)))
            
            total_samples_collected += take

    # ==========================================
    # 4. 绘图
    # ==========================================
    if obs_list:
        obs_concat = np.concatenate(obs_list, axis=0)
        gt_concat = np.concatenate(gt_list, axis=0)
        pred_concat = np.concatenate(pred_list, axis=0)
        
        print(f"Visualizing {len(obs_concat)} samples...")
        plot_predictions(obs_concat, gt_concat, pred_concat, args, sample_indices)
    else:
        print("No data collected.")

if __name__ == "__main__":
    main()