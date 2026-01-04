import os
import yaml
import torch
import argparse
from pathlib import Path
from models import *
from experiment import VAEXperiment
from dataset import VAEDataset
import torchvision.utils as vutils


def test_model(config_path, checkpoint_path, num_images=8, output_dir="test_recs"):
    """
    测试训练好的VAE模型
    
    Args:
        config_path: 配置文件路径
        checkpoint_path: checkpoint文件路径
        num_images: 测试图片数量（5-10张）
        output_dir: 输出目录
    """
    # 加载配置
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)
    
    # 创建输出目录
    Path(output_dir).mkdir(exist_ok=True, parents=True)
    
    # 创建模型
    model = vae_models[config['model_params']['name']](**config['model_params'])
    experiment = VAEXperiment(model, config['exp_params'])
    
    # 加载checkpoint
    print(f"Loading checkpoint from {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    if 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    else:
        state_dict = checkpoint
    
    # PyTorch Lightning保存的state_dict键名可能是'model.xxx'格式
    # 需要将'model.xxx'映射到experiment.model的对应层
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith('model.'):
            # 移除'model.'前缀，直接加载到experiment.model
            new_key = k[6:]  # 移除'model.'前缀
            new_state_dict[new_key] = v
        else:
            new_state_dict[k] = v
    
    # 尝试加载到experiment.model（VAE模型本身）
    try:
        experiment.model.load_state_dict(new_state_dict, strict=False)
        print("Loaded checkpoint successfully (model state_dict)")
    except:
        # 如果失败，尝试加载到整个experiment
        try:
            experiment.load_state_dict(state_dict, strict=False)
            print("Loaded checkpoint successfully (experiment state_dict)")
        except Exception as e:
            print(f"Warning: Some keys could not be loaded: {e}")
            # 即使有部分键无法加载，也继续执行
    
    experiment.eval()
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    experiment = experiment.to(device)
    print(f"Using device: {device}")
    
    # 准备数据
    print("Loading dataset...")
    pin_memory = config['trainer_params'].get('gpus', [0])[0] != -1 if 'gpus' in config['trainer_params'] else False
    data = VAEDataset(**config["data_params"], pin_memory=pin_memory)
    data.setup()
    
    # 获取验证集数据
    val_loader = data.val_dataloader()
    batch = next(iter(val_loader))
    images, labels = batch
    
    # 选择指定数量的图片
    num_images = min(num_images, images.size(0))
    test_images = images[:num_images].to(device)
    test_labels = labels[:num_images].to(device) if labels is not None else None
    
    print(f"Testing on {num_images} images...")
    
    # 编码
    with torch.no_grad():
        # 获取编码（mu和log_var）
        mu, log_var = experiment.model.encode(test_images)
        print(f"Encoded latent dimension: {mu.shape}")
        print(f"  - Batch size: {mu.shape[0]}")
        print(f"  - Latent dim: {mu.shape[1]}")
        
        # 重建
        recons = experiment.model.generate(test_images, labels=test_labels)
    
    # 保存原图和重建结果
    # 将原图和重建结果拼接在一起进行对比
    comparison = torch.cat([test_images, recons], dim=0)
    
    # 保存对比图（原图在上，重建在下）
    output_path = os.path.join(output_dir, "comparison.png")
    vutils.save_image(
        comparison.cpu(),
        output_path,
        normalize=True,
        nrow=num_images
    )
    print(f"Saved comparison image to {output_path}")
    
    # 分别保存原图和重建结果
    original_path = os.path.join(output_dir, "original.png")
    vutils.save_image(
        test_images.cpu(),
        original_path,
        normalize=True,
        nrow=num_images
    )
    print(f"Saved original images to {original_path}")
    
    recon_path = os.path.join(output_dir, "reconstructed.png")
    vutils.save_image(
        recons.cpu(),
        recon_path,
        normalize=True,
        nrow=num_images
    )
    print(f"Saved reconstructed images to {recon_path}")
    
    # 保存每张图片的单独对比
    for i in range(num_images):
        single_comparison = torch.cat([test_images[i:i+1], recons[i:i+1]], dim=0)
        single_path = os.path.join(output_dir, f"image_{i+1}_comparison.png")
        vutils.save_image(
            single_comparison.cpu(),
            single_path,
            normalize=True,
            nrow=2
        )
    
    print(f"Saved individual comparisons to {output_dir}/image_*_comparison.png")
    print("\nTest completed successfully!")
    print(f"Results saved in: {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Test trained VAE model')
    parser.add_argument('--config', '-c',
                       dest="config_path",
                       metavar='FILE',
                       help='path to the config file',
                       default='configs/vae.yaml')
    parser.add_argument('--checkpoint', '-ckpt',
                       dest="checkpoint_path",
                       metavar='FILE',
                       help='path to the checkpoint file',
                       default='logs/version_3/checkpoints/last.ckpt')
    parser.add_argument('--num_images', '-n',
                       type=int,
                       default=8,
                       help='number of images to test (default: 8)')
    parser.add_argument('--output_dir', '-o',
                       default='test_recs',
                       help='output directory (default: test_recs)')
    
    args = parser.parse_args()
    
    test_model(
        config_path=args.config_path,
        checkpoint_path=args.checkpoint_path,
        num_images=args.num_images,
        output_dir=args.output_dir
    )

