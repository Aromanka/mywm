import os
import sys
import yaml
import torch
from typing import List, Optional, Union
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# 导入大模型相关
from transformers import AutoProcessor, AutoModelForVision2Seq
from ge_data.ge_hidden_states import build_content_list
from utils.build_prompt import build_prompt

# 导入VAE相关
# 将vae目录添加到路径，以便使用相对导入（与test_model.py相同的方式）
vae_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'vae')
if vae_dir not in sys.path:
    sys.path.insert(0, vae_dir)

# 直接导入（与test_model.py相同的方式）
# 注意：这可能会产生linter警告，但运行时应该没问题
from models import vae_models  # type: ignore
from experiment import VAEXperiment  # type: ignore

from config import SAVED_SFT_PATH, COLLATE_DATA_PATH, VAE_CHECKPOINT_PATH, VAE_CONFIG_PATH


class ImageEncoder:
    """
    图像编码器类
    将图像编码为VAE的latent_dim
    
    流程：
    1. 图像 -> 大模型 -> hidden states (4096维)
    2. hidden states -> VAE -> latent_dim (256维)
    """
    
    def __init__(
        self,
        vision_model_path: str = SAVED_SFT_PATH,
        vae_config_path: str = VAE_CONFIG_PATH,
        vae_checkpoint_path: Optional[str] = VAE_CHECKPOINT_PATH,
        device: Optional[str] = None
    ):
        """
        初始化图像编码器
        
        Args:
            vision_model_path: 视觉模型路径（用于生成hidden states）
            vae_config_path: VAE配置文件路径（默认使用VAE_CONFIG_PATH）
            vae_checkpoint_path: VAE checkpoint路径（默认使用VAE_CHECKPOINT_PATH，如果为None则不加载checkpoint）
            device: 设备（'cuda' 或 'cpu'），如果为None则自动选择
        """
        # 设置设备
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        print("=" * 80)
        print("Initializing Image Encoder")
        print("=" * 80)
        print(f"Device: {self.device}")
        
        # 加载视觉模型（用于生成hidden states）
        print(f"\n[Step 1] Loading vision model from {vision_model_path}...")
        self._load_vision_model(vision_model_path)
        print("Vision model loaded successfully!")
        
        # 加载VAE模型
        print(f"\n[Step 2] Loading VAE model from {vae_config_path}...")
        self._load_vae_model(vae_config_path, vae_checkpoint_path)
        print("VAE model loaded successfully!")
        
        print("\n" + "=" * 80)
        print("Image Encoder initialized successfully!")
        print("=" * 80)
    
    def _load_vision_model(self, model_path: str):
        """加载视觉模型"""
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Vision model path not found: {model_path}\n"
                f"Please check the model path."
            )
        
        # 加载processor
        self.processor = AutoProcessor.from_pretrained(model_path)
        
        # 加载模型
        self.vision_model = AutoModelForVision2Seq.from_pretrained(
            model_path,
            trust_remote_code=True,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto"
        )
        self.vision_model.eval()
    
    def _load_vae_model(self, config_path: str, checkpoint_path: Optional[str] = None):
        """加载VAE模型"""
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"VAE config path not found: {config_path}")
        
        # 加载配置
        with open(config_path, 'r') as file:
            config = yaml.safe_load(file)
        
        # 创建VAE模型
        model = vae_models[config['model_params']['name']](**config['model_params'])
        self.vae_experiment = VAEXperiment(model, config['exp_params'])
        
        # 加载checkpoint（如果提供）
        if checkpoint_path is not None:
            if not os.path.exists(checkpoint_path):
                raise FileNotFoundError(f"VAE checkpoint path not found: {checkpoint_path}")
            
            print(f"Loading VAE checkpoint from {checkpoint_path}...")
            checkpoint = torch.load(checkpoint_path, map_location='cpu')
            
            if 'state_dict' in checkpoint:
                state_dict = checkpoint['state_dict']
            else:
                state_dict = checkpoint
            
            # 处理PyTorch Lightning保存的state_dict键名（可能是'model.xxx'格式）
            new_state_dict = {}
            for k, v in state_dict.items():
                if k.startswith('model.'):
                    new_key = k[6:]  # 移除'model.'前缀
                    new_state_dict[new_key] = v
                else:
                    new_state_dict[k] = v
            
            # 尝试加载到experiment.model
            try:
                self.vae_experiment.model.load_state_dict(new_state_dict, strict=False)
                print("VAE checkpoint loaded successfully (model state_dict)")
            except Exception as e:
                try:
                    self.vae_experiment.load_state_dict(state_dict, strict=False)
                    print("VAE checkpoint loaded successfully (experiment state_dict)")
                except Exception as e2:
                    print(f"Warning: Some keys could not be loaded: {e2}")
        
        # 设置为评估模式并移动到设备
        self.vae_experiment.eval()
        self.vae_experiment = self.vae_experiment.to(self.device)
    
    def get_hidden_state(self, user_message: str, images: List[str]) -> torch.Tensor:
        """
        获取图像的hidden state（大模型编码）
        
        Args:
            user_message: 用户消息（字符串）
            images: 图片路径列表
            
        Returns:
            hidden_state: 最后一个token的hidden state，形状为 [batch_size, hidden_size]
        """
        # 构建content_list
        content_list = build_content_list(user_message, images)
        
        # 构建消息
        messages = [{
            "role": "user",
            "content": content_list
        }]
        
        # 使用processor处理输入
        inputs = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.device)
        
        # 获取最后一个有效token的索引
        if 'attention_mask' in inputs:
            last_indices = inputs['attention_mask'].sum(dim=1) - 1  # [batch_size]
        else:
            if 'input_ids' in inputs:
                input_ids = inputs['input_ids']
                non_zero_mask = (input_ids != 0).long()
                last_indices = non_zero_mask.sum(dim=1) - 1
                last_indices = torch.clamp(last_indices, min=0, max=input_ids.shape[1] - 1)
            else:
                last_indices = torch.tensor([inputs['input_ids'].shape[1] - 1], device=self.device)
        
        # 前向传播获取hidden states（不生成，只编码）
        with torch.no_grad():
            outputs = self.vision_model(
                **inputs,
                output_hidden_states=True,
                return_dict=True
            )
        
        # 获取最后一层的hidden states
        if hasattr(outputs, 'hidden_states') and outputs.hidden_states is not None:
            last_layer_hidden_state = outputs.hidden_states[-1]
        elif hasattr(outputs, 'last_hidden_state'):
            last_layer_hidden_state = outputs.last_hidden_state
        else:
            raise ValueError("Cannot find hidden states in model outputs")
        
        # 提取最后一个token的hidden state
        batch_indices = torch.arange(len(last_indices), device=self.device)
        last_token_hidden_state = last_layer_hidden_state[batch_indices, last_indices]
        
        return last_token_hidden_state
    
    def encode_images(
        self,
        images: Union[str, List[str]],
        return_mu_logvar: bool = False
    ) -> Union[torch.Tensor, tuple]:
        """
        将图像编码为VAE的latent_dim
        
        Args:
            images: 图像路径（字符串）或图像路径列表
            return_mu_logvar: 如果为True，返回(mu, log_var)元组；如果为False，返回重参数化后的z
            
        Returns:
            如果return_mu_logvar=False: latent code z，形状为 [batch_size, latent_dim]
            如果return_mu_logvar=True: (mu, log_var)元组，每个形状为 [batch_size, latent_dim]
        """
        # 处理输入：确保images是列表
        if isinstance(images, str):
            images = [images]
        
        # 检查图像文件是否存在
        for img_path in images:
            if not os.path.exists(img_path):
                raise FileNotFoundError(f"Image file not found: {img_path}")
        
        # 构建prompt（根据图像数量）
        images_num = len(images)
        user_message = build_prompt(images_num)
        
        # 步骤1: 图像 -> hidden states
        with torch.no_grad():
            hidden_state = self.get_hidden_state(user_message, images)
            
            # 确保hidden_state是float32且形状正确 [batch_size, hidden_dim]
            if hidden_state.dtype != torch.float32:
                hidden_state = hidden_state.float()
            
            # 如果hidden_state是2D的，确保batch维度存在
            if hidden_state.dim() == 1:
                hidden_state = hidden_state.unsqueeze(0)  # [1, hidden_dim]
            
            # 确保hidden_state在正确的设备上
            hidden_state = hidden_state.to(self.device)
            
            # 步骤2: hidden states -> VAE latent_dim
            mu, log_var = self.vae_experiment.model.encode(hidden_state)
            
            if return_mu_logvar:
                return mu, log_var
            else:
                # 重参数化得到z
                z = self.vae_experiment.model.reparameterize(mu, log_var)
                return z
    
    def encode_images_batch(
        self,
        images_list: List[List[str]],
        return_mu_logvar: bool = False
    ) -> Union[torch.Tensor, tuple]:
        """
        批量编码图像列表
        
        Args:
            images_list: 图像路径列表的列表，每个子列表包含一个样本的图像
            return_mu_logvar: 如果为True，返回(mu, log_var)元组；如果为False，返回重参数化后的z
            
        Returns:
            如果return_mu_logvar=False: latent codes z，形状为 [batch_size, latent_dim]
            如果return_mu_logvar=True: (mu, log_var)元组，每个形状为 [batch_size, latent_dim]
        """
        all_mu = []
        all_log_var = []
        
        for images in images_list:
            mu, log_var = self.encode_images(images, return_mu_logvar=True)
            all_mu.append(mu)
            all_log_var.append(log_var)
        
        # 拼接所有结果
        mu_batch = torch.cat(all_mu, dim=0)
        log_var_batch = torch.cat(all_log_var, dim=0)
        
        if return_mu_logvar:
            return mu_batch, log_var_batch
        else:
            # 重参数化得到z
            z_batch = self.vae_experiment.model.reparameterize(mu_batch, log_var_batch)
            return z_batch


def main():
    """
    主函数：示例用法
    """
    import argparse
    
    parser = argparse.ArgumentParser(description='Encode images to VAE latent_dim')
    parser.add_argument('--vision_model', type=str, default=SAVED_SFT_PATH,
                        help='Path to the vision model')
    parser.add_argument('--vae_config', type=str, default=VAE_CONFIG_PATH,
                        help='Path to the VAE config file')
    parser.add_argument('--vae_checkpoint', type=str, default=VAE_CHECKPOINT_PATH,
                        help='Path to the VAE checkpoint file')
    parser.add_argument('--images', type=str, nargs='+', required=True,
                        help='Image paths to encode')
    parser.add_argument('--return_mu_logvar', action='store_true',
                        help='Return (mu, log_var) instead of reparameterized z')
    
    args = parser.parse_args()
    
    # 初始化编码器
    encoder = ImageEncoder(
        vision_model_path=args.vision_model,
        vae_config_path=args.vae_config,
        vae_checkpoint_path=args.vae_checkpoint
    )
    
    # 编码图像
    print(f"\nEncoding {len(args.images)} image(s)...")
    result = encoder.encode_images(args.images, return_mu_logvar=args.return_mu_logvar)
    
    if args.return_mu_logvar:
        mu, log_var = result
        print(f"\nEncoded latent codes:")
        print(f"  mu shape: {mu.shape}")
        print(f"  log_var shape: {log_var.shape}")
        print(f"  mu sample: {mu[0, :5]}")
        print(f"  log_var sample: {log_var[0, :5]}")
    else:
        z = result
        print(f"\nEncoded latent code:")
        print(f"  z shape: {z.shape}")
        print(f"  z sample: {z[0, :5]}")


def test(
    num_samples: int = 3,
    vision_model_path: str = SAVED_SFT_PATH,
    vae_config_path: str = VAE_CONFIG_PATH,
    vae_checkpoint_path: Optional[str] = VAE_CHECKPOINT_PATH,
    data_path: str = COLLATE_DATA_PATH
):
    """
    测试函数：从数据集中加载几个样本进行编码测试
    
    Args:
        num_samples: 要测试的样本数量（默认3个）
        vision_model_path: 视觉模型路径
        vae_config_path: VAE配置文件路径
        vae_checkpoint_path: VAE checkpoint路径
        data_path: 数据集路径
    """
    import random
    from utils.load_food_data import load_collated_food_data
    
    print("=" * 80)
    print("Image Encoder Test")
    print("=" * 80)
    
    # 加载数据集
    print(f"\n[Step 1] Loading dataset from {data_path}...")
    try:
        data_loader = load_collated_food_data(data_path)
        print(f"Successfully loaded {len(data_loader)} samples")
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Please check COLLATE_DATA_PATH in config.py")
        return
    except Exception as e:
        print(f"Error loading dataset: {e}")
        import traceback
        traceback.print_exc()
        return
    
    if len(data_loader) == 0:
        print("Error: No samples found in dataset!")
        return
    
    # 筛选有图片的样本
    print(f"\n[Step 2] Filtering samples with at least 1 image...")
    samples_with_images = data_loader.get_items_with_images(min_images=1)
    if len(samples_with_images) == 0:
        print("Error: No samples with images found!")
        return
    
    print(f"Found {len(samples_with_images)} samples with images")
    
    # 随机选择指定数量的样本
    sample_size = min(num_samples, len(samples_with_images))
    selected_samples = random.sample(samples_with_images, sample_size)
    print(f"Randomly selected {sample_size} samples for testing")
    
    # 初始化编码器
    print(f"\n[Step 3] Initializing ImageEncoder...")
    try:
        encoder = ImageEncoder(
            vision_model_path=vision_model_path,
            vae_config_path=vae_config_path,
            vae_checkpoint_path=vae_checkpoint_path
        )
    except Exception as e:
        print(f"Error initializing ImageEncoder: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # 对每个样本进行编码测试
    print(f"\n[Step 4] Encoding {sample_size} samples...")
    print("=" * 80)
    
    success_count = 0
    error_count = 0
    
    for idx, sample in enumerate(selected_samples, 1):
        print(f"\n{'=' * 80}")
        print(f"Sample {idx}/{sample_size}")
        print("=" * 80)
        
        # 获取样本信息
        food_name = sample.get('food_name', 'N/A')
        image_paths = sample.get('img_paths', [])
        images_num = sample.get('img_paths_count', len(image_paths))
        
        print(f"Food name: {food_name}")
        print(f"Number of images: {images_num}")
        print(f"Image paths:")
        for i, img_path in enumerate(image_paths, 1):
            exists = "✓" if os.path.exists(img_path) else "✗"
            print(f"  {i}. {exists} {img_path}")
        
        # 检查图像文件是否存在
        valid_image_paths = [path for path in image_paths if os.path.exists(path)]
        if not valid_image_paths:
            print(f"\n⚠ Warning: No valid image files found for this sample, skipping...")
            error_count += 1
            continue
        
        # 进行编码
        print(f"\nEncoding {len(valid_image_paths)} image(s)...")
        try:
            # 编码为latent_dim
            z = encoder.encode_images(valid_image_paths, return_mu_logvar=False)
            
            print(f"\n✓ Encoding successful!")
            print(f"  Latent code shape: {z.shape}")
            print(f"  Latent code dtype: {z.dtype}")
            print(f"  Latent code sample (first 5 dims): {z[0, :5]}")
            print(f"  Latent code stats:")
            print(f"    - Mean: {z.mean().item():.6f}")
            print(f"    - Std: {z.std().item():.6f}")
            print(f"    - Min: {z.min().item():.6f}")
            print(f"    - Max: {z.max().item():.6f}")
            
            # 也可以获取mu和log_var
            mu, log_var = encoder.encode_images(valid_image_paths, return_mu_logvar=True)
            print(f"\n  Mu shape: {mu.shape}")
            print(f"  Log_var shape: {log_var.shape}")
            print(f"  Mu sample (first 5 dims): {mu[0, :5]}")
            print(f"  Log_var sample (first 5 dims): {log_var[0, :5]}")
            
            success_count += 1
            
        except Exception as e:
            print(f"\n✗ Error during encoding: {e}")
            import traceback
            traceback.print_exc()
            error_count += 1
            continue
    
    # 打印总结
    print("\n" + "=" * 80)
    print("Test Summary")
    print("=" * 80)
    print(f"Total samples tested: {sample_size}")
    print(f"Successful: {success_count}")
    print(f"Errors: {error_count}")
    print("=" * 80)
    
    if success_count > 0:
        print("\n✓ Test completed successfully!")
    else:
        print("\n✗ All tests failed!")


if __name__ == "__main__":
    # main()
    test()

