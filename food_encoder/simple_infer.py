import os
import sys
import random
import torch
from typing import List, Optional
from transformers import AutoProcessor, AutoModelForVision2Seq
from utils.build_calibrate_dataset import build_content_list
from utils.build_prompt import build_prompt, build_fake_prompt
from utils.load_food_data import load_collated_food_data
from config import TEST_SAMPLE_SIZE, SAVED_SFT_PATH, COLLATE_DATA_PATH

# =================配置=================
# 推理参数
MAX_NEW_TOKENS = 400


# =================简单推理类=================

class SimpleInference:
    """
    简单推理类
    直接使用微调后的模型进行推理，无需级联逻辑
    """
    
    def __init__(
        self,
        model_path: str = SAVED_SFT_PATH,
        max_new_tokens: int = MAX_NEW_TOKENS
    ):
        """
        初始化简单推理类
        
        Args:
            model_path: 已保存的SFT模型路径（默认使用SAVED_SFT_PATH）
            max_new_tokens: 推理时的最大生成token数
        """
        self.max_new_tokens = max_new_tokens
        
        # 检查模型路径是否存在
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model path not found: {model_path}\n"
                f"Please run save_sft_model.py first to save the fine-tuned model."
            )
        
        # 加载processor用于处理多模态输入（从保存的模型路径加载）
        print(f"Loading processor from {model_path}...")
        self.processor = AutoProcessor.from_pretrained(model_path)
        print("Processor loaded successfully!")
        
        # 加载模型
        print(f"Loading model from {model_path}...")
        self.model = AutoModelForVision2Seq.from_pretrained(
            model_path,
            trust_remote_code=True,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto"
        )
        
        # 获取设备
        self.device = next(self.model.parameters()).device
        print(f"Model loaded successfully on device: {self.device}!")
        print("Simple inference system initialized!")
    
    def infer(self, user_message: str, images: List[str] = None) -> str:
        """
        使用transformers进行推理
        
        Args:
            user_message: 用户消息（字符串）
            images: 图片路径列表
            
        Returns:
            模型生成的响应文本
        """
        if images is None:
            images = []
        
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
        
        # 使用模型生成
        with torch.no_grad():
            outputs = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens)
        
        # 解码输出（跳过输入部分）
        generated_text = self.processor.decode(
            outputs[0][inputs["input_ids"].shape[-1]:],
            skip_special_tokens=True
        )
        
        return generated_text
    
    def get_prompt_hidden_state(self, user_message: str, images: List[str] = None) -> torch.Tensor:
        """
        获取编码prompt的hidden state（最后一层LM head前的hidden layer）
        
        Args:
            user_message: 用户消息（字符串）
            images: 图片路径列表
            
        Returns:
            hidden_state: 最后一层的hidden state，形状为 [batch_size, seq_len, hidden_size]
        """
        if images is None:
            images = []
        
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
        
        # 前向传播获取hidden states（不生成，只编码）
        with torch.no_grad():
            outputs = self.model(
                **inputs,
                output_hidden_states=True,
                return_dict=True
            )
        
        # 获取最后一层的hidden states（LM head前的hidden layer）
        if hasattr(outputs, 'hidden_states') and outputs.hidden_states is not None:
            # 获取最后一层的hidden state
            last_hidden_state = outputs.hidden_states[-1]  # [batch_size, seq_len, hidden_size]
        elif hasattr(outputs, 'last_hidden_state'):
            last_hidden_state = outputs.last_hidden_state
        else:
            raise ValueError("Cannot find hidden states in model outputs")
        
        return last_hidden_state


# =================主函数=================

def main():
    """
    主函数：从数据集中选取样本进行推理
    """
    # 初始化推理系统
    print("\n" + "=" * 80)
    print("Initializing inference system...")
    print("=" * 80)
    print(f"Loading model from: {SAVED_SFT_PATH}")
    inferencer = SimpleInference(
        model_path=SAVED_SFT_PATH,
        max_new_tokens=MAX_NEW_TOKENS
    )
    
    # 加载数据集
    print("\n" + "=" * 80)
    print("Loading dataset...")
    print("=" * 80)
    print(f"Data path: {COLLATE_DATA_PATH}")
    try:
        data_loader = load_collated_food_data(COLLATE_DATA_PATH)
        print(f"Successfully loaded {len(data_loader)} samples")
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Please check COLLATE_DATA_PATH in config.py")
        return
    
    if len(data_loader) == 0:
        print("Error: No samples found in dataset!")
        return
    
    # 筛选有图片的样本
    samples_with_images = data_loader.get_items_with_images(min_images=1)
    if len(samples_with_images) == 0:
        print("Error: No samples with images found!")
        return
    
    print(f"Found {len(samples_with_images)} samples with images")
    
    # 随机选择 TEST_SAMPLE_SIZE 个样本
    sample_size = min(TEST_SAMPLE_SIZE, len(samples_with_images))
    selected_samples = random.sample(samples_with_images, sample_size)
    print(f"Randomly selected {sample_size} samples for inference")
    
    # 对每个样本进行推理
    for idx, sample in enumerate(selected_samples, 1):
        print("\n" + "=" * 80)
        print(f"Sample {idx}/{sample_size}")
        print("=" * 80)
        
        # 获取图像路径和数量
        image_paths = sample.get('img_paths', [])
        images_num = sample.get('img_paths_count', len(image_paths))
        
        print(f"Food name: {sample.get('food_name', 'N/A')}")
        print(f"Number of images: {images_num}")
        print(f"Image paths: {image_paths}")
        
        # 使用 build_prompt 构建 prompt
        # user_message = build_prompt(images_num)
        user_message = build_fake_prompt()
        print(f"\nPrompt:\n{user_message}")
        
        # 进行推理
        print("\n" + "-" * 80)
        print("Running inference...")
        print("-" * 80)
        
        try:
            result = inferencer.infer(user_message, image_paths)
            
            print("\n" + "=" * 80)
            print("Inference Result:")
            print("=" * 80)
            print(result)
            print("=" * 80)
        except Exception as e:
            print(f"Error during inference: {e}")
            import traceback
            traceback.print_exc()
    
    print("\n" + "=" * 80)
    print("All inferences completed!")
    print("=" * 80)


if __name__ == "__main__":
    main()

