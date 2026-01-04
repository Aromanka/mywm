import re
import json
import os
import sys
import random
import torch
import numpy as np
from typing import Dict, List, Tuple, Optional
from transformers import AutoProcessor, AutoTokenizer
from swift.llm import get_model_tokenizer
from swift.tuners import Swift
from openai import OpenAI

# 添加当前目录到sys.path以便导入calibrate模块
sys.path.append("/home/bml/storage/mnt/v-044d0fb740b04ad3/org/X_Life/food_agent/script_2/calibrate")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from calibrate_model import CalibrateMLP, load_best_model
from build_calibrate_dataset import (
    parse_output,
    extract_nutrition_value,
    build_content_list,
    flatten_entry_to_features,
    load_dataset,
    MAX_FOOD_NAME_LENGTH,
    MAX_INGREDIENTS_LENGTH,
    CONFIDENCE_QUERY
)

# =================配置=================
# 微调模型路径
BASE_MODEL_PATH = r"/home/bml/storage/mnt/v-044d0fb740b04ad3/org/X_Life/food_agent/script_2/model/Qwen/Qwen3-VL-8B-Instruct"
CHECKPOINT_PATH = r"/home/bml/storage/mnt/v-044d0fb740b04ad3/org/X_Life/food_agent/script_2/model/Finetuned/v21-20251109-023004/checkpoint-770"

# 校准MLP模型路径
CALIBRATE_MODEL_PATH = r"./calibrate/model/best_model.pth"

# 数据集路径（用于测试）
DATASET_PATH = r"/home/bml/storage/mnt/v-044d0fb740b04ad3/org/X_Life/food_agent/data/train_data_2.jsonl"

# 大模型API配置
# Deepseek
# MODEL = "deepseek-chat"
# client = OpenAI(
#     api_key="sk-615db1150faf4ccfabafe54a0108c356",
#     base_url="https://api.deepseek.com/v1",
# )

# Qwen
MODEL = "qwen-vl-plus-latest"
client = OpenAI(
    api_key="sk-b5b2c57e5dbd4a58a71a2389a1043281",
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)

# 置信度阈值
CONFIDENCE_THRESHOLD = 70.0  # 如果校准后的置信度低于此阈值，则调用大模型API

# 推理参数
MAX_NEW_TOKENS = 400
CONFIDENCE_MAX_NEW_TOKENS = 100

# LLM API 固定提示词（用于识别食物名称）
FOOD_NAME_PROMPT = """请识别图片中的食物/饮品/一顿饭的名称。
请只输出其名称，不要输出其他内容。如果无法识别或不符合正常食物特征，请返回"不是食物"。
"""


# =================工具函数=================

def call_llm_api(images: List[str] = None) -> str:
    """
    调用大模型API识别食物名称
    
    Args:
        images: 图片路径列表
        
    Returns:
        食物名称（如果图片不是食物，返回"不是食物"）
    """
    if images is None or len(images) == 0:
        return "不是食物"
    
    try:
        # 构建消息内容：先添加所有图片，然后添加文本提示
        content_list = []
        
        # 添加所有图片
        for img_path in images:
            content_list.append({
                "type": "image",
                "image": img_path
            })
        
        # 添加文本提示
        content_list.append({
            "type": "text",
            "text": FOOD_NAME_PROMPT
        })
        
        # 构建消息
        messages = [{
            "role": "user",
            "content": content_list
        }]
        
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            temperature=0.1,
            max_tokens=50  # 只需要食物名称，不需要太多token
        )
        result = response.choices[0].message.content.strip()
        return result
    except Exception as e:
        print(f"Error calling LLM API: {e}")
        return "不是食物"


# =================级联推理类=================

class CascadeInference:
    """
    级联推理类
    结合微调模型、校准MLP和大模型API进行级联推理
    """
    
    def __init__(
        self,
        base_model_path: str,
        checkpoint_path: str,
        calibrate_model_path: str,
        confidence_threshold: float = CONFIDENCE_THRESHOLD,
        max_new_tokens: int = MAX_NEW_TOKENS,
        confidence_max_new_tokens: int = CONFIDENCE_MAX_NEW_TOKENS
    ):
        """
        初始化级联推理类
        
        Args:
            base_model_path: 基础模型路径
            checkpoint_path: 微调模型checkpoint路径
            calibrate_model_path: 校准MLP模型路径
            confidence_threshold: 置信度阈值
            max_new_tokens: 推理时的最大生成token数
            confidence_max_new_tokens: 置信度查询时的最大生成token数
        """
        self.confidence_threshold = confidence_threshold
        self.max_new_tokens = max_new_tokens
        self.confidence_max_new_tokens = confidence_max_new_tokens
        
        # 加载微调模型
        print("Loading fine-tuned model...")
        self.processor = AutoProcessor.from_pretrained(base_model_path)
        self.model, self.tokenizer = get_model_tokenizer(base_model_path)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        print("Base model loaded successfully!")
        
        print(f"Loading Swift checkpoint from {checkpoint_path}...")
        self.model = Swift.from_pretrained(self.model, checkpoint_path)
        self.model.eval()
        print("Fine-tuned model loaded successfully!")
        
        # 加载校准MLP模型
        print(f"Loading calibrate MLP model from {calibrate_model_path}...")
        if not os.path.exists(calibrate_model_path):
            print(f"Warning: Calibrate model not found at {calibrate_model_path}")
            print("Will use raw confidence without calibration.")
            self.calibrate_model = None
        else:
            checkpoint = torch.load(calibrate_model_path, map_location='cpu')
            model_config = checkpoint['model_config']
            self.calibrate_model = CalibrateMLP(
                input_dim=model_config['input_dim'],
                hidden_dims=model_config['hidden_dims'],
                dropout=model_config['dropout'],
                use_batch_norm=model_config['use_batch_norm']
            )
            self.calibrate_model.load_state_dict(checkpoint['model_state_dict'])
            self.calibrate_model.eval()
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            self.calibrate_model = self.calibrate_model.to(self.device)
            print("Calibrate MLP model loaded successfully!")
        
        print("Cascade inference system initialized!")
    
    def infer_with_finetuned_model(self, user_message, images: List[str], llm_guide_msg=None) -> Tuple[str, Dict, str]:
        """
        使用微调模型进行推理
        
        Args:
            user_message: 用户消息（字符串或列表）
            images: 图片路径列表
            
        Returns:
            (pred_response, pred_dict, confidence_query_result)
            - pred_response: 模型生成的响应文本
            - pred_dict: 解析后的响应字典
            - confidence_query_result: 置信度查询结果文本
        """
        # 构建content_list
        if llm_guide_msg is not None:
            user_message = llm_guide_msg + "\n" + user_message
        content_list = build_content_list(user_message, images)
        
        # 第一次推理：生成响应
        messages = [{
            "role": "user",
            "content": content_list
        }]
        
        inputs = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.model.device)
        
        with torch.no_grad():
            outputs = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens)
            generated_text = self.processor.decode(outputs[0][inputs["input_ids"].shape[-1]:])
        
        # 解析输出
        pred_dict = parse_output(generated_text)

        # 如果是第二次推理，忽略置信度查询，直接返回结果
        if llm_guide_msg is not None:
            return generated_text, pred_dict, None
        
        # 第二次推理：查询置信度
        conversation_history = []
        conversation_history.append({
            "role": "user",
            "content": content_list
        })
        conversation_history.append({
            "role": "assistant",
            "content": [{"type": "text", "text": generated_text}]
        })
        conversation_history.append({
            "role": "user",
            "content": [{"type": "text", "text": CONFIDENCE_QUERY}]
        })
        
        confidence_inputs = self.processor.apply_chat_template(
            conversation_history,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.model.device)
        
        with torch.no_grad():
            confidence_outputs = self.model.generate(**confidence_inputs, max_new_tokens=self.confidence_max_new_tokens)
            confidence_query_result = self.processor.decode(confidence_outputs[0][confidence_inputs["input_ids"].shape[-1]:])
        
        return generated_text, pred_dict, confidence_query_result
    
    def build_features(self, pred_dict: Dict, confidence_query_result: str) -> torch.Tensor:
        """
        构建特征向量用于校准MLP
        
        Args:
            pred_dict: 解析后的模型输出字典
            confidence_query_result: 置信度查询结果文本
            
        Returns:
            特征向量张量
        """
        entry = {}
        
        # 处理Nutrition数值
        nutrition_keys = ['mass', 'calories', 'fat', 'carbs', 'protein']
        nutrition_values = []
        if "Nutrition" in pred_dict and isinstance(pred_dict["Nutrition"], dict):
            nutrition_dict = pred_dict["Nutrition"]
            for key in nutrition_keys:
                value = extract_nutrition_value(nutrition_dict.get(key, '0'))
                nutrition_values.append(value)
        else:
            nutrition_values = [0.0] * len(nutrition_keys)
        
        entry['nutrition'] = nutrition_values
        
        # 处理Food name文本
        if "Food name" in pred_dict:
            food_name_text = pred_dict["Food name"]
            food_name_tokens = self.tokenizer.encode(food_name_text, add_special_tokens=False)
            if len(food_name_tokens) > MAX_FOOD_NAME_LENGTH:
                food_name_tokens = food_name_tokens[:MAX_FOOD_NAME_LENGTH]
            else:
                food_name_tokens = food_name_tokens + [self.tokenizer.pad_token_id] * (MAX_FOOD_NAME_LENGTH - len(food_name_tokens))
        else:
            food_name_tokens = [self.tokenizer.pad_token_id] * MAX_FOOD_NAME_LENGTH
        
        entry['food_name_tokens'] = food_name_tokens
        
        # 处理Ingredients文本
        if "Ingredients" in pred_dict:
            ingredients_text = pred_dict["Ingredients"]
            ingredients_tokens = self.tokenizer.encode(ingredients_text, add_special_tokens=False)
            if len(ingredients_tokens) > MAX_INGREDIENTS_LENGTH:
                ingredients_tokens = ingredients_tokens[:MAX_INGREDIENTS_LENGTH]
            else:
                ingredients_tokens = ingredients_tokens + [self.tokenizer.pad_token_id] * (MAX_INGREDIENTS_LENGTH - len(ingredients_tokens))
        else:
            ingredients_tokens = [self.tokenizer.pad_token_id] * MAX_INGREDIENTS_LENGTH
        
        entry['ingredients_tokens'] = ingredients_tokens
        
        # 处理置信度query结果
        confidence_value = 0.0
        if confidence_query_result:
            match = re.search(r'(\d+)', confidence_query_result)
            if match:
                try:
                    confidence_value = float(match.group(1))
                    confidence_value = max(0.0, min(100.0, confidence_value))
                except ValueError:
                    pass
        
        entry['model_confidence'] = confidence_value
        
        # 展平为特征向量
        features = flatten_entry_to_features(entry)
        features_tensor = torch.FloatTensor(features).unsqueeze(0)  # shape: (1, n_features)
        
        return features_tensor
    
    def calibrate_confidence(self, features: torch.Tensor) -> float:
        """
        使用校准MLP校准置信度
        
        Args:
            features: 特征向量张量
            
        Returns:
            校准后的置信度（0-100）
        """
        if self.calibrate_model is None:
            # 如果没有校准模型，返回原始置信度
            return features[0, -1].item()  # 返回model_confidence
        
        features = features.to(self.device)
        with torch.no_grad():
            calibrated_confidence = self.calibrate_model(features)
            calibrated_confidence = calibrated_confidence[0, 0].item()  # 提取标量值
        
        return calibrated_confidence
    
    def cascade_infer(self, user_message, images: List[str] = None) -> Dict:
        """
        级联推理：微调模型 -> 校准置信度 -> 大模型API（如果需要）
        
        Args:
            user_message: 用户消息（字符串或列表）
            images: 图片路径列表
            
        Returns:
            包含推理结果的字典：
            - finetuned_response: 微调模型的响应
            - finetuned_pred_dict: 微调模型解析后的字典
            - raw_confidence: 原始置信度
            - calibrated_confidence: 校准后的置信度
            - use_api: 是否使用了API
            - api_response: API响应（如果使用）
            - final_response: 最终响应
        """
        if images is None:
            images = []
        
        result = {
            'finetuned_response': None,
            'finetuned_pred_dict': None,
            'raw_confidence': None,
            'calibrated_confidence': None,
            'use_api': False,
            'api_response': None,
            'final_response': None
        }
        
        # 第一步：使用微调模型推理
        print("\n[Step 1] Using fine-tuned model for inference...")
        finetuned_response, pred_dict, confidence_query_result = self.infer_with_finetuned_model(
            user_message, images
        )
        result['finetuned_response'] = finetuned_response
        result['finetuned_pred_dict'] = pred_dict
        
        # 提取原始置信度
        raw_confidence = 0.0
        if confidence_query_result:
            match = re.search(r'(\d+)', confidence_query_result)
            if match:
                try:
                    raw_confidence = float(match.group(1))
                    raw_confidence = max(0.0, min(100.0, raw_confidence))
                except ValueError:
                    pass
        result['raw_confidence'] = raw_confidence
        
        # 第二步：构建特征并校准置信度
        print("[Step 2] Calibrating confidence...")
        features = self.build_features(pred_dict, confidence_query_result)
        calibrated_confidence = self.calibrate_confidence(features)
        result['calibrated_confidence'] = calibrated_confidence
        
        print(f"  Raw confidence: {raw_confidence:.2f}")
        print(f"  Calibrated confidence: {calibrated_confidence:.2f}")
        print(f"  Threshold: {self.confidence_threshold:.2f}")
        
        # 第三步：判断是否需要调用大模型API
        if calibrated_confidence < self.confidence_threshold:
            print(f"[Step 3] Confidence below threshold, calling LLM API to identify food name...")
            # 调用LLM API识别食物名称
            food_name = call_llm_api(images)
            print(f"  LLM identified food name: {food_name}")
            if food_name == "不是食物":
                print(f"  LLM identified food name is not food.")
                # result['final_response'] = finetuned_response
                # return result
                return None
            
            # 使用LLM识别的食物名称作为指导信息，重新进行推理
            # llm_guide_msg 只包含指导信息，不包含原始 user_message
            llm_guide_msg = f"食物名称：{food_name}"
            finetuned_response_guided, pred_dict_guided, _ = self.infer_with_finetuned_model(
                user_message, images, llm_guide_msg
            )
            
            # 更新结果
            result['finetuned_response'] = finetuned_response_guided
            result['finetuned_pred_dict'] = pred_dict_guided
            result['use_api'] = True
            result['api_response'] = food_name  # LLM返回的食物名称
            result['final_response'] = finetuned_response_guided
            print(f"  Guided inference completed using food name: {food_name}")
        else:
            print(f"[Step 3] Confidence above threshold, using fine-tuned model response.")
            result['final_response'] = finetuned_response
        
        return result


# =================主函数=================

def main():
    """
    主函数：演示级联推理
    从数据集中加载一条sample进行测试
    """
    # 初始化级联推理系统
    cascade = CascadeInference(
        base_model_path=BASE_MODEL_PATH,
        checkpoint_path=CHECKPOINT_PATH,
        calibrate_model_path=CALIBRATE_MODEL_PATH,
        confidence_threshold=CONFIDENCE_THRESHOLD
    )
    
    # 加载数据集
    print("\n" + "=" * 80)
    print("Loading dataset...")
    print("=" * 80)
    all_samples = load_dataset(DATASET_PATH)
    print(f"Total samples: {len(all_samples)}")
    
    if len(all_samples) == 0:
        print("Error: No samples found in dataset!")
        return
    
    # 随机选择一条sample
    test_sample = random.choice(all_samples)
    print(f"\nRandomly selected 1 sample for testing")
    
    # 提取消息和图片
    messages = test_sample.get("messages", [])
    images = test_sample.get("images", [])
    
    # 找到user和assistant消息
    user_message = None
    label_response = None
    for msg in messages:
        if msg.get("role") == "user":
            user_message = msg.get("content", "")
        elif msg.get("role") == "assistant":
            label_response = msg.get("content", "")
    
    if not user_message or not label_response:
        print("Error: Sample does not contain user message or assistant response!")
        return
    
    # 打印sample信息
    print("\n" + "=" * 80)
    print("Sample Information:")
    print("=" * 80)
    print(f"User message: {user_message}")
    print(f"Images: {images}")
    print(f"\nLabel response:\n{label_response}")
    
    # 进行级联推理
    print("\n" + "=" * 80)
    print("Cascade Inference:")
    print("=" * 80)
    result = cascade.cascade_infer(user_message, images)
    
    # 打印推理结果
    print("\n" + "=" * 80)
    print("Inference Result:")
    print("=" * 80)
    print(f"Fine-tuned model response:\n{result['finetuned_response']}")
    print(f"\nRaw confidence: {result['raw_confidence']:.2f}")
    print(f"Calibrated confidence: {result['calibrated_confidence']:.2f}")
    print(f"Confidence threshold: {CONFIDENCE_THRESHOLD:.2f}")
    print(f"Used API: {result['use_api']}")
    if result['use_api']:
        print(f"\nAPI response:\n{result['api_response']}")
    print(f"\nFinal response:\n{result['final_response']}")
    print("=" * 80)


if __name__ == "__main__":
    main()

