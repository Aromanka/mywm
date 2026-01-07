import re
import os
import numpy as np
from typing import Dict, List, Tuple, Optional


# =================utils=================

def parse_output(output):
    """
    解析模型输出，提取各个字段
    sample:
    #Food name#
    家常便饭
    #Ingredients#
    #Ingredients#; - 米饭; - 青豆角炒木耳; - 西红柿炒鸡蛋; - 鱼头汤（含鱼头）; - 煮豆腐（或类似豆制品）
    #Nutrition#
    **mass**: 578.0g; **calories**: 820.0kcal; **fat**: 26.5g; **carbs**: 95.0g; **protein**: 42.0g<|im_end|>
    """
    result = {}
    
    # 查找所有 #...# 格式的小标题及其位置
    pattern = r'#([^#]+)#'
    matches = list(re.finditer(pattern, output))
    
    if not matches:
        return result
    
    # 处理每个小标题
    for i, match in enumerate(matches):
        title = match.group(1).strip()  # 提取小标题（去掉#号）
        start_pos = match.end()  # 当前标题结束位置
        
        # 确定内容结束位置：下一个标题的开始位置或文本结尾
        if i + 1 < len(matches):
            end_pos = matches[i + 1].start()
        else:
            end_pos = len(output)
        
        # 提取内容
        content = output[start_pos:end_pos].strip()
        
        # 如果内容为空，舍弃
        if not content:
            continue
        
        # 对于 Nutrition，进一步解析
        if title == "Nutrition":
            nutrition_dict = {}
            # 查找 mass, calories, fat, carbs, protein 对应的值
            nutrition_patterns = {
                'mass': r'\*\*mass\*\*:\s*([^;]+)',
                'calories': r'\*\*calories\*\*:\s*([^;]+)',
                'fat': r'\*\*fat\*\*:\s*([^;]+)',
                'carbs': r'\*\*carbs\*\*:\s*([^;]+)',
                'protein': r'\*\*protein\*\*:\s*([^;]+)'
            }
            
            for key, pattern in nutrition_patterns.items():
                match_obj = re.search(pattern, content, re.IGNORECASE)
                if match_obj:
                    value = match_obj.group(1).strip()
                    # 移除可能的 <|im_end|> 标记
                    value = value.replace('<|im_end|>', '').strip()
                    if value:
                        nutrition_dict[key] = value
            
            # 如果解析到了营养信息，存储解析后的字典；否则存储原始内容
            if nutrition_dict:
                result[title] = nutrition_dict
            else:
                result[title] = content
        else:
            # 对于其他字段，直接存储内容（移除可能的 <|im_end|> 标记）
            cleaned_content = content.replace('<|im_end|>', '').strip()
            if cleaned_content:
                result[title] = cleaned_content
    
    return result


def extract_nutrition_value(value_str: str) -> float:
    """
    从字符串中提取数值（如 "578.0g" -> 578.0）
    """
    if not value_str:
        return 0.0
    
    # 移除单位（g, kcal等）和空格
    value_str = value_str.strip()
    # 提取数字部分
    match = re.search(r'([\d.]+)', value_str)
    if match:
        try:
            return float(match.group(1))
        except ValueError:
            return 0.0
    return 0.0


def build_content_list(user_message, images: List[str]) -> List:
    """
    根据user_message和images构建content_list
    参考test_finetune_checkpoint.py的处理方式
    """
    content_list = []
    
    if isinstance(user_message, str):
        # 处理字符串格式（可能包含<image>标签）
        image_idx = 0
        remaining_text = user_message
        
        # 处理<image>标签
        if "<image>" in remaining_text:
            while "<image>" in remaining_text:
                idx = remaining_text.find("<image>")
                # 添加<image>标签前的文本
                if idx > 0:
                    text_part = remaining_text[:idx].strip()
                    if text_part:
                        content_list.append({"type": "text", "text": text_part})
                # 添加图片
                if image_idx < len(images):
                    img_path = images[image_idx]
                    if os.path.exists(img_path):
                        content_list.append({"type": "image", "image": img_path})
                    image_idx += 1
                # 移除已处理的部分
                remaining_text = remaining_text[idx + 7:]  # 7 is len("<image>")
            
            # 添加剩余的文本
            if remaining_text.strip():
                content_list.append({"type": "text", "text": remaining_text.strip()})
        else:
            # 没有<image>标签，先添加所有图片，再添加文本
            for img_path in images:
                if os.path.exists(img_path):
                    content_list.append({"type": "image", "image": img_path})
            if user_message.strip():
                content_list.append({"type": "text", "text": user_message.strip()})
    elif isinstance(user_message, list):
        # 如果已经是列表格式，直接使用
        content_list = user_message
    else:
        # 默认处理：先添加图片，再添加文本
        for img_path in images:
            if os.path.exists(img_path):
                content_list.append({"type": "image", "image": img_path})
        if user_message:
            content_list.append({"type": "text", "text": str(user_message)})
    
    return content_list

