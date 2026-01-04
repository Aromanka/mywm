import os
from typing import List, Dict, Optional

# utils
target_fields_affine = {
    'food_name': "#Food name#",
    'ingredients': "#Ingredients#",
    'nutrition': "#Nutrition#",
}
target_nutrition_affine = {
    'total_mass': 'mass (in grams)',
    'calories': 'calories (in kcal)',
    'fat': 'fat (in grams)',
    'carbs': 'carbs (in grams)',
    'protein': 'protein (in grams)',
    'RDS': 'RDS (in grams)',
    'SDS': 'SDS (in grams)',
    'RS': 'RS (in grams)',
    'fiber': 'fiber (in grams)',
    'amylose': 'amylose (in grams)',
    'amylopectin': 'amylopectin (in grams)',
}


# functions
def build_prompt(images_num):
    part_1 = "About the given images of a meal {images}, tell me:\n".format(images="<image>"*images_num)

    part_2 = (
        "1. What is the name of the meal?\n"
        "2. What is the ingredients?\n"
        "3. What is the nutrition information for the whole meal?\n\n"
    )
    part_2_subtitles = [v for v in target_fields_affine.values()]
    nutrition_list = ", ".join([v for v in target_nutrition_affine.values()])
    part_2 += f"For nutrition information, provide numerical estimates for the {nutrition_list} of the whole meal.\n"
    part_2 += (
        "\nYour output should use({subtitles})as subtitles"
        ", and strictly use the following format:\n\n"
    ).format(subtitles=", ".join(part_2_subtitles))

    part_3 = ""
    part_3 += (
        f"{target_fields_affine['food_name']}\n"
        "The food name you recognized\n"
    )
    part_3 += (
        f"{target_fields_affine['ingredients']}\n"
        "The ingredients you recognized\n"
    )
    part_3 += f"{target_fields_affine['nutrition']}\n"
    nut_query_list = []
    for nut_field, nut_unit in target_nutrition_affine.items():
        if 'gram' in nut_unit:
            unit = 'g'
        elif 'kcal' in nut_unit:
            unit = 'kcal'
        else:
            unit = ''
        nut_query_list.append(f"**{nut_field}**: 'some value'{unit}")
    part_3 += "; ".join(nut_query_list) + "\n"
    
    prompt = part_1 + part_2 + part_3
    return prompt


def build_fake_prompt():
    prompt = "Analyze"
    return prompt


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
