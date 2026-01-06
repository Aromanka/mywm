import os

# =================路径配置=================
# 基础模型路径
BASE_MODEL_PATH = r"/home/bml/storage/mnt/v-044d0fb740b04ad3/org/X_Life/food_agent/script_2/model/Qwen/Qwen3-VL-8B-Instruct"
# 微调模型checkpoint路径
CHECKPOINT_PATH = r"/home/bml/storage/mnt/v-044d0fb740b04ad3/org/X_Life/food_agent/script_2/model/Finetuned/v32-20251202-201240/checkpoint-4760"
# saved sft path
SAVED_SFT_PATH = r"/home/bml/storage/mnt/v-044d0fb740b04ad3/org/X_Life/world_model/encoders/action_encoder/models/sft_model"
# data path
COLLATE_DATA_PATH = r"./collated_data/all_food_items_resized.jsonl"

# =================实验参数=================
# 营养成分字段
NUTRITION_FIELDS = ['mass', 'calories', 'fat', 'carbs', 'protein']

# 图表参数
FIGURE_DPI = 600  # 图表分辨率
FIGURE_FORMAT = 'png'  # 图表格式

# 随机种子
RANDOM_SEED = 42

# 测试样本数量（如果为None，则使用全部测试集）
TEST_SAMPLE_SIZE = 2  # 可以设置为整数，例如100，用于快速测试

# =================营养分析字段映射=================
# 营养字段的中文名称（用于输出）
NUTRITION_FIELD_NAMES = {
    'mass': '质量(g)',
    'calories': '卡路里(kcal)',
    'fat': '脂肪(g)',
    'carbs': '碳水化合物(g)',
    'protein': '蛋白质(g)'
}


# =================raw dataset paths================

xlife_file_path = {
    "input_jsonl": r"data/jsonl_data/xlifedata_所有餐食_v19.jsonl",
    "target_imgs_folder": r"/home/bml/storage/mnt/v-044d0fb740b04ad3/org/X_Life/food_agent/data/private_data/xlife_food/food_image",
    "output_jsonl": r"./collated_data/xlife_food_items.jsonl",
    "search_images": True
}

nc_file_path = {
    "input_jsonl": r"data/jsonl_data/泥城数据_v3.jsonl",
    "target_imgs_folder": r"/home/bml/storage/mnt/v-044d0fb740b04ad3/org/X_Life/food_agent/data/private_data/data_nc",
    "output_jsonl": r"./collated_data/nc_food_items.jsonl",
    "search_images": False
}

nt_file_path = {
    "input_jsonl": r"data/jsonl_data/南体data_v4_updated.jsonl",
    "target_imgs_folder": r"/home/bml/storage/mnt/v-044d0fb740b04ad3/org/X_Life/food_agent/data/private_data/data_nt",
    "output_jsonl": r"./collated_data/nt_food_items.jsonl",
    "search_images": False
}

mgq_file_path = {
    "input_jsonl": r"data/jsonl_data/迈皋桥data_metadata_v8_2.jsonl",
    "target_imgs_folder": r"/home/bml/storage/mnt/v-044d0fb740b04ad3/org/X_Life/food_agent/data/private_data/data_mgq",
    "output_jsonl": r"./collated_data/mgq_food_items.jsonl",
    "search_images": True
}

lg_file_path = {
    "input_jsonl": r"data/jsonl_data/临港data_v4_updated.jsonl",
    "target_imgs_folder": r"/home/bml/storage/mnt/v-044d0fb740b04ad3/org/X_Life/food_agent/data/private_data/data_lg",
    "output_jsonl": r"./collated_data/lg_food_items.jsonl",
    "search_images": False
}

foury_file_path = {
    "input_jsonl": r"data/jsonl_data/四院food_v2.jsonl",
    "target_imgs_folder": r"/home/bml/storage/mnt/v-044d0fb740b04ad3/org/X_Life/food_agent/data/private_data/data_fy",
    "output_jsonl": r"./collated_data/4y_food_items.jsonl",
    "search_images": False
}

# =================VAE训练配置=================
# VAE_HIDDEN_STATES_PATH = "/home/bml/storage/mnt/v-044d0fb740b04ad3/org/X_Life/world_model/encoders/action_encoder/data_gen/hidden_states.pt"
VAE_CHECKPOINT_PATH = r"/home/bml/storage/mnt/v-044d0fb740b04ad3/org/X_Life/world_model/encoders/action_encoder/logs/VanillaVAE/version_18/checkpoints/last.ckpt"
VAE_CONFIG_PATH = r"/home/bml/storage/mnt/v-044d0fb740b04ad3/org/X_Life/world_model/encoders/action_encoder/vae/configs/vae.yaml"
