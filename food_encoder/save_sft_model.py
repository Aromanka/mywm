import os
import sys
import torch
from transformers import AutoProcessor, AutoTokenizer
from swift.llm import get_model_tokenizer
from swift.tuners import Swift
from config import BASE_MODEL_PATH, CHECKPOINT_PATH


def save_sft_model(
    base_model_path: str,
    checkpoint_path: str,
    output_path: str,
    save_dtype: str = "float16"
):
    """
    将 Swift 微调的 checkpoint 保存为独立的 transformers 模型
    
    Args:
        base_model_path: 基础模型路径
        checkpoint_path: Swift checkpoint 路径
        output_path: 输出模型保存路径
        save_dtype: 保存的数据类型，可选 "float16", "float32", "bfloat16"
    """
    print("=" * 80)
    print("Saving Swift fine-tuned model to transformers format")
    print("=" * 80)
    
    # 检查路径
    if not os.path.exists(base_model_path):
        raise FileNotFoundError(f"Base model path not found: {base_model_path}")
    
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint path not found: {checkpoint_path}")
    
    # 创建输出目录
    os.makedirs(output_path, exist_ok=True)
    print(f"Output path: {output_path}")
    
    # 1. 加载基础模型和 tokenizer
    print("\n[Step 1] Loading base model and tokenizer...")
    model, tokenizer = get_model_tokenizer(
        base_model_path,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto"
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    print("Base model loaded successfully!")
    
    # 2. 加载 Swift checkpoint
    print(f"\n[Step 2] Loading Swift checkpoint from {checkpoint_path}...")
    model = Swift.from_pretrained(model, checkpoint_path)
    model.eval()
    print("Swift checkpoint loaded successfully!")
    
    # 合并 Swift 权重到基础模型（如果支持）
    print("Merging Swift weights into base model...")
    if hasattr(model, 'merge_and_unload'):
        # 使用 merge_and_unload 方法合并权重
        model = model.merge_and_unload()
        print("Swift weights merged and unloaded successfully!")
    elif hasattr(model, 'merge'):
        # 使用 merge 方法合并权重
        model.merge()
        print("Swift weights merged successfully!")
    else:
        # Swift 可能已经自动合并，或者需要手动处理
        print("Note: Swift weights may already be merged or require manual handling.")
        # 尝试获取基础模型
        if hasattr(model, 'base_model'):
            model = model.base_model
            print("Extracted base model from Swift wrapper.")
    
    # 3. 加载 processor
    print("\n[Step 3] Loading processor...")
    processor = AutoProcessor.from_pretrained(base_model_path)
    print("Processor loaded successfully!")
    
    # 4. 转换数据类型（如果需要）
    if save_dtype == "float16":
        dtype = torch.float16
    elif save_dtype == "float32":
        dtype = torch.float32
    elif save_dtype == "bfloat16":
        dtype = torch.bfloat16
    else:
        raise ValueError(f"Unsupported save_dtype: {save_dtype}")
    
    # 如果模型当前数据类型与目标类型不同，进行转换
    current_dtype = next(model.parameters()).dtype
    if current_dtype != dtype:
        print(f"\n[Step 4] Converting model dtype from {current_dtype} to {dtype}...")
        model = model.to(dtype)
        print("Model dtype converted successfully!")
    else:
        print(f"\n[Step 4] Model dtype is already {dtype}, skipping conversion.")
    
    # 5. 保存模型
    print(f"\n[Step 5] Saving model to {output_path}...")
    # 此时 model 应该是已经合并权重的基础模型
    # 如果仍然是 Swift 包装，尝试获取基础模型
    if isinstance(model, Swift):
        if hasattr(model, 'base_model'):
            base_model = model.base_model
            print("Extracting base model from Swift wrapper...")
        else:
            base_model = model
    else:
        base_model = model
    
    # 保存模型
    # 确保模型在 CPU 上保存（避免设备相关的问题）
    original_device = next(base_model.parameters()).device
    if original_device.type != 'cpu':
        print(f"Moving model from {original_device} to CPU for saving...")
        base_model = base_model.cpu()
    
    base_model.save_pretrained(
        output_path,
        safe_serialization=True,  # 使用 safetensors 格式
        max_shard_size="5GB"  # 如果模型很大，分片保存
    )
    print("Model saved successfully!")
    
    # 6. 保存 tokenizer
    print(f"\n[Step 6] Saving tokenizer to {output_path}...")
    tokenizer.save_pretrained(output_path)
    print("Tokenizer saved successfully!")
    
    # 7. 保存 processor
    print(f"\n[Step 7] Saving processor to {output_path}...")
    processor.save_pretrained(output_path)
    print("Processor saved successfully!")
    
    print("\n" + "=" * 80)
    print("Model saved successfully!")
    print("=" * 80)
    print(f"Saved model path: {output_path}")
    print("\nYou can now load the model using:")
    print(f"  from transformers import AutoProcessor, AutoModelForVision2Seq")
    print(f"  processor = AutoProcessor.from_pretrained('{output_path}')")
    print(f"  model = AutoModelForVision2Seq.from_pretrained('{output_path}')")
    print("=" * 80)


def main():
    """
    主函数
    """
    # 从 config.py 读取路径，或使用默认值
    base_model_path = BASE_MODEL_PATH
    checkpoint_path = CHECKPOINT_PATH
    
    # 输出路径（可以自定义）
    # 默认保存到 checkpoint 目录的父目录，命名为 merged_model
    checkpoint_dir = os.path.dirname(checkpoint_path)
    output_path = os.path.join(checkpoint_dir, "merged_model")
    
    # 也可以通过命令行参数指定
    if len(sys.argv) > 1:
        output_path = sys.argv[1]
    
    print(f"Base model path: {base_model_path}")
    print(f"Checkpoint path: {checkpoint_path}")
    print(f"Output path: {output_path}")
    
    # 保存模型
    save_dtype = "float16" if torch.cuda.is_available() else "float32"
    save_sft_model(
        base_model_path=base_model_path,
        checkpoint_path=checkpoint_path,
        output_path=output_path,
        save_dtype=save_dtype
    )


if __name__ == "__main__":
    main()

