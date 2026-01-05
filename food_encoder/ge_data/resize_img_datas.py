import json
import os
import argparse
from pathlib import Path
from PIL import Image
from tqdm import tqdm
import hashlib


def get_image_hash(image_path):
    """生成图片路径的哈希值，用于创建唯一文件名"""
    return hashlib.md5(image_path.encode()).hexdigest()[:12]


def resize_image(image_path, output_path, max_size=(1024, 1024), keep_aspect_ratio=True):
    """
    调整图片大小并保存
    
    Args:
        image_path: 原始图片路径
        output_path: 输出图片路径
        max_size: 最大尺寸 (width, height)
        keep_aspect_ratio: 是否保持宽高比
    """
    try:
        with Image.open(image_path) as img:
            # 转换为 RGB（处理 RGBA 等格式）
            if img.mode != 'RGB':
                img = img.convert('RGB')
            
            if keep_aspect_ratio:
                # 保持宽高比，按比例缩放
                img.thumbnail(max_size, Image.Resampling.LANCZOS)
            else:
                # 固定尺寸，可能会拉伸
                img = img.resize(max_size, Image.Resampling.LANCZOS)
            
            # 保存图片
            img.save(output_path, quality=95, optimize=True)
            return True
    except Exception as e:
        print(f"Error processing image {image_path}: {e}")
        return False


def process_jsonl_dataset(
    input_jsonl_path,
    output_jsonl_path,
    output_image_dir,
    max_size=(1024, 1024),
    keep_aspect_ratio=True
):
    """
    处理 JSONL 数据集：提取图片、调整大小、创建新数据集
    
    适配 collate_img_datas.py 的输出格式：
    - 优先读取和更新 'img_paths' 字段（列表）
    - 自动更新 'img_paths_count' 字段
    - 向后兼容：如果不存在 'img_paths'，则处理 'images' 字段
    
    Args:
        input_jsonl_path: 输入 JSONL 文件路径（collate_img_datas.py 的输出格式）
        output_jsonl_path: 输出 JSONL 文件路径
        output_image_dir: 输出图片目录
        max_size: 最大图片尺寸 (width, height)
        keep_aspect_ratio: 是否保持宽高比
    """
    # 创建输出目录
    os.makedirs(output_image_dir, exist_ok=True)
    os.makedirs(os.path.dirname(output_jsonl_path) if os.path.dirname(output_jsonl_path) else '.', exist_ok=True)
    
    # 读取输入 JSONL 文件
    print(f"Reading dataset from: {input_jsonl_path}")
    samples = []
    all_image_paths = []
    
    with open(input_jsonl_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                sample = json.loads(line)
                samples.append(sample)
                # 收集所有图片路径（适配 collate_img_datas.py 的输出格式）
                # 优先使用 img_paths 字段，如果没有则尝试 images 字段（向后兼容）
                if 'img_paths' in sample and isinstance(sample['img_paths'], list):
                    all_image_paths.extend(sample['img_paths'])
                elif 'images' in sample and isinstance(sample['images'], list):
                    all_image_paths.extend(sample['images'])
    
    print(f"Total samples: {len(samples)}")
    print(f"Total unique images: {len(set(all_image_paths))}")
    
    # 创建图片路径映射（旧路径 -> 新路径）
    image_path_mapping = {}
    processed_images = set()  # 用于去重，避免重复处理相同图片
    processed_count = 0  # 已处理的图片数量（用于计算子目录）
    max_images_per_subdir = 500  # 每个子目录最多存储的图片数量
    
    # 统计信息
    failed_paths = set()  # 失败的图片路径集合
    success_count = 0  # 成功处理的图片数量
    failed_count = 0  # 失败的图片数量
    
    # 处理所有图片
    print(f"\nProcessing images and saving to: {output_image_dir}")
    print(f"Each subdirectory will contain at most {max_images_per_subdir} images")
    
    for image_path in tqdm(set(all_image_paths), desc="Resizing images"):
        if image_path in processed_images:
            continue
        
        # 检查路径是否包含 "__MACOSX/"，如果包含则视为失败
        if "__MACOSX/" in image_path or "__MACOSX\\" in image_path:
            failed_paths.add(image_path)
            failed_count += 1
            processed_images.add(image_path)  # 标记为已处理，避免重复检查
            print(f"Warning: Skipping __MACOSX path: {image_path}")
            continue
        
        # 检查原始图片是否存在
        if not os.path.exists(image_path):
            failed_paths.add(image_path)
            failed_count += 1
            processed_images.add(image_path)  # 标记为已处理，避免重复检查
            print(f"Warning: Image not found: {image_path}")
            continue
        
        # 计算应该保存到哪个子目录（0, 1, 2, ...）
        subdir_index = processed_count // max_images_per_subdir
        subdir_name = str(subdir_index)
        subdir_path = os.path.join(output_image_dir, subdir_name)
        
        # 创建子目录（如果不存在）
        os.makedirs(subdir_path, exist_ok=True)
        
        # 生成新的文件名
        file_ext = os.path.splitext(image_path)[1] or '.jpg'  # 如果没有扩展名，默认使用 .jpg
        image_hash = get_image_hash(image_path)
        new_filename = f"{image_hash}{file_ext}"
        new_image_path = os.path.join(subdir_path, new_filename)
        
        # 调整图片大小并保存
        if resize_image(image_path, new_image_path, max_size, keep_aspect_ratio):
            image_path_mapping[image_path] = new_image_path
            processed_images.add(image_path)
            processed_count += 1
            success_count += 1
        else:
            failed_paths.add(image_path)
            failed_count += 1
            processed_images.add(image_path)  # 标记为已处理，避免重复尝试
            print(f"Failed to process image: {image_path}")
    
    # 打印处理统计信息
    print(f"\n{'='*80}")
    print(f"Image Processing Summary:")
    print(f"{'='*80}")
    print(f"Successfully processed: {success_count} images")
    print(f"Failed to process: {failed_count} images")
    print(f"Total unique images: {len(set(all_image_paths))}")
    print(f"{'='*80}")
    
    # 统计子目录数量
    num_subdirs = (processed_count + max_images_per_subdir - 1) // max_images_per_subdir if processed_count > 0 else 0
    print(f"Number of subdirectories created: {num_subdirs}")
    
    # 创建新的数据集，更新图片路径
    print(f"\nCreating new dataset: {output_jsonl_path}")
    new_samples = []
    samples_with_failed_paths = 0  # 包含失败路径的样本数量
    
    for sample in tqdm(samples, desc="Updating dataset"):
        new_sample = sample.copy()
        has_failed_paths = False
        
        # 适配 collate_img_datas.py 的输出格式：优先处理 img_paths 字段
        if 'img_paths' in new_sample and isinstance(new_sample['img_paths'], list):
            new_img_paths = []
            for old_path in new_sample['img_paths']:
                # 只保留成功处理的路径（在 image_path_mapping 中）
                if old_path in image_path_mapping:
                    new_img_paths.append(image_path_mapping[old_path])
                elif old_path in failed_paths:
                    # 失败的路径不计入输出结果
                    has_failed_paths = True
            new_sample['img_paths'] = new_img_paths
            # 更新 img_paths_count
            new_sample['img_paths_count'] = len(new_img_paths)
        elif 'images' in new_sample and isinstance(new_sample['images'], list):
            # 向后兼容：处理 images 字段
            new_images = []
            for old_path in new_sample['images']:
                # 只保留成功处理的路径（在 image_path_mapping 中）
                if old_path in image_path_mapping:
                    new_images.append(image_path_mapping[old_path])
                elif old_path in failed_paths:
                    # 失败的路径不计入输出结果
                    has_failed_paths = True
            new_sample['images'] = new_images
        
        if has_failed_paths:
            samples_with_failed_paths += 1
        
        new_samples.append(new_sample)
    
    # 保存新的 JSONL 文件
    with open(output_jsonl_path, 'w', encoding='utf-8') as f:
        for sample in new_samples:
            f.write(json.dumps(sample, ensure_ascii=False) + '\n')
    
    print(f"\nNew dataset saved to: {output_jsonl_path}")
    print(f"Total samples in new dataset: {len(new_samples)}")
    
    # 统计信息
    total_images = sum(len(s.get('img_paths', s.get('images', []))) for s in new_samples)
    print(f"Total images in new dataset: {total_images}")
    
    # 打印最终统计信息
    print(f"\n{'='*80}")
    print(f"Final Statistics:")
    print(f"{'='*80}")
    print(f"Successfully processed images: {success_count}")
    print(f"Failed images (not included in output): {failed_count}")
    print(f"Samples with failed paths: {samples_with_failed_paths}")
    print(f"Total images in output dataset: {total_images}")
    print(f"{'='*80}")
    
    return image_path_mapping, new_samples


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='调整 JSONL 数据集中的图片大小并更新路径',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  python resize_img_datas.py \\
    --input-jsonl ./collated_data/all_food_items.jsonl \\
    --output-jsonl ./collated_data/all_food_items_resized.jsonl \\
    --output-image-dir ./collated_data/resized_images \\
    --max-size 512 512 \\
    --keep-aspect-ratio
        """
    )
    
    parser.add_argument(
        '--input-jsonl',
        type=str,
        required=True,
        help='输入 JSONL 文件路径（collate_img_datas.py 的输出格式）'
    )
    
    parser.add_argument(
        '--output-jsonl',
        type=str,
        required=True,
        help='输出 JSONL 文件路径'
    )
    
    parser.add_argument(
        '--output-image-dir',
        type=str,
        required=True,
        help='输出图片目录路径'
    )
    
    parser.add_argument(
        '--max-size',
        type=int,
        nargs=2,
        default=[512, 512],
        metavar=('WIDTH', 'HEIGHT'),
        help='图片最大尺寸（宽度 高度），默认: 512 512'
    )
    
    parser.add_argument(
        '--keep-aspect-ratio',
        action='store_true',
        default=True,
        help='保持宽高比（默认: True）'
    )
    
    parser.add_argument(
        '--no-keep-aspect-ratio',
        dest='keep_aspect_ratio',
        action='store_false',
        help='不保持宽高比，使用固定尺寸（可能会拉伸图片）'
    )
    
    args = parser.parse_args()
    
    # 转换 max_size 为元组
    max_size = tuple(args.max_size)
    
    # 处理数据集
    image_path_mapping, new_samples = process_jsonl_dataset(
        input_jsonl_path=args.input_jsonl,
        output_jsonl_path=args.output_jsonl,
        output_image_dir=args.output_image_dir,
        max_size=max_size,
        keep_aspect_ratio=args.keep_aspect_ratio
    )
    
    print("\n" + "="*80)
    print("Processing completed!")
    print("="*80)
    print(f"Input dataset: {args.input_jsonl}")
    print(f"Output dataset: {args.output_jsonl}")
    print(f"Resized images directory: {args.output_image_dir}")
    print(f"Image size limit: {max_size}")
    print(f"Keep aspect ratio: {args.keep_aspect_ratio}")
    print("="*80)


