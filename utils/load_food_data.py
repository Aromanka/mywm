import os
import json
from typing import Dict, List, Optional, Union, Callable


class CollatedFoodDataLoader:
    """加载由 collate_img_datas.py 处理后的 collated 饮食数据"""
    
    def __init__(self, jsonl_path: str):
        """
        Args:
            jsonl_path: collated 数据文件路径（由 collate_img_datas.py 生成）
        """
        self.jsonl_path = jsonl_path
        self.data: List[Dict] = []
        self._load_data()
    
    def _load_data(self):
        if not os.path.exists(self.jsonl_path):
            raise FileNotFoundError(f"数据文件不存在: {self.jsonl_path}")
        
        self.data = []
        with open(self.jsonl_path, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    item = json.loads(line.strip())
                    if item:
                        self.data.append(item)
                except json.JSONDecodeError:
                    continue
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, index: int) -> Dict:
        return self.data[index]
    
    def __iter__(self):
        return iter(self.data)
    
    def get_image_paths(self, index: Optional[int] = None) -> Union[List[str], List[List[str]]]:
        """获取图片路径列表"""
        if index is not None:
            return self.data[index].get('img_paths', [])
        return [item.get('img_paths', []) for item in self.data]
    
    def get_image_paths_count(self, index: Optional[int] = None) -> Union[int, List[int]]:
        """获取图片数量"""
        if index is not None:
            return self.data[index].get('img_paths_count', 0)
        return [item.get('img_paths_count', 0) for item in self.data]
    
    def get_items_with_images(self, min_images: int = 1) -> List[Dict]:
        """获取有图片的记录"""
        return [item for item in self.data if item.get('img_paths_count', 0) >= min_images]
    
    def get_items_without_images(self) -> List[Dict]:
        """获取没有图片的记录"""
        return [item for item in self.data if item.get('img_paths_count', 0) == 0]
    
    def get_text_descriptions(self, index: Optional[int] = None) -> Union[Optional[Union[str, List[str]]], List[Optional[Union[str, List[str]]]]]:
        """获取文本描述（4y格式特有）"""
        if index is not None:
            item = self.data[index]
            return item.get('text_descriptions') or item.get('text_description')
        return [item.get('text_descriptions') or item.get('text_description') for item in self.data]
    
    def get_items_with_text_descriptions(self) -> List[Dict]:
        """获取有文本描述的记录"""
        result = []
        for item in self.data:
            text_descriptions = item.get('text_descriptions')
            text_description = item.get('text_description')
            
            has_text = False
            if text_descriptions is not None:
                if isinstance(text_descriptions, str):
                    has_text = text_descriptions.strip() != ""
                elif isinstance(text_descriptions, list):
                    has_text = len(text_descriptions) > 0
                else:
                    has_text = bool(text_descriptions)
            
            if not has_text and text_description:
                has_text = text_description.strip() != ""
            
            if has_text:
                result.append(item)
        return result
    
    def get_items_without_text_descriptions(self) -> List[Dict]:
        """获取没有文本描述的记录"""
        result = []
        for item in self.data:
            text_descriptions = item.get('text_descriptions')
            text_description = item.get('text_description')
            
            has_text = False
            if text_descriptions is not None:
                if isinstance(text_descriptions, str):
                    has_text = text_descriptions.strip() != ""
                elif isinstance(text_descriptions, list):
                    has_text = len(text_descriptions) > 0
                else:
                    has_text = bool(text_descriptions)
            
            if not has_text and text_description:
                has_text = text_description.strip() != ""
            
            if not has_text:
                result.append(item)
        return result
    
    def get_food_name(self, index: Optional[int] = None) -> Union[str, List[str]]:
        """获取食物名称"""
        if index is not None:
            return self.data[index].get('food_name', '')
        return [item.get('food_name', '') for item in self.data]
    
    def get_ingredients(self, index: Optional[int] = None) -> Union[str, List[str]]:
        """获取食材信息"""
        if index is not None:
            return self.data[index].get('ingredients', '')
        return [item.get('ingredients', '') for item in self.data]
    
    def get_recipe(self, index: Optional[int] = None) -> Union[str, List[str]]:
        """获取食谱信息"""
        if index is not None:
            return self.data[index].get('recipe', '')
        return [item.get('recipe', '') for item in self.data]
    
    def get_nutrition(self, index: Optional[int] = None) -> Union[List, List[List]]:
        """获取营养成分列表"""
        if index is not None:
            return self.data[index].get('nutrition', [])
        return [item.get('nutrition', []) for item in self.data]
    
    def get_total_nutrition(self, index: Optional[int] = None) -> Union[Dict, List[Dict]]:
        """获取总营养成分"""
        if index is not None:
            return self.data[index].get('total_nutrition', {})
        return [item.get('total_nutrition', {}) for item in self.data]
    
    def get_food_info(self, index: int) -> Dict:
        """获取完整的食物信息"""
        item = self.data[index]
        return {
            'food_name': item.get('food_name', ''),
            'ingredients': item.get('ingredients', ''),
            'recipe': item.get('recipe', ''),
            'nutrition': item.get('nutrition', []),
            'total_nutrition': item.get('total_nutrition', {}),
        }
    
    def get_metadata(self, index: int) -> Dict:
        """获取元数据信息"""
        item = self.data[index]
        data_format = item.get('data_format', 'unknown')
        
        metadata = {
            'data_format': data_format,
            'index': index,
        }
        
        if data_format == 'standard':
            metadata['subject_id'] = item.get('subject_id', '')
            metadata['date'] = item.get('date', '')
            metadata['meal_type'] = item.get('meal_type', '')
        elif data_format == '4y':
            metadata['record_id'] = item.get('record_id', '')
            if 'text_description' in item:
                metadata['text_description'] = item.get('text_description')
        
        return metadata
    
    def get_all_metadata(self) -> List[Dict]:
        """获取所有记录的元数据"""
        return [self.get_metadata(i) for i in range(len(self.data))]
    
    def filter(self, condition: Callable[[Dict], bool]) -> List[Dict]:
        """根据条件过滤记录"""
        return [item for item in self.data if condition(item)]
    
    def filter_by_subject_id(self, subject_id: str) -> List[Dict]:
        """根据 subject_id 过滤记录（仅适用于标准格式）"""
        return [
            item for item in self.data
            if item.get('data_format') == 'standard' and item.get('subject_id') == subject_id
        ]
    
    def filter_by_date(self, date: str) -> List[Dict]:
        """根据日期过滤记录（仅适用于标准格式）"""
        return [
            item for item in self.data
            if item.get('data_format') == 'standard' and item.get('date') == date
        ]
    
    def filter_by_meal_type(self, meal_type: str) -> List[Dict]:
        """根据餐次类型过滤记录（仅适用于标准格式）"""
        return [
            item for item in self.data
            if item.get('data_format') == 'standard' and item.get('meal_type') == meal_type
        ]
    
    def filter_by_food_name(self, food_name: str, exact_match: bool = False) -> List[Dict]:
        """根据食物名称过滤记录"""
        if exact_match:
            return [item for item in self.data if item.get('food_name', '') == food_name]
        return [item for item in self.data if food_name.lower() in item.get('food_name', '').lower()]
    
    def filter_by_data_format(self, data_format: str) -> List[Dict]:
        """根据数据格式过滤记录"""
        return [item for item in self.data if item.get('data_format') == data_format]
    
    def get_statistics(self) -> Dict:
        """获取数据统计信息"""
        total = len(self.data)
        standard_count = sum(1 for item in self.data if item.get('data_format') == 'standard')
        fy_count = sum(1 for item in self.data if item.get('data_format') == '4y')
        
        items_with_images = len(self.get_items_with_images())
        items_without_images = len(self.get_items_without_images())
        items_with_text = len(self.get_items_with_text_descriptions())
        items_without_text = len(self.get_items_without_text_descriptions())
        
        total_images = sum(item.get('img_paths_count', 0) for item in self.data)
        avg_images = total_images / total if total > 0 else 0
        
        return {
            'total_records': total,
            'standard_format_count': standard_count,
            '4y_format_count': fy_count,
            'items_with_images': items_with_images,
            'items_without_images': items_without_images,
            'items_with_text_descriptions': items_with_text,
            'items_without_text_descriptions': items_without_text,
            'total_images': total_images,
            'average_images_per_item': round(avg_images, 2),
        }


def load_collated_food_data(jsonl_path: str) -> CollatedFoodDataLoader:
    """加载 collated 饮食数据"""
    return CollatedFoodDataLoader(jsonl_path)


def load_image_paths(jsonl_path: str, index: Optional[int] = None) -> Union[List[str], List[List[str]]]:
    """加载图片路径列表"""
    loader = CollatedFoodDataLoader(jsonl_path)
    return loader.get_image_paths(index)


def load_text_descriptions(jsonl_path: str, index: Optional[int] = None) -> Union[Optional[Union[str, List[str]]], List[Optional[Union[str, List[str]]]]]:
    """加载文本描述"""
    loader = CollatedFoodDataLoader(jsonl_path)
    return loader.get_text_descriptions(index)


def load_food_info(jsonl_path: str, index: Optional[int] = None) -> Union[Dict, List[Dict]]:
    """加载食物信息"""
    loader = CollatedFoodDataLoader(jsonl_path)
    if index is not None:
        return loader.get_food_info(index)
    return [loader.get_food_info(i) for i in range(len(loader))]


"""
if __name__ == "__main__":
    jsonl_path = "./collated_data/all_food_items.jsonl"
    
    loader = load_collated_food_data(jsonl_path)
    print(f"成功加载 {len(loader)} 条记录\n")
    
    if len(loader) > 0:
        sample = loader[0]
        print("=" * 60)
        print("Sample 数据（第一条记录）")
        print("=" * 60)
        
        print(f"\n食物名称: {sample.get('food_name', '')}")
        print(f"图片数量: {sample.get('img_paths_count', 0)}")
        if sample.get('img_paths'):
            print(f"图片: {sample.get('img_paths')}")
        
        text_desc = sample.get('text_descriptions') or sample.get('text_description')
        if text_desc:
            desc_str = text_desc if isinstance(text_desc, str) else str(text_desc)
            print(f"文本描述: {desc_str[:100]}..." if len(desc_str) > 100 else f"文本描述: {desc_str}")
        
        print(f"\n食材: {sample.get('ingredients', '')[:100]}..." if len(sample.get('ingredients', '')) > 100 else f"食材: {sample.get('ingredients', '')}")
        print(f"食谱: {sample.get('recipe', '')[:100]}..." if len(sample.get('recipe', '')) > 100 else f"食谱: {sample.get('recipe', '')}")
        # print(f"营养成分: {sample.get('nutrition', [])[:100]}..." if len(sample.get('nutrition', [])) > 100 else f"营养成分: {sample.get('nutrition', [])}")
        print(f"总营养成分: {sample.get('total_nutrition', {})[:100]}..." if len(sample.get('total_nutrition', {})) > 100 else f"总营养成分: {sample.get('total_nutrition', {})}")
        print("=" * 60)
"""
