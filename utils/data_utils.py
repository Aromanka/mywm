import torch


def fix_numerical(data_list, target_dim=None):
    # Handle None or empty input
    if data_list is None:
        data_list = []
    
    # Determine result size
    if target_dim:
        result = [0.0] * target_dim
        # Only process up to target_dim items to avoid index out of range
        max_items = min(len(data_list), target_dim)
    else:
        result = [0.0] * len(data_list) if data_list else []
        max_items = len(data_list)
    
    # Process items up to max_items
    for i in range(max_items):
        item = data_list[i]
        if isinstance(item, (int, float)):
            result[i] = float(item)
        elif isinstance(item, str):
            if "阳性" in item:
                result[i] = 1.0
            elif "阴性" in item:
                result[i] = -1.0
            else:
                numeric_str = ''.join(c for c in item if c.isdigit() or c == '.')
                if numeric_str:
                    try:
                        result[i] = float(numeric_str)
                    except ValueError:
                        result[i] = 0.0
                else:
                    result[i] = 0.0
        else:
            try:
                result[i] = float(item)
            except (ValueError, TypeError):
                result[i] = 0.0

    return result


def xlife_metadata_extract(metadata_dict: dict) -> list:
    """ return extracted metadata dict data in list """
    # todo: 增加依据时间的体成分检查
    physical = metadata_dict.get('physical', None)
    blood = metadata_dict.get('blood', None)
    # body = metadata_dict.get('body', None)

    res = []
    res.extend(fix_numerical(physical, 6))
    res.extend(fix_numerical(blood, 77))
    # print(f"metadata obs list: {res}")
    return res

