import os
import pandas as pd
import numpy as np
import argparse
from pathlib import Path


def check_csv_data(csv_path, date_column='date', verbose=True):
    """
    检查CSV数据集中的无效数据
    
    Args:
        csv_path: CSV文件路径
        date_column: 日期列名，默认为'date'
        verbose: 是否输出详细信息
    
    Returns:
        dict: 检查结果字典
    """
    results = {
        'file_path': csv_path,
        'file_exists': False,
        'file_readable': False,
        'total_rows': 0,
        'total_columns': 0,
        'column_names': [],
        'date_column_exists': False,
        'date_parse_errors': [],
        'nan_counts': {},
        'inf_counts': {},
        'duplicate_rows': 0,
        'empty_rows': 0,
        'data_types': {},
        'statistics': {},
        'errors': [],
        'warnings': []
    }
    
    # 1. 检查文件是否存在
    if not os.path.exists(csv_path):
        results['errors'].append(f"文件不存在: {csv_path}")
        return results
    
    results['file_exists'] = True
    
    # 2. 尝试读取CSV文件
    try:
        df = pd.read_csv(csv_path)
        results['file_readable'] = True
        results['total_rows'] = len(df)
        results['total_columns'] = len(df.columns)
        results['column_names'] = list(df.columns)
    except Exception as e:
        results['errors'].append(f"无法读取CSV文件: {str(e)}")
        return results
    
    if verbose:
        print(f"\n{'='*60}")
        print(f"检查文件: {csv_path}")
        print(f"{'='*60}")
        print(f"总行数: {results['total_rows']}")
        print(f"总列数: {results['total_columns']}")
        print(f"列名: {results['column_names']}")
    
    # 3. 检查日期列
    if date_column in df.columns:
        results['date_column_exists'] = True
        
        # 尝试解析日期
        date_parse_errors = []
        for idx, date_val in enumerate(df[date_column]):
            try:
                pd.to_datetime(date_val)
            except Exception as e:
                date_parse_errors.append({
                    'row': idx,
                    'value': date_val,
                    'error': str(e)
                })
        
        results['date_parse_errors'] = date_parse_errors
        
        if verbose:
            if date_parse_errors:
                print(f"\n❌ 日期解析错误: {len(date_parse_errors)} 个")
                for err in date_parse_errors[:5]:  # 只显示前5个
                    print(f"  行 {err['row']}: {err['value']} -> {err['error']}")
                if len(date_parse_errors) > 5:
                    print(f"  ... 还有 {len(date_parse_errors) - 5} 个错误")
            else:
                print(f"\n✓ 日期列 '{date_column}' 解析成功")
    else:
        results['warnings'].append(f"未找到日期列 '{date_column}'")
        if verbose:
            print(f"\n⚠️  警告: 未找到日期列 '{date_column}'")
    
    # 4. 检查NaN值
    nan_counts = df.isnull().sum()
    results['nan_counts'] = nan_counts.to_dict()
    
    if verbose:
        print(f"\n{'='*60}")
        print("NaN值统计:")
        print(f"{'='*60}")
        total_nans = nan_counts.sum()
        if total_nans > 0:
            print(f"❌ 总NaN值: {total_nans}")
            for col, count in nan_counts.items():
                if count > 0:
                    percentage = (count / len(df)) * 100
                    print(f"  {col}: {count} ({percentage:.2f}%)")
        else:
            print("✓ 未发现NaN值")
    
    # 5. 检查Inf值
    inf_counts = {}
    for col in df.select_dtypes(include=[np.number]).columns:
        inf_count = np.isinf(df[col]).sum()
        if inf_count > 0:
            inf_counts[col] = int(inf_count)
    
    results['inf_counts'] = inf_counts
    
    if verbose:
        if inf_counts:
            print(f"\n❌ Inf值统计:")
            for col, count in inf_counts.items():
                print(f"  {col}: {count}")
        else:
            print(f"\n✓ 未发现Inf值")
    
    # 6. 检查重复行
    duplicate_rows = df.duplicated().sum()
    results['duplicate_rows'] = int(duplicate_rows)
    
    if verbose:
        if duplicate_rows > 0:
            print(f"\n⚠️  重复行: {duplicate_rows} 行")
        else:
            print(f"\n✓ 无重复行")
    
    # 7. 检查空行
    empty_rows = df.isnull().all(axis=1).sum()
    results['empty_rows'] = int(empty_rows)
    
    if verbose:
        if empty_rows > 0:
            print(f"\n⚠️  空行: {empty_rows} 行")
        else:
            print(f"\n✓ 无空行")
    
    # 8. 数据类型统计
    results['data_types'] = df.dtypes.to_dict()
    
    if verbose:
        print(f"\n{'='*60}")
        print("数据类型:")
        print(f"{'='*60}")
        for col, dtype in results['data_types'].items():
            print(f"  {col}: {dtype}")
    
    # 9. 数值列统计信息
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 0:
        stats = df[numeric_cols].describe()
        results['statistics'] = stats.to_dict()
        
        if verbose:
            print(f"\n{'='*60}")
            print("数值列统计信息:")
            print(f"{'='*60}")
            print(stats)
    
    # 10. 检查数据范围异常（Z-score > 5）
    if verbose:
        print(f"\n{'='*60}")
        print("异常值检查 (Z-score > 5):")
        print(f"{'='*60}")
        for col in numeric_cols:
            if len(df[col].dropna()) > 0:
                z_scores = np.abs((df[col] - df[col].mean()) / df[col].std())
                outliers = (z_scores > 5).sum()
                if outliers > 0:
                    print(f"  ⚠️  {col}: {outliers} 个异常值")
                else:
                    print(f"  ✓ {col}: 无异常值")
    
    # 11. 检查时间序列连续性（如果日期列存在）
    if results['date_column_exists'] and len(results['date_parse_errors']) == 0:
        try:
            df['_parsed_date'] = pd.to_datetime(df[date_column])
            df_sorted = df.sort_values('_parsed_date')
            time_diffs = df_sorted['_parsed_date'].diff()
            
            if verbose:
                print(f"\n{'='*60}")
                print("时间序列连续性检查:")
                print(f"{'='*60}")
                min_diff = time_diffs.min()
                max_diff = time_diffs.max()
                mean_diff = time_diffs.mean()
                print(f"  最小时间间隔: {min_diff}")
                print(f"  最大时间间隔: {max_diff}")
                print(f"  平均时间间隔: {mean_diff}")
                
                # 检查是否有时间间隔异常大的情况
                large_gaps = (time_diffs > time_diffs.quantile(0.99)).sum()
                if large_gaps > 0:
                    print(f"  ⚠️  发现 {large_gaps} 个较大的时间间隔（>99%分位数）")
        except Exception as e:
            results['warnings'].append(f"时间序列连续性检查失败: {str(e)}")
    
    # 总结
    if verbose:
        print(f"\n{'='*60}")
        print("检查总结:")
        print(f"{'='*60}")
        
        has_errors = (
            len(results['date_parse_errors']) > 0 or
            results['nan_counts'].sum() > 0 or
            len(results['inf_counts']) > 0 or
            results['duplicate_rows'] > 0
        )
        
        if has_errors:
            print("❌ 发现以下问题:")
            if len(results['date_parse_errors']) > 0:
                print(f"  - 日期解析错误: {len(results['date_parse_errors'])} 个")
            if results['nan_counts'].sum() > 0:
                print(f"  - NaN值: {results['nan_counts'].sum()} 个")
            if len(results['inf_counts']) > 0:
                print(f"  - Inf值: {sum(results['inf_counts'].values())} 个")
            if results['duplicate_rows'] > 0:
                print(f"  - 重复行: {results['duplicate_rows']} 行")
        else:
            print("✓ 数据检查通过，未发现明显问题")
        
        if results['warnings']:
            print("\n⚠️  警告:")
            for warning in results['warnings']:
                print(f"  - {warning}")
    
    return results


def main():
    parser = argparse.ArgumentParser(description='检查CSV数据集中的无效数据')
    parser.add_argument('--csv_path', type=str, required=True, help='CSV文件路径')
    parser.add_argument('--date_column', type=str, default='date', help='日期列名，默认为date')
    parser.add_argument('--output', type=str, default=None, help='输出结果到JSON文件（可选）')
    parser.add_argument('--quiet', action='store_true', help='静默模式，只输出错误')
    
    args = parser.parse_args()
    
    # 检查文件
    results = check_csv_data(
        csv_path=args.csv_path,
        date_column=args.date_column,
        verbose=not args.quiet
    )
    
    # 保存结果到JSON
    if args.output:
        import json
        # 转换numpy类型为Python原生类型
        def convert_to_serializable(obj):
            if isinstance(obj, (np.integer, np.floating)):
                return obj.item()
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {k: convert_to_serializable(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_to_serializable(item) for item in obj]
            elif isinstance(obj, pd.Timestamp):
                return str(obj)
            return obj
        
        serializable_results = convert_to_serializable(results)
        with open(args.output, 'w', encoding='utf-8') as f:
            json.dump(serializable_results, f, indent=2, ensure_ascii=False)
        print(f"\n结果已保存到: {args.output}")
    
    # 返回退出码
    has_critical_errors = (
        len(results['errors']) > 0 or
        len(results['date_parse_errors']) > 0 or
        results['nan_counts'].sum() > 0 or
        len(results['inf_counts']) > 0
    )
    
    exit(1 if has_critical_errors else 0)


if __name__ == '__main__':
    main()

