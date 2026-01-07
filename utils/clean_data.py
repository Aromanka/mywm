import os
import pandas as pd
import numpy as np
import argparse
from pathlib import Path


def clean_cgm_data(csv_path, output_path=None, cgm_column='CGM', date_column='date', 
                   id_column='ID', keep_first=True, verbose=True):
    """
    清理CGM数据集中的无效行
    
    Args:
        csv_path: 输入CSV文件路径
        output_path: 输出CSV文件路径，如果为None则覆盖原文件
        cgm_column: CGM列名，默认为'CGM'
        date_column: 日期列名，默认为'date'
        id_column: ID列名，默认为'ID'
        keep_first: 对于重复行，是否保留第一次出现的（True）或最后一次出现的（False）
        verbose: 是否输出详细信息
    
    Returns:
        dict: 清理结果统计
    """
    stats = {
        'original_rows': 0,
        'removed_nan_rows': 0,
        'removed_duplicate_rows': 0,
        'final_rows': 0,
        'cgm_column_exists': False,
        'date_column_exists': False,
        'id_column_exists': False,
        'errors': []
    }
    
    # 1. 检查文件是否存在
    if not os.path.exists(csv_path):
        stats['errors'].append(f"文件不存在: {csv_path}")
        if verbose:
            print(f"❌ 错误: 文件不存在: {csv_path}")
        return stats
    
    # 2. 读取CSV文件
    try:
        df = pd.read_csv(csv_path)
        stats['original_rows'] = len(df)
        if verbose:
            print(f"\n{'='*60}")
            print(f"开始清理数据: {csv_path}")
            print(f"{'='*60}")
            print(f"原始行数: {stats['original_rows']}")
            print(f"列名: {list(df.columns)}")
    except Exception as e:
        stats['errors'].append(f"无法读取CSV文件: {str(e)}")
        if verbose:
            print(f"❌ 错误: 无法读取CSV文件: {str(e)}")
        return stats
    
    # 3. 检查必要的列是否存在
    if cgm_column not in df.columns:
        stats['errors'].append(f"CGM列 '{cgm_column}' 不存在")
        if verbose:
            print(f"❌ 错误: CGM列 '{cgm_column}' 不存在")
            print(f"可用列: {list(df.columns)}")
        return stats
    stats['cgm_column_exists'] = True
    
    if date_column not in df.columns:
        stats['errors'].append(f"日期列 '{date_column}' 不存在")
        if verbose:
            print(f"❌ 错误: 日期列 '{date_column}' 不存在")
            print(f"可用列: {list(df.columns)}")
        return stats
    stats['date_column_exists'] = True
    
    if id_column not in df.columns:
        stats['errors'].append(f"ID列 '{id_column}' 不存在")
        if verbose:
            print(f"❌ 错误: ID列 '{id_column}' 不存在")
            print(f"可用列: {list(df.columns)}")
        return stats
    stats['id_column_exists'] = True

    # 3.1 将ID数值加到日期年份上，便于按唯一ID区分时间轴
    if verbose:
        print(f"\n{'='*60}")
        print(f"步骤0: 按ID偏移日期年份")
        print(f"{'='*60}")
    # 转换日期与ID
    dates = pd.to_datetime(df[date_column], errors='coerce')
    id_numeric = pd.to_numeric(df[id_column], errors='coerce')
    invalid_dates = dates.isna().sum()
    invalid_ids = id_numeric.isna().sum()
    # 将ID作为年份偏移（NaN视为0）
    offset_years = id_numeric.fillna(0).astype(int)
    df[date_column] = [
        (d + pd.DateOffset(years=dy)) if pd.notnull(d) else pd.NaT
        for d, dy in zip(dates, offset_years)
    ]
    if verbose:
        if invalid_dates > 0:
            print(f"⚠️  {invalid_dates} 行日期无法解析，已置为NaT")
        if invalid_ids > 0:
            print(f"⚠️  {invalid_ids} 行ID无法转换为数值，已按0处理")
        print("✓ 日期已按ID年份偏移完成")
    
    # 4. 去除CGM列中包含NaN的行
    if verbose:
        print(f"\n{'='*60}")
        print("步骤1: 去除CGM列中包含NaN的行")
        print(f"{'='*60}")
    
    nan_mask = df[cgm_column].isnull()
    nan_count = nan_mask.sum()
    stats['removed_nan_rows'] = int(nan_count)
    
    if verbose:
        if nan_count > 0:
            print(f"发现 {nan_count} 行CGM值为NaN")
            # 显示一些示例
            nan_indices = df[nan_mask].index[:5]
            for idx in nan_indices:
                print(f"  行 {idx}: date={df.loc[idx, date_column]}, ID={df.loc[idx, id_column]}, CGM=NaN")
            if nan_count > 5:
                print(f"  ... 还有 {nan_count - 5} 行")
        else:
            print("✓ 未发现CGM值为NaN的行")
    
    df_cleaned = df[~nan_mask].copy()
    
    # 5. 去除基于date和ID两列重复的行
    if verbose:
        print(f"\n{'='*60}")
        print(f"步骤2: 去除基于 '{date_column}' 和 '{id_column}' 重复的行")
        print(f"{'='*60}")
    
    # 检查重复
    duplicate_mask = df_cleaned.duplicated(subset=[date_column, id_column], keep='first' if keep_first else 'last')
    duplicate_count = duplicate_mask.sum()
    stats['removed_duplicate_rows'] = int(duplicate_count)
    
    if verbose:
        if duplicate_count > 0:
            print(f"发现 {duplicate_count} 行重复（基于 {date_column} 和 {id_column}）")
            # 显示一些重复的示例
            duplicate_indices = df_cleaned[duplicate_mask].index[:5]
            for idx in duplicate_indices:
                print(f"  行 {idx}: date={df_cleaned.loc[idx, date_column]}, ID={df_cleaned.loc[idx, id_column]}")
            if duplicate_count > 5:
                print(f"  ... 还有 {duplicate_count - 5} 行")
            
            # 显示重复组合的统计
            duplicate_groups = df_cleaned[df_cleaned.duplicated(subset=[date_column, id_column], keep=False)]
            if len(duplicate_groups) > 0:
                group_counts = duplicate_groups.groupby([date_column, id_column]).size()
                print(f"\n重复组合统计（共 {len(group_counts)} 个唯一组合）:")
                for (date_val, id_val), count in group_counts.head(5).items():
                    print(f"  date={date_val}, ID={id_val}: {count} 次")
                if len(group_counts) > 5:
                    print(f"  ... 还有 {len(group_counts) - 5} 个组合")
        else:
            print("✓ 未发现重复行")
    
    # 去除重复行（保留第一次出现的）
    df_cleaned = df_cleaned[~duplicate_mask].copy()
    
    # 6. 重置索引
    df_cleaned = df_cleaned.reset_index(drop=True)
    stats['final_rows'] = len(df_cleaned)
    
    # 7. 保存清理后的数据
    if output_path is None:
        # 创建备份
        backup_path = csv_path + '.backup'
        if verbose:
            print(f"\n创建备份文件: {backup_path}")
        df.to_csv(backup_path, index=False)
        output_path = csv_path
    
    try:
        df_cleaned.to_csv(output_path, index=False)
        if verbose:
            print(f"\n{'='*60}")
            print("清理完成")
            print(f"{'='*60}")
            print(f"清理后的数据已保存到: {output_path}")
    except Exception as e:
        stats['errors'].append(f"无法保存文件: {str(e)}")
        if verbose:
            print(f"❌ 错误: 无法保存文件: {str(e)}")
        return stats
    
    # 8. 输出统计信息
    if verbose:
        print(f"\n{'='*60}")
        print("清理统计:")
        print(f"{'='*60}")
        print(f"原始行数: {stats['original_rows']}")
        print(f"去除NaN行数: {stats['removed_nan_rows']}")
        print(f"去除重复行数: {stats['removed_duplicate_rows']}")
        print(f"最终行数: {stats['final_rows']}")
        print(f"去除总行数: {stats['original_rows'] - stats['final_rows']}")
        print(f"保留比例: {stats['final_rows'] / stats['original_rows'] * 100:.2f}%")
        
        # 验证清理结果
        print(f"\n{'='*60}")
        print("验证清理结果:")
        print(f"{'='*60}")
        
        # 检查是否还有NaN
        remaining_nan = df_cleaned[cgm_column].isnull().sum()
        if remaining_nan == 0:
            print("✓ CGM列中无NaN值")
        else:
            print(f"⚠️  警告: CGM列中仍有 {remaining_nan} 个NaN值")
        
        # 检查是否还有重复
        remaining_duplicates = df_cleaned.duplicated(subset=[date_column, id_column]).sum()
        if remaining_duplicates == 0:
            print(f"✓ 无重复行（基于 {date_column} 和 {id_column}）")
        else:
            print(f"⚠️  警告: 仍有 {remaining_duplicates} 行重复")
    
    # 输出清洗后CGM和ID列的mean与std
    if verbose:
        print(f"\n{'='*60}")
        print("数值统计（清洗后）:")
        print(f"{'='*60}")
        # CGM列
        if cgm_column in df_cleaned.columns:
            cgm_mean = df_cleaned[cgm_column].mean()
            cgm_std = df_cleaned[cgm_column].std()
            print(f"CGM列: 均值 = {cgm_mean:.4f}    标准差 = {cgm_std:.4f}")
        else:
            print(f"CGM列（{cgm_column}）未找到，无法计算均值和标准差。")
        # ID列（如果是数值型）
        if id_column in df_cleaned.columns:
            if np.issubdtype(df_cleaned[id_column].dtype, np.number):
                id_mean = df_cleaned[id_column].mean()
                id_std = df_cleaned[id_column].std()
                print(f"ID列: 均值 = {id_mean:.4f}    标准差 = {id_std:.4f}")
            else:
                print(f"ID列（{id_column}）不是数值类型，无法计算均值和标准差。")
        else:
            print(f"ID列（{id_column}）未找到，无法计算均值和标准差。")
    
    return stats


def main():
    parser = argparse.ArgumentParser(description='清理CGM数据集中的无效行')
    parser.add_argument('--input', type=str, required=True, help='输入CSV文件路径')
    parser.add_argument('--output', type=str, default=None, help='输出CSV文件路径（默认覆盖原文件并创建备份）')
    parser.add_argument('--cgm_column', type=str, default='CGM', help='CGM列名，默认为CGM')
    parser.add_argument('--date_column', type=str, default='date', help='日期列名，默认为date')
    parser.add_argument('--id_column', type=str, default='ID', help='ID列名，默认为ID')
    parser.add_argument('--keep_last', action='store_true', help='对于重复行，保留最后一次出现的（默认保留第一次）')
    parser.add_argument('--quiet', action='store_true', help='静默模式，只输出错误')
    
    args = parser.parse_args()
    
    # 执行清理
    stats = clean_cgm_data(
        csv_path=args.input,
        output_path=args.output,
        cgm_column=args.cgm_column,
        date_column=args.date_column,
        id_column=args.id_column,
        keep_first=not args.keep_last,
        verbose=not args.quiet
    )
    
    # 如果有错误，返回非零退出码
    if stats['errors']:
        exit(1)
    
    exit(0)


if __name__ == '__main__':
    main()

# python utils/clean_data.py --input datasets/ETT-small/cgm_3.csv --output datasets/CGM/cgm.csv
