"""
数据清洗模块
功能：清洗数据，处理缺失值、异常值等
"""

import pandas as pd
import numpy as np


class DataCleaner:
    """数据清洗器类"""
    
    def __init__(self, data):
        """
        初始化数据清洗器
        :param data: DataFrame对象
        """
        self.data = data.copy()
        self.original_shape = data.shape
    
    def remove_duplicates(self):
        """去除重复数据"""
        before = len(self.data)
        self.data = self.data.drop_duplicates()
        after = len(self.data)
        print(f"去除重复数据: {before} -> {after} (删除 {before - after} 行)")
        return self
    
    def handle_missing_values(self, method='drop'):
        """
        处理缺失值
        :param method: 处理方法，'drop'表示删除，'fill'表示填充
        """
        missing_count = self.data.isnull().sum().sum()
        if missing_count > 0:
            print(f"发现缺失值: {missing_count} 个")
            if method == 'drop':
                self.data = self.data.dropna()
                print("已删除包含缺失值的行")
            elif method == 'fill':
                # 数值列用0填充，分类列用众数填充
                numeric_cols = self.data.select_dtypes(include=[np.number]).columns
                categorical_cols = self.data.select_dtypes(exclude=[np.number]).columns
                
                self.data[numeric_cols] = self.data[numeric_cols].fillna(0)
                for col in categorical_cols:
                    mode_value = self.data[col].mode()[0] if len(self.data[col].mode()) > 0 else 'Unknown'
                    self.data[col] = self.data[col].fillna(mode_value)
                print("已填充缺失值")
        else:
            print("未发现缺失值")
        return self
    
    def remove_outliers(self, columns=None, method='iqr'):
        """
        去除异常值
        :param columns: 需要处理的列，None表示处理所有数值列
        :param method: 方法，'iqr'使用四分位距方法
        """
        if columns is None:
            columns = self.data.select_dtypes(include=[np.number]).columns.tolist()
        
        before = len(self.data)
        
        if method == 'iqr':
            for col in columns:
                Q1 = self.data[col].quantile(0.25)
                Q3 = self.data[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                
                # 对于速度和位置等，只去除明显异常的值
                if col in ['vehicle_speed', 'vehicle_x', 'vehicle_y']:
                    # 速度不能为负，位置不能超出合理范围
                    if col == 'vehicle_speed':
                        self.data = self.data[(self.data[col] >= 0) & (self.data[col] <= 200)]
                    else:
                        self.data = self.data[(self.data[col] >= lower_bound) & (self.data[col] <= upper_bound)]
        
        after = len(self.data)
        print(f"去除异常值: {before} -> {after} (删除 {before - after} 行)")
        return self
    
    def get_cleaned_data(self):
        """获取清洗后的数据"""
        print(f"数据清洗完成: {self.original_shape} -> {self.data.shape}")
        return self.data
