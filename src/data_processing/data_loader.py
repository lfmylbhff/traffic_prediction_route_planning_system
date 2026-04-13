"""
数据加载模块
功能：从CSV文件加载原始数据并进行初步处理
"""

import pandas as pd
import numpy as np
import os


class DataLoader:
    """数据加载器类"""
    
    def __init__(self, csv_path, separator=';'):
        """
        初始化数据加载器
        :param csv_path: CSV文件路径
        :param separator: 分隔符，默认为分号
        """
        self.csv_path = csv_path
        self.separator = separator
        self.data = None
    
    def load_data(self, n_rows=None):
        """
        加载CSV数据
        :param n_rows: 读取的行数，None表示读取全部
        :return: DataFrame对象
        """
        print(f"正在加载数据: {self.csv_path}")
        try:
            if n_rows:
                self.data = pd.read_csv(self.csv_path, sep=self.separator, nrows=n_rows)
            else:
                # 分块读取大文件
                chunks = []
                chunk_size = 100000
                for chunk in pd.read_csv(self.csv_path, sep=self.separator, chunksize=chunk_size):
                    chunks.append(chunk)
                self.data = pd.concat(chunks, ignore_index=True)
            
            print(f"数据加载完成，共 {len(self.data)} 行")
            return self.data
        except Exception as e:
            print(f"数据加载失败: {str(e)}")
            raise
    
    def get_basic_info(self):
        """
        获取数据基本信息
        :return: 数据信息字典
        """
        if self.data is None:
            return None
        
        info = {
            'shape': self.data.shape,
            'columns': list(self.data.columns),
            'dtypes': self.data.dtypes.to_dict(),
            'null_counts': self.data.isnull().sum().to_dict(),
            'head': self.data.head()
        }
        return info
    
    def save_processed_data(self, output_path):
        """
        保存处理后的数据
        :param output_path: 输出文件路径
        """
        if self.data is not None:
            self.data.to_csv(output_path, index=False)
            print(f"数据已保存至: {output_path}")
