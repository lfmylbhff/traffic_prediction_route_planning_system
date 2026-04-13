"""
特征工程模块
功能：提取特征，进行数据聚合和序列构建
"""

import pandas as pd
import numpy as np
from datetime import datetime


class FeatureEngineer:
    """特征工程类"""
    
    def __init__(self, data):
        """
        初始化特征工程器
        :param data: DataFrame对象
        """
        self.data = data.copy()
    
    def extract_time_features(self):
        """提取时间特征"""
        # 将timestep_time转换为时间特征
        self.data['hour'] = (self.data['timestep_time'] // 3600).astype(int)
        self.data['minute'] = ((self.data['timestep_time'] % 3600) // 60).astype(int)
        self.data['second'] = (self.data['timestep_time'] % 60).astype(int)
        
        # 时间段特征（早高峰7-9，平峰9-17，晚高峰17-19）
        def get_time_period(hour):
            if 7 <= hour < 9:
                return 'morning_rush'
            elif 9 <= hour < 17:
                return 'normal'
            elif 17 <= hour < 19:
                return 'evening_rush'
            else:
                return 'off_peak'
        
        self.data['time_period'] = self.data['hour'].apply(get_time_period)
        
        # 时间周期特征（用于捕捉周期性）
        self.data['time_of_day'] = self.data['timestep_time'] % 86400  # 一天内的秒数
        
        return self
    
    def create_spatial_grid(self, grid_size=100):
        """
        创建空间网格
        :param grid_size: 网格大小（米）
        :return: 添加了grid_id列的数据
        """
        # 计算网格ID
        self.data['grid_x'] = (self.data['vehicle_x'] // grid_size).astype(int)
        self.data['grid_y'] = (self.data['vehicle_y'] // grid_size).astype(int)
        self.data['grid_id'] = self.data['grid_x'].astype(str) + '_' + self.data['grid_y'].astype(str)
        
        return self
    
    def aggregate_traffic_flow(self, time_window=300, spatial_group='grid_id'):
        """
        聚合交通流量数据
        :param time_window: 时间窗口（秒），默认300秒（5分钟）
        :param spatial_group: 空间分组方式，'grid_id'或'vehicle_lane'
        :return: 聚合后的DataFrame
        """
        # 创建时间窗口
        self.data['time_window'] = (self.data['timestep_time'] // time_window).astype(int)
        
        # 聚合统计
        agg_dict = {
            'vehicle_id': 'count',  # 车辆数量
            'vehicle_speed': 'mean',  # 平均速度
            'vehicle_type': lambda x: (x == 'Bus').sum()  # 公交车数量
        }
        
        grouped = self.data.groupby([spatial_group, 'time_window']).agg(agg_dict)
        grouped.columns = ['vehicle_count', 'avg_speed', 'bus_count']
        grouped = grouped.reset_index()
        
        # 添加时间特征
        grouped['timestep_time'] = grouped['time_window'] * time_window
        grouped['hour'] = (grouped['timestep_time'] // 3600).astype(int)
        grouped['minute'] = ((grouped['timestep_time'] % 3600) // 60).astype(int)
        
        return grouped
    
    def create_sequences(self, data, sequence_length=12, prediction_length=3, target_col='vehicle_count'):
        """
        创建时间序列数据
        :param data: 聚合后的数据
        :param sequence_length: 输入序列长度（时间步数）
        :param prediction_length: 预测长度（时间步数）
        :param target_col: 目标列名
        :return: X, y数组
        """
        # 按空间分组排序
        if 'grid_id' in data.columns:
            data = data.sort_values(['grid_id', 'time_window'])
        else:
            data = data.sort_values(['vehicle_lane', 'time_window'])
        
        X, y = [], []
        
        # 按空间分组处理
        if 'grid_id' in data.columns:
            groups = data.groupby('grid_id')
        else:
            groups = data.groupby('vehicle_lane')
        
        for name, group in groups:
            values = group[target_col].values
            
            # 创建序列
            for i in range(len(values) - sequence_length - prediction_length + 1):
                X.append(values[i:i + sequence_length])
                y.append(values[i + sequence_length:i + sequence_length + prediction_length])
        
        return np.array(X), np.array(y)
    
    def normalize_data(self, data, method='min_max'):
        """
        数据归一化
        :param data: 数据数组
        :param method: 归一化方法，'min_max'或'standard'
        :return: 归一化后的数据和归一化参数
        """
        if method == 'min_max':
            data_min = data.min()
            data_max = data.max()
            if data_max - data_min > 0:
                normalized = (data - data_min) / (data_max - data_min)
            else:
                normalized = data
            # 转换为Python原生类型以便JSON序列化
            params = {
                'min': float(data_min),
                'max': float(data_max),
                'method': 'min_max'
            }
        else:  # standard
            data_mean = data.mean()
            data_std = data.std()
            if data_std > 0:
                normalized = (data - data_mean) / data_std
            else:
                normalized = data
            # 转换为Python原生类型以便JSON序列化
            params = {
                'mean': float(data_mean),
                'std': float(data_std),
                'method': 'standard'
            }
        
        return normalized, params
    
    def get_processed_data(self):
        """获取处理后的数据"""
        return self.data
