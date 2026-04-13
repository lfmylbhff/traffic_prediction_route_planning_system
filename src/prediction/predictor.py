"""
预测模块
功能：使用训练好的模型进行交通流量预测
"""

import torch
import numpy as np
import os

from src.models.rnn_model import RNNModel
from src.models.lstm_model import LSTMModel


class TrafficFlowPredictor:
    """交通流量预测器"""
    
    def __init__(self, device=None):
        """
        初始化预测器
        :param device: 设备（CPU或GPU）
        """
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = device
        
        self.rnn_model = None
        self.lstm_model = None
        self.normalize_params = None
    
    def load_model(self, model_type='lstm', model_path=None, input_size=1, hidden_size=64, 
                   num_layers=2, output_size=3):
        """
        加载模型
        :param model_type: 模型类型，'rnn'或'lstm'
        :param model_path: 模型文件路径
        :param input_size: 输入维度
        :param hidden_size: 隐藏层维度
        :param num_layers: 层数
        :param output_size: 输出维度
        """
        if model_type == 'rnn':
            model = RNNModel(input_size, hidden_size, num_layers, output_size)
            if model_path and os.path.exists(model_path):
                model.load_state_dict(torch.load(model_path, map_location=self.device))
            self.rnn_model = model.to(self.device)
            self.rnn_model.eval()
            print(f"RNN模型已加载: {model_path}")
        else:
            model = LSTMModel(input_size, hidden_size, num_layers, output_size)
            if model_path and os.path.exists(model_path):
                model.load_state_dict(torch.load(model_path, map_location=self.device))
            self.lstm_model = model.to(self.device)
            self.lstm_model.eval()
            print(f"LSTM模型已加载: {model_path}")
    
    def set_normalize_params(self, params):
        """
        设置归一化参数
        :param params: 归一化参数字典
        """
        self.normalize_params = params
    
    def normalize(self, data):
        """
        归一化数据
        :param data: 输入数据
        :return: 归一化后的数据
        """
        if self.normalize_params is None:
            return data
        
        if self.normalize_params['method'] == 'min_max':
            return (data - self.normalize_params['min']) / (self.normalize_params['max'] - self.normalize_params['min'])
        else:
            return (data - self.normalize_params['mean']) / self.normalize_params['std']
    
    def denormalize(self, data):
        """
        反归一化数据
        :param data: 归一化后的数据
        :return: 反归一化后的数据
        """
        if self.normalize_params is None:
            return data
        
        if self.normalize_params['method'] == 'min_max':
            return data * (self.normalize_params['max'] - self.normalize_params['min']) + self.normalize_params['min']
        else:
            return data * self.normalize_params['std'] + self.normalize_params['mean']
    
    def predict(self, sequence, model_type='lstm', prediction_length=None):
        """
        预测交通流量
        :param sequence: 输入序列，形状为 (sequence_length,)
        :param model_type: 使用的模型类型，'rnn'或'lstm'
        :param prediction_length: 预测长度（时间步数），如果为None则使用模型默认输出长度
        :return: 预测结果，形状为 (prediction_length,)
        """
        # 选择模型
        if model_type == 'rnn':
            if self.rnn_model is None:
                raise ValueError("RNN模型未加载")
            model = self.rnn_model
        else:
            if self.lstm_model is None:
                raise ValueError("LSTM模型未加载")
            model = self.lstm_model
        
        # 获取模型的默认输出长度
        default_output_size = model.fc.out_features
        
        # 如果指定了预测长度且大于默认输出长度，使用自回归预测
        if prediction_length is not None and prediction_length > default_output_size:
            return self._predict_autoregressive(sequence, model_type, prediction_length)
        
        # 否则使用标准预测
        # 归一化
        sequence_norm = self.normalize(sequence)
        
        # 转换为张量
        sequence_tensor = torch.FloatTensor(sequence_norm).unsqueeze(0).unsqueeze(-1).to(self.device)
        
        # 预测
        with torch.no_grad():
            prediction = model(sequence_tensor)
            prediction = prediction.cpu().numpy().flatten()
            
            # 如果指定了预测长度且小于默认输出长度，截取前prediction_length个
            if prediction_length is not None and prediction_length < len(prediction):
                prediction = prediction[:prediction_length]
        
        # 反归一化
        prediction = self.denormalize(prediction)
        
        return prediction
    
    def _predict_autoregressive(self, sequence, model_type='lstm', prediction_length=6):
        """
        自回归预测：使用模型迭代预测多个时间步
        :param sequence: 输入序列，形状为 (sequence_length,)
        :param model_type: 使用的模型类型，'rnn'或'lstm'
        :param prediction_length: 预测长度（时间步数）
        :return: 预测结果，形状为 (prediction_length,)
        """
        # 选择模型
        if model_type == 'rnn':
            if self.rnn_model is None:
                raise ValueError("RNN模型未加载")
            model = self.rnn_model
        else:
            if self.lstm_model is None:
                raise ValueError("LSTM模型未加载")
            model = self.lstm_model
        
        # 获取模型的默认输出长度
        default_output_size = model.fc.out_features
        
        # 归一化输入序列
        sequence_norm = self.normalize(sequence.copy())
        current_sequence = sequence_norm.copy()
        
        all_predictions = []
        
        # 自回归预测
        with torch.no_grad():
            remaining_steps = prediction_length
            
            while remaining_steps > 0:
                # 准备输入：取当前序列的最后sequence_length个时间步
                input_seq = current_sequence[-len(sequence):]
                sequence_tensor = torch.FloatTensor(input_seq).unsqueeze(0).unsqueeze(-1).to(self.device)
                
                # 预测
                prediction = model(sequence_tensor)
                prediction = prediction.cpu().numpy().flatten()
                
                # 取需要的预测步数
                steps_to_take = min(remaining_steps, len(prediction))
                predictions_step = prediction[:steps_to_take]
                all_predictions.extend(predictions_step)
                
                # 更新当前序列：将预测值添加到序列末尾
                current_sequence = np.concatenate([current_sequence, predictions_step])
                
                remaining_steps -= steps_to_take
        
        # 转换为numpy数组并反归一化
        all_predictions = np.array(all_predictions[:prediction_length])
        all_predictions = self.denormalize(all_predictions)
        
        return all_predictions
    
    def predict_batch(self, sequences, model_type='lstm'):
        """
        批量预测
        :param sequences: 输入序列数组，形状为 (batch_size, sequence_length)
        :param model_type: 使用的模型类型
        :return: 预测结果数组，形状为 (batch_size, prediction_length)
        """
        # 归一化
        sequences_norm = np.array([self.normalize(seq) for seq in sequences])
        
        # 转换为张量
        sequences_tensor = torch.FloatTensor(sequences_norm).unsqueeze(-1).to(self.device)
        
        # 选择模型
        if model_type == 'rnn':
            if self.rnn_model is None:
                raise ValueError("RNN模型未加载")
            model = self.rnn_model
        else:
            if self.lstm_model is None:
                raise ValueError("LSTM模型未加载")
            model = self.lstm_model
        
        # 预测
        with torch.no_grad():
            predictions = model(sequences_tensor)
            predictions = predictions.cpu().numpy()
        
        # 反归一化
        predictions_denorm = np.array([self.denormalize(pred) for pred in predictions])
        
        return predictions_denorm
