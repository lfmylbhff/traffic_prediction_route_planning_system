"""
RNN模型定义
功能：定义基础RNN模型用于交通流量预测
"""

import torch
import torch.nn as nn


class RNNModel(nn.Module):
    """基础RNN模型"""
    
    def __init__(self, input_size=1, hidden_size=64, num_layers=2, output_size=3, dropout=0.2):
        """
        初始化RNN模型
        :param input_size: 输入特征维度
        :param hidden_size: 隐藏层维度
        :param num_layers: RNN层数
        :param output_size: 输出维度（预测的时间步数）
        :param dropout: Dropout比率
        """
        super(RNNModel, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # RNN层
        self.rnn = nn.RNN(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # 全连接层
        self.fc = nn.Linear(hidden_size, output_size)
        
        # Dropout层
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        """
        前向传播
        :param x: 输入张量，形状为 (batch_size, sequence_length, input_size)
        :return: 预测结果，形状为 (batch_size, output_size)
        """
        # RNN前向传播
        rnn_out, hidden = self.rnn(x)
        
        # 取最后一个时间步的输出
        last_output = rnn_out[:, -1, :]
        
        # Dropout
        last_output = self.dropout(last_output)
        
        # 全连接层
        output = self.fc(last_output)
        
        return output
    
    def init_hidden(self, batch_size, device):
        """
        初始化隐藏状态
        :param batch_size: 批次大小
        :param device: 设备（CPU或GPU）
        :return: 初始隐藏状态
        """
        return torch.zeros(self.num_layers, batch_size, self.hidden_size).to(device)
