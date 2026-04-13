"""
LSTM模型定义
功能：定义LSTM模型用于交通流量预测，相比RNN具有更好的长时记忆能力
"""

import torch
import torch.nn as nn


class LSTMModel(nn.Module):
    """LSTM模型，相比RNN具有更好的长时记忆能力"""
    
    def __init__(self, input_size=1, hidden_size=64, num_layers=2, output_size=3, dropout=0.2):
        """
        初始化LSTM模型
        :param input_size: 输入特征维度
        :param hidden_size: 隐藏层维度
        :param num_layers: LSTM层数
        :param output_size: 输出维度（预测的时间步数）
        :param dropout: Dropout比率
        """
        super(LSTMModel, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # LSTM层（相比RNN，LSTM具有门控机制，能更好地处理长时依赖）
        self.lstm = nn.LSTM(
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
        # LSTM前向传播（LSTM通过门控机制选择性记忆和遗忘信息）
        lstm_out, (hidden, cell) = self.lstm(x)
        
        # 取最后一个时间步的输出
        last_output = lstm_out[:, -1, :]
        
        # Dropout
        last_output = self.dropout(last_output)
        
        # 全连接层
        output = self.fc(last_output)
        
        return output
    
    def init_hidden(self, batch_size, device):
        """
        初始化隐藏状态和细胞状态
        :param batch_size: 批次大小
        :param device: 设备（CPU或GPU）
        :return: 初始隐藏状态和细胞状态
        """
        h0 = torch.zeros(self.num_layers, batch_size, self.hidden_size).to(device)
        c0 = torch.zeros(self.num_layers, batch_size, self.hidden_size).to(device)
        return (h0, c0)
