"""
主程序入口
功能：数据预处理、模型训练和性能对比
"""

import os
import sys
import json
import numpy as np
import pandas as pd

from src.data_processing.data_loader import DataLoader
from src.data_processing.data_cleaner import DataCleaner
from src.data_processing.feature_engineer import FeatureEngineer
from src.models.rnn_model import RNNModel
from src.models.lstm_model import LSTMModel
from src.training.train import ModelTrainer


def main():
    """主函数"""
    print("="*60)
    print("智慧交通场景下的实时路况预测与路径优化系统")
    print("="*60)
    
    # 配置参数
    csv_path = 'vanet-trace-creteil-20130924-0700-0900/vanet-trace-creteil-20130924-0700-0900.csv'
    time_window = 300  # 5分钟时间窗口
    sequence_length = 12  # 输入序列长度
    prediction_length = 3  # 预测长度
    
    # 1. 数据加载
    print("\n[步骤1] 数据加载...")
    loader = DataLoader(csv_path)
    # 为了快速测试，可以先读取部分数据，实际使用时读取全部
    # data = loader.load_data(n_rows=100000)  # 测试用
    data = loader.load_data()  # 完整数据
    
    # 2. 数据清洗
    print("\n[步骤2] 数据清洗...")
    cleaner = DataCleaner(data)
    cleaner.remove_duplicates()
    cleaner.handle_missing_values(method='drop')
    cleaner.remove_outliers()
    data = cleaner.get_cleaned_data()
    
    # 3. 特征工程
    print("\n[步骤3] 特征工程...")
    engineer = FeatureEngineer(data)
    engineer.extract_time_features()
    engineer.create_spatial_grid(grid_size=100)
    
    # 4. 数据聚合
    print("\n[步骤4] 数据聚合...")
    aggregated_data = engineer.aggregate_traffic_flow(time_window=time_window, spatial_group='grid_id')
    print(f"聚合后数据形状: {aggregated_data.shape}")
    
    # 5. 创建序列
    print("\n[步骤5] 创建时间序列...")
    X, y = engineer.create_sequences(
        aggregated_data,
        sequence_length=sequence_length,
        prediction_length=prediction_length,
        target_col='vehicle_count'
    )
    print(f"序列数据形状: X={X.shape}, y={y.shape}")
    
    # 6. 数据归一化
    print("\n[步骤6] 数据归一化...")
    # 合并X和y计算统一的归一化参数
    all_data = np.concatenate([X.flatten(), y.flatten()])
    _, norm_params = engineer.normalize_data(all_data, method='min_max')
    
    # 使用统一参数归一化X和y
    if norm_params['method'] == 'min_max':
        normalized_X = (X - norm_params['min']) / (norm_params['max'] - norm_params['min'])
        normalized_y = (y - norm_params['min']) / (norm_params['max'] - norm_params['min'])
    else:
        normalized_X = (X - norm_params['mean']) / norm_params['std']
        normalized_y = (y - norm_params['mean']) / norm_params['std']
    
    # 保存归一化参数（确保所有值为Python原生类型）
    os.makedirs('data/models', exist_ok=True)
    # 确保所有numpy类型转换为Python原生类型
    norm_params_serializable = {}
    for key, value in norm_params.items():
        if isinstance(value, (np.integer, np.floating)):
            norm_params_serializable[key] = float(value)
        else:
            norm_params_serializable[key] = value
    
    with open('data/models/normalize_params.json', 'w', encoding='utf-8') as f:
        json.dump(norm_params_serializable, f, indent=4)
    
    # 7. 模型训练
    print("\n[步骤7] 模型训练...")
    trainer = ModelTrainer()
    
    # 准备数据
    train_loader, val_loader, test_loader = trainer.prepare_data(
        normalized_X, normalized_y,
        train_ratio=0.7,
        val_ratio=0.2,
        batch_size=32
    )
    
    # 训练RNN模型
    rnn_model = RNNModel(
        input_size=1,
        hidden_size=64,
        num_layers=2,
        output_size=prediction_length,
        dropout=0.2
    )
    rnn_model, rnn_history = trainer.train_model(
        rnn_model, train_loader, val_loader,
        epochs=50,
        learning_rate=0.001,
        model_name='RNN',
        save_dir='data/models'
    )
    
    # 训练LSTM模型
    lstm_model = LSTMModel(
        input_size=1,
        hidden_size=64,
        num_layers=2,
        output_size=prediction_length,
        dropout=0.2
    )
    lstm_model, lstm_history = trainer.train_model(
        lstm_model, train_loader, val_loader,
        epochs=50,
        learning_rate=0.001,
        model_name='LSTM',
        save_dir='data/models'
    )
    
    # 保存模型
    trainer.save_model(rnn_model, 'data/models/rnn_model.pth')
    trainer.save_model(lstm_model, 'data/models/lstm_model.pth')
    
    # 8. 模型对比
    print("\n[步骤8] 模型性能对比...")
    comparison = trainer.compare_models(
        rnn_model, lstm_model, test_loader,
        denormalize_params=norm_params,
        save_dir='data/models'
    )
    
    print("\n" + "="*60)
    print("训练完成！")
    print("="*60)
    print(f"模型已保存至: data/models/")
    print(f"对比结果已保存至: data/models/model_comparison.json")
    print("\n可以运行以下命令启动API服务:")
    print("python api/app.py")


if __name__ == '__main__':
    main()
