"""
模型训练模块
功能：训练RNN和LSTM模型，并进行性能对比
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import os
import json
from datetime import datetime

# 配置matplotlib中文字体（Windows系统）
try:
    # Windows系统常见中文字体
    matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'SimSun', 'KaiTi', 'FangSong']
    matplotlib.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
except:
    pass

from src.models.rnn_model import RNNModel
from src.models.lstm_model import LSTMModel


class ModelTrainer:
    """模型训练器"""
    
    def __init__(self, device=None):
        """
        初始化训练器
        :param device: 设备（CPU或GPU）
        """
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = device
        
        print(f"使用设备: {self.device}")
    
    def prepare_data(self, X, y, train_ratio=0.7, val_ratio=0.2, batch_size=32):
        """
        准备训练数据
        :param X: 输入序列
        :param y: 目标序列
        :param train_ratio: 训练集比例
        :param val_ratio: 验证集比例
        :param batch_size: 批次大小
        :return: 训练、验证、测试数据加载器
        """
        # 转换为张量
        X_tensor = torch.FloatTensor(X).unsqueeze(-1)  # (N, seq_len, 1)
        y_tensor = torch.FloatTensor(y)  # (N, pred_len)
        
        # 数据集划分
        total_size = len(X_tensor)
        train_size = int(total_size * train_ratio)
        val_size = int(total_size * val_ratio)
        
        X_train = X_tensor[:train_size]
        y_train = y_tensor[:train_size]
        X_val = X_tensor[train_size:train_size + val_size]
        y_val = y_tensor[train_size:train_size + val_size]
        X_test = X_tensor[train_size + val_size:]
        y_test = y_tensor[train_size + val_size:]
        
        # 创建数据加载器
        train_dataset = TensorDataset(X_train, y_train)
        val_dataset = TensorDataset(X_val, y_val)
        test_dataset = TensorDataset(X_test, y_test)
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
        
        print(f"数据划分: 训练集 {len(X_train)}, 验证集 {len(X_val)}, 测试集 {len(X_test)}")
        
        return train_loader, val_loader, test_loader
    
    def train_model(self, model, train_loader, val_loader, epochs=50, learning_rate=0.001, model_name='model', save_dir='data/models'):
        """
        训练模型
        :param model: 模型实例
        :param train_loader: 训练数据加载器
        :param val_loader: 验证数据加载器
        :param epochs: 训练轮数
        :param learning_rate: 学习率
        :param model_name: 模型名称
        :param save_dir: 保存目录
        :return: 训练历史记录
        """
        model = model.to(self.device)
        criterion = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=learning_rate)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
        
        train_losses = []
        val_losses = []
        learning_rates = []
        best_val_loss = float('inf')
        best_model_state = None
        best_epoch = 0
        
        # 创建日志目录
        log_dir = os.path.join(save_dir, 'logs')
        os.makedirs(log_dir, exist_ok=True)
        
        # 创建日志文件
        log_file = os.path.join(log_dir, f'{model_name}_training.log')
        log_f = open(log_file, 'w', encoding='utf-8')
        log_f.write(f"{model_name} 模型训练日志\n")
        log_f.write(f"训练时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        log_f.write(f"训练轮数: {epochs}\n")
        log_f.write(f"学习率: {learning_rate}\n")
        log_f.write(f"设备: {self.device}\n")
        log_f.write("="*80 + "\n\n")
        
        print(f"\n开始训练 {model_name}...")
        print(f"训练日志将保存至: {log_file}")
        
        for epoch in range(epochs):
            # 训练阶段
            model.train()
            train_loss = 0.0
            for batch_X, batch_y in train_loader:
                batch_X = batch_X.to(self.device)
                batch_y = batch_y.to(self.device)
                
                optimizer.zero_grad()
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                
                train_loss += loss.item()
            
            train_loss /= len(train_loader)
            
            # 验证阶段
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for batch_X, batch_y in val_loader:
                    batch_X = batch_X.to(self.device)
                    batch_y = batch_y.to(self.device)
                    
                    outputs = model(batch_X)
                    loss = criterion(outputs, batch_y)
                    val_loss += loss.item()
            
            val_loss /= len(val_loader)
            
            # 记录当前学习率
            current_lr = optimizer.param_groups[0]['lr']
            
            train_losses.append(train_loss)
            val_losses.append(val_loss)
            learning_rates.append(current_lr)
            
            scheduler.step(val_loss)
            
            # 保存最佳模型
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_model_state = model.state_dict().copy()
                best_epoch = epoch + 1
            
            # 记录日志
            log_msg = f"Epoch [{epoch+1}/{epochs}], Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}, LR: {current_lr:.8f}"
            log_f.write(log_msg + "\n")
            
            if (epoch + 1) % 10 == 0:
                print(log_msg)
        
        # 加载最佳模型
        model.load_state_dict(best_model_state)
        
        # 记录训练总结
        log_f.write("\n" + "="*80 + "\n")
        log_f.write("训练总结\n")
        log_f.write(f"最佳验证损失: {best_val_loss:.6f} (Epoch {best_epoch})\n")
        log_f.write(f"最终训练损失: {train_losses[-1]:.6f}\n")
        log_f.write(f"最终验证损失: {val_losses[-1]:.6f}\n")
        log_f.close()
        
        # 保存训练历史
        history = {
            'train_losses': train_losses,
            'val_losses': val_losses,
            'learning_rates': learning_rates,
            'best_val_loss': best_val_loss,
            'best_epoch': best_epoch
        }
        
        # 保存训练历史到JSON（转换numpy类型为Python原生类型）
        history_file = os.path.join(log_dir, f'{model_name}_history.json')
        history_serializable = {
            'train_losses': [float(x) for x in history['train_losses']],
            'val_losses': [float(x) for x in history['val_losses']],
            'learning_rates': [float(x) for x in history['learning_rates']],
            'best_val_loss': float(history['best_val_loss']),
            'best_epoch': int(history['best_epoch'])
        }
        with open(history_file, 'w', encoding='utf-8') as f:
            json.dump(history_serializable, f, indent=4)
        
        # 绘制并保存训练曲线
        self.plot_training_curves(history, model_name, save_dir)
        
        print(f"{model_name} 训练完成，最佳验证损失: {best_val_loss:.6f} (Epoch {best_epoch})")
        print(f"训练日志已保存至: {log_file}")
        print(f"训练历史已保存至: {history_file}")
        
        return model, history
    
    def evaluate_model(self, model, test_loader, denormalize_params=None, model_name='model', save_dir='data/models'):
        """
        评估模型
        :param model: 模型实例
        :param test_loader: 测试数据加载器
        :param denormalize_params: 反归一化参数
        :param model_name: 模型名称
        :param save_dir: 保存目录
        :return: 评估指标字典
        """
        model.eval()
        predictions = []
        targets = []
        
        print(f"正在评估 {model_name} 模型...")
        
        with torch.no_grad():
            for batch_X, batch_y in test_loader:
                batch_X = batch_X.to(self.device)
                outputs = model(batch_X)
                
                predictions.append(outputs.cpu().numpy())
                targets.append(batch_y.numpy())
        
        predictions = np.concatenate(predictions, axis=0)
        targets = np.concatenate(targets, axis=0)
        
        # 反归一化（如果需要）
        if denormalize_params:
            if denormalize_params['method'] == 'min_max':
                predictions = predictions * (denormalize_params['max'] - denormalize_params['min']) + denormalize_params['min']
                targets = targets * (denormalize_params['max'] - denormalize_params['min']) + denormalize_params['min']
            else:
                predictions = predictions * denormalize_params['std'] + denormalize_params['mean']
                targets = targets * denormalize_params['std'] + denormalize_params['mean']
        
        # 计算评估指标
        mae = np.mean(np.abs(predictions - targets))
        rmse = np.sqrt(np.mean((predictions - targets) ** 2))
        mape = np.mean(np.abs((targets - predictions) / (targets + 1e-8))) * 100
        
        # R²计算
        ss_res = np.sum((targets - predictions) ** 2)
        ss_tot = np.sum((targets - np.mean(targets)) ** 2)
        r2 = 1 - (ss_res / (ss_tot + 1e-8))
        
        metrics = {
            'MAE': mae,
            'RMSE': rmse,
            'MAPE': mape,
            'R2': r2,
            'predictions': predictions,
            'targets': targets
        }
        
        # 保存评估结果到文件
        log_dir = os.path.join(save_dir, 'logs')
        os.makedirs(log_dir, exist_ok=True)
        eval_file = os.path.join(log_dir, f'{model_name}_evaluation.json')
        eval_data = {
            'MAE': float(mae),
            'RMSE': float(rmse),
            'MAPE': float(mape),
            'R2': float(r2),
            'evaluation_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        with open(eval_file, 'w', encoding='utf-8') as f:
            json.dump(eval_data, f, indent=4, ensure_ascii=False)
        
        print(f"{model_name} 评估完成，结果已保存至: {eval_file}")
        
        return metrics
    
    def compare_models(self, rnn_model, lstm_model, test_loader, denormalize_params=None, save_dir='data/models'):
        """
        对比RNN和LSTM模型性能
        :param rnn_model: RNN模型
        :param lstm_model: LSTM模型
        :param test_loader: 测试数据加载器
        :param denormalize_params: 反归一化参数
        :param save_dir: 保存目录
        :return: 对比结果字典
        """
        print("\n开始模型性能对比...")
        
        # 评估RNN模型
        print("评估RNN模型...")
        rnn_metrics = self.evaluate_model(rnn_model, test_loader, denormalize_params, 'RNN', save_dir)
        
        # 评估LSTM模型
        print("评估LSTM模型...")
        lstm_metrics = self.evaluate_model(lstm_model, test_loader, denormalize_params, 'LSTM', save_dir)
        
        # 对比结果（转换为Python原生类型）
        comparison = {
            'RNN': {
                'MAE': float(rnn_metrics['MAE']),
                'RMSE': float(rnn_metrics['RMSE']),
                'MAPE': float(rnn_metrics['MAPE']),
                'R2': float(rnn_metrics['R2'])
            },
            'LSTM': {
                'MAE': float(lstm_metrics['MAE']),
                'RMSE': float(lstm_metrics['RMSE']),
                'MAPE': float(lstm_metrics['MAPE']),
                'R2': float(lstm_metrics['R2'])
            }
        }
        
        # 计算改进百分比
        improvement = {}
        for metric in ['MAE', 'RMSE', 'MAPE']:
            improvement[metric] = float(((rnn_metrics[metric] - lstm_metrics[metric]) / rnn_metrics[metric]) * 100)
        
        improvement['R2'] = float(((lstm_metrics['R2'] - rnn_metrics['R2']) / (rnn_metrics['R2'] + 1e-8)) * 100)
        
        comparison['Improvement'] = improvement
        
        # 打印对比结果
        print("\n" + "="*60)
        print("模型性能对比结果")
        print("="*60)
        print(f"{'指标':<10} {'RNN':<15} {'LSTM':<15} {'改进(%)':<15}")
        print("-"*60)
        print(f"{'MAE':<10} {rnn_metrics['MAE']:<15.6f} {lstm_metrics['MAE']:<15.6f} {improvement['MAE']:<15.2f}")
        print(f"{'RMSE':<10} {rnn_metrics['RMSE']:<15.6f} {lstm_metrics['RMSE']:<15.6f} {improvement['RMSE']:<15.2f}")
        print(f"{'MAPE':<10} {rnn_metrics['MAPE']:<15.6f} {lstm_metrics['MAPE']:<15.6f} {improvement['MAPE']:<15.2f}")
        print(f"{'R²':<10} {rnn_metrics['R2']:<15.6f} {lstm_metrics['R2']:<15.6f} {improvement['R2']:<15.2f}")
        print("="*60)
        
        # 保存对比结果
        os.makedirs(save_dir, exist_ok=True)
        comparison_file = os.path.join(save_dir, 'model_comparison.json')
        with open(comparison_file, 'w', encoding='utf-8') as f:
            json.dump(comparison, f, indent=4, ensure_ascii=False)
        print(f"\n对比结果已保存至: {comparison_file}")
        
        # 绘制对比图表
        self.plot_comparison(rnn_metrics, lstm_metrics, save_dir)
        
        return comparison
    
    def plot_training_curves(self, history, model_name, save_dir):
        """
        绘制并保存训练曲线
        :param history: 训练历史记录
        :param model_name: 模型名称
        :param save_dir: 保存目录
        """
        fig, axes = plt.subplots(2, 1, figsize=(12, 10))
        
        epochs = range(1, len(history['train_losses']) + 1)
        
        # 损失曲线
        ax1 = axes[0]
        ax1.plot(epochs, history['train_losses'], 'b-', label='训练损失', linewidth=2)
        ax1.plot(epochs, history['val_losses'], 'r-', label='验证损失', linewidth=2)
        ax1.axvline(x=history['best_epoch'], color='g', linestyle='--', label=f'最佳Epoch ({history["best_epoch"]})', alpha=0.7)
        ax1.set_xlabel('Epoch', fontsize=12)
        ax1.set_ylabel('损失值', fontsize=12)
        ax1.set_title(f'{model_name} 模型训练损失曲线', fontsize=14, fontweight='bold')
        ax1.legend(fontsize=10)
        ax1.grid(True, alpha=0.3)
        
        # 学习率曲线
        ax2 = axes[1]
        ax2.plot(epochs, history['learning_rates'], 'g-', label='学习率', linewidth=2)
        ax2.set_xlabel('Epoch', fontsize=12)
        ax2.set_ylabel('学习率', fontsize=12)
        ax2.set_title(f'{model_name} 模型学习率变化', fontsize=14, fontweight='bold')
        ax2.set_yscale('log')
        ax2.legend(fontsize=10)
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # 保存图表
        plot_dir = os.path.join(save_dir, 'plots')
        os.makedirs(plot_dir, exist_ok=True)
        plot_path = os.path.join(plot_dir, f'{model_name}_training_curves.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"训练曲线图已保存至: {plot_path}")
        plt.close()
    
    def plot_comparison(self, rnn_metrics, lstm_metrics, save_dir):
        """
        绘制模型对比图表
        :param rnn_metrics: RNN模型指标
        :param lstm_metrics: LSTM模型指标
        :param save_dir: 保存目录
        """
        plot_dir = os.path.join(save_dir, 'plots')
        os.makedirs(plot_dir, exist_ok=True)
        
        # 指标对比柱状图
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # 使用R2代替R²以避免字体问题
        metrics_names = ['MAE', 'RMSE', 'MAPE', 'R2']
        rnn_values = [rnn_metrics['MAE'], rnn_metrics['RMSE'], rnn_metrics['MAPE'], rnn_metrics['R2']]
        lstm_values = [lstm_metrics['MAE'], lstm_metrics['RMSE'], lstm_metrics['MAPE'], lstm_metrics['R2']]
        
        for idx, metric in enumerate(metrics_names):
            ax = axes[idx // 2, idx % 2]
            x = np.arange(1)
            width = 0.35
            
            ax.bar(x - width/2, rnn_values[idx], width, label='RNN', alpha=0.8, color='#ff6b6b')
            ax.bar(x + width/2, lstm_values[idx], width, label='LSTM', alpha=0.8, color='#4ecdc4')
            
            ax.set_ylabel('值', fontsize=11)
            ax.set_title(f'{metric} 对比', fontsize=12, fontweight='bold')
            ax.set_xticks(x)
            ax.set_xticklabels([''])
            ax.legend(fontsize=10)
            ax.grid(True, alpha=0.3, axis='y')
            
            # 添加数值标签
            ax.text(x - width/2, rnn_values[idx], f'{rnn_values[idx]:.4f}', 
                   ha='center', va='bottom', fontsize=9)
            ax.text(x + width/2, lstm_values[idx], f'{lstm_values[idx]:.4f}', 
                   ha='center', va='bottom', fontsize=9)
        
        plt.suptitle('RNN vs LSTM 模型性能指标对比', fontsize=14, fontweight='bold', y=0.995)
        plt.tight_layout()
        plot_path = os.path.join(plot_dir, 'metrics_comparison.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"指标对比图已保存至: {plot_path}")
        plt.close()
        
        # 预测结果对比图（取前100个样本）
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
        plt.rcParams['axes.unicode_minus'] = False
        
        sample_size = min(100, len(rnn_metrics['predictions']))
        indices = np.arange(sample_size)
        
        # RNN预测对比
        ax1 = axes[0]
        for i in range(min(3, rnn_metrics['predictions'].shape[1])):
            ax1.plot(indices, rnn_metrics['targets'][:sample_size, i], 'o-', 
                    label=f'真实值-步{i+1}', alpha=0.7, markersize=4, linewidth=1.5)
            ax1.plot(indices, rnn_metrics['predictions'][:sample_size, i], 's--', 
                    label=f'RNN预测-步{i+1}', alpha=0.7, markersize=4, linewidth=1.5)
        ax1.set_xlabel('样本索引', fontsize=11)
        ax1.set_ylabel('流量值', fontsize=11)
        ax1.set_title('RNN模型预测结果对比', fontsize=12, fontweight='bold')
        ax1.legend(fontsize=9)
        ax1.grid(True, alpha=0.3)
        
        # LSTM预测对比
        ax2 = axes[1]
        for i in range(min(3, lstm_metrics['predictions'].shape[1])):
            ax2.plot(indices, lstm_metrics['targets'][:sample_size, i], 'o-', 
                    label=f'真实值-步{i+1}', alpha=0.7, markersize=4, linewidth=1.5)
            ax2.plot(indices, lstm_metrics['predictions'][:sample_size, i], 's--', 
                    label=f'LSTM预测-步{i+1}', alpha=0.7, markersize=4, linewidth=1.5)
        ax2.set_xlabel('样本索引', fontsize=11)
        ax2.set_ylabel('流量值', fontsize=11)
        ax2.set_title('LSTM模型预测结果对比', fontsize=12, fontweight='bold')
        ax2.legend(fontsize=9)
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plot_path = os.path.join(plot_dir, 'prediction_comparison.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"预测对比图已保存至: {plot_path}")
        plt.close()
        
        # 散点图：预测值 vs 真实值
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
        plt.rcParams['axes.unicode_minus'] = False
        
        # RNN散点图
        ax1 = axes[0]
        rnn_pred_flat = rnn_metrics['predictions'].flatten()
        rnn_target_flat = rnn_metrics['targets'].flatten()
        ax1.scatter(rnn_target_flat, rnn_pred_flat, alpha=0.5, s=10, color='#ff6b6b')
        # 添加理想线（y=x）
        min_val = min(rnn_target_flat.min(), rnn_pred_flat.min())
        max_val = max(rnn_target_flat.max(), rnn_pred_flat.max())
        ax1.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='理想线 (y=x)')
        ax1.set_xlabel('真实值', fontsize=11)
        ax1.set_ylabel('预测值', fontsize=11)
        ax1.set_title(f'RNN模型: 预测值 vs 真实值 (R2={rnn_metrics["R2"]:.4f})', fontsize=12, fontweight='bold')
        ax1.legend(fontsize=9)
        ax1.grid(True, alpha=0.3)
        
        # LSTM散点图
        ax2 = axes[1]
        lstm_pred_flat = lstm_metrics['predictions'].flatten()
        lstm_target_flat = lstm_metrics['targets'].flatten()
        ax2.scatter(lstm_target_flat, lstm_pred_flat, alpha=0.5, s=10, color='#4ecdc4')
        # 添加理想线（y=x）
        min_val = min(lstm_target_flat.min(), lstm_pred_flat.min())
        max_val = max(lstm_target_flat.max(), lstm_pred_flat.max())
        ax2.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='理想线 (y=x)')
        ax2.set_xlabel('真实值', fontsize=11)
        ax2.set_ylabel('预测值', fontsize=11)
        ax2.set_title(f'LSTM模型: 预测值 vs 真实值 (R2={lstm_metrics["R2"]:.4f})', fontsize=12, fontweight='bold')
        ax2.legend(fontsize=9)
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plot_path = os.path.join(plot_dir, 'scatter_comparison.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"散点对比图已保存至: {plot_path}")
        plt.close()
        
        # 误差分布对比图
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
        plt.rcParams['axes.unicode_minus'] = False
        
        # RNN误差分布
        ax1 = axes[0]
        rnn_errors = (rnn_metrics['predictions'] - rnn_metrics['targets']).flatten()
        ax1.hist(rnn_errors, bins=50, alpha=0.7, color='#ff6b6b', edgecolor='black')
        ax1.axvline(x=0, color='r', linestyle='--', linewidth=2, label='零误差线')
        ax1.set_xlabel('预测误差', fontsize=11)
        ax1.set_ylabel('频数', fontsize=11)
        ax1.set_title(f'RNN模型误差分布 (MAE={rnn_metrics["MAE"]:.4f})', fontsize=12, fontweight='bold')
        ax1.legend(fontsize=9)
        ax1.grid(True, alpha=0.3, axis='y')
        
        # LSTM误差分布
        ax2 = axes[1]
        lstm_errors = (lstm_metrics['predictions'] - lstm_metrics['targets']).flatten()
        ax2.hist(lstm_errors, bins=50, alpha=0.7, color='#4ecdc4', edgecolor='black')
        ax2.axvline(x=0, color='r', linestyle='--', linewidth=2, label='零误差线')
        ax2.set_xlabel('预测误差', fontsize=11)
        ax2.set_ylabel('频数', fontsize=11)
        ax2.set_title(f'LSTM模型误差分布 (MAE={lstm_metrics["MAE"]:.4f})', fontsize=12, fontweight='bold')
        ax2.legend(fontsize=9)
        ax2.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plot_path = os.path.join(plot_dir, 'error_distribution.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"误差分布图已保存至: {plot_path}")
        plt.close()
    
    def save_model(self, model, model_path):
        """
        保存模型
        :param model: 模型实例
        :param model_path: 保存路径
        """
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        torch.save(model.state_dict(), model_path)
        print(f"模型已保存至: {model_path}")
    
    def load_model(self, model, model_path):
        """
        加载模型
        :param model: 模型实例
        :param model_path: 模型路径
        """
        model.load_state_dict(torch.load(model_path, map_location=self.device))
        model.eval()
        print(f"模型已加载: {model_path}")
        return model
