"""
Online Runner for M-Stream
在线学习主程序

用法:
1. 离线预训练 + 在线测试:
   python online_runner.py --model MStream --data ETTh1 --mode train_and_test

2. 只进行在线测试 (需要已有预训练模型):
   python online_runner.py --model MStream --data ETTh1 --mode test_only

3. 对比静态 vs 在线:
   python online_runner.py --model MStream --data ETTh1 --mode compare

4. 消融实验:
   python online_runner.py --model MStream --data ETTh1 --mode ablation

Author: AI Assistant & User
Date: 2025-11-19
"""

import argparse
import os
import torch
import random
import numpy as np
import sys
from datetime import datetime
from exp.exp_online_forecast import Exp_Online_Forecast
from utils.print_args import print_args


class Logger(object):
    """同时输出到终端和文件的日志类"""
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log = open(filename, 'w', encoding='utf-8')
    
    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()
    
    def flush(self):
        self.terminal.flush()
        self.log.flush()
    
    def close(self):
        self.log.close()


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='M-Stream Online Learning Runner')
    
    # ========== 基础配置 ==========
    # 任务名称 (默认为 long_term_forecast)
    parser.add_argument('--task_name', type=str, default='long_term_forecast',
                        help='task name')
    # 模型名称 (必须是 MStream)
    parser.add_argument('--model', type=str, default='MStream',
                        help='model name (should be MStream)')
    # 模型 ID (用于区分不同的实验和保存 Checkpoints)
    parser.add_argument('--model_id', type=str, default='MStream_ETTh1',
                        help='model id for saving')
    
    # ========== 运行模式 ==========
    # train_and_test: 离线预训练 + 在线测试 (完整流程)
    # test_only: 仅在线测试 (加载已有 Checkpoint)
    # compare: 对比静态 vs 在线学习
    # ablation: 运行消融实验 (不同动量、Surprise Gate 等)
    parser.add_argument('--mode', type=str, default='train_and_test',
                        choices=['train_and_test', 'test_only', 'compare', 'ablation', 'baseline'],
                        help='running mode')
    
    # ========== 数据配置 ==========
    # 数据集名称 (如 ETTh1, ETTm1)
    parser.add_argument('--data', type=str, default='weather', help='dataset type')
    # 数据集根目录
    parser.add_argument('--root_path', type=str, default='./dataset/', help='root path of data')
    # 数据文件名称
    parser.add_argument('--data_path', type=str, default='ETTm1.csv', help='data file')
    # 预测特征类型: M (多变量预测多变量), S (单变量预测单变量), MS (多变量预测单变量)
    parser.add_argument('--features', type=str, default='M',
                        help='forecasting task, options:[M, S, MS]')
    # 目标列名 (仅在 MS 任务中有用)
    parser.add_argument('--target', type=str, default='OT', help='target feature')
    # 时间特征频率: h (小时), t (分钟), s (秒), m (月), ...
    parser.add_argument('--freq', type=str, default='h', help='freq for time features')
    # 模型 Checkpoint 保存路径
    parser.add_argument('--checkpoints', type=str, default='./checkpoints/', 
                        help='location of model checkpoints')
    
    # ========== 预测任务配置 ==========
    # 输入序列长度 (Look-back Window)
    parser.add_argument('--seq_len', type=int, default=512, help='input sequence length')
    # 标签长度 (Decoder Start Token)
    parser.add_argument('--label_len', type=int, default=48, help='start token length')
    # 预测序列长度 (Forecast Horizon)
    parser.add_argument('--pred_len', type=int, default=96, help='prediction sequence length')
    
    # ========== M-Stream 模型参数 ==========
    # Encoder 输入特征维度
    parser.add_argument('--enc_in', type=int, default=7, help='encoder input size')
    # Decoder 输入特征维度
    parser.add_argument('--dec_in', type=int, default=7, help='decoder input size')
    # 输出特征维度
    parser.add_argument('--c_out', type=int, default=7, help='output size')
    # 模型隐藏层维度 (d_model)
    parser.add_argument('--d_model', type=int, default=256, help='dimension of model')
    # Dropout 比率
    parser.add_argument('--dropout', type=float, default=0.1, help='dropout')
    # 时间特征编码方式
    parser.add_argument('--embed', type=str, default='timeF', help='time features encoding')
    # 是否使用归一化 (RevIN)
    parser.add_argument('--use_norm', type=int, default=1, help='whether to use normalize')
    
    # Patch 参数 (将时间序列切分为 Patch)
    # Patch 长度
    parser.add_argument('--patch_len', type=int, default=16, help='patch length')
    # Patch 步长 (不重叠部分)
    parser.add_argument('--stride', type=int, default=8, help='stride for patching')
    
    # Memory 参数 (M-Stream 核心)
    # Memory 容量 (Rank 或 Prototypes 数量) - 推荐: 32
    parser.add_argument('--memory_rank', type=int, default=64, help='rank for low-rank memory or num prototypes')
    # Memory 类型: 'mlp' (v2.0 简单适配器) 或 'attention' (v4.0 键值对记忆)
    parser.add_argument('--memory_type', type=str, default='attention', 
                        choices=['mlp', 'attention'],
                        help='memory type: mlp (v2.0) or attention (v4.0/v5.0)')
    # 动量因子 (Beta) - 控制记忆更新的平滑度 (推荐 0.9)
    parser.add_argument('--momentum_beta', type=float, default=0.9, help='momentum factor')
    # 在线学习率 (TTT) - 控制适应速度 (推荐 0.001, 激进适应可用 0.01)
    parser.add_argument('--lr_ttt', type=float, default=0.001, help='learning rate for TTT')
    # 是否使用低秩分解 (仅针对 MLP Memory)
    parser.add_argument('--use_low_rank', type=int, default=1, help='use low-rank decomposition')
    
    # ========== 在线学习参数 ==========
    # Surprise Gate 阈值 (标准差倍数) - 超过此阈值才更新 Proxy Loss
    parser.add_argument('--surprise_thresh', type=float, default=3.0,
                        help='threshold for surprise gate (in std)')
    # 预热步数 (用于估计初始 Loss 分布)
    parser.add_argument('--warmup_steps', type=int, default=50,
                        help='warmup steps for surprise gate')
    # 是否启用 Surprise Gate
    parser.add_argument('--use_surprise_gate', type=int, default=1,
                        help='whether to use surprise gate')
    # 是否保存在线测试结果 (Metrics, CSV, Plots)
    parser.add_argument('--save_online_results', type=int, default=1,
                        help='whether to save online results')
    
    # ========== 延迟反馈参数 (Delayed Feedback - v5.0) ==========
    # 是否启用延迟反馈 (利用未来到达的真实标签进行监督更新)
    parser.add_argument('--use_delayed_feedback', type=int, default=1,
                        help='whether to use delayed feedback (supervised update)')
    # 延迟步数 (标签可用的最小间隔，默认等于 pred_len)
    parser.add_argument('--delayed_horizon', type=int, default=8,
                        help='steps to wait before supervised labels become available')
    # 延迟反馈的 Batch Size (积累多少个样本更新一次) - 推荐: 8
    parser.add_argument('--delayed_batch_size', type=int, default=8,
                        help='batch size for delayed feedback update')
    # 强制更新的最大等待步数 (防止长时间不更新)
    parser.add_argument('--delayed_max_wait_steps', type=int, default=5,
                        help='max wait steps before forced update')
    # 样本权重的时间衰减率 (越新的样本权重越大)
    parser.add_argument('--delayed_weight_decay', type=float, default=0.05,
                        help='time decay rate for sample weighting')
    # 监督损失的权重 (相对于 Proxy Loss) - 推荐: 0.7
    parser.add_argument('--delayed_supervised_weight', type=float, default=0.7,
                        help='weight for supervised loss (vs proxy loss)')
    
    # ========== v6.0: 辅助损失参数 ==========
    # Proxy Loss 权重 (用于离线训练时强化记忆学习)
    parser.add_argument('--lambda_proxy', type=float, default=0.0,
                        help='v6.0: weight for proxy loss during offline training (masked patch prediction)')
    # Orthogonal Loss 权重 (防止记忆键退化)
    parser.add_argument('--lambda_orth', type=float, default=0.0,
                        help='v6.0: weight for orthogonal loss during offline training (prevent mode collapse)')
    
    # ========== 在线策略与对比实验参数 ==========
    parser.add_argument('--online_strategy', type=str, default='proxy_delayed',
                        choices=['proxy', 'proxy_delayed', 'naive_ft', 'replay', 'refresh', 'static'],
                        help='online adaptation strategy')
    parser.add_argument('--baseline_strategies', type=str,
                        default='static,proxy,proxy_delayed,naive_ft,replay,refresh',
                        help='strategies to run when mode=baseline (comma separated)')
    parser.add_argument('--naive_ft_lr', type=float, default=1e-4,
                        help='learning rate for naive fine-tune strategy')
    parser.add_argument('--replay_buffer_size', type=int, default=256,
                        help='experience replay buffer capacity (steps)')
    parser.add_argument('--replay_sample_size', type=int, default=32,
                        help='mini-batch size sampled from replay buffer')
    parser.add_argument('--refresh_interval', type=int, default=200,
                        help='steps between offline refresh updates')
    parser.add_argument('--refresh_epochs', type=int, default=1,
                        help='epochs per offline refresh update')
    parser.add_argument('--refresh_sample_limit', type=int, default=256,
                        help='max samples retained for offline refresh')
    parser.add_argument('--checkpoint_setting', type=str, default=None,
                        help='existing checkpoint folder name to load weights from')
    
    # ========== 训练参数 (用于离线预训练) ==========
    # DataLoader 线程数
    parser.add_argument('--num_workers', type=int, default=0, help='data loader num workers')
    # 训练轮数
    parser.add_argument('--train_epochs', type=int, default=20, help='train epochs')
    # 训练 Batch Size
    parser.add_argument('--batch_size', type=int, default=32, help='batch size')
    # Early Stopping 耐心值
    parser.add_argument('--patience', type=int, default=5, help='early stopping patience')
    # 离线训练学习率
    parser.add_argument('--learning_rate', type=float, default=0.0001, help='optimizer learning rate')
    # 实验描述 (用于生成文件夹名)
    parser.add_argument('--des', type=str, default='online_test', help='exp description')
    # 损失函数
    parser.add_argument('--loss', type=str, default='MSE', help='loss function')
    # 学习率调整策略
    parser.add_argument('--lradj', type=str, default='type1', help='adjust learning rate')
    # 是否使用混合精度训练 (AMP)
    parser.add_argument('--use_amp', action='store_true', help='use automatic mixed precision', 
                        default=False)
    
    # ========== GPU 配置 ==========
    # 是否使用 GPU
    parser.add_argument('--use_gpu', type=bool, default=True, help='use gpu')
    # 指定 GPU ID
    parser.add_argument('--gpu', type=int, default=0, help='gpu')
    # GPU 类型 (cuda)
    parser.add_argument('--gpu_type', type=str, default='cuda', help='gpu type')
    # 是否使用多 GPU
    parser.add_argument('--use_multi_gpu', action='store_true', help='use multiple gpus', 
                        default=False)
    # 多 GPU 设备 ID 列表
    parser.add_argument('--devices', type=str, default='0,1', help='device ids')
    
    # ========== 其他 ==========
    # 实验次数 (用于多次运行取平均)
    parser.add_argument('--itr', type=int, default=1, help='experiments times')
    # 随机种子
    parser.add_argument('--seed', type=int, default=2021, help='random seed')
    
    # ========== 数据增强参数 (可选) ==========
    parser.add_argument('--augmentation_ratio', type=int, default=0, help="How many times to augment")
    parser.add_argument('--jitter', default=False, action="store_true", help="Jitter preset augmentation")
    parser.add_argument('--scaling', default=False, action="store_true", help="Scaling preset augmentation")
    parser.add_argument('--permutation', default=False, action="store_true",
                        help="Equal Length Permutation preset augmentation")
    parser.add_argument('--randompermutation', default=False, action="store_true",
                        help="Random Length Permutation preset augmentation")
    parser.add_argument('--magwarp', default=False, action="store_true", help="Magnitude warp preset augmentation")
    parser.add_argument('--timewarp', default=False, action="store_true", help="Time warp preset augmentation")
    parser.add_argument('--windowslice', default=False, action="store_true", help="Window slice preset augmentation")
    parser.add_argument('--windowwarp', default=False, action="store_true", help="Window warp preset augmentation")
    parser.add_argument('--rotation', default=False, action="store_true", help="Rotation preset augmentation")
    parser.add_argument('--spawner', default=False, action="store_true", help="SPAWNER preset augmentation")
    parser.add_argument('--dtwwarp', default=False, action="store_true", help="DTW warp preset augmentation")
    parser.add_argument('--shapedtwwarp', default=False, action="store_true", help="Shape DTW warp preset augmentation")
    parser.add_argument('--wdba', default=False, action="store_true", help="Weighted DBA preset augmentation")
    parser.add_argument('--discdtw', default=False, action="store_true",
                        help="Discrimitive DTW warp preset augmentation")
    parser.add_argument('--discsdtw', default=False, action="store_true",
                        help="Discrimitive shapeDTW warp preset augmentation")
    parser.add_argument('--extra_tag', type=str, default="", help="Anything extra")
    
    # ========== 其他任务参数 ==========
    parser.add_argument('--mask_rate', type=float, default=0.25, help='mask ratio for imputation')
    parser.add_argument('--anomaly_ratio', type=float, default=0.25, help='prior anomaly ratio')
    parser.add_argument('--use_dtw', type=bool, default=False, help='use dtw metric')
    
    # ========== Mamba 相关参数 (如果使用 Mamba 模型) ==========
    parser.add_argument('--expand', type=int, default=2, help='expansion factor for Mamba')
    parser.add_argument('--d_conv', type=int, default=4, help='conv kernel size for Mamba')
    
    # ========== 其他模型参数 ==========
    parser.add_argument('--channel_independence', type=int, default=1,
                        help='0: channel dependence 1: channel independence')
    parser.add_argument('--decomp_method', type=str, default='moving_avg',
                        help='method of series decomposition')
    parser.add_argument('--down_sampling_layers', type=int, default=0, help='num of down sampling layers')
    parser.add_argument('--down_sampling_window', type=int, default=1, help='down sampling window size')
    parser.add_argument('--down_sampling_method', type=str, default=None, help='down sampling method')
    parser.add_argument('--seg_len', type=int, default=96, help='segment length for SegRNN')
    parser.add_argument('--individual', action='store_true', default=False,
                        help='DLinear: a linear layer for each variate individually')
    
    args = parser.parse_args()
    
    # 自动设置 data_path
    if args.data in ['ETTh1', 'ETTh2', 'ETTm1', 'ETTm2']:
        args.data_path = f'{args.data}.csv'
    elif args.data in ['Synthetic_Drift_Recall', 'Synthetic_Drift_Recall_v1']:
        args.data_path = 'synthetic_drift_recall.csv'
        args.features = 'MS'
        args.target = 'label'
        args.enc_in = 5
        args.dec_in = 5
        args.c_out = 1
    
    # 转换布尔值
    args.use_norm = bool(args.use_norm)
    args.use_low_rank = bool(args.use_low_rank)
    args.use_surprise_gate = bool(args.use_surprise_gate)
    args.save_online_results = bool(args.save_online_results)
    args.use_delayed_feedback = bool(args.use_delayed_feedback)
    
    if args.delayed_horizon is None:
        args.delayed_horizon = args.pred_len
    
    args.baseline_strategies = [s.strip() for s in args.baseline_strategies.split(',') if s.strip()]
    if not args.baseline_strategies:
        args.baseline_strategies = ['static', 'proxy', 'proxy_delayed', 'naive_ft', 'replay', 'refresh']
    
    # 添加 print_args 需要的其他属性
    args.is_training = 1 if args.mode == 'train_and_test' else 0
    args.seasonal_patterns = 'Monthly'  # 默认值
    args.inverse = False  # 默认值
    args.top_k = 5  # 默认值
    args.num_kernels = 6  # 默认值
    args.n_heads = 8  # 默认值
    args.e_layers = 2  # 默认值
    args.d_layers = 1  # 默认值
    args.d_ff = 512  # 默认值
    args.moving_avg = 25  # 默认值
    args.factor = 1  # 默认值
    args.distil = True  # 默认值
    args.activation = 'gelu'  # 默认值
    args.p_hidden_dims = [128, 128]  # 默认值
    args.p_hidden_layers = 2  # 默认值
    
    return args


def set_seed(seed):
    """设置随机种子"""
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def get_setting_name(args):
    """生成实验设置名称"""
    # 基础设置
    base_setting = '{}_{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_mr{}_mb{}_lr{}'.format(
        args.task_name,
        args.model_id,
        args.data,
        args.features,
        args.seq_len,
        args.label_len,
        args.pred_len,
        args.d_model,
        args.memory_rank,
        args.momentum_beta,
        args.lr_ttt
    )
    
    # 添加延迟反馈标识
    if args.use_delayed_feedback:
        base_setting += '_df{}_w{}'.format(
            args.delayed_batch_size,
            args.delayed_supervised_weight
        )
    
    # 使用描述字段和 itr 作为唯一标识
    des_tag = args.des.replace(' ', '-')
    setting = f'{base_setting}_{des_tag}_{args.itr}'
    return setting


def main():
    """主函数"""
    # 1. 解析参数
    args = parse_args()
    
    # 2. 设置随机种子
    set_seed(args.seed)
    
    # 3. 设置设备
    if torch.cuda.is_available() and args.use_gpu:
        args.device = torch.device('cuda:{}'.format(args.gpu))
        print(f'✓ Using GPU: cuda:{args.gpu}')
    else:
        args.device = torch.device('cpu')
        print('✓ Using CPU')
    
    if args.use_gpu and args.use_multi_gpu:
        args.devices = args.devices.replace(' ', '')
        device_ids = args.devices.split(',')
        args.device_ids = [int(id_) for id_ in device_ids]
        args.gpu = args.device_ids[0]
    
    # 4. 打印参数
    print('\n' + '='*60)
    print('M-Stream Online Learning Runner')
    print('='*60)
    print_args(args)
    
    # 5. 生成实验设置名称
    setting = get_setting_name(args)
    print(f'\n✓ Experiment Setting: {setting}\n')
    
    # 6. 初始化实验
    exp = Exp_Online_Forecast(args)
    
    # 7. 根据模式执行不同的操作
    if args.mode == 'train_and_test':
        print('\n' + '='*60)
        print('Mode: Train (Offline) + Test (Online)')
        print('='*60)
        
        # 离线预训练
        print('\n[Step 1/2] Offline Training...')
        exp.train(setting)
        
        # 在线测试
        print('\n[Step 2/2] Online Testing...')
        exp.online_test(setting, load_checkpoint=True)
    
    elif args.mode == 'test_only':
        print('\n' + '='*60)
        print('Mode: Test Only (Online)')
        print('='*60)
        
        # 只进行在线测试
        exp.online_test(setting, load_checkpoint=True)
    
    elif args.mode == 'compare':
        print('\n' + '='*60)
        print('Mode: Compare Static vs Online')
        print('='*60)
        
        # 对比静态模型和在线学习模型
        exp.compare_static_vs_online(setting)
    
    elif args.mode == 'ablation':
        print('\n' + '='*60)
        print('Mode: Ablation Study')
        print('='*60)
        
        # 消融实验
        exp.ablation_study(setting)
    
    elif args.mode == 'baseline':
        print('\n' + '='*60)
        print('Mode: Baseline Comparison')
        print('='*60)
        
        exp.run_baselines(setting)
    
    print('\n' + '='*60)
    print('All tasks completed!')
    print('='*60 + '\n')


if __name__ == '__main__':
    # 创建日志目录
    log_dir = './logs'
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    
    # 重定向标准输出到文件
    log_file = os.path.join(log_dir, f'online_runner_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log')
    logger = Logger(log_file)
    sys.stdout = logger
    sys.stderr = logger
    
    try:
        main()
    finally:
        # 确保日志文件正确关闭
        logger.close()
