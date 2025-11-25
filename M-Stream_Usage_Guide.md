# M-Stream 使用指南

## 快速开始

### 1. 运行单元测试

首先测试核心模块是否正常工作：

```bash
python test_momentum_memory.py
```

预期输出：所有 8 个测试通过 ✓

### 2. 快速测试（推荐）

使用小规模配置快速验证整个流程：

```bash
# Windows (PowerShell)
python online_runner.py --model MStream --data ETTh1 --mode train_and_test --train_epochs 2 --batch_size 8 --d_model 64

# Linux/Mac
bash scripts/online_forecast/quick_test.sh
```

### 3. 完整测试

在 ETTh1 数据集上运行完整的在线学习实验：

```bash
# Linux/Mac
bash scripts/online_forecast/ETTh1.sh

# Windows (PowerShell) - 手动运行
python online_runner.py --model MStream --data ETTh1 --mode train_and_test
```

## 运行模式

M-Stream 支持 4 种运行模式：

### 模式 1: 训练 + 在线测试

```bash
python online_runner.py --model MStream --data ETTh1 --mode train_and_test
```

- 先进行离线预训练
- 然后进行在线测试（逐步推理 + 动量更新）

### 模式 2: 仅在线测试

```bash
python online_runner.py --model MStream --data ETTh1 --mode test_only
```

- 需要已有预训练模型
- 只进行在线测试

### 模式 3: 对比静态 vs 在线

```bash
python online_runner.py --model MStream --data ETTh1 --mode compare
```

- 对比静态模型（不更新）和在线学习模型的性能
- 展示在线学习的优势

### 模式 4: 消融实验

```bash
python online_runner.py --model MStream --data ETTh1 --mode ablation
```

- 测试不同动量因子 (β = 0.0, 0.5, 0.9, 0.95)
- 测试 Surprise Gate 的影响

## 关键参数

### 模型参数

- `--d_model`: 模型维度 (默认: 128)
- `--memory_rank`: 低秩分解的秩 (默认: 32)
- `--patch_len`: Patch 长度 (默认: 16)
- `--stride`: Patch 步长 (默认: 8)

### 在线学习参数

- `--momentum_beta`: 动量因子 (默认: 0.9)
- `--lr_ttt`: 测试时学习率 (默认: 0.001)
- `--surprise_thresh`: 惊奇度阈值 (默认: 3.0 倍标准差)
- `--warmup_steps`: 预热步数 (默认: 50)
- `--use_surprise_gate`: 是否使用惊奇度门控 (默认: 1)

### 训练参数

- `--train_epochs`: 训练轮数 (默认: 10)
- `--batch_size`: 批大小 (默认: 32)
- `--learning_rate`: 学习率 (默认: 0.0001)

## 输出结果

### 1. 控制台输出

```
============================================================
Online Learning Results Summary
============================================================

📊 Prediction Performance:
  MSE:  0.338000
  MAE:  0.412000
  RMSE: 0.581378

🔄 Update Statistics:
  Total Steps:    1000
  Total Updates:  873
  Total Anomalies: 127
  Update Rate:    87.30%
  Anomaly Rate:   12.70%
  Avg Proxy Loss: 0.012345

⏱️  Time Performance:
  Avg Inference Time: 45.23 ms/step
  Avg Update Time:    12.34 ms/step
  Avg Total Time:     57.57 ms/step
============================================================
```

### 2. 保存的文件

结果保存在 `./results/{setting}/` 目录下：

- `online_test_metrics.json`: 性能指标（JSON 格式）
- `online_test_trajectory.npz`: 完整轨迹数据（NumPy 格式）
- `online_test_visualization.png`: 可视化图表

### 3. 可视化图表

包含 3 个子图：
1. 预测误差随时间变化（MSE/MAE）
2. Proxy Loss 和更新状态
3. 时间性能

## 项目结构

```
tscl/
├── models/
│   └── MStream.py              # M-Stream 主模型
├── layers/
│   └── MomentumMemory.py       # 动量记忆模块
├── exp/
│   └── exp_online_forecast.py  # 在线实验框架
├── utils/
│   └── online_utils.py         # 在线学习工具
├── scripts/online_forecast/
│   ├── ETTh1.sh               # ETTh1 完整测试
│   └── quick_test.sh          # 快速测试
├── online_runner.py            # 主程序
├── test_momentum_memory.py     # 单元测试
└── M-Stream_Implementation_Plan.md  # 实现计划
```

## 常见问题

### Q1: 如何调整在线学习的激进程度？

调整 `--lr_ttt` 和 `--momentum_beta`：
- 更激进：增大 `lr_ttt`，减小 `beta`
- 更保守：减小 `lr_ttt`，增大 `beta`

### Q2: 如何处理更多异常数据？

调整 `--surprise_thresh`：
- 更严格（更多异常）：减小阈值（如 2.0）
- 更宽松（更少异常）：增大阈值（如 4.0）

### Q3: 如何减少内存占用？

调整 `--memory_rank` 和 `--d_model`：
- 减小 `memory_rank`（如 16）
- 减小 `d_model`（如 64）

### Q4: 如何加速训练？

- 增大 `--batch_size`
- 减少 `--train_epochs`
- 使用 GPU：`--use_gpu True --gpu 0`

## 性能基准

在 ETTh1 数据集上的预期性能：

| 配置 | MSE | MAE | 更新率 | 推理时间 |
|------|-----|-----|--------|----------|
| 静态模型 | 0.380 | 0.450 | 0% | 30ms |
| 在线学习 (β=0.9) | 0.340 | 0.410 | 87% | 50ms |
| 在线学习 (β=0.5) | 0.335 | 0.405 | 85% | 52ms |

## 下一步

1. ✅ 运行单元测试
2. ✅ 运行快速测试
3. ✅ 运行完整测试
4. 📊 分析结果
5. 🔧 调整超参数
6. 📝 撰写论文/报告

## 参考文献

- PatchTST: A Time Series is Worth 64 Words
- Test-Time Training (TTT): Adapting to Distribution Shift
- Non-stationary Transformers: Exploring the Stationarity in Time Series Forecasting

## 联系方式

如有问题，请查看 `M-Stream_Implementation_Plan.md` 或提交 Issue。
