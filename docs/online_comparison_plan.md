# 在线学习对比试验设计（M-Stream）

## 1. 目标与问题陈述
- **核心问题**：验证 M-Stream 在线学习框架在不同概念漂移场景下的鲁棒性，并量化它相对其他在线自适应策略的收益。
- **关键目标**：
  1. 比较“静态推理”“仅 Proxy 更新”“Proxy + Delayed Feedback”三种官方模式；
  2. 与常见在线学习基线（Naive Fine-tune、Experience Replay、在线重训练）进行公平对比；
  3. 分析门控（Surprise Gate）与记忆动量（Momentum β）对性能的影响；
  4. 汇报预测精度、适应速度、计算/内存开销等多维指标。

## 2. 数据与预处理
- **数据来源**：`dataset/` 目录中已有的 ETTh/ETTm、Synthetic_Drift_Recall、自定义 CSV。
- **加载逻辑**：沿用 `data_provider/data_factory.py` 与 `data_loader.py`，保持 60/10/30（或任务自定义）划分。
- **预处理**：使用 `StandardScaler` 与 `time_features`，禁用额外数据增强以避免干扰在线效果，除非专门研究数据增强。
- **漂移场景**：
  - 常规：ETTh1、ETTm1（季节性+弱漂移）；
  - 合成：`synthetic_drift_recall.csv`（强漂移、概念回忆）；
  - 自定义：用户提供的 `custom` CSV，用于验证泛化。

## 3. 模型与配置
- **统一基线**：`online_runner.py` + `model=MStream`。
- **固定设置**：`seq_len=96`, `label_len=48`, `pred_len∈{24,48,96}`, `d_model=128`, `memory_rank=32`, `momentum_beta=0.9`, `lr_ttt=1e-3`, `batch_size=32`, `surprise_thresh=3`, `warmup_steps=50`, `use_surprise_gate=True`（除非实验需要关闭）。
- **硬件**：单卡 24GB GPU；监控 `DelayedFeedbackBuffer` 在 GPU 上的缓存占用，必要时将样本转存 CPU。
- **新增 CLI 开关**：
  - `--delayed_horizon`：明确标签延迟步数（默认 `pred_len`），避免因 `batch_size` 造成错配；
  - `--online_strategy` ∈ `{proxy, proxy_delayed, naive_ft, replay, refresh, static}`：切换不同在线策略；
  - `--naive_ft_lr`、`--replay_buffer_size`、`--replay_sample_size`、`--refresh_interval`、`--refresh_epochs`、`--refresh_sample_limit`：分别控制新策略的学习率、缓冲区和刷新节奏；
  - `--baseline_strategies`（逗号分隔）：`mode=baseline` 时自动批量执行的策略顺序。
- **命名规则**：`setting = <base>_<des>_<itr>`，不再包含时间戳；训练与测试只要使用相同的 `--des` 与 `--itr`，即可定位同一套 checkpoint/结果目录。若需复用历史目录，可额外通过 `--checkpoint_setting <folder>` 指定。

## 4. 对比方法设计
| 组别 | 描述 | 实现要点 |
| --- | --- | --- |
| 静态推理 | 加载 checkpoint，禁用一切更新 | 调用 `exp.compare_static_vs_online` 中的静态分支，确保 `lr_ttt=0` 且关闭 Delayed Feedback |
| Proxy Online | 现有 `online_test`（Surprise Gate + Momentum Memory） | 使用默认参数，记录更新率与门控行为 |
| Proxy + Delayed Feedback | 现有 `_supervised_update` 分支 | 打开 `--use_delayed_feedback 1`，调参 `delayed_batch_size`, `delayed_supervised_weight` |
| Naive Fine-tune | 每步使用真实标签做一次 SGD（无记忆） | 复用模型 backbone，解冻最后若干层或增设 Adapter；不使用 Surprise Gate |
| Experience Replay | 建立滑动窗口 buffer + 小批量重放 | 可基于 `DelayedFeedbackBuffer` 改造，加入 FIFO 采样 + 真正监督更新 |
| 周期重训练 (Offline Refresh) | 每 ΔT 步累计数据重新训若干 epoch | 通过新增脚本在后台周期性调用 `exp.train`（warm start），作为上限对比 |

> 备注：Naive Fine-tune 与 Experience Replay 需要在 `Exp_Online_Forecast` 中新增开关，与 M-Stream 记忆更新互斥，确保消融清晰。

### 4.1 策略参数与模式
- `--mode test_only --online_strategy proxy`：默认的 Proxy + Momentum 更新；
- `--online_strategy proxy_delayed` 自动开启 `--use_delayed_feedback`，可配合 `--delayed_batch_size`、`--delayed_supervised_weight`；
- `--online_strategy static` 强制关闭 Surprise Gate 与所有在线更新；
- `--online_strategy naive_ft` 仅对 `head_memory` 做监督微调，可通过 `--naive_ft_lr` 调整步长；
- `--online_strategy replay` 启用经验回放，按 `--replay_buffer_size` 保持缓存、`--replay_sample_size` 采样训练；
- `--online_strategy refresh` 周期性触发离线小批训练，由 `--refresh_interval`、`--refresh_epochs`、`--refresh_sample_limit` 控制窗口；
- `--mode baseline` + `--baseline_strategies static,proxy,...`：一次性顺序跑完所列策略，结果统一写入 `results/<setting>_<strategy>/` 目录。

### 4.2 命令行示例
以下示例以 ETTh1、96-48-96 设定为例，其余公共参数（如 `--model_id`、`--checkpoints`）按需补充。首次在某个数据集上实验前，请先完成“离线预训练 + 在线测试”（或至少预训练）以生成基准 checkpoint：

0. **预训练（生成 checkpoint）**
   ```
   python online_runner.py --model MStream --data ETTh1 \
     --mode train_and_test --train_epochs 2 --des etth1_base
   ```
   该命令会在 `./checkpoints/<setting>/checkpoint.pth` 下保存模型，并输出一次完整的在线测试结果。只要后续命令沿用相同的 `--des etth1_base`（及 `--itr`），就会自动复用同一个 checkpoint；如需加载历史目录，再额外提供 `--checkpoint_setting <folder>`。

1. **静态推理**
   ```
   python online_runner.py --model MStream --data ETTh1 --mode test_only \
     --des etth1_base --online_strategy static --use_delayed_feedback 0
   ```
2. **Proxy Online（默认）**
   ```
   python online_runner.py --model MStream --data ETTh1 --mode test_only \
     --des etth1_base --online_strategy proxy
   ```
3. **Proxy + Delayed Feedback**
   ```
   python online_runner.py --model MStream --data ETTh1 --mode test_only \
     --des etth1_base --online_strategy proxy_delayed --delayed_horizon 48 \
     --delayed_batch_size 16 --delayed_max_wait_steps 32 \
     --delayed_supervised_weight 0.8
   ```
4. **Naive Fine-tune**
   ```
   python online_runner.py --model MStream --data ETTh1 --mode test_only \
     --des etth1_base --online_strategy naive_ft --naive_ft_lr 1e-4
   ```
5. **Experience Replay**
   ```
   python online_runner.py --model MStream --data ETTh1 --mode test_only \
     --des etth1_base --online_strategy replay \
     --replay_buffer_size 1024 --replay_sample_size 64
   ```
6. **周期重训练 (Refresh)**
   ```
   python online_runner.py --model MStream --data ETTh1 --mode test_only \
     --des etth1_base --online_strategy refresh --refresh_interval 64 \
     --refresh_epochs 3 --refresh_sample_limit 512
   ```
7. **批量基线运行**
   ```
   python online_runner.py --model MStream --data ETTh1 --mode baseline \
     --des etth1_base --baseline_strategies static,proxy,proxy_delayed,naive_ft,replay,refresh
   ```
> 如需复用历史 checkpoint 而非当前 `--des` 对应目录，可额外传入 `--checkpoint_setting <folder>`。

## 5. 评估指标
1. **预测误差**：MSE、MAE、RMSE（沿用 `OnlineMetrics`）。
2. **适应速率**：Proxy 更新率、监督更新率、门控拒绝占比。
3. **计算负载**：平均推理时间 / Proxy 更新时间 / 监督更新时间（毫秒）。
4. **内存开销**：GPU 显存占用、Delayed Buffer 大小。
5. **稳定性**：误差滚动均值/方差、门控曲线、漂移点前后对比。

## 6. 实验流程
1. **准备**：通过 `run.py` 或脚本预训练各数据集 checkpoint（统一随机种子，保存至 `checkpoints/`）。
2. **静态 vs 在线（官方）**：调用 `--mode compare` 输出基础对比。
3. **Proxy/Delayed 组合**：批量运行 `--mode test_only`，遍历下列设置：
   - Surprise Gate ∈ {关, 开}；
   - Momentum β ∈ {0, 0.5, 0.9, 0.95}；
   - Delayed Feedback 组合（Batch Size、Weight）。
4. **新增基线**：
   - 扩展 `Exp_Online_Forecast`，增加 `mode=baseline`，按表格逐一运行；
   - 记录日志到 `logs/online_runner_*.log`，保存结果到 `results/<setting>_<strategy>/`。
5. **漂移脚本**：编写 `scripts/online_forecast/*.sh`（或 `.ps1`）批量覆盖多数据集与超参。
6. **可视化与分析**：调用 `visualize_online_results_enhanced`、生成误差直方图、滚动指标、门控热力图；将关键对比整理进 `Experiment_Results_Comparison.md`。

## 7. 资源规划与运行顺序
- **顺序**：先在 ETTh1 验证流程 → 扩展到 ETTm1 → Synthetic Drift → 自定义数据。
- **时间预算**：每条曲线（10k 步）约 30~40 分钟；新增基线（Fine-tune / Replay）需额外时间。
- **监控**：在长序列实验中观察 `DelayedFeedbackBuffer` 的 `replay_buffer_size` 与 GPU 占用，必要时将缓存转移到 CPU 或缩小 `max_buffer_size`。

## 8. 交付物
- `results/<setting>_<strategy>/` 中的 JSON/CSV/图表；
- 对应日志与指标汇总表；
- 针对每个数据集输出一页总结（误差、更新率、时间、显存），便于写作/汇报。


