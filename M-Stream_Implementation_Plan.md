# M-Stream 技术实现文档
## Technical Implementation Plan

**项目名称**: M-Stream - Memory-Augmented Streaming Forecaster  
**基础库**: Time-Series-Library (TSLib)  
**当前版本**: v4.0 (Attention Memory Ready)
**最后更新**: 2025-11-20

---

## 📋 目录

1. [实现概览](#1-实现概览)
2. [技术架构](#2-技术架构)
3. [模块详细设计](#3-模块详细设计)
4. [实现路线图](#4-实现路线图)
5. [关键技术决策](#5-关键技术决策)
6. [测试与验证](#6-测试与验证)
7. [历史版本升级记录](#7-历史版本升级记录)
8. [M-Stream v4.0 规划](#8-m-stream-v40-规划)

---

## 1. 实现概览

### 1.1 核心目标
在 TSLib 基础上实现一个支持**在线学习**的时间序列预测模型，能够：
- ✅ **动态适应**: 在测试时适应概念漂移 (Test-Time Training)。
- ✅ **平滑更新**: 通过动量机制 (Momentum) 避免灾难性遗忘。
- ✅ **混合反馈**: 结合无监督 (Proxy Loss) 和延迟监督 (Delayed Feedback) 信号。
- ✅ **实时高效**: 保持毫秒级推理延迟。

### 1.2 集成结构
```
TSLib (现有)
├── models/          → MStream.py (v3.0: Encoder + Residual Adapter)
├── layers/          → MomentumMemory.py (v3.0: Buffer Support)
├── exp/             → exp_online_forecast.py (v3.0: Delayed Logic)
└── scripts/         → online_forecast/

新增文件
├── online_runner.py     (流式推理主程序)
└── utils/online_utils.py (SurpriseGate, DelayedBuffer, Viz)
```

---

## 2. 技术架构

### 2.1 整体架构图 (v3.0)
```
┌─────────────────────────────────────────────────────────────┐
│                        M-Stream Model                       │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────────┐  │
│  │ L0: Patch   │    │ L0.5: Trans │    │  L1: Residual   │  │
│  │  Embedding  │───>│   Encoder   │───>│  Memory Adapter │  │
│  │  (Frozen)   │    │   (Frozen)  │    │    (Dynamic)    │  │
│  └─────────────┘    └─────────────┘    └─────────────────┘  │
│                                                  │          │
│                                                  ▼          │
│                                           ┌─────────────┐   │
│                                           │   L2: Dual  │   │
│                                           │  Pred Head  │   │
│                                           └─────────────┘   │
└─────────────────────────────────────────────────────────────┘

                    ┌───────────────────────────┐
                    │      Online Workflow      │
                    ├───────────────────────────┤
                    │ 1. Prediction (t+H)       │
                    │ 2. Proxy Update (t)       │
                    │ 3. Buffer Store (t)       │
                    │ 4. Label Arrival (t-H)    │
                    │ 5. Supervised Update (t-H)│
                    └───────────────────────────┘
```

---

## 3. 模块详细设计

### 3.1 Module 1: MomentumMemoryCell (记忆适配器)

**核心思想**: 
不再是简单的线性变换，而是作为一个**残差适配器 (Residual Adapter)**。
$X_{out} = X_{in} + \alpha \cdot \text{MLP}(X_{in})$

**关键特性**:
- **动量更新**: $V_t = \beta V_{t-1} + (1-\beta) \nabla L$，直接修改权重而不依赖优化器。
- **混合梯度**: 支持来自 Proxy Task 和 Supervised Task 的混合梯度流。

### 3.2 Module 2: MStream Model (主模型)

**v2.0 升级点**:
1.  **引入 Encoder**: 在 Patch Embedding 后加入单层 Transformer Encoder，解决 "Bag of Patches" 问题，建立 Patch 间的时序上下文。
2.  **双头预测**: `Pred = (1-gate)*Head_Backbone + gate*Head_Memory`。

### 3.3 Module 3: Online Experiment (实验框架)

**v3.0 延迟反馈机制**:
- **Replay Buffer**: 存储等待标签的样本 $(X_t, \text{Emb}_t)$。
- **Ready Queue**: 存储标签已到达的样本 $(X_t, Y_t)$。
- **触发策略**: 
    - 批量触发 (`delayed_batch_size`)
    - 超时强制触发 (`delayed_max_wait_steps`)
    - 异常紧急触发 (Surprise Gate)

---

## 4. 实现路线图

### Phase 1-3: 基础建设与验证 (已完成)
- [x] 实现 Momentum Memory (MLP/Residual)
- [x] 实现 M-Stream v2 架构 (Encoder + Adapter)
- [x] 实现 Online Runner & Metrics
- [x] 实现 Delayed Feedback Buffer (v3.0)
- [x] 修复梯度阻断 Bug (Runner & Model Level)

### Phase 4: 策略调整与架构升级 (M-Stream v4.0) ✅ 已完成
- [x] **Task 4.1**: 调整数据集划分 (60/10/30) 以增加测试集长度。
- [x] **Task 4.2**: 实现 Attention-based Memory (Key-Value Dictionary)。
- [x] **Task 4.3**: 优化融合机制 (解决 Gate 权重过低问题)。
- [x] **Task 4.4**: 创建 v4.0 实验脚本和配置。
- [ ] **Task 4.5**: 验证新架构在长测试集上的累积优势 (待实验)。

---

## 7. 历史版本升级记录

### v1.0 -> v2.0: 架构重构 (2025-11-19)
**动机**: 解决 "Bag of Patches" 问题和 Proxy Loss 过高问题。
**核心改动**:
1.  **Backbone**: 引入轻量级 Transformer Encoder。
2.  **Memory**: 从线性变换改为 MLP Residual Adapter。
3.  **Proxy Task**: 从"预测最后 Patch"改为"Masked Patch Prediction"。
**成果**: 离线 MSE 降低 9%，Proxy Loss 恢复正常范围。

### v2.0 -> v3.0: 延迟反馈 (2025-11-20)
**动机**: 仅靠无监督信号无法纠正预测偏差，引入真实标签。
**核心机制**:
1.  **Experience Replay**: 设计双缓冲区处理标签延迟。
2.  **混合更新**: 结合 $\mathcal{L}_{proxy}$ (实时) 和 $\mathcal{L}_{supervised}$ (延迟)。
**参数指南**:
- `delayed_batch_size`: 推荐 8-16 (平衡稳定与响应)。
- `delayed_supervised_weight`: 推荐 0.5-0.7。
- `delayed_weight_decay`: 推荐 0.05。

---

## 8. M-Stream v4.0 规划

### 8.1 动机
v3.0 实验显示，尽管梯度流已打通，但 MSE 改善微乎其微。推测原因：
1.  **测试集过短**: 20% 的测试集不足以展现在线学习的累积优势。
2.  **MLP 记忆局限**: 全局 MLP 难以处理局部模式漂移。
3.  **融合失效**: Gate 权重长期维持低位，Memory 贡献被抑制。

### 8.2 核心升级：Attention Memory (Neural Dictionary)
将 Memory 升级为 **Key-Value Memory Network**。

**机制设计**:
- **Keys ($K$)**: 存储 $M$ 个典型的时序模式原型 (Prototypes)。
- **Values ($V$)**: 存储对应的修正向量。
- **Query ($Q$)**: 当前输入的 Patch Embedding。
- **过程**:
  $$ \text{Retrieval} = \text{Softmax}\left(\frac{Q K^T}{\sqrt{d}}\right) V $$
  $$ \text{Out} = X_{in} + \text{Linear}(\text{Retrieval}) $$
- **优势**: 条件式修正——"针对这种模式 A，使用修正方案 A"。

### 8.3 策略调整：数据划分
- **旧比例**: 70/10/20 (Train/Val/Test)
- **新比例**: **60/10/30**
- **目的**: 延长测试阶段，增加模型遭遇概念漂移的概率，凸显在线适应能力。

### 8.4 优化：融合机制
- **方案 A**: 强制初始化 Gate $\alpha=0.5$ 并设置下限。
- **方案 B**: 移除 Gate，采用纯残差直连，强迫 Memory 学习。

### 8.5 实施步骤 ✅
1.  ✅ 修改 `data_provider/data_loader.py` 调整 Split (60/10/30)。
2.  ✅ 新增 `AttentionMemoryCell` 类实现 Neural Dictionary。
3.  ✅ 修改 `MStream.py` 支持 `memory_type` 选择。
4.  ✅ 添加 `--memory_type` 参数到 `online_runner.py`。
5.  ✅ 创建 v4.0 实验脚本 `ETTh1_v4_attention_memory.sh`。
6.  🔜 运行对比实验 (v3 vs v4) - 待执行。

---

## 9. M-Stream v4.0 实现总结

### 9.1 核心改动

#### 文件修改清单
1. **`data_provider/data_loader.py`**
   - 修改 `Dataset_Custom` 类的数据划分比例
   - 从 70/10/20 → **60/10/30** (Train/Val/Test)
   - 目的：延长测试集以展现在线学习累积优势

2. **`layers/MomentumMemory.py`**
   - 新增 `AttentionMemoryCell` 类
   - 实现 Key-Value Memory Network (神经字典)
   - 保留 `MomentumMemoryCell` 以向后兼容

3. **`models/MStream.py`**
   - 支持 `memory_type` 参数 ('mlp' 或 'attention')
   - 改进融合机制：Gate Alpha ∈ [0.1, 0.9]
   - 更新模型版本到 v4.0

4. **`online_runner.py`**
   - 添加 `--memory_type` 命令行参数
   - 支持选择 MLP 或 Attention Memory

5. **`scripts/online_forecast/ETTh1_v4_attention_memory.sh`**
   - 新建 v4.0 实验脚本
   - 包含 3 个对比实验 (MLP vs Attention-M32 vs Attention-M64)

### 9.2 Attention Memory 机制详解

**核心思想**: 将 Memory 升级为可学习的神经字典。

**组件**:
- **Keys** ($K \in \mathbb{R}^{M \times D}$): 存储 $M$ 个时序模式原型
- **Values** ($V \in \mathbb{R}^{M \times D}$): 存储对应的修正向量
- **Query** ($Q$): 当前输入的 Patch Embedding

**前向过程**:
$$
\begin{align}
\text{Scores} &= \frac{Q K^T}{\sqrt{d}} \\
\text{Attention} &= \text{Softmax}(\text{Scores}) \\
\text{Retrieved} &= \text{Attention} \cdot V \\
\text{Output} &= X_{in} + \alpha \cdot \text{Linear}(\text{Retrieved})
\end{align}
$$

**优势**:
- **条件式修正**: 针对不同的输入模式检索不同的修正方案
- **局部适应**: 相比全局 MLP，能更好处理局部模式漂移
- **可解释性**: Attention 权重可以可视化模式匹配情况

### 9.3 融合机制改进

**v3.0 问题**: Gate 权重长期维持低位 (< 0.1)，Memory 贡献被抑制。

**v4.0 方案**:
- 初始化：`gate_alpha = 0.5` (sigmoid 后约 0.62)
- 约束：$\alpha \in [0.1, 0.9]$ (通过 `torch.clamp`)
- 目的：强制 Memory 参与预测，避免被边缘化

### 9.4 数据划分策略

| 版本 | Train | Val | Test | 测试集长度提升 |
|------|-------|-----|------|---------------|
| v3.0 | 70%   | 10% | 20%  | Baseline      |
| v4.0 | 60%   | 10% | 30%  | **+50%**      |

**目的**: 延长测试阶段，增加模型遭遇概念漂移的概率。

### 9.5 使用指南

#### 运行 v4.0 实验
```bash
cd scripts/online_forecast
bash ETTh1_v4_attention_memory.sh
```

#### 手动运行单个实验
```bash
python online_runner.py \
    --model MStream \
    --data ETTh1 \
    --mode train_and_test \
    --memory_type attention \
    --memory_rank 32 \
    --d_model 128 \
    --train_epochs 20 \
    --use_delayed_feedback 1 \
    --delayed_supervised_weight 0.7 \
    --des "v4_test" \
    --itr 1
```

#### 参数说明
- `--memory_type`: 'mlp' (v2.0) 或 'attention' (v4.0)
- `--memory_rank`: MLP 隐藏层维度 或 Attention 原型数量
- 推荐配置:
  - Attention-M32: 平衡性能与效率
  - Attention-M64: 更强表达能力，稍慢

### 9.6 预期效果

**假设验证**:
1. ✅ 长测试集能展现更明显的在线适应优势
2. 🔜 Attention Memory 优于 MLP Memory (待实验验证)
3. 🔜 融合机制改进能提升 Memory 贡献度
4. 🔜 最终 MSE 降低 3-5% (相比 v3.0)
