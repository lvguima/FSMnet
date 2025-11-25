# M-Stream v5.0 设计文档: 可解释性、动态融合与机制验证

**版本代号:** `v5.0_Drift_Recall`
**日期:** 2025-11-21
**核心目标:** 验证“记忆”机制的有效性，实现动态权重融合，增强 Backbone 鲁棒性，并建立完整的可视化分析体系。

---

## 第一部分：验证体系构建 - "Drift-Recall" 合成数据集

为了彻底验证 Memory 是否真的在“记忆”旧模式，而非仅仅是靠 SGD 快速“适应”新模式，我们需要构建一个包含**周期性漂移 (Recurring Drift)** 的数据集。

### 1. 数据集设计逻辑
我们需要生成一个由基础波形叠加多种干扰模式组成的时间序列。

*   **名称:** `Synthetic_Drift_Recall_v1`
*   **数据构成:** $X_t = S_t + T_t + P_t + N_t$
    *   $S_t$ (Seasonality): 基础正弦波组合（模拟正常日夜规律）。
    *   $T_t$ (Trend): 缓慢变化的线性趋势。
    *   $N_t$ (Noise): 高斯白噪声。
    *   **$P_t$ (Pattern - 核心):** 注入的特殊模式事件。

### 2. 模式注入策略 (The "Pattern Injection")
我们在时间轴上通过状态机注入不同的模式，模拟概念漂移的发生和重现：

| 阶段 | 模式类型 | 描述 | 预期模型行为 |
| :--- | :--- | :--- | :--- |
| **Train** | **Pattern A** | 正常波形 | 学习基础 Backbone 参数 |
| **Train** | **Pattern B** | **突变模式 1** (e.g., 频率翻倍 + 振幅衰减) | Memory 首次记录该模式 (Write) |
| **Train** | **Pattern A** | 回归正常 | Memory 保持静默或记录正常模式 |
| **Test** | **Pattern A** | 正常波形 | 基准测试 |
| **Test** | **Pattern C** | **全新漂移** (e.g., 向上阶跃) | 测试**快速适应能力** (SGD/Update) |
| **Test** | **Pattern B** | **模式 1 重现** | 测试**记忆召回能力** (Memory Retrieval) |

**关键验证指标:**
如果 Memory 有效，**Test 阶段 Pattern B 的初始 Loss 应显著低于 Train 阶段 Pattern B 的 Loss**。这意味着模型“认出了”这个老对手，直接调用了存储的 Key/Value，而不是重新学习。

---

## 第二部分：核心架构升级 - 动态门控 (Dynamic Gating)

目前的 Gate $\alpha$ 是一个静态可学习标量（全局共享）。这假设了“历史记忆的重要性在任何时刻都是一样的”，这不符合现实。v5.0 将引入 **Input-Dependent Gating Network**。

### 实现构思
让模型根据当前的输入特征（Input Context），以此决定是相信 Backbone（守旧）还是相信 Memory（求变）。

*   **公式变化:**
    *   **v4.0:** $\hat{Y} = (1 - \alpha) \cdot Y_{backbone} + \alpha \cdot Y_{memory}$
    *   **v5.0:**
        $$g_t = \sigma(W_{gate} \cdot \text{Query}_t + b_{gate})$$
        $$\hat{Y}_t = (1 - g_t) \cdot Y_{backbone} + g_t \cdot Y_{memory}$$
*   **输入来源:** 使用 Attention Memory 中的 `Query` 向量（即经过 Embedding 的当前输入特征）作为 Gate 的输入。
*   **正则化:** 为了防止 Gate 饱和（永远全 0 或全 1），可以给 $g_t$ 加一个稀疏正则项，或者限制其范围在 $[0.1, 0.9]$。

**预期效果:** 在数据平稳期，Gate 自动趋向 0（依赖 Backbone，省力）；在突变期，Gate 自动趋向 1（依赖 Memory，修正）。

---

## 第三部分：Backbone 改进 - 分解与频率增强

目前的 Backbone 过于简单（隐含的 MLP/Linear）。为了让 Memory 专注于处理“非平稳残差”，Backbone 应该由一个能够很好处理“平稳趋势”的结构担任。

### 1. 引入序列分解 (Series Decomposition)
借鉴 DLinear/Autoformer 的思想，显式地将输入分解为 **趋势项 (Trend)** 和 **季节项 (Seasonal)**。

*   **结构:**
    *   `Trend_Branch`: 简单的移动平均 (Moving Average) + Linear。负责拟合 $T_t$。
    *   `Seasonal_Branch`: 原始序列减去 Trend + Linear (或 Fourier)。负责拟合 $S_t$。
    *   `Backbone_Out` = `Trend_Out` + `Seasonal_Out`。
*   **M-Stream 的角色:**
    M-Stream 将学习 `Target - Backbone_Out`。
    *   这使得 Memory 不需要去记简单的正弦波或直线趋势，而是**专门记忆那些 Backbone 无法分解的突变 (Pattern B/C)**。这将极大地提升 Memory 的利用率。

### 2. 频率域增强 (可选)
如果简单的 Linear 无法捕捉复杂周期，可以在 Backbone 中加入轻量级的 Fourier Transform (FFT)，提取频域特征。但为了保持速度，v5.0 建议先从**序列分解**入手。

---

## 第四部分：可解释性系统 - 记忆可视化 (Memory Viz)

为了打开黑盒，我们需要在 Online Testing 过程中实时导出 Memory 的内部状态。

### 1. 需要监控的 Tensor
我们需要修改 `forward` 和 `update` 函数，记录以下数据（保存为 `.npy` 或 TensorBoard）：

1.  **Memory Heatmap (Key Utilization):**
    *   记录每个 Time Step，Attention 权重分布。
    *   *目的:* 看模型是否总是访问同一个 Key（Mode Collapse），还是根据不同模式访问不同区域。
2.  **Gate Value Curve ($g_t$):**
    *   记录 $g_t$ 随时间的变化。
    *   *目的:* 验证 $g_t$ 是否在漂移发生时自动升高。
3.  **Value Norm:**
    *   记录 Retrieve 到的 Value 的模长。
    *   *目的:* 看 Memory 修正的幅度大小。
4.  **Key-Query Similarity:**
    *   记录当前 Input 与 Memory 中最相似 Key 的距离。
    *   *目的:* 如果距离很远，说明遇到了全新模式（Anomaly）；如果距离很近，说明是已知模式（Recall）。这本身就是一个天然的**异常检测指标**。

---

## 第五部分：执行路线图 (Implementation Plan)

1.  **Step 1: 数据工厂 (Data Factory)**
    *   创建 `dataset/synthetic_generator.py`。
    *   实现“Drift-Recall”生成逻辑，并生成 CSV 文件。
    *   编写一个可视化脚本，画出生成的波形，确认 Pattern B 的出现和重现位置。

2.  **Step 2: 模型升级 (Model Upgrade)**
    *   修改 `MStream` 类，增加 `DynamicGate` 子模块。
    *   重构 `Backbone`，实现 `DecompositionBackbone` (Trend + Seasonal)。

3.  **Step 3: 可视化埋点 (Instrumentation)**
    *   在 `online_runner.py` 和 `model.py` 中添加 `debug_info` 字典返回机制。
    *   收集 Attention Weights 和 Gate Values。

4.  **Step 4: 实验验证 (Experiment)**
    *   **实验 A:** 在合成数据集上跑 v5.0，观察 Test 阶段 Pattern B 的 Loss 是否低于 Pattern C。
    *   **实验 B:** 绘制 Gate Value 曲线，看它是否在 Pattern B/C 出现时跳变。
    *   **实验 C:** 导出 Attention Heatmap。

