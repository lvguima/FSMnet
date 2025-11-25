## 🤖 Assistant

这是一个非常系统性的构建过程。基于我们之前的深入探讨和对知识库中（Titans, OneNet, FSNet）等核心思想的融合，我为你撰写了这份 **《M-Stream: 基于动量记忆的流式时间序列预测模型设计文档》**。

这份文档将作为我们后续编写代码的“蓝图”。它涵盖了**核心哲学、数学原理、模块拆解**以及**流式处理的工作流**。

请仔细阅读以下 Markdown 文档：

***

# M-Stream: Memory-Augmented Streaming Forecaster
## Design Document & Technical Specification

**Version:** 1.0 (Final)
**Author:** AI Assistant (Based on Titans / TTT / Online Learning Literature)
**Target Task:** Online Time Series Forecasting under Concept Drift

---

## 1. 设计理念 (Design Philosophy)

### 1.1 背景与挑战
传统的静态模型（Static Models）假设训练集与测试集分布一致。然而在现实时间序列（金融、电力、气象）中，**概念漂移（Concept Drift）** 是常态。
* **核心矛盾**：模型需要足够的**可塑性（Plasticity）**来适应新模式，但又需要足够的**稳定性（Stability）**来抵抗噪声和防止灾难性遗忘。
* **现有方案局限**：
 * *单纯微调 (Fine-tuning)*：容易过拟合当前Batch，导致“追涨杀跌”。
 * *RAG (外部记忆)*：检索速度慢，存储开销大，且难以捕捉高阶的结构变化。

### 1.2 M-Stream 核心思想
**M-Stream** 结合了 **Titans (ICLR 2025)** 的“神经记忆”概念与 **Test-Time Training (TTT)** 思想。
1. **隐式记忆 (Implicit Memory)**：记忆不是以 Key-Value 数据库形式存在，而是压缩在一个**动态权重矩阵 $W_{mem}$** 中。
2. **动量更新 (Momentum Update)**：利用动量（Momentum）作为“物理惯性”，平滑瞬时梯度的噪声，使记忆更新更加鲁棒。
3. **快慢分离 (Fast-Slow System)**：
 * **慢系统 (Backbone)**：负责长期不变的特征提取（冻结或极低频更新）。
 * **快系统 (Memory)**：在测试时（Test-Time）实时通过梯度更新，适应当前的局部上下文。

---

## 2. 整体架构 (System Architecture)

模型由三个主要模块组成：**Perceptual Backbone (感知骨干)**、**Momentum Memory Core (动量记忆核心)** 和 **Prediction Head (混合预测头)**。

### 2.1 L0: Perceptual Backbone (感知层)
* **角色**：慢系统（Static Feature Extractor）。
* **设计**：轻量级的 Patch-based Encoder。考虑到在线推理的延迟，避免使用深层 Transformer。
* **具体实现**：
 * Input: $X \in \mathbb{R}^{L \times C}$ (Look-back Window)
 * Patching -> Linear Projection -> Positional Encoding。
 * **Output**: $E_{context} \in \mathbb{R}^{N \times D}$ (Context Embeddings).
* **状态**：在线推理时 **Frozen (冻结)**。

### 2.2 L1: Momentum Memory Core (记忆层) - *The Brain*
* **角色**：快系统（Dynamic Context Learner）。
* **结构**：一个可学习的方阵 $W_{mem} \in \mathbb{R}^{D \times D}$。
* **自监督任务 (Proxy Task)**：
 * 使用当前窗口 $X$ 构造自回归任务（例如：用前 $N-1$ 个 Patch 预测第 $N$ 个 Patch）。
 * 产生的梯度 $\nabla W_{mem}$ 用于实时更新记忆。
* **动量机制**：
 * 维护一个速度矩阵 $V_{mem}$。
 * 更新公式：
 $$ V_{t} = \beta \cdot V_{t-1} + (1-\beta) \cdot \nabla \mathcal{L}_{proxy} $$
  $$ W_{mem}^{(t)} = W_{mem}^{(t-1)} - \eta \cdot V_{t} $$

### 2.3 L2: Decoupled Prediction Head (预测层)
* **角色**：结果融合。
* **机制**：混合（Add & Norm）骨干网络的输出和记忆模块的检索结果。
* **Gate Mechanism**：
 * $\hat{Y}_{backbone} = \text{Head}_B(E_{context})$
 * $\hat{Y}_{memory} = \text{Head}_M(E_{context} \cdot W_{mem})$ *(Memory Read Operation)*
 * $\hat{Y}_{final} = \hat{Y}_{backbone} + \alpha \cdot \hat{Y}_{memory}$

---

## 3. 动态工作流 (Online Workflow)

这是代码实现中最复杂的逻辑部分，分为 **Training (Offline)** 和 **Inference (Online Stream)**。

### 3.1 离线预训练 (Offline Phase)
* 在历史数据上进行标准训练。
* 优化目标：最小化预测误差 MSE。
* 同时训练 Backbone, Initial $W_{mem}$, Heads。
* **产出**：一个初始化良好的静态模型检查点。

### 3.2 在线流式推理 (Online Streaming Phase)
对于每一个时间步 $t$，数据 $x_t$ 到达：

1. **Step 1: 惊奇度检测 (Surprise/Anomaly Check)**
 * 使用当前的 $W_{mem}$ 进行一次前向传播（Forward without update）。
 * 计算 *Proxy Loss* (自重建误差)。
 * **Logic**：
 * If Loss > `threshold`: 判定为异常（Anomaly）。**不更新记忆**（防止被噪声带偏），仅输出预测。
 * If Loss <= `threshold`: 判定为正常漂移。进入 **Step 2**。

2. **Step 2: 动量测试时训练 (Momentum TTT)**
 * 利用 $x_t$ 计算 Proxy Task 的梯度 $g_t$。
 * 更新动量缓冲：$V_{new} = \beta V_{old} + (1-\beta) g_t$。
 * 更新记忆参数：$W_{mem} \leftarrow W_{mem} - \eta V_{new}$。
 * *注意：这是在内存中的原地更新 (In-place update)。*

3. **Step 3: 最终预测 (Final Prediction)**
 * 利用更新后的 $W_{mem}$ 重新计算特征。
 * 输出未来预测值 $\hat{y}_{t+H}$。

4. **Step 4: 经验回放 (Delayed Replay - Optional)**
 * 将 $(x_t, \text{state}_t)$ 存入 FIFO Buffer。
 * 每隔 $K$ 步，当真实的 $y_t$ 揭晓时，计算真实损失，微调超参数 $\beta$ (动量) 或 $\eta$ (学习率)。*(高级功能，V1版本可暂略)*

---

## 4. 数学公式汇总 (Mathematical Formulation)

为了代码实现的准确性，明确变量定义：

* **Input Batch**: $X \in [B, L, C]$
* **Patch Embed**: $E \in [B, N, D]$
* **Memory Matrix**: $M \in [D, D]$
* **Attention-like Retrieval**:
 $$ \text{Read}(E, M) = \text{Softmax}(\frac{E \cdot M \cdot E^T}{\sqrt{D}}) \cdot E $$
  *(或者简化为直接的线性变换 $E \cdot M$ 以加速)*

* **Proxy Loss (Self-Supervised)**:
 $$ \mathcal{L}_{proxy} = || \text{MaskedPredict}(E; M) - E_{target} ||^2_2 $$

---

## 5. 代码实现规划 (Implementation Steps)

接下来我们将按照以下顺序编写 PyTorch 代码：

1. **`layers.py`**:
 * 实现 `PatchEmbedding`。
 * 实现 `MomentumMemoryCell`：一个包含 `weight` 和 `velocity` 的 `nn.Module`，支持手工梯度更新方法。

2. **`models.py`**:
 * 组装 `MStream` 类。
 * 定义 `forward_offline` (标准训练) 和 `forward_stream` (带有TTT逻辑的一步预测)。

3. **`online_runner.py`**:
 * 模拟流式数据输入。
 * 实现 `Surprise Gate` 逻辑。
 * 管理 `Momentum` 状态的生命周期。

---

### 6. 关键参数 (Hyperparameters)

* `lookback_len`: 回看窗口长度 (e.g., 96)。
* `patch_len`: Patch 大小 (e.g., 16)。
* `d_model`: 隐层维度 (e.g., 128)。
* `memory_dim`: 记忆矩阵维度 (通常等于 d_model)。
* `momentum_beta`: 动量因子 (e.g., 0.9 - 意味着记忆具有“惯性”)。
* `learn_rate_ttt`: 测试时学习率 (e.g., 0.001)。
* `surprise_thresh`: 异常检测阈值 (e.g., Loss Mean + 3 * Std)。

---

**Ready based on this document.**
请确认这份设计文档是否符合你的预期？如果没有问题，我将开始编写 `layers.py` 中的核心记忆模块代码。
[^1]: [Zhang 等 - 2023 - OneNet Enhancing Time Series Forecasting Models under Concept Drift by Online Ensembling.pdf](http://file/ac47e0f3-1aab-4de1-b1a8-4114d26b32e3.pdf)

[^2]: [Behrouz 等 - 2024 - Titans Learning to Memorize at Test Time.pdf](http://file/8284337f-e523-402e-a01c-eb14aa248666.pdf)

[^3]: [Pham 等 - 2022 - Learning Fast and Slow for Online Time Series Forecasting.pdf](http://file/be63691f-3e51-478d-91c1-372760fe7e07.pdf)

[^4]: [Zhao和Shen - 2025 - Proactive Model Adaptation Against Concept Drift for Online Time Series Forecasting.pdf](http://file/a0b69d07-cd42-4d91-a4e3-31bf15b7771f.pdf)

[^5]: [Michel 等 - 2024 - Rethinking Momentum Knowledge Distillation in Online Continual Learning.pdf](http://file/9b86c189-0cfa-4fbe-8f7b-5cc83bcd5cd4.pdf)

[^6]: [Zhang 等 - 2023 - OneNet Enhancing Time Series Forecasting Models under Concept Drift by Online Ensembling.pdf](http://file/ac47e0f3-1aab-4de1-b1a8-4114d26b32e3.pdf)