# 实验设计 I: 在线弹性权重巩固 (Online EWC)

## 1. 核心概念与动机

**Elastic Weight Consolidation (EWC)** 是一种经典的持续学习（Continual Learning）算法，源于神经科学中的“突触可塑性”理论。

在时间序列预测的在线学习场景中，我们面临的核心矛盾是：
* **新数据适应（Plasticity）**：模型需要更新参数以适应最新的分布（Concept Drift）。
* **旧知识保持（Stability）**：模型不能忘记长期存在的模式（如季节性、长期趋势），否则会导致性能震荡。

EWC 的核心思想是：**并非所有参数都同等重要**。
* 对于捕捉长期模式至关重要的参数，我们给予极高的“刚性”，限制其更新幅度。
* 对于不重要的参数，我们允许其自由变化以适应新数据。

## 2. 数学原理

在在线更新时，我们将损失函数修改为：

$$\mathcal{L}_{total}(\theta) = \mathcal{L}_{current}(\theta) + \frac{\lambda}{2} \sum_{i} F_i (\theta_i - \theta^*_{old})^2$$

其中：
* $\mathcal{L}_{current}$：当前窗口的预测误差（MSE）。
* $\lambda$：正则化强度（EWC Lambda），控制对遗忘的容忍度。
* $\theta^*_{old}$：上一阶段“巩固”下来的模型参数。
* $F_i$：**Fisher Information Matrix (FIM)** 的对角线元素。它近似表示了参数 $i$ 对历史数据的重要性（即参数 $i$ 的变动对历史 Loss 的影响程度）。

**流式适配 (Online Adaptation)**：
由于流式数据没有任务边界，我们采用 **滑动平均 (Moving Average)** 或 **周期性巩固 (Periodic Consolidation)** 的策略来更新 Fisher 矩阵，而不是针对每个任务计算一个新的。

## 3. EWC vs. M-Stream：对比分析维度

设计这个实验的目的是为了形成鲜明的对比（Ablation Study / Baseline Comparison）：

| 维度 | EWC (Baseline) | M-Stream (Ours) |
| :--- | :--- | :--- |
| **抗遗忘机制** | **软约束 (Soft Constraint)**：通过 Loss 惩罚项限制参数变化。 | **硬隔离 (Hard Isolation)**：冻结 Backbone，通过正交记忆模块存储新模式。 |
| **计算开销** | **高**：需要计算梯度的平方（Fisher Matrix），且需要存储一份旧参数副本。 | **低**：仅需前向传播和少量参数的动量更新。 |
| **适应灵活性** | **受限**：由 $\lambda$ 强行控制，容易出现 Under-fitting (太僵硬) 或 Catastrophic Forgetting (太灵活)。 | **灵活**：通过 Gate 机制动态决定依赖记忆还是骨干。 |
| **理论基础** | 贝叶斯框架 (Bayesian Approximation) | 互补学习系统理论 (CLS Theory, Hippocampus + Neocortex) |

## 4. 预期实验结果

通过对比，我们期望观察到：
1.  **M-Stream 的恢复速度更快**：当概念漂移发生时，EWC 由于正则项的拖累，适应可能会有滞后。
2.  **M-Stream 的计算效率更高**：EWC 的 Fisher 计算会显著降低 FPS (Frames Per Second)。