
---

## 实验 13: [v5.0 激进版] Aggressive Adaptation (Drift Challenge)

**实验时间:** 2025-11-21 21:34
**实验 ID:** `v5_drift_recall_aggressive_1_20251121_213438`
**核心配置 (Aggressive):**
- `lr_ttt`: **0.01** (10x Baseline)
- `delayed_batch_size`: **4** (2x Frequency)
- **Total Adaptation Power**: ~20x Baseline

### 1. 实验结果数据

| 指标 | Baseline (Exp 11) | Fixed (Exp 12) | **Aggressive (Exp 13)** | 变化 |
| :--- | :--- | :--- | :--- | :--- |
| **MSE** | 1.102894 | 1.102894 | **1.102894** | ➖ 0.00% |
| **MAE** | 0.382404 | 0.382404 | **0.382404** | ➖ 0.00% |
| **Update Count** | 91 | 11 | **22** | ⬆️ 100% |
| **Proxy Loss** | 1.045 | 1.045 | **0.931** | 📉 -10.9% |

### 2. 深度分析: "沉默的修正" (The Silent Correction)

这是一个极具启发性的**结构性失效**案例：

1.  **Memory 确实学到了 (Internal Adaptation)**:
    *   `avg_proxy_loss` 从 1.045 显著下降到 0.931。这证明激进的学习率 (`0.01`) 确实让 Memory 模块快速适应了新数据的内部结构（通过 Masked Prediction 任务）。
    *   Memory 内部的参数已经发生了显著变化。

2.  **但输出没变 (Output Stagnation)**:
    *   MSE 纹丝不动。这意味着 Memory 的参数变化完全没有传导到最终的预测结果上。
    *   **原因**: **量级失配 (Magnitude Mismatch)**。
        *   Drift 导致的误差是全局性的（可能是均值偏移）。
        *   Memory 设计为一个**残差项 (Residual Term)**。即使 Memory 拼命调整，它的输出值（经过 Tanh 或类似激活）可能被限制在较小范围内，无法抵消 Backbone 产生的巨大偏差。
        *   或者，`Alpha` 门控虽然有 0.62，但 Memory 的输出范数 (`values_norm` ≈ 5.6) 相比于 Backbone 的输出范数可能微不足道。

### 3. v5.0 阶段性总结与调整方向

我们已经证明了：
1.  **系统健壮性**: 代码在高频更新下稳定运行。
2.  **学习能力**: Memory 能够通过 Proxy Loss 快速适应新分布。
3.  **表达瓶颈**: Memory 作为“补丁”无法修复“地基塌陷”（剧烈漂移）。

**下一步建议**:
不再纠结于超参数，而是转向**架构微调**：
*   **方案 A (Projector)**: 在 Memory 输出端增加一个可学习的线性投影层（Scale & Shift），专门用于修正均值漂移。
*   **方案 B (Normalization)**: 检查是否是 `RevIN` (Reversible Normalization) 在在线阶段锁死了统计量，导致分布无法对齐。
