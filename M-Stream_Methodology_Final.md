# M-Stream Methodology: Orthogonal Memory-Augmented Streaming Forecaster

## 1. Introduction & Philosophy

M-Stream represents a paradigm shift in online time series forecasting, moving from "passive adaptation" to **"proactive dictionary learning"**. The core innovation lies in its **Orthogonal Attention Memory (OAM)**, which serves as an independent, global neural dictionary. Unlike traditional approaches that start with random or unconstrained memory states, M-Stream enforces strict orthogonality constraints during offline training. This ensures that the memory slots learn distinct, non-overlapping temporal prototypes (e.g., distinct trends, cycles, or shock patterns) *before* the online phase begins.

During online inference, the model utilizes a **Test-Time Training (TTT)** mechanism. However, instead of updating the entire network (which risks catastrophic forgetting) or adapting a generic buffer, M-Stream freezes its perception layers and only fine-tunes this pre-structured memory dictionary using a self-supervised proxy loss. This allows for rapid adaptation to concept drift while maintaining robustness against noise.

## 2. Model Architecture

The M-Stream architecture consists of four hierarchical layers:

### 2.1. Layer 0: Decomposition Backbone
To handle non-stationary data, the input series $X \in \mathbb{R}^{L \times C}$ is first decomposed into trend and seasonal components using a moving average block.
- **Trend**: Modeled by a linear projection, capturing long-term progression.
- **Seasonal**: Passed to subsequent layers for complex pattern matching.
$$X_{trend}, X_{seasonal} = \text{Decomp}(X)$$
$$Y_{backbone} = \text{Linear}_{trend}(X_{trend}) + \text{Linear}_{seasonal}(X_{seasonal})$$

### 2.2. Layer 1: Patch Encoder (Perception Layer)
The seasonal component is patched and encoded to extract high-level context vectors.
- **Patching**: $X_{seasonal}$ is divided into non-overlapping patches $P \in \mathbb{R}^{N \times D}$.
- **Encoder**: A Transformer-based encoder processes patches to generate context-aware queries $Q_{enc}$.
$$Q_{enc} = \text{Encoder}(\text{Patch}(X_{seasonal}))$$
*Note: This layer acts as the "eye" of the model and is frozen during the online phase to ensure consistent feature extraction.*

### 2.3. Layer 2: Orthogonal Attention Memory (Cognitive Layer)
This is the core component. It functions as a Key-Value Memory Network where parameters are independent of the input batch size.

- **Structure**:
    - **Keys ($M_{key} \in \mathbb{R}^{K \times D}$)**: $K$ global learnable prototypes representing typical temporal patterns.
    - **Values ($M_{value} \in \mathbb{R}^{K \times D}$)**: Corresponding correction vectors for each prototype.
- **Retrieval Mechanism (Cross-Attention)**:
    The encoder output $Q_{enc}$ retrieves relevant patterns from the dictionary.
    $$\text{Score} = \text{Softmax}\left(\frac{Q_{enc} \cdot M_{key}^T}{\sqrt{D}}\right)$$
    $$H_{mem} = \text{Score} \cdot M_{value}$$
- **Output**: The retrieved information is projected and added to the input via a gated residual connection.
    $$Y_{memory} = Q_{enc} + \alpha \cdot \text{Linear}_{out}(H_{mem})$$
    where $\alpha$ is a learnable gate initialized to a small value (e.g., sigmoid clamped).

### 2.4. Layer 3: Dynamic Gating & Fusion
A lightweight gating network determines the optimal balance between the stable backbone prediction and the memory-augmented correction based on the input context.
$$g = \text{Sigmoid}(\text{MLP}(\text{Pool}(Q_{enc})))$$
$$Y_{final} = (1-g) \cdot Y_{backbone} + g \cdot \text{Head}(Y_{memory})$$

## 3. Offline Training Strategy: The "Pre-Carving" Phase

The objective of offline training is not just minimizing forecast error but structurally forcing the memory slots to be diverse and meaningful.

### 3.1. Loss Function
The total loss $\mathcal{L}_{total}$ is a weighted sum of three components:
$$\mathcal{L}_{total} = \mathcal{L}_{MSE} + \lambda_1 \mathcal{L}_{proxy} + \lambda_2 \mathcal{L}_{orth}$$

1.  **Prediction Loss ($\mathcal{L}_{MSE}$)**: Standard supervised loss against ground truth.
2.  **Proxy Loss ($\mathcal{L}_{proxy}$)**: A self-supervised masked patch prediction task. Random patches are masked, and the memory must reconstruct them using context. This "warms up" the TTT mechanism for the online phase.
3.  **Orthogonal Loss ($\mathcal{L}_{orth}$)**: **(Novelty)**
    Enforces orthogonality among memory keys to prevent Mode Collapse (where multiple slots learn the same pattern).
    $$\mathcal{L}_{orth} = || \text{Norm}(M_{key}) \cdot \text{Norm}(M_{key})^T - I ||_F^2$$
    This forces the cosine similarity matrix of keys to approach the Identity matrix, ensuring each prototype covers a unique region of the feature space.

## 4. Online Inference: Test-Time Training (TTT)

During deployment, the model adapts to data streams in real-time without access to future ground truth.

### 4.1. Frozen Perception, Fluid Memory
- **Frozen**: The Decomposition Backbone and Patch Encoder are frozen. This stabilizes the feature space ($Q_{enc}$ distribution remains consistent).
- **Fluid**: Only $M_{key}$, $M_{value}$, and the output projection are updated.

### 4.2. The TTT Loop
For each incoming test instance $x_t$:
1.  **Forward Pass**: Generate prediction $\hat{y}_t$.
2.  **Self-Supervision**: Compute the Proxy Loss $\mathcal{L}_{proxy}$ on $x_t$ (Masked Patch Prediction).
3.  **Surprise Gate**:
    - Compute the "surprise score" (loss magnitude).
    - If score < threshold (adaptive), proceed to update.
    - If score > threshold, treat as anomaly/noise and skip update to protect memory integrity.
4.  **Momentum Update**:
    Update memory parameters $\theta_{mem}$ using gradient descent with momentum on $\mathcal{L}_{proxy}$.
    $$v_{t} = \beta v_{t-1} + (1-\beta) \nabla_{\theta} \mathcal{L}_{proxy}$$
    $$\theta_{t} = \theta_{t-1} - \eta v_{t}$$

## 5. Summary of Advantages

1.  **Diversity by Design**: The orthogonal constraint ensures the memory dictionary forms a complete basis set of temporal patterns during training, avoiding redundancy.
2.  **Rapid Adaptation**: Because the memory is "pre-carved" into distinct prototypes, online adaptation becomes a fast "lookup and fine-tune" operation rather than learning from scratch.
3.  **Stability-Plasticity Balance**: Freezing the backbone ensures stability (preventing catastrophic forgetting), while the orthogonal memory provides the necessary plasticity to handle concept drift.

