"""
Momentum Memory Cell for M-Stream (v4.0)
动量记忆单元 - 支持测试时训练(TTT)的核心模块

核心创新 (v4.0):
1. Attention-based Memory: Key-Value 神经字典存储时序模式
2. Residual Adapter: X_out = X_in + α * MLP(X_in) (向后兼容 v2.0)
3. 动量更新: V_t = β*V_{t-1} + (1-β)*∇L (平滑梯度噪声)
4. Masked Proxy Task: 随机 Mask Patch 进行上下文预测

版本历史:
- v1.0: 线性变换
- v2.0: MLP Adapter + 残差连接
- v4.0: Attention Memory (神经字典) + 改进融合机制

Author: AI Assistant & User
Date: 2025-11-20
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class AttentionMemoryCell(nn.Module):
    """
    注意力记忆单元 (v4.0: Neural Dictionary)
    
    使用 Key-Value Memory Network 存储和检索时序模式原型
    
    Args:
        d_model (int): 隐层维度
        num_prototypes (int): 记忆原型数量 (字典大小)
        momentum_beta (float): 动量因子，范围 [0, 1]
        lr_ttt (float): 测试时训练的学习率
        init_scale (float): 输出缩放因子初始化值
    """
    
    def __init__(
        self, 
        d_model: int,
        num_prototypes: int = 32,
        momentum_beta: float = 0.9,
        lr_ttt: float = 0.001,
        init_scale: float = 0.5  # v4.0: 更高的初始化值
    ):
        super(AttentionMemoryCell, self).__init__()
        
        self.d_model = d_model
        self.num_prototypes = num_prototypes
        self.beta = momentum_beta
        self.lr_ttt = lr_ttt
        
        # ========== v4.0: Key-Value Memory ==========
        # Keys: 存储时序模式原型 [M, D]
        self.memory_keys = nn.Parameter(
            torch.randn(num_prototypes, d_model) / math.sqrt(d_model)
        )
        
        # Values: 存储对应的修正向量 [M, D]
        self.memory_values = nn.Parameter(
            torch.randn(num_prototypes, d_model) / math.sqrt(d_model)
        )
        
        # 输出投影层
        self.output_proj = nn.Linear(d_model, d_model)
        
        # 残差缩放因子 (v4.0: 初始化为 0.5，设置下限为 0.1)
        self.alpha = nn.Parameter(torch.tensor(init_scale))
        
        # 动量缓冲
        self.register_buffer('velocities_initialized', torch.tensor(False))
        self.velocities = {}
        
        # 用于 Masked Proxy Loss 的预测头
        self.proxy_head = nn.Linear(d_model, d_model)
        
        # 统计信息
        self.register_buffer('update_count', torch.tensor(0))
        self.register_buffer('total_proxy_loss', torch.tensor(0.0))
    
    def _initialize_velocities(self):
        """延迟初始化动量缓冲"""
        if not self.velocities_initialized:
            # 为 Keys, Values, output_proj 初始化动量
            self.velocities['memory_keys'] = torch.zeros_like(self.memory_keys.data)
            self.velocities['memory_values'] = torch.zeros_like(self.memory_values.data)
            for name, param in self.output_proj.named_parameters():
                self.velocities[f'output_proj.{name}'] = torch.zeros_like(param.data)
            self.velocities_initialized = torch.tensor(True)
    
    def forward(self, x):
        """
        前向传播: Attention Memory 检索与残差修正
        
        v4.0 公式:
            Q = X_in
            Attention = Softmax(Q @ K^T / sqrt(d))
            Retrieved = Attention @ V
            X_out = X_in + α * OutputProj(Retrieved)
        
        Args:
            x: 输入特征 [B, N, D] 或 [B*C, N, D]
        
        Returns:
            out: 适配后的特征 [B, N, D]
        """
        B_N = x.shape[0]  # B 或 B*C
        N = x.shape[1]    # Patch 数量
        D = x.shape[2]    # d_model
        
        # 1. Query = Input
        query = x  # [B*C, N, D]
        
        # 2. Compute Attention Scores
        # [B*C, N, D] @ [D, M] -> [B*C, N, M]
        scores = torch.matmul(query, self.memory_keys.transpose(0, 1))
        scores = scores / math.sqrt(self.d_model)
        attn_weights = F.softmax(scores, dim=-1)  # [B*C, N, M]
        
        # 3. Retrieve from Values
        # [B*C, N, M] @ [M, D] -> [B*C, N, D]
        retrieved = torch.matmul(attn_weights, self.memory_values)
        
        # 4. Output Projection
        corrected = self.output_proj(retrieved)  # [B*C, N, D]
        
        # 5. Residual Connection with Gated Alpha (加入下限约束)
        alpha_clamped = torch.clamp(torch.sigmoid(self.alpha), min=0.1, max=0.9)
        out = x + alpha_clamped * corrected
        
        return out
    
    def compute_proxy_loss(self, x):
        """
        计算自监督代理任务损失 (v4.0: 继承 v2.0 的 Masked Patch Prediction)
        
        Args:
            x: 输入特征 [B, N, D]
        
        Returns:
            loss: 标量损失值
        """
        B, N, D = x.shape
        
        if N < 2:
            dummy_loss = (self.alpha * 0.0).sum()
            return dummy_loss
        
        # Masked Patch Prediction
        mask_idx = torch.randint(1, N-1, (B,), device=x.device)
        
        x_masked = x.clone()
        mask_tokens = torch.zeros(B, 1, D, device=x.device)
        
        for b in range(B):
            idx = mask_idx[b].item()
            x_masked[b, idx:idx+1, :] = mask_tokens[b]
        
        # 通过 Attention Memory 处理
        mem_out = self.forward(x_masked)
        
        # 提取预测
        pred_patches = []
        target_patches = []
        for b in range(B):
            idx = mask_idx[b].item()
            pred_patches.append(mem_out[b, idx:idx+1, :])
            target_patches.append(x[b, idx:idx+1, :])
        
        pred = torch.cat(pred_patches, dim=0)
        target = torch.cat(target_patches, dim=0)
        
        pred = self.proxy_head(pred)
        loss = F.mse_loss(pred, target)
        
        return loss
    
    def update_with_momentum(self, loss):
        """
        使用动量机制更新 Memory 参数
        
        v4.0: 更新 Keys, Values, OutputProj
        
        Args:
            loss: 代理任务的损失
        
        Returns:
            success: 是否成功更新
        """
        if not loss.requires_grad:
            return False
        
        try:
            self._initialize_velocities()
            
            # 收集需要更新的参数
            params_to_update = [
                self.memory_keys,
                self.memory_values,
            ] + list(self.output_proj.parameters())
            
            # 计算梯度
            grads = torch.autograd.grad(
                loss, 
                params_to_update, 
                retain_graph=False,
                create_graph=False,
                allow_unused=True
            )
            
            # 动量更新
            with torch.no_grad():
                # Update Keys
                if grads[0] is not None:
                    velocity = self.velocities['memory_keys']
                    velocity.mul_(self.beta).add_(grads[0], alpha=1-self.beta)
                    self.memory_keys.sub_(velocity, alpha=self.lr_ttt)
                
                # Update Values
                if grads[1] is not None:
                    velocity = self.velocities['memory_values']
                    velocity.mul_(self.beta).add_(grads[1], alpha=1-self.beta)
                    self.memory_values.sub_(velocity, alpha=self.lr_ttt)
                
                # Update OutputProj
                for i, (name, param) in enumerate(self.output_proj.named_parameters()):
                    grad = grads[2 + i]
                    if grad is not None:
                        velocity = self.velocities[f'output_proj.{name}']
                        velocity.mul_(self.beta).add_(grad, alpha=1-self.beta)
                        param.sub_(velocity, alpha=self.lr_ttt)
            
            # 更新统计
            with torch.no_grad():
                self.update_count += 1
                self.total_proxy_loss += loss.item()
            
            return True
            
        except Exception as e:
            return False
    
    def reset_momentum(self):
        """重置动量缓冲"""
        with torch.no_grad():
            for name in self.velocities:
                self.velocities[name].zero_()
    
    def compute_orthogonal_loss(self):
        """
        v6.0: 计算 Memory Keys 的正交性损失
        
        通过最小化归一化后的 Keys 相似度矩阵与单位矩阵的差异，
        强制不同的 Memory Slot 学习到不同的时序模式原型。
        
        公式:
            Keys_norm = Normalize(M_key, dim=1)
            Sim = Keys_norm @ Keys_norm^T
            L_orth = ||Sim - I||_F^2
        
        Returns:
            loss: 正交性损失（标量）
        """
        # 1. L2 归一化 Keys（每个 prototype 向量归一化到单位长度）
        keys_norm = F.normalize(self.memory_keys, p=2, dim=1)  # [M, D]
        
        # 2. 计算余弦相似度矩阵
        correlation = torch.matmul(keys_norm, keys_norm.t())  # [M, M]
        
        # 3. 目标是单位矩阵（对角线为 1，其余为 0）
        identity = torch.eye(self.num_prototypes, device=keys_norm.device)
        
        # 4. 计算 Frobenius 范数平方（MSE Loss）
        loss = F.mse_loss(correlation, identity)
        
        return loss
    
    def get_statistics(self):
        """获取统计信息"""
        stats = {
            'update_count': self.update_count.item(),
            'avg_proxy_loss': (self.total_proxy_loss / max(self.update_count, 1)).item(),
            'alpha': self.alpha.item(),
            'alpha_clamped': torch.clamp(torch.sigmoid(self.alpha), min=0.1, max=0.9).item(),
        }
        
        # 计算 Memory 参数的范数
        stats['keys_norm'] = torch.norm(self.memory_keys).item()
        stats['values_norm'] = torch.norm(self.memory_values).item()
        
        # v6.0: 添加正交性统计
        with torch.no_grad():
            keys_norm = F.normalize(self.memory_keys, p=2, dim=1)
            correlation = torch.matmul(keys_norm, keys_norm.t())
            # 计算非对角线元素的平均值（越接近 0 越好）
            mask = 1 - torch.eye(self.num_prototypes, device=correlation.device)
            off_diagonal = (correlation * mask).abs().sum() / (self.num_prototypes * (self.num_prototypes - 1))
            stats['keys_orthogonality'] = off_diagonal.item()
        
        return stats
    
    def extra_repr(self):
        """打印模块信息"""
        return (f'd_model={self.d_model}, num_prototypes={self.num_prototypes}, '
                f'beta={self.beta}, lr_ttt={self.lr_ttt}')


class MomentumMemoryCell(nn.Module):
    """
    动量记忆单元 (v2.0: Residual Adapter) - 向后兼容版本
    
    通过残差 MLP 进行动态特征适配，在测试时通过动量梯度下降更新
    
    Args:
        d_model (int): 隐层维度
        hidden_dim (int): MLP 隐藏层维度，默认为 d_model
        momentum_beta (float): 动量因子，范围 [0, 1]
        lr_ttt (float): 测试时训练的学习率
        init_scale (float): 残差缩放因子初始化值
    """
    
    def __init__(
        self, 
        d_model: int,
        hidden_dim: int = None,
        momentum_beta: float = 0.9,
        lr_ttt: float = 0.001,
        init_scale: float = 0.1
    ):
        super(MomentumMemoryCell, self).__init__()
        
        self.d_model = d_model
        self.hidden_dim = hidden_dim or d_model  # 默认与 d_model 相同
        self.beta = momentum_beta
        self.lr_ttt = lr_ttt
        
        # ========== v2.0: MLP Adapter ==========
        # 结构: Linear -> GELU -> Linear
        self.adapter = nn.Sequential(
            nn.Linear(d_model, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, d_model)
        )
        
        # 可学习的残差缩放因子 (初始化为较小的值，避免初期扰动过大)
        self.alpha = nn.Parameter(torch.tensor(init_scale))
        
        # 动量缓冲 (为 adapter 的每个参数维护动量)
        self.register_buffer('velocities_initialized', torch.tensor(False))
        self.velocities = {}
        
        # 用于 Masked Proxy Loss 的预测头
        self.proxy_head = nn.Linear(d_model, d_model)
        
        # 统计信息 (用于监控)
        self.register_buffer('update_count', torch.tensor(0))
        self.register_buffer('total_proxy_loss', torch.tensor(0.0))
    
    def _initialize_velocities(self):
        """延迟初始化动量缓冲 (在第一次更新时)"""
        if not self.velocities_initialized:
            for name, param in self.adapter.named_parameters():
                self.velocities[name] = torch.zeros_like(param.data)
            self.velocities_initialized = torch.tensor(True)
    
    def forward(self, x):
        """
        前向传播: 残差适配器
        
        v2.0 公式: X_out = X_in + α * Adapter(X_in)
        
        Args:
            x: 输入特征 [B, N, D] 或 [B*C, N, D]
               B: batch size, N: patch数量, D: d_model
        
        Returns:
            out: 适配后的特征 [B, N, D]
        """
        # 通过 MLP Adapter 处理
        adapted = self.adapter(x)  # [B, N, D]
        
        # 残差连接 + 可学习缩放
        out = x + self.alpha * adapted
        
        return out
    
    def compute_proxy_loss(self, x):
        """
        计算自监督代理任务损失 (v2.0: Masked Patch Prediction)
        
        策略: 随机 Mask 掉一个 Patch，用上下文预测它
        这个损失用于在测试时更新 Adapter 参数
        
        Args:
            x: 输入特征 [B, N, D]，来自 Encoder 输出
        
        Returns:
            loss: 标量损失值 (总是有梯度)
        """
        B, N, D = x.shape
        
        if N < 2:
            # 如果只有1个patch，返回零损失
            dummy_loss = (self.alpha * 0.0).sum()
            return dummy_loss
        
        # ========== v2.0: Masked Patch Prediction ==========
        # 随机选择一个位置进行 Mask (避免边界)
        mask_idx = torch.randint(1, N-1, (B,), device=x.device)  # [B]
        
        # 创建 Masked 输入
        x_masked = x.clone()
        mask_tokens = torch.zeros(B, 1, D, device=x.device)  # [B, 1, D]
        
        for b in range(B):
            idx = mask_idx[b].item()
            x_masked[b, idx:idx+1, :] = mask_tokens[b]
        
        # 通过 Adapter 处理 Masked 输入
        mem_out = self.forward(x_masked)  # [B, N, D]
        
        # 提取被 Mask 位置的预测
        pred_patches = []
        target_patches = []
        for b in range(B):
            idx = mask_idx[b].item()
            pred_patches.append(mem_out[b, idx:idx+1, :])  # [1, D]
            target_patches.append(x[b, idx:idx+1, :])      # [1, D]
        
        pred = torch.cat(pred_patches, dim=0)    # [B, D]
        target = torch.cat(target_patches, dim=0)  # [B, D]
        
        # 通过预测头
        pred = self.proxy_head(pred)  # [B, D]
        
        # 计算重建损失
        loss = F.mse_loss(pred, target)
        
        return loss
    
    def compute_orthogonal_loss(self):
        """
        v6.0 FIX: MLP Adapter 不需要正交约束（没有 Keys）
        
        为了与 AttentionMemoryCell 接口兼容，返回零损失
        
        Returns:
            loss: 零损失（标量）
        """
        return torch.tensor(0.0, device=self.alpha.device, requires_grad=False)
    
    def update_with_momentum(self, loss):
        """
        使用动量机制更新 Adapter 参数 (v2.0: 手动梯度下降)
        
        核心公式:
            V_t = β * V_{t-1} + (1-β) * ∇L
            θ_t = θ_{t-1} - η * V_t
        
        Args:
            loss: 代理任务的损失 (需要有梯度)
        
        Returns:
            success: 是否成功更新
        """
        # 检查 loss 是否有梯度
        if not loss.requires_grad:
            return False
        
        try:
            # 初始化动量缓冲 (第一次调用时)
            self._initialize_velocities()
            
            # 1. 计算梯度 (对 Adapter 的所有参数)
            adapter_params = list(self.adapter.parameters())
            grads = torch.autograd.grad(
                loss, 
                adapter_params, 
                retain_graph=False,
                create_graph=False,
                allow_unused=True
            )
            
            # 2. 动量更新
            with torch.no_grad():
                for (name, param), grad in zip(self.adapter.named_parameters(), grads):
                    if grad is None:
                        continue
                    
                    # 更新动量缓冲
                    velocity = self.velocities[name]
                    velocity.mul_(self.beta).add_(grad, alpha=1-self.beta)
                    
                    # 更新参数
                    param.sub_(velocity, alpha=self.lr_ttt)
            
            # 更新统计信息
            with torch.no_grad():
                self.update_count += 1
                self.total_proxy_loss += loss.item()
            
            return True
            
        except Exception as e:
            # 如果更新失败，返回 False 但不抛出异常
            # 这样可以避免中断整个在线测试流程
            return False
    
    def reset_momentum(self):
        """重置动量缓冲 (用于新任务或检测到分布突变时)"""
        with torch.no_grad():
            for name in self.velocities:
                self.velocities[name].zero_()
    
    def get_statistics(self):
        """获取统计信息 (v2.0: 用于监控和调试)"""
        stats = {
            'update_count': self.update_count.item(),
            'avg_proxy_loss': (self.total_proxy_loss / max(self.update_count, 1)).item(),
            'alpha': self.alpha.item(),
        }
        
        # 计算 Adapter 参数的范数
        adapter_norm = 0.0
        for param in self.adapter.parameters():
            adapter_norm += torch.norm(param).item() ** 2
        stats['adapter_norm'] = math.sqrt(adapter_norm)
        
        # 计算动量范数 (如果已初始化)
        if self.velocities_initialized:
            velocity_norm = 0.0
            for name in self.velocities:
                velocity_norm += torch.norm(self.velocities[name]).item() ** 2
            stats['velocity_norm'] = math.sqrt(velocity_norm)
        
        return stats
    
    def extra_repr(self):
        """打印模块信息"""
        return (f'd_model={self.d_model}, hidden_dim={self.hidden_dim}, '
                f'beta={self.beta}, lr_ttt={self.lr_ttt}')
