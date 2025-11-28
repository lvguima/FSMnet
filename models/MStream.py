"""
M-Stream: Memory-Augmented Streaming Forecaster (v5.0)
基于动量记忆的在线学习时间序列预测模型

核心架构 (v5.0):
    L0: Decomposition Backbone (Trend + Seasonal) - 负责平稳成分
    L1: Patch Encoder (冻结) - 提取残差/Seasonal特征
    L2: Attention Memory (动态) - 神经字典式在线适配
    L3: Dynamic Gating (融合) - 基于输入特征动态决定记忆权重

版本历史:
- v1.0: 基础 Patch + Linear Memory
- v2.0: + Encoder + MLP Residual Adapter
- v4.0: + Attention Memory (Neural Dictionary) + 改进融合机制
- v5.0: + Decomposition + Dynamic Gating + Drift-Recall Verification

Author: AI Assistant & User
Date: 2025-11-21
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from layers.Embed import PatchEmbedding
from layers.MomentumMemory import MomentumMemoryCell, AttentionMemoryCell
from layers.Transformer_EncDec import Encoder, EncoderLayer
from layers.SelfAttention_Family import FullAttention, AttentionLayer
from layers.Autoformer_EncDec import series_decomp


class DynamicGate(nn.Module):
    """
    v5.0: Input-Dependent Dynamic Gating
    根据输入特征动态决定 Memory 的权重
    """
    def __init__(self, d_model):
        super(DynamicGate, self).__init__()
        self.gate_net = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, 1),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        # x: [B, D] (Pooled features)
        # return: [B, 1]
        return self.gate_net(x)


class DecompositionBackbone(nn.Module):
    """
    v5.0: Trend + Seasonal Decomposition Backbone
    负责拟合时间序列中的平稳成分
    """
    def __init__(self, seq_len, pred_len, moving_avg=25):
        super(DecompositionBackbone, self).__init__()
        self.decomp = series_decomp(moving_avg)
        self.trend_linear = nn.Linear(seq_len, pred_len)
        self.seasonal_linear = nn.Linear(seq_len, pred_len)
        
    def forward(self, x):
        # x: [B, L, C]
        seasonal_init, trend_init = self.decomp(x)
        
        # [B, L, C] -> [B, C, L] -> Linear -> [B, C, P] -> [B, P, C]
        trend_part = self.trend_linear(trend_init.permute(0, 2, 1)).permute(0, 2, 1)
        seasonal_part = self.seasonal_linear(seasonal_init.permute(0, 2, 1)).permute(0, 2, 1)
        
        # 返回预测结果和平稳后的seasonal部分(作为Memory的输入)
        return trend_part + seasonal_part, seasonal_init


class Model(nn.Module):
    """
    M-Stream v5.0: Drift-Recall & Dynamic Gating
    """
    
    def __init__(self, configs):
        super(Model, self).__init__()
        
        # 基础配置
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in
        self.d_model = configs.d_model
        
        # Patch 配置
        self.patch_len = getattr(configs, 'patch_len', 16)
        self.stride = getattr(configs, 'stride', 8)
        padding = self.stride
        
        # 计算 patch 数量
        self.num_patches = int((self.seq_len - self.patch_len) / self.stride + 2)
        
        # ============ L0: Decomposition Backbone (v5.0) ============
        moving_avg = getattr(configs, 'moving_avg', 25)
        self.backbone = DecompositionBackbone(self.seq_len, self.pred_len, moving_avg)
        
        # ============ L1: Feature Extractor (Memory Input) ============
        # 我们使用 Seasonal 部分作为 Memory 的输入，因为它包含了 Pattern
        self.patch_embedding = PatchEmbedding(
            d_model=configs.d_model,
            patch_len=self.patch_len,
            stride=self.stride,
            padding=padding,
            dropout=configs.dropout
        )
        
        # Transformer Encoder: 提取时序上下文
        n_heads = getattr(configs, 'n_heads', 8)
        d_ff = getattr(configs, 'd_ff', 512)
        activation = getattr(configs, 'activation', 'gelu')
        factor = getattr(configs, 'factor', 1)
        
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(False, factor, attention_dropout=configs.dropout,
                                      output_attention=False), 
                        configs.d_model, n_heads),
                    configs.d_model,
                    d_ff,
                    dropout=configs.dropout,
                    activation=activation
                ) for l in range(1)
            ],
            norm_layer=torch.nn.LayerNorm(configs.d_model)
        )
        
        # ============ L2: Memory Module ============
        # v5.0 默认使用 Attention Memory
        self.memory = AttentionMemoryCell(
            d_model=configs.d_model,
            num_prototypes=getattr(configs, 'memory_rank', 32),
            momentum_beta=getattr(configs, 'momentum_beta', 0.9),
            lr_ttt=getattr(configs, 'lr_ttt', 0.001),
            init_scale=0.5
        )
        
        # Memory Prediction Head
        self.head_memory = nn.Linear(configs.d_model, configs.pred_len)
        
        # ============ L3: Dynamic Gating (v5.0) ============
        self.dynamic_gate = DynamicGate(configs.d_model)
        
        # ============ Normalization ============
        self.use_norm = getattr(configs, 'use_norm', True)
        self.dropout = nn.Dropout(configs.dropout)
    
    def normalize(self, x_enc):
        if not self.use_norm:
            return x_enc, None, None
        means = x_enc.mean(dim=1, keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_enc = x_enc / stdev
        return x_enc, means, stdev
    
    def denormalize(self, x, means, stdev):
        if not self.use_norm or means is None:
            return x
        means = means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1)
        stdev = stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1)
        x = x * stdev + means
        return x
    
    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, 
                mode='offline', mask=None):
        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
            if mode == 'offline':
                # v6.0: 离线模式返回 (pred, enc_out) 用于计算辅助 Loss
                return self.forecast_offline(x_enc)
            else:
                return self.forecast_online(x_enc)
        raise NotImplementedError(f"Task {self.task_name} not implemented for M-Stream")
    
    def forecast_offline(self, x_enc):
        # 1. Normalization
        x_enc, means, stdev = self.normalize(x_enc)
        
        # 2. Backbone Prediction (Trend + Seasonal)
        # backbone_out: [B, L, C] (预测长度不对，应该是 [B, P, C])?
        # DecompositionBackbone 内部已经做了 Linear 映射到 pred_len
        pred_backbone, seasonal_init = self.backbone(x_enc)
        
        # 3. Memory Path (基于 Seasonal 部分)
        # [B, L, C] -> [B, C, L]
        seasonal_input = seasonal_init.permute(0, 2, 1)
        
        # Patch Embedding: [B, C, L] -> [B*C, N, D]
        patch_out, n_vars = self.patch_embedding(seasonal_input)
        
        # Encoder: [B*C, N, D]
        enc_out, _ = self.encoder(patch_out)
        
        # Memory Lookup: [B*C, N, D]
        mem_out = self.memory(enc_out)
        
        # Pooling: [B*C, D]
        mem_out_pooled = mem_out.mean(dim=1)
        enc_out_pooled = enc_out.mean(dim=1)
        
        # 4. Dynamic Gating
        # gate: [B*C, 1]
        gate = self.dynamic_gate(enc_out_pooled)
        
        # 5. Memory Prediction
        # [B*C, H]
        pred_memory = self.head_memory(mem_out_pooled)
        
        # 重塑 pred_backbone 以匹配 [B*C, H]
        # pred_backbone 是 [B, P, C] -> [B, C, P] -> [B*C, P]
        pred_backbone_reshaped = pred_backbone.permute(0, 2, 1).reshape(-1, self.pred_len)
        
        # 6. Fusion
        # pred = (1 - g) * backbone + g * memory
        pred = (1 - gate) * pred_backbone_reshaped + gate * pred_memory
        
        # 7. Final Reshape
        pred = pred.reshape(-1, n_vars, self.pred_len).permute(0, 2, 1)
        
        # 8. Denormalize
        pred = self.denormalize(pred, means, stdev)
        
        # v6.0: 返回 enc_out 用于计算 Proxy Loss
        return pred, enc_out
    
    def forecast_online(self, x_enc):
        # 1. Normalization (No Grad)
        with torch.no_grad():
            x_enc, means, stdev = self.normalize(x_enc)
            
            # Backbone (No Grad in Online Phase)
            pred_backbone, seasonal_init = self.backbone(x_enc)
            
            # Memory Input Prep
            seasonal_input = seasonal_init.permute(0, 2, 1)
            patch_out, n_vars = self.patch_embedding(seasonal_input)
        
        # v6.0 FIX: enc_out 需要保留梯度，以便 Memory 更新时能反向传播
        # 只有 encoder 本身的参数被冻结，但 enc_out 作为 Memory 的输入需要梯度
        enc_out, _ = self.encoder(patch_out)
        
        with torch.no_grad():
            # Pooling for Gate
            enc_out_pooled = enc_out.mean(dim=1)
            gate = self.dynamic_gate(enc_out_pooled)
        
        # 2. Memory Lookup (With Grad for TTT)
        mem_out = self.memory(enc_out)
        
        # 3. Prediction
        mem_out_pooled = mem_out.mean(dim=1)
        pred_memory = self.head_memory(mem_out_pooled)
        
        # Reshape Backbone
        pred_backbone_reshaped = pred_backbone.permute(0, 2, 1).reshape(-1, self.pred_len)
        
        # Fusion
        # gate 来自 no_grad，视为常量系数
        pred = (1 - gate) * pred_backbone_reshaped + gate * pred_memory
        
        # Final Reshape
        pred = pred.reshape(-1, n_vars, self.pred_len).permute(0, 2, 1)
        pred = self.denormalize(pred, means, stdev)
        
        # 收集 Debug 信息
        debug_info = {
            'gate_value': gate.detach().mean().item(), # 平均门控值
            'memory_weight': gate.detach() # 完整的门控向量 [B*C, 1]
        }
        
        return pred, enc_out, debug_info
    
    def freeze_backbone(self):
        """冻结所有非在线更新参数"""
        for param in self.backbone.parameters():
            param.requires_grad = False
        for param in self.patch_embedding.parameters():
            param.requires_grad = False
        for param in self.encoder.parameters():
            param.requires_grad = False
        for param in self.dynamic_gate.parameters(): # Gate 网路也冻结，保持判别标准一致
            param.requires_grad = False
        # Memory Head 也可以选择冻结，或者微调。通常冻结 Head 只调 Memory 内容更稳
        for param in self.head_memory.parameters():
            param.requires_grad = False
            
    def unfreeze_all(self):
        for param in self.parameters():
            param.requires_grad = True
            
    def get_memory_statistics(self):
        return self.memory.get_statistics()
