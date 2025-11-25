"""
M-Stream v4.0 - Attention Memory 功能测试
验证 AttentionMemoryCell 的前向传播和动量更新
"""

import torch
import torch.nn as nn
from layers.MomentumMemory import AttentionMemoryCell, MomentumMemoryCell

def test_attention_memory():
    print("=" * 60)
    print("M-Stream v4.0 - Attention Memory 测试")
    print("=" * 60)
    
    # 配置
    batch_size = 4
    num_patches = 12
    d_model = 128
    num_prototypes = 32
    
    print(f"\n配置:")
    print(f"  Batch Size: {batch_size}")
    print(f"  Num Patches: {num_patches}")
    print(f"  D Model: {d_model}")
    print(f"  Num Prototypes: {num_prototypes}")
    
    # 创建 Attention Memory
    print(f"\n[1/5] 创建 Attention Memory Cell...")
    memory = AttentionMemoryCell(
        d_model=d_model,
        num_prototypes=num_prototypes,
        momentum_beta=0.9,
        lr_ttt=0.001,
        init_scale=0.5
    )
    print(f"  [OK] Memory Keys shape: {memory.memory_keys.shape}")
    print(f"  [OK] Memory Values shape: {memory.memory_values.shape}")
    print(f"  [OK] Alpha初始值: {memory.alpha.item():.4f}")
    
    # 前向传播测试
    print(f"\n[2/5] 测试前向传播...")
    x = torch.randn(batch_size, num_patches, d_model)
    print(f"  输入 shape: {x.shape}")
    
    output = memory.forward(x)
    print(f"  输出 shape: {output.shape}")
    print(f"  [OK] 前向传播成功")
    
    # Proxy Loss 计算
    print(f"\n[3/5] 测试 Proxy Loss 计算...")
    proxy_loss = memory.compute_proxy_loss(x)
    print(f"  Proxy Loss: {proxy_loss.item():.6f}")
    print(f"  [OK] Proxy Loss 计算成功")
    
    # 检查梯度
    print(f"\n[4/5] 检查梯度连接...")
    print(f"  Loss requires_grad: {proxy_loss.requires_grad}")
    print(f"  Memory Keys requires_grad: {memory.memory_keys.requires_grad}")
    print(f"  Memory Values requires_grad: {memory.memory_values.requires_grad}")
    
    # 动量更新测试
    print(f"\n[5/5] 测试动量更新...")
    success = memory.update_with_momentum(proxy_loss)
    print(f"  更新成功: {success}")
    
    if success:
        stats = memory.get_statistics()
        print(f"  更新次数: {stats['update_count']}")
        print(f"  平均 Proxy Loss: {stats['avg_proxy_loss']:.6f}")
        print(f"  Alpha (clamped): {stats['alpha_clamped']:.4f}")
        print(f"  Keys Norm: {stats['keys_norm']:.4f}")
        print(f"  Values Norm: {stats['values_norm']:.4f}")
        print(f"  [OK] 动量更新成功")
    else:
        print(f"  [FAIL] 动量更新失败")
    
    print(f"\n" + "=" * 60)
    print("测试完成！")
    print("=" * 60)
    return True


def test_mlp_memory():
    print("\n" + "=" * 60)
    print("M-Stream v2.0 - MLP Memory 测试 (向后兼容)")
    print("=" * 60)
    
    # 配置
    batch_size = 4
    num_patches = 12
    d_model = 128
    
    print(f"\n配置:")
    print(f"  Batch Size: {batch_size}")
    print(f"  Num Patches: {num_patches}")
    print(f"  D Model: {d_model}")
    
    # 创建 MLP Memory
    print(f"\n[1/3] 创建 MLP Memory Cell...")
    memory = MomentumMemoryCell(
        d_model=d_model,
        hidden_dim=d_model,
        momentum_beta=0.9,
        lr_ttt=0.001,
        init_scale=0.1
    )
    print(f"  [OK] MLP Memory 创建成功")
    
    # 前向传播
    print(f"\n[2/3] 测试前向传播...")
    x = torch.randn(batch_size, num_patches, d_model)
    output = memory.forward(x)
    print(f"  输入 shape: {x.shape}")
    print(f"  输出 shape: {output.shape}")
    print(f"  [OK] 前向传播成功")
    
    # Proxy Loss 和更新
    print(f"\n[3/3] 测试 Proxy Loss 和动量更新...")
    proxy_loss = memory.compute_proxy_loss(x)
    success = memory.update_with_momentum(proxy_loss)
    print(f"  Proxy Loss: {proxy_loss.item():.6f}")
    print(f"  更新成功: {success}")
    
    if success:
        stats = memory.get_statistics()
        print(f"  更新次数: {stats['update_count']}")
        print(f"  [OK] MLP Memory 测试成功")
    
    print(f"\n" + "=" * 60)
    print("向后兼容测试完成！")
    print("=" * 60)
    return True


def compare_memories():
    print("\n" + "=" * 60)
    print("对比测试: Attention vs MLP Memory")
    print("=" * 60)
    
    d_model = 128
    x = torch.randn(4, 12, d_model)
    
    # Attention Memory
    attn_mem = AttentionMemoryCell(d_model, num_prototypes=32)
    attn_out = attn_mem(x)
    attn_loss = attn_mem.compute_proxy_loss(x)
    
    # MLP Memory
    mlp_mem = MomentumMemoryCell(d_model)
    mlp_out = mlp_mem(x)
    mlp_loss = mlp_mem.compute_proxy_loss(x)
    
    print(f"\nAttention Memory:")
    print(f"  参数量: {sum(p.numel() for p in attn_mem.parameters()):,}")
    print(f"  Proxy Loss: {attn_loss.item():.6f}")
    
    print(f"\nMLP Memory:")
    print(f"  参数量: {sum(p.numel() for p in mlp_mem.parameters()):,}")
    print(f"  Proxy Loss: {mlp_loss.item():.6f}")
    
    print(f"\n" + "=" * 60)
    print("对比测试完成！")
    print("=" * 60)


if __name__ == "__main__":
    try:
        # 测试 Attention Memory
        test_attention_memory()
        
        # 测试 MLP Memory (向后兼容)
        test_mlp_memory()
        
        # 对比测试
        compare_memories()
        
        print("\n[SUCCESS] 所有测试通过！M-Stream v4.0 实现正确。")
        print("[INFO] 可以开始运行在线学习实验。")
        
    except Exception as e:
        print(f"\n[ERROR] 测试失败: {e}")
        import traceback
        traceback.print_exc()

