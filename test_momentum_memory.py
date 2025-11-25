"""
Unit Tests for MomentumMemoryCell
测试动量记忆单元的核心功能

运行方式:
    python test_momentum_memory.py
"""

import torch
import torch.nn as nn
import sys
import os

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from layers.MomentumMemory import MomentumMemoryCell, AdaptiveMomentumMemoryCell


def test_forward_pass():
    """测试前向传播的形状是否正确"""
    print("\n=== Test 1: Forward Pass ===")
    
    d_model = 128
    batch_size = 4
    num_patches = 6
    
    # 创建模块
    memory = MomentumMemoryCell(d_model=d_model, rank=32, use_low_rank=True)
    
    # 输入
    x = torch.randn(batch_size, num_patches, d_model)
    
    # 前向传播
    out = memory(x)
    
    # 检查形状
    assert out.shape == x.shape, f"Shape mismatch: {out.shape} vs {x.shape}"
    print(f"✓ Input shape: {x.shape}")
    print(f"✓ Output shape: {out.shape}")
    print("✓ Forward pass test PASSED")


def test_low_rank_reconstruction():
    """测试低秩分解的重建误差"""
    print("\n=== Test 2: Low-Rank Reconstruction ===")
    
    d_model = 64
    rank = 16
    
    # 低秩版本
    memory_lr = MomentumMemoryCell(d_model=d_model, rank=rank, use_low_rank=True)
    W_lr = memory_lr.get_memory_matrix()
    
    # 检查秩
    actual_rank = torch.linalg.matrix_rank(W_lr).item()
    print(f"✓ Matrix shape: {W_lr.shape}")
    print(f"✓ Expected rank: <= {rank}")
    print(f"✓ Actual rank: {actual_rank}")
    
    # 低秩矩阵的秩应该 <= rank
    assert actual_rank <= rank, f"Rank too high: {actual_rank} > {rank}"
    print("✓ Low-rank reconstruction test PASSED")


def test_proxy_loss_computation():
    """测试 Proxy Loss 计算"""
    print("\n=== Test 3: Proxy Loss Computation ===")
    
    d_model = 128
    batch_size = 4
    num_patches = 6
    
    memory = MomentumMemoryCell(d_model=d_model, rank=32)
    x = torch.randn(batch_size, num_patches, d_model)
    
    # 计算 Proxy Loss
    loss = memory.compute_proxy_loss(x)
    
    # 检查
    assert loss.requires_grad, "Loss should require grad"
    assert loss.item() >= 0, "Loss should be non-negative"
    print(f"✓ Proxy loss: {loss.item():.6f}")
    print(f"✓ Requires grad: {loss.requires_grad}")
    print("✓ Proxy loss computation test PASSED")


def test_momentum_update():
    """测试动量更新是否真的改变了参数"""
    print("\n=== Test 4: Momentum Update ===")
    
    d_model = 64
    batch_size = 2
    num_patches = 4
    
    memory = MomentumMemoryCell(
        d_model=d_model, 
        rank=16, 
        momentum_beta=0.9,
        lr_ttt=0.01,
        use_low_rank=True
    )
    
    # 保存初始参数
    U_before = memory.U.data.clone()
    V_before = memory.V.data.clone()
    
    # 计算 loss 并更新
    x = torch.randn(batch_size, num_patches, d_model)
    loss = memory.compute_proxy_loss(x)
    success = memory.update_with_momentum(loss)
    
    # 检查参数是否改变
    U_after = memory.U.data
    V_after = memory.V.data
    
    U_diff = torch.norm(U_after - U_before).item()
    V_diff = torch.norm(V_after - V_before).item()
    
    print(f"✓ Update success: {success}")
    print(f"✓ U parameter change: {U_diff:.6f}")
    print(f"✓ V parameter change: {V_diff:.6f}")
    
    assert success, "Update should succeed"
    assert U_diff > 1e-6, f"U should change, but diff={U_diff}"
    assert V_diff > 1e-6, f"V should change, but diff={V_diff}"
    print("✓ Momentum update test PASSED")


def test_gradient_flow():
    """测试梯度是否正确传播"""
    print("\n=== Test 5: Gradient Flow ===")
    
    d_model = 64
    memory = MomentumMemoryCell(d_model=d_model, rank=16, use_low_rank=True)
    
    x = torch.randn(2, 4, d_model)
    loss = memory.compute_proxy_loss(x)
    
    # 检查梯度
    grads = torch.autograd.grad(loss, [memory.U, memory.V], retain_graph=True)
    grad_U, grad_V = grads
    
    print(f"✓ Grad U is None: {grad_U is None}")
    print(f"✓ Grad V is None: {grad_V is None}")
    
    if grad_U is not None:
        print(f"✓ Grad U norm: {torch.norm(grad_U).item():.6f}")
    if grad_V is not None:
        print(f"✓ Grad V norm: {torch.norm(grad_V).item():.6f}")
    
    assert grad_U is not None, "Gradient for U should exist"
    assert grad_V is not None, "Gradient for V should exist"
    print("✓ Gradient flow test PASSED")


def test_statistics():
    """测试统计信息收集"""
    print("\n=== Test 6: Statistics Collection ===")
    
    memory = MomentumMemoryCell(d_model=64, rank=16)
    
    # 初始统计
    stats_before = memory.get_statistics()
    print(f"✓ Initial update count: {stats_before['update_count']}")
    
    # 执行几次更新
    for i in range(3):
        x = torch.randn(2, 4, 64)
        loss = memory.compute_proxy_loss(x)
        memory.update_with_momentum(loss)
    
    # 更新后的统计
    stats_after = memory.get_statistics()
    print(f"✓ Final update count: {stats_after['update_count']}")
    print(f"✓ Avg proxy loss: {stats_after['avg_proxy_loss']:.6f}")
    print(f"✓ Memory norm: {stats_after['memory_norm']:.6f}")
    
    assert stats_after['update_count'] == 3, "Should have 3 updates"
    print("✓ Statistics collection test PASSED")


def test_adaptive_momentum():
    """测试自适应动量"""
    print("\n=== Test 7: Adaptive Momentum ===")
    
    memory = AdaptiveMomentumMemoryCell(
        d_model=64, 
        rank=16,
        beta_min=0.5,
        beta_max=0.95
    )
    
    initial_beta = memory.beta
    print(f"✓ Initial beta: {initial_beta:.3f}")
    
    # 模拟波动的 loss
    for i in range(5):
        x = torch.randn(2, 4, 64)
        loss = memory.compute_proxy_loss(x)
        memory.update_with_momentum(loss)
        print(f"  Step {i+1}: beta={memory.beta:.3f}, loss={loss.item():.6f}")
    
    print("✓ Adaptive momentum test PASSED")


def test_full_rank_vs_low_rank():
    """对比全秩和低秩版本"""
    print("\n=== Test 8: Full-Rank vs Low-Rank ===")
    
    d_model = 64
    x = torch.randn(2, 4, d_model)
    
    # 全秩版本
    memory_full = MomentumMemoryCell(d_model=d_model, use_low_rank=False)
    out_full = memory_full(x)
    loss_full = memory_full.compute_proxy_loss(x)
    
    # 低秩版本
    memory_low = MomentumMemoryCell(d_model=d_model, rank=32, use_low_rank=True)
    out_low = memory_low(x)
    loss_low = memory_low.compute_proxy_loss(x)
    
    # 参数量对比
    params_full = sum(p.numel() for p in memory_full.parameters())
    params_low = sum(p.numel() for p in memory_low.parameters())
    
    print(f"✓ Full-rank parameters: {params_full:,}")
    print(f"✓ Low-rank parameters: {params_low:,}")
    print(f"✓ Parameter reduction: {(1 - params_low/params_full)*100:.1f}%")
    print(f"✓ Full-rank loss: {loss_full.item():.6f}")
    print(f"✓ Low-rank loss: {loss_low.item():.6f}")
    
    assert params_low < params_full, "Low-rank should have fewer parameters"
    print("✓ Full-rank vs low-rank test PASSED")


def run_all_tests():
    """运行所有测试"""
    print("="*60)
    print("Running MomentumMemoryCell Unit Tests")
    print("="*60)
    
    tests = [
        test_forward_pass,
        test_low_rank_reconstruction,
        test_proxy_loss_computation,
        test_momentum_update,
        test_gradient_flow,
        test_statistics,
        test_adaptive_momentum,
        test_full_rank_vs_low_rank,
    ]
    
    passed = 0
    failed = 0
    
    for test_func in tests:
        try:
            test_func()
            passed += 1
        except Exception as e:
            print(f"\n✗ {test_func.__name__} FAILED:")
            print(f"  Error: {e}")
            failed += 1
    
    print("\n" + "="*60)
    print(f"Test Results: {passed} passed, {failed} failed")
    print("="*60)
    
    return failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
