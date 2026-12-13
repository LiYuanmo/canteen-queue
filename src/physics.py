"""排队论物理残差（physics-informed 正则项）。

设计说明
--------
本系统的动力学不是偏微分方程，因此这里不做 PDE 型 PINN，而是把排队论的
守恒关系写成无标签残差，作为训练正则项。四条残差：

1. flow       Lindley 递推：Q(t+1) = max(0, Q(t) + (λ - 服务) · Δt)
2. capacity   到达率不应超过组级服务容量
3. conserve   Σ 各窗口 λ = 入口总到达率（人不凭空出现）
4. ratio      普通/面食到达率之比 = 实测配比 p

未把 Little 定律 W = Q/λ 写成残差：在“只有 Q、没有 W 标签”的情况下它是
恒等式，残差恒为 0，不产生任何约束力。它已经用于 queuing_theory 的主估计。

所有残差都按目标尺度归一化，避免“人”和“人/分钟”量纲相差几个数量级时
某一项独占梯度。
"""

import torch
import torch.nn.functional as F

EPS = 1e-3


def _rel_mse(pred, target):
    """按目标尺度归一化的 MSE，消除量纲影响。"""
    scale = target.detach().abs().mean().clamp(min=EPS) ** 2
    return F.mse_loss(pred, target) / scale


def flow_residual(q, lam, capacity, dt=1.0, eps=1e-2):
    """Lindley 递推残差。

    :param q: [B, N, T] 排队长度
    :param lam: [B, N, T] 到达率（人/分钟）
    :param capacity: 单窗口服务容量 μ（人/分钟），标量或 [N, 1]
    :param dt: 步长（分钟）
    """
    q_prev, q_next = q[..., :-1], q[..., 1:]
    lam_prev = lam[..., :-1]
    # 用 sigmoid 软化“队列非空才服务”，避免 max/if 不可导
    served = capacity * torch.sigmoid((q_prev - eps) / eps)
    pred = torch.clamp_min(q_prev + (lam_prev - served) * dt, 0.0)
    return _rel_mse(pred, q_next)


def capacity_residual(lam, capacity):
    """到达率超过容量时惩罚（hinge）。"""
    excess = F.relu(lam - capacity)
    return excess.pow(2).mean()


def conservation_residual(lam, lam_entrance):
    """各窗口到达率之和应等于入口总到达率。

    :param lam: [B, N, T]
    :param lam_entrance: [B, T]
    """
    return _rel_mse(lam.sum(dim=1), lam_entrance)


def ratio_residual(lam, normal_ids, noodle_ids, ratio):
    """普通/面食到达率之比应等于实测配比 p。"""
    normal = lam[:, normal_ids, :].sum(dim=1)
    noodle = lam[:, noodle_ids, :].sum(dim=1)
    pred = normal / (noodle + EPS)
    target = torch.full_like(pred, float(ratio)) if not torch.is_tensor(ratio) else ratio
    return _rel_mse(pred, target)


def physics_loss(q, lam, normal_ids, noodle_ids, ratio, lam_entrance=None,
                 capacity=None, dt=1.0, weights=None):
    """加权汇总物理残差。

    :param weights: dict，键为 flow / capacity / conserve / ratio，缺省权重为 1
    :return: (total, detail) detail 为各项未加权的残差值，便于排查谁在主导
    """
    weights = weights or {}
    detail = {}

    if capacity is not None:
        detail["flow"] = flow_residual(q, lam, capacity, dt=dt)
        detail["capacity"] = capacity_residual(lam, capacity)
    else:
        detail["flow"] = q.new_zeros(())
        detail["capacity"] = q.new_zeros(())

    if lam_entrance is not None:
        detail["conserve"] = conservation_residual(lam, lam_entrance)
    else:
        detail["conserve"] = q.new_zeros(())

    if len(normal_ids) and len(noodle_ids):
        detail["ratio"] = ratio_residual(lam, normal_ids, noodle_ids, ratio)
    else:
        detail["ratio"] = q.new_zeros(())

    total = sum(weights.get(k, 1.0) * v for k, v in detail.items())
    return total, detail
