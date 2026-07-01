import torch
import torch.nn as nn

def compute_combined_jacobian_loss_2(y_output, x_input, mask=None, conformal_lambda=1.0):
    """
    方案二：解耦的鲁棒等距 (Decoupled ARAP)

    特点：
    1. 既然 A 和 B 大多是等距的，我们直接约束 J^T J 接近 I。
    2. 关键在于【解耦】：分别计算 m11, m22, m33 与 1 的距离，而不是计算它们之间的方差。
    3. 这样允许某一维度的畸变不传递给其他维度。
    """

    def robust_loss(x, eps=1e-6):
        return torch.sqrt(x ** 2 + eps ** 2).mean()

    # --- 步骤 1: 计算梯度 (保持不变) ---
    # 注意：在推理时调用此函数，需要确保 x_input.requires_grad=True，并且 y_output 是通过 x_input 计算得到的。
    # 如果是在 torch.no_grad() 上下文中，autograd 将无法追踪，因此必须在启用梯度的上下文中运行模型前向传播。

    # 检查 x_input 是否需要梯度
    if not x_input.requires_grad:
        # 这是一个常见的错误来源，但在函数内部我们无法改变过去。
        # 调用者必须确保 x_input.requires_grad=True。
        pass

    grad_y1 = torch.autograd.grad(y_output[:, 0].sum(), x_input, create_graph=True, retain_graph=True)[0]
    grad_y2 = torch.autograd.grad(y_output[:, 1].sum(), x_input, create_graph=True, retain_graph=True)[0]
    grad_y3 = torch.autograd.grad(y_output[:, 2].sum(), x_input, create_graph=True, retain_graph=True)[0]

    # [修改] 如果提供了 mask，在这里应用 mask
    if mask is not None:
        grad_y1 = grad_y1[mask]
        grad_y2 = grad_y2[mask]
        grad_y3 = grad_y3[mask]

        # 如果 mask 后没有样本，直接返回 0 (防止 NaN)
        if grad_y1.shape[0] == 0:
            return torch.tensor(0.0, device=grad_y1.device, requires_grad=True), torch.tensor(0.0, device=grad_y1.device, requires_grad=True)

    # --- 步骤 2: 计算度量张量 M ---
    J = torch.stack([grad_y1, grad_y2, grad_y3], dim=1)
    J_T = J.transpose(1, 2)
    M = torch.bmm(J_T, J)

    m11, m22, m33 = M[:, 0, 0], M[:, 1, 1], M[:, 2, 2]
    m12, m13, m23 = M[:, 0, 1], M[:, 0, 2], M[:, 1, 2]

    # --- 步骤 3: 独立的轴向伸缩惩罚 (Decoupled Scaling Loss) ---
    # 替代原有的 Eikonal Loss
    # 原有的 Eikonal 约束的是行向量 norm，这里直接约束 M 的对角线 (即缩放因子的平方)
    # 目标：m_ii -> 1.0
    loss_scaling_x = robust_loss(m11 - 1.0)
    loss_scaling_y = robust_loss(m22 - 1.0)
    loss_scaling_z = robust_loss(m33 - 1.0)

    total_scaling_loss = loss_scaling_x + loss_scaling_y + loss_scaling_z

    # --- 步骤 4: 正交约束 (Shear Loss) ---
    # 替代原有的 Conformal Loss 中的对角均等项
    # 我们只保留非对角项惩罚
    loss_shear = robust_loss(m12) + robust_loss(m13) + robust_loss(m23)

    # 这里的 conformal_lambda 可以理解为“保角性(正交性)相对于保距性(缩放)的权重”
    # 返回值映射：
    # loss_eikonal 位置 -> 返回 轴向伸缩误差 (Scaling)
    # loss_conformal 位置 -> 返回 剪切误差 (Shearing/Orthogonality)
    return total_scaling_loss, loss_shear * conformal_lambda
