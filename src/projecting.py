import torch
import numpy as np
import trimesh
import torch.nn.functional as F


def remove_component_of_vector(vec, normal):
    """
    去除某个向量在法线方向上的分量。
    :param vec: 输入向量，形状为 [N, 3]。
    :param normal: 法线向量，形状为 [N, 3]。
    :return: 去除法线分量后的向量，形状为 [N, 3]。
    """
    # 确保法线向量是单位向量
    normal = F.normalize(normal, p=2, dim=1, eps=1e-8)
    # 计算 vec 在 normal 方向上的投影分量
    dot_product = torch.sum(vec * normal, dim=1, keepdim=True)  # [N, 1]
    projection_on_normal = dot_product * normal  # [N, 3]
    # 从原始向量中减去法线方向的分量
    vec_on_plane = vec - projection_on_normal  # [N, 3]

    return vec_on_plane


def remove_component_of_vector_and_project_to_plane(vec: torch.Tensor, normal: torch.Tensor):
    """
    首先，去除某个向量在法线方向上的分量。然后，将结果投影到由该法线定义的平面上，形成一个2D的坐标。

    这个过程分为两个主要步骤：
    1.  **投影到平面**: 对于每个输入向量 `v`，我们计算它在法线 `n` 方向上的投影，然后从 `v` 中减去这个投影。
        结果是一个新的3D向量 `v_plane`，它完全位于由法线 `n` 定义的平面上。
        数学公式: v_plane = v - ((v · n) / ||n||²) * n

    2.  **创建2D坐标系**: 在这个3D平面上，我们建立一个2D坐标系（一个标准正交基）。这需要两个相互垂直的单位向量 `u` 和 `w`，
        它们都位于这个平面上。然后，我们将 `v_plane` 投影到这两个基向量上，得到它的2D坐标。
        数学公式: coords_2D = (v_plane · u, v_plane · w)

    :param vec: 输入向量，形状为 [N, 3]，其中 N 是向量的数量。
    :param normal: 定义平面的法线向量，形状为 [3]。
    :return: 去除法线分量并投影到平面后的2D坐标，形状为 [N, 2]。
    """
    # --- 步骤 0: 准备工作 ---
    # 确保法线向量是单位向量，这可以简化计算。
    # 添加 eps (一个很小的数) 防止 normal 的长度为零导致除法错误。
    normal = F.normalize(normal, p=2, dim=0, eps=1e-8)

    # --- 步骤 1: 将输入向量投影到法线定义的平面上 ---

    # 计算每个输入向量 vec[i] 与法线 normal 的点积。
    # dot_product 的形状是 [N]。我们需要将其扩展为 [N, 1] 以便进行广播。
    # (vec * normal) -> [N, 3] * [3] = [N, 3]
    # .sum(dim=1, keepdim=True) -> [N, 1]
    dot_product = torch.sum(vec * normal, dim=1, keepdim=True)

    # 计算 vec 在 normal 方向上的投影分量。
    # 这就是 (v · n) * n (因为 n 已经是单位向量)
    # [N, 1] * [3] -> [N, 3] (通过广播)
    projection_on_normal = dot_product * normal

    # 从原始向量中减去法线方向的分量，得到位于平面上的向量。
    # vec_on_plane 的形状是 [N, 3]。
    vec_on_plane = vec - projection_on_normal

    # --- 步骤 2: 在平面上创建2D坐标系并计算坐标 ---

    # 为了将3D平面向量转换为2D坐标，我们需要在平面上定义一个基。
    # 这个基由两个相互正交的单位向量 `u` 和 `w` 组成。

    # 创建第一个基向量 u。
    # 我们可以通过取一个与 normal 不共线的任意向量，然后用叉积来生成一个与 normal 正交的向量。
    # 为了保证数值稳定性，我们选择一个与 normal "最不相似" 的标准基向量。
    # 如果 normal 主要指向 x 轴，我们就用 y 轴向量来叉乘，反之亦然。
    if torch.abs(normal[0]) > 0.9:
        arbitrary_vec = torch.tensor([0.0, 1.0, 0.0], dtype=vec.dtype, device=vec.device)
    else:
        arbitrary_vec = torch.tensor([1.0, 0.0, 0.0], dtype=vec.dtype, device=vec.device)

    # normal 和 arbitrary_vec 的叉积结果必然与 normal 正交，因此位于平面上。
    # 再次使用 F.normalize 确保 u 是单位向量。
    u = F.normalize(torch.linalg.cross(normal, arbitrary_vec), p=2, dim=0, eps=1e-8)

    # 创建第二个基向量 w。
    # w 必须与 normal 和 u 都正交。直接用 normal 和 u 的叉积即可得到。
    # 因为 normal 和 u 已经是单位向量且相互正交，所以叉积的结果 w 自动就是单位向量。
    w = torch.linalg.cross(normal, u)

    # 将位于平面上的3D向量 vec_on_plane 投影到基向量 u 和 w 上。
    # coord_u 是每个 vec_on_plane 在 u 方向上的坐标分量。
    coord_u = torch.sum(vec_on_plane * u, dim=1)

    # coord_w 是每个 vec_on_plane 在 w 方向上的坐标分量。
    coord_w = torch.sum(vec_on_plane * w, dim=1)

    # 将两个坐标分量堆叠起来，形成最终的 [N, 2] 形状的张量。
    return torch.stack([coord_u, coord_w], dim=1)
