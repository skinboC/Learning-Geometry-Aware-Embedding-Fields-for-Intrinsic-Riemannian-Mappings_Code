import torch
import numpy as np
import trimesh
from scipy.spatial import cKDTree

def estimate_normals_pca(vertices, k=15):
    """
    使用局部PCA方法为点云估计法向量。
    对于每个点，取最近的k个邻居，计算协方差矩阵的最小特征值对应的特征向量。
    """
    n_points = vertices.shape[0]
    normals = np.zeros((n_points, 3))

    # 1. 构建 KD-Tree 用于快速查找邻居
    # 注意：如果点云非常大，这一步可能会比较耗时
    tree = cKDTree(vertices)

    # 查询每个点的k个最近邻 (包含它自己)
    # dists, indices = tree.query(vertices, k=k, workers=-1) # workers=-1 使用所有CPU核心
    # 为了兼容性，这里使用基础写法，如果有性能需求可开启多线程
    _, indices = tree.query(vertices, k=k)

    # 2. 对每个点的邻域进行 PCA
    for i in range(n_points):
        # 获取邻居点的坐标
        neighbors = vertices[indices[i]]

        # 去中心化
        centered = neighbors - neighbors.mean(axis=0)

        # 计算协方差矩阵 (3x3)
        cov = np.dot(centered.T, centered) / k

        # 特征值分解 (eigh 适用于对称矩阵，比 eig 更快且稳定)
        # eigh 返回的特征值是升序排列的，对应的特征向量在列中
        eigenvalues, eigenvectors = np.linalg.eigh(cov)

        # 最小特征值对应的特征向量即为法向量（表面法线是方差最小的方向）
        # eigh 结果的第一列对应最小特征值
        normal = eigenvectors[:, 0]

        # 确保法向量长度为1 (特征向量本身通常已经是归一化的，这里为了保险)
        norm_len = np.linalg.norm(normal)
        if norm_len > 0:
            normal /= norm_len

        normals[i] = normal

    # 注意：PCA方法估计的法向量方向（正/负）是随机的
    # 如果需要全局一致的方向（如都朝外），通常需要通过视点传播或最小生成树算法进一步处理
    # 这里仅做基础估计

    return normals

def visualize_point_cloud_with_normals(mesh, ray_length=0.1):
    """
    可视化点云及其法向量
    """
    scene = trimesh.Scene()

    # 添加点云本身
    # 为了让点云看起来明显一点，可以给它赋予颜色
    mesh.visual.vertex_colors = [255, 0, 0, 255] # 红色
    scene.add_geometry(mesh)

    # 构造法向量线段
    # 起点：顶点
    # 终点：顶点 + 法向量 * 长度
    origins = mesh.vertices
    vectors = mesh.vertex_normals

    # 生成线段数据
    # trimesh.load_path 需要 segment 格式
    # 这里我们直接用 Path3D 来画线
    lines = []
    # 为了性能，不画太多线，如果是大点云可以降采样可视化
    # 这里为了演示画全部
    step = 1 if len(origins) < 5000 else 10 # 如果点太多，每10个点画一根线

    segments = []
    for i in range(0, len(origins), step):
        start = origins[i]
        end = start + vectors[i] * ray_length
        segments.append([start, end])

    if segments:
        # 创建线段对象
        path = trimesh.load_path(segments)
        path.colors = [0, 0, 255, 255] # 蓝色法线
        scene.add_geometry(path)

    print("Opening visualization window... Close it to continue.")
    scene.show()

def load_mesh_safe(mesh_path, visualize=False):
    """
    Safely load a mesh.
    If input is a PointCloud (or Scene of PointClouds), converts to Trimesh
    and estimates normals using PCA.

    Args:
        mesh_path: Path to the mesh file.
        visualize: If True, opens a window showing vertices and estimated normals.
    """
    mesh = trimesh.load(mesh_path, process=False)

    # 标记是否是从点云转换来的，用于后续决定是否计算法向量
    was_pointcloud = False

    # 1. 处理 Scene 对象
    if isinstance(mesh, trimesh.Scene):
        if len(mesh.geometry) == 0:
            mesh = trimesh.Trimesh()
        else:
            geometries = []
            for geom in mesh.geometry.values():
                if isinstance(geom, trimesh.Trimesh):
                    geometries.append(geom)
                elif isinstance(geom, trimesh.points.PointCloud):
                    # 将点云包装为 Trimesh
                    if hasattr(geom, 'vertices') and len(geom.vertices) > 0:
                        geometries.append(trimesh.Trimesh(vertices=geom.vertices))
                        was_pointcloud = True

            if geometries:
                mesh = trimesh.util.concatenate(geometries)
            else:
                mesh = trimesh.Trimesh()

    # 2. 处理独立的 PointCloud 对象
    if isinstance(mesh, trimesh.points.PointCloud):
        def force_to_trimesh(obj):
            """
            强制将 PointCloud 转换为没有面的 Trimesh 对象。
            如果已经是 Trimesh，则原样返回。
            """
            if isinstance(obj, trimesh.points.PointCloud):
                # 提取顶点，创建一个 faces 为空的 Trimesh
                return trimesh.Trimesh(vertices=obj.vertices, faces=np.zeros((0, 3), dtype=int))
            return obj
        mesh = force_to_trimesh(mesh)

    # 4. 如果是从点云转换来的，且没有法向量，进行 PCA 估计
    # len(mesh.faces) == 0 确认是纯点云包装的 Trimesh
    if (len(mesh.faces) == 0 and len(mesh.vertices) > 0):
        print(f"Estimating normals for point cloud ({len(mesh.vertices)} points) using PCA...")
        try:
            # 估计法向量
            normals = estimate_normals_pca(mesh.vertices, k=15)
            # 存入 trimesh 对象
            mesh.vertex_normals = normals
            print("Normal estimation complete.")

            # 5. 可视化 (仅在成功生成法向量后)
            if visualize:
                # 动态计算可视化的线段长度（根据物体包围盒大小）
                scale = mesh.scale if hasattr(mesh, 'scale') else 1.0
                ray_len = scale * 0.05 # 线长为物体尺度的 5%
                visualize_point_cloud_with_normals(mesh, ray_length=ray_len)

        except Exception as e:
            print(f"Warning: Failed to estimate normals via PCA. Error: {e}")

    return mesh


def interpolate_embeddings(source_xyz, source_embeds, query_xyz, k=3, method='idw', sigma=1.0):
    """
    对非结构化的3D点进行Embedding插值 (基于KNN)。

    参数:
        source_xyz: (N, 3) 已知点的坐标
        source_embeds: (N, D) 已知点的Embedding (D是特征维度)
        query_xyz: (M, 3) 需要查询/插值的点坐标
        k: int, 选取最近邻的个数 (默认: 3)
        method: str, 插值权重计算方式 ('idw' 为反距离加权, 'gaussian' 为高斯加权)
        sigma: float, 仅在 method='gaussian' 时使用，控制高斯窗口宽度

    返回:
        query_embeds: (M, D) 插值后的Embedding
    """

    # 如果输入是 numpy 数组，转换为 torch 张量
    flag_return_numpy = False
    if isinstance(source_xyz, np.ndarray):
        flag_return_numpy = True
        source_xyz = torch.tensor(source_xyz, dtype=torch.float32)
        source_embeds = torch.tensor(source_embeds, dtype=torch.float32)
        query_xyz = torch.tensor(query_xyz, dtype=torch.float32)

    # 1. 计算所有查询点到源点的距离矩阵
    # query_xyz: (M, 3), source_xyz: (N, 3) -> dists: (M, N)
    # 注意：如果点非常多(例如 > 50000)，直接计算cdist可能会显存溢出，需分块处理
    dists = torch.cdist(query_xyz, source_xyz)

    # 2. 找到最近的 K 个邻居
    # values: (M, K) 最近的距离
    # indices: (M, K) 最近邻在 source_xyz 中的索引
    knn_dists, knn_indices = torch.topk(dists, k=k, dim=1, largest=False)

    # 3. 获取这 K 个邻居的 Embedding
    # source_embeds: (N, D) -> (M, K, D)
    # 也就是对于每个查询点M，取出了对应的K个特征向量
    knn_embeds = source_embeds[knn_indices]

    # 4. 计算权重
    eps = 1e-8 # 防止除以0

    if method == 'idw':
        # 反距离加权 (Inverse Distance Weighting)
        # 距离越小，权重越大。添加eps防止距离为0
        weights = 1.0 / (knn_dists + eps)
    elif method == 'gaussian':
        # 高斯加权 (Gaussian Weighting)
        # exp(-dist^2 / sigma^2)
        weights = torch.exp(-(knn_dists**2) / (sigma**2))
    else:
        raise ValueError(f"Unknown method: {method}")

    # 5. 归一化权重
    # weights: (M, K) -> sum over K -> (M, 1)
    weights_sum = weights.sum(dim=1, keepdim=True)
    weights_norm = weights / (weights_sum + eps)

    # 6. 加权求和
    # weights_norm: (M, K) -> (M, K, 1) 用于广播
    # knn_embeds: (M, K, D)
    # result: (M, K, D) sum over K -> (M, D)
    query_embeds = (knn_embeds * weights_norm.unsqueeze(-1)).sum(dim=1)

    if flag_return_numpy:
        return query_embeds.cpu().numpy()

    return query_embeds

def get_tangent_basis(normal):
    """
    Given a normal vector (3,), return two orthogonal tangent vectors u, v.
    """
    normal = normal / np.linalg.norm(normal)

    # Pick an arbitrary vector that is not parallel to normal
    if abs(normal[0]) > 0.9:
        arbitrary = np.array([0, 1, 0])
    else:
        arbitrary = np.array([1, 0, 0])

    u = np.cross(normal, arbitrary)
    u = u / np.linalg.norm(u)

    v = np.cross(normal, u)
    v = v / np.linalg.norm(v)

    return u, v

def generate_tangent_grid(u, v, radius=0.2, resolution=20):
    """
    Generate a grid of points on the tangent plane defined by u, v.
    Returns:
        points_3d_offset: (N, 3) vectors relative to the origin (tangent vectors)
        uv_coords: (N, 2) 2D coordinates in the tangent plane
    """
    # Create grid in 2D
    x = np.linspace(-radius, radius, resolution)
    y = np.linspace(-radius, radius, resolution)
    xx, yy = np.meshgrid(x, y)

    flat_x = xx.flatten()
    flat_y = yy.flatten()

    # Convert to 3D offsets
    # offset = x * u + y * v
    points_3d_offset = np.outer(flat_x, u) + np.outer(flat_y, v)

    uv_coords = np.stack([flat_x, flat_y], axis=1)

    return points_3d_offset, uv_coords

def sample_non_uniform(mesh, n_samples=2048, mode='curvature', factor=2.0):
    """
    在3D Mesh上进行非均匀采样。

    参数:
        mesh (trimesh.Trimesh): 输入的三角网格对象。
        n_samples (int): 需要采样的点云数量。
        mode (str): 采样权重的模式。
            - 'curvature': 曲率越大的区域（棱角、褶皱），采样点越密集。
            - 'top_heavy': Y轴坐标越高的地方，采样点越密集（模拟垂直梯度）。
            - 'area': 标准均匀采样（仅供对比）。
        factor (float): 控制非均匀程度的超参数（Contrast）。
            - factor = 0: 退化为完全均匀采样（基于面积）。
            - factor > 0: 放大特征区域的权重。数值越大，点云越聚集在特征处。

    返回:
        points (np.ndarray): 采样得到的点云坐标 (n, 3)。
    """

    # 1. 获取基础权重：面的面积
    # 无论怎么不均匀，大面通常还是应该比极小的面分到更多点，除非我们完全忽略几何尺度
    area_weights = mesh.area_faces

    # 2. 计算自定义特征权重
    feature_weights = np.ones(len(mesh.faces))

    if mode == 'curvature':
        # --- 基于曲率的权重 ---
        # 使用面邻接角度作为曲率的近似 (Face Adjacency Angles)
        # 角度越大，说明该棱越尖锐,曲率越大，我们希望在这里采样更多点。

        # mesh.face_adjacency_angles 返回的是每对邻接面的角度
        # 我们需要将其映射回每个面。
        # 初始化每个面的曲率得分为0
        curvature_scores = np.zeros(len(mesh.faces))
        # 获取邻接信息 (N_edges, 2) 和 对应的角度 (N_edges,)
        adjacency = mesh.face_adjacency
        angles = mesh.face_adjacency_angles
        # 将角度累加到对应的两个面上
        # 使用 np.add.at 进行快速累加
        np.add.at(curvature_scores, adjacency[:, 0], angles)
        np.add.at(curvature_scores, adjacency[:, 1], angles)
        # 归一化曲率分数到 0~1 之间
        if curvature_scores.max() > 0:
            curvature_scores /= curvature_scores.max()
        # 设定权重：基础值 + (强度 * 曲率分)
        # 我们使用指数函数来拉开差距，让高曲率区域获得显著多的点
        feature_weights = 1 + (curvature_scores * 10) # 这里的10是基准放大倍率

    elif mode == 'top_heavy':
        # --- 基于高度的权重 ---
        # 计算每个面的中心点高度
        face_centroids = mesh.triangles.mean(axis=1)
        y_coords = face_centroids[:, 1]
        # 归一化到 0~1
        y_norm = (y_coords - y_coords.min()) / (y_coords.max() - y_coords.min())
        feature_weights = 1 + y_norm * 5

    elif mode == 'front_heavy':
        # --- 基于前向的权重 ---
        # 计算每个面的中心点位置
        face_centroids = mesh.triangles.mean(axis=1)
        z_coords = face_centroids[:, 2]
        # 归一化到 0~1
        z_norm = (z_coords - z_coords.min()) / (z_coords.max() - z_coords.min())
        feature_weights = 1 + z_norm * 5

    elif mode == 'left_heavy':
        # --- 基于左向的权重 ---
        # 计算每个面的中心点位置
        face_centroids = mesh.triangles.mean(axis=1)
        x_coords = face_centroids[:, 0]
        # 归一化到 0~1
        x_norm = (x_coords - x_coords.min()) / (x_coords.max() - x_coords.min())
        feature_weights = 1 + x_norm * 5

    # 3. 融合权重
    # 最终概率 P = Area * (Feature ^ Factor)
    # Factor 越大，Feature的影响力越强
    combined_weights = area_weights * (feature_weights ** factor)

    # 归一化为概率分布
    probabilities = combined_weights / np.sum(combined_weights)

    # 4. 执行采样
    # 4.1 根据概率随机选择 n_samples 个面的索引
    face_indices = np.random.choice(
        np.arange(len(mesh.faces)),
        size=n_samples,
        p=probabilities
    )

    # 4.2 在选定的面上生成重心坐标 (Barycentric Sampling)
    # 获取被选中的三角形的三个顶点坐标
    triangles = mesh.vertices[mesh.faces[face_indices]]

    # 生成随机重心坐标 r1, r2
    r1 = np.random.rand(n_samples, 1)
    r2 = np.random.rand(n_samples, 1)

    # 保证点在三角形内（如果 r1+r2 > 1，则折叠回来）
    sqrt_r1 = np.sqrt(r1)

    # 重心坐标公式: P = (1 - sqrt_r1) * A + (sqrt_r1 * (1 - r2)) * B + (sqrt_r1 * r2) * C
    # A, B, C 对应 triangles[:,0,:], triangles[:,1,:], triangles[:,2,:]

    A = triangles[:, 0, :]
    B = triangles[:, 1, :]
    C = triangles[:, 2, :]

    points = (1 - sqrt_r1) * A + \
             (sqrt_r1 * (1 - r2)) * B + \
             (sqrt_r1 * r2) * C

    return points

def interpolate_attributes_barycentric(source_pts, target_pts, source_attrs):
    """
    Interpolate using local barycentric coordinates on 3 nearest neighbors.
    Approximates piecewise linear interpolation.
    """
    # from scipy.spatial import cKDTree # Already imported at top level
    k = 3
    tree = cKDTree(source_pts)
    dists, idxs = tree.query(target_pts, k=k)

    # Neighbors: (M, 3, 3)
    p_neighbors = source_pts[idxs]

    # Local coordinates relative to p1
    # v0 = p2 - p1, v1 = p3 - p1, v2 = q - p1
    # p_neighbors[:, 0] is p1, p_neighbors[:, 1] is p2, p_neighbors[:, 2] is p3
    v0 = p_neighbors[:, 1] - p_neighbors[:, 0]
    v1 = p_neighbors[:, 2] - p_neighbors[:, 0]
    v2 = target_pts - p_neighbors[:, 0]

    # Compute dot products
    d00 = np.sum(v0 * v0, axis=1)
    d01 = np.sum(v0 * v1, axis=1)
    d11 = np.sum(v1 * v1, axis=1)
    d20 = np.sum(v2 * v0, axis=1)
    d21 = np.sum(v2 * v1, axis=1)

    # Cramer's rule for barycentric coordinates
    denom = d00 * d11 - d01 * d01

    # Avoid division by zero (collinear points)
    # If denom is close to 0, fall back to 1/distance
    valid_mask = np.abs(denom) > 1e-12

    # Initialize weights
    weights = np.zeros((len(target_pts), 3))

    # Barycentric calculation for valid points
    # v corresponding to p2, w corresponding to p3
    if np.any(valid_mask):
        denom_valid = denom[valid_mask]
        v = (d11[valid_mask] * d20[valid_mask] - d01[valid_mask] * d21[valid_mask]) / denom_valid
        w = (d00[valid_mask] * d21[valid_mask] - d01[valid_mask] * d20[valid_mask]) / denom_valid
        u = 1.0 - v - w

        weights[valid_mask, 0] = u
        weights[valid_mask, 1] = v
        weights[valid_mask, 2] = w

    # Fallback for degenerate triangles: use 1/distance
    if np.any(~valid_mask):
        d_inv = 1.0 / np.maximum(dists[~valid_mask], 1e-12)
        w_fallback = d_inv / np.sum(d_inv, axis=1, keepdims=True)
        weights[~valid_mask] = w_fallback

    # Interpolate
    if len(source_attrs.shape) == 1:
        source_attrs_expanded = source_attrs[idxs] # (M, 3)
        interpolated = np.sum(source_attrs_expanded * weights, axis=1)
    else:
        interpolated = np.sum(source_attrs[idxs] * weights[:, :, None], axis=1)

    return interpolated
