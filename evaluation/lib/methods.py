import torch
import numpy as np
import trimesh
import potpourri3d as pp3d
import os
import torch.nn.functional as F
from tqdm import tqdm
from typing import Any, List, Optional, Tuple

# Project imports
from src.my_dataset import encode_geometry
from src.projecting import remove_component_of_vector_and_project_to_plane
from src.stitching import compute_stitched_log_map_smooth
import src.pipeline as pipeline_module
from .utils import load_mesh_safe, get_tangent_basis, estimate_normals_pca
from .jacobian import compute_combined_jacobian_loss_2

def compute_log_map_simple_point_cloud(mesh_or_path, source_idx, local_radius=0.25):
    """
    A simple heuristic method for log map: project vectors onto the tangent plane.
    Accepts either a mesh path or a pre-loaded mesh/vertices object.
    """
    mesh = None
    V = None
    N = None

    # Load mesh/point cloud if path is given
    if isinstance(mesh_or_path, str):
        mesh = load_mesh_safe(mesh_or_path)
        V = mesh.vertices
    elif hasattr(mesh_or_path, 'vertices'):
        # Assume it's a mesh object (Trimesh or similar)
        mesh = mesh_or_path
        V = mesh.vertices
    else:
        # Assume it's array-like
        V = np.asarray(mesh_or_path)

    # Get Normals
    if mesh is not None and hasattr(mesh, 'vertex_normals') and mesh.vertex_normals is not None and len(mesh.vertex_normals) == len(V):
        N = mesh.vertex_normals
    else:
         # This branch should be avoided if possible by caching normals on the mesh object
         N = estimate_normals_pca(V)
         if mesh is not None:
             mesh.vertex_normals = N

    source_p = V[source_idx]
    source_n = N[source_idx]

    # Get tangent basis
    u, v = get_tangent_basis(source_n)

    # Vector from source to all points
    vecs = V - source_p

    # Project onto tangent plane
    # The coordinates are dot products with u and v
    uv_coords = np.zeros((len(V), 2))
    uv_coords[:, 0] = np.dot(vecs, u)
    uv_coords[:, 1] = np.dot(vecs, v)

    dists = np.linalg.norm(uv_coords, axis=1)

    # Filter
    uv_coords[dists > local_radius * 1.2] = 999

    return {
        "uv": uv_coords,
        "dists": dists
    }

def compute_log_map_potpourri3d_mesh(mesh: trimesh.Trimesh | str,
                                source_idx: int,
                                mask_threshold: float = 0.25
                                ) -> dict :
    """
    传统方法（potpourri3d）计算 log map。这个结果被当作基准结果。
    return: [N, 2] 的 log map（纹理坐标）
    """
    if isinstance(mesh, str):
        mesh = load_mesh_safe(mesh)

    if isinstance(mesh, trimesh.Trimesh):
        V, F = mesh.vertices, mesh.faces
    else:
        raise ValueError(f"Input must be a Trimesh or path to one, got {type(mesh)}")

    solver = pp3d.MeshVectorHeatSolver(V, F)
    log_map = solver.compute_log_map(source_idx)
    dists = pp3d.compute_distance(V, F, source_idx)
    # 计算 mask：距离小于某个阈值的点为 True，其他为 False
    mask = dists < mask_threshold

    return {
        "uv": log_map,
        "dists": dists,
        "mask": mask,

    }


def compute_log_map_potpourri3d_point_cloud(mesh_path, source_idx, solver=None) -> dict:
    """
    传统方法计算点云上的 log map。这个结果反映了传统方法的性能。
    return: [N, 2] 的 log map（纹理坐标）
    """
    # Allow passing a numpy array of vertices directly
    if isinstance(mesh_path, (np.ndarray, list)):
        V = np.asarray(mesh_path)
    else:
        loaded_mesh = trimesh.load(mesh_path, process=False)
        V = loaded_mesh.vertices
        if not isinstance(V, np.ndarray):
            V = np.asarray(V)

    if V.ndim != 2 or V.shape[1] != 3:
        raise ValueError("Point cloud vertices must be a Nx3 array")

    source_idx = int(max(0, min(source_idx, V.shape[0] - 1)))

    if solver is None:
        solver = pp3d.PointCloudHeatSolver(V)

    dists = solver.compute_distance(source_idx)
    log_map = solver.compute_log_map(source_idx)
    return {
        "uv": log_map,
        "dists": dists,
    }

@torch.no_grad()
def get_vertex_embedding(mesh_path, pipeline, device="cpu", mesh=None):
    """Encode geometry once for repeated queries on the same shape."""
    if mesh is None:
        mesh = load_mesh_safe(mesh_path)
    inputs = encode_geometry(mesh.vertices.copy(), mesh.vertex_normals.copy())
    result = pipeline.cpu().make_prediction(inputs, only_return_embedding=True)
    pipeline.to(device)
    return result, mesh


def _get_tangent_basis_torch(normal: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    normal = F.normalize(normal, p=2, dim=0, eps=1e-8)
    if torch.abs(normal[0]) > 0.9:
        arbitrary_vec = torch.tensor([0.0, 1.0, 0.0], dtype=normal.dtype, device=normal.device)
    else:
        arbitrary_vec = torch.tensor([1.0, 0.0, 0.0], dtype=normal.dtype, device=normal.device)
    u = F.normalize(torch.linalg.cross(normal, arbitrary_vec), p=2, dim=0, eps=1e-8)
    v = F.normalize(torch.linalg.cross(normal, u), p=2, dim=0, eps=1e-8)
    return u, v

def _get_ours_local_context(mesh_path: str,
                            source_idx: int,
                            ckpt_path: str,
                            to_cache_mesh_folder: str,
                            device: str = 'cpu',
                            preloaded_data=None,
                            pipeline=None,
                            mesh_infer=None) -> dict:
    if pipeline is None:
        pipeline = pipeline_module.MyPipeline.load_from_checkpoint(ckpt_path).to(device)
        pipeline.eval()
        pipeline.freeze()

    original_normals = None
    if preloaded_data is not None:
        vert_embd = preloaded_data["vert_embd"].to(device)
        mesh_verts = preloaded_data["mesh_verts"].to(device)
        if "original_normals" in preloaded_data:
            original_normals = preloaded_data["original_normals"].to(device)
    else:
        result, original_mesh = get_vertex_embedding(mesh_path, pipeline, device)
        vert_embd = result["embd_all_verts"].to(device)
        mesh_verts = torch.tensor(original_mesh.vertices, dtype=torch.float32, device=device)
        if hasattr(original_mesh, 'vertex_normals') and len(original_mesh.vertex_normals) > source_idx:
            original_normals = torch.tensor(original_mesh.vertex_normals, dtype=torch.float32, device=device)

    if original_normals is None:
        if mesh_infer is None:
            mesh_infer = load_mesh_safe(mesh_path)
        if not hasattr(mesh_infer, 'vertex_normals') or len(mesh_infer.vertex_normals) <= source_idx:
            mesh_infer.vertex_normals = estimate_normals_pca(mesh_infer.vertices)
        original_normals = torch.tensor(mesh_infer.vertex_normals, dtype=torch.float32, device=device)

    source_embd = vert_embd[source_idx:source_idx + 1]
    source_pos = mesh_verts[source_idx:source_idx + 1]
    source_normal = original_normals[source_idx]
    metric_u, metric_v = _get_tangent_basis_torch(source_normal)
    return {
        "pipeline": pipeline,
        "source_embd": source_embd,
        "source_pos": source_pos,
        "source_normal": source_normal,
        "metric_u": metric_u,
        "metric_v": metric_v,
    }

def compute_exp_jacobian_metrics_ours(mesh_path: str,
                                      source_idx: int,
                                      ckpt_path: str,
                                      to_cache_mesh_folder: str,
                                      device: str = 'cpu',
                                      preloaded_data=None,
                                      pipeline=None,
                                      mesh_infer=None) -> dict:
    ctx = _get_ours_local_context(
        mesh_path=mesh_path,
        source_idx=source_idx,
        ckpt_path=ckpt_path,
        to_cache_mesh_folder=to_cache_mesh_folder,
        device=device,
        preloaded_data=preloaded_data,
        pipeline=pipeline,
        mesh_infer=mesh_infer,
    )
    zero_uv = torch.zeros(2, dtype=torch.float32, device=ctx["source_pos"].device)

    def exp_raw_uv_to_uv(uv_2d: torch.Tensor) -> torch.Tensor:
        tangent_3d = uv_2d[0] * ctx["metric_u"] + uv_2d[1] * ctx["metric_v"]
        tangent_3d = tangent_3d.unsqueeze(0)
        vec_encoded = ctx["pipeline"].mapping_PE(tangent_3d)
        pred_delta_pos = ctx["pipeline"].film_A(vec_encoded, ctx["source_embd"])
        pred_pos = pred_delta_pos + ctx["source_pos"]
        disp = pred_pos[0] - ctx["source_pos"][0]
        return torch.stack([
            torch.dot(disp, ctx["metric_u"]),
            torch.dot(disp, ctx["metric_v"]),
        ])

    J = torch.autograd.functional.jacobian(exp_raw_uv_to_uv, zero_uv)
    eye = torch.eye(2, dtype=J.dtype, device=J.device)
    return {
        "jacobian": J.detach().cpu().numpy(),
        "error_fro": float(torch.linalg.norm(J - eye).item()),
    }

def compute_log_jacobian_metrics_ours(mesh_path: str,
                                      source_idx: int,
                                      ckpt_path: str,
                                      to_cache_mesh_folder: str,
                                      device: str = 'cpu',
                                      preloaded_data=None,
                                      pipeline=None,
                                      mesh_infer=None) -> dict:
    ctx = _get_ours_local_context(
        mesh_path=mesh_path,
        source_idx=source_idx,
        ckpt_path=ckpt_path,
        to_cache_mesh_folder=to_cache_mesh_folder,
        device=device,
        preloaded_data=preloaded_data,
        pipeline=pipeline,
        mesh_infer=mesh_infer,
    )
    zero_uv = torch.zeros(2, dtype=torch.float32, device=ctx["source_pos"].device)

    def log_raw_uv_to_uv(uv_2d: torch.Tensor) -> torch.Tensor:
        query = ctx["source_pos"][0] + uv_2d[0] * ctx["metric_u"] + uv_2d[1] * ctx["metric_v"]
        pred_vec = pipeline_module.position_to_tangent_vec_v2(
            query.unsqueeze(0),
            ctx["source_embd"],
            ctx["source_pos"],
            film_network=ctx["pipeline"].film_B,
        )
        uv_query = remove_component_of_vector_and_project_to_plane(pred_vec, normal=ctx["source_normal"])
        return uv_query[0]

    J = torch.autograd.functional.jacobian(log_raw_uv_to_uv, zero_uv)
    eye = torch.eye(2, dtype=J.dtype, device=J.device)
    return {
        "jacobian": J.detach().cpu().numpy(),
        "error_fro": float(torch.linalg.norm(J - eye).item()),
    }

def compute_log_map_ours_point_cloud(mesh_path, source_idx, ckpt_path, to_cache_mesh_folder, device='cpu', local_radius=0.25, override_vertices=None, override_faces=None, preloaded_data=None, pipeline=None, mesh_infer=None) -> dict:
    """
    我们的方法计算 log map。
    return: [N, 2] 的 log map（纹理坐标）
    """
    if pipeline is None:
        pipeline = pipeline_module.MyPipeline.load_from_checkpoint(ckpt_path).to(device)
        pipeline.eval()
        pipeline.freeze()

    # If override geometry is provided, compute embeddings directly without cache
    if override_vertices is not None:
        from evaluation.lib.utils import load_mesh_safe
        import trimesh as _trimesh
        V_np = np.asarray(override_vertices)
        if override_faces is None:
            F_np = np.empty((0, 3), dtype=np.int64)
        else:
            F_np = np.asarray(override_faces)
        original_mesh = _trimesh.Trimesh(vertices=V_np, faces=F_np, process=False)
        original_verts = torch.tensor(original_mesh.vertices, dtype=torch.float32)
        if hasattr(original_mesh, 'vertex_normals') and original_mesh.vertex_normals.shape[0] == original_verts.shape[0]:
            original_normals = torch.tensor(original_mesh.vertex_normals, dtype=torch.float32)
        else:
            original_normals = torch.ones_like(original_verts)
        result, _ = get_vertex_embedding(mesh_path, pipeline, device, original_mesh)
        vert_embd = result["embd_all_verts"].to(device)
        mesh_verts = original_verts.to(device)
    else:
        # Check preloaded data
        if preloaded_data is not None:
            vert_embd = preloaded_data["vert_embd"].to(device)
            mesh_verts = preloaded_data["mesh_verts"].to(device)
            # Use original_mesh from preloaded data to get normals later
            # But we can also store normals in preloaded_data
            original_normals = preloaded_data.get("original_normals")
            if original_normals is not None:
                original_normals = original_normals.to(device)
        else:
            # Standalone call
            result, original_mesh = get_vertex_embedding(mesh_path, pipeline, device)
            vert_embd = result["embd_all_verts"].to(device)       # (V, E)
            mesh_verts = torch.tensor(original_mesh.vertices, dtype=torch.float32).to(device)  # (V, 3)
            if hasattr(original_mesh, 'vertex_normals') and len(original_mesh.vertex_normals) == len(mesh_verts):
                original_normals = torch.tensor(original_mesh.vertex_normals, dtype=torch.float32).to(device)
            else:
                original_normals = None

    # 开始！
    source_point_embd = vert_embd[source_idx:source_idx+1]  # (1, E) 源点嵌入向量
    source_point_position = mesh_verts[source_idx:source_idx+1]  # (1, 3) 源点位置

    if override_vertices is not None:
        source_normal = torch.ones(3, dtype=torch.float32, device=device)
    elif preloaded_data is not None and "original_normals" in preloaded_data:
        # Use preloaded normals (fastest)
        source_normal = preloaded_data["original_normals"][source_idx].to(device)
    else:
        # Fallback to loading mesh if not available (should be avoided if optimized)
        # But wait, we didn't load original_mesh if preloaded_data is used
        if 'original_mesh' in locals():
             source_normal = torch.tensor(original_mesh.vertex_normals[source_idx], dtype=torch.float32).to(device)
        elif mesh_infer is not None and hasattr(mesh_infer, 'vertex_normals') and len(mesh_infer.vertex_normals) > source_idx:
             source_normal = torch.tensor(mesh_infer.vertex_normals[source_idx], dtype=torch.float32).to(device)
        else:
             # Just load mesh for normal? Expensive but correct fallback
             from evaluation.lib.utils import load_mesh_safe
             mesh_tmp = load_mesh_safe(mesh_path)
             if not hasattr(mesh_tmp, 'vertex_normals') or len(mesh_tmp.vertex_normals) <= source_idx:
                 from evaluation.lib.utils import estimate_normals_pca
                 mesh_tmp.vertex_normals = estimate_normals_pca(mesh_tmp.vertices)
             source_normal = torch.tensor(mesh_tmp.vertex_normals[source_idx], dtype=torch.float32).to(device)

    # --- Optimization: Filter vertices by Euclidean distance ---
    # Only compute LogMap for vertices within local_radius (Euclidean)
    # Geodesic distance >= Euclidean distance, so if Euc > radius, Geo > radius
    euclidean_dist = torch.norm(mesh_verts - source_point_position, dim=1)
    # Use a slightly larger threshold to be safe (e.g., 1.1x) or just local_radius
    # The requirement is that we want to accurately compute logmap for points where geodesic dist < local_radius.
    # Points with Euc dist > local_radius definitely have Geodesic dist > local_radius, so we can skip them.
    # However, points with Euc < local_radius MIGHT have Geodesic > local_radius (e.g. spiral), but we must compute to know.
    mask_to_compute = euclidean_dist <= local_radius

    # Initialize result arrays with default "invalid" values
    texture_mapping_coord = torch.zeros((mesh_verts.shape[0], 2), dtype=torch.float32, device=device)
    # Fill with 999 (or some large number) for filtered out points.
    # But wait, logic below sets > local_radius to 999. So we can just init with 0 and let mask handle it?
    # No, we need to distinguish "computed 0" vs "skipped".
    # Actually, the logic below is:
    # dists_coord = torch.norm(texture_mapping_coord, dim=1)
    # texture_mapping_coord[dists_coord > local_radius] = 999
    # So if we set skipped points to something large, they will be handled correctly.

    # Let's set everything to 999 first?
    # Or just zero, and then apply mask at the end.
    # But if we don't compute, result_vec will be missing.

    # We only run inference on masked points
    indices_to_compute = torch.nonzero(mask_to_compute).squeeze(1)

    loss3_val = 0.0
    loss4_val = 0.0

    if indices_to_compute.numel() > 0:
        mesh_verts_subset = mesh_verts[indices_to_compute].clone().detach().requires_grad_(True)
        source_embd_repeated = source_point_embd.repeat(mesh_verts_subset.shape[0], 1)

        result_vec_subset = pipeline_module.position_to_tangent_vec_v2(
            mesh_verts_subset,
            source_embd_repeated,
            source_point_position,
            film_network=pipeline.film_B
        )

        # Calculate Jacobian Metrics (Loss 3 & Loss 4)
        # LogMap: Position -> Vector
        # We want this mapping to be Isometric (Scaling Loss) and Conformal (Shear Loss)
        # Note: compute_combined_jacobian_loss_2 expects (y_output, x_input)
        loss3, loss4 = compute_combined_jacobian_loss_2(result_vec_subset, mesh_verts_subset)
        loss3_val = loss3.item()
        loss4_val = loss4.item()

        # Project back to full size array?
        # Actually we need texture_mapping_coord for these points.
        texture_mapping_coord_subset = remove_component_of_vector_and_project_to_plane(result_vec_subset, normal=source_normal)

        # Scatter back to full array
        # Initialize full array with a value that indicates "far away"
        # We can use (999, 999) as a placeholder for "far away"
        texture_mapping_coord.fill_(999.0)
        texture_mapping_coord[indices_to_compute] = texture_mapping_coord_subset
    else:
        texture_mapping_coord.fill_(999.0)

    # Post-processing (Filtering)
    # 1. Filter by LogMap L2 norm (Geodesic distance approximation)
    dists_coord = torch.norm(texture_mapping_coord, dim=1)
    texture_mapping_coord[dists_coord > local_radius * 1.2] = 999  # 1.2 倍半径，给予一点容错

    # 2. Filter by Euclidean distance (Redundant but keeps consistency with original code logic)
    # euclidean_dist_mask = euclidean_dist > local_radius
    # texture_mapping_coord[euclidean_dist_mask] = 999
    # (This is already handled by mask_to_compute and initialization)

    # 计算 dists（测地线距离），即 texture_mapping_coord 的 L2 范数
    dists = torch.norm(texture_mapping_coord, dim=1)

    return {
        "uv": texture_mapping_coord.cpu().detach().numpy(),
        "dists": dists.cpu().detach().numpy(),
        "loss3": loss3_val,
        "loss4": loss4_val,
    }

def stitching_point_cloud_log_map(func: callable, mesh_path: str, source_idx: int, local_radius: float, max_depth: int) -> np.ndarray:
    """
    通过平行传输，将点云的 log map 结果进行拼接。
    func: callable, 计算局部 log map 的函数，签名为 func(pt_idx) -> np.ndarray
    """
    from evaluation.lib.utils import load_mesh_safe
    mesh = load_mesh_safe(mesh_path)
    if hasattr(mesh, 'faces') and mesh.faces.shape[0] > 0:
        V, F = mesh.vertices, mesh.faces
    else:
        V, F = mesh.vertices, np.empty((0, 3), dtype=np.int32)
    return compute_stitched_log_map_smooth(V=V, F=F, log_map_func=func,
                                         source_idx=source_idx,
                                         local_radius=local_radius,
                                         max_depth=max_depth    )

def compute_exponential_map_simple_point_cloud(vertices: np.ndarray, source_idx: int, tangent_vectors: np.ndarray) -> np.ndarray:
    """
    A simple heuristic method for ExpMap: Linear projection.
    Steps along the tangent vector in 3D space, then projects to the nearest point on the manifold.
    P_new = NearestNeighbor(P_source + v_tangent)

    Args:
        vertices: (N, 3) point cloud
        source_idx: index of source point
        tangent_vectors: (M, 3) tangent vectors in 3D global coordinates (already rotated by basis)

    Returns:
        projected_points: (M, 3) estimated positions
    """
    source_pos = vertices[source_idx]

    # 1. Linear step in 3D
    estimated_positions = source_pos + tangent_vectors

    # 2. Find nearest neighbor on the manifold
    from scipy.spatial import cKDTree
    tree = cKDTree(vertices)

    # Query nearest neighbors
    # k=1 is sufficient for "Simple Projection"
    dists, idxs = tree.query(estimated_positions, k=1)

    # The result is simply the nearest vertex
    projected_points = vertices[idxs]

    return projected_points

def compute_exponential_map_heuristic_point_cloud(
    vertices: np.ndarray,
    source_idx: int,
    tangent_vectors: np.ndarray,
    step_size_factor: float = 0.5,
    max_steps: int = 100
) -> np.ndarray:
    """
    Computes a heuristic exponential map on a point cloud by "walking" along the surface.

    Args:
        vertices: (N, 3) point cloud
        source_idx: index of source point
        tangent_vectors: (K, 3) vectors in the tangent plane at source.
                         Their length is the geodesic distance to travel.

    Returns:
        mapped_points: (K, 3) estimated endpoints
    """
    from scipy.spatial import cKDTree

    # 1. Build KDTree for nearest neighbor search
    tree = cKDTree(vertices)

    # 2. Estimate average edge length for step size
    # KNN=6 for local density estimation
    dists, _ = tree.query(vertices[source_idx], k=7)
    avg_edge_len = np.mean(dists[1:])
    step_size = avg_edge_len * step_size_factor
    if step_size < 1e-6: step_size = 0.001

    source_pos = vertices[source_idx]

    mapped_points = []

    for v in tangent_vectors:
        total_dist = np.linalg.norm(v)
        if total_dist < 1e-9:
            mapped_points.append(source_pos)
            continue

        current_pos = source_pos.copy()
        current_dir = v / total_dist
        dist_traveled = 0.0

        # Walk
        for _ in range(max_steps):
            if dist_traveled >= total_dist:
                break

            # Determine step length
            remaining = total_dist - dist_traveled
            this_step = min(step_size, remaining)

            # 1. Trial Step in current direction
            trial_pos = current_pos + current_dir * this_step

            # 2. Project to Manifold (Find nearest point)
            # Query nearest neighbor
            _, idx = tree.query(trial_pos, k=1)
            nearest_p = vertices[idx]

            # Estimate normal at nearest_p
            _, n_idxs = tree.query(nearest_p, k=6)
            local_patch = vertices[n_idxs]
            centered = local_patch - np.mean(local_patch, axis=0)
            u, s, vh = np.linalg.svd(centered)
            normal = vh[2, :] # normal is last eigenvector

            # Project trial_pos onto the plane defined by (nearest_p, normal)
            vec_to_nearest = trial_pos - nearest_p
            dist_ortho = np.dot(vec_to_nearest, normal)
            projected_pos = trial_pos - dist_ortho * normal

            # Update direction for next step
            new_dir = current_dir - np.dot(current_dir, normal) * normal
            norm_new_dir = np.linalg.norm(new_dir)
            if norm_new_dir > 1e-9:
                new_dir = new_dir / norm_new_dir
            else:
                pass

            current_pos = projected_pos
            current_dir = new_dir
            dist_traveled += this_step

        mapped_points.append(current_pos)

    return np.array(mapped_points)

def compute_exponential_map_ours(mesh_path: str,
                               source_idx: int,
                               tangent_vectors: torch.Tensor,
                               ckpt_path: str,
                               to_cache_mesh_folder: str,
                               device: str = 'cpu',
                               preloaded_data=None,
                               pipeline=None) -> np.ndarray:
    """
    使用我们的方法计算 Exponential Map (从切平面向量映射回3D空间位置)。
    """
    if pipeline is None:
        pipeline = pipeline_module.MyPipeline.load_from_checkpoint(ckpt_path).to(device)
        pipeline.eval()
        pipeline.freeze()

    if preloaded_data is not None:
        vert_embd = preloaded_data["vert_embd"].to(device)
        mesh_verts = preloaded_data["mesh_verts"].to(device)
    else:
        # 预处理数据 (加载 embedding)
        result, original_mesh = get_vertex_embedding(mesh_path, pipeline, device)
        vert_embd = result["embd_all_verts"].to(device)       # (V, E)
        mesh_verts = torch.tensor(original_mesh.vertices, dtype=torch.float32).to(device)  # (V, 3)

    source_point_embd = vert_embd[source_idx:source_idx+1]  # (1, E)
    source_point_position = mesh_verts[source_idx:source_idx+1]  # (1, 3)

    # 准备输入
    # tangent_vectors shape: (N, 3)
    tangent_vectors = tangent_vectors.to(device).requires_grad_(True)
    num_queries = tangent_vectors.shape[0]

    enhanced_condition = source_point_embd.repeat(num_queries, 1) # (N, E)

    # ExpMap 计算逻辑 (参考 pipeline.make_prediction)
    # vec_encoded = self.mapping_PE(ground_truth_vec)
    # pred_delta_pos = self.film_A(vec_encoded, enhanced_condition)
    # pred_position = pred_delta_pos + src_point_position

    vec_encoded = pipeline.mapping_PE(tangent_vectors)
    pred_delta_pos = pipeline.film_A(vec_encoded, enhanced_condition)
    pred_positions = pred_delta_pos + source_point_position
    pred_positions_before_proj = pred_delta_pos + source_point_position # [Added] for visualization

    # Jacobian Metrics
    # ExpMap: Vector -> Position
    # We want this mapping to be Isometric (Scaling Loss) and Conformal (Shear Loss)
    loss3, loss4 = compute_combined_jacobian_loss_2(pred_positions, tangent_vectors)

    # --- Post-processing: Project to Manifold with Local Normal ---
    # Convert to numpy for KDTree (unless we implement torch knn)
    pred_positions_np = pred_positions.detach().cpu().numpy()
    mesh_verts_np = mesh_verts.detach().cpu().numpy()

    from scipy.spatial import cKDTree
    tree = cKDTree(mesh_verts_np)

    # 1. Find K nearest neighbors
    K = 6
    dists, idxs = tree.query(pred_positions_np, k=K) # idxs: (N, K)

    projected_points = []
    normals_debug = []

    for i in range(pred_positions_np.shape[0]):
        # Local patch
        patch_idxs = idxs[i]
        patch_pts = mesh_verts_np[patch_idxs] # (K, 3)
        nearest_p = patch_pts[0] # The very closest point

        # Estimate normal via PCA
        centered = patch_pts - np.mean(patch_pts, axis=0)
        u, s, vh = np.linalg.svd(centered)
        normal = vh[2, :] # normal is last eigenvector
        # Orient normal? Not strictly necessary for projection plane, but good for debugging.
        # Assume general outward direction or consistent with something?
        # For projection P' = P - dot(P-C, n) * n, the sign of n cancels out.

        # Project pred_positions_np[i] onto the plane defined by (nearest_p, normal)
        p_curr = pred_positions_np[i]
        vec_to_plane = p_curr - nearest_p
        dist_ortho = np.dot(vec_to_plane, normal)
        p_proj = p_curr - dist_ortho * normal

        projected_points.append(p_proj)
        normals_debug.append(normal)

    projected_points = np.array(projected_points)
    normals_debug = np.array(normals_debug)

    return {
        "projected": projected_points,
        "before_proj": pred_positions_before_proj.detach().cpu().numpy(),
        "raw": pred_positions_np,
        "normals": normals_debug,
        "loss3": loss3.item(),
        "loss4": loss4.item()
    }
