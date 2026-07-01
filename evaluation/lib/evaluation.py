import numpy as np
import trimesh
import torch
import potpourri3d as pp3d
from src.align_uv import align_uv_procrustes, compute_log_map_metrics, compute_angular_distortion, compute_distance_distortion
from .methods import (
    compute_log_map_potpourri3d_mesh,
    compute_log_map_potpourri3d_point_cloud,
    compute_log_map_ours_point_cloud,
    compute_log_map_simple_point_cloud,
    compute_exponential_map_ours,
    compute_exponential_map_heuristic_point_cloud,
    compute_exponential_map_simple_point_cloud,
    compute_exp_jacobian_metrics_ours,
    compute_log_jacobian_metrics_ours,
)
from evaluation.lib.utils import load_mesh_safe, get_tangent_basis, generate_tangent_grid, interpolate_attributes_barycentric
from scipy.spatial import cKDTree

import time

def get_bijective_mask(pos, uv, k=5, dist_threshold=0.1):
    """
    Filter out cut locus / ambiguous regions where adjacent 3D points
    map to very different UV coordinates.
    pos: (N, 3) numpy array
    uv: (N, 2) numpy array
    Returns: (N,) boolean numpy array
    """
    tree = cKDTree(pos)
    # query k+1 to include self
    dists, indices = tree.query(pos, k=k+1)

    neighbor_indices = indices[:, 1:] # (N, k)

    uv_self = uv[:, None, :] # (N, 1, 2)
    uv_neighbors = uv[neighbor_indices] # (N, k, 2)

    dists_in_uv = np.linalg.norm(uv_neighbors - uv_self, axis=2) # (N, k)
    max_divergence = dists_in_uv.max(axis=1) # (N,)

    return max_divergence < dist_threshold

def one_test_on_mesh(infer_mesh_path: str,
                     eval_mesh_path: str,
                     source_idx: int,
                     ckpt_path: str,
                     to_cache_mesh_folder: str,
                     geodesic_compare_dist: float = 0.2,
                     stitching: bool = False,
                     device: str = 'cpu',
                     exp_map_radius: float = 0.25,
                     exp_map_grid_res: int = 30,
                     solver=None,
                     preloaded_data=None,
                     pipeline=None,
                     mesh_infer=None,
                     mesh_eval=None):
    """
    stitching: bool, 是否对 ours 方法进行拼接
    infer_mesh_path: 输入 mesh (或点云) 路径，用于预测
    eval_mesh_path: 评估 mesh 路径，用于 GT
    mesh_infer: 可选，预加载的 infer mesh 对象
    mesh_eval: 可选，预加载的 eval mesh 对象
    """
    # Initialize timings
    time_log_map_heat = 0.0
    time_log_map_ours = 0.0
    time_log_map_simple = 0.0
    time_exp_map_ours = 0.0
    time_exp_map_heuristic = 0.0
    time_exp_map_simple = 0.0

    # Load Meshes
    if mesh_infer is None:
        mesh_infer = load_mesh_safe(infer_mesh_path)
    if mesh_eval is None:
        mesh_eval = load_mesh_safe(eval_mesh_path)

    # Find corresponding source index on Eval Mesh
    source_pos_infer = mesh_infer.vertices[source_idx]

    # Use KDTree to find nearest neighbor on Eval Mesh
    # Note: If eval_mesh is huge, building tree every time is slow.
    # Ideally tree should be passed in or cached, but for now we build it.
    # Assuming eval_mesh is not too big or this function is called once per mesh in main loop (wait, it's called in loop).
    # But one_test_on_mesh is called RANDOM_SRC_POINT_NUM times.
    # We should probably move tree building out if possible, but let's keep it simple for now or use a quick check.
    # Actually, cKDTree creation is fast enough for <100k points usually.
    tree_eval = cKDTree(mesh_eval.vertices)
    _, source_idx_eval = tree_eval.query(source_pos_infer)

    # --- 1. Log Map Evaluation ---
    # Heat (GT) - Must be computed on Eval Mesh (Surface)
    pot_mesh_result_gt = compute_log_map_potpourri3d_mesh(mesh_eval, source_idx_eval, mask_threshold=geodesic_compare_dist)

    # Predictions (on Infer Mesh/Point Cloud)

    # Heat PC (Baseline) - on Infer Mesh
    start_time = time.time()
    pot_pc_result_infer = compute_log_map_potpourri3d_point_cloud(infer_mesh_path, source_idx, solver=solver)
    time_log_map_heat = time.time() - start_time

    # Simple Baseline - on Infer Mesh
    start_time = time.time()
    simple_pc_result_infer = compute_log_map_simple_point_cloud(mesh_infer, source_idx)
    time_log_map_simple = time.time() - start_time

    # Ours - on Infer Mesh
    start_time = time.time()
    ours_pc_result_infer = compute_log_map_ours_point_cloud(
        mesh_path=infer_mesh_path,
        source_idx=source_idx,
        ckpt_path=ckpt_path,
        to_cache_mesh_folder=to_cache_mesh_folder,
        device=device,
        #local_radius=exp_map_radius,   #TODO: 检查这一行是否会影响性能
        preloaded_data=preloaded_data,
        pipeline=pipeline,
        mesh_infer=mesh_infer # Pass the pre-loaded mesh
    )
    time_log_map_ours = time.time() - start_time

    # Interpolate Predictions to Eval Mesh for comparison
    # We transfer UVs from Infer Mesh to Eval Mesh
    # Using Inverse Distance Weighting (IDW) or similar

    uv_heat_eval = interpolate_attributes_barycentric(mesh_infer.vertices, mesh_eval.vertices, pot_pc_result_infer["uv"])
    uv_simple_eval = interpolate_attributes_barycentric(mesh_infer.vertices, mesh_eval.vertices, simple_pc_result_infer["uv"])
    uv_ours_eval = interpolate_attributes_barycentric(mesh_infer.vertices, mesh_eval.vertices, ours_pc_result_infer["uv"])

    # 仅比较距离小于 GEODESIC_COMPARE_DIST 的点 (on Eval Mesh)

    # 1. Euclidean Distance (Preprocessing Filter) - on Eval Mesh
    dist_euclidean = np.linalg.norm(mesh_eval.vertices - mesh_eval.vertices[source_idx_eval], axis=1)

    uv_gt_all = pot_mesh_result_gt["uv"]

    # Get mask for bijective regions (exclude cut locus)
    bijective_mask_gt = get_bijective_mask(mesh_eval.vertices, uv_gt_all)

    # 2. GT Mask (Geodesic Radius + Cut Locus Validity) - on Eval Mesh
    mask_gt = (pot_mesh_result_gt["dists"] < geodesic_compare_dist) & pot_mesh_result_gt["mask"] & bijective_mask_gt

    def evaluate_algo(uv_pred_eval, name):
        # 3. Algo Mask (Euclidean Radius + Predicted UV Radius)
        # Note: uv_pred_eval is already on Eval Mesh
        pred_geodesic_dists = np.linalg.norm(uv_pred_eval, axis=1)
        mask_algo = (dist_euclidean < geodesic_compare_dist) & (pred_geodesic_dists < geodesic_compare_dist)

        # Metrics: Precision (Validity) & Recall (Coverage)
        intersection = mask_algo & mask_gt
        n_intersection = intersection.sum()

        precision = n_intersection / max(mask_algo.sum(), 1)
        recall = n_intersection / max(mask_gt.sum(), 1)

        if n_intersection == 0:
            return 0.0, 0.0, 0.0, 0.0, precision, recall

        # L2 Error on Intersection
        metrics = compute_log_map_metrics(uv_gt_all[intersection], uv_pred_eval[intersection], allow_translation=False)

        # Geodesic distance MRE: compare predicted radial distance against GT geodesic distance.
        gt_geodesic_dists = pot_mesh_result_gt["dists"]
        rel_mask = intersection & (gt_geodesic_dists > 1e-8)
        if np.any(rel_mask):
            geodesic_mre = np.mean(
                np.abs(pred_geodesic_dists[rel_mask] - gt_geodesic_dists[rel_mask]) /
                np.maximum(gt_geodesic_dists[rel_mask], 1e-8)
            )
        else:
            geodesic_mre = 0.0

        # Angular Distortion
        # Create a mask for all vertices that are valid
        # We need to filter by geodesic distance on Eval Mesh.
        # mask_gt is boolean (N,)
        # Note: compute_angular_distortion expects full arrays and an optional mask.
        # But here we are inside evaluate_algo, where we have full arrays.
        # uv_pred_eval is (N, 2).

        # We use mask_gt as valid_mask.
        # mask_gt = (dist < radius) & (valid_cut_locus)
        _, mean_distortion = compute_angular_distortion(mesh_eval.vertices, mesh_eval.faces, uv_pred_eval, valid_mask=mask_gt)

        # Distance Distortion
        mean_dist_distortion = compute_distance_distortion(mesh_eval.vertices, mesh_eval.faces, uv_pred_eval, valid_mask=mask_gt)

        return metrics["geo_l1"], geodesic_mre, mean_distortion, mean_dist_distortion, precision, recall

    # Evaluate Heat
    geo_heat, geo_mre_heat, ang_dist_heat, dist_dist_heat, prec_heat, rec_heat = evaluate_algo(uv_heat_eval, "Heat")

    # Evaluate Ours
    geo_ours, geo_mre_ours, ang_dist_ours, dist_dist_ours, prec_ours, rec_ours = evaluate_algo(uv_ours_eval, "Ours")

    # Evaluate Simple
    geo_simple, geo_mre_simple, ang_dist_simple, dist_dist_simple, prec_simple, rec_simple = evaluate_algo(uv_simple_eval, "Simple")

    log_map_results = {
        "log_map_geo_error_heat": geo_heat,
        "log_map_geo_error_ours": geo_ours,
        "log_map_geo_error_simple": geo_simple,

        "log_map_geo_mre_heat": geo_mre_heat,
        "log_map_geo_mre_ours": geo_mre_ours,
        "log_map_geo_mre_simple": geo_mre_simple,

        "log_map_ang_dist_heat": ang_dist_heat,
        "log_map_ang_dist_ours": ang_dist_ours,
        "log_map_ang_dist_simple": ang_dist_simple,

        "log_map_dist_dist_heat": dist_dist_heat,
        "log_map_dist_dist_ours": dist_dist_ours,
        "log_map_dist_dist_simple": dist_dist_simple,

        "log_map_precision_heat": prec_heat,
        "log_map_precision_ours": prec_ours,
        "log_map_precision_simple": prec_simple,

        "log_map_recall_heat": rec_heat,
        "log_map_recall_ours": rec_ours,
        "log_map_recall_simple": rec_simple,
    }

    # --- 2. Exp Map Evaluation ---
    exp_map_l2_error = 0.0
    exp_map_l2_error_heuristic = 0.0
    exp_map_l2_error_simple = 0.0
    try:
        # Prepare Source Info (Infer Mesh)
        # Note: We use Infer Mesh normals to define tangent plane for prediction
        if hasattr(mesh_infer, 'vertex_normals') and len(mesh_infer.vertex_normals) > source_idx:
            source_normal_infer = mesh_infer.vertex_normals[source_idx]
        else:
            # Estimate normal if missing
            # Simple PCA estimation for point cloud
            k_n = 15
            tree_infer = cKDTree(mesh_infer.vertices)
            _, idxs = tree_infer.query(source_pos_infer, k=k_n)
            neighbors = mesh_infer.vertices[idxs]
            centered = neighbors - neighbors.mean(axis=0)
            u_pca, s_pca, vh_pca = np.linalg.svd(centered)
            source_normal_infer = vh_pca[-1] # Normal is the last singular vector

        # Generate Tangent Grid (on Infer Mesh Tangent Plane)
        u, v = get_tangent_basis(source_normal_infer)
        tangent_vectors, uv_coords = generate_tangent_grid(u, v, radius=exp_map_radius, resolution=exp_map_grid_res)
        mask_disk = np.linalg.norm(uv_coords, axis=1) <= exp_map_radius
        tangent_vectors = tangent_vectors[mask_disk]

        # Compute Ours (on Infer Mesh)
        tangent_vectors_tensor = torch.tensor(tangent_vectors, dtype=torch.float32)
        start_time = time.time()
        exp_map_result = compute_exponential_map_ours(
            mesh_path=infer_mesh_path,
            source_idx=source_idx,
            tangent_vectors=tangent_vectors_tensor,
            ckpt_path=ckpt_path,
            to_cache_mesh_folder=to_cache_mesh_folder,
            device=device,
            preloaded_data=preloaded_data,
            pipeline=pipeline
        )
        # Extract projected points for evaluation
        mapped_points_ours = exp_map_result["projected"]
        time_exp_map_ours = time.time() - start_time

        # Compute Heuristic (on Infer Mesh)
        start_time = time.time()
        mapped_points_heuristic = compute_exponential_map_heuristic_point_cloud(
            vertices=mesh_infer.vertices,
            source_idx=source_idx,
            tangent_vectors=tangent_vectors,
            step_size_factor=0.5
        )
        time_exp_map_heuristic = time.time() - start_time

        # Compute Simple (on Infer Mesh)
        start_time = time.time()
        mapped_points_simple = compute_exponential_map_simple_point_cloud(
            vertices=mesh_infer.vertices,
            source_idx=source_idx,
            tangent_vectors=tangent_vectors
        )
        time_exp_map_simple = time.time() - start_time

        # Compute GT (Geodesic Tracing on Eval Mesh)
        # Problem: We have tangent vectors in Infer Mesh's tangent plane.
        # We need to map them to Eval Mesh's tangent plane at source_idx_eval.
        # Assumption: Infer Mesh and Eval Mesh are aligned, so normals should be similar.
        # We can project the tangent vectors onto Eval Mesh's tangent plane.

        if hasattr(mesh_eval, 'vertex_normals') and len(mesh_eval.vertex_normals) > source_idx_eval:
            source_normal_eval = mesh_eval.vertex_normals[source_idx_eval]
        else:
            source_normal_eval = np.array([0, 0, 1]) # Should not happen for proper mesh

        # Project tangent vectors
        # v_proj = v - dot(v, n) * n
        # But wait, we want to maintain the "direction" and "magnitude" as much as possible.
        # If the normals are very different, the comparison is invalid.
        # For now, we assume they are close.

        tracer = pp3d.GeodesicTracer(mesh_eval.vertices, mesh_eval.faces)
        gt_endpoints = []
        for vec in tangent_vectors:
            # Project vec to be orthogonal to source_normal_eval
            vec_proj = vec - np.dot(vec, source_normal_eval) * source_normal_eval
            # Normalize to match original length? Or just keep projection?
            # Strictly speaking, ExpMap takes a vector in TpM.
            # We treat the input vector 'vec' as a 3D vector.
            # We project it to TpM_eval.

            if np.linalg.norm(vec_proj) > 1e-6:
                # Rescale to original length?
                # If we consider 'vec' as a physical displacement, we might want to preserve length.
                # vec_proj = vec_proj / np.linalg.norm(vec_proj) * np.linalg.norm(vec)
                pass

            path = tracer.trace_geodesic_from_vertex(source_idx_eval, vec_proj)
            if len(path) > 0:
                gt_endpoints.append(path[-1])
            else:
                gt_endpoints.append(mesh_eval.vertices[source_idx_eval])
        gt_endpoints = np.array(gt_endpoints)

        # Calculate Error (L2 in 3D space)
        # Note: mapped_points are in 3D. gt_endpoints are in 3D.
        if len(gt_endpoints) > 0:
            if len(mapped_points_ours) == len(gt_endpoints):
                errors = np.linalg.norm(mapped_points_ours - gt_endpoints, axis=1)
                exp_map_l2_error = np.mean(errors)

            if len(mapped_points_heuristic) == len(gt_endpoints):
                errors_h = np.linalg.norm(mapped_points_heuristic - gt_endpoints, axis=1)
                exp_map_l2_error_heuristic = np.mean(errors_h)

            if len(mapped_points_simple) == len(gt_endpoints):
                errors_s = np.linalg.norm(mapped_points_simple - gt_endpoints, axis=1)
                exp_map_l2_error_simple = np.mean(errors_s)

        # --- 3. Retraction Checks ---

        # Helper function for dExp check
        def check_dexp_error(exp_func, *args, **kwargs):
            try:
                # Small perturbations
                eps = max(exp_map_radius * 0.001, 1e-4)
                angles = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
                uv_small = np.stack([eps * np.cos(angles), eps * np.sin(angles)], axis=1)

                # Tangent vectors in 3D
                metric_u, metric_v = get_tangent_basis(mesh_infer.vertex_normals[source_idx])
                tangent_small = uv_small[:, 0:1] * metric_u[None, :] + uv_small[:, 1:2] * metric_v[None, :]

                # Call ExpMap
                # Note: different exp_funcs have different signatures
                # We assume wrapper handles this or we adapt

                if exp_func == compute_exponential_map_ours:
                    # Specific call for Ours
                    small_result = exp_func(
                        mesh_path=infer_mesh_path,
                        source_idx=source_idx,
                        tangent_vectors=torch.tensor(tangent_small, dtype=torch.float32),
                        ckpt_path=ckpt_path,
                        to_cache_mesh_folder=to_cache_mesh_folder,
                        device=device,
                        preloaded_data=preloaded_data,
                        pipeline=pipeline
                    )
                    projected = small_result["projected"]
                elif exp_func == compute_exponential_map_heuristic_point_cloud:
                    # Heuristic
                    projected = exp_func(mesh_infer.vertices, source_idx, tangent_small, step_size_factor=0.5)
                elif exp_func == compute_exponential_map_simple_point_cloud:
                    # Simple
                    projected = exp_func(mesh_infer.vertices, source_idx, tangent_small)
                else:
                    return -1.0

                source_pos_model = mesh_infer.vertices[source_idx]
                disp_small = projected - source_pos_model[None, :]

                # Project back to tangent plane
                uv_small_back = np.stack([
                    np.dot(disp_small, metric_u),
                    np.dot(disp_small, metric_v)
                ], axis=1)

                dexp_rel = np.linalg.norm(uv_small_back - uv_small, axis=1) / (np.linalg.norm(uv_small, axis=1) + 1e-12)
                return float(np.mean(dexp_rel))
            except Exception as e:
                # print(f"Error in check_dexp_error: {e}")
                return -1.0

        # Helper for Exp(0)=x check
        def check_exp_zero(exp_func):
            try:
                source_pos_model = mesh_infer.vertices[source_idx]
                tangent_zero = np.zeros((1, 3), dtype=np.float32)

                if exp_func == compute_exponential_map_ours:
                    zero_result = exp_func(
                        mesh_path=infer_mesh_path,
                        source_idx=source_idx,
                        tangent_vectors=torch.zeros((1, 3), dtype=torch.float32),
                        ckpt_path=ckpt_path,
                        to_cache_mesh_folder=to_cache_mesh_folder,
                        device=device,
                        preloaded_data=preloaded_data,
                        pipeline=pipeline
                    )
                    zero_point = zero_result["projected"][0]
                elif exp_func == compute_exponential_map_heuristic_point_cloud:
                    zero_point = exp_func(mesh_infer.vertices, source_idx, tangent_zero, step_size_factor=0.5)[0]
                elif exp_func == compute_exponential_map_simple_point_cloud:
                    zero_point = exp_func(mesh_infer.vertices, source_idx, tangent_zero)[0]
                else:
                    return -1.0

                return float(np.linalg.norm(zero_point - source_pos_model))
            except Exception:
                return -1.0

        # Ours
        exp_zero_error_ours = -1.0
        exp_diff_error_ours = -1.0
        log_zero_error_ours = -1.0
        log_diff_error_ours = -1.0
        retraction_exp_zero_error_ours = -1.0
        retraction_dexp_error_ours = -1.0
        retraction_logexp_error_ours = -1.0
        retraction_explog_error_ours = -1.0

        if 'ours_pc_result_infer' in locals() and ours_pc_result_infer is not None:
            try:
                # 3.0 Setup
                metric_u, metric_v = get_tangent_basis(mesh_infer.vertex_normals[source_idx])
                source_pos_model = mesh_infer.vertices[source_idx]

                # 3.1 Exp(0) = x (Ours)
                retraction_exp_zero_error_ours = check_exp_zero(compute_exponential_map_ours)
                if retraction_exp_zero_error_ours >= 0:
                    exp_zero_error_ours = retraction_exp_zero_error_ours

                # 3.2 dExp(0) = Id (Ours) via raw Jacobian
                exp_jac_metrics = compute_exp_jacobian_metrics_ours(
                    mesh_path=infer_mesh_path,
                    source_idx=source_idx,
                    ckpt_path=ckpt_path,
                    to_cache_mesh_folder=to_cache_mesh_folder,
                    device=device,
                    preloaded_data=preloaded_data,
                    pipeline=pipeline,
                    mesh_infer=mesh_infer,
                )
                retraction_dexp_error_ours = exp_jac_metrics["error_fro"]
                exp_diff_error_ours = retraction_dexp_error_ours

                log_at_source = ours_pc_result_infer["uv"][source_idx]
                if np.all(np.isfinite(log_at_source)) and np.all(np.abs(log_at_source) < 100.0):
                    log_zero_error_ours = float(np.linalg.norm(log_at_source))

                log_jac_metrics = compute_log_jacobian_metrics_ours(
                    mesh_path=infer_mesh_path,
                    source_idx=source_idx,
                    ckpt_path=ckpt_path,
                    to_cache_mesh_folder=to_cache_mesh_folder,
                    device=device,
                    preloaded_data=preloaded_data,
                    pipeline=pipeline,
                    mesh_infer=mesh_infer,
                )
                log_diff_error_ours = log_jac_metrics["error_fro"]

                # 3.3 Log(Exp(v)) ~ v (using ours_pc_result_infer which is LogMap output)
                # ... (Logic for LogExp / ExpLog specific to ours remains similar or can be modularized if needed for others)
                # Note: Heat/Simple LogMap are also available: pot_pc_result_infer, simple_pc_result_infer
                # But calculating ExpLog for Heat requires Heat ExpMap which we don't have easily for PC?
                # Actually we have heuristic exp map which corresponds to Heat/Geodesic roughly.
                # Let's keep 3.3/3.4 for Ours detailed check as before, but maybe add for others if requested.
                # User asked for Exp(0)=x and dExp(0)=I for others.

                # ... (Keep existing 3.3/3.4 logic for Ours) ...

                # 'mapped_points_ours' are the ExpMap outputs for 'tangent_vectors'.
                # 'ours_pc_result_infer["uv"]' is the LogMap value for every vertex in mesh_infer.

                # Interpolate LogMap at mapped_points_ours
                uv_logexp = interpolate_attributes_barycentric(mesh_infer.vertices, mapped_points_ours, ours_pc_result_infer["uv"])

                # We also need the original 2D vectors corresponding to tangent_vectors
                uv_in = np.stack([
                    np.dot(tangent_vectors, metric_u),
                    np.dot(tangent_vectors, metric_v)
                ], axis=1)

                # Valid mask
                valid_logexp = (
                    np.all(np.isfinite(uv_logexp), axis=1)
                    & np.all(np.abs(uv_logexp) < 100.0, axis=1)
                )

                if np.any(valid_logexp):
                    logexp_abs = np.linalg.norm(uv_logexp[valid_logexp] - uv_in[valid_logexp], axis=1)
                    logexp_den = np.linalg.norm(uv_in[valid_logexp], axis=1) + 1e-12
                    retraction_logexp_error_ours = float(np.mean(logexp_abs / logexp_den))

                # 3.4 Exp(Log(y)) ~ y (Ours)
                # Filter valid LogMap points (e.g. within radius)
                valid_log_mask = (
                    np.all(np.isfinite(ours_pc_result_infer["uv"]), axis=1)
                    & (np.linalg.norm(ours_pc_result_infer["uv"], axis=1) < exp_map_radius)
                )
                valid_indices = np.where(valid_log_mask)[0]

                if len(valid_indices) > 0:
                    sample_size = min(64, len(valid_indices))
                    sample_indices = valid_indices[np.linspace(0, len(valid_indices)-1, sample_size, dtype=int)]
                    target_points = mesh_infer.vertices[sample_indices]
                    uv_samples = ours_pc_result_infer["uv"][sample_indices]
                    tangent_from_log = uv_samples[:, 0:1] * metric_u[None, :] + uv_samples[:, 1:2] * metric_v[None, :]

                    explog_result = compute_exponential_map_ours(
                        mesh_path=infer_mesh_path,
                        source_idx=source_idx,
                        tangent_vectors=torch.tensor(tangent_from_log, dtype=torch.float32),
                        ckpt_path=ckpt_path,
                        to_cache_mesh_folder=to_cache_mesh_folder,
                        device=device,
                        preloaded_data=preloaded_data,
                        pipeline=pipeline
                    )
                    recon_points = explog_result["projected"]
                    explog_abs = np.linalg.norm(recon_points - target_points, axis=1)
                    explog_den = np.linalg.norm(target_points - source_pos_model[None, :], axis=1) + 1e-12
                    valid_explog = explog_den > 1e-6
                    if np.any(valid_explog):
                        retraction_explog_error_ours = float(np.mean(explog_abs[valid_explog] / explog_den[valid_explog]))

            except Exception as e:
                print(f"Error computing Retraction metrics (Ours): {e}")

        # Heuristic (corresponds to Heat/Geodesic in evaluation usually)
        retraction_exp_zero_error_heuristic = check_exp_zero(compute_exponential_map_heuristic_point_cloud)
        retraction_dexp_error_heuristic = check_dexp_error(compute_exponential_map_heuristic_point_cloud)

        # Simple
        retraction_exp_zero_error_simple = check_exp_zero(compute_exponential_map_simple_point_cloud)
        retraction_dexp_error_simple = check_dexp_error(compute_exponential_map_simple_point_cloud)

    except Exception as e:
        print(f"Error computing ExpMap metrics: {e}")
        exp_map_l2_error = -1.0
        exp_map_l2_error_heuristic = -1.0
        exp_map_l2_error_simple = -1.0
        exp_zero_error_ours = -1.0
        exp_diff_error_ours = -1.0
        log_zero_error_ours = -1.0
        log_diff_error_ours = -1.0
        # Initialize retraction errors
        retraction_exp_zero_error_ours = -1.0
        retraction_dexp_error_ours = -1.0
        retraction_logexp_error_ours = -1.0
        retraction_explog_error_ours = -1.0
        retraction_exp_zero_error_heuristic = -1.0
        retraction_dexp_error_heuristic = -1.0
        retraction_exp_zero_error_simple = -1.0
        retraction_dexp_error_simple = -1.0

    # Merge results
    return {
        **log_map_results,
        "exp_map_l2_error_ours": exp_map_l2_error,
        "exp_map_l2_error_heuristic": exp_map_l2_error_heuristic,
        "exp_map_l2_error_simple": exp_map_l2_error_simple,

        "exp_zero_error_ours": exp_zero_error_ours,
        "exp_diff_error_ours": exp_diff_error_ours,
        "log_zero_error_ours": log_zero_error_ours,
        "log_diff_error_ours": log_diff_error_ours,

        "retraction_exp_zero_error_ours": retraction_exp_zero_error_ours,
        "retraction_dexp_error_ours": retraction_dexp_error_ours,
        "retraction_logexp_error_ours": retraction_logexp_error_ours,
        "retraction_explog_error_ours": retraction_explog_error_ours,

        "retraction_exp_zero_error_heuristic": retraction_exp_zero_error_heuristic,
        "retraction_dexp_error_heuristic": retraction_dexp_error_heuristic,

        "retraction_exp_zero_error_simple": retraction_exp_zero_error_simple,
        "retraction_dexp_error_simple": retraction_dexp_error_simple,

        "time_log_map_heat": time_log_map_heat,
        "time_log_map_ours": time_log_map_ours,
        "time_log_map_simple": time_log_map_simple,
        "time_exp_map_ours": time_exp_map_ours,
        "time_exp_map_heuristic": time_exp_map_heuristic,
        "time_exp_map_simple": time_exp_map_simple
    }
