import sys
import os
import trimesh
import numpy as np
import time

# Add project root to sys.path
# Insert project root at the BEGINNING of sys.path to prioritize it over local 'src' directory
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

try:
    import polyscope as ps
    import polyscope.imgui as ps_imgui
    PS_AVAILABLE = True
except ImportError:
    PS_AVAILABLE = False
    print("Polyscope not available, visualization will be skipped.")

# Ensure evaluation is in sys.path
test_code_dir = os.path.dirname(__file__)
if test_code_dir not in sys.path:
    sys.path.append(test_code_dir)

from evaluation.lib.methods import (
    compute_log_map_potpourri3d_mesh,
    compute_log_map_potpourri3d_point_cloud,
    compute_log_map_ours_point_cloud,
    compute_exp_jacobian_metrics_ours,
    compute_log_jacobian_metrics_ours,
    stitching_point_cloud_log_map,
    compute_exponential_map_ours,
    compute_exponential_map_heuristic_point_cloud,
    compute_log_map_simple_point_cloud,
    compute_exponential_map_simple_point_cloud
)
from evaluation.lib.utils import get_tangent_basis, generate_tangent_grid

def main(ckpt_path=None, mesh_folder=None, default_mesh_name=None, eval_mesh_path=None):
    if not PS_AVAILABLE:
        return

    SOURCE_IDX = 0  # 点云中的源点索引
    LOCAL_RADIUS = 0.30          # 注意：真正可视化时，会按照1.1倍半径过滤我们的结果
    STITCH_NUM = 0  # 拼接次数

    # Exponential Map Visualization Config
    SHOW_EXP_MAP = True
    EXP_MAP_RADIUS = 0.30
    EXP_MAP_GRID_RES = 30

    import glob

    # Paths relative to project root
    CKPT_PATH = ckpt_path if ckpt_path is not None else os.path.join(project_root, "checkpoints/explog.ckpt")
    TO_CACHE_MESH_FOLDER = mesh_folder if mesh_folder is not None else os.path.join(project_root, "data/eval/")
    OUT_IMG_DIR = os.path.join(project_root, "out/raw_img")
    os.makedirs(OUT_IMG_DIR, exist_ok=True)
    # MESH_PATH = "data/eval/duck.obj"  # nonuniform_front_heavy_

    # Ensure mesh folder exists
    if not os.path.exists(TO_CACHE_MESH_FOLDER):
        print(f"Mesh folder not found: {TO_CACHE_MESH_FOLDER}")
        return

    # Scan for available meshes
    available_mesh_paths = glob.glob(os.path.join(TO_CACHE_MESH_FOLDER, "*.obj"))
    available_mesh_paths.sort()
    available_mesh_names = [os.path.basename(p) for p in available_mesh_paths]

    if not available_mesh_paths:
        print(f"No .obj files found in {TO_CACHE_MESH_FOLDER}")
        return

    # Default mesh
    current_mesh_idx = 0
    default_mesh_name = default_mesh_name if default_mesh_name is not None else ""
    if default_mesh_name and default_mesh_name in available_mesh_names:
        current_mesh_idx = available_mesh_names.index(default_mesh_name)
    elif "duck.obj" in available_mesh_names:
        current_mesh_idx = available_mesh_names.index("duck.obj")

    MESH_PATH = available_mesh_paths[current_mesh_idx]
    print(f"Selected Mesh: {MESH_PATH}")


    # Check if checkpoint exists
    if not os.path.exists(CKPT_PATH):
        print(f"Checkpoint not found: {CKPT_PATH}")
        return

    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    from evaluation.lib.utils import load_mesh_safe

    # State management
    class AppState:
        def __init__(self):
            self.source_idx = SOURCE_IDX

            # Paths and Indices
            self.mesh_infer_idx = current_mesh_idx
            self.mesh_eval_idx = current_mesh_idx
            self.mesh_infer_path = MESH_PATH
            self.mesh_eval_path = eval_mesh_path if eval_mesh_path is not None else MESH_PATH

            # Geometry Data
            self.mesh_infer = None
            self.mesh_eval = None
            self.V_infer = None
            self.F_infer = None
            self.V_eval = None
            self.F_eval = None

            # UI State
            self.is_mesh_eval = False
            self.ps_mesh = None
            self.ps_point_cloud = None
            self.ps_mesh_vertices = None
            self.local_radius = LOCAL_RADIUS
            self.stitch_depth = STITCH_NUM
            self.show_query_pts = False

            # Metrics
            self.log_map_metric_ours = None
            self.log_map_metric_heat = None
            self.log_map_metric_simple = None

            # Decomposed Metrics (Ours)
            self.log_map_geo_ours = None
            self.log_map_ang_ours = None
            self.log_map_dist_ours = None # New Distortion Metric
            self.log_map_dist_dist_ours = None # New Distance Distortion Metric

            # Decomposed Metrics (Heat)
            self.log_map_geo_heat = None
            self.log_map_ang_heat = None
            self.log_map_dist_heat = None # New Distortion Metric
            self.log_map_dist_dist_heat = None # New Distance Distortion Metric

            # Decomposed Metrics (Simple)
            self.log_map_geo_simple = None
            self.log_map_ang_simple = None
            self.log_map_dist_simple = None # New Distortion Metric
            self.log_map_dist_dist_simple = None # New Distance Distortion Metric

            # GT Distortion
            self.log_map_dist_gt = None
            self.log_map_dist_dist_gt = None

            # Jacobian Metrics (Ours)
            self.log_map_loss3 = None # Scaling Loss (Iso)
            self.log_map_loss4 = None # Shear Loss (Conf)

            # Data for Visualization (Saved for Screenshot re-rendering)
            self.uv_gt = None
            self.uv_ours = None
            self.uv_heat = None
            self.uv_simple = None
            self.mask_gt = None

            self.exp_map_metric = None

            self.exp_map_metric_heuristic = None
            self.exp_map_metric_simple = None

            self.exp_map_loss3 = None # Scaling Loss (Iso)
            self.exp_map_loss4 = None # Shear Loss (Conf)
            self.exp_zero_error = None
            self.exp_diff_error = None
            self.log_zero_error = None
            self.log_diff_error = None
            self.retraction_exp_zero_error = None
            self.retraction_dexp_error = None
            self.retraction_inverse_error = None
            self.retraction_logexp_error = None
            self.retraction_explog_error = None
            self.retraction_logexp_vis_count = 0
            self.retraction_explog_vis_count = 0

            # Geometric Analysis
            self.growth_ratio = None
            self.structure_type = "Unknown"

    app_state = AppState()

    ps.init()
    # Ground plane: shadow only with configured darkness
    ps.set_ground_plane_mode("shadow_only")
    ps.set_shadow_darkness(0.5)

    def load_mesh_and_update_geometry():
        print(f"Loading Infer Mesh: {app_state.mesh_infer_path}")
        print(f"Loading Eval Mesh: {app_state.mesh_eval_path}")

        # Clear previous structures to avoid clutter
        ps.remove_all_structures()

        # Load Meshes
        app_state.mesh_infer = load_mesh_safe(app_state.mesh_infer_path)
        app_state.mesh_eval = load_mesh_safe(app_state.mesh_eval_path)

        # Get Vertices/Faces
        app_state.V_infer = app_state.mesh_infer.vertices
        if hasattr(app_state.mesh_infer, 'faces'):
            app_state.F_infer = app_state.mesh_infer.faces
        else:
            app_state.F_infer = np.empty((0, 3), dtype=np.int32)

        app_state.V_eval = app_state.mesh_eval.vertices
        if hasattr(app_state.mesh_eval, 'faces') and app_state.mesh_eval.faces.shape[0] > 0:
            app_state.F_eval = app_state.mesh_eval.faces
            app_state.is_mesh_eval = True
        else:
            app_state.F_eval = np.empty((0, 3), dtype=np.int32)
            app_state.is_mesh_eval = False

        # Reset Source Index if out of bounds (based on INFER mesh)
        if app_state.source_idx >= len(app_state.V_infer):
            app_state.source_idx = 0
            print(f"SOURCE_IDX out of bounds for Infer Mesh, reset to 0")

        # Register Geometry (Visualizing EVAL mesh mainly, but maybe overlay Infer points?)
        # Strategy: Show Eval Mesh as Surface (if available), show Infer as Point Cloud

        if app_state.is_mesh_eval:
            app_state.ps_mesh = ps.register_surface_mesh("Eval Mesh (Target)", app_state.V_eval, app_state.F_eval)
            app_state.ps_mesh.set_smooth_shade(True)
            app_state.ps_mesh.set_material("wax")
            app_state.ps_mesh_vertices = ps.register_point_cloud("Eval Vertices", app_state.V_eval, radius=0.004, enabled=False, color=(0.2, 0.6, 0.9))
        else:
            app_state.ps_point_cloud = ps.register_point_cloud("Eval Cloud", app_state.V_eval)

        # Register Infer Point Cloud (always show, maybe smaller?)
        ps_infer_cloud = ps.register_point_cloud("Infer Cloud (Source)", app_state.V_infer, radius=0.003, color=(0.8, 0.2, 0.2))
        ps_infer_cloud.set_enabled(False) # Hidden by default

    def interpolate_attributes_barycentric(source_pts, target_pts, source_attrs):
        """
        Interpolate using local barycentric coordinates on 3 nearest neighbors.
        Approximates piecewise linear interpolation.
        """
        from scipy.spatial import cKDTree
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
        interpolated = np.sum(source_attrs[idxs] * weights[:, :, None], axis=1)
        return interpolated

    def update_visualization():
        # Bounds check
        if app_state.source_idx < 0: app_state.source_idx = 0
        if app_state.source_idx >= len(app_state.V_infer): app_state.source_idx = len(app_state.V_infer) - 1
        app_state.exp_zero_error = None
        app_state.exp_diff_error = None
        app_state.log_zero_error = None
        app_state.log_diff_error = None
        app_state.retraction_exp_zero_error = None
        app_state.retraction_dexp_error = None
        app_state.retraction_inverse_error = None
        app_state.retraction_logexp_error = None
        app_state.retraction_explog_error = None
        app_state.retraction_logexp_vis_count = 0
        app_state.retraction_explog_vis_count = 0

        print(f"Updating visualization for SOURCE_IDX: {app_state.source_idx} (on Infer Mesh)")

        # Helper: average edge length (mesh or point cloud via KNN)
        def average_edge_length(V, F=None, k=6):
            # ... (implementation same as before, omitted for brevity if no change needed)
            # Actually we need to include it or reference it.
            # Since SearchReplace replaces a chunk, I must include the full chunk or just modify the relevant part.
            # I will include a simplified version or assume the helper is defined outside if I move it.
            # But here I will just keep it inside.
            V = np.asarray(V)
            if F is not None and len(F) > 0:
                edges = np.vstack([F[:,[0,1]], F[:,[1,2]], F[:,[2,0]]])
                edges = np.sort(edges, axis=1)
                edges = np.unique(edges, axis=0)
                lengths = np.linalg.norm(V[edges[:,0]] - V[edges[:,1]], axis=1)
                return float(np.mean(lengths)) if len(lengths) > 0 else 0.0
            # point cloud: KNN edges
            try:
                from scipy.spatial import cKDTree
                tree = cKDTree(V)
                dists, idxs = tree.query(V, k=min(k+1, len(V)))
                lengths = []
                for i in range(len(V)):
                    for j in idxs[i][1:]:
                        lengths.append(np.linalg.norm(V[i] - V[j]))
                return float(np.mean(lengths)) if len(lengths) > 0 else 0.0
            except Exception:
                return 0.0

        # Preprocessing Logic for INFER mesh
        V_infer_proc = app_state.V_infer.copy()

        # Normalization Control
        # Only normalize if button "Enable Normalization" is active (or state variable is set)
        # We'll add a state variable for this.
        if not hasattr(app_state, 'enable_normalization'):
            app_state.enable_normalization = False

        needs_preprocess = app_state.enable_normalization

        scale = 1.0
        src_pos = np.zeros(3)

        if needs_preprocess:
            avg_len = average_edge_length(V_infer_proc, app_state.F_infer, k=6)
            if avg_len > 1e-12:
                scale = 0.025 / avg_len
            else:
                scale = 1.0

            src_pos = V_infer_proc[app_state.source_idx].copy()

            V_infer_proc = V_infer_proc * scale
            V_infer_proc = V_infer_proc - src_pos
            region_mask_infer = np.all((V_infer_proc >= -1.0) & (V_infer_proc <= 1.0), axis=1)

        # Apply same transform to Eval Mesh for visualization and comparison
        V_eval_proc = app_state.V_eval.copy()
        if needs_preprocess:
            V_eval_proc = V_eval_proc * scale
            V_eval_proc = V_eval_proc - src_pos # Align by source point translation

        # Find corresponding source index in Eval Mesh (nearest neighbor to Infer Mesh source point)
        # Note: app_state.source_idx is for Infer Mesh.
        # We need source_idx_eval for GT computation on Eval Mesh.
        from scipy.spatial import cKDTree
        tree_eval = cKDTree(V_eval_proc)
        # Query nearest point in Eval Mesh to the (transformed) source point of Infer Mesh
        query_pt = V_infer_proc[app_state.source_idx]
        _, source_idx_eval = tree_eval.query(query_pt, k=1)

        # --- Geometric Structure Check (On Infer Mesh) ---
        try:
            # Use V_infer_proc for calculation
            k_small = 20
            k_large = 80
            if len(V_infer_proc) > k_large:
                tree = cKDTree(V_infer_proc)
                dists, _ = tree.query(V_infer_proc[app_state.source_idx], k=k_large + 1)
                r_small = dists[k_small]
                r_large = dists[k_large]

                if r_small > 1e-12:
                    app_state.growth_ratio = r_large / r_small
                    if app_state.growth_ratio > 3.0:
                        app_state.structure_type = "Rod-like (1D)"
                    else:
                        app_state.structure_type = "Surface/Sheet (2D)"
                else:
                    app_state.growth_ratio = 0.0
                    app_state.structure_type = "Undefined"
            else:
                app_state.growth_ratio = 0.0
                app_state.structure_type = "Too few points"
        except Exception as e:
            print(f"Geometric check error: {e}")
            app_state.growth_ratio = None
            app_state.structure_type = "Error"

        # --- Compute Log Map Metrics ---
        # 1. Compute GT on EVAL Mesh (if available)
        log_map_gt_eval = None
        valid_mask_gt_eval = None

        if app_state.is_mesh_eval:
            try:
                COMPARE_DIST = LOCAL_RADIUS

                # GT (Potpourri3D Mesh on Eval)
                mesh_for_calc_eval = app_state.mesh_eval
                if needs_preprocess:
                    import trimesh
                    mesh_for_calc_eval = trimesh.Trimesh(vertices=V_eval_proc, faces=app_state.F_eval, process=False)

                pot_mesh_result = compute_log_map_potpourri3d_mesh(mesh_for_calc_eval, source_idx_eval, mask_threshold=COMPARE_DIST)
                log_map_gt_eval = pot_mesh_result["uv"]
                valid_mask_gt_eval = pot_mesh_result["mask"]

                # Visualize GT on Eval Mesh
                app_state.ps_mesh.add_parameterization_quantity("log_map_gt", log_map_gt_eval, enabled=True, viz_style="local_check", checker_size=0.03)

            except Exception as e:
                print(f"Error computing GT LogMap on Eval Mesh: {e}")

        # 2. Compute Predictions on INFER Mesh (Point Cloud)
        try:
            # Ours
            if needs_preprocess:
                ours_result_infer = compute_log_map_ours_point_cloud(
                    app_state.mesh_infer_path, app_state.source_idx, CKPT_PATH, TO_CACHE_MESH_FOLDER, device=device,
                    local_radius=app_state.local_radius * 1.1,
                    override_vertices=V_infer_proc, override_faces=app_state.F_infer
                )
            else:
                ours_result_infer = compute_log_map_ours_point_cloud(
                    app_state.mesh_infer_path, app_state.source_idx, CKPT_PATH, TO_CACHE_MESH_FOLDER, device=device,
                    local_radius=app_state.local_radius * 1.1,
                )

            uv_ours_infer = ours_result_infer["uv"]
            app_state.log_map_loss3 = ours_result_infer.get("loss3")
            app_state.log_map_loss4 = ours_result_infer.get("loss4")

            # Heat (Point Cloud)
            pot_pc_input = V_infer_proc if needs_preprocess else app_state.mesh_infer_path
            pot_pc_result_infer = compute_log_map_potpourri3d_point_cloud(pot_pc_input, app_state.source_idx)
            uv_heat_infer = pot_pc_result_infer["uv"]

            # Simple
            simple_result_infer = compute_log_map_simple_point_cloud(pot_pc_input, app_state.source_idx, local_radius=app_state.local_radius)
            uv_simple_infer = simple_result_infer["uv"]

            # 3. Interpolate Predictions to EVAL Mesh
            # We transfer UVs from V_infer_proc to V_eval_proc using Barycentric Interpolation
            uv_ours_eval = interpolate_attributes_barycentric(V_infer_proc, V_eval_proc, uv_ours_infer)
            uv_heat_eval = interpolate_attributes_barycentric(V_infer_proc, V_eval_proc, uv_heat_infer)
            uv_simple_eval = interpolate_attributes_barycentric(V_infer_proc, V_eval_proc, uv_simple_infer)

            # 4. Evaluate Metrics & Mask Generation (on Eval Mesh)
            # Create mask fallback logic using Ours LogMap
            mask = None
            if log_map_gt_eval is not None:
                try:
                    import potpourri3d as pp3d
                    if needs_preprocess:
                        solver_dist = pp3d.MeshHeatMethodDistanceSolver(V_eval_proc, app_state.F_eval)
                    else:
                        solver_dist = pp3d.MeshHeatMethodDistanceSolver(app_state.V_eval, app_state.F_eval)

                    dists_gt_eval = solver_dist.compute_distance(source_idx_eval)

                    mask_radius = dists_gt_eval < app_state.local_radius
                    mask = valid_mask_gt_eval & mask_radius
                except Exception as e:
                    print(f"Warning: GT Distance calculation failed ({e}). Falling back to Ours UV norm for mask.")
                    dists_ours = np.linalg.norm(uv_ours_eval, axis=1)
                    mask = dists_ours < app_state.local_radius
            else:
                # If no GT exists at all (e.g. point cloud or potpourri failed completely)
                dists_ours = np.linalg.norm(uv_ours_eval, axis=1)
                mask = dists_ours < app_state.local_radius

            app_state.current_mask = mask
            app_state.uv_ours = uv_ours_eval

            # Apply Metrics only if GT exists
            if log_map_gt_eval is not None:
                # Apply Mask to GT Visualization
                log_map_gt_eval_viz = log_map_gt_eval.copy()
                log_map_gt_eval_viz[~mask] = np.nan
                app_state.ps_mesh.add_parameterization_quantity("log_map_gt", log_map_gt_eval_viz, enabled=True, viz_style="local_check", checker_size=0.03)

                app_state.uv_gt = log_map_gt_eval
                app_state.mask_gt = mask

                uv_gt = log_map_gt_eval[mask]
                uv_ours = uv_ours_eval[mask]
                uv_heat = uv_heat_eval[mask]
                uv_simple = uv_simple_eval[mask]

                from src.align_uv import compute_log_map_metrics, align_uv_procrustes, compute_angular_distortion, compute_distance_distortion

                metrics_ours = compute_log_map_metrics(uv_gt, uv_ours, allow_translation=False)
                metrics_heat = compute_log_map_metrics(uv_gt, uv_heat, allow_translation=False)
                metrics_simple = compute_log_map_metrics(uv_gt, uv_simple, allow_translation=False)

                app_state.log_map_geo_ours = metrics_ours["geo_l1"]
                app_state.log_map_ang_ours = metrics_ours["ang_l1"]

                app_state.log_map_geo_heat = metrics_heat["geo_l1"]
                app_state.log_map_ang_heat = metrics_heat["ang_l1"]

                app_state.log_map_geo_simple = metrics_simple["geo_l1"]
                app_state.log_map_ang_simple = metrics_simple["ang_l1"]

                # Compute Angular & Distance Distortion (on Eval Mesh Faces)
                # Need to use the interpolated UVs on ALL Eval vertices, not just masked ones,
                # because the metric is defined on Faces.

                # Create mask for valid vertices (based on geodesic distance & cut locus)
                # mask is (N_eval,) boolean array

                if app_state.is_mesh_eval:
                    # GT Distortion
                    _, app_state.log_map_dist_gt = compute_angular_distortion(
                        V_eval_proc, app_state.F_eval, log_map_gt_eval, valid_mask=mask
                    )
                    app_state.log_map_dist_dist_gt = compute_distance_distortion(
                        V_eval_proc, app_state.F_eval, log_map_gt_eval, valid_mask=mask
                    )

                    # Ours Distortion
                    _, app_state.log_map_dist_ours = compute_angular_distortion(
                        V_eval_proc, app_state.F_eval, uv_ours_eval, valid_mask=mask
                    )
                    app_state.log_map_dist_dist_ours = compute_distance_distortion(
                        V_eval_proc, app_state.F_eval, uv_ours_eval, valid_mask=mask
                    )

                    # Heat Distortion
                    _, app_state.log_map_dist_heat = compute_angular_distortion(
                        V_eval_proc, app_state.F_eval, uv_heat_eval, valid_mask=mask
                    )
                    app_state.log_map_dist_dist_heat = compute_distance_distortion(
                        V_eval_proc, app_state.F_eval, uv_heat_eval, valid_mask=mask
                    )

                    # Simple Distortion
                    _, app_state.log_map_dist_simple = compute_angular_distortion(
                        V_eval_proc, app_state.F_eval, uv_simple_eval, valid_mask=mask
                    )
                    app_state.log_map_dist_dist_simple = compute_distance_distortion(
                        V_eval_proc, app_state.F_eval, uv_simple_eval, valid_mask=mask
                    )

                # Visualize Errors (Ours)
                # Use Geodesic Error (Radial) instead of L2?
                # Or keep L2 error visualization but call it "Radial" if it is just radial diff?
                # compute_log_map_metrics returns 'geo_l1' as radial difference.
                # To visualize per-point error, we can visualize the radial difference.
                # Radial diff = | ||u_gt|| - ||u_pred|| |
                per_point_geo_error = np.abs(np.linalg.norm(uv_gt, axis=1) - np.linalg.norm(uv_ours, axis=1))
                full_geo_error = np.zeros(len(V_eval_proc))
                # Set unmasked to NaN or 0?
                full_geo_error[:] = np.nan
                full_geo_error[mask] = per_point_geo_error
                if app_state.ps_mesh:
                    app_state.ps_mesh.add_scalar_quantity("LogMap Geo L1 Error (Ours)", full_geo_error, enabled=False, cmap="jet")

            # 5. Visualize Interpolated Results on Eval Mesh
            if app_state.ps_mesh:
                # Apply mask to visualization (whether GT exists or not)
                uv_ours_eval_viz = uv_ours_eval.copy()
                uv_heat_eval_viz = uv_heat_eval.copy()
                uv_simple_eval_viz = uv_simple_eval.copy()

                uv_ours_eval_viz[~mask] = np.nan
                uv_heat_eval_viz[~mask] = np.nan
                uv_simple_eval_viz[~mask] = np.nan

                app_state.ps_mesh.add_parameterization_quantity("log_map_ours_interp", uv_ours_eval_viz, enabled=False, viz_style="local_check", checker_size=0.03)
                app_state.ps_mesh.add_parameterization_quantity("log_map_heat_interp", uv_heat_eval_viz, enabled=False, viz_style="local_check", checker_size=0.03)
                app_state.ps_mesh.add_parameterization_quantity("log_map_simple_interp", uv_simple_eval_viz, enabled=False, viz_style="local_check", checker_size=0.03)
            elif app_state.ps_point_cloud:
                # Apply mask for point cloud too if you wish, or just raw
                uv_ours_eval_viz = uv_ours_eval.copy()
                uv_ours_eval_viz[~mask] = np.nan
                uv_heat_eval_viz = uv_heat_eval.copy()
                uv_heat_eval_viz[~mask] = np.nan

                app_state.ps_point_cloud.add_parameterization_quantity("log_map_ours_interp", uv_ours_eval_viz, enabled=False, viz_style="local_check", checker_size=0.03)
                app_state.ps_point_cloud.add_parameterization_quantity("log_map_heat_interp", uv_heat_eval_viz, enabled=False, viz_style="local_check", checker_size=0.03)

            # 6. Visualize Source Points
            # Source on Infer Mesh (Actual computation source)
            ps.register_point_cloud("Source_Infer", V_infer_proc[app_state.source_idx].reshape(1,3), radius=0.01, color=(1.0, 0.0, 0.0), enabled=True)
            # Source on Eval Mesh (Nearest neighbor)
            ps.register_point_cloud("Source_Eval_NN", V_eval_proc[source_idx_eval].reshape(1,3), radius=0.01, color=(0.0, 1.0, 0.0), enabled=False)

        except Exception as e:
            print(f"Error in LogMap Pipeline: {e}")
            import traceback
            traceback.print_exc()


        # --- Exponential Map Visualization (Integrated) ---
        if SHOW_EXP_MAP:
            # 1. Prepare Source Point Info (Using INFER Mesh normals/frame)
            source_pos_infer = V_infer_proc[app_state.source_idx]

            # Use vertex_normals from Infer Mesh (or compute)
            if hasattr(app_state.mesh_infer, 'vertex_normals') and len(app_state.mesh_infer.vertex_normals) > app_state.source_idx:
                source_normal = app_state.mesh_infer.vertex_normals[app_state.source_idx]
            else:
                source_normal = np.array([0, 0, 1])

            # 2. Generate Tangent Plane Points
            u, v = get_tangent_basis(source_normal)
            tangent_vectors, uv_coords = generate_tangent_grid(u, v, radius=EXP_MAP_RADIUS, resolution=EXP_MAP_GRID_RES)
            mask_disk = np.linalg.norm(uv_coords, axis=1) <= EXP_MAP_RADIUS
            tangent_vectors = tangent_vectors[mask_disk]
            uv_coords = uv_coords[mask_disk]

            # Absolute position in Infer Mesh space
            tangent_plane_points_abs = tangent_vectors + source_pos_infer

            # 3. Compute Exponential Map (Project to INFER Surface)
            tangent_vectors_tensor = torch.tensor(tangent_vectors, dtype=torch.float32)

            # Ours (Infer)
            exp_map_result = compute_exponential_map_ours(
                mesh_path=app_state.mesh_infer_path,
                source_idx=app_state.source_idx,
                tangent_vectors=tangent_vectors_tensor,
                ckpt_path=CKPT_PATH,
                to_cache_mesh_folder=TO_CACHE_MESH_FOLDER,
                device=device
            )
            mapped_points_infer = exp_map_result["projected"]
            mapped_points_before_proj_infer = exp_map_result["before_proj"] # [Added] for visualization
            mapped_points_raw_infer = exp_map_result["raw"]
            app_state.exp_map_loss3 = exp_map_result.get("loss3")
            app_state.exp_map_loss4 = exp_map_result.get("loss4")

            # Heuristic (Infer)
            mapped_points_heuristic_infer = compute_exponential_map_heuristic_point_cloud(
                vertices=V_infer_proc if needs_preprocess else app_state.V_infer,
                source_idx=app_state.source_idx,
                tangent_vectors=tangent_vectors,
                step_size_factor=0.5
            )

            # Simple (Infer)
            mapped_points_simple_infer = compute_exponential_map_simple_point_cloud(
                vertices=V_infer_proc if needs_preprocess else app_state.V_infer,
                source_idx=app_state.source_idx,
                tangent_vectors=tangent_vectors
            )

            # 4. Compute GT (On EVAL Mesh)
            # We trace from source_idx_eval using the SAME tangent vectors (assuming frames align)
            # Note: Tangent vectors are in 3D space. If Eval Mesh is aligned with Infer Mesh, we can use the same 3D vectors.
            # However, GeodesicTracer needs tangent vectors in the tangent plane of the specific vertex.
            # If source_normal_eval != source_normal_infer, we might have issues.
            # For now, assume good alignment. Project tangent vectors to Eval source tangent plane?

            gt_endpoints = []
            if app_state.is_mesh_eval:
                import potpourri3d as pp3d

                # Helper function to clean mesh for potpourri3d without open3d
                def get_clean_manifold_mesh(vertices, faces):
                    import trimesh
                    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)

                    # 1. Break non-manifold vertices by unmerging them
                    if not mesh.is_winding_consistent:
                        trimesh.repair.fix_winding(mesh)
                    trimesh.repair.broken_faces(mesh)

                    # 2. Extract the largest connected component.
                    # This often discards the noisy, non-manifold artifacts floating around.
                    components = mesh.split(only_watertight=False)
                    if len(components) > 0:
                        # Sort by number of faces, keep the largest
                        mesh = max(components, key=lambda c: len(c.faces))

                    # 3. If there are still non-manifold edges/vertices, potpourri3d might still fail.
                    # As a last resort fallback, we return the cleaned V and F.
                    V_clean = np.asarray(mesh.vertices)
                    F_clean = np.asarray(mesh.faces)
                    return V_clean, F_clean

                if needs_preprocess:
                    V_tracer, F_tracer = V_eval_proc, app_state.F_eval
                else:
                    V_tracer, F_tracer = app_state.mesh_eval.vertices, app_state.mesh_eval.faces

                try:
                    tracer = pp3d.GeodesicTracer(V_tracer, F_tracer)
                except RuntimeError as e:
                    print(f"Mesh has non-manifold geometry, attempting to clean... ({e})")
                    V_clean, F_clean = get_clean_manifold_mesh(V_tracer, F_tracer)
                    try:
                        tracer = pp3d.GeodesicTracer(V_clean, F_clean)
                        print("Successfully cleaned mesh for GeodesicTracer.")
                    except Exception as e2:
                        print(f"Failed to trace geodesic even after cleaning: {e2}")
                        tracer = None

                # Project tangent vectors to local tangent plane of source_idx_eval?
                # Or just use them as is (assuming they are "3D directions" to start with).
                # GeodesicTracer.trace_geodesic_from_vertex takes a 3D vector.
                # It projects it onto the tangent plane internally.

                if tracer is not None:
                    for i, vec in enumerate(tangent_vectors):
                        path = tracer.trace_geodesic_from_vertex(source_idx_eval, vec)
                        if len(path) > 0:
                            gt_endpoints.append(path[-1])
                        else:
                            gt_endpoints.append(V_eval_proc[source_idx_eval] if needs_preprocess else app_state.mesh_eval.vertices[source_idx_eval])
                else:
                    print("Skipping Ground Truth Geodesic tracing due to mesh topology issues.")
                    # Fill with source point so it doesn't crash downstream
                    for i in range(len(tangent_vectors)):
                         gt_endpoints.append(V_eval_proc[source_idx_eval] if needs_preprocess else app_state.mesh_eval.vertices[source_idx_eval])
                gt_endpoints = np.array(gt_endpoints)

            # 5. Visualization & Metrics
            uv_colors = (uv_coords + EXP_MAP_RADIUS) / (2 * EXP_MAP_RADIUS)
            uv_colors = np.hstack([uv_colors, np.zeros((len(uv_colors), 1))])

            # Register Tangent Plane
            ps.register_point_cloud("ExpMap_Tangent_Plane", tangent_plane_points_abs, radius=0.003, enabled=False).add_color_quantity("UV Coords", uv_colors, enabled=True)

            # Ours (Predicted)
            ps.register_point_cloud("ExpMap_Prediction (Ours)", mapped_points_infer, radius=0.004, color=(0.1, 0.1, 0.8), enabled=False).add_color_quantity("UV Coords", uv_colors, enabled=True)

            # Ours (Predicted, Before Projection)
            ps.register_point_cloud("ExpMap_Prediction (Ours, Before Proj)", mapped_points_before_proj_infer, radius=0.004, color=(0.8, 0.1, 0.8), enabled=False).add_color_quantity("UV Coords", uv_colors, enabled=True)

            # Heuristic
            ps.register_point_cloud("ExpMap_Prediction (Heuristic)", mapped_points_heuristic_infer, radius=0.004, color=(0.8, 0.1, 0.1), enabled=False).add_color_quantity("UV Coords", uv_colors, enabled=True)

            # GT
            if len(gt_endpoints) > 0:
                ps.register_point_cloud("ExpMap_GT (Eval)", gt_endpoints, radius=0.004, color=(0.1, 0.8, 0.1), enabled=False).add_color_quantity("UV Coords", uv_colors, enabled=False)

                # Compute Error (Ours vs GT)
                # Note: Ours is on Infer surface, GT is on Eval surface.
                # If surfaces are aligned, L2 distance is valid.
                if len(mapped_points_infer) == len(gt_endpoints):
                    errors = np.linalg.norm(mapped_points_infer - gt_endpoints, axis=1)
                    app_state.exp_map_metric = np.mean(errors)

                    # Error Lines
                    N = len(errors)
                    lines_nodes = np.vstack([mapped_points_infer, gt_endpoints])
                    lines_edges = np.array([[i, i + N] for i in range(N)])
                    ps_err = ps.register_curve_network("ExpMap_Error_Lines", lines_nodes, lines_edges, radius=0.0005, color=(0.5, 0.5, 0.5), enabled=False)
                    ps_err.add_scalar_quantity("Error", errors, defined_on='edges', enabled=True)

                if len(mapped_points_heuristic_infer) == len(gt_endpoints):
                    errors_h = np.linalg.norm(mapped_points_heuristic_infer - gt_endpoints, axis=1)
                    app_state.exp_map_metric_heuristic = np.mean(errors_h)

                if len(mapped_points_simple_infer) == len(gt_endpoints):
                    errors_s = np.linalg.norm(mapped_points_simple_infer - gt_endpoints, axis=1)
                    app_state.exp_map_metric_simple = np.mean(errors_s)

            if 'uv_ours_infer' in locals():
                source_pos_model = app_state.V_infer[app_state.source_idx]
                metric_u, metric_v = get_tangent_basis(source_normal)
                zero_result = compute_exponential_map_ours(
                    mesh_path=app_state.mesh_infer_path,
                    source_idx=app_state.source_idx,
                    tangent_vectors=torch.zeros((1, 3), dtype=torch.float32),
                    ckpt_path=CKPT_PATH,
                    to_cache_mesh_folder=TO_CACHE_MESH_FOLDER,
                    device=device
                )
                zero_point = zero_result["projected"][0]
                app_state.exp_zero_error = float(np.linalg.norm(zero_point - source_pos_model))
                app_state.retraction_exp_zero_error = app_state.exp_zero_error

                exp_jac_metrics = compute_exp_jacobian_metrics_ours(
                    mesh_path=app_state.mesh_infer_path,
                    source_idx=app_state.source_idx,
                    ckpt_path=CKPT_PATH,
                    to_cache_mesh_folder=TO_CACHE_MESH_FOLDER,
                    device=device,
                    mesh_infer=app_state.mesh_infer,
                )
                app_state.exp_diff_error = exp_jac_metrics["error_fro"]
                app_state.retraction_dexp_error = app_state.exp_diff_error

                log_at_source = uv_ours_infer[app_state.source_idx]
                if np.all(np.isfinite(log_at_source)) and np.all(np.abs(log_at_source) < 100.0):
                    app_state.log_zero_error = float(np.linalg.norm(log_at_source))

                log_jac_metrics = compute_log_jacobian_metrics_ours(
                    mesh_path=app_state.mesh_infer_path,
                    source_idx=app_state.source_idx,
                    ckpt_path=CKPT_PATH,
                    to_cache_mesh_folder=TO_CACHE_MESH_FOLDER,
                    device=device,
                    mesh_infer=app_state.mesh_infer,
                )
                app_state.log_diff_error = log_jac_metrics["error_fro"]

                uv_logexp = interpolate_attributes_barycentric(app_state.V_infer, mapped_points_infer, uv_ours_infer)
                valid_logexp = (
                    np.all(np.isfinite(uv_logexp), axis=1)
                    & np.all(np.abs(uv_logexp) < 100.0, axis=1)
                    & np.all(np.isfinite(uv_coords), axis=1)
                )
                if np.any(valid_logexp):
                    logexp_abs = np.linalg.norm(uv_logexp[valid_logexp] - uv_coords[valid_logexp], axis=1)
                    logexp_den = np.linalg.norm(uv_coords[valid_logexp], axis=1) + 1e-12
                    app_state.retraction_logexp_error = float(np.mean(logexp_abs / logexp_den))
                    vis_count = min(512, int(np.sum(valid_logexp)))
                    vis_pos = np.linspace(0, int(np.sum(valid_logexp)) - 1, vis_count, dtype=int)
                    uv_in_vis_all = uv_coords[valid_logexp]
                    uv_out_vis_all = uv_logexp[valid_logexp]
                    uv_in_vis = uv_in_vis_all[vis_pos]
                    uv_out_vis = uv_out_vis_all[vis_pos]
                    pts_in = source_pos_model[None, :] + uv_in_vis[:, 0:1] * metric_u[None, :] + uv_in_vis[:, 1:2] * metric_v[None, :]
                    pts_out = source_pos_model[None, :] + uv_out_vis[:, 0:1] * metric_u[None, :] + uv_out_vis[:, 1:2] * metric_v[None, :]
                    app_state.retraction_logexp_vis_count = vis_count
                    ps.register_point_cloud("Retraction3.1 v", pts_in, radius=0.0035, color=(0.1, 0.7, 1.0), enabled=False)
                    ps.register_point_cloud("Retraction3.1 log(exp(v))", pts_out, radius=0.0035, color=(1.0, 0.7, 0.1), enabled=False)
                    nodes_31 = np.vstack([pts_in, pts_out])
                    edges_31 = np.array([[i, i + vis_count] for i in range(vis_count)])
                    lines_31 = ps.register_curve_network("Retraction3.1 Error Lines", nodes_31, edges_31, radius=0.0008, color=(0.7, 0.7, 0.7), enabled=False)
                    err_31 = np.linalg.norm(uv_out_vis - uv_in_vis, axis=1)
                    lines_31.add_scalar_quantity("Retraction3.1 |Δv|", err_31, defined_on='edges', enabled=False)

                if np.any(valid_logexp):
                    target_points_full = mapped_points_infer[valid_logexp]
                    uv_sample_full = uv_logexp[valid_logexp]
                    sample_size = min(256, target_points_full.shape[0])
                    sample_pos = np.linspace(0, target_points_full.shape[0] - 1, sample_size, dtype=int)
                    target_points = target_points_full[sample_pos]
                    uv_sample = uv_sample_full[sample_pos]
                    tangent_from_log = uv_sample[:, 0:1] * metric_u[None, :] + uv_sample[:, 1:2] * metric_v[None, :]
                    explog_result = compute_exponential_map_ours(
                        mesh_path=app_state.mesh_infer_path,
                        source_idx=app_state.source_idx,
                        tangent_vectors=torch.tensor(tangent_from_log, dtype=torch.float32),
                        ckpt_path=CKPT_PATH,
                        to_cache_mesh_folder=TO_CACHE_MESH_FOLDER,
                        device=device
                    )
                    recon_points = explog_result["projected"]
                    explog_abs = np.linalg.norm(recon_points - target_points, axis=1)
                    explog_den = np.linalg.norm(target_points - source_pos_model[None, :], axis=1) + 1e-12
                    valid_explog = explog_den > 1e-6
                    if np.any(valid_explog):
                        app_state.retraction_explog_error = float(np.mean(explog_abs[valid_explog] / explog_den[valid_explog]))
                        recon_vis = recon_points[valid_explog]
                        target_vis = target_points[valid_explog]
                        vis_count_32 = target_vis.shape[0]
                        app_state.retraction_explog_vis_count = vis_count_32
                        ps.register_point_cloud("Retraction3.2 y", target_vis, radius=0.0035, color=(0.2, 0.9, 0.3), enabled=False)
                        ps.register_point_cloud("Retraction3.2 exp(log(y))", recon_vis, radius=0.0035, color=(0.9, 0.2, 0.9), enabled=False)
                        nodes_32 = np.vstack([target_vis, recon_vis])
                        edges_32 = np.array([[i, i + vis_count_32] for i in range(vis_count_32)])
                        lines_32 = ps.register_curve_network("Retraction3.2 Error Lines", nodes_32, edges_32, radius=0.0008, color=(0.6, 0.6, 0.6), enabled=False)
                        lines_32.add_scalar_quantity("Retraction3.2 |Δx|", explog_abs[valid_explog], defined_on='edges', enabled=False)

                inverse_terms = []
                if app_state.retraction_logexp_error is not None:
                    inverse_terms.append(app_state.retraction_logexp_error)
                if app_state.retraction_explog_error is not None:
                    inverse_terms.append(app_state.retraction_explog_error)
                if inverse_terms:
                    app_state.retraction_inverse_error = float(np.mean(inverse_terms))

    def callback():
        ps_imgui.PushItemWidth(150)

        # Geometric Analysis
        if ps_imgui.TreeNode("Geometric Analysis"):
            if app_state.growth_ratio is not None:
                ps_imgui.Text(f"Growth Ratio (R80/R20): {app_state.growth_ratio:.2f}")

                if "Rod" in app_state.structure_type:
                    ps_imgui.TextColored((0.8, 0.2, 0.2, 1.0), f"Type: {app_state.structure_type}")
                else:
                    ps_imgui.TextColored((0.2, 0.8, 0.2, 1.0), f"Type: {app_state.structure_type}")

                ps_imgui.TextDisabled("Ref: 2D~2.0, 1D~4.0")
            else:
                ps_imgui.Text("Data unavailable")
            ps_imgui.TreePop()

        # Metrics Display
        if ps_imgui.TreeNode("Quantitative Metrics"):
            if app_state.is_mesh_eval:
                # LogMap Metrics
                if ps_imgui.TreeNode("LogMap (on Eval Mesh)"):
                    if app_state.log_map_dist_gt is not None:
                        ps_imgui.TextColored((0.2, 0.6, 0.9, 1.0), "Ground Truth:")
                        ps_imgui.Text(f"  Ang Dist: {app_state.log_map_dist_gt:.2f}° | Len Dist: {app_state.log_map_dist_dist_gt:.4f}")

                    if app_state.log_map_geo_ours is not None:
                        ps_imgui.TextColored((0.2, 0.8, 0.2, 1.0), "Ours (Interp):")
                        ps_imgui.Text(f"  Geo L1: {app_state.log_map_geo_ours:.6f} | Ang L1: {app_state.log_map_ang_ours:.2f}°")
                        if app_state.log_map_dist_ours is not None:
                            ps_imgui.Text(f"  Ang Dist: {app_state.log_map_dist_ours:.2f}° | Len Dist: {app_state.log_map_dist_dist_ours:.4f}")
                        if app_state.log_map_loss3 is not None:
                            ps_imgui.Text(f"  Iso: {app_state.log_map_loss3:.6f} | Conf: {app_state.log_map_loss4:.6f}")

                    if app_state.log_map_geo_heat is not None:
                        ps_imgui.TextColored((0.8, 0.4, 0.2, 1.0), "Heat (Interp):")
                        ps_imgui.Text(f"  Geo L1: {app_state.log_map_geo_heat:.6f} | Ang L1: {app_state.log_map_ang_heat:.2f}°")
                        if app_state.log_map_dist_heat is not None:
                            ps_imgui.Text(f"  Ang Dist: {app_state.log_map_dist_heat:.2f}° | Len Dist: {app_state.log_map_dist_dist_heat:.4f}")

                    if app_state.log_map_geo_simple is not None:
                        ps_imgui.TextColored((0.5, 0.5, 0.5, 1.0), "Simple (Interp):")
                        ps_imgui.Text(f"  Geo L1: {app_state.log_map_geo_simple:.6f} | Ang L1: {app_state.log_map_ang_simple:.2f}°")
                        if app_state.log_map_dist_simple is not None:
                            ps_imgui.Text(f"  Ang Dist: {app_state.log_map_dist_simple:.2f}° | Len Dist: {app_state.log_map_dist_dist_simple:.4f}")
                    ps_imgui.TreePop()

                # ExpMap Metrics
                if SHOW_EXP_MAP:
                    if ps_imgui.TreeNode("ExpMap (on Infer Surface vs Eval GT)"):
                        if app_state.exp_map_metric is not None:
                            ps_imgui.TextColored((0.2, 0.8, 0.2, 1.0), "Ours:")
                            ps_imgui.Text(f"  L2: {app_state.exp_map_metric:.6f}")
                            if app_state.exp_map_loss3 is not None:
                                ps_imgui.Text(f"  Iso: {app_state.exp_map_loss3:.6f} | Conf: {app_state.exp_map_loss4:.6f}")

                        if app_state.exp_map_metric_heuristic is not None:
                            ps_imgui.TextColored((0.8, 0.4, 0.2, 1.0), "Heuristic:")
                            ps_imgui.Text(f"  L2: {app_state.exp_map_metric_heuristic:.6f}")

                        if app_state.exp_map_metric_simple is not None:
                            ps_imgui.TextColored((0.5, 0.5, 0.5, 1.0), "Simple:")
                            ps_imgui.Text(f"  L2: {app_state.exp_map_metric_simple:.6f}")

                        if (
                            app_state.exp_zero_error is not None
                            or app_state.exp_diff_error is not None
                            or app_state.log_zero_error is not None
                            or app_state.log_diff_error is not None
                        ):
                            ps_imgui.Separator()
                            ps_imgui.TextColored((0.2, 0.8, 0.2, 1.0), "Appendix Metrics (Ours):")
                            if app_state.exp_zero_error is not None:
                                ps_imgui.Text(f"  Exp Zero: {app_state.exp_zero_error:.6e}")
                            if app_state.exp_diff_error is not None:
                                ps_imgui.Text(f"  Exp Jacobian Error: {app_state.exp_diff_error:.6e}")
                            if app_state.log_zero_error is not None:
                                ps_imgui.Text(f"  Log Zero: {app_state.log_zero_error:.6e}")
                            if app_state.log_diff_error is not None:
                                ps_imgui.Text(f"  Log Jacobian Error: {app_state.log_diff_error:.6e}")
                        if (
                            app_state.retraction_exp_zero_error is not None
                            or app_state.retraction_dexp_error is not None
                            or app_state.retraction_inverse_error is not None
                        ):
                            ps_imgui.Separator()
                            ps_imgui.TextColored((0.2, 0.8, 0.2, 1.0), "Inverse Consistency (Ours):")
                            if app_state.retraction_exp_zero_error is not None:
                                ps_imgui.Text(f"  Exp(0)=x / r: {app_state.retraction_exp_zero_error:.6e}")
                            if app_state.retraction_dexp_error is not None:
                                ps_imgui.Text(f"  dExp(0)=I RelErr: {app_state.retraction_dexp_error:.6e}")
                            if app_state.retraction_inverse_error is not None:
                                ps_imgui.Text(f"  Inverse Error: {app_state.retraction_inverse_error:.6e}")
                            if app_state.retraction_logexp_error is not None:
                                ps_imgui.Text(f"    Log(Exp(v)) RelErr: {app_state.retraction_logexp_error:.6e}")
                            if app_state.retraction_explog_error is not None:
                                ps_imgui.Text(f"    Exp(Log(y)) RelErr: {app_state.retraction_explog_error:.6e}")
                        ps_imgui.TreePop()
            else:
                ps_imgui.Text("Metrics unavailable (GT requires Eval Mesh)")
            ps_imgui.TreePop()

        # Controls
        if ps_imgui.TreeNode("Controls"):
            # Mesh Selection
            ps_imgui.Text("Select Meshes:")

            changed_mesh_infer, app_state.mesh_infer_idx = ps_imgui.Combo("Infer Mesh (Input)", app_state.mesh_infer_idx, available_mesh_names)
            if changed_mesh_infer:
                app_state.mesh_infer_path = available_mesh_paths[app_state.mesh_infer_idx]
                # Default Eval to same as Infer if changed, or keep separate? Let's keep separate but maybe sync initially?
                # User can change Eval separately.
                load_mesh_and_update_geometry()
                update_visualization()

            changed_mesh_eval, app_state.mesh_eval_idx = ps_imgui.Combo("Eval Mesh (GT)", app_state.mesh_eval_idx, available_mesh_names)
            if changed_mesh_eval:
                app_state.mesh_eval_path = available_mesh_paths[app_state.mesh_eval_idx]
                load_mesh_and_update_geometry()
                update_visualization()

            # Source Index
            changed_idx, app_state.source_idx = ps_imgui.InputInt("Src Idx (Infer)", app_state.source_idx)

            # Stitching Controls
            changed_r, new_r = ps_imgui.InputFloat("Radius", app_state.local_radius)
            if changed_r:
                app_state.local_radius = max(0.01, min(2.0, float(new_r)))
            changed_d, new_d = ps_imgui.InputInt("Depth", app_state.stitch_depth)
            if changed_d:
                app_state.stitch_depth = int(max(0, min(10, new_d)))
            changed_q, new_q = ps_imgui.Checkbox("Show Query Centers", app_state.show_query_pts)
            if changed_q:
                app_state.show_query_pts = bool(new_q)
                try:
                    ps.get_point_cloud("query_pts_ours").set_enabled(app_state.show_query_pts)
                except Exception:
                    pass

            # Toggle Meshes
            if app_state.ps_mesh:
                changed_v, new_v = ps_imgui.Checkbox("Show Eval Mesh", app_state.ps_mesh.is_enabled())
                if changed_v: app_state.ps_mesh.set_enabled(new_v)

            ps_infer_cloud = ps.get_point_cloud("Infer Cloud (Source)")
            if ps_infer_cloud:
                changed_v, new_v = ps_imgui.Checkbox("Show Infer Cloud", ps_infer_cloud.is_enabled())
                if changed_v: ps_infer_cloud.set_enabled(new_v)

            # Export Textured OBJ Button
            if ps_imgui.Button("Export Textured Mesh (Ours)"):
                from evaluation.lib.export_texture import export_textured_local_patch
                import time

                # Check if we have the necessary data
                if hasattr(app_state, 'uv_ours') and hasattr(app_state, 'current_mask') and app_state.current_mask is not None:
                    timestamp = int(time.time())
                    out_dir = os.path.join(os.path.dirname(__file__), "..", "texture_exports")
                    prefix = f"textured_{os.path.basename(app_state.mesh_eval_path).replace('.obj', '')}_{app_state.source_idx}_{timestamp}"

                    # Call the export function
                    export_textured_local_patch(
                        output_dir=out_dir,
                        prefix=prefix,
                        V=app_state.V_eval,
                        F=app_state.F_eval,
                        uv=app_state.uv_ours,
                        mask=app_state.current_mask,
                        radius=app_state.local_radius
                    )
                else:
                    print("Cannot export: Please run visualization first to compute UVs and Mask.")

            ps_imgui.TreePop()

        ps_imgui.PopItemWidth()

        # Normalization Button
        if ps_imgui.Button("Enable Normalization" if not app_state.enable_normalization else "Disable Normalization"):
            app_state.enable_normalization = not app_state.enable_normalization
            update_visualization()

        ps_imgui.SameLine()

        if ps_imgui.Button("Update"):
            update_visualization()

        ps_imgui.SameLine()

        # Simplified Screenshot Button
        if ps_imgui.Button("Save Screenshot"):
            try:
                mesh_name = os.path.basename(app_state.mesh_infer_path).replace(".obj", "")
                timestamp = time.strftime("%Y%m%d-%H%M%S")
                shot_name = f"{mesh_name}_src{app_state.source_idx}_{timestamp}.png"
                shot_path = os.path.join(OUT_IMG_DIR, shot_name)
                ps.screenshot(shot_path, transparent_bg=True, include_UI=False)
                print(f"Saved screenshot to: {shot_path}")
            except Exception as e:
                print(f"Screenshot failed: {e}")

        #ps_imgui.SameLine()

        if ps_imgui.Button("Screenshot All (5 Views)"):
            try:
                mesh_name = os.path.basename(app_state.mesh_infer_path).replace(".obj", "")
                timestamp = time.strftime("%Y%m%d-%H%M%S")
                base_name = f"{mesh_name}_src{app_state.source_idx}"

                def save_view(content_name):
                    fname = f"{base_name}_{content_name}_{timestamp}.png"
                    fpath = os.path.join(OUT_IMG_DIR, fname)
                    ps.screenshot(fpath, transparent_bg=True, include_UI=False)
                    print(f"Saved {content_name} to {fpath}")

                # Store initial state to restore later (optional, but nice)
                initial_mesh_enabled = app_state.ps_mesh.is_enabled() if app_state.ps_mesh else False
                ps_infer_cloud = ps.get_point_cloud("Infer Cloud (Source)")
                initial_infer_enabled = ps_infer_cloud.is_enabled() if ps_infer_cloud else False

                # 1. Pure Point Cloud (Source_Infer ON, Eval Mesh OFF)
                if app_state.ps_mesh: app_state.ps_mesh.set_enabled(False)
                if ps_infer_cloud: ps_infer_cloud.set_enabled(True)
                save_view("input_cloud")

                # Prepare for Maps (Eval Mesh ON, Infer Cloud OFF)
                if ps_infer_cloud: ps_infer_cloud.set_enabled(False)
                if app_state.ps_mesh:
                    app_state.ps_mesh.set_enabled(True)

                    # Helper to set visibility by re-adding quantities (since get_quantity is unreliable)
                    def set_viz(target_name):
                        if not app_state.ps_mesh: return

                        # GT
                        if app_state.uv_gt is not None:
                            uv_viz = app_state.uv_gt.copy()
                            if app_state.mask_gt is not None: uv_viz[~app_state.mask_gt] = np.nan
                            enabled = (target_name == "log_map_gt")
                            app_state.ps_mesh.add_parameterization_quantity("log_map_gt", uv_viz, enabled=enabled, viz_style="local_check", checker_size=0.03)

                        # Ours
                        if app_state.uv_ours is not None:
                            uv_viz = app_state.uv_ours.copy()
                            if app_state.mask_gt is not None: uv_viz[~app_state.mask_gt] = np.nan
                            enabled = (target_name == "log_map_ours")
                            app_state.ps_mesh.add_parameterization_quantity("log_map_ours_interp", uv_viz, enabled=enabled, viz_style="local_check", checker_size=0.03)

                        # Heat
                        if app_state.uv_heat is not None:
                            uv_viz = app_state.uv_heat.copy()
                            if app_state.mask_gt is not None: uv_viz[~app_state.mask_gt] = np.nan
                            enabled = (target_name == "log_map_heat")
                            app_state.ps_mesh.add_parameterization_quantity("log_map_heat_interp", uv_viz, enabled=enabled, viz_style="local_check", checker_size=0.03)

                        # Simple
                        if app_state.uv_simple is not None:
                            uv_viz = app_state.uv_simple.copy()
                            if app_state.mask_gt is not None: uv_viz[~app_state.mask_gt] = np.nan
                            enabled = (target_name == "log_map_simple")
                            app_state.ps_mesh.add_parameterization_quantity("log_map_simple_interp", uv_viz, enabled=enabled, viz_style="local_check", checker_size=0.03)

                    # 2. log_map_gt
                    set_viz("log_map_gt")
                    save_view("log_map_gt")

                    # 3. log_map_heat
                    set_viz("log_map_heat")
                    save_view("log_map_heat")

                    # 4. log_map_simple
                    set_viz("log_map_simple")
                    save_view("log_map_simple")

                    # 5. log_map_ours
                    set_viz("log_map_ours")
                    save_view("log_map_ours")

                print("Batch screenshot completed.")

            except Exception as e:
                print(f"Screenshot All failed: {e}")
                import traceback
                traceback.print_exc()


    # Initial visualization
    load_mesh_and_update_geometry()
    update_visualization()

    # Register callback
    ps.set_user_callback(callback)

    ps.show()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Explore Exp and Log maps in Polyscope.")
    parser.add_argument("--data_folder")
    parser.add_argument("--checkpoint")
    args = parser.parse_args()
    main(mesh_folder=args.data_folder, ckpt_path=args.checkpoint)
