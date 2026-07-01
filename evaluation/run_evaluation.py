import sys
import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import warnings
import multiprocessing as mp
# 忽略 Lightning 的版本不匹配警告
warnings.filterwarnings("ignore", "The loaded checkpoint was produced with Lightning v")

# 设定随机数种子
torch.manual_seed(42)
np.random.seed(42)

# Insert project root at the BEGINNING of sys.path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Ensure evaluation is in sys.path
test_code_dir = os.path.dirname(__file__)
if test_code_dir not in sys.path:
    sys.path.append(test_code_dir)

from evaluation.lib.evaluation import one_test_on_mesh
import potpourri3d as pp3d
import pandas as pd

def plot_metric(results_dict_1, results_dict_2, results_dict_3, label_1, label_2, label_3, title, ylabel, filename, color_1='blue', color_2='orange', color_3='gray'):
    """
    Helper function to plot bar charts for metrics (3 methods).
    """
    mesh_names = list(results_dict_1.keys())

    # Limit to first 25 meshes for plotting if too many
    if len(mesh_names) > 25:
        print(f"Limiting plot to first 25 meshes (out of {len(mesh_names)})...")
        mesh_names = mesh_names[:25]

    # Ensure both dicts have the same keys/order
    values_1 = [results_dict_1.get(name, 0.0) for name in mesh_names]
    values_2 = [results_dict_2.get(name, 0.0) for name in mesh_names]
    values_3 = [results_dict_3.get(name, 0.0) for name in mesh_names]

    x = np.arange(len(mesh_names))
    width = 0.25

    fig, ax = plt.subplots(figsize=(14, 7))
    rects1 = ax.bar(x - width, values_1, width, label=label_1, color=color_1, alpha=0.7)
    rects2 = ax.bar(x, values_2, width, label=label_2, color=color_2, alpha=0.7)
    rects3 = ax.bar(x + width, values_3, width, label=label_3, color=color_3, alpha=0.7)

    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels(mesh_names, rotation=45, ha='right')
    ax.legend()

    fig.tight_layout()
    save_path = os.path.join(output_dir, filename)
    plt.savefig(save_path)
    plt.close(fig) # Close to free memory
    print(f"Plot saved to {save_path}")

from functools import partial
import src.pipeline as pipeline_module

# Move pipeline loading and processing to top level for multiprocessing
def process_single_mesh(task_tuple, ckpt_path_or_model, to_cache_mesh_folder, random_src_point_num, geodesic_compare_dist, device):
    infer_mesh_path, eval_mesh_path = task_tuple
    try:
        from evaluation.lib.methods import get_vertex_embedding
        from evaluation.lib.utils import load_mesh_safe
        from evaluation.lib.evaluation import one_test_on_mesh
        import potpourri3d as pp3d
        import torch

        this_mesh_name = os.path.basename(infer_mesh_path)

        # Initialize lists
        res = {
            "name": this_mesh_name,
            "log_map_geo_heat": [], "log_map_geo_ours": [], "log_map_geo_simple": [],
            "log_map_geo_mre_heat": [], "log_map_geo_mre_ours": [], "log_map_geo_mre_simple": [],
            "log_map_ang_dist_heat": [], "log_map_ang_dist_ours": [], "log_map_ang_dist_simple": [],
            "log_map_dist_dist_heat": [], "log_map_dist_dist_ours": [], "log_map_dist_dist_simple": [],
            "log_map_precision_heat": [], "log_map_precision_ours": [], "log_map_precision_simple": [],
            "log_map_recall_heat": [], "log_map_recall_ours": [], "log_map_recall_simple": [],
            "exp_map_ours": [], "exp_map_heuristic": [], "exp_map_simple": [],
            "exp_zero_error_ours": [], "exp_diff_error_ours": [], "log_zero_error_ours": [], "log_diff_error_ours": [],
            "retraction_logexp_error_ours": [], "retraction_explog_error_ours": [],
            "retraction_exp_zero_error_heuristic": [], "retraction_dexp_error_heuristic": [],
            "retraction_exp_zero_error_simple": [], "retraction_dexp_error_simple": [],
            "time_log_map_heat": [], "time_log_map_ours": [], "time_log_map_simple": [],
            "time_exp_map_ours": [], "time_exp_map_heuristic": [], "time_exp_map_simple": [],
            "errors": []
        }

        # Load Mesh (Infer)
        mesh_infer = load_mesh_safe(infer_mesh_path)
        num_vertices = len(mesh_infer.vertices)

        # Note: infer_mesh might be point cloud (no faces). This is allowed now.
        if num_vertices == 0:
            print(f"Empty mesh: {infer_mesh_path}")
            return res

        # Ensure normals are computed and cached
        if not hasattr(mesh_infer, 'vertex_normals') or mesh_infer.vertex_normals.shape[0] != num_vertices:
             from evaluation.lib.utils import estimate_normals_pca
             print(f"Computing normals for {this_mesh_name}...")
             mesh_infer.vertex_normals = estimate_normals_pca(mesh_infer.vertices)

        # Load Pipeline
        if isinstance(ckpt_path_or_model, str):
            ckpt_path = ckpt_path_or_model
            pipeline = pipeline_module.MyPipeline.load_from_checkpoint(ckpt_path).to(device)
            pipeline.eval()
            pipeline.freeze()
        else:
            pipeline = ckpt_path_or_model
            ckpt_path = "dummy_ckpt_path"

        # Pre-compute Heat Solver (on Infer Mesh, for baseline/comparison on PC)
        # Note: if infer mesh is PC, this uses PC solver.
        solver = pp3d.PointCloudHeatSolver(mesh_infer.vertices)

        # Pre-load/Compute Vertex Embeddings (for Infer Mesh)
        result_embd, original_mesh_loaded = get_vertex_embedding(infer_mesh_path, pipeline, device)
        preloaded_data = {
            "vert_embd": result_embd["embd_all_verts"].cpu(),
            "mesh_verts": torch.tensor(original_mesh_loaded.vertices, dtype=torch.float32).cpu()
        }
        if hasattr(original_mesh_loaded, 'vertex_normals') and len(original_mesh_loaded.vertex_normals) > 0:
             preloaded_data["original_normals"] = torch.tensor(original_mesh_loaded.vertex_normals, dtype=torch.float32).cpu()
        else:
             # If cached mesh didn't have normals, use the ones we just computed
             preloaded_data["original_normals"] = torch.tensor(mesh_infer.vertex_normals, dtype=torch.float32).cpu()

        # Load Mesh (Eval) - Preload once
        # Note: infer_mesh is already loaded as mesh_infer
        mesh_eval = load_mesh_safe(eval_mesh_path)

        # Clean Eval Mesh to prevent potpourri3d GC_SAFETY_ASSERT FAILURE (non-manifold)
        if hasattr(mesh_eval, 'faces') and len(mesh_eval.faces) > 0:
            try:
                import pymeshlab
                ms = pymeshlab.MeshSet()
                m_pml = pymeshlab.Mesh(vertex_matrix=mesh_eval.vertices, face_matrix=mesh_eval.faces)
                ms.add_mesh(m_pml)
                ms.meshing_repair_non_manifold_edges()
                ms.meshing_repair_non_manifold_vertices()
                m_clean = ms.current_mesh()
                import trimesh
                mesh_eval = trimesh.Trimesh(vertices=m_clean.vertex_matrix(), faces=m_clean.face_matrix(), process=False)
            except ImportError:
                import trimesh
                trimesh.repair.fix_winding(mesh_eval)
                components = mesh_eval.split(only_watertight=False)
                if len(components) > 1:
                    # keep the largest component
                    mesh_eval = max(components, key=lambda c: len(c.faces))

        # Run Tests
        for _ in range(random_src_point_num):
            source_idx = np.random.randint(0, num_vertices)
            try:
                results = one_test_on_mesh(
                    infer_mesh_path=infer_mesh_path,
                    eval_mesh_path=eval_mesh_path,
                    source_idx=source_idx,
                    ckpt_path=ckpt_path,
                    to_cache_mesh_folder=to_cache_mesh_folder,
                    geodesic_compare_dist=geodesic_compare_dist,
                    device=str(device),
                    solver=solver,
                    preloaded_data=preloaded_data,
                    pipeline=pipeline,
                    mesh_infer=mesh_infer,
                    mesh_eval=mesh_eval
                )

                if results["log_map_geo_error_ours"] > 0.3:
                    res["errors"].append(f"Mesh: {this_mesh_name}, Src: {source_idx}, Error: {results['log_map_geo_error_ours']:.6f}")

                res["log_map_geo_heat"].append(results["log_map_geo_error_heat"])
                res["log_map_geo_ours"].append(results["log_map_geo_error_ours"])
                res["log_map_geo_simple"].append(results["log_map_geo_error_simple"])

                res["log_map_geo_mre_heat"].append(results["log_map_geo_mre_heat"])
                res["log_map_geo_mre_ours"].append(results["log_map_geo_mre_ours"])
                res["log_map_geo_mre_simple"].append(results["log_map_geo_mre_simple"])

                res["log_map_ang_dist_heat"].append(results["log_map_ang_dist_heat"])
                res["log_map_ang_dist_ours"].append(results["log_map_ang_dist_ours"])
                res["log_map_ang_dist_simple"].append(results["log_map_ang_dist_simple"])

                res["log_map_dist_dist_heat"].append(results["log_map_dist_dist_heat"])
                res["log_map_dist_dist_ours"].append(results["log_map_dist_dist_ours"])
                res["log_map_dist_dist_simple"].append(results["log_map_dist_dist_simple"])

                res["log_map_precision_heat"].append(results["log_map_precision_heat"])
                res["log_map_precision_ours"].append(results["log_map_precision_ours"])
                res["log_map_precision_simple"].append(results["log_map_precision_simple"])

                res["log_map_recall_heat"].append(results["log_map_recall_heat"])
                res["log_map_recall_ours"].append(results["log_map_recall_ours"])
                res["log_map_recall_simple"].append(results["log_map_recall_simple"])

                if results["exp_map_l2_error_ours"] >= 0:
                    res["exp_map_ours"].append(results["exp_map_l2_error_ours"])
                if results["exp_map_l2_error_heuristic"] >= 0:
                    res["exp_map_heuristic"].append(results["exp_map_l2_error_heuristic"])
                if results["exp_map_l2_error_simple"] >= 0:
                    res["exp_map_simple"].append(results["exp_map_l2_error_simple"])

                if results["exp_zero_error_ours"] >= 0:
                    res["exp_zero_error_ours"].append(results["exp_zero_error_ours"])
                if results["exp_diff_error_ours"] >= 0:
                    res["exp_diff_error_ours"].append(results["exp_diff_error_ours"])
                if results["log_zero_error_ours"] >= 0:
                    res["log_zero_error_ours"].append(results["log_zero_error_ours"])
                if results["log_diff_error_ours"] >= 0:
                    res["log_diff_error_ours"].append(results["log_diff_error_ours"])

                if results["retraction_logexp_error_ours"] >= 0:
                    res["retraction_logexp_error_ours"].append(results["retraction_logexp_error_ours"])
                if results["retraction_explog_error_ours"] >= 0:
                    res["retraction_explog_error_ours"].append(results["retraction_explog_error_ours"])

                if results["retraction_exp_zero_error_heuristic"] >= 0:
                    res["retraction_exp_zero_error_heuristic"].append(results["retraction_exp_zero_error_heuristic"])
                if results["retraction_dexp_error_heuristic"] >= 0:
                    res["retraction_dexp_error_heuristic"].append(results["retraction_dexp_error_heuristic"])

                if results["retraction_exp_zero_error_simple"] >= 0:
                    res["retraction_exp_zero_error_simple"].append(results["retraction_exp_zero_error_simple"])
                if results["retraction_dexp_error_simple"] >= 0:
                    res["retraction_dexp_error_simple"].append(results["retraction_dexp_error_simple"])

                res["time_log_map_heat"].append(results["time_log_map_heat"])
                res["time_log_map_ours"].append(results["time_log_map_ours"])
                res["time_log_map_simple"].append(results["time_log_map_simple"])

                res["time_exp_map_ours"].append(results["time_exp_map_ours"])
                res["time_exp_map_heuristic"].append(results["time_exp_map_heuristic"])
                res["time_exp_map_simple"].append(results["time_exp_map_simple"])

            except Exception as e:
                print(f"Error processing point {source_idx} on {this_mesh_name}: {e}")

        return res

    except Exception as e:
        print(f"Failed to process mesh {task_tuple}: {e}")
        return None

import argparse

output_dir = os.path.join(project_root, "out", "evaluation")

def main():
    parser = argparse.ArgumentParser(description="Run evaluation on meshes or point clouds.")
    parser.add_argument("--data_folder", type=str, default="data/eval", help="Folder containing .obj files to evaluate.")
    parser.add_argument("--query_suffix", type=str, default="", help="Suffix for infer meshes (e.g. '_raw'). If empty, evaluates all meshes as is.")
    parser.add_argument("--num_processes", type=int, default=1, help="Worker count. Use -1 for all cores except one.")
    parser.add_argument("--limit", type=int, default=0, help="Limit number of samples to evaluate. Default 0 means no limit.")
    parser.add_argument("--num_src_points", type=int, default=10, help="Number of random source points to test per mesh.")
    parser.add_argument("--checkpoint", default=os.path.join(project_root, "checkpoints/explog.ckpt"))
    args = parser.parse_args()
    os.makedirs(output_dir, exist_ok=True)

    GEODESIC_COMPARE_DIST = 0.2       # 用于比较测地线距离的阈值
    LOCAL_RADIUS = 0.25               # 用于拼接的局部半径

    CKPT_PATH = args.checkpoint

    # Resolve data folder path
    if os.path.isabs(args.data_folder):
        TO_CACHE_MESH_FOLDER = args.data_folder
    else:
        TO_CACHE_MESH_FOLDER = os.path.join(project_root, args.data_folder)

    QUERY_SUFFIX = args.query_suffix
    if QUERY_SUFFIX and not QUERY_SUFFIX.startswith("_") and not QUERY_SUFFIX.startswith("."):
         pass

    RANDOM_SRC_POINT_NUM = args.num_src_points          # 每个 mesh 随机选取的源点数量

    # Set random seed for reproducibility
    np.random.seed(0)
    torch.manual_seed(0)

    # Force CPU as requested
    device = torch.device("cpu")
    print(f"Device: {device}")

    print(f"Data Folder: {TO_CACHE_MESH_FOLDER}")
    print(f"Query Suffix: '{QUERY_SUFFIX}'")
    if args.limit > 0:
        print(f"Limiting to first {args.limit} tasks.")

    if not os.path.exists(TO_CACHE_MESH_FOLDER):
        parser.error(f"Mesh folder not found: {TO_CACHE_MESH_FOLDER}")

    # Check if checkpoint exists
    if not os.path.exists(CKPT_PATH):
        parser.error(f"Checkpoint not found: {CKPT_PATH}")

    # Load Model Once (Single Process Optimization)
    print(f"Loading model from {CKPT_PATH}...")
    pipeline = pipeline_module.MyPipeline.load_from_checkpoint(CKPT_PATH).to(device)
    pipeline.eval()
    pipeline.freeze()

    # Prepare Tasks
    all_files = [f for f in os.listdir(TO_CACHE_MESH_FOLDER) if f.endswith(".obj")]
    all_tasks = []

    # Sort for deterministic order
    all_files.sort()

    for f in all_files:
        full_path = os.path.join(TO_CACHE_MESH_FOLDER, f)

        if QUERY_SUFFIX:
            # Mode: Separate Infer and Eval Mesh
            suffix_ext = f"{QUERY_SUFFIX}.obj" # e.g. "_raw.obj"
            if f.endswith(suffix_ext):
                infer_path = full_path
                # Eval name: remove suffix. e.g. abc_raw.obj -> abc.obj
                eval_name = f[:-len(suffix_ext)] + ".obj"
                eval_path = os.path.join(TO_CACHE_MESH_FOLDER, eval_name)

                if not os.path.exists(eval_path):
                    print(f"Warning: Eval mesh {eval_name} not found for {f}, skipping.")
                    continue

                all_tasks.append((infer_path, eval_path))
            else:
                # Skip files that don't match the suffix
                continue
        else:
            # Mode: Standard (Infer = Eval)
            # Avoid processing "auxiliary" files if they look like they might be raw/sampled versions?
            # User said: "If empty, consider all meshes, and do not distinguish eval/infer"
            # So we process everything ending in .obj as a self-contained task
            all_tasks.append((full_path, full_path))

    if args.limit > 0:
        all_tasks = all_tasks[:args.limit]
        print(f"Limited to first {len(all_tasks)} tasks.")

    print(f"Found {len(all_tasks)} tasks from {len(all_files)} files.")

    if not all_tasks:
        print("No tasks found.")
        return

    # Decomposed Metrics Containers
    all_results_log_map_geo_heat = {}
    all_results_log_map_geo_ours = {}
    all_results_log_map_geo_simple = {}

    all_results_log_map_geo_mre_heat = {}
    all_results_log_map_geo_mre_ours = {}
    all_results_log_map_geo_mre_simple = {}

    all_results_log_map_ang_dist_heat = {}
    all_results_log_map_ang_dist_ours = {}
    all_results_log_map_ang_dist_simple = {}

    all_results_log_map_dist_dist_heat = {}
    all_results_log_map_dist_dist_ours = {}
    all_results_log_map_dist_dist_simple = {}

    all_results_log_map_prec_heat = {}
    all_results_log_map_prec_ours = {}
    all_results_log_map_prec_simple = {}

    all_results_log_map_rec_heat = {}
    all_results_log_map_rec_ours = {}
    all_results_log_map_rec_simple = {}

    all_results_exp_map_ours = {}
    all_results_exp_map_heuristic = {}
    all_results_exp_map_simple = {}

    all_results_exp_zero_error_ours = {}
    all_results_exp_diff_error_ours = {}
    all_results_log_zero_error_ours = {}
    all_results_log_diff_error_ours = {}

    all_results_retraction_logexp_error_ours = {}
    all_results_retraction_explog_error_ours = {}

    all_results_retraction_exp_zero_error_heuristic = {}
    all_results_retraction_dexp_error_heuristic = {}

    all_results_retraction_exp_zero_error_simple = {}
    all_results_retraction_dexp_error_simple = {}

    # Time Metrics Containers
    all_results_time_log_map_heat = {}
    all_results_time_log_map_ours = {}
    all_results_time_log_map_simple = {}

    all_results_time_exp_map_ours = {}
    all_results_time_exp_map_heuristic = {}
    all_results_time_exp_map_simple = {}

    # Error logging
    error_log_path = os.path.join(output_dir, "evaluation_errors.txt")
    if os.path.exists(error_log_path):
        os.remove(error_log_path)

    # Prepare partial function
    func = partial(process_single_mesh,
                   ckpt_path_or_model=pipeline,
                   to_cache_mesh_folder=TO_CACHE_MESH_FOLDER,
                   random_src_point_num=RANDOM_SRC_POINT_NUM,
                   geodesic_compare_dist=GEODESIC_COMPARE_DIST,
                   device=device)

    # Initialize Excel/CSV file with headers
    csv_path_incremental = os.path.join(output_dir, "evaluation_results_incremental.csv")
    initial_columns = [
        "Mesh Name",
        "LogMap Geo L1 (Heat)", "LogMap Geo L1 (Ours)", "LogMap Geo L1 (Simple)",
        "LogMap Geo MRE (Heat)", "LogMap Geo MRE (Ours)", "LogMap Geo MRE (Simple)",
        "LogMap Ang Dist (Heat)", "LogMap Ang Dist (Ours)", "LogMap Ang Dist (Simple)",
        "LogMap Dist Dist (Heat)", "LogMap Dist Dist (Ours)", "LogMap Dist Dist (Simple)",
        "LogMap Precision (Heat)", "LogMap Precision (Ours)", "LogMap Precision (Simple)",
        "LogMap Recall (Heat)", "LogMap Recall (Ours)", "LogMap Recall (Simple)",
        "ExpMap L2 (Heuristic)", "ExpMap L2 (Ours)", "ExpMap L2 (Simple)",
        "Appendix Exp Zero (Ours)", "Appendix Exp Jacobian Error (Ours)",
        "Appendix Log Zero (Ours)", "Appendix Log Jacobian Error (Ours)",
        "Retraction Log(Exp(v)) (Ours)", "Retraction Exp(Log(y)) (Ours)",
        "Retraction Exp(0)=x (Heuristic)", "Retraction dExp(0)=I (Heuristic)",
        "Retraction Exp(0)=x (Simple)", "Retraction dExp(0)=I (Simple)",
        "Time LogMap (Heat)", "Time LogMap (Ours)", "Time LogMap (Simple)",
        "Time ExpMap (Heuristic)", "Time ExpMap (Ours)", "Time ExpMap (Simple)"
    ]
    pd.DataFrame(columns=initial_columns).to_csv(csv_path_incremental, index=False)

    # Parallel Execution
    if args.num_processes == -1:
        num_processes = max(1, mp.cpu_count() - 1)
    else:
        num_processes = args.num_processes

    print(f"Using {num_processes} processes for evaluation.")

    from contextlib import nullcontext
    with (nullcontext() if num_processes == 1 else mp.get_context("spawn").Pool(num_processes)) as pool:
        results_iter = map(func, all_tasks) if pool is None else pool.imap_unordered(func, all_tasks)

        for res in tqdm(results_iter, total=len(all_tasks), desc="Evaluating Meshes"):
            if res is None: continue

            name = res["name"]

            # Aggregate LogMap
            if res["log_map_geo_heat"]:
                all_results_log_map_geo_heat[name] = np.mean(res["log_map_geo_heat"])
                all_results_log_map_geo_ours[name] = np.mean(res["log_map_geo_ours"])
                all_results_log_map_geo_simple[name] = np.mean(res["log_map_geo_simple"])

                all_results_log_map_geo_mre_heat[name] = np.mean(res["log_map_geo_mre_heat"])
                all_results_log_map_geo_mre_ours[name] = np.mean(res["log_map_geo_mre_ours"])
                all_results_log_map_geo_mre_simple[name] = np.mean(res["log_map_geo_mre_simple"])

                all_results_log_map_ang_dist_heat[name] = np.mean(res["log_map_ang_dist_heat"])
                all_results_log_map_ang_dist_ours[name] = np.mean(res["log_map_ang_dist_ours"])
                all_results_log_map_ang_dist_simple[name] = np.mean(res["log_map_ang_dist_simple"])

                all_results_log_map_dist_dist_heat[name] = np.mean(res["log_map_dist_dist_heat"])
                all_results_log_map_dist_dist_ours[name] = np.mean(res["log_map_dist_dist_ours"])
                all_results_log_map_dist_dist_simple[name] = np.mean(res["log_map_dist_dist_simple"])

                all_results_log_map_prec_heat[name] = np.mean(res["log_map_precision_heat"])
                all_results_log_map_prec_ours[name] = np.mean(res["log_map_precision_ours"])
                all_results_log_map_prec_simple[name] = np.mean(res["log_map_precision_simple"])

                all_results_log_map_rec_heat[name] = np.mean(res["log_map_recall_heat"])
                all_results_log_map_rec_ours[name] = np.mean(res["log_map_recall_ours"])
                all_results_log_map_rec_simple[name] = np.mean(res["log_map_recall_simple"])

                all_results_time_log_map_heat[name] = np.mean(res["time_log_map_heat"])
                all_results_time_log_map_ours[name] = np.mean(res["time_log_map_ours"])
                all_results_time_log_map_simple[name] = np.mean(res["time_log_map_simple"])

                all_results_time_exp_map_ours[name] = np.mean(res["time_exp_map_ours"])
                all_results_time_exp_map_heuristic[name] = np.mean(res["time_exp_map_heuristic"])
                all_results_time_exp_map_simple[name] = np.mean(res["time_exp_map_simple"])

            # Aggregate ExpMap
            if res["exp_map_ours"]:
                all_results_exp_map_ours[name] = np.mean(res["exp_map_ours"])

            if res["exp_map_heuristic"]:
                all_results_exp_map_heuristic[name] = np.mean(res["exp_map_heuristic"])

            if res["exp_map_simple"]:
                all_results_exp_map_simple[name] = np.mean(res["exp_map_simple"])

            if res["exp_zero_error_ours"]:
                all_results_exp_zero_error_ours[name] = np.mean(res["exp_zero_error_ours"])
            if res["exp_diff_error_ours"]:
                all_results_exp_diff_error_ours[name] = np.mean(res["exp_diff_error_ours"])
            if res["log_zero_error_ours"]:
                all_results_log_zero_error_ours[name] = np.mean(res["log_zero_error_ours"])
            if res["log_diff_error_ours"]:
                all_results_log_diff_error_ours[name] = np.mean(res["log_diff_error_ours"])

            if res["retraction_logexp_error_ours"]:
                all_results_retraction_logexp_error_ours[name] = np.mean(res["retraction_logexp_error_ours"])
            if res["retraction_explog_error_ours"]:
                all_results_retraction_explog_error_ours[name] = np.mean(res["retraction_explog_error_ours"])

            if res["retraction_exp_zero_error_heuristic"]:
                all_results_retraction_exp_zero_error_heuristic[name] = np.mean(res["retraction_exp_zero_error_heuristic"])
            if res["retraction_dexp_error_heuristic"]:
                all_results_retraction_dexp_error_heuristic[name] = np.mean(res["retraction_dexp_error_heuristic"])

            if res["retraction_exp_zero_error_simple"]:
                all_results_retraction_exp_zero_error_simple[name] = np.mean(res["retraction_exp_zero_error_simple"])
            if res["retraction_dexp_error_simple"]:
                all_results_retraction_dexp_error_simple[name] = np.mean(res["retraction_dexp_error_simple"])

            # Log Errors
            if res["errors"]:
                with open(error_log_path, "a") as f:
                    for err in res["errors"]:
                        f.write(err + "\n")
                    f.write("-" * 30 + "\n")

            # Incremental Write to CSV
            try:
                row_data = {
                    "Mesh Name": name,
                    "LogMap Geo L1 (Heat)": np.mean(res["log_map_geo_heat"]) if res["log_map_geo_heat"] else None,
                    "LogMap Geo L1 (Ours)": np.mean(res["log_map_geo_ours"]) if res["log_map_geo_ours"] else None,
                    "LogMap Geo L1 (Simple)": np.mean(res["log_map_geo_simple"]) if res["log_map_geo_simple"] else None,
                    "LogMap Geo MRE (Heat)": np.mean(res["log_map_geo_mre_heat"]) if res["log_map_geo_mre_heat"] else None,
                    "LogMap Geo MRE (Ours)": np.mean(res["log_map_geo_mre_ours"]) if res["log_map_geo_mre_ours"] else None,
                    "LogMap Geo MRE (Simple)": np.mean(res["log_map_geo_mre_simple"]) if res["log_map_geo_mre_simple"] else None,
                    "LogMap Ang Dist (Heat)": np.mean(res["log_map_ang_dist_heat"]) if res["log_map_ang_dist_heat"] else None,
                    "LogMap Ang Dist (Ours)": np.mean(res["log_map_ang_dist_ours"]) if res["log_map_ang_dist_ours"] else None,
                    "LogMap Ang Dist (Simple)": np.mean(res["log_map_ang_dist_simple"]) if res["log_map_ang_dist_simple"] else None,
                    "LogMap Dist Dist (Heat)": np.mean(res["log_map_dist_dist_heat"]) if res["log_map_dist_dist_heat"] else None,
                    "LogMap Dist Dist (Ours)": np.mean(res["log_map_dist_dist_ours"]) if res["log_map_dist_dist_ours"] else None,
                    "LogMap Dist Dist (Simple)": np.mean(res["log_map_dist_dist_simple"]) if res["log_map_dist_dist_simple"] else None,
                    "LogMap Precision (Heat)": np.mean(res["log_map_precision_heat"]) if res["log_map_precision_heat"] else None,
                    "LogMap Precision (Ours)": np.mean(res["log_map_precision_ours"]) if res["log_map_precision_ours"] else None,
                    "LogMap Precision (Simple)": np.mean(res["log_map_precision_simple"]) if res["log_map_precision_simple"] else None,
                    "LogMap Recall (Heat)": np.mean(res["log_map_recall_heat"]) if res["log_map_recall_heat"] else None,
                    "LogMap Recall (Ours)": np.mean(res["log_map_recall_ours"]) if res["log_map_recall_ours"] else None,
                    "LogMap Recall (Simple)": np.mean(res["log_map_recall_simple"]) if res["log_map_recall_simple"] else None,
                    "ExpMap L2 (Heuristic)": np.mean(res["exp_map_heuristic"]) if res["exp_map_heuristic"] else None,
                    "ExpMap L2 (Ours)": np.mean(res["exp_map_ours"]) if res["exp_map_ours"] else None,
                    "ExpMap L2 (Simple)": np.mean(res["exp_map_simple"]) if res["exp_map_simple"] else None,
                    "Appendix Exp Zero (Ours)": np.mean(res["exp_zero_error_ours"]) if res["exp_zero_error_ours"] else None,
                    "Appendix Exp Jacobian Error (Ours)": np.mean(res["exp_diff_error_ours"]) if res["exp_diff_error_ours"] else None,
                    "Appendix Log Zero (Ours)": np.mean(res["log_zero_error_ours"]) if res["log_zero_error_ours"] else None,
                    "Appendix Log Jacobian Error (Ours)": np.mean(res["log_diff_error_ours"]) if res["log_diff_error_ours"] else None,
                    "Retraction Log(Exp(v)) (Ours)": np.mean(res["retraction_logexp_error_ours"]) if res["retraction_logexp_error_ours"] else None,
                    "Retraction Exp(Log(y)) (Ours)": np.mean(res["retraction_explog_error_ours"]) if res["retraction_explog_error_ours"] else None,
                    "Retraction Exp(0)=x (Heuristic)": np.mean(res["retraction_exp_zero_error_heuristic"]) if res["retraction_exp_zero_error_heuristic"] else None,
                    "Retraction dExp(0)=I (Heuristic)": np.mean(res["retraction_dexp_error_heuristic"]) if res["retraction_dexp_error_heuristic"] else None,
                    "Retraction Exp(0)=x (Simple)": np.mean(res["retraction_exp_zero_error_simple"]) if res["retraction_exp_zero_error_simple"] else None,
                    "Retraction dExp(0)=I (Simple)": np.mean(res["retraction_dexp_error_simple"]) if res["retraction_dexp_error_simple"] else None,
                    "Time LogMap (Heat)": np.mean(res["time_log_map_heat"]) if res["time_log_map_heat"] else None,
                    "Time LogMap (Ours)": np.mean(res["time_log_map_ours"]) if res["time_log_map_ours"] else None,
                    "Time LogMap (Simple)": np.mean(res["time_log_map_simple"]) if res["time_log_map_simple"] else None,
                    "Time ExpMap (Heuristic)": np.mean(res["time_exp_map_heuristic"]) if res["time_exp_map_heuristic"] else None,
                    "Time ExpMap (Ours)": np.mean(res["time_exp_map_ours"]) if res["time_exp_map_ours"] else None,
                    "Time ExpMap (Simple)": np.mean(res["time_exp_map_simple"]) if res["time_exp_map_simple"] else None
                }
                pd.DataFrame([row_data]).to_csv(csv_path_incremental, mode='a', header=False, index=False)
            except Exception as e:
                print(f"Incremental CSV write failed: {e}")

    # 计算所有 mesh 的平均误差
    print("定量评估完成！")

    # 2. LogMap Geodesic L1 Error
    if all_results_log_map_geo_heat:
        mean_heat_geo = np.mean(list(all_results_log_map_geo_heat.values()))
        mean_ours_geo = np.mean(list(all_results_log_map_geo_ours.values()))
        mean_simple_geo = np.mean(list(all_results_log_map_geo_simple.values()))

        mean_heat_geo_mre = np.mean(list(all_results_log_map_geo_mre_heat.values()))
        mean_ours_geo_mre = np.mean(list(all_results_log_map_geo_mre_ours.values()))
        mean_simple_geo_mre = np.mean(list(all_results_log_map_geo_mre_simple.values()))

        print(f"--- LogMap Geodesic L1 Error (Radial) ---")
        print(f"Heat Method: {mean_heat_geo:.6f}")
        print(f"Our Method: {mean_ours_geo:.6f}")
        print(f"Simple Method: {mean_simple_geo:.6f}")
        print(f"--- LogMap Geodesic Distance MRE ---")
        print(f"Heat Method: {mean_heat_geo_mre:.6f}")
        print(f"Our Method: {mean_ours_geo_mre:.6f}")
        print(f"Simple Method: {mean_simple_geo_mre:.6f}")

        # 3. Log Map Decomposed Errors
        mean_heat_ang = np.mean(list(all_results_log_map_ang_dist_heat.values()))
        mean_ours_ang = np.mean(list(all_results_log_map_ang_dist_ours.values()))
        mean_simple_ang = np.mean(list(all_results_log_map_ang_dist_simple.values()))

        mean_heat_dist = np.mean(list(all_results_log_map_dist_dist_heat.values()))
        mean_ours_dist = np.mean(list(all_results_log_map_dist_dist_ours.values()))
        mean_simple_dist = np.mean(list(all_results_log_map_dist_dist_simple.values()))

        print(f"--- LogMap Decomposed Errors ---")
        print(f"Mean Angular Distortion (Degree):  Heat={mean_heat_ang:.2f},   Ours={mean_ours_ang:.2f}, Simple={mean_simple_ang:.2f}")
        print(f"Mean Distance Distortion (Rel):    Heat={mean_heat_dist:.4f}, Ours={mean_ours_dist:.4f}, Simple={mean_simple_dist:.4f}")

        # 3.5 Mask Quality
        mean_heat_prec = np.mean(list(all_results_log_map_prec_heat.values()))
        mean_ours_prec = np.mean(list(all_results_log_map_prec_ours.values()))
        mean_simple_prec = np.mean(list(all_results_log_map_prec_simple.values()))

        mean_heat_rec = np.mean(list(all_results_log_map_rec_heat.values()))
        mean_ours_rec = np.mean(list(all_results_log_map_rec_ours.values()))
        mean_simple_rec = np.mean(list(all_results_log_map_rec_simple.values()))

        print(f"--- LogMap Mask Quality ---")
        print(f"Precision (Validity): Heat={mean_heat_prec:.4f}, Ours={mean_ours_prec:.4f}, Simple={mean_simple_prec:.4f}")
        print(f"Recall (Coverage):    Heat={mean_heat_rec:.4f},  Ours={mean_ours_rec:.4f},  Simple={mean_simple_rec:.4f}")

        # Plotting - We need a new plotting function for 3 bars or just stick to pairwise?
        # Let's keep pairwise Heat vs Ours for main plot, maybe add another plot?
        # Or update plot_metric to handle arbitrary number of dicts.
        # For simplicity, stick to Heat vs Ours in plot, but save all to Excel.

        # 1. LogMap Geodesic L1
        plot_metric(all_results_log_map_geo_heat, all_results_log_map_geo_ours, all_results_log_map_geo_simple,
                    'Heat Method', 'Our Method', 'Simple Method',
                    'LogMap Geodesic L1 Error (Radial)', 'Geodesic L1 Error',
                    "evaluation_results_logmap_geo.png")

        plot_metric(all_results_log_map_geo_mre_heat, all_results_log_map_geo_mre_ours, all_results_log_map_geo_mre_simple,
                    'Heat Method', 'Our Method', 'Simple Method',
                    'LogMap Geodesic Distance MRE', 'Mean Relative Error',
                    "evaluation_results_logmap_geo_mre.png")

        # 2. LogMap Angular
        plot_metric(all_results_log_map_ang_dist_heat, all_results_log_map_ang_dist_ours, all_results_log_map_ang_dist_simple,
                    'Heat Method', 'Our Method', 'Simple Method',
                    'LogMap Mean Angular Distortion (Degree)', 'Angular Distortion (Degree)',
                    "evaluation_results_logmap_angular.png")

        # 2.5 LogMap Distance Distortion
        plot_metric(all_results_log_map_dist_dist_heat, all_results_log_map_dist_dist_ours, all_results_log_map_dist_dist_simple,
                    'Heat Method', 'Our Method', 'Simple Method',
                    'LogMap Mean Distance Distortion (Relative)', 'Distance Distortion (Relative)',
                    "evaluation_results_logmap_distance.png")

        # 3. LogMap Recall (Coverage)
        plot_metric(all_results_log_map_rec_heat, all_results_log_map_rec_ours, all_results_log_map_rec_simple,
                    'Heat Method', 'Our Method', 'Simple Method',
                    'LogMap Mask Recall (Coverage)', 'Recall (GT Coverage)',
                    "evaluation_results_logmap_recall.png")

        # 3.5 LogMap Precision (Validity)
        plot_metric(all_results_log_map_prec_heat, all_results_log_map_prec_ours, all_results_log_map_prec_simple,
                    'Heat Method', 'Our Method', 'Simple Method',
                    'LogMap Mask Precision (Validity)', 'Precision (Validity)',
                    "evaluation_results_logmap_precision.png")

    if all_results_exp_map_ours:
        mean_exp_ours = np.mean(list(all_results_exp_map_ours.values()))
        mean_exp_heuristic = 0.0
        if all_results_exp_map_heuristic:
            mean_exp_heuristic = np.mean(list(all_results_exp_map_heuristic.values()))
        mean_exp_simple = 0.0
        if all_results_exp_map_simple:
            mean_exp_simple = np.mean(list(all_results_exp_map_simple.values()))

        print(f"平均 ExpMap L2 Error (Our Method): {mean_exp_ours:.6f}")
        print(f"平均 ExpMap L2 Error (Heuristic): {mean_exp_heuristic:.6f}")
        print(f"平均 ExpMap L2 Error (Simple): {mean_exp_simple:.6f}")

        # 4. ExpMap L2
        plot_metric(all_results_exp_map_heuristic, all_results_exp_map_ours, all_results_exp_map_simple,
                    'ExpMap (Heuristic)', 'ExpMap (Ours)', 'ExpMap (Simple)',
                    'ExpMap L2 Error', 'L2 Error',
                    "evaluation_results_expmap.png",
                    color_1='orange', color_2='green', color_3='gray')

    if all_results_exp_zero_error_ours:
        mean_exp_zero_ours = np.mean(list(all_results_exp_zero_error_ours.values()))
        mean_exp_diff_ours = np.mean(list(all_results_exp_diff_error_ours.values()))
        mean_log_zero_ours = np.mean(list(all_results_log_zero_error_ours.values()))
        mean_log_diff_ours = np.mean(list(all_results_log_diff_error_ours.values()))
        print(f"--- Appendix Metrics (Ours) ---")
        print(f"Exp Zero: {mean_exp_zero_ours:.6e}")
        print(f"Exp Diff RelErr: {mean_exp_diff_ours:.6e}")
        print(f"Log Zero: {mean_log_zero_ours:.6e}")
        print(f"Log Diff RelErr: {mean_log_diff_ours:.6e}")

    # 4.5 Retraction Metrics
    if all_results_retraction_logexp_error_ours or all_results_retraction_explog_error_ours:
        mean_ret_logexp_ours = np.mean(list(all_results_retraction_logexp_error_ours.values()))
        mean_ret_explog_ours = np.mean(list(all_results_retraction_explog_error_ours.values()))

        print(f"--- Retraction Checks (Ours) ---")
        print(f"Log(Exp(v)) RelErr: {mean_ret_logexp_ours:.6e}")
        print(f"Exp(Log(y)) RelErr: {mean_ret_explog_ours:.6e}")

    if all_results_retraction_exp_zero_error_heuristic:
        mean_ret_zero_heur = np.mean(list(all_results_retraction_exp_zero_error_heuristic.values()))
        mean_ret_dexp_heur = np.mean(list(all_results_retraction_dexp_error_heuristic.values()))
        print(f"--- Retraction Checks (Heuristic) ---")
        print(f"Exp(0)=x Error: {mean_ret_zero_heur:.6e}")
        print(f"dExp(0)=I Error: {mean_ret_dexp_heur:.6e}")

    if all_results_retraction_exp_zero_error_simple:
        mean_ret_zero_simp = np.mean(list(all_results_retraction_exp_zero_error_simple.values()))
        mean_ret_dexp_simp = np.mean(list(all_results_retraction_dexp_error_simple.values()))
        print(f"--- Retraction Checks (Simple) ---")
        print(f"Exp(0)=x Error: {mean_ret_zero_simp:.6e}")
        print(f"dExp(0)=I Error: {mean_ret_dexp_simp:.6e}")

    # --- Time Evaluation ---
    if all_results_time_log_map_heat:
        mean_time_log_map_heat = np.mean(list(all_results_time_log_map_heat.values()))
        mean_time_log_map_ours = np.mean(list(all_results_time_log_map_ours.values()))
        print(f"\n--- Execution Time (seconds) ---")
        print(f"LogMap Heat: {mean_time_log_map_heat:.6f} s")
        print(f"LogMap Ours: {mean_time_log_map_ours:.6f} s")

        # 5. LogMap Time
        plot_metric(all_results_time_log_map_heat, all_results_time_log_map_ours, all_results_time_log_map_simple,
                    'Heat Method', 'Our Method', 'Simple Method',
                    'LogMap Execution Time', 'Time (s)',
                    "evaluation_results_time_logmap.png",
                    color_1='cyan', color_2='magenta', color_3='gray')

    if all_results_time_exp_map_ours:
        mean_time_exp_map_ours = np.mean(list(all_results_time_exp_map_ours.values()))
        mean_time_exp_map_heuristic = 0.0
        if all_results_time_exp_map_heuristic:
             mean_time_exp_map_heuristic = np.mean(list(all_results_time_exp_map_heuristic.values()))

        print(f"ExpMap Ours: {mean_time_exp_map_ours:.6f} s")
        print(f"ExpMap Heuristic: {mean_time_exp_map_heuristic:.6f} s")

        # 6. ExpMap Time
        plot_metric(all_results_time_exp_map_heuristic, all_results_time_exp_map_ours, all_results_time_exp_map_simple,
                    'ExpMap (Heuristic)', 'ExpMap (Ours)', 'ExpMap (Simple)',
                    'ExpMap Execution Time', 'Time (s)',
                    "evaluation_results_time_expmap.png",
                    color_1='orange', color_2='green', color_3='gray')

    # --- Save Results to Excel ---
    # Create a DataFrame with all metrics
    # Get all unique mesh names
    all_mesh_names = set()
    all_mesh_names.update(all_results_log_map_geo_heat.keys())
    all_mesh_names.update(all_results_exp_map_ours.keys())
    sorted_mesh_names = sorted(list(all_mesh_names))

    data = []
    for name in sorted_mesh_names:
        row = {
            "Mesh Name": name,
            "LogMap Geo L1 (Heat)": all_results_log_map_geo_heat.get(name, None),
            "LogMap Geo L1 (Ours)": all_results_log_map_geo_ours.get(name, None),
            "LogMap Geo L1 (Simple)": all_results_log_map_geo_simple.get(name, None),
            "LogMap Geo MRE (Heat)": all_results_log_map_geo_mre_heat.get(name, None),
            "LogMap Geo MRE (Ours)": all_results_log_map_geo_mre_ours.get(name, None),
            "LogMap Geo MRE (Simple)": all_results_log_map_geo_mre_simple.get(name, None),
            "LogMap Ang Dist (Heat)": all_results_log_map_ang_dist_heat.get(name, None),
            "LogMap Ang Dist (Ours)": all_results_log_map_ang_dist_ours.get(name, None),
            "LogMap Ang Dist (Simple)": all_results_log_map_ang_dist_simple.get(name, None),
            "LogMap Dist Dist (Heat)": all_results_log_map_dist_dist_heat.get(name, None),
            "LogMap Dist Dist (Ours)": all_results_log_map_dist_dist_ours.get(name, None),
            "LogMap Dist Dist (Simple)": all_results_log_map_dist_dist_simple.get(name, None),
            "LogMap Precision (Heat)": all_results_log_map_prec_heat.get(name, None),
            "LogMap Precision (Ours)": all_results_log_map_prec_ours.get(name, None),
            "LogMap Precision (Simple)": all_results_log_map_prec_simple.get(name, None),
            "LogMap Recall (Heat)": all_results_log_map_rec_heat.get(name, None),
            "LogMap Recall (Ours)": all_results_log_map_rec_ours.get(name, None),
            "LogMap Recall (Simple)": all_results_log_map_rec_simple.get(name, None),
            "ExpMap L2 (Heuristic)": all_results_exp_map_heuristic.get(name, None),
            "ExpMap L2 (Ours)": all_results_exp_map_ours.get(name, None),
            "ExpMap L2 (Simple)": all_results_exp_map_simple.get(name, None),
            "Appendix Exp Zero (Ours)": all_results_exp_zero_error_ours.get(name, None),
            "Appendix Exp Jacobian Error (Ours)": all_results_exp_diff_error_ours.get(name, None),
            "Appendix Log Zero (Ours)": all_results_log_zero_error_ours.get(name, None),
            "Appendix Log Jacobian Error (Ours)": all_results_log_diff_error_ours.get(name, None),
            "Retraction Log(Exp(v)) (Ours)": all_results_retraction_logexp_error_ours.get(name, None),
            "Retraction Exp(Log(y)) (Ours)": all_results_retraction_explog_error_ours.get(name, None),
            "Retraction Exp(0)=x (Heuristic)": all_results_retraction_exp_zero_error_heuristic.get(name, None),
            "Retraction dExp(0)=I (Heuristic)": all_results_retraction_dexp_error_heuristic.get(name, None),
            "Retraction Exp(0)=x (Simple)": all_results_retraction_exp_zero_error_simple.get(name, None),
            "Retraction dExp(0)=I (Simple)": all_results_retraction_dexp_error_simple.get(name, None),
            "Time LogMap (Heat)": all_results_time_log_map_heat.get(name, None),
            "Time LogMap (Ours)": all_results_time_log_map_ours.get(name, None),
            "Time LogMap (Simple)": all_results_time_log_map_simple.get(name, None),
            "Time ExpMap (Heuristic)": all_results_time_exp_map_heuristic.get(name, None),
            "Time ExpMap (Ours)": all_results_time_exp_map_ours.get(name, None),
            "Time ExpMap (Simple)": all_results_time_exp_map_simple.get(name, None)
        }
        data.append(row)

    df = pd.DataFrame(data)

    # Calculate and Append Average Row
    try:
        # Calculate mean for numeric columns
        mean_row = df.select_dtypes(include=[np.number]).mean()
        # Convert Series to DataFrame (transpose) and set Mesh Name
        mean_df = pd.DataFrame(mean_row).T
        mean_df["Mesh Name"] = "AVERAGE"

        # Append to main DataFrame
        df = pd.concat([df, mean_df], ignore_index=True)
    except Exception as e:
        print(f"Error calculating average row: {e}")

    excel_path = os.path.join(output_dir, "evaluation_results.xlsx")
    try:
        df.to_excel(excel_path, index=False)
        print(f"Results saved to {excel_path}")
    except Exception as e:
        print(f"Error saving Excel file: {e}")
        # Fallback to CSV
        csv_path = os.path.join(output_dir, "evaluation_results.csv")
        df.to_csv(csv_path, index=False)
        print(f"Results saved to {csv_path} instead.")

if __name__ == "__main__":
    main()
