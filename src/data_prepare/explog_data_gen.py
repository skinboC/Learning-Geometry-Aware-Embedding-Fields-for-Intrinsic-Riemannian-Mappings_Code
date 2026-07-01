import numpy as np
import os
import torch
import potpourri3d as pp3d
import trimesh

from tqdm import tqdm
from multiprocessing import Pool # <--- 新增导入

def generate_data_for_single_mesh(mesh: trimesh.Trimesh,
                                  N: int,
                                  M: int,
                                  max_vector_length: float,
                                  is_point_cloud="auto"
                                  ) -> dict:
    """
    Generate exp-log data for a single mesh.
    :param mesh: A trimesh object representing the mesh.
    :param N: Number of source points to randomly select from the mesh vertices.
    :param M: Number of random vectors to generate for each source point.
    :param max_vector_length: Maximum length for the random vectors.
    :param is_point_cloud: If "auto", determine based on mesh.faces. 对于点云模型，其只应该被用于测试而非训练。
    :return: Dictionary containing vertices, faces and exp_log_data.
    """

    if is_point_cloud == "auto":
        is_point_cloud = not hasattr(mesh, "faces") or len(mesh.faces) == 0
    if is_point_cloud:
        raise ValueError("Supervised geodesic tracing requires a triangle mesh.")
    else:
        V, F = mesh.vertices, mesh.faces
        tracer = pp3d.GeodesicTracer(V,F)
        # 随机选中 N 个顶点作为源点
        src_pts_idx = np.random.choice(len(V), N, replace=False)
        all_vecs = []

        # 对每个源点，随机生成 M 个与法线垂直的向量
        for src_pt in src_pts_idx:
            normal_src_pt = mesh.vertex_normals[src_pt]  # 法线
            random_vectors = []
            for _ in range(M):
                vec = np.random.rand(3) - 0.5  # 生成一个随机向量
                vec -= vec.dot(normal_src_pt) * normal_src_pt  # 使其与法线垂直
                while np.linalg.norm(vec) < 1e-6:  # 确保向量不为零
                    vec = np.random.rand(3) - 0.5
                    vec -= vec.dot(normal_src_pt) * normal_src_pt
                vec /= np.linalg.norm(vec)  # 归一化
                # 这里，进行平方是为了使得向量按面积均匀
                vec *= (np.random.uniform(0, 1))**0.5 * max_vector_length
                random_vectors.append(vec)
            random_vectors = np.array(random_vectors)
            all_vecs.append(random_vectors)

        # 对每个源点和每个向量进行测地线追踪，得到其对应的 position（即 trace 的最后一个点）
        all_positions = []
        for i, src_pt in enumerate(src_pts_idx):
            positions = []
            for vec in all_vecs[i]:
                trace_pts = tracer.trace_geodesic_from_vertex(src_pt, vec)
                if len(trace_pts) > 0:
                    positions.append(trace_pts[-1])  # 取 trace 的最后一个点作为最终 position
                else:
                    raise ValueError("No trace points found")
            all_positions.append(np.array(positions))

        #  print("all_positions shape:", np.array(all_positions).shape)  # (N, M, 3)
        #  print("all_vecs shape:", np.array(all_vecs).shape)  # (N, M, 3)
        #  print("src_pts_idx shape:", np.array(src_pts_idx).shape)  # (N,)

        # 转换为 torch tensor
        # UserWarning: Creating a tensor from a list of numpy.ndarrays is extremely slow. Please consider converting the list to a single numpy.ndarray with numpy.array() before converting to a tensor. (Triggered internally at /pytorch/torch/csrc/utils/tensor_new.cpp:254.)
        V = torch.tensor(V, dtype=torch.float32)
        F = torch.tensor(F, dtype=torch.int64)
        src_pts_idx = np.array(src_pts_idx, dtype=np.int64)  # (N,)
        all_positions = np.array(all_positions, dtype=np.float32)  # (N, M, 3)
        all_vecs = np.array(all_vecs, dtype=np.float32)  # (N, M, 3)
        src_pts_idx = torch.tensor(src_pts_idx, dtype=torch.int64)
        all_positions = torch.tensor(all_positions, dtype=torch.float32)
        all_vecs = torch.tensor(all_vecs, dtype=torch.float32)

        return_data = {
            'vertices': V,
            'faces': F,
            #'curvature_normed': torch.tensor(curvature_values, dtype=torch.float32),  # (V, )
            'exp_log_data': {
                'src_pts_idx': src_pts_idx,  # (N,)
                'pos': all_positions,  # (N, M, 3)
                'vec': all_vecs  # (N, M, 3)
            }
        }

        return return_data


# =========================================================================================
# =========================== 以下是为多进程重写的部分 ======================================
# =========================================================================================

def _process_file(args: tuple):
    """
    用于多进程的辅助函数，处理单个文件。
    :param args: 包含 (obj_file, INPUT_MESH_DIR, OUTPUT_DATA_DIR, N, M, max_vector_length) 的元组
    """
    obj_file, INPUT_MESH_DIR, OUTPUT_DATA_DIR, N, M, max_vector_length = args
    try:
        mesh_path = os.path.join(INPUT_MESH_DIR, obj_file)
        mesh = trimesh.load(mesh_path, force='mesh', process=False)
        if mesh.faces is None or len(mesh.faces) == 0:
            mesh = trimesh.load(mesh_path, process=False)
            is_point_cloud = True
        else:
            is_point_cloud = False

        # 核心！
        exp_log_data = generate_data_for_single_mesh(mesh, N, M, max_vector_length, is_point_cloud=is_point_cloud)
        output_file = os.path.join(OUTPUT_DATA_DIR, f"{os.path.splitext(obj_file)[0]}_explog_data.pt")
        torch.save(exp_log_data, output_file)
        return None # 成功时返回 None
    except Exception as e:
        return f"Error processing {obj_file}: {e}" # 失败时返回错误信息


def generate_explog_data(INPUT_MESH_DIR: str, OUTPUT_DATA_DIR: str,
                         N=100, M=1000, max_vector_length=0.3, num_processes: int = None) -> None:
    """
    从输入目录中的网格 (.obj) 文件生成 exp-log 数据，并将其保存在输出目录中。
    此函数使用多进程并行处理文件。
    :param INPUT_MESH_DIR: 包含输入网格文件 (.obj) 的目录。
    :param OUTPUT_DATA_DIR: 将保存输出数据的目录。
    :param N, M, max_vector_length: generate_data_for_single_mesh 的参数。
    :param num_processes: 使用的并行进程数。如果为 None，则默认为系统 CPU 核心数。
    """

    assert os.path.exists(INPUT_MESH_DIR), f"Input mesh directory {INPUT_MESH_DIR} does not exist."
    all_obj_files = [f for f in os.listdir(INPUT_MESH_DIR) if f.endswith('.obj') and not f.startswith('.')]
    if not all_obj_files:
        raise ValueError(f"No .obj files found in the input directory {INPUT_MESH_DIR}.")

    os.makedirs(OUTPUT_DATA_DIR, exist_ok=True)

    if num_processes is None:
        num_processes = os.cpu_count()

    print(f"Found {len(all_obj_files)} .obj files in {INPUT_MESH_DIR}.")
    print(f"Processing in parallel with {num_processes} processes...")
    print(f"Output data will be saved to {OUTPUT_DATA_DIR}.")

    # 为每个文件创建一个任务参数列表
    tasks = [(obj_file, INPUT_MESH_DIR, OUTPUT_DATA_DIR, N, M, max_vector_length) for obj_file in all_obj_files]

    # 使用多进程池处理文件
    if num_processes == 1:
        results = list(tqdm(map(_process_file, tasks), total=len(tasks)))
    else:
        with Pool(processes=num_processes) as pool:
            results = list(tqdm(pool.imap_unordered(_process_file, tasks), total=len(tasks)))


    # 打印在工作进程中捕获到的任何错误
    errors = [res for res in results if res is not None]
    if errors:
        print("\n--- Errors occurred during processing ---")
        for error_msg in errors:
            print(error_msg)
        raise RuntimeError(f"{len(errors)} meshes failed")


if __name__ == "__main__":
    import argparse
    # 1. 初始化参数解析器
    parser = argparse.ArgumentParser(description="生成 exp-log 数据脚本")

    # 2. 添加参数 (设置 default 值以保持原有逻辑)
    parser.add_argument('--input_mesh_dir', type=str, default='data/train_meshes',
                        help='输入 Mesh 文件夹路径')

    parser.add_argument('--output_data_dir', type=str, default='data/train_data_not_filtered',
                        help='输出数据保存路径')

    parser.add_argument('--N', type=int, default=600,
                        help='参数 N，一共有多少个src pt (默认: 600)')

    parser.add_argument('--M', type=int, default=400,
                        help='参数 M，每个src pt射出多少条线 (默认: 400)')

    parser.add_argument('--max_vector_length', type=float, default=0.25,
                        help='最大向量长度 (默认: 0.25)')

    parser.add_argument('--num_processes', type=int, default=1,
                        help='并行进程数 (默认: 36)')

    # 3. 解析参数
    args = parser.parse_args()

    if not os.path.exists(args.output_data_dir):
        os.makedirs(args.output_data_dir, exist_ok=True)

    # 4. 调用函数，传入解析后的参数
    generate_explog_data(
        args.input_mesh_dir,
        args.output_data_dir,
        N=args.N,
        M=args.M,
        max_vector_length=args.max_vector_length,
        num_processes=args.num_processes
    )

    print("Exp-log data generation completed.")
