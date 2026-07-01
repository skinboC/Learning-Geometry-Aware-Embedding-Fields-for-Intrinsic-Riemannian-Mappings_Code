import sys
import os
import trimesh
import numpy as np
from tqdm import tqdm

# Insert project root at the BEGINNING of sys.path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Ensure evaluation is in sys.path
test_code_dir = os.path.dirname(__file__)
if test_code_dir not in sys.path:
    sys.path.append(test_code_dir)

from evaluation.lib.utils import sample_non_uniform

def main():
    to_process_mesh_dir = os.path.join(project_root, "data/eval/shapenet_good_mesh")
    target_mesh_dir = os.path.join(project_root, "data/eval/shapenet_good_mesh_left_heavy")
    methods = ["left_heavy"]
    num_sample_points = 15000
    factor = 1.0

    # 创建目标目录（如果不存在）
    os.makedirs(target_mesh_dir, exist_ok=True)

    if not os.path.exists(to_process_mesh_dir):
        print(f"Directory not found: {to_process_mesh_dir}")
        return

    all_mesh_paths = [
        os.path.join(to_process_mesh_dir, f)
        for f in os.listdir(to_process_mesh_dir)
        if f.endswith(".obj") and not f.startswith("nonuniform_")
    ]

    for mesh_path in tqdm(all_mesh_paths, desc="Processing meshes"):
        #print(f"Processing {os.path.basename(mesh_path)}...")
        mesh = trimesh.load(mesh_path, process=False)
        for method in methods:
            try:
                points = sample_non_uniform(mesh, n_samples=num_sample_points, mode=method, factor=factor)
            except Exception as e:
                print(f"Error sampling {method} for {os.path.basename(mesh_path)}: {e}")
                continue

            # 保存点云到新的 obj 文件中，文件名为「nonuniform_{method}_{original_name}.obj」
            new_file_name = f"{os.path.basename(mesh_path).replace('.obj', '')}_{method}.obj"
            new_file_path = os.path.join(target_mesh_dir, new_file_name)
            # 将 points 保存为 obj 文件格式
            with open(new_file_path, 'w') as f:
                for pt in points:
                    f.write(f"v {pt[0]} {pt[1]} {pt[2]}\n")
          #  print(f"Saved to {new_file_path}")

if __name__ == "__main__":
    main()
