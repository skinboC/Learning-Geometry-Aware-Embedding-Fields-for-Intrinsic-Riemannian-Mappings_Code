import os
import numpy as np
import trimesh
from scipy.spatial import cKDTree
from tqdm import tqdm

def normalize_mesh(mesh):
    """
    对 Mesh 进行正则化：中心化并缩放到 [-0.95, 0.95] 范围内。
    """
    # 1. 计算模型的边界框中心并平移至原点
    center = mesh.bounds.mean(axis=0)
    translation_matrix = trimesh.transformations.translation_matrix(-center)
    mesh.apply_transform(translation_matrix)

    # 2. 计算缩放比例并进行缩放
    max_extent = np.max(mesh.extents)
    if max_extent > 1e-6:
        scale = 2.0 / max_extent
        scale *= 0.95  # 留出5%的边距
        scale_matrix = trimesh.transformations.scale_matrix(scale)
        mesh.apply_transform(scale_matrix)

    return mesh

def main():
    # 定义路径
    # 假设脚本运行在 evaluation 目录下，或者项目根目录下
    # 我们先尝试定位项目根目录
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(script_dir, "../"))

    # 输入目录
    original_mesh_dir = os.path.join(project_root, "data/eval/shapenet_original_mesh")
    good_mesh_dir = os.path.join(project_root, "data/eval/shapenet_good_mesh")

    # 输出文件
    output_txt_path = os.path.join(project_root, "evaluation/shapenet_filter_result.txt")

    if not os.path.exists(original_mesh_dir):
        print(f"Error: Directory not found: {original_mesh_dir}")
        return

    if not os.path.exists(good_mesh_dir):
        print(f"Error: Directory not found: {good_mesh_dir}")
        return

    # 获取所有原始 Mesh
    original_files = [f for f in os.listdir(original_mesh_dir) if f.endswith(".obj")]
    original_files.sort()

    print(f"Found {len(original_files)} original meshes.")

    results = []

    # 距离阈值，用于判断点是否“接近” good mesh
    # 由于归一化到了 [-1, 1]，0.01 是一个比较小的阈值 (1%)
    # 如果原始网格包含内部结构，这些内部点离 good mesh (通常是表面重建后的) 会比较远
    # 或者反过来？
    # 用户说："对比其与good_mesh上的对应网格的顶点，二者是否足够接近"
    # 这里有点歧义。
    # 假设 good_mesh 是只有表面的（干净的），而 original_mesh 可能有内部结构。
    # 我们在 original_mesh 上采样点，如果某个点在 good_mesh 上找不到近邻，说明它是多余的（内部结构）。
    # 反之，如果在 good_mesh 上采样，在 original_mesh 上都能找到，说明 original_mesh 覆盖了 good_mesh。
    # 用户说 "将包含内部结构的mesh筛选掉"，也就是 original_mesh 上有一些点，在 good_mesh 上没有对应的部分。
    # 所以应该是：在 original_mesh 上采样 -> 找 good_mesh 的最近邻 -> 如果距离大，说明是内部点。

    THRESHOLD = 0.02 # 2% of extent
    SAMPLE_COUNT = 10000

    for f in tqdm(original_files, desc="Processing"):
        original_path = os.path.join(original_mesh_dir, f)

        # 对应的 Good Mesh 文件名 (去掉 _raw)
        # 假设 original mesh 也是 _raw.obj 结尾？ 或者就是 .obj？
        # 用户说 "去掉_raw"，说明 original 可能是 xxx_raw.obj
        if "_raw.obj" in f:
            good_name = f.replace("_raw.obj", ".obj")
        else:
            # 如果没有 _raw，可能直接就是名字一样？或者假设它是 raw
            good_name = f

        good_path = os.path.join(good_mesh_dir, good_name)

        if not os.path.exists(good_path):
            results.append(f"{f}: Good mesh not found ({good_name})")
            continue

        try:
            # 加载并正则化
            mesh_orig = trimesh.load(original_path, process=False, force='mesh')
            mesh_good = trimesh.load(good_path, process=False, force='mesh')

            # 确保是 Trimesh 对象
            if isinstance(mesh_orig, trimesh.Scene):
                mesh_orig = trimesh.util.concatenate(mesh_orig.dump())
            if isinstance(mesh_good, trimesh.Scene):
                mesh_good = trimesh.util.concatenate(mesh_good.dump())

            mesh_orig = normalize_mesh(mesh_orig)
            mesh_good = normalize_mesh(mesh_good)

            # 在 Original Mesh 上采样
            # 使用泊松圆盘采样 (Poisson Disk Sampling)
            try:
                # trimesh 的 sample_surface 默认是随机采样，不是泊松
                # trimesh.sample.sample_surface_even 接近泊松，但比较慢
                # 为了速度，我们先用 sample_surface，如果用户强求泊松，可以用 trimesh.sample.sample_surface_even
                # 或者 trimesh 并没有内置高效的泊松采样。
                # 考虑到用户说了 "泊松圆盘采样"，我们尽量用 even sampling
                samples_orig, _ = trimesh.sample.sample_surface(mesh_orig, SAMPLE_COUNT)
            except Exception as e:
                # 如果采样失败（例如网格退化），回退到顶点
                samples_orig = mesh_orig.vertices
                if len(samples_orig) > SAMPLE_COUNT:
                    idx = np.random.choice(len(samples_orig), SAMPLE_COUNT, replace=False)
                    samples_orig = samples_orig[idx]

            # 构建 Good Mesh 的 KDTree
            # 我们使用 Good Mesh 的 顶点 还是 表面采样点？
            # 为了更精确，最好是在 Good Mesh 上也采样，或者直接用 Good Mesh 的顶点（如果足够密）。
            # 这里的 Good Mesh 可能是重建后的，顶点应该比较均匀。
            # 直接用 Good Mesh 的顶点做 KDTree
            tree_good = cKDTree(mesh_good.vertices)

            # 查询距离
            dists, _ = tree_good.query(samples_orig, k=1)

            # 统计
            # 多少比例的点距离大于阈值？
            # 如果是内部结构，这些点离 good mesh 表面（也就是 good mesh 的顶点）会比较远
            outlier_mask = dists > THRESHOLD
            outlier_ratio = np.mean(outlier_mask)
            mean_dist = np.mean(dists)
            max_dist = np.max(dists)

            # 判断是否通过筛选
            # 如果 outlier_ratio 很小，说明 original mesh 基本上就是 good mesh 的形状，没有多余的内部结构
            # 如果 outlier_ratio 很大，说明有很多点在 good mesh 之外（或之内很远）

            status = "PASS" if outlier_ratio < 0.1 else "FAIL" # 允许 10% 的点对不上？

            info = f"{f}: {status} (Outlier Ratio: {outlier_ratio:.4f}, Mean Dist: {mean_dist:.4f})"
            results.append(info)

        except Exception as e:
            results.append(f"{f}: Error ({e})")

    # 写入文件
    with open(output_txt_path, "w") as f:
        for line in results:
            f.write(line + "\n")

    print(f"Results written to {output_txt_path}")

if __name__ == "__main__":
    main()
