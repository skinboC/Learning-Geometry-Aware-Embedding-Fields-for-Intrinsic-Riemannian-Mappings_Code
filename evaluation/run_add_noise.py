import os
import random
import shutil

def process_obj_file(input_path, output_path, noise_range=(0.0, 0.015)):
    """
    处理单个OBJ文件：移除面片，为顶点添加随机偏移

    Args:
        input_path (str): 源OBJ文件路径
        output_path (str): 处理后文件的保存路径
        noise_range (tuple): 随机偏移的范围 (min, max)
    """
    processed_lines = []

    try:
        with open(input_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                # 跳过空行
                if not line:
                    continue

                # 处理顶点行 (v 开头)
                if line.startswith('v '):
                    # 拆分顶点数据 (格式：v x y z [w])
                    parts = line.split()
                    # 确保是有效的顶点行（至少包含 x, y, z）
                    if len(parts) >= 4:
                        try:
                            # 提取并转换XYZ坐标
                            x = float(parts[1])
                            y = float(parts[2])
                            z = float(parts[3])

                            # 添加随机偏移（uniform随机数）
                            x += random.uniform(*noise_range)
                            y += random.uniform(*noise_range)
                            z += random.uniform(*noise_range)

                            # 保留6位小数，保持格式整洁
                            new_vertex_line = f"v {x:.6f} {y:.6f} {z:.6f}"
                            processed_lines.append(new_vertex_line)
                        except ValueError:
                            # 如果坐标转换失败，跳过该行
                            print(f"警告：{input_path} 中无效的顶点行：{line}")
                            continue

                # 过滤掉面片行 (f 开头)，不做任何处理
                # 保留其他类型的行（如vn, vt等）
                elif not line.startswith('f '):
                    processed_lines.append(line)

        # 写入处理后的文件
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(processed_lines))

        print(f"成功处理：{input_path} -> {output_path}")

    except Exception as e:
        print(f"处理文件 {input_path} 时出错：{str(e)}")

def batch_process_obj(input_folder, output_folder, noise_range=(0.0, 0.015)):
    """
    批量处理文件夹中的所有OBJ文件

    Args:
        input_folder (str): 输入文件夹路径
        output_folder (str): 输出文件夹路径
        noise_range (tuple): 随机偏移的范围 (min, max)
    """
    # 检查输入文件夹是否存在
    if not os.path.isdir(input_folder):
        print(f"错误：输入文件夹 {input_folder} 不存在！")
        return

    # 创建输出文件夹（如果不存在）
    os.makedirs(output_folder, exist_ok=True)

    # 遍历输入文件夹中的所有文件
    for filename in os.listdir(input_folder):
        # 只处理OBJ文件（忽略大小写）
        if filename.lower().endswith('.obj'):
            input_path = os.path.join(input_folder, filename)
            output_path = os.path.join(output_folder, filename.replace(".obj", "_noisy.obj"))

            # 跳过目录（只处理文件）
            if os.path.isfile(input_path):
                process_obj_file(input_path, output_path, noise_range)

if __name__ == "__main__":
    # ===================== 配置参数 =====================
    # 输入文件夹路径（请替换为你的实际路径）
    INPUT_FOLDER = r"data/eval/shapenet_good_mesh"
    # 输出文件夹路径（请替换为你的实际路径）
    OUTPUT_FOLDER = r"data/eval/shapenet_good_mesh_noisy"
    # 随机偏移范围（0 ~ 0.015）
    NOISE_MIN = 0.0
    NOISE_MAX = 0.015
    # ====================================================

    # 执行批量处理
    batch_process_obj(INPUT_FOLDER, OUTPUT_FOLDER, (NOISE_MIN, NOISE_MAX))
    print("\n处理完成！")
