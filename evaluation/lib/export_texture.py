import os
import numpy as np

def export_textured_local_patch(output_dir, prefix, V, F, uv, mask, radius):
    """
    Exports the entire mesh as an OBJ file. The local patch defined by the mask
    is textured using 'texture.png', while the rest of the mesh is untextured.

    Args:
        output_dir: Directory to save the files.
        prefix: Prefix for the exported files (e.g. 'mesh_textured').
        V: Original mesh vertices (N, 3).
        F: Original mesh faces (M, 3).
        uv: Computed LogMap coordinates for all vertices (N, 2).
        mask: Boolean array (N,) indicating valid local neighborhood vertices.
        radius: The local radius used for LogMap (used to normalize UVs to [0,1]).
    """
    os.makedirs(output_dir, exist_ok=True)

    # 1. Normalize UVs from [-radius, radius] to [0, 1] for all vertices
    uv_norm = (uv / (2.0 * radius)) + 0.5
    uv_norm = np.clip(uv_norm, 0.0, 1.0)

    # 2. Separate faces into textured (all vertices in mask) and plain
    valid_faces_mask = mask[F[:, 0]] & mask[F[:, 1]] & mask[F[:, 2]]
    F_textured = F[valid_faces_mask]
    F_plain = F[~valid_faces_mask]

    # 3. File paths
    obj_path = os.path.join(output_dir, f"{prefix}.obj")
    mtl_name = f"{prefix}.mtl"
    mtl_path = os.path.join(output_dir, mtl_name)
    tex_name = "texture.png" # Assuming this already exists in output_dir

    # 4. Write OBJ file
    with open(obj_path, 'w') as f:
        f.write(f"mtllib {mtl_name}\n")

        # Write all vertices
        for v in V:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")

        # Write all texture coordinates (vt)
        for vt in uv_norm:
            f.write(f"vt {vt[0]:.6f} {vt[1]:.6f}\n")

        # Write textured faces
        if len(F_textured) > 0:
            f.write(f"usemtl mat_textured\n")
            for face in F_textured:
                # OBJ indices are 1-based. Since V and UV are parallel, indices match.
                idx0, idx1, idx2 = face[0] + 1, face[1] + 1, face[2] + 1
                f.write(f"f {idx0}/{idx0} {idx1}/{idx1} {idx2}/{idx2}\n")

        # Write plain faces
        if len(F_plain) > 0:
            f.write(f"usemtl mat_plain\n")
            for face in F_plain:
                idx0, idx1, idx2 = face[0] + 1, face[1] + 1, face[2] + 1
                # No UV indices for plain faces
                f.write(f"f {idx0} {idx1} {idx2}\n")

    # 5. Write MTL file
    with open(mtl_path, 'w') as f:
        # Textured material
        f.write(f"newmtl mat_textured\n")
        f.write("Ka 1.0 1.0 1.0\n")
        f.write("Kd 1.0 1.0 1.0\n")
        f.write("Ks 0.0 0.0 0.0\n")
        f.write(f"map_Kd {tex_name}\n\n")

        # Plain material
        f.write(f"newmtl mat_plain\n")
        f.write("Ka 0.8 0.8 0.8\n")
        f.write("Kd 0.8 0.8 0.8\n")
        f.write("Ks 0.0 0.0 0.0\n")

    print(f"\n[Success] Exported full mesh to {output_dir}")
    print(f" -> OBJ: {obj_path}")
    print(f" -> MTL: {mtl_path}")
    print(f" -> Assumes PNG exists at: {os.path.join(output_dir, tex_name)}\n")
