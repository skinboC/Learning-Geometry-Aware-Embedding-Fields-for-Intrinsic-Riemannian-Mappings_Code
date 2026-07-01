"""Compute local Log and Exp maps on a mesh or point cloud using the CPU."""
import argparse
from pathlib import Path

import numpy as np
import torch
import trimesh
from matplotlib.figure import Figure

from evaluation.lib.methods import (
    compute_exponential_map_ours, compute_log_map_ours_point_cloud, get_vertex_embedding,
)
from evaluation.lib.utils import get_tangent_basis, load_mesh_safe
from src.pipeline import MyPipeline

DEFAULT_CKPT = Path(__file__).resolve().parent / "checkpoints" / "explog.ckpt"


def predict(path=None, source=0, checkpoint=DEFAULT_CKPT):
    mesh = load_mesh_safe(str(path)) if path else trimesh.creation.icosphere(subdivisions=4)
    xyz = np.asarray(mesh.vertices).copy()
    if len(xyz) < 16 or not np.isfinite(xyz).all() or not 0 <= source < len(xyz):
        raise ValueError("Expected at least 16 finite vertices and a valid zero-based source index.")
    center = (xyz.min(0) + xyz.max(0)) / 2
    scale = np.ptp(xyz, axis=0).max() / 1.98
    if scale <= 0:
        raise ValueError("The input has zero spatial extent.")
    normals = np.asarray(mesh.vertex_normals).copy()
    if not np.isfinite(normals).all() or np.linalg.norm(normals[source]) < 1e-6:
        raise ValueError("Invalid normals. Choose a source with a well-defined tangent plane.")
    mesh.vertices = (xyz - center) / scale
    mesh.vertex_normals = normals
    model = MyPipeline.load_from_checkpoint(checkpoint, map_location="cpu", strict=True)
    model.freeze()
    result, _ = get_vertex_embedding(path, model, mesh=mesh)
    data = dict(vert_embd=result["embd_all_verts"],
                mesh_verts=torch.tensor(mesh.vertices, dtype=torch.float32),
                original_normals=torch.tensor(normals, dtype=torch.float32))
    options = dict(mesh_path=str(path), source_idx=source, ckpt_path=str(checkpoint),
                   to_cache_mesh_folder=None, pipeline=model, preloaded_data=data)
    uv = compute_log_map_ours_point_cloud(**options)["uv"]
    valid = (uv != 999).all(axis=1)
    uv[~valid] = np.nan
    basis = np.stack(get_tangent_basis(normals[source]))
    grid = np.linspace(-0.25, 0.25, 31)
    tangent = np.stack(np.meshgrid(grid, grid), axis=-1).reshape(-1, 2)
    tangent = tangent[np.linalg.norm(tangent, axis=1) <= 0.25]
    exp = compute_exponential_map_ours(
        tangent_vectors=torch.tensor(tangent @ basis, dtype=torch.float32), **options)
    if not valid.any() or not np.isfinite(uv[valid]).all() or not np.isfinite(exp["projected"]).all():
        raise RuntimeError("No usable local map. Check input geometry and source normals.")
    return dict(vertices=xyz, source=source, basis=basis, valid=valid, log_uv=uv * scale,
                tangent_uv=tangent * scale, exp_xyz=exp["projected"] * scale + center)


def plot(data, output):
    fig = Figure(figsize=(10, 4.8), layout="constrained")
    left = fig.add_subplot(121)
    right = fig.add_subplot(122, projection="3d")
    uv = data["log_uv"][data["valid"]]
    xyz = data["exp_xyz"]
    left.scatter(*uv.T, c=np.linalg.norm(uv, axis=1), cmap="viridis", s=15)
    left.scatter(0, 0, color="tomato", marker="+", s=70)
    left.set(aspect="equal", xlabel="u", ylabel="v", title="Log map · local vertices")
    right.scatter(*xyz.T, c=np.linalg.norm(data["tangent_uv"], axis=1), cmap="viridis", s=6)
    right.scatter(*data["vertices"][data["source"]], color="tomato", s=35)
    right.set(title="Exp map · projected samples", xlabel="x", ylabel="y", zlabel="z")
    right.set_box_aspect(np.maximum(np.ptp(xyz, axis=0), 1e-8))
    fig.savefig(output, dpi=160)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="OBJ/PLY file. Defaults to a procedural sphere.")
    parser.add_argument("--source-idx", "--source_idx", type=int, default=0)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--output", type=Path, default=Path("out/demo"))
    args = parser.parse_args()
    data = predict(args.input, args.source_idx, args.checkpoint)
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output / "maps.npz", **data)
    plot(data, args.output / "maps.png")
    print(f"Saved {data['valid'].sum()} local vertices and {len(data['exp_xyz'])} Exp samples to {args.output}")


if __name__ == "__main__":
    main()
