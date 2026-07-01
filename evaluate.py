"""Evaluate the three accuracy metrics in Tables 1 and 2 on prepared OBJ files."""

import argparse
import csv
import hashlib
import json
import tempfile
import subprocess
import sys
from pathlib import Path

import numpy as np
import potpourri3d as pp
import torch
import trimesh
from scipy.spatial import cKDTree
from tqdm import tqdm

from evaluation.lib.methods import (
    get_vertex_embedding,
    compute_log_map_ours_point_cloud,
    compute_exponential_map_ours,
)
from evaluation.lib.utils import (
    load_mesh_safe,
    get_tangent_basis,
    generate_tangent_grid,
    interpolate_attributes_barycentric,
)
from src.pipeline import MyPipeline
from src.align_uv import compute_distance_distortion, compute_angular_distortion

ROOT = Path(__file__).resolve().parent
GROUPS = ("clean", "raw", "nonuniform", "noisy")
METRICS = ("distance", "angle_deg", "exp_l2")


def read_jobs(args):
    with args.manifest.open(newline="") as f:
        rows = list(csv.DictReader(f))
    rows = [r for r in rows if args.group == "all" or r["group"] == args.group][
        : args.limit
    ]
    if not rows:
        raise ValueError("No matching shapes in manifest")
    for row in rows:
        folder = args.data / row["group"]
        for key in ("input", "reference"):
            path = folder / row[key]
            if not path.is_file():
                raise FileNotFoundError(
                    f"Missing {path}. See README for the required OBJ layout."
                )
            expected = row.get(key + "_sha256")
            if (
                args.verify
                and expected
                and hashlib.sha256(path.read_bytes()).hexdigest() != expected
            ):
                raise ValueError(f"File differs from the audited input: {path}")
        yield (row, folder / row["input"], folder / row["reference"], args.sources)


def repair_reference(mesh):
    import pymeshlab

    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(vertex_matrix=mesh.vertices, face_matrix=mesh.faces))
    ms.meshing_repair_non_manifold_edges()
    ms.meshing_repair_non_manifold_vertices()
    return trimesh.Trimesh(
        vertices=ms.current_mesh().vertex_matrix(),
        faces=ms.current_mesh().face_matrix(),
        process=False,
    )


def score(job, model):
    row, path, ref, count = job
    m = load_mesh_safe(str(path))
    r = m if path == ref else load_mesh_safe(str(ref))
    if row.get("repair") == "1":
        r = repair_reference(r)
    if not len(r.faces):
        raise ValueError(f"Expected a triangle mesh as reference: {ref}")
    if row.get("vertices") and len(m.vertices) != int(row["vertices"]):
        raise ValueError(f"Unexpected vertex count for {path}")
    V, F = np.asarray(r.vertices), np.asarray(r.faces)
    A = np.asarray(m.vertices)
    out, _ = get_vertex_embedding(str(path), model, mesh=m)
    data = dict(
        vert_embd=out["embd_all_verts"],
        mesh_verts=torch.tensor(A, dtype=torch.float32),
        original_normals=torch.tensor(m.vertex_normals, dtype=torch.float32),
    )
    tree = cKDTree(V)
    heat = pp.MeshHeatMethodDistanceSolver(V, F)
    tr = pp.GeodesicTracer(V, F)
    rng = np.random.RandomState(int(row["seed"]))
    vals = []
    for src in rng.randint(0, len(A), count):
        j = int(tree.query(A[src])[1])
        kw = dict(
            mesh_path=str(path),
            source_idx=int(src),
            ckpt_path="",
            to_cache_mesh_folder=None,
            preloaded_data=data,
            pipeline=model,
        )
        uv = compute_log_map_ours_point_cloud(**kw, mesh_infer=m)["uv"]
        uv = interpolate_attributes_barycentric(A, V, uv)
        mask = heat.compute_distance(j) < 0.2
        # Submission protocol: use the reference geodesic ball before face filtering.
        faces = F[mask[F].all(axis=1)]
        distance = compute_distance_distortion(V, faces, uv)
        _, angle = compute_angular_distortion(V, faces, uv)
        t, u = generate_tangent_grid(
            *get_tangent_basis(m.vertex_normals[src]), radius=0.25, resolution=30
        )
        t = t[np.linalg.norm(u, axis=1) <= 0.25]
        pred = compute_exponential_map_ours(
            **kw, tangent_vectors=torch.tensor(t, dtype=torch.float32)
        )["projected"]
        n = r.vertex_normals[j]
        gt = []
        for vec in t:
            line = tr.trace_geodesic_from_vertex(j, vec - vec.dot(n) * n)
            gt.append(line[-1] if len(line) else V[j])
        error = float(np.linalg.norm(pred - np.asarray(gt), axis=1).mean())
        vals.append((int(src), distance, angle, error))
    if not np.isfinite(vals).all():
        raise ValueError(f"Non-finite metrics for {path}")
    return vals


def load_model(path):
    torch.set_num_threads(1)
    model = MyPipeline.load_from_checkpoint(path, map_location="cpu", strict=True)
    model.freeze()
    return model


def run_jobs(jobs, checkpoint):
    if len(jobs) <= 24:
        model = load_model(checkpoint)
        for job in jobs:
            yield score(job, model)
        return
    # Bound native solver memory. Exchange only plain JSON with a fresh interpreter.
    for i in range(0, len(jobs), 24):
        batch = [
            (row, str(path), str(ref), n) for row, path, ref, n in jobs[i : i + 24]
        ]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "metrics.json"
            subprocess.run(
                [sys.executable, __file__, "--batch", str(checkpoint), str(output)],
                input=json.dumps(batch),
                text=True,
                check=True,
            )
            yield from json.loads(output.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/main"))
    parser.add_argument(
        "--manifest", type=Path, default=ROOT / "evaluation/main_split.csv"
    )
    parser.add_argument(
        "--checkpoint", type=Path, default=ROOT / "checkpoints/explog.ckpt"
    )
    parser.add_argument("--group", choices=("all", *GROUPS), default="all")
    parser.add_argument("--limit", type=int, help="First N rows after group selection")
    parser.add_argument("--sources", type=int, default=10)
    parser.add_argument("--output", type=Path, default=Path("out/main"))
    parser.add_argument(
        "--verify", action="store_true", help="Check input SHA-256 values when provided"
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Check file paths and load weights, then exit",
    )
    args = parser.parse_args()
    if min(args.sources, args.limit if args.limit is not None else 1) < 1:
        parser.error("sources and limit must be positive")
    if not args.checkpoint.is_file():
        parser.error(f"Download the pretrained checkpoint to {args.checkpoint}")
    jobs = list(read_jobs(args))
    if args.check_only:
        load_model(args.checkpoint)
        print(f"Checked {len(jobs)} input/reference pairs and loaded checkpoint.")
        return
    args.output.mkdir(parents=True, exist_ok=True)
    means = {}
    with (args.output / "sources.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["group", "input", "source", *METRICS])
        for job, values in zip(
            jobs, tqdm(run_jobs(jobs, args.checkpoint), total=len(jobs)), strict=True
        ):
            row = job[0]
            writer.writerows([row["group"], row["input"], *v] for v in values)
            means.setdefault(row["group"], []).append(np.mean(values, axis=0)[1:])
    with (args.output / "summary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["group", "shapes", *METRICS])
        for group, values in means.items():
            result = np.mean(values, axis=0).tolist()
            print(group, len(values), dict(zip(METRICS, result)))
            writer.writerow([group, len(values), *result])


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--batch":
        jobs = [(r, Path(p), Path(q), n) for r, p, q, n in json.load(sys.stdin)]
        Path(sys.argv[3]).write_text(
            json.dumps(
                list(run_jobs(jobs, sys.argv[2])), default=float, allow_nan=False
            )
        )
    else:
        main()
