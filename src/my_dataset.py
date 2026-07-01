"""Mesh queries for OCNN. Vertex indices are local until collation."""
from pathlib import Path

import numpy as np
import pytorch_lightning as pl
import torch
import trimesh
from ocnn.octree import Octree, Points, merge_octrees
from torch.utils.data import DataLoader, Dataset

from config.global_config import global_config as cfg


def encode_geometry(vertices, normals):
    xyz = torch.as_tensor(vertices, dtype=torch.float32)
    normals = torch.as_tensor(normals, dtype=torch.float32)
    octree = Octree(depth=cfg.octree_depth, full_depth=cfg.octree_full_depth)
    octree.build_octree(Points(xyz, normals))
    octree.construct_all_neigh()
    return dict(vertices=xyz, normals=normals, octree=octree,
                batch=torch.zeros(len(xyz), dtype=torch.long))


class ExpLogDataset(Dataset):
    def __init__(self, folder, training=False):
        self.files = sorted(Path(folder).glob("*.pt"))
        if not self.files:
            raise ValueError(f"No .pt files in {folder}")
        self.training = training

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        data = torch.load(self.files[index], weights_only=True, map_location="cpu")
        mesh = trimesh.Trimesh(vertices=data["vertices"], faces=data["faces"], process=False)
        sample = encode_geometry(data["vertices"], mesh.vertex_normals.copy())
        q = data["exp_log_data"]
        src = q["src_pts_idx"].repeat_interleave(q["pos"].shape[1])
        if self.training:
            size = min(cfg.num_queries_per_mesh, len(src))
            indices = np.random.choice(len(src), size, replace=False)
        else:
            indices = src == src[0]
        mask = q.get("mask", torch.ones_like(src, dtype=torch.bool))
        sample.update(explog_src_idx=src[indices], explog_mask=mask.flatten()[indices],
                      explog_pos=q["pos"].reshape(-1, 3)[indices],
                      explog_vec=q["vec"].reshape(-1, 3)[indices])
        return sample


def collate(samples):
    if len(samples) == 1:
        return samples[0]
    tree = merge_octrees([s["octree"] for s in samples])
    tree.construct_all_neigh()
    sizes = [len(s["vertices"]) for s in samples]
    offsets = np.cumsum([0] + sizes[:-1])
    batch = dict(octree=tree, batch=torch.arange(len(samples)).repeat_interleave(torch.tensor(sizes)))
    batch["explog_src_idx"] = torch.cat([s["explog_src_idx"] + int(offset)
                                        for s, offset in zip(samples, offsets)])
    for name in ("vertices", "normals", "explog_pos", "explog_vec", "explog_mask"):
        batch[name] = torch.cat([s[name] for s in samples])
    return batch


class ExpLogDataModule(pl.LightningDataModule):
    def _loader(self, split):
        training = split == "train"
        dataset = ExpLogDataset(Path(cfg.data_folder) / f"{split}_data", training)
        return DataLoader(dataset, batch_size=cfg.batch_size if training else cfg.val_batch_size,
                          shuffle=training, num_workers=cfg.num_workers, collate_fn=collate)

    def train_dataloader(self):
        return self._loader("train")

    def val_dataloader(self):
        if not (Path(cfg.data_folder) / "val_data").is_dir():
            return []
        return self._loader("val")

    def test_dataloader(self):
        return self._loader("test")
