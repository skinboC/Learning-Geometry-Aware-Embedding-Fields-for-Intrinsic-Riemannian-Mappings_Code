"""CPU checks using procedural geometry only."""
import unittest
import numpy as np
import torch
import trimesh

from demo import predict
from src.my_dataset import collate, encode_geometry
from src.data_prepare.explog_data_gen import generate_data_for_single_mesh
from src.data_prepare.check_non_bijective import clean_ambiguous_data_torch_batch


class SmokeTest(unittest.TestCase):
    def test_checkpoint_and_maps(self):
        result = predict()
        valid = result["valid"]
        self.assertTrue(valid[0])
        self.assertTrue(np.isfinite(result["log_uv"][valid]).all())
        self.assertTrue(np.isfinite(result["exp_xyz"]).all())
        self.assertEqual(len(result["exp_xyz"]), len(result["tangent_uv"]))
        self.assertLess(np.linalg.norm(result["log_uv"][0]), 0.1)

    def test_queries_and_batch_offsets(self):
        mesh = trimesh.creation.icosphere(subdivisions=2, radius=0.8)
        q = generate_data_for_single_mesh(mesh, 2, 16, 0.25)["exp_log_data"]
        mask = clean_ambiguous_data_torch_batch(q["vec"], q["pos"], dist_threshold=0.5)
        self.assertEqual(tuple(mask.shape), (2, 16))
        samples = []
        for _ in range(2):
            sample = encode_geometry(mesh.vertices.copy(), mesh.vertex_normals.copy())
            sample.update(explog_src_idx=q["src_pts_idx"].repeat_interleave(16),
                          explog_pos=q["pos"].flatten(0, 1), explog_vec=q["vec"].flatten(0, 1),
                          explog_mask=mask.flatten())
            samples.append(sample)
        batch = collate(samples)
        self.assertTrue(torch.equal(batch["explog_src_idx"][32:],
                                    samples[1]["explog_src_idx"] + len(mesh.vertices)))
