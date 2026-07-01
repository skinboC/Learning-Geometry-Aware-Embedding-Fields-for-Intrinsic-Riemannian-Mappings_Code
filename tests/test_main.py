"""Check the main split and run one end-to-end query without ShapeNet."""
import csv
from collections import Counter
from pathlib import Path
import tempfile
import unittest

import numpy as np
import trimesh

from evaluate import ROOT, load_model, score


class MainEvaluationTest(unittest.TestCase):
    def test_split(self):
        with (ROOT / "evaluation/main_split.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(Counter(r["group"] for r in rows),
                         dict(clean=1000, raw=200, nonuniform=200, noisy=200))
        self.assertEqual(len({(r["group"], r["input"]) for r in rows}), 1600)
        for row in rows:
            self.assertEqual(len(row["input_sha256"]), 64)
            if row["reference"] != row["input"]:
                self.assertEqual(len(row["reference_sha256"]), 64)

    def test_one_source(self):
        model = load_model(ROOT / "checkpoints/explog.ckpt")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sphere.obj"
            trimesh.creation.icosphere(subdivisions=3, radius=0.6).export(path)
            result = score(({"seed": "42"}, path, path, 1), model)
        self.assertEqual(np.shape(result), (1, 4))
        self.assertEqual(result[0][0], 102)
        self.assertTrue(np.isfinite(result).all())
        self.assertTrue(np.all(np.asarray(result[0][1:]) > 0))
