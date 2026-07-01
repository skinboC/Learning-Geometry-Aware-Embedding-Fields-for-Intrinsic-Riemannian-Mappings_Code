# Learning Geometry-Aware Embedding Fields for Intrinsic Riemannian Mappings

ExpLog predicts local logarithmic and exponential maps on triangle meshes and point clouds.

**[Download pretrained weights from Google Drive](https://drive.google.com/drive/folders/12Tvcn0qwEGXCUkT1pVfWbY3yXV8KpIqg?usp=sharing)** and save the file as `checkpoints/explog.ckpt`.

## Quick start

Run from the repository root with Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python demo.py
```

The demo runs on a sphere without a dataset. Open `out/demo/maps.png` to see the maps. To use your own OBJ or PLY file, choose a zero-based source vertex index.

```bash
python demo.py --input shape.obj --source-idx 42 --output out/shape
```

## Main evaluation · Tables 1 and 2

The dataset is excluded. Place the normalized OBJ inputs and reference meshes listed in the [evaluation manifest](evaluation/main_split.csv) under `data/main/<group>/`, where `<group>` is `clean`, `raw`, `nonuniform` or `noisy`.

```bash
python -m pip install -r requirements-eval.txt
python evaluate.py --check-only --verify
python evaluate.py
```

Results are saved to `out/main/summary.csv`. Evaluation uses 10 seeded sources per shape. The original source indices were unavailable. The [distance metric](src/align_uv.py) follows the submission code, which uses `abs(L_uv / L_3D - 1)`. The paper prints the reciprocal ratio.

## Training

Place normalized triangle meshes in `data/train_meshes/` with at least 600 vertices each.

```bash
python -m src.data_prepare.explog_data_gen --N 600 --M 400 --max_vector_length 0.25
python -m src.data_prepare.check_non_bijective --dist_threshold 0.5
python train.py --data data --epochs 400 --batch-size 4 --devices 1
```

Training checkpoints are saved under `out/train/`. The default AdamW weight decay is 0.01. Use `--weight-decay 0.0001` for the value reported in the paper.
