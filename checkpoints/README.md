# Pretrained OCNN model

`explog.ckpt` is the inference export of the research evaluation default, `ckpt.ckpt`. It retains the full state dictionary, epoch 389, global step 37050 and Lightning version 2.5.5. Every tensor was checked for exact equality after export. Training callbacks, optimizer state and machine-specific paths were excluded.

| File | SHA-256 |
| --- | --- |
| Inference export | `afe8441544f74d3afdcae6a270c0ef9da63e5e4e8059ff5a95a3cc001fbe2ea9` |
| Original training archive | `d6c0e9ffdf6a0a7dd65828ebddf430a0142a109d2e3bf3985d3c77e77d414bf5` |

Load from the project root.

```python
from src.pipeline import MyPipeline

model = MyPipeline.load_from_checkpoint(
    "checkpoints/explog.ckpt", map_location="cpu", strict=True
)
model.freeze()
```

The local CPU check used Lightning 2.5.1. That version prints a warning about the newer checkpoint and successfully loads it.
