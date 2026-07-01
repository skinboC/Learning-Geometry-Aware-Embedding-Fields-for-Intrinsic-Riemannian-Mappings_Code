"""OCNN architecture and training defaults for the public code."""
from dataclasses import dataclass



@dataclass
class GlobalConfiguration:
    embedding_dim: int = 256
    octree_depth: int = 6
    octree_full_depth: int = 4
    octree_nempty: bool = False
    data_folder: str = "data"
    num_workers: int = 0
    batch_size: int = 4
    val_batch_size: int = 1
    num_queries_per_mesh: int = 10000
    epochs: int = 400
    learning_rate: float = 1e-3
    weight_decay: float = 0.01


global_config = GlobalConfiguration()
