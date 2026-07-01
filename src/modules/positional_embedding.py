import torch
import torch.nn as nn
import math

class PositionalEmbedding(nn.Module):
    """
    Positional Embedding Module for 3D coordinates.
    """
    def __init__(self, k: int):
        super().__init__()
        if k < 0 or k % 2 != 0:
            raise ValueError("k must be a positive even integer. (or 0 if you don't want positional embedding)")
        if k == 0:
            self.k = 0
            self.PE_output_dim = 3
            return
        self.k = k
        self.PE_output_dim = 3 * k + 3          # 3 for the original coordinates
        # Number of frequencies needed: k / 2 pairs of (sin, cos)
        self.num_frequencies = k // 2
        # Create the frequencies: [2^0, 2^1, ..., 2^(num_frequencies-1)]
        self.register_buffer('frequencies', 2**torch.arange(self.num_frequencies, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.k == 0:
            return x

        N = x.size(0)
        assert x.dim() == 2 and x.size(1) == 3, f"Input tensor must be of shape [N, 3], but got {x.shape}"

        scaled_x = x.unsqueeze(-1) * self.frequencies * math.pi
        sin_vals = torch.sin(scaled_x)
        cos_vals = torch.cos(scaled_x)
        # Resulting shape: [N, 3, 2 * num_frequencies] which is [N, 3, k]
        embedded = torch.cat([sin_vals, cos_vals], dim=-1)

        # Reshape the tensor to flatten the last two dimensions (3 and k)
        # Resulting shape: [N, 3 * k]
        output = embedded.view(N, -1)
        # concat the original coordinates
        output = torch.cat([x, output], dim=-1)  # [N, 3 * k + 3]

        return output
