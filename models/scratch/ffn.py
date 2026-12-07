"""
Position-wise Feed-Forward Network (d_model=512, d_ff=2048).
Owner: Hoàng Lâm Tùng (24021661)
"""

import torch
import torch.nn as nn


class FeedForwardNetwork(nn.Module):
    """Mạng Feed-Forward hai tầng áp dụng độc lập lên từng vị trí token."""

    def __init__(self, d_model: int = 512, d_ff: int = 2048, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor đầu vào shape (batch_size, seq_len, d_model).

        Returns:
            Tensor đầu ra cùng shape (batch_size, seq_len, d_model).
        """
        return self.net(x)
