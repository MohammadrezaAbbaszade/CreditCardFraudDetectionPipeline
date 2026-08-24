import torch.nn as nn


class FraudMLP(nn.Module):
    """Simple 3-hidden-layer MLP for binary fraud classification.

    No Sigmoid on the output layer - it returns raw logits, expected to be
    paired with nn.BCEWithLogitsLoss (see train.py), not plain BCELoss.
    """

    def __init__(self, input_dim):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, 1),
        )

    def forward(self, x):
        return self.network(x)