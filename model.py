import torch
import torch.nn as nn


class HousePriceModel(nn.Module):
    """Neural network for predicting house prices."""

    def __init__(self):
        super().__init__()

        # First hidden layer (24 input features -> 16 neurons)
        self.layer1 = nn.Linear(24, 16)

        # Second hidden layer (16 neurons -> 8 neurons)
        self.layer2 = nn.Linear(16, 8)

        # Output layer (8 neurons -> 1 predicted price)
        self.layer3 = nn.Linear(8, 1)

    def forward(self, x):
        # Pass through the first hidden layer
        x = self.layer1(x)
        x = torch.relu(x)

        # Pass through the second hidden layer
        x = self.layer2(x)
        x = torch.relu(x)

        # Produce the final prediction
        x = self.layer3(x)

        return x