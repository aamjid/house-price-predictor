import torch
import torch.nn as nn

from model import HousePriceModel
from dataset import (
    X_train_tensor,
    X_test_tensor,
    y_train_tensor,
    y_test_tensor
)

# Create the neural network
model = HousePriceModel()

# Loss function
criterion = nn.MSELoss()

# Optimizer
optimizer = torch.optim.SGD(model.parameters(), lr=0.0001)

# Train the model
for epoch in range(100):
    optimizer.zero_grad()

    predictions = model(X_train_tensor)
    loss = criterion(predictions, y_train_tensor)

    loss.backward()
    optimizer.step()

    if epoch % 10 == 0:
        print(f"Epoch {epoch}: Loss = {loss.item()}")

# Evaluate the model
model.eval()

with torch.no_grad():
    test_predictions = model(X_test_tensor)
    test_loss = criterion(test_predictions, y_test_tensor)

print(f"Test Loss: {test_loss.item()}")