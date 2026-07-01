import pandas as pd
import torch
from sklearn.model_selection import train_test_split

# Load the dataset
df = pd.read_csv("data/dataset_2.csv")

# Convert Yes/No values to 1/0
df["Has_Pool"] = df["Has_Pool"].replace({"Yes": 1, "No": 0}).astype(int)

# One-hot encode categorical columns
df = pd.get_dummies(
    df,
    columns=["Location", "Street_Type", "Furnishing", "Property_Type"],
    dtype=int
)

# Remove rows with missing values
df = df.dropna()

# Separate features and target
X = df.drop(columns=["Price"])
y = df["Price"]

# Scale the input features
for column in X.columns:
    X[column] = (X[column] - X[column].min()) / (X[column].max() - X[column].min())

# Scale the target values
y = (y - y.min()) / (y.max() - y.min())

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Convert to PyTorch tensors
X_train_tensor = torch.tensor(X_train.to_numpy(), dtype=torch.float32)
X_test_tensor = torch.tensor(X_test.to_numpy(), dtype=torch.float32)

y_train_tensor = torch.tensor(
    y_train.to_numpy(),
    dtype=torch.float32
).unsqueeze(1)

y_test_tensor = torch.tensor(
    y_test.to_numpy(),
    dtype=torch.float32
).unsqueeze(1)