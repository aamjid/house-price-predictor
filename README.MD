# 🏠 House Price Predictor using PyTorch

A beginner-friendly machine learning project built with **Python** and **PyTorch** that predicts house prices based on property features using a neural network.

## 📌 Project Overview

This project demonstrates the complete machine learning workflow:

* Loading a dataset
* Cleaning and preprocessing data
* Encoding categorical features
* Scaling numerical features
* Splitting data into training and testing sets
* Building a neural network with PyTorch
* Training the model
* Evaluating model performance

The model learns the relationship between house features and their prices using supervised learning.

---

## 📂 Project Structure

```text
house-price-predictor/
│
├── data/
│   └── dataset_2.csv
│
├── data.py          # Data loading and preprocessing
├── model.py         # Neural network model
├── train.py         # Model training and evaluation
├── predict.py       # Reserved for future predictions
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 🧠 Model Architecture

The neural network consists of:

* Input Layer: 24 features
* Hidden Layer 1: 16 neurons + ReLU
* Hidden Layer 2: 8 neurons + ReLU
* Output Layer: 1 neuron (predicted house price)

Loss Function:

* Mean Squared Error (MSELoss)

Optimizer:

* Stochastic Gradient Descent (SGD)

Learning Rate:

* 0.0001

Epochs:

* 100

---

## 📊 Data Preprocessing

The following preprocessing steps are performed:

* Converted `Has_Pool` values from Yes/No to 1/0
* Applied one-hot encoding to categorical features
* Removed rows with missing values
* Normalized all input features using Min-Max scaling
* Normalized the target house prices using Min-Max scaling
* Split the dataset into training and testing sets (80/20)

---

## 🚀 How to Run

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/house-price-predictor.git
```

### 2. Move into the project folder

```bash
cd house-price-predictor
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Train the model

```bash
python train.py
```

---

## 📈 Example Output

```text
Epoch 0: Loss = 0.01244
Epoch 10: Loss = 0.01242
Epoch 20: Loss = 0.01240
...
Epoch 90: Loss = 0.01224

Test Loss: 0.01021
```

---

## 🛠 Technologies Used

* Python
* PyTorch
* Pandas
* Scikit-learn

---

## 📚 What I Learned

Through this project I learned how to:

* Prepare data for machine learning
* Normalize numerical data
* Encode categorical variables
* Split data into training and testing datasets
* Convert data into PyTorch tensors
* Build a neural network using `nn.Module`
* Implement the forward pass
* Apply ReLU activation functions
* Train a model using gradient descent
* Evaluate model performance on unseen data
* Organize a machine learning project into multiple Python files

---

## 🔮 Future Improvements

* Save and load trained models
* Predict prices for new houses
* Add feature standardization options
* Experiment with different optimizers (such as Adam)
* Tune hyperparameters
* Add visualizations for training loss

---

## 👤 Author

Created by **Amjid Khan** as part of a hands-on journey learning PyTorch and machine learning.
