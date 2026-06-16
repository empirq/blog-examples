import numpy as np


# -----------------------------
# 1. Input data
# -----------------------------
# x = study hours
x = np.array([
    [1.0],
    [2.0],
    [3.0],
    [4.0],
    [5.0],
])

# y = pass/fail
# 0 = fail, 1 = pass
y = np.array([
    [0.0],
    [0.0],
    [1.0],
    [1.0],
    [1.0],
])


# -----------------------------
# 2. Initialize weights
# -----------------------------
np.random.seed(42)

w = np.random.randn(1, 1)
b = np.zeros((1, 1))


# -----------------------------
# 3. Activation function
# -----------------------------
def sigmoid(z):
    return 1 / (1 + np.exp(-z))


# -----------------------------
# 4. Loss function
# -----------------------------
def binary_cross_entropy(y_true, y_pred):
    epsilon = 1e-9

    loss = -np.mean(
        y_true * np.log(y_pred + epsilon)
        + (1 - y_true) * np.log(1 - y_pred + epsilon)
    )

    return loss


# -----------------------------
# 5. Training loop
# -----------------------------
learning_rate = 0.1
epochs = 5000

for epoch in range(epochs):
    # Forward pass
    z = x @ w + b
    
    # Activation
    y_pred = sigmoid(z)

    # Calculate loss
    loss = binary_cross_entropy(y, y_pred)

    # Backpropagation
    error = y_pred - y

    dw = (x.T @ error) / len(x)
    db = np.mean(error)

    # Optimizer: update weights/biases
    w = w - learning_rate * dw
    b = b - learning_rate * db

    # Print progress occasionally
    if epoch % 500 == 0:
        print(f"Epoch {epoch}, Loss: {loss:.4f}")


# -----------------------------
# Final learned parameters
# -----------------------------
print("\nFinal weight:", w)
print("Final bias:", b)

# -----------------------------
# Test predictions
# -----------------------------
test_x = np.array([
    [1.5],
    [2.5],
    [3.5],
    [6.0],
])

z = test_x @ w + b
predictions = sigmoid(z)

print("\nPredictions:")
for hours, prediction in zip(test_x, predictions):
    print(f"{hours[0]} study hours → pass probability: {prediction[0]:.4f}")
