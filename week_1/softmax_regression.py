import numpy as np
import matplotlib.pyplot as plt

def softmax(thetas, X):
    scores = X.dot(thetas.T)
    # Subtract max score for numerical stability to prevent np.exp overflow
    scores -= np.max(scores, axis=1, keepdims=True)
    exp_scores = np.exp(scores)
    probabilities = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)
    return probabilities



def softmax_regression(X, y,epochs=100, eta=0.001):
    m, n = X.shape
    k = len(np.unique(y))
    thetas = np.random.randn(k, n)

    # One-hot encode y so it matches the shape of 'probabilities' (m, k)
    y_one_hot = np.zeros((m, k))
    y_one_hot[np.arange(m), y] = 1

    E = []

    for epoch in range(epochs):
        probabilities = softmax(thetas, X)


        
        # Corrected gradient calculation
        gradients = (1 / m) * (probabilities - y_one_hot).T.dot(X)
        thetas -= eta * gradients
        
        # Calculate cross-entropy loss and append to E
        loss = - (1 / m) * np.sum(y_one_hot * np.log(probabilities + 1e-8))
        E.append(loss)
        
    return thetas, E



# Predict function to test our learned thetas
def predict(thetas, X):
    probabilities = softmax(thetas, X)
    return np.argmax(probabilities, axis=1)

# 2. Generate a toy dataset (3 classes, 2 features)
np.random.seed(42)
# Class 0 (centered at [2, 2])
X0 = np.random.randn(50, 2) + np.array([2, 2])
y0 = np.zeros(50, dtype=int)
# Class 1 (centered at [-2, 2])
X1 = np.random.randn(50, 2) + np.array([-2, 2])
y1 = np.ones(50, dtype=int)
# Class 2 (centered at [0, -2])
X2 = np.random.randn(50, 2) + np.array([0, -2])
y2 = np.full(50, 2, dtype=int)

X = np.vstack([X0, X1, X2])
y = np.concatenate([y0, y1, y2])

# Add a bias term (a column of 1s) to the X matrix
# This allows the model to shift its decision boundaries off the origin
X_b = np.c_[np.ones((len(X), 1)), X]

# 3. Train the model
print("Training model...")
thetas, loss_history = softmax_regression(X_b, y, epochs=1000, eta=0.1)

# 4. Evaluate the model
predictions = predict(thetas, X_b)
accuracy = np.mean(predictions == y) * 100
print(f"Training Accuracy: {accuracy:.2f}%")

# 5. Plot the loss history
plt.plot(loss_history, color='blue', linewidth=2)
plt.title("Model Training: Cross-Entropy Loss Over Epochs")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid(True, linestyle='--', alpha=0.7)
plt.show()