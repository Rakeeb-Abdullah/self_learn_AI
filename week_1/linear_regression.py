import numpy as np
import matplotlib.pyplot as plt

m = 100
n = 1

X = 2 * np.random.rand(m, n)
y = 4 + 3 * X + np.random.randn(m, n)

w = np.random.randn(n, 1)
b = np.random.randn(1)

epoch = 100
eta = 0.01
E = []

for i in range(epoch):
    y_hat = X.dot(w) + b
    error = y_hat - y
    cost = np.sum(error ** 2) / (2 * m)
    E.append(cost)

    w = w - eta * X.T.dot(error) / m
    b = b - eta * np.sum(error) / m

# Plot the error separately from the regression fit.
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(range(1, epoch + 1), E, color='blue', linewidth=2)
axes[0].set_title('Training Error')
axes[0].set_xlabel('Epochs')
axes[0].set_ylabel('Mean Squared Error')
axes[0].grid(True)

x_line = np.linspace(X.min(), X.max(), 100)
y_line = w[0, 0] * x_line + b[0]

axes[1].scatter(X, y, color='blue', label='Data')
axes[1].plot(x_line, y_line, color='red', linewidth=2, label='Best fit line')
axes[1].set_title('Linear Regression Fit')
axes[1].set_xlabel('X')
axes[1].set_ylabel('y')
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
plt.show()