import numpy as np
from sklearn.tree import DecisionTreeRegressor,plot_tree
import matplotlib.pyplot as plt

rng=np.random.default_rng(42)
X_quad=rng.random((200,1))-0.5
y_quad=X_quad**2+0.025*rng.standard_normal((200,1))

tree_reg=DecisionTreeRegressor(max_depth=2,random_state=42)
tree_reg.fit(X_quad,y_quad)

plot_tree(tree_reg, 
          feature_names=["X_quad"], 
          filled=True,      # Adds color gradients based on the predicted value
          rounded=True,     # Draws nodes with rounded corners
          precision=3)      # Shows 3 decimal places for clarity

plt.title("Decision Tree Regressor (max_depth=2)")
plt.show()