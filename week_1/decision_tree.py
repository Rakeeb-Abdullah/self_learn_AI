from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier,export_graphviz
from graphviz import Source

iris=load_iris(as_frame=True)
X_iris=iris.data[["petal length (cm)","petal width (cm)"]].values
y_iris=iris.target

tree_clf=DecisionTreeClassifier(max_depth=2,random_state=42)
tree_clf.fit(X_iris,y_iris)

export_graphviz(
    tree_clf,
    out_file="iris_tree.dot",
    feature_names=iris.feature_names[2:],
    class_names=iris.target_names,
    rounded=True,
    filled=True
)

Source.from_file("iris_tree.dot")