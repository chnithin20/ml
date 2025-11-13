import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn import metrics
import matplotlib.pyplot as plt
from sklearn import tree
iris = load_iris()
X = iris.data
y = iris.target
print(iris.DESCR)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = DecisionTreeClassifier(criterion='entropy', random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
accuracy = metrics.accuracy_score(y_test, y_pred)
print("Accuracy before tuning:", accuracy)
param_grid = {
'criterion': ['gini', 'entropy'],
'max_depth': [3, 5, 7, None],
'min_samples_split': [2, 5, 10]
}
grid_search = GridSearchCV(DecisionTreeClassifier(random_state=42), param_grid, cv=5)
grid_search.fit(X_train, y_train)
best_model = grid_search.best_estimator_
print("Best Parameters:", grid_search.best_params_)
print("Best Model Accuracy after tuning:", grid_search.best_score_)
y_pred_best = best_model.predict(X_test)
final_accuracy = metrics.accuracy_score(y_test, y_pred_best)
print("Final Accuracy with tuned model:", final_accuracy)
plt.figure(figsize=(12, 8))
tree.plot_tree(best_model, filled=True,
feature_names=iris.feature_names, class_names=iris.target_names,
rounded=True)
plt.title("Tuned Decision Tree")
plt.show()