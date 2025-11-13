import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
data = load_iris()
X = data.data
y = data.target
accuracy_results = {}
decision_tree = DecisionTreeClassifier()
dt_scores = cross_val_score(decision_tree, X, y, cv=5)
dt_accuracy = dt_scores.mean()
accuracy_results["Decision Tree"] = dt_accuracy
decision_tree.fit(X, y)
dt_y_pred = decision_tree.predict(X)
print("\nDecision Tree Results:")
print(f"Cross-Validation Accuracy: {dt_accuracy:.2f}")
print("Classification Report:\n",
classification_report(y, dt_y_pred, target_names=data.target_names))
dt_conf_matrix = confusion_matrix(y, dt_y_pred)
plt.figure(figsize=(6, 4))
sns.heatmap(dt_conf_matrix, annot=True, fmt="d", cmap="Blues",
xticklabels=data.target_names, yticklabels=data.target_names)
plt.title("Decision Tree- Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()