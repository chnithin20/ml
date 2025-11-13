import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.datasets import load_iris

# Load the dataset
data = load_iris()
X = data.data
y = data.target

# Dictionary to store accuracy results
accuracy_results = {}

#2. K-Nearest Neighbors Classifier
knn = KNeighborsClassifier(n_neighbors=3)
knn_scores = cross_val_score(knn, X, y, cv=5)
knn_accuracy = knn_scores.mean()
accuracy_results["K-Nearest Neighbors"] = knn_accuracy
knn.fit(X, y)
knn_y_pred = knn.predict(X)
print("\nK-Nearest Neighbors Results:")
print(f"Cross-Validation Accuracy: {knn_accuracy:.2f}")
print("Classification Report:\n",
classification_report(y, knn_y_pred, target_names=data.target_names))
knn_conf_matrix = confusion_matrix(y, knn_y_pred)
plt.figure(figsize=(6, 4))
sns.heatmap(knn_conf_matrix, annot=True, fmt="d", cmap="Blues",
xticklabels=data.target_names, yticklabels=data.target_names)
plt.title("K-Nearest Neighbors- Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()