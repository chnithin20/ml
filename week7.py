import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score, confusion_matrix
iris = load_iris()
X = iris.data[:, :2]
y = iris.target
print(iris.DESCR)
X_train, X_test, y_train, y_test = train_test_split(X,
y, test_size=0.3, random_state=42)
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train, y_train)
y_pred = knn.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
conf_matrix = confusion_matrix(y_test, y_pred)
print(f"Accuracy: {accuracy*100:.2f}%")
print("Confusion Matrix")
print(conf_matrix)
plt.figure(figsize=(8, 6))
plt.scatter(X_train[:, 0], X_train[:, 1], c=y_train, cmap='coolwarm', marker='o',s=100,
label='Training Data')
plt.scatter(X_test[:, 0], X_test[:, 1], c='green', marker='x', s=200, label='Test Data')
for test_point in X_test:
    distances, indices = knn.kneighbors([test_point])
    for index in indices[0]:
        neighbor = X_train[index]
        plt.plot([test_point[0], neighbor[0]],[test_point[1], neighbor[1]],
                 'k--', lw=1)
plt.xlabel('Sepal length')
plt.ylabel('Sepal width')
plt.title('K-Nearest Neighbors Visualization (Iris Dataset) k=3')
plt.legend()
plt.show()
