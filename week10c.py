import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.datasets import load_iris

# Load the dataset
data = load_iris()
X = data.data
y = data.target

# Dictionary to store accuracy results
accuracy_results = {}

#3. Logistic Regression Classifier
logistic_regression = LogisticRegression(max_iter=200)
lr_scores = cross_val_score(logistic_regression, X, y, cv=5)
lr_accuracy = lr_scores.mean()
accuracy_results["Logistic Regression"] = lr_accuracy
logistic_regression.fit(X, y)
lr_y_pred =logistic_regression.predict(X)
print("\nLogisticRegressionResults:")
print(f"Cross-ValidationAccuracy:{lr_accuracy:.2f}")
print("ClassificationReport:\n",
classification_report(y,lr_y_pred,target_names=data.target_names))
lr_conf_matrix=confusion_matrix(y,lr_y_pred)
plt.figure(figsize=(6,4))
sns.heatmap(lr_conf_matrix,annot=True,fmt="d",cmap="Blues",
xticklabels=data.target_names,yticklabels=data.target_names)
plt.title("LogisticRegression-ConfusionMatrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()
#FinalAccuracyComparison
print("\nFinalComparisonofCross-ValidationAccuracies:")
for name, accuracy in accuracy_results.items():
    print(f"{name}:{accuracy:.2f}")
