import pandas as pd

df = pd.read_csv("StudentsPerformance.csv")

print(df.head())
print(df.info())
# Create Average Marks

df["Average"] = (
    df["math score"] +
    df["reading score"] +
    df["writing score"]
) / 3

# Pass = 1, Fail = 0

df["Result"] = (df["Average"] >= 50).astype(int)
# Convert all text columns into numbers
df = pd.get_dummies(df, drop_first=True)
# Features (Input)
# Features (Input)
X = df.drop(["Average", "Result"], axis=1)


# Target (Output)
y = df["Result"]

print(df.head())
print(X.head())
print(y.head())
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Create Decision Tree Model
dt = DecisionTreeClassifier(random_state=42)

# Train the model
dt.fit(X_train, y_train)

# Predict on test data
prediction = dt.predict(X_test)

# Calculate Accuracy
accuracy = accuracy_score(y_test, prediction)

print("Decision Tree Accuracy:", accuracy)
from sklearn.ensemble import RandomForestClassifier

# Create Random Forest Model
rf = RandomForestClassifier(random_state=42)

# Train the model
rf.fit(X_train, y_train)

# Predict
rf_prediction = rf.predict(X_test)

# Accuracy
rf_accuracy = accuracy_score(y_test, rf_prediction)

print("Random Forest Accuracy:", rf_accuracy)
from sklearn.metrics import confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay
import matplotlib.pyplot as plt

cm = confusion_matrix(y_test, rf_prediction)

print(cm)

from sklearn.metrics import RocCurveDisplay

# Confusion Matrix
# Confusion Matrix
ConfusionMatrixDisplay(confusion_matrix=cm).plot()
plt.title("Confusion Matrix")

plt.savefig("confusion_matrix.png")
print("Confusion Matrix image saved!")

plt.close()
# ROC Curve
# ROC Curve
from sklearn.metrics import roc_curve, auc

y_prob = rf.predict_proba(X_test)[:, 1]

fpr, tpr, _ = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(6,6))
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
plt.plot([0,1],[0,1],"--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.grid(True)

plt.savefig("roc_curve.png")
print("ROC Curve image saved!")

plt.close()