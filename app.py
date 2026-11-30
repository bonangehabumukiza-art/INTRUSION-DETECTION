"""Network Intrusion Detection Practical - script version.
Run from this folder: python run_analysis.py
"""
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

df = pd.read_csv("Network-intrusion-detection-dataset.csv")
print("Original shape:", df.shape)
print(df.head())
print(df.dtypes)
print("\\nMissing values:\\n", df.isnull().sum())

cols = [c for c in df.columns if c != "conn_id"]
print("Duplicates excluding conn_id:", df.duplicated(subset=cols).sum())
df = df.drop_duplicates(subset=cols).copy()
print("Cleaned shape:", df.shape)

plt.figure(figsize=(7, 5))
for lab, name, colour in [(0, "Normal", "blue"), (1, "Attack", "red")]:
    s = df[df["label"] == lab]
    plt.scatter(s["rerror_rate"], s["count"], c=colour, label=name, alpha=0.6)
plt.title("Count vs rerror_rate by Traffic Type")
plt.xlabel("rerror_rate")
plt.ylabel("count")
plt.legend()
plt.tight_layout()
plt.show()

features = ["count", "rerror_rate", "failed_logins"]
X, y = df[features], df["label"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print("Training:", X_train.shape, y_train.shape)
print("Testing:", X_test.shape, y_test.shape)

log_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(random_state=42, max_iter=1000))
])
tree_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("model", DecisionTreeClassifier(random_state=42))
])
log_pipe.fit(X_train, y_train)
tree_pipe.fit(X_train, y_train)

for name, pipe in [("Logistic Regression", log_pipe), ("Decision Tree", tree_pipe)]:
    pred = pipe.predict(X_test)
    print("\\n", name)
    print("Accuracy :", round(accuracy_score(y_test, pred), 3))
    print("Precision:", round(precision_score(y_test, pred, zero_division=0), 3))
    print("Recall   :", round(recall_score(y_test, pred, zero_division=0), 3))
    print("F1-score :", round(f1_score(y_test, pred, zero_division=0), 3))
    print("Confusion matrix:\\n", confusion_matrix(y_test, pred, labels=[0, 1]))
    print(classification_report(y_test, pred, labels=[0, 1], target_names=["Normal", "Attack"], zero_division=0))
