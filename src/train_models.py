import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
import joblib
import json
import os

data = pd.read_csv("data/earthquake_data.csv")

X = data.drop("earthquake_occurred", axis=1)
y = data["earthquake_occurred"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

models = {}

rf_clf = RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    random_state=42,
)
rf_clf.fit(X_train, y_train)
y_pred_rf = rf_clf.predict(X_test)
rf_metrics = {
    "accuracy": accuracy_score(y_test, y_pred_rf),
    "precision": precision_score(y_test, y_pred_rf, zero_division=0),
    "recall": recall_score(y_test, y_pred_rf, zero_division=0),
    "f1": f1_score(y_test, y_pred_rf, zero_division=0),
}
models["RandomForest"] = {
    "model": rf_clf,
    "metrics": rf_metrics,
}
print("Random Forest Metrics")
print(rf_metrics)

lr_pipeline = Pipeline(
    steps=[
        ("scaler", StandardScaler()),
        (
            "clf",
            LogisticRegression(
                max_iter=1000,
                random_state=42,
            ),
        ),
    ]
)
lr_pipeline.fit(X_train, y_train)
y_pred_lr = lr_pipeline.predict(X_test)
lr_metrics = {
    "accuracy": accuracy_score(y_test, y_pred_lr),
    "precision": precision_score(y_test, y_pred_lr, zero_division=0),
    "recall": recall_score(y_test, y_pred_lr, zero_division=0),
    "f1": f1_score(y_test, y_pred_lr, zero_division=0),
}
models["LogisticRegression"] = {
    "model": lr_pipeline,
    "metrics": lr_metrics,
}
print("Logistic Regression Metrics")
print(lr_metrics)

svm_pipeline = Pipeline(
    steps=[
        ("scaler", StandardScaler()),
        (
            "clf",
            SVC(
                kernel="rbf",
                probability=True,
                random_state=42,
            ),
        ),
    ]
)
svm_pipeline.fit(X_train, y_train)
y_pred_svm = svm_pipeline.predict(X_test)
svm_metrics = {
    "accuracy": accuracy_score(y_test, y_pred_svm),
    "precision": precision_score(y_test, y_pred_svm, zero_division=0),
    "recall": recall_score(y_test, y_pred_svm, zero_division=0),
    "f1": f1_score(y_test, y_pred_svm, zero_division=0),
}
models["SVM"] = {
    "model": svm_pipeline,
    "metrics": svm_metrics,
}
print("SVM Metrics")
print(svm_metrics)

best_model_name = None
best_f1 = -1.0

for name, obj in models.items():
    f1 = obj["metrics"]["f1"]
    if f1 > best_f1:
        best_f1 = f1
        best_model_name = name

os.makedirs("models", exist_ok=True)

for name, obj in models.items():
    file_name = f"models/{name.lower()}_model.pkl"
    joblib.dump(obj["model"], file_name)

metrics_output = {
    "RandomForest": rf_metrics,
    "LogisticRegression": lr_metrics,
    "SVM": svm_metrics,
    "best_model": best_model_name,
}

with open("models/metrics.json", "w") as f:
    json.dump(metrics_output, f, indent=4)

with open("models/best_model_name.txt", "w") as f:
    f.write(best_model_name)

print("Best model:", best_model_name)
print("All models saved in models/ folder")
