import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from imblearn.over_sampling import SMOTE


print("\n====================================")
print("AI FRAUD DETECTION MODEL TRAINING")
print("====================================\n")


data = pd.read_csv(
    "dataset/PS_20174392719_1491204439457_log.csv"
)

print("Dataset Loaded Successfully")
print("\nDataset Shape:")
print(data.shape)

print("\nChecking Missing Values:")
print(data.isnull().sum())

print("\nFraud Distribution:")
print(data["isFraud"].value_counts())


data = data.drop(
    ["nameOrig", "nameDest"],
    axis=1
)

data["type"] = data["type"].map({

    "PAYMENT":0,
    "TRANSFER":1,
    "CASH_OUT":2,
    "DEBIT":3,
    "CASH_IN":4

})


X = data.drop(
    "isFraud",
    axis=1
)

y = data["isFraud"]


print("\nApplying SMOTE...")

smote = SMOTE(
    random_state=42
)

X_resampled, y_resampled = smote.fit_resample(
    X,
    y
)

print("SMOTE Completed")

print("\nBalanced Dataset:")
print(
    pd.Series(y_resampled).value_counts()
)


X_train, X_test, y_train, y_test = train_test_split(

    X_resampled,
    y_resampled,

    test_size=0.2,

    random_state=42

)


models = {

    "Logistic Regression":
    LogisticRegression(
        max_iter=1000
    ),

    "Decision Tree":
    DecisionTreeClassifier(),

    "Random Forest":
    RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ),

    "XGBoost":
    XGBClassifier(
        eval_metric="logloss"
    )

}


best_model = None
best_name = ""
best_accuracy = 0


print("\n====================================")
print("MODEL COMPARISON")
print("====================================")


for name, model in models.items():

    print(f"\nTraining {name}...\n")

    model.fit(
        X_train,
        y_train
    )

    predictions = model.predict(
        X_test
    )

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    precision = precision_score(
        y_test,
        predictions
    )

    recall = recall_score(
        y_test,
        predictions
    )

    f1 = f1_score(
        y_test,
        predictions
    )

    print(f"Model      : {name}")
    print(f"Accuracy   : {accuracy:.4f}")
    print(f"Precision  : {precision:.4f}")
    print(f"Recall     : {recall:.4f}")
    print(f"F1 Score   : {f1:.4f}")

    if accuracy > best_accuracy:

        best_accuracy = accuracy
        best_model = model
        best_name = name


print("\n====================================")
print("BEST MODEL")
print("====================================")

print(f"Model Name : {best_name}")
print(f"Accuracy   : {best_accuracy:.4f}")


best_predictions = best_model.predict(
    X_test
)

print("\nClassification Report:\n")

print(
    classification_report(
        y_test,
        best_predictions
    )
)

print("\nConfusion Matrix:\n")

print(
    confusion_matrix(
        y_test,
        best_predictions
    )
)


joblib.dump(
    best_model,
    "best_model.pkl"
)

print("\nModel Saved Successfully")
print("File Name : best_model.pkl")


sample_data = np.array([

    1,
    1,
    50000,
    50000,
    0,
    0,
    50000,
    1

]).reshape(1, -1)

result = best_model.predict(
    sample_data
)

print("\n====================================")
print("SAMPLE PREDICTION")
print("====================================")

if result[0] == 1:

    print("Fraudulent Transaction Detected")

else:

    print("Legitimate Transaction")


print("\nTraining Completed Successfully")