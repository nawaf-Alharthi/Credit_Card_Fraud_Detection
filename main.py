from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import classification_report, confusion_matrix


def evaluate_models(data):
    X = data.drop(columns="Class")
    y = data["Class"]
    if set(y.unique()) != {0, 1}:
        raise ValueError("Class must contain both non-fraud (0) and fraud (1).")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    models = {
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Linear SVM": make_pipeline(StandardScaler(), SVC(kernel="linear")),
    }
    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        results[name] = (
            confusion_matrix(y_test, predictions, labels=[0, 1]),
            classification_report(y_test, predictions, labels=[0, 1], zero_division=0),
        )
    return results


def main():
    path = Path(__file__).resolve().parent / "creditcard.csv"
    if not path.is_file():
        raise SystemExit("Missing creditcard.csv. See README.md for dataset instructions.")
    for name, (matrix, report) in evaluate_models(pd.read_csv(path)).items():
        print(f"\n{name}")
        print(matrix)
        print(report)


if __name__ == "__main__":
    main()
