"""Train a random forest on the Iris dataset, report held-out accuracy and save the model."""

import joblib
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import cross_val_score, train_test_split

MODEL_PATH = "iris_model.pkl"
SEED = 42


def main():
    iris = load_iris()
    x_train, x_test, y_train, y_test = train_test_split(
        iris.data, iris.target, test_size=0.2, stratify=iris.target, random_state=SEED
    )

    model = RandomForestClassifier(random_state=SEED)
    cv_scores = cross_val_score(model, x_train, y_train, cv=5)
    print(f"5-fold cross-validation accuracy on the training split: {cv_scores.mean():.3f}")

    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    print(f"Accuracy on the held-out test split: {accuracy_score(y_test, predictions):.3f}")
    print(classification_report(y_test, predictions, target_names=iris.target_names))

    joblib.dump(model, MODEL_PATH)
    print(f"Saved {MODEL_PATH}")


if __name__ == "__main__":
    main()
