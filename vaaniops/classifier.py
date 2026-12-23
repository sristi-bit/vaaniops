"""Fault classifier (Slice 1, Day 4)."""
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split


def train_classifier(X, y, test_size: float = 0.25, random_state: int = 42):
    """Split held-out, fit RandomForest, return (model, X_test, y_test)."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    model = RandomForestClassifier(n_estimators=100, random_state=random_state)
    model.fit(X_train, y_train)
    return model, X_test, y_test


def evaluate_classifier(model, X_test, y_test) -> dict:
    """Return {"precision":..., "recall":..., "f1":...} (macro avg)."""
    y_pred = model.predict(X_test)
    return {
        "precision": float(precision_score(y_test, y_pred, average="macro", zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, average="macro", zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
    }