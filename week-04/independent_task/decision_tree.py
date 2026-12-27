"""Week 04: Decision-tree evaluation on the built-in Wine dataset."""
from pathlib import Path
import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, GridSearchCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix, classification_report, f1_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "decision_tree_results.txt"

def main():
    wine = load_wine()
    X, y = wine.data, wine.target
    # Stratified 60/20/20 split: development, validation, held-out test.
    X_dev, X_temp, y_dev, y_temp = train_test_split(
        X, y, test_size=0.40, stratify=y, random_state=42
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42
    )

    lines = []
    lines.append("WEEK 04 – DECISION TREE EVALUATION")
    lines.append(f"Dataset: Wine | samples={len(y)} | features={X.shape[1]} | classes={len(wine.target_names)}")
    lines.append(f"Split sizes: development={len(y_dev)}, validation={len(y_val)}, test={len(y_test)}")
    lines.append("Split: stratified 60% / 20% / 20%; random_state=42")
    lines.append("Metric for selection: macro F1")
    lines.append("")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    lines.append("1) Fixed depths (cross-validation on development data)")
    for depth in [1, 3, 5]:
        model = DecisionTreeClassifier(max_depth=depth, random_state=42)
        scores = cross_validate(
            model, X_dev, y_dev, cv=cv,
            scoring="f1_macro", return_train_score=True
        )
        lines.append(
            f"depth={depth}: mean_train_macro_f1={scores['train_score'].mean():.4f}, "
            f"mean_validation_macro_f1={scores['test_score'].mean():.4f}"
        )

    lines.append("")
    lines.append("2) Shallow vs unrestricted tree")
    for label, depth in [("shallow(depth=1)", 1), ("unrestricted", None)]:
        model = DecisionTreeClassifier(max_depth=depth, random_state=42)
        model.fit(X_dev, y_dev)
        lines.append(
            f"{label}: development_accuracy={model.score(X_dev, y_dev):.4f}, "
            f"validation_accuracy={model.score(X_val, y_val):.4f}"
        )

    lines.append("")
    lines.append("3) Grid search using development folds only")
    grid = GridSearchCV(
        DecisionTreeClassifier(random_state=42),
        param_grid={
            "max_depth": [1, 2, 3, 4, 5, None],
            "min_samples_leaf": [1, 2, 4]
        },
        scoring="f1_macro",
        cv=cv,
        refit=True
    )
    grid.fit(X_dev, y_dev)
    lines.append(f"Best parameters: {grid.best_params_}")
    lines.append(f"Best mean CV macro F1: {grid.best_score_:.4f}")

    # Refit selected model on development data; validation was not used for final test tuning.
    selected = DecisionTreeClassifier(random_state=42, **grid.best_params_)
    selected.fit(X_dev, y_dev)
    pred = selected.predict(X_test)
    cm = confusion_matrix(y_test, pred, labels=[0, 1, 2])
    macro = f1_score(y_test, pred, average="macro")
    lines.append("")
    lines.append("4) Held-out test evaluation (used once after selection)")
    lines.append(f"Selected tree: {grid.best_params_}")
    lines.append(f"Test macro F1: {macro:.4f}")
    lines.append("Confusion matrix (rows=true class, columns=predicted class)")
    lines.append("Labels: " + ", ".join(f"{i}={name}" for i, name in enumerate(wine.target_names)))
    lines.append(np.array2string(cm))
    lines.append("Per-class scores:")
    lines.append(classification_report(
        y_test, pred, labels=[0, 1, 2], target_names=wine.target_names,
        zero_division=0, digits=4
    ))

    errors = np.where(pred != y_test)[0]
    lines.append("One class error:")
    if len(errors):
        i = int(errors[0])
        lines.append(
            f"Test row {i}: true class={wine.target_names[y_test[i]]}, "
            f"predicted class={wine.target_names[pred[i]]}. "
            "This is a misclassification; the tree assigned the sample to a different wine class."
        )
    else:
        lines.append("No test misclassification occurred in this split; inspect the confusion matrix for any off-diagonal counts.")

    lines.append("")
    lines.append("Why test data is not for tuning: repeatedly choosing settings based on test results leaks test information and biases the final estimate.")
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

if __name__ == "__main__":
    main()
