# Week 04 – Evaluation and Decision Tree

## Project title
Decision Tree Evaluation and Model Selection Using Python

## Overview
This project uses scikit-learn's built-in Wine dataset to evaluate decision-tree classifiers. It compares fixed tree depths, shallow and unrestricted trees, and a small depth/minimum-leaf-size grid. The selected configuration is evaluated once on a held-out test set. A separate numeric example demonstrates regression metrics.

## Folder structure
- `walkthrough/`: walkthrough starter/example. Replace its illustrative sample with the exact Sheet 3 inputs and code before claiming exact reproduction.
- `independent_task/decision_tree.py`: classification experiment.
- `independent_task/regression_metrics.py`: separate regression-metric example.
- `outputs/`: generated text outputs.

## Setup and execution
Python 3.9+ is recommended.

```bash
python -m pip install -r requirements.txt
python independent_task/decision_tree.py
python independent_task/regression_metrics.py
python walkthrough/walkthrough.py
```

Run commands from this `week-04` directory.

## Data provenance and split strategy
Classification uses the built-in Wine dataset from `sklearn.datasets.load_wine` (178 samples, 13 numeric features, 3 classes). No external download is required.

A stratified 60% development / 20% validation / 20% held-out test split is used with a fixed random seed. Five-fold `StratifiedKFold` cross-validation on the development portion is used for candidate comparisons. Tree models do not require feature scaling, so the classifier is used directly without a scaling pipeline.

## Model selection
The script:
1. Compares `max_depth=1, 3, 5` using training-fold and validation-fold scores.
2. Compares shallow and unrestricted trees on development and validation scores.
3. Runs a small grid over tree depth and minimum leaf size using development folds.
4. Selects the best mean cross-validation macro F1 score (ties are resolved by the grid search's deterministic ordering).
5. Refits the selected configuration on the full development set and evaluates it on the held-out test set once.

The final test set is not used for tuning because repeatedly checking it would leak information about the test data into model selection and make the final performance estimate overly optimistic.

## Regression example
A small, explicitly illustrative numeric example calculates MAE, MSE, and R² using actual and predicted numeric values. It is separate from the Wine classification task.

## Walkthrough status
The supplied Sheet 3 walkthrough material was not included with this project request. `walkthrough/walkthrough.py` is therefore a clearly labeled illustrative starter, not a claim of exact reproduction. Replace its example data/code with the exact Sheet 3 material when available.

## Observations and limitations
See the generated files in `outputs/` for the actual results from the run. Results depend on the fixed split, random seed, and scikit-learn version. This is a small educational dataset; results should not be interpreted as evidence of performance on unrelated real-world data.
