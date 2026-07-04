# Credit Risk Classification: SGDClassifier and Decision Tree

Assignment for the Diplomatura en Ciencia de Datos, Aprendizaje Automático y sus Aplicaciones (FaMAF, UNC) — 2026 edition. Builds a supervised machine learning workflow for a **binary classification** problem: predicting whether a home equity loan customer will default.

## Dataset

[HMEQ (Home Equity)](https://raw.githubusercontent.com/DiploDatos/IntroduccionAprendizajeAutomatico/master/data/loan_data.csv) — baseline and loan performance information for 5,960 recent home equity loans.

**Target variable:** `TARGET`
- `0`: loan repaid
- `1`: client defaulted on the loan

The dataset is imbalanced, which matters both for splitting train/test and for choosing evaluation metrics.

**Predictors:** `LOAN`, `MORTDUE`, `VALUE`, `YOJ`, `DEROG`, `DELINQ`, `CLAGE`, `NINQ`, `CLNO`, `DEBTINC`. The most relevant for predicting `TARGET` are considered to be `DEBTINC`, `CLAGE`, `DEROG`, and `DELINQ`.

**Error framing:**
- **False Positive (FP):** the model approves a loan that shouldn't be approved (predicts class 0 for a true class 1) — controlled via `precision`.
- **False Negative (FN):** the model rejects a loan that should be approved (predicts class 1 for a true class 0) — controlled via `recall`.
- Both errors are balanced through `f1-score`.

## Objective

1. Explore the dataset and understand the class imbalance.
2. Split data into train/test sets.
3. Train linear and tree-based classifiers with default hyperparameters.
4. Tune hyperparameters via `GridSearchCV` with cross-validation.
5. Evaluate models using accuracy, precision, recall, F1, and confusion matrices.
6. Compare models and draw conclusions.

## Models trained

| Model | Notes |
|---|---|
| `SGDClassifier` | Linear classifier trained via stochastic gradient descent |
| `DecisionTreeClassifier` | Decision tree, able to capture non-linear relationships |

For each model, default hyperparameters were evaluated first, then tuned via grid search + cross-validation, with validation curves used to double-check the chosen hyperparameters.

## Results

| Model | Best configuration | Accuracy | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|
| SGDClassifier | `loss=log_loss`, `penalty=l1`, `learning_rate=constant`, `alpha=0.1`, `eta0=0.01` | 0.82 | 0.46 | 0.61 | 0.53 |
| **DecisionTreeClassifier** | `min_samples_leaf=2`, `max_depth=10`, `criterion=gini` | **0.88** | **0.62** | **0.73** | **0.67** |

**Recommended model:** `DecisionTreeClassifier`, which achieves the best balance between precision and recall (maximizing F1-score) and clearly outperforms the linear model. The default SGDClassifier just memorizes the majority class, and the tuned SGDClassifier still leaves a high false-positive rate (~38.7%), suggesting the relationship in the data isn't linear. The default decision tree overfits the training set, but tuning it substantially closes that gap while keeping strong test performance.

## Tools

Python · pandas · NumPy · scikit-learn (`SGDClassifier`, `DecisionTreeClassifier`, `GridSearchCV`, `make_pipeline`, `validation_curve`) · matplotlib

## Notebook structure

1. Dataset description and class imbalance analysis
2. Train/test split
3. Linear classification — SGDClassifier: default hyperparameters, hyperparameter search, validation curves
4. Decision Tree Classifier: default hyperparameters, hyperparameter search, validation curves
5. Final conclusion and model comparison table

## How to run it

```bash
jupyter notebook DecisionTree.ipynb
```

The dataset is loaded directly from the diplomatura's GitHub repo, so there's nothing extra to download.
