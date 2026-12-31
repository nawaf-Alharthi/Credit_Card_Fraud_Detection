# Credit Card Fraud Detection

A machine learning portfolio project comparing two supervised classifiers for identifying potentially fraudulent credit card transactions in an imbalanced dataset.

## Project overview

| Aspect | Details |
| --- | --- |
| Domain | Financial data analytics |
| Problem | Binary classification on imbalanced data |
| Models | Decision Tree and linear Support Vector Machine (SVM) |
| Evaluation | Confusion matrix, precision, recall, F1-score |
| Tools | Python, pandas, scikit-learn |

## Workflow

1. Load the transaction dataset and separate the features from the `Class` target.
2. Use a stratified 70/30 split with a fixed seed to preserve class proportions.
3. Train a seeded Decision Tree and a linear SVM with feature scaling fitted on training data only.
4. Evaluate both models on the held-out test set.

## Model pipeline

```mermaid
flowchart TD
    A[Transaction data] --> B[Features and class label]
    B --> C[Stratified train-test split]
    C --> D[Train Decision Tree]
    C --> E[Fit scaler and train linear SVM]
    D --> F[Evaluate on held-out test set]
    E --> F
    C --> G[Hold out test data]
    G --> F
    F --> H[Confusion matrix, precision, recall, F1-score]
```

## Run locally

Download `creditcard.csv` from the [Credit Card Fraud Detection dataset on Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place it beside `main.py`. The dataset is not included in this repository.

```bash
git clone https://github.com/nawaf-Alharthi/Credit_Card_Fraud_Detection.git
cd Credit_Card_Fraud_Detection
python -m pip install -r requirements.txt
python main.py
```

## Evaluation

The script prints a confusion matrix and classification report for each model. Precision, recall and F1-score for the fraud class are more informative than overall accuracy alone because fraud is rare.

Benchmark scores are not included because a reproducible evaluation run has not been recorded here.

## Tests

Run `python -m unittest -v` to verify the evaluation workflow on synthetic data. This does not establish real-world model performance.

## Limitations and next steps

- Add cross-validation and compare methods to address class imbalance.
- Compare fraud-class performance and runtime; a linear SVM may be slow on the full dataset.

This is a portfolio learning project, not a production fraud detection system.
