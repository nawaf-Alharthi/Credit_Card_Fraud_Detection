# Credit Card Fraud Detection

A machine learning learning project comparing a Decision Tree classifier with a linear Support Vector Machine (SVM) on an imbalanced transaction dataset.

## Dataset

The project uses the [Credit Card Fraud Detection dataset on Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud). Download `creditcard.csv` and place it beside `main.py`. The dataset is not bundled in this repository.

## Approach

1. Load the dataset with pandas and separate the features from the `Class` target.
2. Split the data into training (70%) and test (30%) sets.
3. Train a Decision Tree and a linear SVM.
4. Report the confusion matrix, precision, recall, and F1-score for each model.

## Getting started

```bash
git clone https://github.com/nawaf-Alharthi/Credit_Card_Fraud_Detection.git
cd Credit_Card_Fraud_Detection
python -m pip install -r requirements.txt
python main.py
```

## Limitations

Fraud is rare in this dataset; accuracy alone is not an adequate measure of performance. The current project uses a single train/test split and has not established production readiness. The linear SVM may take considerable time on the full dataset. Additional evaluation, class-imbalance handling, and reproducibility checks are future improvements.

This is a portfolio learning project, not a production fraud-detection system.
