# 🚢 Titanic Survival Prediction — End-to-End ML Classification Pipeline

This project builds a complete machine learning classification pipeline to predict whether a passenger survived the Titanic disaster using Scikit-learn best practices.

It demonstrates real-world ML workflow including preprocessing, pipelines, model comparison, evaluation metrics, and feature importance analysis.

---

## 🎯 Objective

Predict passenger survival (`Survived`) based on features such as age, gender, ticket class, fare, and more.

---

## 🧠 Machine Learning Concepts Demonstrated

This project is designed to showcase practical understanding of:

- Handling missing values
- Numerical & categorical feature preprocessing
- One-Hot Encoding
- Feature scaling
- `Pipeline` and `ColumnTransformer`
- Training multiple classification models
- Model evaluation & comparison
- Confusion matrix & classification report
- Feature importance extraction

---

## 🏗️ Models Implemented

| Model | Purpose |
|------|---------|
| Logistic Regression | Baseline linear classifier |
| Decision Tree Classifier | Rule-based non-linear model |
| Random Forest Classifier | Ensemble model with feature importance |

---

## ⚙️ Data Preprocessing

- Dropped irrelevant column: `Cabin`
- Numerical features:
  - Missing values → Mean imputation
  - Standard scaling
- Categorical features:
  - Missing values → Most frequent imputation
  - One-Hot Encoding
- Combined using `ColumnTransformer` inside a pipeline

---

## 📊 Evaluation Metrics

Each model is evaluated using:

- Accuracy Score
- F1 Score
- Confusion Matrix
- Classification Report

---

## 🔍 Feature Importance

Random Forest is used to identify which features most influence survival prediction.

## 🗂️ Project Structure

├── Titanic_train.csv
├── main.py
└── README.md


---

## ▶️ How to Run

Install dependencies:

```bash
pip install pandas scikit-learn


📌 Key Learning Outcome

This project demonstrates how to build a production-style ML pipeline using Scikit-learn and how to properly evaluate and compare classification models.


👤 Author

Hamas Ahmed
Aspiring AI Engineer | Machine Learning Enthusiast
