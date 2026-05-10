
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, f1_score, confusion_matrix, classification_report)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

# ==============================
# Load Dataset
# ==============================
df = pd.read_csv("Titanic_train.csv")

# Drop column with too many missing values
df.drop(columns="Cabin", inplace=True)

# ==============================
# Separate Features and Target
# ==============================
X = df.drop(columns="Survived")
y = df["Survived"]

# Identify numerical and categorical columns
num_col = X.select_dtypes(include=["int64", "float64"]).columns
cat_col = X.select_dtypes(include=["object", "string"]).columns

# ==============================
# Train-Test Split
# ==============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ==============================
# Preprocessing Pipelines
# ==============================

# Numerical preprocessing:
# - Fill missing values with mean
# - Scale features
num_preprocessing = Pipeline([
    ("impute", SimpleImputer(strategy="mean")),
    ("scaler", StandardScaler())
])

# Categorical preprocessing:
# - Fill missing values with most frequent value
# - One hot encode categorical features
cat_preprocessing = Pipeline([
    ("impute", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(sparse_output=False, handle_unknown="ignore"))
])

# Combine numerical and categorical pipelines
preprocessing = ColumnTransformer([
    ("num", num_preprocessing, num_col),
    ("cat", cat_preprocessing, cat_col)
])

# ==============================
# Model Evaluation Function
# ==============================
def evalute_model(name, model):
    print(f"\n===== {name} =====")
    
    # Train model
    model.fit(X_train, y_train)
    
    # Make predictions
    pred = model.predict(X_test)
    
    # Evaluation metrics
    print(f"Accuracy: {accuracy_score(y_test, pred)}")
    print(f"F1 Score: {f1_score(y_test, pred)}")
    print("Confusion Matrix:\n", confusion_matrix(y_test, pred))
    print("Classification Report:\n", classification_report(y_test, pred))


# ==============================
# Logistic Regression Model
# ==============================
lr_model = Pipeline([
    ("preprocessing", preprocessing),
    ("model", LogisticRegression(max_iter=1000))
])

evalute_model("Logistic Regression", lr_model)


# ==============================
# Decision Tree Model
# ==============================
dt_model = Pipeline([
    ("preprocessing", preprocessing),
    ("model", DecisionTreeClassifier())
])

evalute_model("Decision Tree Classifier", dt_model)


# ==============================
# Random Forest Model
# ==============================
rf_model = Pipeline([
    ("preprocessing", preprocessing),
    ("model", RandomForestClassifier(random_state=42))
])

evalute_model("Random Forest Classifier", rf_model)


# ==============================
# Feature Importance (Random Forest)
# ==============================
rf_model.fit(X_train, y_train)

importance = rf_model.named_steps["model"].feature_importances_
features = rf_model.named_steps["preprocessing"].get_feature_names_out()

feature_importance = pd.DataFrame({
    "feature": features,
    "importance": importance
}).sort_values(by="importance", ascending=False)

print("\nTop 10 Important Features:\n")
print(feature_importance.head(10))