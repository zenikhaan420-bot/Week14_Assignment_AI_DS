# Week 14: Ethics & Explainability - Credit Card Fraud Detection

# Step 1: Install SHAP
!pip install shap

# Step 2: Import required libraries
import shap
import matplotlib.pyplot as plt
import joblib
import pandas as pd

# Step 3: Load trained model and dataset
model = joblib.load("fraud_model.pkl")  # Load saved model

df = pd.read_csv("Cleaned_CreditCardDataset.csv")  # Replace with your cleaned dataset
X = df.drop("Class", axis=1)  # Features
y = df["Class"]  # Target

# Step 4: Explain predictions using SHAP
explainer = shap.Explainer(model, X)
shap_values = explainer(X)

# Visualize SHAP for first transaction
shap.plots.waterfall(shap_values[0])

# Step 5: Global feature importance
shap.summary_plot(shap_values, X)

# Step 6: Reflection
print("Explainability added: stakeholders can see why the model predicts fraud or non-fraud.")