import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import joblib

# load dataset
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

# clean and prepare features
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df = df.dropna(subset=["TotalCharges"])

feature_columns = [
    "customerID", "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
    "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
    "MonthlyCharges", "TotalCharges"
]

X = pd.get_dummies(df[feature_columns].drop(columns=["customerID"]), drop_first=False)
y = df["Churn"].map({"Yes": 1, "No": 0})

# train model
model = RandomForestClassifier(random_state=42)
model.fit(X, y)

# save model
joblib.dump(model, "churn_model.joblib")

print("Model Saved Successfully!")