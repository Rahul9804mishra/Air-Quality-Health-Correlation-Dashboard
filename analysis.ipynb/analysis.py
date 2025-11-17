import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# =========================
# 1. Load and merge data
# =========================

aq = pd.read_csv("data/air_quality.csv")
sym = pd.read_csv("data/symptoms.csv")

# Ensure date is parsed as datetime
aq["date"] = pd.to_datetime(aq["date"])
sym["date"] = pd.to_datetime(sym["date"])

df = pd.merge(aq, sym, on="date").sort_values("date")

print("Merged Data:")
print(df.head())

# =========================
# 2. Create symptom severity index
# =========================

symptom_cols = ["cough", "chest_pain", "breathing_issue", "headache"]
df["symptom_score"] = df[symptom_cols].mean(axis=1)

print("\nColumns in final dataset:")
print(df.columns)

# =========================
# 3. Correlation Analysis
# =========================

corr = df.corr(numeric_only=True)["symptom_score"].sort_values(ascending=False)
print("\nCorrelation of features with symptom_score:")
print(corr)

# =========================
# 4. Visualization using pyplot
# =========================

plt.figure(figsize=(10, 4))
plt.plot(df["date"], df["AQI"], marker="o")
plt.xticks(rotation=45)
plt.title("Daily AQI Trend")
plt.xlabel("Date")
plt.ylabel("AQI")
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 4))
plt.plot(df["date"], df["symptom_score"], marker="o")
plt.xticks(rotation=45)
plt.title("Daily Symptom Severity Trend")
plt.xlabel("Date")
plt.ylabel("Symptom Severity (0–5)")
plt.tight_layout()
plt.show()

plt.figure(figsize=(6, 4))
plt.scatter(df["AQI"], df["symptom_score"])
plt.title("AQI vs Symptom Severity")
plt.xlabel("AQI")
plt.ylabel("Symptom Severity (0–5)")
plt.tight_layout()
plt.show()

# =========================
# 5. Regression Model
# =========================

feature_cols = ["AQI", "PM2.5", "PM10", "NO2"]
X = df[feature_cols]
y = df["symptom_score"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Performance:")
print("MSE:", mse)
print("R²:", r2)

# Plot Actual vs Predicted
plt.figure(figsize=(8, 4))
plt.plot(range(len(y_test)), y_test.values, marker="o", label="Actual")
plt.plot(range(len(y_test)), y_pred, marker="x", label="Predicted")
plt.title("Actual vs Predicted Symptom Severity")
plt.xlabel("Sample Index")
plt.ylabel("Symptom Severity (0–5)")
plt.legend()
plt.tight_layout()
plt.show()
