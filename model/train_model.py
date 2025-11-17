import os
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# ---------- Paths ----------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_AQ = os.path.join(BASE_DIR, "data", "air_quality.csv")
DATA_SYM = os.path.join(BASE_DIR, "data", "symptoms.csv")
MODEL_PATH = os.path.join(BASE_DIR, "model", "aq_health_model.pkl")


def load_and_prepare():
    """
    Load air_quality.csv + symptoms.csv and prepare features/labels
    Works with:
      - tab-separated or comma-separated CSV
      - symptoms.csv with/without 'city' column
    """

    # auto-detect delimiter (comma/tab) for safety
    aq = pd.read_csv(DATA_AQ, sep=None, engine="python")
    sym = pd.read_csv(DATA_SYM, sep=None, engine="python")

    # Drop possible index columns
    if aq.columns[0].lower().startswith("unnamed"):
        aq = aq.drop(columns=[aq.columns[0]])
    if sym.columns[0].lower().startswith("unnamed"):
        sym = sym.drop(columns=[sym.columns[0]])

    # Ensure 'date' column exists
    if "date" not in aq.columns:
        aq = aq.rename(columns={aq.columns[0]: "date"})
    if "date" not in sym.columns:
        sym = sym.rename(columns={sym.columns[0]: "date"})

    # Parse dates (supports dd-mm-yyyy)
    aq["date"] = pd.to_datetime(aq["date"], dayfirst=True, errors="coerce")
    sym["date"] = pd.to_datetime(sym["date"], dayfirst=True, errors="coerce")

    # Remove rows with invalid dates
    aq = aq.dropna(subset=["date"])
    sym = sym.dropna(subset=["date"])

    # Normalize column names
    aq.rename(columns={"City": "city", "State": "state"}, inplace=True)
    sym.rename(columns={"City": "city"}, inplace=True)

    # Decide merge keys
    merge_on = ["date"]
    if "city" in sym.columns:
        merge_on = ["date", "city"]

    # Merge AQI + symptoms
    df = pd.merge(
        aq,
        sym,
        on=merge_on,
        how="left"
    ).sort_values("date")

    # Build symptom_score as target
    symptom_cols = ["cough", "chest_pain", "breathing_issue", "headache"]
    for c in symptom_cols:
        if c not in df.columns:
            df[c] = np.nan
    df["symptom_score"] = df[symptom_cols].mean(axis=1, skipna=True)

    # Drop rows with no symptom info
    df = df.dropna(subset=["symptom_score"])

    # Features for model
    feature_cols = ["AQI", "PM2.5", "PM10", "NO2"]
    X = df[feature_cols]
    y = df["symptom_score"]

    return X, y, df


def train_and_save():
    X, y, df = load_and_prepare()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    # Evaluation
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    # Save model
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    print(f"Model saved to {MODEL_PATH}")
    print("Training samples:", len(X_train), " | Test samples:", len(X_test))
    print(f"Test MSE: {mse:.4f}  |  R²: {r2:.4f}")


if __name__ == "__main__":
    train_and_save()
