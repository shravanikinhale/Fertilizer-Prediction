"""
Training script for the Fertilizer Recommendation System.

This script:
 - Loads the fertilizer dataset
 - Preprocesses the data (encodes categorical columns)
 - Splits the data into training and testing sets
 - Trains a Decision Tree classifier (and compares with Random Forest)
 - Prints accuracy scores
 - Saves the trained Decision Tree model and encoders to the model/ folder

Run this file once before using the Streamlit app:
    python model/train_model.py
"""

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier

from utils.helper_functions import (
    calculate_model_accuracy,
    get_encoder_path,
    get_model_path,
    load_data,
    train_test_split_data,
)


def train_models():
    """Train Decision Tree (main model) and Random Forest (optional comparison)."""
    # 1. Load the dataset
    df = load_data()
    print("Dataset loaded. Number of rows:", len(df))

    # 2. Split into train and test sets (with encoding of categorical features)
    X_train, X_test, y_train, y_test, encoders = train_test_split_data(df)

    # 3. Train Decision Tree Classifier (main model)
    dt_model = DecisionTreeClassifier(random_state=42)
    dt_model.fit(X_train, y_train)
    y_pred_dt = dt_model.predict(X_test)
    dt_accuracy = accuracy_score(y_test, y_pred_dt)

    # 4. Optionally train a Random Forest for comparison
    rf_model = RandomForestClassifier(
        n_estimators=100, random_state=42
    )
    rf_model.fit(X_train, y_train)
    y_pred_rf = rf_model.predict(X_test)
    rf_accuracy = accuracy_score(y_test, y_pred_rf)

    # 5. Print accuracy scores
    print(f"Decision Tree Accuracy: {dt_accuracy:.2f}")
    print(f"Random Forest Accuracy: {rf_accuracy:.2f}")

    # 6. Save the main model (Decision Tree) and encoders
    model_path = get_model_path()
    encoder_path = get_encoder_path()

    joblib.dump(dt_model, model_path)
    joblib.dump(encoders, encoder_path)

    print(f"Saved Decision Tree model to: {model_path}")
    print(f"Saved encoders to: {encoder_path}")

    # Optional: verify accuracy using the helper (used later by the app)
    verified_acc = calculate_model_accuracy(dt_model, encoders)
    print(f"Verified Decision Tree accuracy (helper): {verified_acc:.2f}")


if __name__ == "__main__":
    train_models()

