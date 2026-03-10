"""
Utility functions for the Fertilizer Recommendation System.

This file keeps the code modular and easy to explain in a viva.
It contains helper functions for:
 - Loading the dataset
 - Encoding categorical features
 - Loading the trained model and encoders
 - Preparing data for prediction
 - Computing model accuracy
 - Providing fertilizer tips and soil improvement suggestions
"""

import os
from typing import Dict, Tuple

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# -----------------------------
# Global configuration
# -----------------------------

# All feature columns used for prediction
FEATURE_COLUMNS = [
    "Temperature",
    "Humidity",
    "Moisture",
    "Soil_Type",
    "Crop_Type",
    "Nitrogen",
    "Phosphorous",
    "Potassium",
]

# Target / label column
TARGET_COLUMN = "Fertilizer_Name"

# Categorical columns that need encoding
CATEGORICAL_COLUMNS = ["Soil_Type", "Crop_Type"]


def get_project_root() -> str:
    """
    Return the absolute path of the project root directory.

    This file is inside utils/, so we go one level up.
    """
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def get_data_path() -> str:
    """
    Build the full path to the fertilizer_data.csv file.
    """
    return os.path.join(get_project_root(), "data", "fertilizer_data.csv")


def get_model_path() -> str:
    """
    Build the full path to the saved decision tree model.
    """
    return os.path.join(get_project_root(), "model", "fertilizer_model.pkl")


def get_encoder_path() -> str:
    """
    Build the full path to the saved encoders.
    """
    return os.path.join(get_project_root(), "model", "encoder.pkl")


def load_data(path: str | None = None) -> pd.DataFrame:
    """
    Load the fertilizer dataset into a pandas DataFrame.

    Parameters
    ----------
    path : str or None
        Optional custom path to the CSV file. If not provided, the
        default path inside the data/ folder is used.
    """
    if path is None:
        path = get_data_path()

    return pd.read_csv(path)


def encode_features(
    X: pd.DataFrame, encoders: Dict[str, LabelEncoder] | None = None
) -> Tuple[pd.DataFrame, Dict[str, LabelEncoder]]:
    """
    Encode categorical feature columns using LabelEncoder.

    Parameters
    ----------
    X : pd.DataFrame
        Input features containing both numerical and categorical columns.
    encoders : dict or None
        - If None: new encoders are created and fitted.
        - If dict: existing encoders are used to transform the data.

    Returns
    -------
    X_encoded : pd.DataFrame
        DataFrame with categorical columns encoded as numbers.
    encoders : dict
        Dictionary mapping column name -> fitted LabelEncoder.
    """
    X_encoded = X.copy()

    if encoders is None:
        encoders = {}
        # Fit a separate encoder for each categorical column
        for col in CATEGORICAL_COLUMNS:
            le = LabelEncoder()
            X_encoded[col] = le.fit_transform(X_encoded[col])
            encoders[col] = le
    else:
        # Use the provided encoders (useful during prediction)
        for col in CATEGORICAL_COLUMNS:
            le = encoders[col]
            X_encoded[col] = le.transform(X_encoded[col])

    return X_encoded, encoders


def train_test_split_data(
    df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42
):
    """
    Split the dataset into train and test sets after encoding.

    This helper is mainly used during model training.
    """
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    # Encode categorical features
    X_encoded, encoders = encode_features(X)

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_encoded,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    return X_train, X_test, y_train, y_test, encoders


def load_model_and_encoders():
    """
    Load the trained model and the encoders from disk.

    Returns
    -------
    model :
        Trained scikit-learn classifier.
    encoders : dict
        Dictionary of LabelEncoders used for categorical columns.
    """
    model_path = get_model_path()
    encoder_path = get_encoder_path()

    model = joblib.load(model_path)
    encoders = joblib.load(encoder_path)

    return model, encoders


def prepare_features_for_prediction(
    temperature: float,
    humidity: float,
    moisture: float,
    soil_type: str,
    crop_type: str,
    nitrogen: float,
    phosphorous: float,
    potassium: float,
    encoders: Dict[str, LabelEncoder],
) -> pd.DataFrame:
    """
    Create a single-row DataFrame from user input and encode it.

    This is used by the Streamlit app before calling model.predict().
    """
    # Build a DataFrame with the same columns as the training data
    data = pd.DataFrame(
        [
            {
                "Temperature": temperature,
                "Humidity": humidity,
                "Moisture": moisture,
                "Soil_Type": soil_type,
                "Crop_Type": crop_type,
                "Nitrogen": nitrogen,
                "Phosphorous": phosphorous,
                "Potassium": potassium,
            }
        ]
    )

    # Encode categorical columns using the saved encoders
    data_encoded, _ = encode_features(data, encoders=encoders)
    return data_encoded


def calculate_model_accuracy(
    model,
    encoders: Dict[str, LabelEncoder],
    test_size: float = 0.2,
    random_state: int = 42,
) -> float:
    """
    Compute model accuracy on the test set.

    The dataset is split using the same logic as training. This function
    is mainly used by the Streamlit app to display the current accuracy.
    """
    df = load_data()
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    # Encode using the existing encoders from training
    X_encoded, _ = encode_features(X, encoders=encoders)

    _, X_test, _, y_test = train_test_split(
        X_encoded,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    return acc


def get_fertilizer_tips(fertilizer_name: str) -> str:
    """
    Return simple usage tips for a given fertilizer.

    This makes the project feel more practical and user-friendly.
    """
    tips = {
        "Urea": (
            "Apply Urea during active vegetative growth. Avoid applying on very hot "
            "days and always irrigate after application to reduce nitrogen losses."
        ),
        "DAP": (
            "DAP is rich in phosphorus and nitrogen. Use it as a basal dose during "
            "sowing to support strong root development."
        ),
        "MOP": (
            "Muriate of Potash (MOP) is a good source of potassium. Apply it for "
            "improving crop resistance to stress and lodging."
        ),
        "NPK 10-26-26": (
            "High in phosphorus and potassium. Suitable as a basal fertilizer, "
            "especially for crops with high P and K demand."
        ),
        "NPK 20-20": (
            "Balanced NPK fertilizer. Use for general-purpose nutrition and "
            "maintenance of soil fertility."
        ),
        "Compost": (
            "Improves soil structure and microbial activity. Apply regularly to "
            "enhance long-term soil health and organic matter."
        ),
    }

    return tips.get(
        fertilizer_name,
        "Use the recommended dose based on soil testing reports and follow local agricultural guidelines.",
    )


def get_soil_improvement_suggestion(soil_type: str) -> str:
    """
    Suggest a simple soil improvement tip based on soil type.
    """
    suggestions = {
        "Sandy": (
            "Sandy soils drain quickly. Add organic matter (compost, manure) "
            "to improve water holding capacity and nutrient retention."
        ),
        "Loamy": (
            "Loamy soils are generally ideal. Maintain fertility with regular "
            "organic matter addition and balanced fertilizer use."
        ),
        "Black": (
            "Black soils are rich but can crack when dry. Maintain good moisture "
            "levels and avoid excessive tillage."
        ),
        "Red": (
            "Red soils are often low in nutrients. Apply farmyard manure and "
            "balanced NPK fertilizers based on soil tests."
        ),
        "Clay": (
            "Clay soils hold water for long periods. Improve drainage with "
            "organic matter and avoid working the soil when it is very wet."
        ),
    }

    return suggestions.get(
        soil_type,
        "Improve soil health by adding organic matter regularly and avoiding overuse of chemical fertilizers.",
    )

