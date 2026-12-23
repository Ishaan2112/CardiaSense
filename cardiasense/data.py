"""Loads heart-disease.csv and repairs the known problems in this copy of the data.

The CSV itself is left exactly as downloaded, so every repair is visible here.
"""
from pathlib import Path
import numpy as np
import pandas as pd

CSV = Path(__file__).resolve().parent.parent / "heart-disease.csv"

NUMERIC = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca"]
BINARY = ["sex", "fbs", "exang"]
CATEGORICAL = ["cp", "restecg", "slope", "thal"]
FEATURES = NUMERIC + BINARY + CATEGORICAL

# What the codes in THIS file mean (they differ from the original UCI codes).
CHOICES = {
    "sex": {0: "Female", 1: "Male"},
    "cp": {3: "Typical angina", 1: "Atypical angina", 2: "Pain not from the heart", 0: "No chest pain symptoms"},
    "fbs": {0: "120 mg/dl or lower", 1: "Above 120 mg/dl"},
    "restecg": {1: "Normal", 2: "ST-T wave abnormality", 0: "Thickened left ventricle"},
    "exang": {0: "No", 1: "Yes"},
    "slope": {2: "Rising", 1: "Flat", 0: "Falling"},
    "thal": {2: "Normal", 1: "Fixed defect", 3: "Reversible defect"},
}
LABELS = {
    "age": "Age", "sex": "Sex", "cp": "Chest pain", "trestbps": "Resting blood pressure",
    "chol": "Cholesterol", "fbs": "Fasting blood sugar", "restecg": "Resting ECG",
    "thalach": "Highest heart rate in exercise test", "exang": "Chest pain during exercise",
    "oldpeak": "ST depression during exercise", "slope": "ST slope at peak exercise",
    "ca": "Major vessels seen on fluoroscopy", "thal": "Thallium stress test",
}

def load(path=CSV):
    df = pd.read_csv(path, encoding="utf-8-sig")
    df = df.drop_duplicates().reset_index(drop=True)
    # 1. The labels are reversed in this copy: 1 meant "no disease".
    df["target"] = 1 - df["target"]
    # 2. ca=4 and thal=0 are placeholders for values the hospital never recorded.
    df["ca"] = df["ca"].replace(4, np.nan)
    df["thal"] = df["thal"].replace(0, np.nan)
    return df
