import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import joblib
from pathlib import Path


# Labels must match the YOLO classes in data.yaml (see generate_yolo_aligned_ehr.py)
ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "healthyscan_ehr_yolo_dataset.csv"
MODEL_PATH = ROOT / "ehr_risk_prediction_model.pkl"


def main():
    df = pd.read_csv(DATA_PATH)

    feature_cols = [
        "age",
        "height_cm",
        "weight_kg",
        "blood_pressure_systolic",
        "blood_pressure_diastolic",
        "heart_rate",
        "temperature_c",
        "glucose_mg_dl",
        "cholesterol_mg_dl",
    ]

    X = df[feature_cols]
    y = df["diagnosis"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    clf = RandomForestClassifier(n_estimators=200, random_state=42)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print("Test accuracy:", acc)
    print(classification_report(y_test, y_pred))

    # Save model; sklearn will store feature_names_in_ for compatibility
    joblib.dump(clf, MODEL_PATH)
    print(f"Saved EHR model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
