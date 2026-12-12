"""Generate a synthetic EHR training set labelled with the YOLO model's classes.

The fusion in multimodal_model.py matches EHR probabilities to YOLO confidences by
class name, so the EHR model must predict exactly the classes in data.yaml.
The vitals ranges below are illustrative demo patterns, not clinical reference data.

Usage:
  python generate_yolo_aligned_ehr.py            # writes healthyscan_ehr_yolo_dataset.csv
  python train_ehr_model.py                      # retrains ehr_risk_prediction_model.pkl
"""
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent
OUTPUT_PATH = ROOT / "healthyscan_ehr_yolo_dataset.csv"
PATIENTS_PER_CLASS = 60
SEED = 42

# (low, high) ranges per feature; high is exclusive for integer features
_HEALTHY = {
    "age": (20, 60), "bmi": (18.5, 25), "sys": (100, 125), "dia": (60, 82),
    "hr": (60, 85), "temp": (36.4, 37.1), "glucose": (70, 105), "chol": (150, 200),
}

PROFILES = {
    # enlarged heart: older, hypertensive, tachycardic, metabolic risk
    "cardiomegaly": {
        "age": (55, 86), "bmi": (26, 36), "sys": (140, 186), "dia": (85, 111),
        "hr": (85, 116), "temp": (36.4, 37.1), "glucose": (100, 181), "chol": (200, 291),
    },
    # pulmonary artery enlargement: pulmonary-hypertension pattern, marked tachycardia
    "eRPDA": {
        "age": (40, 76), "bmi": (22, 32), "sys": (120, 151), "dia": (75, 96),
        "hr": (95, 126), "temp": (36.4, 37.1), "glucose": (85, 131), "chol": (170, 241),
    },
    # right pulmonary artery dilatation: milder version of the same pattern
    "RPDA": {
        "age": (30, 71), "bmi": (20, 30), "sys": (115, 141), "dia": (70, 91),
        "hr": (85, 111), "temp": (36.4, 37.1), "glucose": (80, 121), "chol": (160, 221),
    },
    # hilar enlargement: infective / inflammatory pattern (fever, low BMI)
    "hilar enlargement": {
        "age": (20, 61), "bmi": (17, 24), "sys": (100, 131), "dia": (60, 86),
        "hr": (85, 111), "temp": (37.5, 39.1), "glucose": (80, 121), "chol": (150, 211),
    },
    # the two "normal" findings share healthy vitals: EHR alone cannot tell them apart
    "normal hilar": _HEALTHY,
    "normal size heart": _HEALTHY,
}


def _record(rng, patient_no, label, p):
    height_cm = rng.uniform(150, 190)
    bmi = rng.uniform(*p["bmi"])
    return {
        "patient_id": f"Synthetic_{patient_no:04d}",
        "age": int(rng.integers(*p["age"])),
        "gender": rng.choice(["M", "F"]),
        "height_cm": round(height_cm, 1),
        "weight_kg": round(bmi * (height_cm / 100) ** 2, 1),
        "blood_pressure_systolic": int(rng.integers(*p["sys"])),
        "blood_pressure_diastolic": int(rng.integers(*p["dia"])),
        "heart_rate": int(rng.integers(*p["hr"])),
        "temperature_c": round(rng.uniform(*p["temp"]), 2),
        "glucose_mg_dl": int(rng.integers(*p["glucose"])),
        "cholesterol_mg_dl": int(rng.integers(*p["chol"])),
        "diagnosis": label,
    }


def generate(patients_per_class=PATIENTS_PER_CLASS, seed=SEED):
    yolo_names = yaml.safe_load((ROOT / "data.yaml").read_text(encoding="utf-8"))["names"]
    mismatch = set(yolo_names) ^ set(PROFILES)
    if mismatch:
        raise ValueError(f"PROFILES must match data.yaml classes; mismatch: {sorted(mismatch)}")
    rng = np.random.default_rng(seed)
    rows, n = [], 1
    for label in yolo_names:
        for _ in range(patients_per_class):
            rows.append(_record(rng, n, label, PROFILES[label]))
            n += 1
    return pd.DataFrame(rows).sample(frac=1, random_state=seed).reset_index(drop=True)


if __name__ == "__main__":
    df = generate()
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Wrote {len(df)} rows to {OUTPUT_PATH.name}")
    print(df["diagnosis"].value_counts().to_string())
