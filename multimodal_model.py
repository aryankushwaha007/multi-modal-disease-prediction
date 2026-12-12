import pandas as pd
from ultralytics import YOLO
import joblib
import pickle


# Load YOLO model
def load_yolo_model(model_path):
    return YOLO(model_path)


# Load EHR model with improved error messaging for dtype/version issues
def load_ehr_model(model_path):
    """
    Load an EHR model from `model_path` using joblib. If loading fails due to
    a numpy dtype mismatch (commonly caused by differing scikit-learn / numpy
    versions between save and load), raise a clear RuntimeError with
    actionable guidance.
    """
    try:
        return joblib.load(model_path)
    except Exception as e:
        msg = str(e)
        if 'node array from the pickle has an incompatible dtype' in msg or 'incompatible dtype' in msg:
            raise RuntimeError(
                "EHR model pickle dtype mismatch detected. This usually occurs when the model\n"
                "was saved with a different scikit-learn / numpy version than the one currently installed.\n\n"
                "Recommended actions:\n"
                " 1) Recreate and re-save the model in this environment (preferred).\n"
                " 2) If you have access to the original environment, load the pickle there and re-save using the\n"
                "    current scikit-learn (or provide the re-saved file).\n"
                " 3) As a fallback, run the `convert_ehr_pickle.py` helper on a machine that can load the old pickle\n"
                "    (install the older scikit-learn) to re-save it for this environment.\n\n"
                f"Original load error: {e}"
            )
        # re-raise other errors unchanged
        raise

# Single YOLO confidence threshold shared by the on-screen detections and the fusion
YOLO_CONF = 0.3


# YOLO prediction
def predict_image(yolo_model, image_path):
    results = yolo_model(image_path, conf=YOLO_CONF)
    disease_scores = {}
    detected_diseases = []
    for result in results:
        if result.boxes is not None and len(result.boxes) > 0:
            for cls, conf in zip(result.boxes.cls, result.boxes.conf):
                cls_name = yolo_model.names[int(cls)]
                # keep the strongest box per class, not the last one seen
                disease_scores[cls_name] = max(float(conf), disease_scores.get(cls_name, 0.0))
                detected_diseases.append(cls_name)
    annotated_img = results[0].plot() if len(results) > 0 else None
    return disease_scores, detected_diseases, annotated_img

# EHR prediction
def predict_ehr(ehr_model, ehr_features):
    expected_features = list(getattr(ehr_model, "feature_names_in_", []))
    if expected_features and len(ehr_features) == len(expected_features):
        ehr_df = pd.DataFrame([ehr_features], columns=expected_features)
        return ehr_model.predict_proba(ehr_df)[0]
    return ehr_model.predict_proba([ehr_features])[0]

# Fusion
def fuse_predictions(yolo_conf, ehr_conf, alpha=0.6):
    return alpha * yolo_conf + (1 - alpha) * ehr_conf

# Multimodal prediction
def multimodal_predict(yolo_model, ehr_model, image_path, ehr_features, alpha=0.6):
    # Fusion matches classes by name; a mismatch would silently score the X-ray as 0
    ehr_classes, yolo_classes = set(ehr_model.classes_), set(yolo_model.names.values())
    if ehr_classes != yolo_classes:
        raise ValueError(
            "EHR model classes do not match YOLO classes; retrain with generate_yolo_aligned_ehr.py. "
            f"Only in EHR: {sorted(ehr_classes - yolo_classes)}; only in YOLO: {sorted(yolo_classes - ehr_classes)}"
        )
    yolo_preds, detected_yolo, annotated_img = predict_image(yolo_model, image_path)
    ehr_preds = predict_ehr(ehr_model, ehr_features)
    fusion_results = {}
    for i, disease in enumerate(ehr_model.classes_):
        y_conf = yolo_preds.get(disease, 0.0)
        e_conf = ehr_preds[i]
        fusion_results[disease] = round(fuse_predictions(y_conf, e_conf, alpha), 3)
    top_disease = max(fusion_results, key=fusion_results.get)
    return fusion_results, top_disease, detected_yolo, annotated_img

# Handle CSV automatically
def process_ehr_csv(ehr_model, uploaded_csv):
    ehr_df = pd.read_csv(uploaded_csv)
    expected_features = list(ehr_model.feature_names_in_)
    # Never invent vitals: zero-filled rows score as a confident "normal" finding
    missing = [f for f in expected_features if f not in ehr_df.columns]
    if missing:
        raise ValueError(f"EHR CSV is missing required columns: {', '.join(missing)}")
    if ehr_df.empty:
        raise ValueError("EHR CSV has no patient rows")
    row = pd.to_numeric(ehr_df[expected_features].iloc[0], errors="coerce")
    empty = [f for f in expected_features if pd.isna(row[f])]
    if empty:
        raise ValueError(f"EHR CSV has empty or non-numeric values for: {', '.join(empty)}")
    return row.tolist()
