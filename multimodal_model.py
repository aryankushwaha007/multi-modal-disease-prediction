import pandas as pd
from ultralytics import YOLO
import joblib

# Load YOLO model
def load_yolo_model(model_path):
    return YOLO(model_path)

# Load EHR model
def load_ehr_model(model_path):
    return joblib.load(model_path)

# YOLO prediction
def predict_image(yolo_model, image_path):
    results = yolo_model(image_path, conf=0.25)
    disease_scores = {}
    detected_diseases = []
    for result in results:
        if result.boxes is not None and len(result.boxes) > 0:
            for cls, conf in zip(result.boxes.cls, result.boxes.conf):
                cls_name = yolo_model.names[int(cls)]
                disease_scores[cls_name] = float(conf)
                detected_diseases.append(cls_name)
    annotated_img = results[0].plot() if len(results) > 0 else None
    return disease_scores, detected_diseases, annotated_img

# EHR prediction
def predict_ehr(ehr_model, ehr_features):
    return ehr_model.predict_proba([ehr_features])[0]

# Fusion
def fuse_predictions(yolo_conf, ehr_conf, alpha=0.6):
    return alpha * yolo_conf + (1 - alpha) * ehr_conf

# Multimodal prediction
def multimodal_predict(yolo_model, ehr_model, image_path, ehr_features, alpha=0.6):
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
    for f in expected_features:
        if f not in ehr_df.columns:
            ehr_df[f] = 0
    ehr_df = ehr_df[expected_features]
    return ehr_df.iloc[0].tolist()
