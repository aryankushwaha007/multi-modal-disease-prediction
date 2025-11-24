# HealthyScan: Multi‑Disease Detection (YOLO + EHR + AI Assistant)

A Streamlit-based medical analysis tool that combines:
- Image diagnostics with a YOLOv8 model
- Structured EHR risk predictions from a classical ML model
- Optional AI-generated medical summaries for detected findings or uploaded notes
- One‑click PDF report export

This repository also contains a legacy Flask UI ("New folder/") with disease-specific templates and pickled models, plus several Jupyter notebooks for traditional ML disease prediction (diabetes, heart, kidney, liver, breast cancer).

---

## Overview

- Primary app: `app.py` — Streamlit UI “HealthyScan” that:
  - Accepts an X-ray/medical image for YOLO detection
  - Optionally fuses EHR CSV signal with image detections
  - Optionally analyzes doctor notes (CSV or PDF)
  - Calls an AI assistant to generate medical context in the selected language (English/Hindi/Nepali)
  - Exports a consolidated PDF report
- Core logic in `multimodal_model.py` for model loading, predictions, and fusion.
- Additional UI variant in `ai_analyzer.py` (a simpler Streamlit flow with AI analysis and YOLO detection).
- YOLO dataset config in `data.yaml` (6 classes: RPDA, cardiomegaly, eRPDA, hilar enlargement, normal hilar, normal size heart).
- Pretrained artifacts (not checked into code):
  - `yolo_medical.pt` — YOLOv8 weights
  - `ehr_risk_prediction_model.pkl` — scikit-learn model with `classes_` and `feature_names_in_`

---

## Repository layout

Top-level files:
- `app.py` — main Streamlit app (HealthyScan)
- `ai_analyzer.py` — alternate Streamlit flow
- `multimodal_model.py` — YOLO/EHR loading, prediction, and fusion utilities
- `data.yaml` — YOLO dataset metadata (classes and splits)
- `requirements.txt` — minimal Streamlit/LangChain deps (see notes below)
- `sample_ehr_data.csv` — sample EHR table for testing CSV upload
- `yolo_medical.pt` — YOLO model weights (expected by the app)
- `ehr_risk_prediction_model.pkl` — EHR classifier (joblib)
- `.streamlit/secrets.toml` — for storing secrets at runtime (not shared)

Legacy Flask UI and assets: `New folder/`
- `templates/` — Bootstrap templates for disease pages (diabetes, heart, kidney, liver, malaria, pneumonia, breast cancer)
- `static/` — images (logos)
- `models/` — pickled models for various diseases
- `requirements.txt` — legacy environment (Flask + TF 2.1 + sklearn 0.21)
- `Python Notebooks/` — notebooks for individual disease prediction

Other:
- `note.txt` — example symptoms text and a documentation template

---

## How it works

1. Image analysis (YOLO)
   - `multimodal_model.load_yolo_model(path)` loads a YOLOv8 model from `ultralytics`.
   - `predict_image` runs inference, builds a dict of `{class_name: confidence}` and produces an annotated image via `result.plot()`.

2. EHR prediction
   - `load_ehr_model(path)` loads a scikit-learn classifier.
   - `process_ehr_csv` ensures uploaded CSV has `feature_names_in_`, filling missing columns with 0, returning a single feature vector.

3. Fusion
   - `fuse_predictions` combines YOLO confidence and EHR probability per class with a weight `alpha` (default ~0.6–0.8).

4. AI Assistant
   - Streamlit app uses an LLM to produce structured medical summaries for detected diseases or uploaded notes.
   - Secrets are read via `st.secrets["openai_api_key"]`; avoid embedding the key directly in code.

5. Report
   - App can compile YOLO summary, EHR metrics, and AI text into a downloadable PDF.

---

## Important setup notes

- Paths: The app currently references absolute Windows paths for model files. Change these to relative paths for portability, for example:
  ```python
  # Suggested
  from pathlib import Path
  ROOT = Path(__file__).parent
  yolo_model = load_yolo_model(str(ROOT / "yolo_medical.pt"))
  ehr_model = load_ehr_model(str(ROOT / "ehr_risk_prediction_model.pkl"))
  ```

- Tesseract (for OCR of images): Install the Tesseract binary on Windows and set the path for `pytesseract` if needed:
  - Download: https://github.com/UB-Mannheim/tesseract/wiki
  - Then in code (if not auto-detected):
    ```python
    import pytesseract
    pytesseract.pytesseract.tesseract_cmd = r"C:\\Program Files\\Tesseract-OCR\\tesseract.exe"
    ```

- Secrets: Place your OpenAI key in `.streamlit/secrets.toml`:
  ```toml
  openai_api_key = "sk-your-key"
  ```
  Do not hardcode real keys in the source code.

---

## Environment and dependencies

The root `requirements.txt` is minimal and does not include all runtime dependencies used by `app.py`. You will likely need the following additional packages:
- ultralytics (YOLOv8)
- torch (installed automatically by ultralytics, but you may prefer explicit CUDA/CPU build)
- plotly
- pandas
- joblib
- fpdf
- PyPDF2
- openai (required by LangChain OpenAI integration)

The legacy Flask UI in `New folder/requirements.txt` targets very old versions (TF 2.1, sklearn 0.21). It’s not required for the Streamlit app.

Recommended approach:
1. Create and activate a fresh virtual environment (Windows PowerShell):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. Install core dependencies for the Streamlit app:
   ```powershell
   pip install -r requirements.txt
   pip install ultralytics plotly pandas joblib fpdf PyPDF2 openai
   ```
3. Optional: Install Tesseract OCR (system package) as described above.

If you hit issues with `langchain.chat_models.ChatOpenAI` in modern LangChain, consider:
```powershell
pip install langchain-openai
```
…and replace imports with `from langchain_openai import ChatOpenAI`.

---

## Running the app

- Ensure `yolo_medical.pt` and `ehr_risk_prediction_model.pkl` are present in the project root.
- Make sure your OpenAI key is in `.streamlit/secrets.toml`.
- Launch Streamlit:
  ```powershell
  streamlit run app.py
  ```
- In the UI:
  - Upload a medical image (JPG/PNG)
  - Optionally enable EHR CSV and/or Doctor Notes
  - Adjust the fusion weight
  - Review detections, AI analysis, and download the PDF report

---

## Jupyter notebooks

Found under `New folder/Python Notebooks/`:
- `Cancer_Prediction.ipynb`
- `Diabetes_Prediction.ipynb`
- `Heart_Disease_Prediction.ipynb`
- `Kidney_Disease_Prediction.ipynb`
- `Liver_Disease_Prediction.ipynb`

These appear to demonstrate traditional ML pipelines for individual disease prediction. They are separate from the Streamlit app flow.

---

## Data and models

- YOLO classes (from `data.yaml`): `['RPDA', 'cardiomegaly', 'eRPDA', 'hilar enlargement', 'normal hilar', 'normal size heart']`
- EHR sample schema (`sample_ehr_data.csv`): demographic and vitals columns such as `age`, `gender`, `height_cm`, `weight_kg`, `blood_pressure_*`, `heart_rate`, `temperature_c`, `glucose_mg_dl`, `cholesterol_mg_dl`, etc.
- EHR model: expects features with names matching `ehr_model.feature_names_in_` and exposes `classes_` for fusion.

---

## Known issues and recommendations

- Remove any hardcoded API keys; rely on `st.secrets` only.
- Replace absolute model paths with relative paths.
- Consolidate dependencies into a single, complete requirements file for the Streamlit app.
- `ai_analyzer.py` and `app.py` overlap; consider unifying into one app to avoid divergence.
- The legacy Flask templates reference routes (e.g., `diabetesPage`) but there is no corresponding Flask server file here; treat that folder as archival unless you intend to revive the Flask app.
- Pin `ultralytics` and `torch` to versions compatible with your GPU/CPU.

---

## License and attribution

- Ensure you have the right to use dataset(s) and pretrained weights.
- The `templates` include Bootstrap and reference a developer credit in the footer; keep or update as appropriate.

---

## Changelog (this report)

- 2025‑10‑23: Initial comprehensive report added (this README).
