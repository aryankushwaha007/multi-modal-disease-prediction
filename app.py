import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# os.environ.setdefault("STREAMLIT_SERVER_FILE_WATCHER_TYPE", "none")  # Enabled automatic reload

import streamlit as st
from PIL import Image
import plotly.graph_objects as go
import pytesseract
from dotenv import load_dotenv
try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except ImportError:
    genai = None
    GEMINI_AVAILABLE = False
from multimodal_model import load_yolo_model, load_ehr_model, multimodal_predict, predict_ehr, process_ehr_csv, YOLO_CONF
from ui_charts import build_comparison_rows, comparison_figure, xray_only_figure
import html
import pandas as pd
from pathlib import Path
import PyPDF2
# ---------- IMPORTANT: safe import of fpdf ----------
try:
    from fpdf import FPDF
    FPDF_AVAILABLE = True
except Exception as _fpdf_err:
    FPDF = None
    FPDF_AVAILABLE = False
import io
import random
from datetime import datetime
import re

load_dotenv()

APP_DIR = Path(__file__).resolve().parent

st.set_page_config(page_title="HealthyScan: AI-Powered Diagnosis", layout="wide")

# Theme colours live in .streamlit/config.toml; these tokens cover only the custom header and note
# (values and contrast ratios: docs/ui-direction.md). Selectors use Streamlit 1.40 data-testids.
st.markdown("""
    <style>
    :root {
        --hs-ink: #14232C;
        --hs-ink-muted: #4A5E6A;
        --hs-accent: #1F5F7A;
        --hs-line: #D3DEE4;
        --hs-caution-bg: #FFF6E5;
        --hs-caution-ink: #7A4A00;
        --hs-caution-line: #B26A00;
    }
    [data-testid="stMainBlockContainer"] { padding-top: 2.5rem; padding-bottom: 4rem; max-width: 1400px; }
    .hs-wordmark { font-size: 1.35rem; font-weight: 700; color: var(--hs-accent); letter-spacing: -0.01em; margin: 0; }
    .hs-wordmark-sub { color: var(--hs-ink-muted); font-size: 0.9rem; margin: 0.1rem 0 0; }
    .hs-case { display: flex; flex-wrap: wrap; gap: 0.5rem 2.5rem; margin: 1.25rem 0 0; padding: 0.75rem 0 0;
               border-top: 2px solid var(--hs-accent); }
    .hs-case div { min-width: 8rem; }
    .hs-case dt { color: var(--hs-ink-muted); font-size: 0.85rem; margin: 0; }
    .hs-case dd { color: var(--hs-ink); font-size: 1.05rem; font-weight: 600; margin: 0; overflow-wrap: anywhere; }
    .hs-case dd.hs-empty { color: var(--hs-ink-muted); font-weight: 400; font-style: italic; }
    .hs-note { background: var(--hs-caution-bg); color: var(--hs-caution-ink); border: 1px solid var(--hs-caution-line);
               border-radius: 4px; padding: 0.75rem 1rem; margin: 1.25rem 0 0.5rem; font-size: 0.95rem; line-height: 1.5; }
    .hs-note strong { color: var(--hs-caution-ink); }
    [data-testid="stMetricValue"] { font-size: 1.6rem; }
    /* Streamlit's caption grey (text at 60% opacity) is about 4.3:1 on white; use the 6.8:1 muted ink */
    [data-testid="stCaptionContainer"], [data-testid="stImageCaption"] { color: var(--hs-ink-muted); opacity: 1; }
    @media (prefers-reduced-motion: reduce) {
        *, *::before, *::after { animation-duration: 0.01ms !important; animation-iteration-count: 1 !important;
                                 transition-duration: 0.01ms !important; scroll-behavior: auto !important; }
    }
    </style>
""", unsafe_allow_html=True)

if not FPDF_AVAILABLE:
    st.sidebar.warning(
        "PDF generation library (fpdf2) not available or import failed. "
        "To enable PDF reports: run `pip uninstall fpdf -y` and `pip install fpdf2`, "
        "and ensure you don't have a local file named `fpdf.py` that shadows the package."
    )

# Text wordmark: no external image request
st.sidebar.markdown(
    "<p class='hs-wordmark'>HealthyScan</p><p class='hs-wordmark-sub'>AI medical assistant (educational demo)</p>",
    unsafe_allow_html=True,
)
st.sidebar.divider()

st.sidebar.header("Patient Information")
patient_name = st.sidebar.text_input("Patient Name")
patient_age = st.sidebar.number_input("Age", min_value=0, max_value=120, step=1, value=None, placeholder="Not entered")

case_id = ""
if patient_name:
    # Generate once per patient name; Streamlit reruns the script on every interaction
    if st.session_state.get("case_id_for") != patient_name:
        initials = re.sub(r'[^A-Za-z]', '', patient_name)[:3].upper() or "UNK"
        date_str = datetime.now().strftime("%Y%m%d")
        rand_code = random.randint(100, 999)
        st.session_state["case_id_for"] = patient_name
        st.session_state["case_id"] = f"HS-{initials}-{date_str}-{rand_code}"
    case_id = st.session_state["case_id"]

st.sidebar.text_input("Case ID", value=case_id, disabled=True)
st.sidebar.divider()

st.sidebar.header("Analysis options")
use_ehr = st.sidebar.checkbox("Use EHR CSV (Secondary Data)")
use_clinical_notes = st.sidebar.checkbox("Use Clinical Notes (Secondary Data)")
alpha_weight = st.sidebar.slider(
    "X-ray weight in the combined score",
    0.0, 1.0, 0.8,
    help="1.0 uses only the X-ray detector; 0.0 uses only the EHR model. Applies when an EHR CSV is used.",
)

# ---------------- Header: case strip + always-visible disclaimer ----------------
st.title("Chest X-ray analysis")
st.caption("Upload a chest X-ray to detect findings, optionally add a health record (EHR) and clinical notes, "
           "then download a PDF report.")


def _case_field(label, value):
    value = str(value).strip() if value is not None else ""
    if value:
        return f"<div><dt>{html.escape(label)}</dt><dd>{html.escape(value)}</dd></div>"
    return f"<div><dt>{html.escape(label)}</dt><dd class='hs-empty'>Not entered</dd></div>"


st.markdown(
    "<section aria-label='Current case'><dl class='hs-case'>"
    + _case_field("Patient", patient_name)
    + _case_field("Age", patient_age)
    + _case_field("Case ID", case_id)
    + "</dl></section>",
    unsafe_allow_html=True,
)
st.markdown(
    "<div class='hs-note' role='note'><strong>Educational demo, not a diagnosis.</strong> "
    "Findings come from an experimental X-ray detector and an EHR model trained on synthetic (made-up) data. "
    "Do not use these results for medical decisions; a qualified clinician must review any real case.</div>",
    unsafe_allow_html=True,
)

# ---------------- Inputs ----------------
st.header("Inputs")
with st.container(border=True):
    in_col1, in_col2 = st.columns([3, 2], gap="large")
    with in_col1:
        uploaded_image = st.file_uploader("Upload Medical Image (Primary)", type=["jpg", "jpeg", "png"],
                                          help="Chest X-ray as JPG or PNG. The image stays in memory and is not saved.")
        uploaded_csv = st.file_uploader("Upload EHR CSV", type=["csv"]) if use_ehr else None
        uploaded_clinical_notes = st.file_uploader("Upload Clinical Notes (CSV or PDF)", type=["csv", "pdf"]) if use_clinical_notes else None
    with in_col2:
        option = st.selectbox(
            'Language for AI explanations',
            (
                'English',
                'Hindi',
                'Nepali',
                'Bengali',
                'Tamil',
                'Spanish',
            ),
        )
        if not use_ehr and not use_clinical_notes:
            st.caption("To add a health record or clinical notes, turn them on under Analysis options in the sidebar.")

with st.expander("How to use HealthyScan", expanded=False):
    st.markdown(
        "1. **Enter patient details** in the sidebar (name, age).\n"
        "2. **Upload a chest X-ray** image as the primary input.\n"
        "3. (Optional) **Add EHR CSV** and/or **clinical notes** to enrich the analysis.\n"
        "4. Review **YOLO detections**, **EHR-based risks**, and **AI-written medical summary**.\n"
        "5. Download a **PDF report** for documentation or sharing.\n\n"
        "This tool is for educational/demo purposes and is **not a substitute for a licensed clinician**."
    )

# ---------------- Load models (try/except) ----------------
yolo_model = None
ehr_model = None
try:
    yolo_model = load_yolo_model(str(APP_DIR / "yolo_medical.pt"))
except Exception as e:
    st.warning(f"YOLO model failed to load: {e}")

if use_ehr:
    try:
        ehr_model = load_ehr_model(str(APP_DIR / "ehr_risk_prediction_model.pkl"))
    except Exception as e:
        st.warning(f"EHR model failed to load: {e}")
        ehr_model = None

wiki_names = {
    "RPDA": "Right pulmonary artery dilatation",
    "eRPDA": "Pulmonary artery enlargement",
    "cardiomegaly": "Enlarged heart",
    "hilar enlargement": "Hilar lymphadenopathy",
    "normal hilar": "Normal hilum",
    "normal size heart": "Normal heart"
}

def get_gemini_key() -> str:
    return (
        os.getenv("GOOGLE_API_KEY", "")
        or os.getenv("GEMINI_API_KEY", "")
    ).strip()


api_key = get_gemini_key()
gemini_model = None

if not GEMINI_AVAILABLE:
    st.sidebar.warning(
        "google-generativeai package not installed. Run: pip install google-generativeai"
    )
elif api_key:
    try:
        genai.configure(api_key=api_key)
        gemini_model = genai.GenerativeModel("gemini-2.0-flash-lite")
    except Exception as _ge:
        st.sidebar.error(f"Gemini init error: {_ge}")
else:
    st.sidebar.warning(
        "Gemini API key not found. Set GOOGLE_API_KEY in .env to enable AI analysis/chat."
    )

# ---------------- Built-in medical fallback encyclopedia ----------------
# Used when API quota is exhausted so the app always shows useful info.
_DISEASE_FALLBACK = {
    "Pulmonary artery enlargement": """
### Pulmonary Artery Enlargement (eRPDA)
**What it is:** The right pulmonary artery appears wider than normal on the chest X-ray, which can indicate increased blood pressure in the lung vessels (pulmonary hypertension) or elevated blood flow.

**Common causes:**
- Pulmonary arterial hypertension (PAH)
- Chronic lung diseases (COPD, pulmonary fibrosis)
- Left-sided heart failure
- Congenital heart defects (e.g., patent ductus arteriosus, ASD)
- Chronic pulmonary thromboembolism

**Symptoms to watch for:**
- Shortness of breath, especially on exertion
- Fatigue and reduced exercise tolerance
- Chest pain or palpitations
- Leg swelling (edema)
- Bluish discolouration of lips/fingertips (cyanosis)

**Investigations recommended:**
- Echocardiography (to assess heart pressures)
- CT pulmonary angiography
- Right heart catheterisation (gold standard for PAH)
- Pulmonary function tests
- 6-minute walk test

**Treatment options:**
- Pulmonary vasodilators: Sildenafil, Bosentan, Ambrisentan
- Diuretics for fluid overload
- Anticoagulation if thromboembolic disease
- Oxygen therapy
- Treat underlying cause
- Lung transplant in severe refractory cases

**Home care tips:**
- Avoid strenuous activity; pace yourself
- Low-sodium diet to reduce fluid retention
- Regular follow-up with a pulmonologist/cardiologist
- Do not smoke; avoid high-altitude travel

> ⚠️ This information is for educational purposes only. Consult a specialist for diagnosis and treatment.
""",
    "Right pulmonary artery dilatation": """
### Right Pulmonary Artery Dilatation (RPDA)
**What it is:** Dilation of the right pulmonary artery, often associated with pulmonary hypertension or increased pulmonary blood flow.

**Common causes:**
- Pulmonary hypertension
- Left-to-right cardiac shunts (ASD, VSD, PDA)
- Post-stenotic dilatation
- Idiopathic pulmonary artery dilatation

**Investigations recommended:**
- Echocardiography
- CT chest with contrast
- Cardiac MRI

**Treatment:** Directed at the underlying cause. See 'Pulmonary Artery Enlargement' for detailed management.

> ⚠️ This information is for educational purposes only. Consult a specialist.
""",
    "Enlarged heart": """
### Cardiomegaly (Enlarged Heart)
**What it is:** The heart appears larger than normal on the chest X-ray (cardiothoracic ratio > 0.5). This is a sign, not a diagnosis — it indicates the heart has had to work harder than usual.

**Common causes:**
- Heart failure (left, right, or biventricular)
- Hypertension (chronically elevated blood pressure)
- Coronary artery disease
- Cardiomyopathy (dilated, hypertrophic, restrictive)
- Valvular heart disease
- Anaemia (chronic)
- Thyroid disorders
- Pericardial effusion (fluid around the heart)

**Symptoms to watch for:**
- Breathlessness at rest or on exertion
- Orthopnoea (breathlessness when lying flat)
- Paroxysmal nocturnal dyspnoea
- Ankle/leg swelling
- Fatigue, reduced exercise capacity
- Palpitations

**Investigations recommended:**
- ECG
- Echocardiogram (most important)
- Chest X-ray serial comparison
- Blood tests: BNP/NT-proBNP, thyroid function, CBC, renal function
- Cardiac MRI if structural cause suspected

**Treatment options:**
- ACE inhibitors / ARBs (e.g., Ramipril, Losartan)
- Beta-blockers (e.g., Carvedilol, Bisoprolol)
- Diuretics (e.g., Furosemide, Spironolactone)
- SGLT2 inhibitors (e.g., Dapagliflozin) for heart failure
- Treat underlying cause (control BP, treat anaemia, etc.)
- ICD/CRT device in selected patients

**Home care tips:**
- Restrict salt to < 2g/day
- Fluid restriction if advised by doctor
- Daily weight monitoring — report >2 kg gain in 2 days
- Light to moderate activity as tolerated
- Avoid alcohol and smoking
- Medication adherence is critical

> ⚠️ This information is for educational purposes only. Consult a cardiologist.
""",
    "Hilar lymphadenopathy": """
### Hilar Enlargement (Hilar Lymphadenopathy)
**What it is:** Enlargement of the lymph nodes or blood vessels at the hilum (root) of the lungs, visible on chest X-ray.

**Common causes:**
- Sarcoidosis (most common cause of bilateral hilar lymphadenopathy)
- Tuberculosis (TB)
- Lymphoma (Hodgkin's / Non-Hodgkin's)
- Pulmonary arterial hypertension
- Lung cancer (primary or metastatic)
- Fungal infections (histoplasmosis)
- Viral infections (infectious mononucleosis)

**Symptoms to watch for:**
- Persistent dry cough
- Shortness of breath
- Fever, night sweats, weight loss ('B symptoms' — raise concern for lymphoma/TB)
- Fatigue
- Chest pain
- Skin rashes (erythema nodosum — a clue for sarcoidosis)

**Investigations recommended:**
- CT chest with contrast (mandatory for characterisation)
- PET-CT if lymphoma suspected
- Bronchoscopy with BAL and biopsy
- Sputum AFB / culture (if TB suspected)
- Serum ACE level and calcium (sarcoidosis screen)
- LDH, uric acid, CBC (lymphoma screen)

**Treatment options:**
- Sarcoidosis: Oral corticosteroids (Prednisolone) for symptomatic/progressive disease
- TB: Standard 4-drug RIPE regimen (Rifampicin, Isoniazid, Pyrazinamide, Ethambutol)
- Lymphoma: Chemotherapy ± radiotherapy
- Infections: Appropriate antimicrobials/antifungals

**Home care tips:**
- If TB is suspected, follow infection control precautions
- Maintain adequate nutrition and hydration
- Attend all follow-up appointments — investigations are time-sensitive
- Avoid immune suppressants unless prescribed by a specialist

> ⚠️ This information is for educational purposes only. Urgent specialist evaluation is recommended.
""",
    "Normal hilum": """
### Normal Hilar Appearance
The hilar structures (pulmonary vessels and lymph nodes) appear within normal limits on this X-ray. No hilar enlargement or abnormal density is detected.

This is a reassuring finding. Standard preventive care is recommended:
- Annual health check-ups
- Non-smoking lifestyle
- Maintain a healthy weight and exercise regularly

> ⚠️ This information is for educational purposes only.
""",
    "Normal heart": """
### Normal Heart Size
The heart appears within normal limits on the chest X-ray (cardiothoracic ratio ≤ 0.5). This is a reassuring finding.

Keep your heart healthy with:
- Regular aerobic exercise (150 min/week moderate intensity)
- Heart-healthy diet (Mediterranean or DASH diet)
- Blood pressure target < 130/80 mmHg
- Blood sugar and cholesterol monitoring
- Avoid smoking and limit alcohol
- Regular medical check-ups

> ⚠️ A normal X-ray does not exclude all cardiac conditions. Consult your doctor for comprehensive heart health screening.
""",
}

def get_local_fallback(disease_display_name: str) -> str:
    """Return built-in medical info for a disease when the API is unavailable."""
    # Robust lookup: strip whitespace and ignore case
    lookup_key = str(disease_display_name).strip().lower()
    
    # Create a lower-case mapping of our dictionary
    _lookup_map = {k.lower(): v for k, v in _DISEASE_FALLBACK.items()}
    
    info = _lookup_map.get(lookup_key)
    if info:
        return info.strip() + "\n\n> ℹ️ *Showing offline medical reference — AI analysis temporarily unavailable due to quota limits.*"
    
    return (
        f"**{disease_display_name}**: Detailed AI analysis is temporarily unavailable due to API quota limits. "
        "Please consult a qualified medical professional for information about this finding."
    )

# ---------------- Utility functions ----------------
def safe_text_preview_from_df(df, max_rows=20, max_cols=8, max_chars=4000):
    preview = df.head(max_rows).to_string(index=False, max_cols=max_cols)
    if len(preview) > max_chars:
        return preview[:max_chars] + "\n\n[TRUNCATED]"
    return preview


def summarize_ehr_dataframe(ehr_model, ehr_df):
    """Return expected, missing, and extra columns for a given EHR DataFrame.

    This is UI-only: it does not modify data, just reports alignment with the
    model's expected feature_names_in_.
    """
    expected = list(getattr(ehr_model, "feature_names_in_", []))
    missing = [c for c in expected if c not in ehr_df.columns]
    extra = [c for c in ehr_df.columns if c not in expected]
    return expected, missing, extra


def format_ai_error(err):
    msg = str(err)
    msg_l = msg.lower()
    if "quota" in msg_l or "429" in msg_l or "resource_exhausted" in msg_l:
        return (
            "AI analysis is temporarily unavailable because API quota is exhausted. "
            "Please check your Google AI Studio quota or use a different API key in .env (GOOGLE_API_KEY=...)."
        )
    if "api_key" in msg_l or "invalid" in msg_l or "authentication" in msg_l or "permission" in msg_l:
        return "AI analysis is unavailable because the API key is invalid. Update GOOGLE_API_KEY in .env."
    return f"AI service is currently unavailable: {msg}"

def ai_analyzer_query(inp, lang):
    if gemini_model is None:
        return "AI analysis is unavailable. Set GOOGLE_API_KEY in .env and restart Streamlit."
    try:
        prompt_text = (
            f"Act as a professional pharmacist and tell all the details about {inp}. "
            f"If it is a medicine, describe its uses, side effects, and precautions in {lang} language. "
            f"If it is a disease, list possible medicines, treatments, and home care suggestions in {lang} language. "
        )
        response = gemini_model.generate_content(prompt_text)
        out = response.text if hasattr(response, "text") else str(response)
        out = re.sub(r'\r\n', '\n', out)
        out = re.sub(r'\n\s+', '\n', out)
        out = out.strip()
        out = ''.join(ch if ch.isprintable() or ch in '\n\t' else ' ' for ch in out)
        out = break_long_words(out, max_len=120, use_zwsp=True)
        return out
    except Exception as e:
        error_msg = format_ai_error(e)
        # Try to provide a local fallback for the disease if it's in our encyclopedia
        fallback = get_local_fallback(inp)
        if "offline medical reference" in fallback:
            return fallback
        return error_msg

def extract_text_from_pdf(pdf_file):
    try:
        if hasattr(pdf_file, "seek"):
            try:
                pdf_file.seek(0)
            except Exception:
                pass
        raw = pdf_file.read() if hasattr(pdf_file, "read") else pdf_file
        if isinstance(raw, str):
            raw = raw.encode('utf-8')
        reader = PyPDF2.PdfReader(io.BytesIO(raw))
        text = ""
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
        text = re.sub(r'\s+', ' ', text).strip()
        text = break_long_words(text, max_len=120, use_zwsp=True)
        return text
    except Exception as e:
        raise RuntimeError(f"Failed to extract text from PDF: {e}")

# ---------- Break very long tokens (ZWSP) ----------
def break_long_words(text: str, max_len: int = 60, use_zwsp: bool = True) -> str:
    if not text or len(text) <= max_len:
        return text
    zw = '\u200b' if use_zwsp else ' '
    out_lines = []
    for line in str(text).split('\n'):
        if len(line) <= max_len:
            out_lines.append(line)
            continue
        new_parts = []
        current = []
        run_len = 0
        for ch in line:
            current.append(ch)
            run_len += 1
            if ch.isspace():
                new_parts.append(''.join(current))
                current = []
                run_len = 0
                continue
            if run_len >= max_len:
                new_parts.append(''.join(current))
                new_parts.append(zw)
                current = []
                run_len = 0
        if current:
            new_parts.append(''.join(current))
        out_lines.append(''.join(new_parts))
    return '\n'.join(out_lines)

# ---------- Safe pdf writing helpers ----------
def safe_multi_cell(pdf, w, h, text):
    text = "" if text is None else str(text)
    try:
        pdf.multi_cell(w, h, text)
    except Exception:
        parts = re.split(r'(\n\s*\n)', text)
        for part in parts:
            if not part:
                continue
            attempt_chunked_write(pdf, part, w, h)

def attempt_chunked_write(pdf, text, w, h):
    max_chunk = 200
    text = text.replace('\r', '')
    if len(text) <= max_chunk:
        try:
            pdf.multi_cell(0, h, text)
            return
        except Exception:
            pass
    tokens = text.split(' ')
    buffer = []
    for tok in tokens:
        if len(tok) > max_chunk:
            tok = break_long_words(tok, max_len=120, use_zwsp=True)
        buffer.append(tok)
        candidate = ' '.join(buffer)
        if len(candidate) > max_chunk:
            try:
                pdf.multi_cell(0, h, candidate)
            except Exception:
                small_slices = [candidate[i:i+max_chunk] for i in range(0, len(candidate), max_chunk)]
                for s in small_slices:
                    try:
                        pdf.multi_cell(0, h, s)
                    except Exception:
                        for ch in s:
                            try:
                                pdf.write(h, ch)
                            except Exception:
                                pass
            buffer = []
    if buffer:
        try:
            pdf.multi_cell(0, h, ' '.join(buffer))
        except Exception:
            for s in [' '.join(buffer)[i:i+max_chunk] for i in range(0, len(' '.join(buffer)), max_chunk)]:
                try:
                    pdf.multi_cell(0, h, s)
                except Exception:
                    for ch in s:
                        try:
                            pdf.write(h, ch)
                        except Exception:
                            pass

def safe_write(pdf, h, text):
    text = "" if text is None else str(text)
    try:
        pdf.write(h, text)
    except Exception:
        attempt_chunked_write(pdf, text, 0, h)

# ---------- Inline markdown processor ----------
def process_inline_formatting(text):
    segments = []
    if text is None:
        return [('', '')]
    i = 0
    current = ""
    while i < len(text):
        if i < len(text) - 1 and text[i:i+2] == '**':
            if current:
                segments.append(('', current))
                current = ""
            close_idx = text.find('**', i+2)
            if close_idx != -1:
                segments.append(('B', text[i+2:close_idx]))
                i = close_idx + 2
                continue
        if text[i] == '*' and (i == 0 or text[i-1] != '*'):
            if current:
                segments.append(('', current))
                current = ""
            close_idx = text.find('*', i+1)
            if close_idx != -1 and (close_idx == len(text)-1 or text[close_idx+1] != '*'):
                segments.append(('I', text[i+1:close_idx]))
                i = close_idx + 1
                continue
        current += text[i]
        i += 1
    if current:
        segments.append(('', current))
    return segments if segments else [('', text)]

# ---------- Safe font setter and registration ----------
def safe_set_font(pdf, family, style, size):
    """
    Attempt to set a font; if undefined, fall back to family without style,
    then to Arial/Helvetica.
    """
    try:
        pdf.set_font(family, style, size)
        return
    except Exception:
        try:
            pdf.set_font(family, '', size)
            return
        except Exception:
            pass
    # fallback to built-in Arial/Helvetica (styles limited)
    try:
        pdf.set_font("Arial", style if style in ("", "B") else "", size)
    except Exception:
        pdf.set_font("Helvetica", "", size)

# ---------- Markdown -> PDF (uses safe_set_font and safe writers) ----------
def add_markdown_to_pdf(pdf, text, base_font, base_size=11):
    if not text:
        return
    text = break_long_words(text, max_len=120, use_zwsp=True)
    lines = text.split('\n')
    i = 0
    while i < len(lines):
        line = lines[i].rstrip()
        if not line.strip():
            pdf.ln(2)
            i += 1
            continue
        if line.startswith('###'):
            header_text = line.replace('###', '').strip()
            safe_set_font(pdf, base_font, 'B', base_size + 2)
            pdf.set_text_color(0, 60, 120)
            safe_multi_cell(pdf, 0, 7, header_text)
            pdf.set_text_color(0, 0, 0)
            pdf.ln(6)
            safe_set_font(pdf, base_font, '', base_size)
            i += 1
            continue
        if line.strip().startswith('- ') or line.strip().startswith('* '):
            bullet_text = line.strip()[2:].strip()
            safe_set_font(pdf, base_font, '', base_size)
            x_start = pdf.get_x()
            y_start = pdf.get_y()
            try:
                # Unicode bullet for TTF fonts; chr(149) is the cp1252 bullet for core fonts
                pdf.cell(5, 6, "•" if base_font == "DejaVu" else chr(149))
            except Exception:
                pass
            pdf.set_xy(x_start + 7, y_start)
            formatted = process_inline_formatting(bullet_text)
            for style, content in formatted:
                content = break_long_words(content, max_len=120, use_zwsp=True)
                safe_set_font(pdf, base_font, style, base_size)
                safe_write(pdf, 6, content)
            pdf.ln(6)
            i += 1
            continue
        if line.strip() and line.strip()[0].isdigit() and '. ' in line:
            formatted = process_inline_formatting(line.strip())
            safe_set_font(pdf, base_font, '', base_size)
            for style, content in formatted:
                content = break_long_words(content, max_len=120, use_zwsp=True)
                safe_set_font(pdf, base_font, style, base_size)
                safe_write(pdf, 6, content)
            pdf.ln(6)
            i += 1
            continue
        safe_set_font(pdf, base_font, '', base_size)
        formatted = process_inline_formatting(line)
        combined = ''.join(break_long_words(seg[1], max_len=120, use_zwsp=True) for seg in formatted)
        safe_multi_cell(pdf, 0, 6, combined)
        i += 1

# ---------- PDF generation with robust font handling ----------
def generate_pdf(yolo_summary, ehr_summary=None, notes_summary=None):
    if not FPDF_AVAILABLE:
        raise RuntimeError("FPDF import failed. Install fpdf2 and avoid shadowing local fpdf.py")
    pdf = FPDF(format="A4")
    pdf.set_auto_page_break(auto=True, margin=12)

    # Attempt to register DejaVu font variants if available, else rely on built-ins
    base_font = "Arial"
    try:
        # candidate paths - update if you store fonts elsewhere
        regular = str(APP_DIR / "fonts" / "DejaVuSans.ttf")
        bold = str(APP_DIR / "fonts" / "DejaVuSans-Bold.ttf")
        italic = str(APP_DIR / "fonts" / "DejaVuSans-Oblique.ttf")
        bold_italic = str(APP_DIR / "fonts" / "DejaVuSans-BoldOblique.ttf")
        registered = False
        if os.path.exists(regular):
            try:
                pdf.add_font('DejaVu', '', regular)
                registered = True
            except Exception:
                registered = False
        if os.path.exists(bold):
            try:
                pdf.add_font('DejaVu', 'B', bold)
                registered = registered or True
            except Exception:
                pass
        if os.path.exists(italic):
            try:
                pdf.add_font('DejaVu', 'I', italic)
                registered = registered or True
            except Exception:
                pass
        if os.path.exists(bold_italic):
            try:
                pdf.add_font('DejaVu', 'BI', bold_italic)
                registered = registered or True
            except Exception:
                pass
        if registered:
            base_font = "DejaVu"
        else:
            base_font = "Arial"
    except Exception:
        base_font = "Arial"

    pdf.add_page()

    safe_set_font(pdf, base_font, 'B', 18)
    pdf.set_text_color(0, 70, 130)
    pdf.cell(0, 10, "HEALTHYSCAN AI DIAGNOSTIC CENTER", align="C")
    pdf.ln(10)
    safe_set_font(pdf, base_font, 'I', 10)
    pdf.set_text_color(0, 0, 0)
    safe_multi_cell(pdf, 0, 6, "Radiology & Clinical Analysis Report")
    pdf.ln(4)
    pdf.set_draw_color(0, 85, 160)
    pdf.set_line_width(0.7)

    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(6)

    # --------- Corrected Patient Info Layout (aligned columns) ----------
    safe_set_font(pdf, base_font, 'B', 12)
    pdf.set_text_color(0, 60, 120)
    safe_multi_cell(pdf, 0, 8 , "Patient Information")
    pdf.cell(0, 6, "", align='L', border=0)  # spacer
    pdf.ln(6)
    # Use a consistent label column width for alignment
    label_width = 45 # was 45 before
    safe_set_font(pdf, base_font, '', 11)
    pdf.set_text_color(0, 0, 0)

    # aligned rows
    pdf.cell(label_width, 6, "Patient Name:", align='L', border=0)
    pdf.cell(0, 6, patient_name if patient_name else "Not Provided")
    pdf.ln(6)

    pdf.cell(label_width, 6, "Age:", border=0)
    pdf.cell(0, 6, str(patient_age) if patient_age is not None else "Not Provided", border=0)
    pdf.ln(6)

    pdf.cell(label_width, 6, "Case ID:", border=0)
    pdf.cell(0, 6, case_id if case_id else "Not Provided", border=0)
    pdf.ln(6)
    pdf.ln(6)
    # -------------------------------------------------------------------

    pdf.set_draw_color(10, 60, 120)
    pdf.set_line_width(0.6)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(6)

    safe_set_font(pdf, base_font, 'B', 13)
    pdf.set_text_color(0, 85, 160)
    safe_multi_cell(pdf, 0, 8, "1. YOLO Detection Summary")
    pdf.set_text_color(0, 0, 0)
    pdf.ln(2)
    if yolo_summary:
        add_markdown_to_pdf(pdf, yolo_summary, base_font, 11)
        pdf.cell(0, 6, "", align='L', border=0)
        pdf.ln(6)
    else:
        safe_multi_cell(pdf, 0, 6, "No YOLO analysis available.")
    pdf.ln(4)

    if ehr_summary:
        safe_set_font(pdf, base_font, 'B', 13)
        pdf.set_text_color(0, 85, 160)
        safe_multi_cell(pdf, 0, 8, "2. EHR Data Analysis")
        pdf.set_text_color(0, 0, 0)
        pdf.ln(2)
        add_markdown_to_pdf(pdf, ehr_summary, base_font, 11)
        pdf.ln(4)

    if notes_summary:
        safe_set_font(pdf, base_font, 'B', 13)
        pdf.set_text_color(0, 85, 160)
        safe_multi_cell(pdf, 0, 8, "3. Clinical Notes Summary")
        pdf.set_text_color(0, 0, 0)
        pdf.ln(2)
        add_markdown_to_pdf(pdf, notes_summary, base_font, 11)
        pdf.ln(4)

    safe_set_font(pdf, base_font, 'B', 12)
    pdf.set_text_color(10, 60, 120)
    safe_multi_cell(pdf, 0, 8, "Clinical Impression & Recommendations")
    pdf.set_text_color(0, 0, 0)
    pdf.ln(2)

    impression_text = "AI-generated impression. Correlate with clinical assessment and consult a specialist."
    if yolo_summary:
        lines = [ln.strip() for ln in yolo_summary.splitlines() if ln.strip()]
        if lines:
            first_paragraph = lines[0]
            if len(first_paragraph) < 120 and len(lines) > 1:
                first_paragraph += " " + lines[1]
            impression_text = first_paragraph

    safe_multi_cell(pdf, 0, 6, break_long_words(impression_text, max_len=100, use_zwsp=True))
    pdf.ln(6)
    safe_set_font(pdf, base_font, "B", 11)
    safe_multi_cell(pdf, 0, 6, "Suggested Next Steps:")
    safe_set_font(pdf, base_font, "", 11)
    safe_multi_cell(pdf, 0, 6, "- Specialist consultation as indicated\n- Relevant investigations (ECG, Echo, labs)\n- Lifestyle and medication review\n- Follow-up imaging where required")

    pdf.set_y(-30)
    safe_set_font(pdf, base_font, "I", 9)
    pdf.set_text_color(100, 100, 100)
    safe_multi_cell(pdf, 0, 5, "For clinical use only. Verified under HealthyScan Clinical AI System.")
    pdf.ln(2)
    safe_set_font(pdf, base_font, "", 8)
    safe_multi_cell(pdf, 0, 5, f"Report generated on: {datetime.now().strftime('%d %b %Y %H:%M:%S')}")

    output = pdf.output()
    if isinstance(output, bytearray):
        return bytes(output)
    return output

# ------------------- Main Analysis -------------------
yolo_summary_text = ""
ehr_summary_text = ""
notes_summary_text = ""


def show_ai_text(text):
    """AI text card body; says plainly when Gemini is not configured instead of showing it as a result."""
    if gemini_model is None:
        st.info(text)
    else:
        st.markdown(text)


if uploaded_image:
    # Any change of patient or input file starts a fresh chat, so no earlier patient's Q&A is shown
    chat_owner = (
        patient_name,
        uploaded_image.file_id,
        uploaded_csv.file_id if uploaded_csv else None,
        uploaded_clinical_notes.file_id if uploaded_clinical_notes else None,
    )
    if st.session_state.get("chat_owner") != chat_owner:
        st.session_state["chat_owner"] = chat_owner
        st.session_state["chat_history"] = []

    # The X-ray stays in memory: no patient image is written to disk, and sessions cannot collide
    img = None
    try:
        uploaded_image.seek(0)
        img = Image.open(uploaded_image).convert("RGB")
    except Exception as e:
        st.error(f"This image could not be opened ({e}). Upload a JPG or PNG chest X-ray.")

    if img is not None and yolo_model:
        st.header("X-ray findings")
        try:
            results = yolo_model.predict(source=img, conf=YOLO_CONF)
        except Exception as e:
            st.error(f"The X-ray detector failed on this image: {e}. Try another JPG or PNG chest X-ray.")
            results = None

        detected_yolo = {}
        annotated_img = None
        xray_chart_slot = None
        comparison_shown = False

        if results:
            result = results[0]
            if getattr(result, "boxes", None) is not None and len(result.boxes) > 0:
                try:
                    classes = result.boxes.cls.cpu().numpy().astype(int)
                    scores = result.boxes.conf.cpu().numpy()
                except Exception:
                    classes = getattr(result.boxes, "cls", [])
                    scores = getattr(result.boxes, "conf", [])
                for cls, score in zip(classes, scores):
                    disease_name = yolo_model.names[int(cls)]
                    # keep the strongest box per class, not the last one seen
                    detected_yolo[disease_name] = max(float(score), detected_yolo.get(disease_name, 0.0))

                try:
                    annotated_img = result.plot()
                except Exception:
                    annotated_img = None

                top_disease = max(detected_yolo.items(), key=lambda x: x[1])
                disease_name, confidence = top_disease

                # Text alternative for the annotated image: every finding with its confidence
                regions_caption = "Detected regions: " + ", ".join(
                    f"{k} {v*100:.1f}%" for k, v in sorted(detected_yolo.items(), key=lambda kv: kv[1], reverse=True)
                )

                col1, col2 = st.columns([1, 1], gap="large")
                with col1:
                    with st.container(border=True):
                        if annotated_img is not None:
                            # result.plot() returns BGR; channels="BGR" keeps the original colours
                            st.image(annotated_img, caption=regions_caption, channels="BGR",
                                     use_container_width=True)
                        else:
                            st.image(img, caption=regions_caption, use_container_width=True)
                        m1, m2 = st.columns([3, 2])
                        with m1:
                            # Full name as text: st.metric truncates long values
                            st.caption("Top X-ray finding")
                            st.markdown(f"**{wiki_names.get(disease_name, disease_name)}** ({disease_name})")
                        m2.metric("Detector confidence", f"{confidence*100:.1f}%")

                with col2:
                    with st.container(border=True):
                        st.markdown(f"#### AI explanation: {wiki_names.get(disease_name, disease_name)}")
                        with st.spinner("Writing the AI explanation..."):
                            yolo_summary_text = ai_analyzer_query(wiki_names.get(disease_name, disease_name), option)
                        show_ai_text(yolo_summary_text)

                # Filled after the EHR step unless the X-ray vs EHR comparison chart replaces it
                xray_chart_slot = st.empty()
            else:
                with st.container(border=True):
                    st.image(img, caption="Uploaded X-ray", width=360)
                    st.info(
                        f"No finding reached the {YOLO_CONF*100:.0f}% detection threshold on this image. "
                        "Check that it is a front-view chest X-ray, or try a clearer image."
                    )
        else:
            st.warning("The X-ray detector returned no result for this image. Try uploading it again.")

        # EHR Analysis
        if use_ehr:
            st.header("Health record (EHR)")
            if not ehr_model:
                st.error("The EHR model could not be loaded, so the health record is not scored. "
                         "Check that ehr_risk_prediction_model.pkl is in the app folder.")
            elif not uploaded_csv:
                st.info("Upload an EHR CSV under Inputs to add the health record to the combined score.")
        if use_ehr and uploaded_csv and ehr_model:
            ehr_df = None
            try:
                # Preview and validate EHR structure for the user
                uploaded_csv.seek(0)
                ehr_df = pd.read_csv(uploaded_csv)
            except Exception as e:
                st.error(f"This EHR file could not be read as a CSV ({e}). "
                         "Export it again as comma-separated values with a header row.")

            if ehr_df is not None:
                expected_cols, missing_cols, extra_cols = summarize_ehr_dataframe(ehr_model, ehr_df)

                with st.expander("Preview uploaded EHR data and columns", expanded=False):
                    st.dataframe(ehr_df.head(10))
                    st.markdown("**Model expected features:**")
                    st.code(", ".join(expected_cols) if expected_cols else "(No feature_names_in_ found on model)")

                    if missing_cols:
                        st.warning(
                            "EHR scoring is skipped because these required columns are missing: "
                            + ", ".join(missing_cols)
                        )
                    else:
                        st.success("EHR file provides all expected model features.")

                    if extra_cols:
                        st.info("Extra columns in CSV (ignored by the model): " + ", ".join(extra_cols))

                    # Basic vitals summary if possible
                    numeric_intersection = [c for c in expected_cols if c in ehr_df.columns]
                    if numeric_intersection and not ehr_df.empty:
                        st.markdown("**Basic vitals summary (first row):**")
                        st.write(ehr_df[numeric_intersection].iloc[[0]].T.rename(columns={ehr_df.index[0]: "value"}))

                # Rewind for model processing
                ehr_features = None
                try:
                    uploaded_csv.seek(0)
                    ehr_features = process_ehr_csv(ehr_model, uploaded_csv)
                except ValueError as e:
                    st.error(
                        f"This EHR file can't be scored. {e}.\n\n"
                        "To fix it: give every required column a numeric value in the first patient row "
                        "(the full list is under *Model expected features* in the preview above), then upload the file again."
                    )
                except Exception as e:
                    # e.g. a model without feature_names_in_: report it and keep the rest of the page working
                    st.error(f"EHR processing error: {e}")

                fusion_results, rows = None, []
                if ehr_features is not None:
                    try:
                        fusion_results, _, _, _ = multimodal_predict(
                            yolo_model, ehr_model, img, ehr_features, alpha_weight
                        )
                        ehr_probs = predict_ehr(ehr_model, ehr_features)
                        if fusion_results:
                            rows = build_comparison_rows(
                                list(ehr_model.classes_), detected_yolo, ehr_probs, fusion_results, wiki_names
                            )
                    except Exception as e:
                        fusion_results, rows = None, []
                        st.error(f"EHR scoring failed: {e}")

                if fusion_results:
                    # Not a probability: a weighted mix of a YOLO detection score and an EHR model
                    # trained on synthetic data. Say so wherever it is shown (screen and PDF).
                    ehr_intro = (
                        f"Combined demo score per finding (X-ray weight {alpha_weight:.2f}, "
                        f"EHR weight {1 - alpha_weight:.2f}). Not a probability or a diagnosis; "
                        "the EHR model is trained on synthetic data."
                    )
                    ehr_summary_text = (
                        ehr_intro + "\n\n"
                        + "\n".join([f"- {k}: {v:.3f}" for k, v in fusion_results.items()])
                    )
                    ehr_summary_text = break_long_words(ehr_summary_text, max_len=120, use_zwsp=True)

                if rows:
                    top = rows[0]
                    with st.container(border=True):
                        k1, k2, k3 = st.columns([2, 1, 1])
                        with k1:
                            # Full name as text: st.metric truncates long values
                            st.caption("Highest combined score")
                            st.markdown(f"**{top['finding']}**")
                        k2.metric("Combined demo score", f"{top['combined']:.1f} / 100")
                        k3.metric("X-ray / EHR weight", f"{alpha_weight:.2f} / {1 - alpha_weight:.2f}")

                        st.markdown("#### X-ray score, EHR probability and combined demo score per finding (0-100)")
                        st.plotly_chart(comparison_figure(rows), use_container_width=True,
                                        config={"displayModeBar": False})
                        st.caption(ehr_intro + " An X-ray score of 0 means the detector found nothing above "
                                   f"the {YOLO_CONF*100:.0f}% threshold for that finding. "
                                   "Same values in the table below.")
                        # st.table renders a real <table>: the accessible alternative to the chart
                        st.table(
                            pd.DataFrame([{
                                "Finding": r["finding"],
                                "X-ray score": f"{r['xray']:.1f}",
                                "EHR probability": f"{r['ehr']:.1f}",
                                "Combined demo score": f"{r['combined']:.1f}",
                            } for r in rows]).set_index("Finding")
                        )
                    comparison_shown = True

        if xray_chart_slot is not None and not comparison_shown:
            with xray_chart_slot.container(border=True):
                st.markdown("#### X-ray detector confidence per finding (0-100)")
                st.plotly_chart(xray_only_figure(detected_yolo, wiki_names), use_container_width=True,
                                config={"displayModeBar": False})
                st.caption(f"Only findings above the {YOLO_CONF*100:.0f}% detection threshold are shown; "
                           "the strongest box counts for each finding.")

        # Clinical Notes
        if use_clinical_notes:
            st.header("Clinical notes")
            if not uploaded_clinical_notes:
                st.info("Upload clinical notes (CSV or PDF) under Inputs to add an AI summary of them.")
        if use_clinical_notes and uploaded_clinical_notes:
            with st.container(border=True):
                try:
                    uploaded_clinical_notes.seek(0)
                    if uploaded_clinical_notes.type == "application/pdf":
                        notes_text = extract_text_from_pdf(uploaded_clinical_notes)
                        preview = notes_text[:4000]
                    else:
                        uploaded_clinical_notes.seek(0)
                        df = pd.read_csv(uploaded_clinical_notes)
                        preview = safe_text_preview_from_df(df, max_rows=20, max_cols=8, max_chars=4000)
                    preview = re.sub(r'\s+', ' ', preview).strip()
                    with st.spinner("Summarising the clinical notes..."):
                        notes_summary_text = ai_analyzer_query(preview, option)
                    show_ai_text(notes_summary_text)
                except Exception as e:
                    st.error(f"The clinical notes could not be read ({e}). Upload a text-based PDF or a CSV with a header row.")


        if yolo_summary_text or ehr_summary_text or notes_summary_text:
            st.header("Report")
            with st.container(border=True):
                try:
                    pdf_file = generate_pdf(yolo_summary_text, ehr_summary_text, notes_summary_text)
                    if isinstance(pdf_file, (bytearray,)):
                        pdf_file = bytes(pdf_file)
                    st.download_button(
                        label="Download full report (PDF)",
                        data=pdf_file,
                        file_name="HealthyScan_Medical_Report.pdf",
                        mime="application/pdf",
                        type="primary",
                    )
                    st.caption("The PDF includes the X-ray findings, EHR scores and notes summary shown above. "
                               "It is a demo report, not a medical record.")
                except Exception as e:
                    st.error(f"Failed to generate PDF: {e}")
        # Optional follow-up chat with HealthyScan AI
        if yolo_summary_text or ehr_summary_text or notes_summary_text:
            st.header("Ask a follow-up question")
            st.caption(
                "Ask about the findings, possible treatments, lifestyle tips, or anything unclear, "
                "in your selected language. Answers are AI-generated and not medical advice."
            )
            if gemini_model is None:
                st.info("The chat needs the Gemini AI service. Set GOOGLE_API_KEY in .env and restart the app to use it.")

            if "chat_history" not in st.session_state:
                st.session_state["chat_history"] = []

            # Show prior messages
            for role, msg in st.session_state["chat_history"]:
                if role == "user":
                    with st.chat_message("user"):
                        st.markdown(msg)
                else:
                    with st.chat_message("assistant"):
                        st.markdown(msg)

            user_q = st.chat_input("Ask HealthyScan AI about these results…")
            if user_q:
                st.session_state["chat_history"].append(("user", user_q))
                with st.chat_message("user"):
                    st.markdown(user_q)

                # Build a compact context summary for the LLM
                context_pieces = []
                if yolo_summary_text:
                    context_pieces.append("YOLO summary: " + yolo_summary_text[:1500])
                if ehr_summary_text:
                    context_pieces.append("EHR risk summary: " + ehr_summary_text[:1500])
                if notes_summary_text:
                    context_pieces.append("Clinical notes summary: " + notes_summary_text[:1500])
                context_block = "\n\n".join(context_pieces)

                followup_prompt = (
                    f"You are a senior clinician explaining results to a patient in {option}. "
                    f"Here is a brief context from automated analysis (X-ray, EHR, notes):\n{context_block}\n\n"
                    f"Now the patient asks: {user_q}.\n"
                    "Answer clearly, in patient-friendly language, and avoid making final diagnoses."
                )

                try:
                    if gemini_model is None:
                        raise RuntimeError("Gemini model not initialised.")
                    reply_obj = gemini_model.generate_content(followup_prompt)
                    reply_text = reply_obj.text if hasattr(reply_obj, "text") else str(reply_obj)
                except Exception as e:
                    reply_text = format_ai_error(e)

                st.session_state["chat_history"].append(("assistant", reply_text))
                with st.chat_message("assistant"):
                    st.markdown(reply_text)
    elif img is not None:
        st.error(
            "The X-ray detector model is not available, so the image can't be analysed. "
            "Check that yolo_medical.pt is in the app folder and restart the app."
        )
else:
    with st.container(border=True):
        st.markdown("#### No X-ray uploaded yet")
        st.markdown(
            "Upload a chest X-ray (JPG or PNG) under Inputs to start. HealthyScan marks the regions it detects, "
            "explains the top finding, and, if you turn them on, scores a health record (EHR CSV) and "
            "summarises clinical notes."
        )
        if not yolo_model:
            st.error("The X-ray detector model is not loaded. Check that yolo_medical.pt is in the app folder.")
