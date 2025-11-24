import streamlit as st
from PIL import Image
import os
import plotly.graph_objects as go
import pytesseract
from langchain.chat_models import ChatOpenAI
from langchain.schema import SystemMessage
from multimodal_model import load_yolo_model, load_ehr_model, multimodal_predict, process_ehr_csv
import pandas as pd
import io
import random
from datetime import datetime
import re
from dotenv import load_dotenv

load_dotenv()
key = os.getenv("key")
# ---------- IMPORTANT: safe import of fpdf ----------
try:
    # prefer fpdf2 (modern). If import fails we'll fall back to show a message later.
    from fpdf import FPDF
    FPDF_AVAILABLE = True
except Exception as _fpdf_err:
    FPDF = None
    FPDF_AVAILABLE = False
    # Do not crash at import time; warn the user in the Streamlit UI later.
# ---------------------------------------------------

# ------------------- Streamlit Configuration -------------------
st.set_page_config(page_title="HealthyScan: AI-Powered Diagnosis", layout="wide")

# ------------------- Compact Layout CSS -------------------
st.markdown("""
    <style>
    .css-1d391kg {padding-top: 1rem !important;}
    .css-1outpf7 {padding-bottom: 1rem !important;}
    .block-container {padding: 0.5rem 1rem;}
    .stMarkdown, .stImage {margin-bottom: 0.5rem;}
    </style>
""", unsafe_allow_html=True)

# If FPDF not available, show a non-blocking warning in sidebar so user knows what to fix.
if not FPDF_AVAILABLE:
    st.sidebar.warning(
        "PDF generation library (fpdf2) not available or import failed. "
        "To enable PDF reports permanently: run `pip uninstall fpdf -y` and `pip install fpdf2`, "
        "and ensure you don't have a local file named `fpdf.py` that shadows the package."
    )

# ------------------- Sidebar with Logo & Name -------------------
st.sidebar.image("https://www.freepnglogos.com/uploads/medicine-logo-png-1.png", width=80)
st.sidebar.markdown("<h2 style='text-align: left;'>HealthyScan</h2>", unsafe_allow_html=True)
st.sidebar.markdown("<h4 style='text-align: left;'>AI Medical Assistant</h4>", unsafe_allow_html=True)
st.sidebar.markdown("---")

# ✅ ------------------- PATIENT INFO INPUT -------------------
st.sidebar.header("Patient Information")
patient_name = st.sidebar.text_input("Patient Name")
patient_age = st.sidebar.number_input("Age", min_value=0, max_value=120, step=1)

# Auto Case ID ➜ HS-<NAME>-<DATE>-<RAND>
case_id = ""
if patient_name:
    initials = patient_name[:3].upper()
    date_str = datetime.now().strftime("%Y%m%d")
    rand_code = random.randint(100, 999)
    case_id = f"HS-{initials}-{date_str}-{rand_code}"

st.sidebar.text_input("Case ID", value=case_id, disabled=True)
st.sidebar.markdown("---")

# ------------------- Sidebar Options -------------------
st.sidebar.header("⚙️ Options & Input Selection")
use_ehr = st.sidebar.checkbox("Use EHR CSV (Secondary Data)")
# Removed "Use Doctor Notes (Secondary Data)" as requested
alpha_weight = st.sidebar.slider("YOLO vs Secondary Data Weight", 0.0, 1.0, 0.8)

# ------------------- File Uploads -------------------
uploaded_image = st.file_uploader("Upload Medical Image (Primary)", type=["jpg", "jpeg", "png"])
uploaded_csv = st.file_uploader("Upload EHR CSV", type=["csv"]) if use_ehr else None
# Doctor notes uploader removed

# ------------------- Language Option -------------------
st.markdown("<h3 style='text-align: center;'>Preferred Language for AI Analysis</h3>", unsafe_allow_html=True)
option = st.selectbox('', ('English', 'Hindi', 'Nepali'))

# ------------------- Load Models -------------------
# Wrap model loads in try/except so app still runs if models fail to load
yolo_model = None
ehr_model = None
try:
    yolo_model = load_yolo_model("C:/Users/Work/OneDrive/Desktop/Multi_Disease_Detection/yolo_medical.pt")
except Exception as e:
    st.warning(f"YOLO model failed to load: {e}")

if use_ehr:
    try:
        ehr_model = load_ehr_model("C:/Users/Work/OneDrive/Desktop/Multi_Disease_Detection/ehr_risk_prediction_model.pkl")
    except Exception as e:
        st.warning(f"EHR model failed to load: {e}")
        ehr_model = None

# ------------------- YOLO Disease Mapping -------------------
wiki_names = {
    "RPDA": "Right pulmonary artery dilatation",
    "eRPDA": "Pulmonary artery enlargement",
    "cardiomegaly": "Enlarged heart",
    "hilar enlargement": "Hilar lymphadenopathy",
    "normal hilar": "Normal hilum",
    "normal size heart": "Normal heart"
}

# ------------------- AI Analyzer Function -------------------
# NOTE: It's better to keep API keys in Streamlit secrets; leaving as-is for compatibility

chatllm = ChatOpenAI(openai_api_key=key, temperature=0.8, model='gpt-4o-mini')

def ai_analyzer_query(inp, lang):
    """Call AI to analyze medicine/disease/notes details."""
    try:
        response = chatllm([
            SystemMessage(
                content=f"Act as a professional pharmacist with 30 years of experience and tell all the details about {inp}. "
                        f"If it is a medicine, describe its uses, side effects, and precautions in {lang} language. "
                        f"If it is a disease, list possible medicines, treatments, and home care suggestions in {lang} language. "
            ),
        ])
        # Langchain ChatOpenAI's return shape may vary; try to safely extract text
        if hasattr(response, "content"):
            return response.content
        elif isinstance(response, list) and response:
            return str(response[0])
        else:
            return str(response)
    except Exception as e:
        return f"AI analysis skipped due to error: {e}"

# ------------------- Markdown to PDF Helper -------------------
def add_markdown_to_pdf(pdf, text, base_font, base_size=11):
    """
    Parse markdown-formatted text and add it to PDF with proper formatting.
    Supports: headers (###), bold (**text**), italic (*text*), bullet lists (- item)
    """
    if not text:
        return
    
    lines = text.split('\n')
    i = 0
    while i < len(lines):
        line = lines[i].rstrip()
        
        # Skip empty lines but add small spacing
        if not line.strip():
            pdf.ln(2)
            i += 1
            continue
        
        # Handle headers (### Header)
        if line.startswith('###'):
            header_text = line.replace('###', '').strip()
            pdf.set_font(base_font, 'B', base_size + 2)
            pdf.set_text_color(0, 60, 120)
            pdf.multi_cell(0, 7, header_text)
            pdf.set_text_color(0, 0, 0)
            pdf.ln(2)
            i += 1
            continue
        
        # Handle bullet points (- item or * item)
        if line.strip().startswith('- ') or line.strip().startswith('* '):
            bullet_text = line.strip()[2:].strip()
            pdf.set_font(base_font, '', base_size)
            # Add bullet with indentation
            x_start = pdf.get_x()
            y_start = pdf.get_y()
            pdf.cell(5, 6, chr(149))  # bullet character
            pdf.set_xy(x_start + 7, y_start)
            
            # Process inline formatting in bullet text
            formatted_bullet = process_inline_formatting(bullet_text)
            for segment in formatted_bullet:
                style, content = segment
                pdf.set_font(base_font, style, base_size)
                pdf.write(6, content)
            pdf.ln(6)
            i += 1
            continue
        
        # Handle numbered lists (1. item, 2. item)
        if line.strip() and line.strip()[0].isdigit() and '. ' in line:
            pdf.set_font(base_font, '', base_size)
            # Process inline formatting
            formatted_line = process_inline_formatting(line.strip())
            for segment in formatted_line:
                style, content = segment
                pdf.set_font(base_font, style, base_size)
                pdf.write(6, content)
            pdf.ln(6)
            i += 1
            continue
        
        # Regular paragraph with inline formatting
        pdf.set_font(base_font, '', base_size)
        formatted_line = process_inline_formatting(line)
        
        # Use multi_cell for text wrapping but simulate inline formatting
        combined_text = ''.join([seg[1] for seg in formatted_line])
        pdf.multi_cell(0, 6, combined_text)
        
        i += 1

def process_inline_formatting(text):
    """
    Process inline markdown formatting: **bold**, *italic*
    Returns list of tuples: (style, content)
    """
    segments = []
    i = 0
    current_text = ""
    
    while i < len(text):
        # Check for bold (**text**)
        if i < len(text) - 1 and text[i:i+2] == '**':
            if current_text:
                segments.append(('', current_text))
                current_text = ""
            # Find closing **
            close_idx = text.find('**', i + 2)
            if close_idx != -1:
                bold_text = text[i+2:close_idx]
                segments.append(('B', bold_text))
                i = close_idx + 2
                continue
        
        # Check for italic (*text*)
        elif text[i] == '*' and (i == 0 or text[i-1] != '*'):
            if current_text:
                segments.append(('', current_text))
                current_text = ""
            # Find closing *
            close_idx = text.find('*', i + 1)
            if close_idx != -1 and (close_idx == len(text) - 1 or text[close_idx + 1] != '*'):
                italic_text = text[i+1:close_idx]
                segments.append(('I', italic_text))
                i = close_idx + 1
                continue
        
        current_text += text[i]
        i += 1
    
    if current_text:
        segments.append(('', current_text))
    
    return segments if segments else [('', text)]

# ------------------- PDF Generation (robust bytes) -------------------
# Note: We intentionally check FPDF_AVAILABLE inside the function and raise a clear error if missing.
def generate_pdf(yolo_summary, ehr_summary=None):
    if not FPDF_AVAILABLE:
        # Provide a clear runtime error that will be caught where generate_pdf is called.
        raise RuntimeError(
            "FPDF import failed. PDF generation is disabled. "
            "Fix: run `pip uninstall fpdf -y` then `pip install fpdf2`, "
            "and ensure there is no local file named fpdf.py shadowing the library."
        )

    pdf = FPDF(format="A4")
    pdf.set_auto_page_break(auto=True, margin=12)

    # ✅ Register Unicode fonts if present (fonts folder expected)
    # We attempt to register DejaVu fonts if they exist; if not, we'll proceed with default fonts.
    try:
        # Check multiple possible font locations
        font_paths = [
            ("fonts/dejavu-fonts-ttf-2.37/ttf/DejaVuSans.ttf", 
             "fonts/dejavu-fonts-ttf-2.37/ttf/DejaVuSans-Bold.ttf",
             "fonts/dejavu-fonts-ttf-2.37/ttf/DejaVuSans-Oblique.ttf",
             "fonts/dejavu-fonts-ttf-2.37/ttf/DejaVuSans-BoldOblique.ttf"),
            ("fonts/dejavu-sans/ttf/DejaVuSans.ttf",
             "fonts/dejavu-sans/ttf/DejaVuSans-Bold.ttf",
             "fonts/dejaVu-sans/ttf/DejaVuSans-Oblique.ttf",
             "fonts/dejavu-sans/ttf/DejaVuSans-BoldOblique.ttf"),
            ("fonts/DejaVuSans.ttf",
             "fonts/DejaVuSans-Bold.ttf",
             "fonts/DejaVuSans-Oblique.ttf",
             "fonts/DejaVuSans-BoldOblique.ttf")
        ]
        
        font_registered = False
        for regular, bold, italic, bold_italic in font_paths:
            if os.path.exists(regular) and os.path.exists(bold):
                pdf.add_font('DejaVu', '', regular, uni=True)
                pdf.add_font('DejaVu', 'B', bold, uni=True)
                # Add italic and bold-italic if they exist
                if os.path.exists(italic):
                    pdf.add_font('DejaVu', 'I', italic, uni=True)
                if os.path.exists(bold_italic):
                    pdf.add_font('DejaVu', 'BI', bold_italic, uni=True)
                base_font = "DejaVu"
                font_registered = True
                break
        
        if not font_registered:
            base_font = "Arial"
    except Exception:
        base_font = "Arial"

    pdf.add_page()

    # ---------------- Header ----------------
    pdf.set_font(base_font, 'B', 18)
    pdf.set_text_color(0, 70, 130)
    pdf.cell(0, 10, "HEALTHYSCAN AI DIAGNOSTIC CENTER", ln=True, align="C")

    pdf.set_font(base_font, 'I', 10)
    pdf.set_text_color(0, 0, 0)
    pdf.cell(0, 6, "Radiology & Clinical Analysis Report", ln=True, align="C")
    pdf.ln(4)

    pdf.set_draw_color(0, 85, 160)
    pdf.set_line_width(0.7)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(6)

    # ---------------- Patient Info ----------------
    pdf.set_font(base_font, 'B', 12)
    pdf.set_text_color(0, 60, 120)
    pdf.cell(0, 8, "Patient Information", ln=True)

    pdf.set_font(base_font, '', 11)
    pdf.set_text_color(0, 0, 0)
    pdf.cell(40, 6, "Patient Name:")
    pdf.cell(0, 6, patient_name if patient_name else "Not Provided", ln=True)
    pdf.cell(40, 6, "Age:")
    pdf.cell(0, 6, str(patient_age) if patient_age is not None else "Not Provided", ln=True)
    pdf.cell(40, 6, "Case ID:")
    pdf.cell(0, 6, case_id if case_id else "Not Provided", ln=True)
    pdf.ln(6)

    # Divider
    pdf.set_draw_color(10, 60, 120)
    pdf.set_line_width(0.6)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(6)

    # YOLO Detection Summary
    pdf.set_font(base_font, 'B', 13)
    pdf.set_text_color(0, 85, 160)
    pdf.cell(0, 8, "1. YOLO Detection Summary", ln=True)
    pdf.set_text_color(0, 0, 0)
    pdf.ln(2)
    
    if yolo_summary:
        add_markdown_to_pdf(pdf, yolo_summary, base_font, 11)
    else:
        pdf.set_font(base_font, '', 11)
        pdf.multi_cell(0, 6, "No YOLO analysis available.")
    pdf.ln(4)

    # EHR Data Analysis
    if ehr_summary:
        pdf.set_font(base_font, 'B', 13)
        pdf.set_text_color(0, 85, 160)
        pdf.cell(0, 8, "2. EHR Data Analysis", ln=True)
        pdf.set_text_color(0, 0, 0)
        pdf.ln(2)
        add_markdown_to_pdf(pdf, ehr_summary, base_font, 11)
        pdf.ln(4)

    # Clinical Impression & Recommendations
    pdf.set_font(base_font, 'B', 12)
    pdf.set_text_color(10, 60, 120)
    pdf.cell(0, 8, "Clinical Impression & Recommendations", ln=True)
    pdf.set_text_color(0, 0, 0)
    pdf.ln(2)

    # Extract a clean summary from the first few lines of yolo_summary
    impression_text = "AI-generated impression. Correlate with clinical assessment and consult a specialist."
    if yolo_summary:
        # Get first meaningful paragraph (skip headers and get substantive content)
        lines = [ln.strip() for ln in yolo_summary.splitlines() if ln.strip() and not ln.strip().startswith('#')]
        if lines:
            # Take first 2-3 sentences as impression
            first_paragraph = lines[0]
            if len(first_paragraph) < 100 and len(lines) > 1:
                first_paragraph += " " + lines[1]
            impression_text = first_paragraph

    pdf.set_font(base_font, '', 11)
    pdf.multi_cell(0, 6, impression_text)
    pdf.ln(6)

    pdf.set_font(base_font, "B", 11)
    pdf.cell(0, 6, "Suggested Next Steps:", ln=True)
    pdf.set_font(base_font, "", 11)
    pdf.multi_cell(0, 6, "- Specialist consultation as indicated\n- Relevant investigations (ECG, Echo, labs)\n- Lifestyle and medication review\n- Follow-up imaging where required")

    # Footer
    pdf.set_y(-30)
    pdf.set_font(base_font, "I", 9)
    pdf.set_text_color(100, 100, 100)
    pdf.cell(0, 5, "For clinical use only. Verified under HealthyScan Clinical AI System.", ln=True, align="C")
    pdf.ln(2)
    pdf.set_font(base_font, "", 8)
    pdf.cell(0, 5, f"Report generated on: {datetime.now().strftime('%d %b %Y %H:%M:%S')}", ln=True, align="C")
    pdf.set_text_color(0, 0, 0)

    # Produce bytes robustly (handles multiple fpdf versions)
    output = pdf.output(dest='S')
    if isinstance(output, bytearray):
        return bytes(output)
    return output

# ------------------- Main Analysis -------------------
yolo_summary_text = ""
ehr_summary_text = ""

if uploaded_image:
    temp_path = "temp_image.jpg"
    try:
        # ensure we read from start and convert to RGB to avoid mode issues
        uploaded_image.seek(0)
        img = Image.open(uploaded_image).convert("RGB")
        img.save(temp_path)
    except Exception as e:
        st.error(f"Failed to save uploaded image: {e}")
        temp_path = None

    if temp_path and yolo_model:
        # Use columns for compact layout display
        col1, col2 = st.columns([1, 1])

        # ---------------- YOLO Detection ----------------
        st.markdown("## 🔬 YOLO Detection Results")
        try:
            results = yolo_model.predict(source=temp_path, conf=0.3)
        except Exception as e:
            st.error(f"YOLO prediction failed: {e}")
            results = None

        detected_yolo = {}
        annotated_img = None

        if results:
            result = results[0]
            if getattr(result, "boxes", None) is not None and len(result.boxes) > 0:
                try:
                    classes = result.boxes.cls.cpu().numpy().astype(int)
                    scores = result.boxes.conf.cpu().numpy()
                except Exception:
                    # If result boxes are in different format, try attributes directly
                    classes = getattr(result.boxes, "cls", [])
                    scores = getattr(result.boxes, "conf", [])
                for cls, score in zip(classes, scores):
                    disease_name = yolo_model.names[int(cls)]
                    detected_yolo[disease_name] = float(score)

                # Annotated Image
                try:
                    annotated_img = result.plot()
                except Exception:
                    annotated_img = None

                if annotated_img is not None:
                    with col1:
                        st.image(annotated_img, caption="Detected Regions", use_column_width=True)

                # Top Detected Disease
                top_disease = max(detected_yolo.items(), key=lambda x: x[1])
                disease_name, confidence = top_disease
                st.success(f"Top Detected Disease: {disease_name} ({confidence*100:.2f}% confidence)")

                # AI Summary
                with col2:
                    st.markdown(f"#### AI Medical Analysis for {disease_name}")
                    yolo_summary_text = ai_analyzer_query(wiki_names.get(disease_name, disease_name), option)
                    st.markdown(yolo_summary_text)

                # All detected diseases (Plotly visualization)
                st.markdown("### All Detected Diseases Confidence Levels")
                fig = go.Figure(go.Bar(
                    x=[v * 100 for v in detected_yolo.values()],
                    y=list(detected_yolo.keys()),
                    orientation='h',
                    text=[f"{v * 100:.2f}%" for v in detected_yolo.values()],
                    textposition='auto'
                ))
                fig.update_layout(title="YOLO Detection Confidence (%)", yaxis={'autorange': 'reversed'})
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No disease detected in the image.")
        else:
            st.warning("YOLO model did not return any results or model failed to load.")

        # ---------------- EHR Analysis ----------------
        if use_ehr and uploaded_csv and ehr_model:
            st.markdown("## 🧪 Secondary Data Analysis: EHR CSV")
            try:
                # make sure uploader buffer is read from start
                uploaded_csv.seek(0)
                ehr_features = process_ehr_csv(ehr_model, uploaded_csv)
                fusion_results, _, _, _ = multimodal_predict(
                    yolo_model, ehr_model, temp_path, ehr_features, alpha_weight
                )
                if fusion_results:
                    ehr_summary_text = "\n".join([f"{k}: {v:.4f}" for k, v in fusion_results.items()])
                    st.markdown(ehr_summary_text)
            except Exception as e:
                st.error(f"EHR processing error: {e}")

        # remove temp image safely
        try:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)
        except Exception:
            pass

        # ---------------- Download PDF ----------------
        if yolo_summary_text or ehr_summary_text:
            try:
                pdf_file = generate_pdf(yolo_summary_text, ehr_summary_text)
                # ensure it's bytes before passing to streamlit
                if isinstance(pdf_file, (bytearray,)):
                    pdf_file = bytes(pdf_file)
                st.download_button(
                    label="📄 Download Full Medical Report as PDF",
                    data=pdf_file,
                    file_name="HealthyScan_Medical_Report.pdf",
                    mime="application/pdf"
                )
            except Exception as e:
                st.error(f"Failed to generate PDF: {e}")
    else:
        if not yolo_model:
            st.error("YOLO model not available. Please check model path and load.")
else:
    st.info("Upload a medical image to start YOLO detection.")
