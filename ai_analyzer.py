import streamlit as st
from PIL import Image
import os
import plotly.graph_objects as go
import pytesseract
from langchain.chat_models import ChatOpenAI
from langchain.schema import SystemMessage
from multimodal_model import load_yolo_model, load_ehr_model, multimodal_predict, process_ehr_csv

# ------------------- Streamlit Configuration -------------------
st.set_page_config(page_title="HealthyScan: AI-Powered Diagnosis", layout="wide")
st.markdown("""
    <div style="display: flex; justify-content: center;">
        <img src="https://www.freepnglogos.com/uploads/medicine-logo-png-1.png" alt="Logo" width="100">
    </div>
""", unsafe_allow_html=True)
st.markdown("<h1 style='text-align: center;'>🩺 HealthyScan: AI-Powered Diagnosis</h1>", unsafe_allow_html=True)
st.markdown("<h3 style='text-align: center;'>Your Personal AI Medical Assistant</h3>", unsafe_allow_html=True)

# ------------------- Sidebar -------------------
st.sidebar.header("⚙️ Options & Input Selection")
use_csv = st.sidebar.checkbox("Use EHR CSV (Secondary Data)")
alpha_weight = st.sidebar.slider("YOLO vs EHR Weight", 0.0, 1.0, 0.8)

# ------------------- File Upload -------------------
uploaded_image = st.file_uploader("📸 Upload Medical Image (Primary)", type=["jpg", "jpeg", "png"])
uploaded_csv = st.file_uploader("📄 Upload EHR CSV (Optional)", type=["csv"]) if use_csv else None

# ------------------- Language Option -------------------
st.markdown("<h3 style='text-align: center;'>Preferred Language for AI Analysis</h3>", unsafe_allow_html=True)
option = st.selectbox('', ('English', 'Hindi', 'Nepali'))

# ------------------- Load Models -------------------
yolo_model = load_yolo_model("C:/Users/rajab/OneDrive/Desktop/Multi_Disease_Detection/yolo_medical.pt")
ehr_model = load_ehr_model("C:/Users/rajab/OneDrive/Desktop/Multi_Disease_Detection/ehr_risk_prediction_model.pkl") if use_csv else None

# ------------------- Mapping for YOLO -------------------
wiki_names = {
    "RPDA": "Right pulmonary artery dilatation",
    "eRPDA": "Pulmonary artery enlargement",
    "cardiomegaly": "Enlarged heart",
    "hilar enlargement": "Hilar lymphadenopathy",
    "normal hilar": "Normal hilum",
    "normal size heart": "Normal heart"
}

# ------------------- AI Analyzer (Integrated) -------------------
def web_writer(a):
    format_of_data = ".txt"
    file_name = a + format_of_data
    with open(file_name, 'r') as f:
        var = f.read()
    return var

example = web_writer("example")

# Replace with your own API key
key = st.secrets.get("openai_api_key", "YOUR_API_KEY_HERE")
chatllm = ChatOpenAI(openai_api_key=key, temperature=0.8, model='gpt-4o-mini')

def ai_analyzer_query(inp, lang):
    """Call AI to analyze medicine/disease details."""
    response = chatllm([
        SystemMessage(
            content=f"Act as a professional pharmacist with 30 years of experience and tell all the details about {inp}. "
                    f"If it is a medicine, describe its uses, side effects, and precautions in {lang} language. "
                    f"If it is a disease, list possible medicines, treatments, and home care suggestions in {lang} language. "
                    f"Use the following example as a guide for structure:\n{example}"
        ),
    ])
    return response.content

def extract_text_from_image(image_data):
    return pytesseract.image_to_string(image_data)

# ------------------- YOLO + AI Analyzer -------------------
if uploaded_image:
    temp_path = "temp_image.jpg"
    Image.open(uploaded_image).save(temp_path)

    st.image(uploaded_image, caption="Uploaded X-ray", use_column_width=True)

    st.markdown("## 🔬 YOLO Detection Results")
    results = yolo_model.predict(source=temp_path, conf=0.3)

    detected_yolo = {}
    annotated_img = None
    if results:
        result = results[0]
        if result.boxes is not None and len(result.boxes) > 0:
            classes = result.boxes.cls.cpu().numpy().astype(int)
            scores = result.boxes.conf.cpu().numpy()
            for cls, score in zip(classes, scores):
                disease_name = yolo_model.names[cls]
                detected_yolo[disease_name] = round(score, 4)

            # Annotated Image
            annotated_img = result.plot()
            st.image(annotated_img, caption="Detected Regions", use_column_width=True)

            # Top Detected Disease
            top_disease = max(detected_yolo.items(), key=lambda x: x[1])
            disease_name, confidence = top_disease
            st.success(f"**Top Detected Disease:** {disease_name} ({confidence*100:.2f}% confidence)")

            # AI Summary for the detected disease
            st.markdown(f"#### 💊 AI Medical Analysis for {disease_name}")
            with st.spinner("Analyzing using AI Pharmacist..."):
                ai_summary = ai_analyzer_query(wiki_names.get(disease_name, disease_name), option)
            st.info(ai_summary)

            # All detected diseases (Plotly visualization)
            st.markdown("### 📊 All Detected Diseases Confidence Levels")
            fig = go.Figure(go.Bar(
                x=[v * 100 for v in detected_yolo.values()],
                y=list(detected_yolo.keys()),
                orientation='h',
                text=[f"{v * 100:.2f}%" for v in detected_yolo.values()],
                textposition='auto',
                marker_color='lightskyblue'
            ))
            fig.update_layout(title="YOLO Detection Confidence (%)", yaxis={'autorange': 'reversed'})
            st.plotly_chart(fig, use_container_width=True)

        else:
            st.info("No disease detected in the image.")
    else:
        st.warning("YOLO model did not return any results.")

    # Optional EHR Analysis
    if use_csv and uploaded_csv and ehr_model:
        st.markdown("## 🧪 EHR Data-Based Analysis (Optional)")
        ehr_features = process_ehr_csv(ehr_model, uploaded_csv)
        fusion_results, _, _, _ = multimodal_predict(
            yolo_model, ehr_model, temp_path, ehr_features, alpha_weight
        )
        if fusion_results:
            st.table({k: round(v, 4) for k, v in fusion_results.items()})

    os.remove(temp_path)
else:
    st.info("📥 Upload a medical image to start YOLO detection.")
