
import io
import os
from datetime import datetime
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "trained_model.h5"
HOME_IMAGE = BASE_DIR / "Leaf-spot.jpg"

DEFAULT_IMG_SIZE = (128, 128)
LOW_CONFIDENCE = 60.0
TOP_K = 3

MODEL_STATS = {
    "classes": "38",
    "images": "87K+",
    "accuracy": "97%+",
    "model": "CNN",
}

st.set_page_config(
    page_title="AI Plant Disease Recognition",
    page_icon="🌿",
    layout="wide",
)

# ============================================================
# GREEN AND WHITE THEME
# ============================================================

st.markdown(
    """
<style>

/* Main background */
[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #E8F5E9, #F1F8E9, #FFFFFF);
    color: #173B25;
}

/* Main text */
[data-testid="stAppViewContainer"] h1,
[data-testid="stAppViewContainer"] h2,
[data-testid="stAppViewContainer"] h3,
[data-testid="stAppViewContainer"] h4,
[data-testid="stAppViewContainer"] p,
[data-testid="stAppViewContainer"] label,
[data-testid="stAppViewContainer"] li {
    color: #173B25;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #14532D, #1B5E20);
}

section[data-testid="stSidebar"] * {
    color: #FFFFFF;
}

/* Expander cards */
[data-testid="stExpander"] {
    background: #FFFFFF;
    border: 2px solid #81C784;
    border-radius: 14px;
    box-shadow: 0 4px 12px rgba(27, 94, 32, 0.12);
    margin-bottom: 14px;
    overflow: hidden;
}

[data-testid="stExpander"] summary {
    background: #C8E6C9;
    padding: 14px;
    color: #14532D !important;
    font-weight: 700;
}

[data-testid="stExpander"] summary p {
    color: #14532D !important;
}

[data-testid="stExpander"] [data-testid="stMarkdownContainer"] p,
[data-testid="stExpander"] [data-testid="stMarkdownContainer"] li {
    color: #173B25 !important;
    line-height: 1.7;
}

/* Dashboard metrics */
[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #A5D6A7;
    padding: 16px;
    border-radius: 12px;
    box-shadow: 0 3px 10px rgba(27, 94, 32, 0.08);
}

/* Buttons */
.stButton > button,
.stDownloadButton > button {
    background: #2E7D32;
    color: #FFFFFF !important;
    border: none;
    border-radius: 10px;
    height: 48px;
    font-weight: bold;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background: #14532D;
    color: #FFFFFF !important;
}

/* Main title */
.main-title {
    text-align: center;
    font-size: 42px;
    font-weight: 800;
    color: #1B5E20 !important;
    margin-bottom: 5px;
}

.sub-title {
    text-align: center;
    font-size: 20px;
    color: #386641 !important;
    margin-bottom: 25px;
}

/* Introduction message */
.intro-message {
    background: #C8E6C9;
    border-left: 7px solid #1B5E20;
    border-radius: 12px;
    padding: 20px;
    margin: 15px 0;
    color: #123D20 !important;
    font-size: 19px;
    font-weight: 700;
    line-height: 1.6;
    text-align: center;
}

/* UPLOAD IMAGE BOX */
[data-testid="stFileUploader"] {
    background: #FFFFFF;
    border: 2px solid #81C784;
    border-radius: 14px;
    padding: 15px;
}

/* Upload text */
[data-testid="stFileUploader"] label,
[data-testid="stFileUploader"] label p,
[data-testid="stFileUploader"] section,
[data-testid="stFileUploader"] section span,
[data-testid="stFileUploader"] small {
    color: #14532D !important;
    font-weight: 700 !important;
}

/* Browse files button */
[data-testid="stFileUploader"] button {
    background: #2E7D32 !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: bold !important;
}

/* Drag and drop text */
[data-testid="stFileUploaderDropzoneInstructions"] span {
    color: #14532D !important;
    font-weight: 700 !important;
}

/* Camera input */
[data-testid="stCameraInput"] label {
    color: #14532D !important;
    font-weight: bold !important;
}

/* Prediction result */
.result-card {
    background: white;
    color: #173B25;
    padding: 22px;
    border-radius: 15px;
    box-shadow: 0 4px 15px rgba(0,0,0,.15);
    text-align: center;
    border-left: 10px solid #2E7D32;
}

.result-card.sick {
    border-left-color: #C62828;
}

.result-card h2,
.result-card h3,
.result-card h4,
.result-card p {
    color: #173B25;
    margin: 4px 0;
}

/* Status badges */
.badge {
    display: inline-block;
    padding: 5px 14px;
    border-radius: 20px;
    font-weight: bold;
    color: white;
    font-size: 15px;
}

.badge.ok {
    background: #2E7D32;
}

.badge.bad {
    background: #C62828;
}

/* Footer */
.footer {
    text-align: center;
    padding: 20px;
    color: #386641;
    font-size: 16px;
}

</style>
""",
    unsafe_allow_html=True,
)

# ============================================================
# CLASS NAMES
# Keep the same order used during model training.
# ============================================================

CLASS_NAMES = [
    "Apple___Apple_scab",
    "Apple___Black_rot",
    "Apple___Cedar_apple_rust",
    "Apple___healthy",
    "Blueberry___healthy",
    "Cherry_(including_sour)___Powdery_mildew",
    "Cherry_(including_sour)___healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight",
    "Corn_(maize)___healthy",
    "Grape___Black_rot",
    "Grape___Esca_(Black_Measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "Grape___healthy",
    "Orange___Haunglongbing_(Citrus_greening)",
    "Peach___Bacterial_spot",
    "Peach___healthy",
    "Pepper,_bell___Bacterial_spot",
    "Pepper,_bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Raspberry___healthy",
    "Soybean___healthy",
    "Squash___Powdery_mildew",
    "Strawberry___Leaf_scorch",
    "Strawberry___healthy",
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
]

# ============================================================
# DISEASE INFORMATION
# ============================================================

DISEASE_INFO = {
    "Apple___Apple_scab": (
        "Fungus (Venturia inaequalis) that thrives in cool, wet spring weather.",
        "Apply protectant fungicides from bud break; remove badly infected leaves.",
        "Rake fallen leaves, prune for airflow, and plant resistant varieties.",
    ),
    "Apple___Black_rot": (
        "Fungus (Botryosphaeria obtusa) that survives in cankers and mummified fruit.",
        "Prune out cankers and dead wood; apply labelled fungicides when appropriate.",
        "Remove mummified fruit, keep trees healthy, and sanitize pruning tools.",
    ),
    "Apple___Cedar_apple_rust": (
        "Fungus (Gymnosporangium juniperi-virginianae) needing apple and cedar/juniper hosts.",
        "Apply labelled fungicides at the recommended growth stages.",
        "Choose resistant apple varieties and manage nearby host plants where practical.",
    ),
    "Cherry_(including_sour)___Powdery_mildew": (
        "Fungus (Podosphaera clandestina) producing white powdery growth on leaves.",
        "Use a labelled fungicide when appropriate.",
        "Prune for airflow and avoid excessive nitrogen.",
    ),
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": (
        "Fungus favoured by warm, humid weather and corn residue.",
        "A suitable foliar fungicide may help in severe cases.",
        "Rotate crops, manage residue, and use resistant hybrids.",
    ),
    "Corn_(maize)___Common_rust_": (
        "Fungus (Puccinia sorghi) spread by wind-borne spores.",
        "Use a labelled fungicide if infection is early and severe.",
        "Plant resistant hybrids.",
    ),
    "Corn_(maize)___Northern_Leaf_Blight": (
        "Fungus (Exserohilum turcicum) causing long leaf lesions.",
        "A suitable foliar fungicide may help in severe cases.",
        "Use resistant hybrids, rotate crops, and manage residue.",
    ),
    "Grape___Black_rot": (
        "Fungus (Guignardia bidwellii) that overwinters in mummified berries.",
        "Apply a suitable labelled fungicide when recommended.",
        "Remove mummified berries and improve canopy airflow.",
    ),
    "Grape___Esca_(Black_Measles)": (
        "A complex of wood-rot fungi entering through pruning wounds.",
        "Remove severely affected vines or infected wood as appropriate.",
        "Prune in dry weather and sanitize tools.",
    ),
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": (
        "Fungal disease causing dark leaf spots in humid conditions.",
        "Use appropriate labelled fungicides when necessary.",
        "Improve airflow and remove fallen infected leaves.",
    ),
    "Orange___Haunglongbing_(Citrus_greening)": (
        "Bacterial disease spread by the Asian citrus psyllid.",
        "There is no cure; seek advice from local agriculture authorities.",
        "Control psyllids and use certified disease-free planting material.",
    ),
    "Peach___Bacterial_spot": (
        "Bacterium (Xanthomonas arboricola pv. pruni) spread by rain and wind.",
        "Use only locally approved treatments according to their labels.",
        "Plant tolerant varieties and avoid overhead irrigation.",
    ),
    "Pepper,_bell___Bacterial_spot": (
        "Bacterial disease carried on seed and plant debris.",
        "Remove badly affected plants and follow local agricultural advice.",
        "Use certified seed, rotate crops, and avoid working in wet fields.",
    ),
    "Potato___Early_blight": (
        "Fungus (Alternaria solani) common on stressed or older plants.",
        "Use an appropriate labelled fungicide when necessary.",
        "Rotate crops and remove infected plant debris.",
    ),
    "Potato___Late_blight": (
        "Oomycete (Phytophthora infestans) that spreads rapidly in cool, wet weather.",
        "Remove infected plants and seek prompt local agricultural advice.",
        "Use certified seed tubers and manage volunteer plants.",
    ),
    "Squash___Powdery_mildew": (
        "Fungus (Podosphaera xanthii) forming white powder on leaves.",
        "Use a suitable labelled treatment if needed.",
        "Give plants space and avoid overhead watering.",
    ),
    "Strawberry___Leaf_scorch": (
        "Fungus (Diplocarpon earlianum) causing spots that merge and scorch leaves.",
        "Remove infected leaves and seek local advice if severe.",
        "Use resistant varieties and avoid overhead watering.",
    ),
    "Tomato___Bacterial_spot": (
        "Bacterial disease spread by splashing water and contaminated seed.",
        "Use only locally approved treatments.",
        "Use clean seed, rotate crops, and avoid wetting foliage.",
    ),
    "Tomato___Early_blight": (
        "Fungus (Alternaria solani) producing concentric-ring leaf spots.",
        "Remove infected lower leaves and use an appropriate labelled fungicide.",
        "Mulch, rotate crops, and avoid overhead watering.",
    ),
    "Tomato___Late_blight": (
        "Oomycete (Phytophthora infestans) that spreads rapidly in cool, wet weather.",
        "Remove infected plants and seek prompt local agricultural advice.",
        "Use resistant varieties and ensure good airflow.",
    ),
    "Tomato___Leaf_Mold": (
        "Fungus (Passalora fulva) favoured by high humidity.",
        "Improve ventilation and use an appropriate labelled treatment if needed.",
        "Reduce humidity and use resistant varieties.",
    ),
    "Tomato___Septoria_leaf_spot": (
        "Fungus (Septoria lycopersici) producing many small circular spots.",
        "Remove infected lower leaves and use a suitable labelled fungicide if needed.",
        "Mulch, rotate crops, and clean up infected debris.",
    ),
    "Tomato___Spider_mites Two-spotted_spider_mite": (
        "Tiny mites (Tetranychus urticae) that thrive in hot, dry conditions.",
        "Use suitable labelled mite-control products when necessary.",
        "Keep plants healthy and encourage natural predators.",
    ),
    "Tomato___Target_Spot": (
        "Fungus (Corynespora cassiicola) causing brown spots with rings.",
        "Use appropriate labelled fungicides when necessary.",
        "Improve airflow and rotate crops.",
    ),
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": (
        "Viral disease transmitted by whiteflies.",
        "There is no cure; remove infected plants and manage whiteflies.",
        "Use resistant varieties and suitable insect protection.",
    ),
    "Tomato___Tomato_mosaic_virus": (
        "Virus spread by contact, contaminated tools, hands, and seed.",
        "There is no cure; remove infected plants.",
        "Sanitize tools, wash hands, and use clean seed.",
    ),
}

# ============================================================
# HELPER FUNCTIONS
# ============================================================

def parse_class(name):
    plant, condition = name.split("___")
    plant = plant.replace("_", " ").strip()
    condition = condition.replace("_", " ").strip()
    return plant, condition, condition.lower() == "healthy"


@st.cache_resource(show_spinner="Loading AI model...")
def load_model():
    if not MODEL_PATH.exists():
        return None

    return tf.keras.models.load_model(
        str(MODEL_PATH),
        compile=False
    )


def get_input_size(model):
    try:
        h, w = model.input_shape[1:3]
        if h and w:
            return int(w), int(h)
    except Exception:
        pass

    return DEFAULT_IMG_SIZE


def predict(model, pil_image):
    img = ImageOps.exif_transpose(pil_image).convert("RGB")
    img.thumbnail((1024, 1024))
    img = img.resize(get_input_size(model))

    arr = np.expand_dims(
        np.array(img, dtype=np.float32),
        axis=0
    )

    probs = model(arr, training=False).numpy()[0]
    top_idx = np.argsort(probs)[::-1][:TOP_K]

    return [
        (int(i), float(probs[i]) * 100)
        for i in top_idx
    ]


def save_history(plant, condition, confidence):
    st.session_state.history.append({
        "Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Plant": plant,
        "Condition": condition,
        "Confidence (%)": round(confidence, 2),
    })


if "history" not in st.session_state:
    st.session_state.history = []

# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("🌿 Dashboard")

page = st.sidebar.radio(
    "Navigation",
    [
        "🏠 Home",
        "ℹ️ About",
        "🔍 Disease Recognition",
        "📜 History",
    ],
)

st.sidebar.markdown("---")

st.sidebar.caption(
    f"Predictions this session: {len(st.session_state.history)}"
)

# ============================================================
# HOME PAGE
# ============================================================

if page == "🏠 Home":

    st.markdown(
        """
        <div class="main-title">
            🌿 AI Plant Disease Recognition
        </div>
        <div class="sub-title">
            Deep Learning Based Crop Health Analysis
        </div>
        """,
        unsafe_allow_html=True,
    )

    if HOME_IMAGE.exists():
        col1, col2, col3 = st.columns([1,3,1])
        with col2:
         st.image(str(HOME_IMAGE), width="stretch")
    else:
        st.warning(f"Home image not found: {HOME_IMAGE}")

    st.markdown("## 📊 Project Dashboard")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Disease Classes", MODEL_STATS["classes"])
    c2.metric("Training Images", MODEL_STATS["images"])
    c3.metric("Accuracy", MODEL_STATS["accuracy"])
    c4.metric("Model", MODEL_STATS["model"])

    st.markdown("---")

    st.markdown(
        """
        <div class="intro-message">
            🌱 Upload or capture a plant leaf image and the AI model
            will identify potential diseases within seconds.
        </div>
        """,
        unsafe_allow_html=True,
    )

    left, right = st.columns(2)

    with left:
        with st.expander("📖 How It Works", expanded=True):
            st.markdown(
                """
                **Step 1 — Upload Image**

                Upload or capture a clear photograph of a plant leaf.

                **Step 2 — Image Processing**

                The image is resized and converted into the required format.

                **Step 3 — AI Analysis**

                The CNN deep learning model analyses the leaf image.

                **Step 4 — Disease Prediction**

                The model displays the most likely disease and confidence score.

                **Step 5 — Results and Guidance**

                You receive general information about the disease,
                its possible cause, treatment, and prevention.
                """
            )

    with right:
        with st.expander("📸 Tips for Best Results", expanded=True):
            st.markdown(
                """
                **Good lighting**

                Take photos in natural light.

                **Clear image**

                Keep the leaf in focus.

                **Single leaf**

                Photograph one leaf at a time.

                **Plain background**

                Avoid busy backgrounds.

                **Correct angle**

                Capture the affected portion of the leaf clearly.

                **Avoid blur**

                Keep your camera steady while taking the picture.
                """
            )

    with st.expander("🌾 Supported Crops", expanded=True):
        crops = sorted({
            parse_class(c)[0]
            for c in CLASS_NAMES
        })

        st.write(", ".join(crops))

# ============================================================
# ABOUT PAGE
# ============================================================

elif page == "ℹ️ About":

    st.title("ℹ️ About Project")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(
            """
            ### 🌱 Dataset

            - PlantVillage dataset
            - 87,000+ RGB leaf images
            - 38 classes across 14 crops

            ### 🎯 Objective

            Help farmers and researchers identify crop diseases
            using artificial intelligence.
            """
        )

    with col2:
        st.markdown(
            """
            ### 💻 Technologies

            - Python
            - TensorFlow / Keras
            - NumPy
            - Pandas
            - Pillow
            - Streamlit

            ### ⚠️ Limitations

            - Real-field images may reduce prediction accuracy.
            - The model recognises only its trained classes.
            - Results are a screening aid, not a replacement
              for an agricultural expert.
            """
        )

# ============================================================
# DISEASE RECOGNITION PAGE
# ============================================================

elif page == "🔍 Disease Recognition":

    st.title("🔍 Disease Recognition")

    model = load_model()

    if model is None:
        st.error(
            f"Model file {MODEL_PATH.name} not found. "
            "Place it in the same folder as this script."
        )
        st.stop()

    source = st.radio(
        "Choose input method",
        ["📁 Upload image", "📷 Use camera"],
        horizontal=True,
    )

    if source == "📁 Upload image":

        st.markdown(
            """
            <h3 style="color:#14532D; font-weight:800;">
                🌿 Upload Your Plant Leaf Image
            </h3>
            <p style="color:#386641; font-size:16px; font-weight:600;">
                Choose a clear picture of a plant leaf for disease analysis.
            </p>
            """,
            unsafe_allow_html=True,
        )

        file = st.file_uploader(
            "Choose a clear plant leaf picture",
            type=["jpg", "jpeg", "png", "webp"],
            label_visibility="visible",
        )

    else:

        st.markdown(
            """
            <h3 style="color:#14532D; font-weight:800;">
                📷 Capture Your Plant Leaf Image
            </h3>
            <p style="color:#386641; font-size:16px; font-weight:600;">
                Position the leaf clearly in front of your camera.
            </p>
            """,
            unsafe_allow_html=True,
        )

        file = st.camera_input("Take a photo of the leaf")

    if file is not None:

        try:
            image = Image.open(file)
            image.load()

        except Exception:
            st.error(
                "Could not read this image. Please try another file."
            )
            st.stop()

        col1, col2 = st.columns(2)

        with col1:
            st.image(
                image,
                caption="Plant Image",
                width="stretch",
            )

        with col2:

            st.info("Click the button below to analyse the image.")

            if st.button("🌱 Predict Disease"):

                with st.spinner("Analysing image..."):
                    results = predict(model, image)

                best_idx, confidence = results[0]

                class_id = CLASS_NAMES[best_idx]

                plant, condition, healthy = parse_class(class_id)

                save_history(plant, condition, confidence)

                css_class = "" if healthy else "sick"

                badge = (
                    '<span class="badge ok">✅ Healthy</span>'
                    if healthy
                    else '<span class="badge bad">⚠️ Disease Detected</span>'
                )

                st.markdown(
                    f"""
                    <div class="result-card {css_class}">
                        <h2>🌱 Prediction Result</h2>
                        {badge}
                        <h3>{plant}</h3>
                        <h3>{condition}</h3>
                        <h4>Confidence: {confidence:.2f}%</h4>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                st.write("")

                st.progress(
                    min(int(confidence), 100)
                )

                if confidence < LOW_CONFIDENCE:

                    st.warning(
                        "Low confidence. Try a clearer, closer photo "
                        "of a single leaf, or consult an agricultural expert."
                    )

                elif healthy:

                    st.success("The plant looks healthy. 🎉")
                    st.balloons()

                st.markdown("#### Top Predictions")

                for idx, conf in results:

                    p, c, _ = parse_class(CLASS_NAMES[idx])

                    st.write(f"**{p} — {c}**")

                    st.progress(
                        min(int(conf), 100),
                        text=f"{conf:.2f}%",
                    )

                if not healthy:

                    info = DISEASE_INFO.get(class_id)

                    if info:

                        st.markdown("---")
                        st.markdown("### 🩺 About This Disease")

                        cause, treatment, prevention = info

                        with st.expander("🔬 Cause", expanded=True):
                            st.write(cause)

                        with st.expander("💊 Treatment", expanded=True):
                            st.write(treatment)

                        with st.expander("🛡️ Prevention", expanded=True):
                            st.write(prevention)

                        st.caption(
                            "General guidance only. Follow product labels "
                            "and local agricultural advice before applying treatments."
                        )

                report = (
                    "AI PLANT DISEASE REPORT\n"
                    f"Date: {datetime.now():%Y-%m-%d %H:%M:%S}\n"
                    f"Plant: {plant}\n"
                    f"Condition: {condition}\n"
                    f"Confidence: {confidence:.2f}%\n"
                    f"Status: {'Healthy' if healthy else 'Disease detected'}\n"
                )

                st.download_button(
                    "📄 Download Report",
                    data=report,
                    file_name="plant_report.txt",
                    mime="text/plain",
                )

# ============================================================
# HISTORY PAGE
# ============================================================

elif page == "📜 History":

    st.title("📜 Prediction History")

    if not st.session_state.history:

        st.info(
            "No predictions yet. Go to Disease Recognition to start."
        )

    else:

        df = pd.DataFrame(st.session_state.history)

        st.dataframe(
            df,
            width="stretch",
            hide_index=True,
        )

        c1, c2 = st.columns(2)

        with c1:

            buf = io.StringIO()

            df.to_csv(buf, index=False)

            st.download_button(
                "⬇️ Download CSV",
                data=buf.getvalue(),
                file_name="prediction_history.csv",
                mime="text/csv",
            )

        with c2:

            if st.button("🗑️ Clear History"):

                st.session_state.history = []
                st.rerun()

# ============================================================
# FOOTER
# ============================================================

st.markdown("---")

st.markdown(
    """
    <div class="footer">
        🌿 Developed with TensorFlow, Keras & Streamlit
        <br>
        AI Plant Disease Recognition Project
    </div>
    """,
    unsafe_allow_html=True,
)
