import os
import io
import numpy as np
from PIL import Image
import streamlit as st

CLASS_NAMES = ["buildings", "forest", "glacier", "mountain", "sea", "street"]
IMAGE_SIZE  = (150, 150)

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title = "Intel Scene Classifier",
    page_icon  = "🏔️",
    layout     = "centered",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0b0f0e; }
    .stApp { background-color: #0b0f0e; color: #e8f0ec; }
    .result-box {
        background: #131918;
        border: 1px solid rgba(0,229,160,0.3);
        border-radius: 12px;
        padding: 20px 24px;
        margin-top: 16px;
    }
    .class-label {
        font-size: 2rem;
        font-weight: 800;
        color: #00e5a0;
    }
    .confidence {
        font-size: 1rem;
        color: #6b7b76;
    }
</style>
""", unsafe_allow_html=True)

# ── Model loaders (cached — chargé une seule fois) ────────────────────────────
@st.cache_resource
def load_pytorch_model():
    import torch
    from models.cnn import IntelCNN
    path = "KhadidiatouBOP_model.pth"
    if not os.path.exists(path):
        st.error(f"Fichier introuvable : {path}")
        return None
    model = IntelCNN(num_classes=6)
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()
    return model

@st.cache_resource
def load_tensorflow_model():
    import tensorflow as tf
    path = "KhadidiatouBOP_model.keras"
    if not os.path.exists(path):
        st.error(f"Fichier introuvable : {path}")
        return None
    return tf.keras.models.load_model(path)

# ── Preprocessing ─────────────────────────────────────────────────────────────
def preprocess_pytorch(img: Image.Image):
    import torch
    from torchvision import transforms
    pipeline = transforms.Compose([
        transforms.Resize(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])
    return pipeline(img.convert("RGB")).unsqueeze(0)   # (1, 3, 150, 150)

def preprocess_tensorflow(img: Image.Image) -> np.ndarray:
    img = img.resize(IMAGE_SIZE).convert("RGB")
    arr = np.array(img, dtype="float32") / 255.0
    return arr[np.newaxis, ...]                         # (1, 150, 150, 3)

# ── Inference ─────────────────────────────────────────────────────────────────
def predict(model_name: str, img: Image.Image) -> np.ndarray:
    if model_name == "PyTorch CNN":
        import torch
        model = load_pytorch_model()
        x     = preprocess_pytorch(img)
        with torch.no_grad():
            probs = torch.softmax(model(x), dim=1)[0].numpy()

    else:  # TensorFlow CNN
        model = load_tensorflow_model()
        x     = preprocess_tensorflow(img)
        probs = model.predict(x, verbose=0)[0]

    return probs

# ══════════════════════════════════════════════════════════════════════════════
# UI
# ══════════════════════════════════════════════════════════════════════════════

st.title("🏔️ Intel Scene Classifier")
st.caption("Upload a scene image — the model identifies which of the 6 classes it belongs to.")
st.markdown("---")

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")
    model_name = st.selectbox(
        "Select model",
        ["PyTorch CNN", "TensorFlow CNN"],
        help="Both models share the same 4-block CNN architecture."
    )
    st.markdown("---")
    st.markdown("**Classes**")
    for cls in CLASS_NAMES:
        st.markdown(f"• {cls}")
    st.markdown("---")
    st.caption("Model files must be in the project root.")

# ── Main — upload ─────────────────────────────────────────────────────────────
uploaded = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png", "webp"],
    label_visibility="collapsed",
)

if uploaded is not None:
    img = Image.open(io.BytesIO(uploaded.read()))

    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.image(img, caption="Uploaded image", use_container_width=True)

    with col2:
        with st.spinner(f"Running {model_name}..."):
            try:
                probs      = predict(model_name, img)
                pred_idx   = int(np.argmax(probs))
                pred_class = CLASS_NAMES[pred_idx]
                confidence = probs[pred_idx] * 100

                # ── Result ────────────────────────────────────────────
                st.markdown(f"""
                <div class="result-box">
                    <div class="confidence">Predicted class</div>
                    <div class="class-label">{pred_class}</div>
                    <div class="confidence">Confidence : <strong style="color:#e8f0ec">{confidence:.1f}%</strong></div>
                </div>
                """, unsafe_allow_html=True)

                # ── Probability bars ──────────────────────────────────
                st.markdown("#### All probabilities")
                sorted_probs = sorted(
                    zip(CLASS_NAMES, probs),
                    key=lambda x: x[1],
                    reverse=True
                )
                for cls, prob in sorted_probs:
                    pct = prob * 100
                    st.markdown(f"`{cls:<12}`")
                    st.progress(float(prob), text=f"{pct:.1f}%")

            except Exception as e:
                st.error(f"Prediction error: {e}")

else:
    st.info("👆 Upload an image above to classify it.")