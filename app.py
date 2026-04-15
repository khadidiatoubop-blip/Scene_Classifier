"""
app.py  —  Flask backend
─────────────────────────
Sert la page web et expose l'API de prédiction.

Usage
─────
  pip install flask tensorflow torch torchvision pillow
  python app.py
  → http://localhost:5000
"""

import io
import os
import numpy as np
from PIL import Image
from flask import Flask, request, jsonify, send_from_directory

app = Flask(__name__, static_folder="static")

CLASS_NAMES = ["buildings", "forest", "glacier", "mountain", "sea", "street"]
IMAGE_SIZE  = (150, 150)

# Cache des modèles chargés
_models = {}

def load_model(model_name: str):
    if model_name in _models:
        return _models[model_name]

    if model_name == "tensorflow":
        import tensorflow as tf
        path = "KhadidiatouBOP_model.keras"
        if not os.path.exists(path):
            raise FileNotFoundError(f"Modèle TF introuvable : {path}")
        model = tf.keras.models.load_model(path)
        _models["tensorflow"] = ("tf", model)

    elif model_name == "pytorch":
        import torch
        import sys
        sys.path.insert(0, ".")
        from models.cnn import IntelCNN
        path = "KhadidiatouBOP_model.pth"
        if not os.path.exists(path):
            raise FileNotFoundError(f"Modèle PyTorch introuvable : {path}")
        m = IntelCNN(num_classes=6)
        m.load_state_dict(torch.load(path, map_location="cpu"))
        m.eval()
        _models["pytorch"] = ("pt", m)

    else:
        raise ValueError(f"Modèle inconnu : {model_name}")

    return _models[model_name]


def preprocess_tf(img: Image.Image) -> np.ndarray:
    img = img.resize(IMAGE_SIZE).convert("RGB")
    arr = np.array(img, dtype="float32") / 255.0
    return arr[np.newaxis, ...]   # (1, 150, 150, 3)


def preprocess_pt(img: Image.Image):
    import torch
    from torchvision import transforms
    tf_pipe = transforms.Compose([
        transforms.Resize(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])
    return tf_pipe(img.convert("RGB")).unsqueeze(0)   # (1, 3, 150, 150)


@app.route("/")
def index():
    return send_from_directory("static", "index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "Aucune image reçue"}), 400

    model_name = request.form.get("model", "pytorch")
    file       = request.files["image"]
    img        = Image.open(io.BytesIO(file.read()))

    try:
        kind, model = load_model(model_name)
    except FileNotFoundError as e:
        return jsonify({"error": str(e)}), 404

    if kind == "tf":
        x      = preprocess_tf(img)
        probs  = model.predict(x, verbose=0)[0]
    else:
        import torch
        x = preprocess_pt(img)
        with torch.no_grad():
            probs = torch.softmax(model(x), dim=1)[0].numpy()

    pred_idx   = int(np.argmax(probs))
    pred_class = CLASS_NAMES[pred_idx]
    confidence = float(probs[pred_idx]) * 100
    all_probs  = {cls: round(float(p) * 100, 2)
                  for cls, p in zip(CLASS_NAMES, probs)}

    return jsonify({
        "class":      pred_class,
        "confidence": round(confidence, 2),
        "all_probs":  all_probs,
    })


if __name__ == "__main__":
    os.makedirs("static", exist_ok=True)
    app.run(debug=True, port=5000)