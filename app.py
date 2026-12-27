import json
import os
import uuid
from pathlib import Path

import numpy as np
from flask import Flask, render_template, request
from PIL import Image
from tensorflow.keras.models import load_model

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "waste_model.keras"
LABELS_PATH = BASE_DIR / "labels.json"
UPLOAD_DIR = BASE_DIR / "static" / "uploads"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
IMG_SIZE = (224, 224)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB upload limit

# Load model and class labels once at startup
model = load_model(MODEL_PATH)

with open(LABELS_PATH, "r", encoding="utf-8") as f:
    labels = json.load(f)  # Expected: ["biodegradable", "non_biodegradable"]


def prepare_image(img: Image.Image) -> np.ndarray:
    # Matches image_dataset_from_directory + MobileNetV2 preprocessing inside the model
    rgb_img = img.convert("RGB").resize(IMG_SIZE)
    arr = np.asarray(rgb_img, dtype=np.float32)
    return np.expand_dims(arr, axis=0)


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    confidence = None
    raw_score = None
    image_url = None
    error = None

    if request.method == "POST":
        file = request.files.get("image")
        if not file or not file.filename:
            error = "Please select an image first."
        else:
            ext = Path(file.filename).suffix.lower()
            if ext not in ALLOWED_EXTENSIONS:
                error = "Unsupported format. Use PNG, JPG, JPEG, or WEBP."
            else:
                try:
                    img = Image.open(file.stream)
                    img.verify()

                    # Re-open after verify() to read pixel data cleanly
                    file.stream.seek(0)
                    img = Image.open(file.stream)

                    # Save preview for UI display (optional; delete if you want zero disk writes)
                    safe_name = f"{uuid.uuid4().hex}{ext}"
                    save_path = UPLOAD_DIR / safe_name
                    img.convert("RGB").save(save_path)
                    image_url = f"uploads/{safe_name}"

                    batch = prepare_image(img)
                    prob_non_bio = float(model.predict(batch, verbose=0)[0][0])
                    raw_score = round(prob_non_bio, 4)

                    if prob_non_bio >= 0.5:
                        result = labels[1] if len(labels) > 1 else "non_biodegradable"
                        confidence = round(prob_non_bio * 100, 2)
                    else:
                        result = labels[0] if len(labels) > 0 else "biodegradable"
                        confidence = round((1.0 - prob_non_bio) * 100, 2)
                except Exception as exc:
                    error = f"Could not process image: {exc}"

    return render_template(
        "index.html",
        result=result,
        confidence=confidence,
        raw_score=raw_score,
        image_url=image_url,
        error=error,
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)