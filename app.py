import os
import glob
import json
import numpy as np
from flask import Flask, render_template, request, redirect, url_for
from werkzeug.utils import secure_filename
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array

# --- CONFIG ---
UPLOAD_FOLDER = "static/uploads"
DEFAULT_MODEL_PATH = "model/wildfire_cnn.h5"
MODEL_DIR = "model"
IMG_HEIGHT = 224
IMG_WIDTH = 224

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER


def find_model_file(model_dir=MODEL_DIR):
    """Search `model_dir` recursively for a .h5 file and return its path or None."""
    patterns = [os.path.join(model_dir, "**", "*.h5")]
    for pattern in patterns:
        files = glob.glob(pattern, recursive=True)
        if files:
            for f in files:
                if os.path.basename(f).lower() == "wildfire_cnn.h5":
                    return f
            return files[0]
    return None


# --- MODEL LOADING ---
model = None
model_path = DEFAULT_MODEL_PATH

if os.path.exists(DEFAULT_MODEL_PATH):
    model_path = DEFAULT_MODEL_PATH
else:
    found = find_model_file(MODEL_DIR)
    if found:
        model_path = found
        print(f"Discovered model at: {model_path}")
    else:
        print(f"No model file found at {DEFAULT_MODEL_PATH} or under {MODEL_DIR}/")

if model_path and os.path.exists(model_path):
    try:
        model = load_model(model_path)
        print(f"Loaded model from: {model_path}")
    except Exception as e:
        print(f"Warning: failed to load model {model_path}: {e}")
else:
    print("Warning: No model loaded. Place a .h5 file under the `model/` directory.")

# --- CLASS NAMES (mapping) ---
CLASS_NAMES = ["high", "low", "medium"]

# Attempt to load class mapping saved during training
candidates = [os.path.join(MODEL_DIR, "class_indices.json")]
if model_path:
    candidates.append(os.path.join(os.path.dirname(model_path), "class_indices.json"))

for class_map_path in candidates:
    if os.path.exists(class_map_path):
        try:
            with open(class_map_path, "r") as f:
                class_indices = json.load(f)
            sorted_items = sorted(class_indices.items(), key=lambda kv: kv[1])
            CLASS_NAMES = [k for k, v in sorted_items]
            print(f"Loaded CLASS_NAMES from {class_map_path}: {CLASS_NAMES}")
            break
        except Exception as e:
            print(f"Warning: failed to load class mapping {class_map_path}: {e}")

def predict_burn_severity(img_path):
    if model is None:
        raise RuntimeError("Model not loaded. Train a model and place it at 'model/wildfire_cnn.h5'.")

    img = load_img(img_path, target_size=(IMG_HEIGHT, IMG_WIDTH))
    img_array = img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)  # (1, h, w, 3)

    preds = model.predict(img_array)[0]  # shape (num_classes,)
    class_idx = int(np.argmax(preds))
    confidence = float(np.max(preds))

    predicted_label = CLASS_NAMES[class_idx]
    return predicted_label, confidence, preds


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        if "image" not in request.files:
            return redirect(request.url)

        file = request.files["image"]
        if file.filename == "":
            return redirect(request.url)

        if file:
            filename = secure_filename(file.filename)
            file_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
            file.save(file_path)

            try:
                label, confidence, probs = predict_burn_severity(file_path)
            except Exception as e:
                return render_template("result.html", filename=filename, error=str(e))

            # Map probabilities to labels for display
            prob_dict = {CLASS_NAMES[i]: float(probs[i]) for i in range(len(CLASS_NAMES))}

            # Normalize naming for display: Low / Medium / High
            display_label = label.capitalize() + " Burn Severity"

            return render_template(
                "result.html",
                filename=filename,
                label=display_label,
                confidence=round(confidence * 100, 2),
                prob_dict=prob_dict,
                error=None
            )

    return render_template("index.html")


@app.route("/uploads/<filename>")
def uploaded_file(filename):
    return redirect(url_for("static", filename="uploads/" + filename), code=301)


@app.route("/predict", methods=["POST"])
def predict_route():
    # Backwards-compatible endpoint — some clients post to /predict
    if "image" not in request.files:
        return redirect(url_for("index"))

    file = request.files["image"]
    if file.filename == "":
        return redirect(url_for("index"))

    filename = secure_filename(file.filename)
    file_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(file_path)

    try:
        label, confidence, probs = predict_burn_severity(file_path)
    except Exception as e:
        return render_template("result.html", filename=filename, error=str(e))

    prob_dict = {CLASS_NAMES[i]: float(probs[i]) for i in range(len(CLASS_NAMES))}
    display_label = label.capitalize() + " Burn Severity"

    return render_template(
        "result.html",
        filename=filename,
        label=display_label,
        confidence=round(confidence * 100, 2),
        prob_dict=prob_dict,
        error=None,
    )


if __name__ == "__main__":
    app.run(debug=True)
