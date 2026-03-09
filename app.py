import os
import json
import secrets
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from flask import Flask, request, jsonify, session, render_template, redirect, url_for

# -----------------------------------------------
# App Configuration
# -----------------------------------------------

app = Flask(__name__)
app.secret_key = secrets.token_hex(32)

UPLOAD_FOLDER = "uploads"
STATIC_FOLDER = os.path.join("static", "images")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(STATIC_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["STATIC_FOLDER"] = STATIC_FOLDER

# -----------------------------------------------
# Globals
# -----------------------------------------------

model = None
class_labels = {}   # { index: "Tomato__Early_Blight", ... }

# -----------------------------------------------
# Load Model & Class Labels
# -----------------------------------------------

def load_model():
    """Load the trained Keras model and class label mapping."""
    global model, class_labels

    model_path = "plant_disease_model_final.keras"
    labels_path = "class_labels.json"

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model file '{model_path}' not found. "
            "Place it in the same directory as app.py."
        )

    if not os.path.exists(labels_path):
        raise FileNotFoundError(
            f"Class labels file '{labels_path}' not found. "
            "Place it in the same directory as app.py."
        )

    model = tf.keras.models.load_model(model_path)

    with open(labels_path, "r") as f:
        raw = json.load(f)   # { "ClassName": index, ... }

    # Invert to { index: "ClassName" }
    class_labels = {v: k for k, v in raw.items()}

    print(f"[INFO] Model loaded — {len(class_labels)} classes detected.")

# -----------------------------------------------
# Prediction Helper
# -----------------------------------------------

def predict_image(img_path: str) -> dict:
    """
    Preprocess an image file and return the predicted class + confidence.

    Args:
        img_path: Absolute or relative path to the image file.

    Returns:
        dict with keys 'disease' (str) and 'confidence' (float 0–100).
    """
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)

    predictions = model.predict(img_array)
    predicted_index = int(np.argmax(predictions))
    confidence = float(np.max(predictions)) * 100

    disease = class_labels.get(predicted_index, "Unknown")

    return {"disease": disease, "confidence": round(confidence, 2)}

# -----------------------------------------------
# Routes
# -----------------------------------------------

@app.route("/")
def index():
    return redirect(url_for("home"))


@app.route("/home")
def home():
    return render_template("home.html")


@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/upload", methods=["GET"])
def upload():
    """Render the upload page."""
    return render_template("upload.html")


@app.route("/predict", methods=["POST"])
def predict():
    """
    Accept a plant leaf image, run inference, and return JSON.

    Expected: multipart/form-data with field 'file'.
    Returns JSON: { "disease": "...", "confidence": 97.43, "image_path": "..." }
    """
    if "file" not in request.files:
        return jsonify({"error": "No file part in request."}), 400

    file = request.files["file"]

    if file.filename == "":
        return jsonify({"error": "No file selected."}), 400

    # Save temp upload
    temp_filename = secrets.token_hex(8) + "_" + file.filename
    temp_filepath = os.path.join(app.config["UPLOAD_FOLDER"], temp_filename)
    file.save(temp_filepath)

    # Run prediction
    result = predict_image(temp_filepath)

    # Persist image to static folder for display in result page
    ext = os.path.splitext(file.filename)[-1].lower() or ".jpg"
    static_filename = secrets.token_hex(12) + ext
    static_filepath = os.path.join(app.config["STATIC_FOLDER"], static_filename)

    os.replace(temp_filepath, static_filepath)   # move (also removes temp file)

    # URL-friendly path for use in templates
    image_url_path = f"images/{static_filename}"

    # Store in session for the result page
    session["prediction"] = result["disease"]
    session["confidence"] = result["confidence"]
    session["image_path"] = image_url_path

    return jsonify({
        "success": True,
        "disease": result["disease"],
        "confidence": result["confidence"],
        "image_path": image_url_path,
    })


@app.route("/result")
def result():
    """
    Display prediction results.
    Reads prediction data stored in session by /predict.
    """
    prediction = session.get("prediction")
    confidence = session.get("confidence")
    image_path = session.get("image_path")

    if not prediction:
        return redirect(url_for("upload"))

    return render_template(
        "result.html",
        prediction={"disease": prediction, "confidence": confidence},
        image_path=image_path,
    )

# -----------------------------------------------
# Entry Point
# -----------------------------------------------

if __name__ == "__main__":
    load_model()
    app.run(debug=True, host="0.0.0.0", port=5000)
