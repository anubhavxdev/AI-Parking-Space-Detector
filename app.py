"""
Flask API for Parking Space Detection Model
"""
from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import cv2
import numpy as np
import base64
import os
from io import BytesIO
from PIL import Image

app = Flask(__name__)
CORS(app)

# Load the trained model
MODEL_PATH = "parking_model.pkl"
if os.path.exists(MODEL_PATH):
    model = joblib.load(MODEL_PATH)
    print(f"Model loaded from {MODEL_PATH}")
else:
    model = None
    print(f"Warning: Model file {MODEL_PATH} not found")


@app.route("/health", methods=["GET"])
def health():
    """Health check endpoint"""
    return jsonify({"status": "healthy", "model_loaded": model is not None}), 200


@app.route("/predict", methods=["POST"])
def predict():
    """
    Predict parking spot status from an image
    
    Expected JSON:
    {
        "image": "base64_encoded_image"
    }
    or multipart form data with 'image' file
    
    Returns:
    {
        "prediction": 0 or 1,
        "label": "EMPTY" or "OCCUPIED",
        "confidence": float
    }
    """
    if model is None:
        return jsonify({"error": "Model not loaded"}), 500

    try:
        # Handle base64 image in JSON
        if request.is_json:
            data = request.get_json()
            if "image" not in data:
                return jsonify({"error": "No 'image' field in request"}), 400
            
            # Decode base64 image
            image_data = base64.b64decode(data["image"])
            image = Image.open(BytesIO(image_data))
            image_np = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        
        # Handle multipart form data with file upload
        elif "image" in request.files:
            file = request.files["image"]
            image = Image.open(file.stream)
            image_np = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        
        else:
            return jsonify({"error": "No image provided"}), 400

        # Preprocess image
        image_resized = cv2.resize(image_np, (64, 64))
        image_normalized = image_resized.astype("float32") / 255.0
        image_flat = image_normalized.reshape(1, -1)

        # Make prediction
        prediction = model.predict(image_flat)[0]
        
        # Get decision function for confidence
        decision_score = model.decision_function(image_flat)[0]
        confidence = abs(decision_score)

        label = "OCCUPIED" if prediction == 1 else "EMPTY"

        return jsonify({
            "prediction": int(prediction),
            "label": label,
            "confidence": float(confidence)
        }), 200

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/info", methods=["GET"])
def info():
    """Get model information"""
    return jsonify({
        "model_type": "SGDClassifier",
        "classes": ["EMPTY", "OCCUPIED"],
        "input_shape": [64, 64, 3],
        "model_loaded": model is not None
    }), 200


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
