from flask import Flask, request, jsonify
from PIL import Image
import numpy as np
import tensorflow as tf
from flask_cors import CORS

app = Flask(__name__)  # Correct way to initialize Flask
CORS(app)  # Allow requests from all origins

# Load the model
model = tf.keras.models.load_model('model.h5')

@app.route('/')
def home():
    return "Machine Learning API is running!"

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files['file']
    image = Image.open(file.stream).convert("RGB").resize((224, 224))
    image_array = np.expand_dims(np.array(image) / 255.0, axis=0)

    prediction = model.predict(image_array)
    result = np.argmax(prediction)

    return jsonify({"prediction": int(result)})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080, debug=True)
