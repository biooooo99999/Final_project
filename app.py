from flask import Flask, render_template, request, jsonify
import numpy as np
from PIL import Image
import io
import base64
import cv2
from model import model

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Load model at startup
model.load_model()


def preprocess_uploaded_image(image_file):
    """Process uploaded image for EMNIST model"""
    # Read image
    image = Image.open(image_file.stream)

    # Convert to numpy array
    img_array = np.array(image)

    # Convert to grayscale if needed
    if len(img_array.shape) == 3:
        img_array = np.mean(img_array, axis=2)

    # Resize to 28x28 if needed
    if img_array.shape != (28, 28):
        img_array = cv2.resize(img_array, (28, 28), interpolation=cv2.INTER_AREA)

    # Invert colors if background is white (EMNIST has white characters on black background)
    if np.mean(img_array) > 127:  # If background is light
        img_array = 255 - img_array

    return img_array


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400

        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400

        # Check if file is BMP
        if not file.filename.lower().endswith('.bmp'):
            return jsonify({'error': 'Please upload a BMP file'}), 400

        # Process image
        img_array = preprocess_uploaded_image(file)

        # Make prediction
        result = model.predict(img_array)

        # Convert image to base64 for display
        img_pil = Image.fromarray(img_array.astype('uint8'))
        buffered = io.BytesIO()
        img_pil.save(buffered, format="PNG")
        img_str = base64.b64encode(buffered.getvalue()).decode()

        return render_template('result.html',
                               prediction=result['character'],
                               confidence=result['confidence'],
                               label=result['prediction'],
                               image_data=img_str)

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API endpoint for JSON responses"""
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400

        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400

        img_array = preprocess_uploaded_image(file)
        result = model.predict(img_array)

        return jsonify(result)

    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)