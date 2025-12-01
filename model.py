import numpy as np
import pickle
import os


class EMNISTModel:
    def __init__(self):
        self.params = None
        self.emnist_chars = self.get_emnist_mapping()

    def get_emnist_mapping(self):
        """EMNIST ByClass character mapping"""
        digits = [str(i) for i in range(10)]
        uppercase = [chr(i) for i in range(65, 91)]
        lowercase = [chr(i) for i in range(97, 123)]
        return digits + uppercase + lowercase

    def label_to_char(self, label):
        return self.emnist_chars[label]

    def sigmoid(self, x):
        return 1 / (1 + np.exp(-x))

    def forward_propagation(self, X, params):
        w1, b1, w2, b2 = params
        Z1 = w1.dot(X) + b1
        A1 = np.tanh(Z1)
        Z2 = w2.dot(A1) + b2
        A2 = self.sigmoid(Z2)
        epsilon = 1e-15
        A2 = np.clip(A2, epsilon, 1 - epsilon)
        return Z1, A1, Z2, A2

    def get_predictions(self, A2):
        return np.argmax(A2, 0)

    def preprocess_image(self, image_array):
        """Preprocess uploaded image for prediction"""
        # Convert to grayscale if needed and resize to 28x28
        if len(image_array.shape) == 3:
            image_array = np.mean(image_array, axis=2)

        # Normalize and flatten
        image_processed = image_array.reshape(1, -1).T / 255.0
        return image_processed

    def predict(self, image_array):
        """Make prediction on single image"""
        if self.params is None:
            self.load_model()

        X = self.preprocess_image(image_array)
        _, _, _, A2 = self.forward_propagation(X, self.params)
        prediction = self.get_predictions(A2)
        confidence = np.max(A2)

        return {
            'prediction': prediction[0],
            'character': self.label_to_char(prediction[0]),
            'confidence': float(confidence)
        }

    def save_model(self, params, path='trained_model/'):
        """Save trained model parameters"""
        os.makedirs(path, exist_ok=True)
        w1, b1, w2, b2 = params
        np.save(f'{path}/w1.npy', w1)
        np.save(f'{path}/b1.npy', b1)
        np.save(f'{path}/w2.npy', w2)
        np.save(f'{path}/b2.npy', b2)
        print("Model saved successfully!")

    def load_model(self, path='trained_model/'):
        """Load trained model parameters"""
        try:
            w1 = np.load(f'{path}/w1.npy')
            b1 = np.load(f'{path}/b1.npy')
            w2 = np.load(f'{path}/w2.npy')
            b2 = np.load(f'{path}/b2.npy')
            self.params = [w1, b1, w2, b2]
            print("Model loaded successfully!")
        except FileNotFoundError:
            print("No saved model found. Please train the model first.")
            self.params = None


# Global model instance
model = EMNISTModel()
