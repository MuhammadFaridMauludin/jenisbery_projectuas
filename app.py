from flask import Flask, request, jsonify
import pickle
import numpy as np

app = Flask(__name__)

# Load model KNN (sudah berisi scaler + PCA)
with open("knn_model.pkl", "rb") as f:
    model = pickle.load(f)

@app.route("/")
def home():
    return "API KNN Jenis Berry siap digunakan"

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json["features"]  # list fitur numerik
    X = np.array(data).reshape(1, -1)
    prediction = model.predict(X)
    return jsonify({
        "prediction": prediction[0]
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7860)
