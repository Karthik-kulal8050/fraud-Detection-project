from flask import Flask, request, jsonify
import pickle
import numpy as np
import os

app = Flask(__name__)

model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

@app.route("/")
def home():
    return "Fraud Detection API Running!"

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()

    features = np.array(data["features"]).reshape(1, -1)
    features = scaler.transform(features)

    prob = model.predict_proba(features)[0][1]
    prediction = int(prob > 0.3)

    return jsonify({
        "fraud_probability": float(prob),
        "prediction": prediction
    })

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)