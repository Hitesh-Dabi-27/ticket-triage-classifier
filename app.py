import joblib
from flask import Flask, jsonify, request

app = Flask(__name__)
model = joblib.load("model.joblib")
THRESHOLD = 0.40

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(force=True)
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"error": "text is required"}), 400

    probs = model.predict_proba([text])[0]
    best_idx = probs.argmax()
    confidence = float(probs[best_idx])
    label = str(model.classes_[best_idx])

    final_label = label if confidence >= THRESHOLD else "Needs Review"
    return jsonify({
        "predicted_label": final_label,
        "raw_label": label,
        "confidence": round(confidence, 3),
    })

if __name__ == "__main__":
    app.run(debug=True, port=5001)