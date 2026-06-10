from flask import Flask, render_template, request
import pickle
import os
import numpy as np

app = Flask(__name__)

# Overall model accuracy from training (update with your actual value)
MODEL_ACCURACY = 94.08  # percentage

# Folder (kept in case you later add static files)
UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Load vectorizer and model (must be trained & saved beforehand)
with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

with open("finalized_model.pkl", "rb") as f:
    model = pickle.load(f)

# Simple in-memory history
history = []


def predict_news(text):
    """Predict label and confidence for a news text."""
    text = text.strip() if text else ""
    if not text:
        return None, None, None

    # Transform input using the trained vectorizer
    X_vec = vectorizer.transform([text])
    label = model.predict(X_vec)[0]

    # Optional confidence using predict_proba (if available)
    confidence = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X_vec)[0]
        # model.classes_ contains labels in order
        predicted_index = list(model.classes_).index(label)
        confidence = proba[predicted_index] * 100

    return label, confidence, X_vec


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/prediction", methods=["GET", "POST"])
def prediction():
    global history

    prediction_text = None
    confidence_str = None

    if request.method == "POST":
        news = request.form.get("news", "")

        label, confidence, _ = predict_news(news)

        if label is None:
            prediction_text = "Please enter a news headline."
        else:
            # Handle label as string 'FAKE' / 'REAL'
            label_str = str(label).upper()

            if label_str == "REAL":
                prediction_text = "🟢 REAL NEWS"
            elif label_str == "FAKE":
                prediction_text = "🔴 FAKE NEWS"
            else:
                prediction_text = f"Unknown label: {label_str}"

            # Save to history
            history.insert(0, {"news": news.strip(), "result": prediction_text})
            # Keep only last 10 entries
            history[:] = history[:10]

        if confidence is not None:
            confidence_str = f"{confidence:.2f}"

        return render_template(
            "prediction.html",
            prediction_text=prediction_text,
            confidence=confidence_str,
            history=history,
            model_accuracy=MODEL_ACCURACY,
        )

    # GET request
    return render_template(
        "prediction.html",
        history=history,
        model_accuracy=MODEL_ACCURACY,
    )


if __name__ == "__main__":
    app.run(debug=True)