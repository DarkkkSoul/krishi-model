import numpy as np
from flask import Flask, request, render_template, jsonify
import pickle
import os
from flask_cors import CORS

# Create flask app
app = Flask(__name__)
CORS(app)

# Enable CORS in development if flask-cors is available
if CORS is not None:
    CORS(app, resources={r"/api/*": {"origins": "*"}})

# Load model from file next to this script
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")
model = pickle.load(open(MODEL_PATH, "rb"))


def _coerce_features(payload: dict) -> list[float]:
    """Coerce incoming features to floats, in a fixed order.

    Expected keys (case-sensitive):
    Nitrogen, Phosporus, Potassium, Temperature, Humidity, pH, Rainfall

    Any missing values will be filled with simple defaults:
    Potassium=0, Temperature=0, Humidity=0, pH=7, Rainfall=0
    """
    keys = [
        "Nitrogen",
        "Phosporus",  # DO NOT change spelling
        "Potassium",
        "Temperature",
        "Humidity",
        "pH",
        "Rainfall",
    ]

    defaults = {
        "Nitrogen": 0,
        "Phosporus": 0,
        "Potassium": 0,
        "Temperature": 0,
        "Humidity": 0,
        "pH": 7,
        "Rainfall": 0,
    }

    values = []
    for k in keys:
        v = payload.get(k, defaults[k])
        try:
            values.append(float(v))
        except (TypeError, ValueError):
            raise ValueError(f"Feature '{k}' must be numeric")
    return values


def _predict_with_topk(feature_list: list[float], topk: int = 3) -> dict:
    """Run model prediction and return a simple, readable result.

    Returns a dict with:
    - recommendedCrop: str (single best)
    - top3: list[str] (up to 3 best, if available)
    - explanation: str (short text)
    """
    features = [np.array(feature_list)]

    recommended = None
    top_list: list[str] = []

    # If the model supports probabilities and has class names, use them
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(features)[0]
        classes = getattr(model, "classes_", None)

        # If classes_ exist and are strings, we'll trust them as crop names
        if classes is not None:
            crop_probabilities = list(zip(classes, probabilities))
            crop_probabilities.sort(key=lambda x: x[1], reverse=True)
            top_list = [str(name) for name, _ in crop_probabilities[:topk]]
            if top_list:
                recommended = top_list[0]
        else:
            # Fall back: use predict() to get the top label
            pred = model.predict(features)
            recommended = str(pred[0])
    else:
        # No probabilities: just predict a single label
        pred = model.predict(features)
        recommended = str(pred[0])

    explanation = (
        f"{recommended} is the best crop to be cultivated right there"
        if recommended
        else "Could not determine the best crop with the provided data."
    )

    return {
        "recommendedCrop": recommended,
        "top3": top_list if top_list else ([recommended] if recommended else []),
        "explanation": explanation,
    }


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    """HTML form POST endpoint used by the existing template.

    It will keep working as before and render a human-readable sentence.
    """
    try:
        # Build dict from form fields so we can accept partial inputs
        form_dict = {k: v for k, v in request.form.items()}
        float_features = _coerce_features(form_dict)
        result = _predict_with_topk(float_features, topk=3)
        # Keep the original style: comma-separated list for the page
        text = (
            f"The suitable crops for the land are {', '.join(result['top3'])}"
            if result.get("top3")
            else "Could not determine the best crops for the land."
        )
        return render_template("index.html", prediction_text=text)
    except ValueError as e:
        return render_template("index.html", prediction_text=f"Input error: {e}")
    except Exception:
        return render_template(
            "index.html",
            prediction_text="An error occurred while making prediction.",
        )


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """JSON API for React or other clients.

    Expects JSON body with keys: Nitrogen, Phosporus, Potassium, Temperature, Humidity, pH, Rainfall
    Missing keys are filled with defaults. Returns a simple JSON:
    {
      "inputs": { ... },
      "prediction": {
         "recommendedCrop": "<string>",
         "top3": ["<string>", ...],
         "explanation": "<string>"
      }
    }
    """
    if not request.is_json:
        return jsonify({"error": "Expected application/json body"}), 400

    data = request.get_json(silent=True) or {}

    try:
        float_features = _coerce_features(data)
        result = _predict_with_topk(float_features, topk=3)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": "Prediction failed", "details": str(e)}), 500

    response = {
        "inputs": {
            "Nitrogen": float_features[0],
            "Phosporus": float_features[1],
            "Potassium": float_features[2],
            "Temperature": float_features[3],
            "Humidity": float_features[4],
            "pH": float_features[5],
            "Rainfall": float_features[6],
        },
        "prediction": result,
    }
    return jsonify(response), 200


if __name__ == "__main__":
    app.run(debug=True)
