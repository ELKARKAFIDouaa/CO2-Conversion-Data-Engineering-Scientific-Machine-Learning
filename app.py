from flask import Flask, request, jsonify, render_template
import numpy as np
import joblib
from tensorflow.keras.models import load_model

app = Flask(__name__)
def safe_encode(encoder, value):
    if value is None:
        return -1

    value = value.strip()  # supprime espaces

    if value in encoder.classes_:
        return int(encoder.transform([value])[0])
    else:
        return -1

# ===== Chargement des modèles =====
scaler = joblib.load("models/scaler.pkl")
encoders = joblib.load("models/encoders.pkl")  # dict de LabelEncoders
label_encoder = joblib.load("models/label_encoder.pkl")

xgb_model = joblib.load("models/xgb_model.pkl")
ann_model = load_model("models/ann_model.h5")


# ===== Routes =====
@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    data = request.json

    # ===== Encodage des variables catégorielles =====
    mof_name = safe_encode(encoders["mof_name"], data["mof_name"])
    product = safe_encode(encoders["product"], data["product"])
    solvent = safe_encode(encoders["solvent"], data["solvent"])
    metal = safe_encode(encoders["metal"], data["metal"])
    ligand = safe_encode(encoders["ligand"], data["ligand"])
    co_catalyst = safe_encode(encoders["co_catalyst"], data["co_catalyst"])

    # ===== Features finales (ORDRE IDENTIQUE AU TRAINING) =====
    features = [
        mof_name,
        data["temperature_K"],
        data["pressure_bar"],
        data["time_s"],
        product,
        solvent,
        metal,
        ligand,
        data["surface_area"],
        data["pore_volume"],
        co_catalyst,
        data["fe_num"]
    ]

    X = np.array(features, dtype=float).reshape(1, -1)
    X = scaler.transform(X)

    model_type = data["model"]

    # ===== Prédiction =====
    if model_type == "ann":
        probs = ann_model.predict(X)[0]
        pred_class = int(np.argmax(probs))

    elif model_type == "xgb":
        probs = xgb_model.predict_proba(X)[0]
        pred_class = int(np.argmax(probs))

    else:
        return jsonify({"error": "Modèle invalide"}), 400

    label = label_encoder.inverse_transform([pred_class])[0]

    return jsonify({
        "prediction": label,
        "probabilities": {
            "Low": float(probs[0]),
            "Moderate": float(probs[1]),
            "High": float(probs[2])
        }
    })


if __name__ == "__main__":
    app.run(debug=True)
