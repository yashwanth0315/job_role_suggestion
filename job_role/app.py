# app.py
from flask import Flask, render_template, request
import joblib
import os
import pandas as pd
from utils.ocr_processing import extract_subject_grades

# Initialize Flask app
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = "uploads"
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# =====================================================
# Load saved model artifacts (created by train_model.py)
# =====================================================
models = joblib.load("model/ensemble_models.pkl")
scaler = joblib.load("model/scaler.pkl")
le = joblib.load("model/label_encoder.pkl")
feature_columns = joblib.load("model/feature_columns.pkl")  # list of role names (columns)

# =====================================================
# Ensemble Prediction Function
# =====================================================
def ensemble_predict(models, X_input_df, X_input_scaled, le):
    combined_probs = {}
    for name, model in models.items():
        if not hasattr(model, "predict_proba"):
            continue

        if name in ["Logistic Regression", "MLP (Neural Net)"]:
            probs = model.predict_proba(X_input_scaled)[0]
            classes = model.classes_
        elif name == "XGBoost":
            probs = model.predict_proba(X_input_df)[0]
            classes = le.inverse_transform(range(len(probs)))
        else:
            probs = model.predict_proba(X_input_df)[0]
            classes = model.classes_

        # Accumulate probabilities
        for role, p in zip(classes, probs):
            combined_probs[role] = combined_probs.get(role, 0) + p

    # Average across all models
    for r in combined_probs:
        combined_probs[r] /= len(models)

    # Sort descending
    sorted_roles = sorted(combined_probs.items(), key=lambda x: x[1], reverse=True)

    # Return DataFrame
    return pd.DataFrame(sorted_roles, columns=["Job Role", "Confidence"]).head(5)

# =====================================================
# Routes
# =====================================================

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    # Check if file exists
    if "gradecard" not in request.files:
        return "No file uploaded!", 400

    file = request.files["gradecard"]
    if file.filename == "":
        return "No selected file!", 400

    # Save uploaded file
    file_path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
    file.save(file_path)

    # Extract role scores and subject info
    grades_df, role_scores = extract_subject_grades(file_path)

    # Prepare input DataFrame
    X_input = {col: role_scores.get(col, 0.0) for col in feature_columns}
    X_input_df = pd.DataFrame([X_input], columns=feature_columns)

    # Scale where needed
    X_input_scaled = scaler.transform(X_input_df)

    # Predict top roles
    ensemble_df = ensemble_predict(models, X_input_df, X_input_scaled, le)

    # Convert to displayable list
    top_roles = ensemble_df.values.tolist()  # [Job Role, Confidence]

    # Extracted subjects table
    table_html = grades_df.to_html(classes="table table-striped", index=False) if not grades_df.empty else "<p>No subjects extracted.</p>"

    # Render results
    return render_template(
        "result.html",
        top_roles=top_roles,
        table_html=table_html
    )

# =====================================================
# Run App
# =====================================================
if __name__ == "__main__":
    app.run(debug=True)
