# train_model.py
# =====================================================
# Train ensemble models using the same role-features as your pipeline
# =====================================================

import os
import joblib
import numpy as np
import pandas as pd

# ML models
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier

# Import your role_weights / role scoring process or recreate same mapping here
# We'll re-use the same mapping you used in the notebook.
role_weights = {
    "Mathematics": {"Data Scientist": 5, "AI Engineer": 5, "Software Engineer": 3},
    "Data Structures": {"Software Engineer": 5, "AI Engineer": 4, "Data Scientist": 4},
    "Computer Networks": {"Backend Engineer": 5, "DevOps Engineer": 5, "Cybersecurity Engineer": 5},
    "Operating Systems": {"Backend Engineer": 5, "DevOps Engineer": 5, "Cybersecurity Engineer": 5},
    "Database": {"Software Engineer": 4, "Data Scientist": 3, "Backend Engineer": 4},
    "Compiler": {"Backend Engineer": 3, "Software Engineer": 3},
    "Microprocessor": {"Embedded Engineer": 5, "Backend Engineer": 3},
    "Computer Vision": {"AI Engineer": 5, "Data Scientist": 4},
    "NLP": {"AI Engineer": 5, "Data Scientist": 5},
    "Machine Learning": {"AI Engineer": 5, "Data Scientist": 5},
    "Software Engineering": {"Software Engineer": 5, "Backend Engineer": 4, "DevOps Engineer": 4},
    "Distributed Systems": {"DevOps Engineer": 5, "Backend Engineer": 4},
    "Cyber Security": {"Cybersecurity Engineer": 5, "Network Engineer": 4},
    "Cloud Computing": {"DevOps Engineer": 5, "Cloud Engineer": 5},
    "Deep Learning": {"AI Engineer": 5, "Data Scientist": 5},
    "Operating Systems Laboratory": {"Backend Engineer": 3, "DevOps Engineer": 4},
    "Data Communication": {"Network Engineer": 4, "Backend Engineer": 3},
}

# Build canonical role list (features) from the weights mapping
roles = sorted({r for v in role_weights.values() for r in v})
print("Feature roles (columns) used for training:", roles)

# -------------------------
# Create simulated training dataset
# -------------------------
# We simulate realistic role-score like features for 200 students.
# Each feature corresponds to one role (the same structure your model expects).
np.random.seed(42)
n_samples = 200

# simulate role-score features in [0,1] for each role
X = np.random.rand(n_samples, len(roles))
X_train = pd.DataFrame(X, columns=roles)

# Simulate labels (actual job roles) - choose from the same roles set
y_train = np.random.choice(roles, size=n_samples)

# -------------------------
# Fit scaler and models
# -------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_train)

# Label encoder for y (useful for XGBoost training/decoding)
le = LabelEncoder()
y_encoded = le.fit_transform(y_train)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "MLP (Neural Net)": MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=1000, random_state=42),
    "XGBoost": XGBClassifier(
        n_estimators=200,
        learning_rate=0.1,
        use_label_encoder=False,
        eval_metric='mlogloss',
        random_state=42
    )
}

print("Training models...")
for name, model in models.items():
    if name in ["Logistic Regression", "MLP (Neural Net)"]:
        model.fit(X_scaled, y_train)  # these expect scaled input and string labels
    elif name == "XGBoost":
        # train with numeric encoded labels (XGBoost internally expects numeric classes)
        model.fit(X_train, y_encoded)
    else:
        model.fit(X_train, y_train)

print("✅ All models trained.")

# -------------------------
# Save models + scaler + encoder + feature columns
# -------------------------
os.makedirs("model", exist_ok=True)

joblib.dump(models, "model/ensemble_models.pkl")
joblib.dump(scaler, "model/scaler.pkl")
joblib.dump(le, "model/label_encoder.pkl")

# Save the feature column order — Flask will use same order when creating input
joblib.dump(roles, "model/feature_columns.pkl")

print("✅ Saved: model/ensemble_models.pkl, scaler.pkl, label_encoder.pkl, feature_columns.pkl")
