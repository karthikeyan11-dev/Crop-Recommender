# Your existing imports (keep them)
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score
import joblib

# PASTE THE NEW CODE STARTING HERE:
# Load data
df = pd.read_csv("data/Crop_recommendation.csv")

# Check missing values
print(df.isnull().sum())

# Features (X) and Target (y)
X = df.drop("label", axis=1)
y = df["label"]

# Encode labels (e.g., "rice" → 0, "wheat" → 1)
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# Split data (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)

# Scale features (RobustScaler handles outliers)
scaler = RobustScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Save scaler & label encoder
joblib.dump(scaler, "trained_model/scaler.pkl")
joblib.dump(le, "trained_model/label_encoder.pkl")

# Add model training code (if not already present)
models = {
    "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=15, random_state=42),
    "XGBoost": XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.1)
}

for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    print(f"{name} Accuracy: {acc:.4f}")
    
    # Save the best performing model
    if acc > 0.97:
        joblib.dump(model, f"trained_model/{name.lower().replace(' ', '_')}_model.pkl")