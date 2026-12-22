import pandas as pd
import numpy as np
import joblib
import json
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

# 1. Data load karein
df = pd.read_csv("data/yield_df.csv")
df = df.drop(columns=["Unnamed: 0"])
df.columns = [c.strip().replace(" ", "_") for c in df.columns]

# 2. Features aur target
feature_cols = ["Area", "Item", "Year", "average_rain_fall_mm_per_year", "pesticides_tonnes", "avg_temp"]
target_col = "hg/ha_yield"

X = df[feature_cols].copy()
y = df[target_col].copy()

cat_cols = ["Area", "Item"]
num_cols = ["Year", "average_rain_fall_mm_per_year", "pesticides_tonnes", "avg_temp"]

# 3. Preprocessor
preprocessor = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
    ("num", "passthrough", num_cols)
])

X_encoded = preprocessor.fit_transform(X)

# 4. Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y, test_size=0.2, random_state=42
)

# 5. Model train karein
model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

# 6. Save karein
joblib.dump(model, "model.pkl")
joblib.dump(preprocessor, "preprocessor.pkl")

feature_names = preprocessor.get_feature_names_out().tolist()
with open("features.json", "w") as f:
    json.dump(feature_names, f)

cat_values = {
    "Area": df["Area"].unique().tolist(),
    "Item": df["Item"].unique().tolist()
}
with open("categories.json", "w") as f:
    json.dump(cat_values, f)

print("Saved: model.pkl, preprocessor.pkl, features.json, categories.json")
print("Total encoded features:", len(feature_names))