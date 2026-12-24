# 🌿 AgriYield — Crop Yield Prediction System

AgriYield is a Machine Learning–powered agricultural decision support system that predicts crop yield based on region, crop type, climate, and agricultural inputs.

## 🚀 Live Demo
🔗 Deployed App: https://agriyield.streamlit.app

## ✨ Features
- 🔮 Crop Yield Prediction — Random Forest Regressor trained on FAO + World Bank data (1990–2016)
- 📊 90% Confidence Interval — Uncertainty estimate from individual tree predictions
- 🌱 Crop Recommendation — Compares all 10 supported crops and ranks top 3
- 🔍 Explainable AI (SHAP) — Visual feature contribution chart + breakdown
- 💡 Farmer Recommendations — Rule-based advice comparing inputs to historical averages
- 📜 Per-User History — Sidebar tracking with clear option
- 📄 PDF Report — Downloadable summary with inputs & model metadata
- 🔐 Authentication — Custom login/register with SHA-256 hashed passwords
- ⚡ Auto-fill — Rainfall and temperature auto-populated from historical data

## 🛠️ Tech Stack
- Python 3.12
- Scikit-learn, Pandas, NumPy, Joblib
- SHAP, Matplotlib
- Streamlit
- FPDF2

## 📊 Model Performance
| Model | MAE | RMSE | R² |
|---|---|---|---|
| Linear Regression | 29,582.50 | 42,144.00 | 0.7551 |
| Decision Tree | 3,696.85 | 12,392.87 | 0.9788 |
| **Random Forest** | **3,466.65** | **9,467.51** | **0.9876** |

Validation:
- Random 80/20 split R²: 0.9876
- 5-fold CV R²: 0.7017
- 5-fold Group CV (by country) R²: 0.5157

## 🌾 Supported Crops
Maize · Potatoes · Rice, paddy · Sorghum · Soybeans · Wheat · Cassava · Sweet potatoes · Plantains and others · Yams

## ⚙️ Local Setup
git clone https://github.com/Abeeradev/AgriYield.git
cd AgriYield
pip install -r requirements.txt
python -m streamlit run app.py

## 📖 Usage
1. Register or Sign In.
2. Go to Predict Yield tab — select region, crop, year, adjust climate inputs, and click Run Prediction.
3. Go to Recommend Crop tab — compare all 10 crops and view top 3 recommendations.
4. Go to Explain Prediction tab — view SHAP feature contributions chart and summary.
5. Download the PDF report from the prediction output section.
6. View recent predictions and clear history from the sidebar.

## ⚠️ Limitations
- Dataset covers 1990–2016 only (country-level averages, not district-level).
- No soil data (pH, N, P, K) integrated into the model.
- No live weather API integration (growing-season climate data not used).
- Temporary storage on Streamlit Cloud — user and history files may reset on redeploy.

## 👥 Contributors
- Malaika Shahzad
- Abeera Nousheen
- Kashaf Maqsood
