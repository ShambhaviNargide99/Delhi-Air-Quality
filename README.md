# 🌬️ Delhi AQI Predictive Analytics Application

A **Machine Learning-powered** Streamlit application that predicts Air Quality Index (AQI) categories — **High** or **Low** — based on pollutant concentrations and temporal features.

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate the synthetic dataset
python generate_dataset.py

# 3. Train the ML models
python train_model.py

# 4. Launch the Streamlit app
streamlit run app.py
```

## 📁 Project Structure

| File | Description |
|------|-------------|
| `generate_dataset.py` | Generates synthetic Delhi air quality dataset |
| `final_dataset.csv` | Training dataset (auto-generated) |
| `train_model.py` | Full ML pipeline — preprocessing, training, evaluation |
| `app.py` | Premium Streamlit web application |
| `aqi_model.pkl` | Best performing model (auto-selected) |
| `aqi_model_lr.pkl` | Logistic Regression model |
| `aqi_model_knn.pkl` | K-Nearest Neighbors model |
| `aqi_model_gnb.pkl` | Gaussian Naive Bayes model |
| `scaler.pkl` | StandardScaler for feature normalization |
| `feature_columns.pkl` | Ordered feature column names |
| `requirements.txt` | Python dependencies |

## 🤖 Models

Three classification models are trained and compared:

1. **Logistic Regression** — Linear classifier with L1/L2 regularization
2. **K-Nearest Neighbors (k=5)** — Instance-based learning
3. **Gaussian Naive Bayes** — Probabilistic classifier

The model with the highest **F1 Score** is automatically selected as the default.

## 📊 Features Used

- **Pollutants**: PM2.5, PM10, NO₂, SO₂, CO, Ozone
- **Temporal**: Date, Month, Year, Holidays_Count
- **Engineered**: PM_Combined_Impact (PM2.5 × PM10), NO₂/SO₂ Ratio

## 🎯 Target Variable

- `AQI_Category`: **High** (AQI > 100) or **Low** (AQI ≤ 100)

## 🌐 Deploy on Streamlit Cloud

1. Push this project to a GitHub repository
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your repo and set `app.py` as the main file
4. Deploy!

## 📝 Based On

EDA Notebook: `eda_notebook_tyb18.py` — Comprehensive exploratory data analysis of Delhi air quality data with feature engineering, correlation analysis, and multi-model classification.
