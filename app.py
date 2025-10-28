import streamlit as st
import pandas as pd
import numpy as np
from tensorflow import keras

# --------------------------------------------------
# App Configuration
# --------------------------------------------------
st.set_page_config(page_title="ANN Manual Input App", page_icon="🧠", layout="wide")
st.title("🧠 ANN Predictor – Manual Input Mode")

# --------------------------------------------------
# Load Data and Model
# --------------------------------------------------
DATA_PATH = "cleaned_data.csv"
MODEL_PATH = "model.h5"

try:
    df = pd.read_csv(DATA_PATH)
    st.success("✅ Dataset loaded successfully!")
except Exception as e:
    st.error(f"❌ Error loading dataset: {e}")
    st.stop()

try:
    model = keras.models.load_model(MODEL_PATH)
    st.success("✅ Model loaded successfully!")
except Exception as e:
    st.error(f"❌ Error loading model: {e}")
    st.stop()

# --------------------------------------------------
# Prepare feature input form
# --------------------------------------------------
st.write("### ✏️ Enter values for prediction")

# Automatically detect target column (last one)
target_col = df.columns[-1]
feature_cols = [c for c in df.columns if c != target_col]

input_data = {}

for col in feature_cols:
    if np.issubdtype(df[col].dtype, np.number):
        min_val = float(df[col].min())
        max_val = float(df[col].max())
        mean_val = float(df[col].mean())
        input_data[col] = st.number_input(
            f"{col}",
            min_value=min_val,
            max_value=max_val,
            value=mean_val,
        )
    else:
        options = df[col].unique().tolist()
        input_data[col] = st.selectbox(f"{col}", options)

# Convert input to DataFrame
input_df = pd.DataFrame([input_data])

st.write("### 🧩 Input Summary")
st.dataframe(input_df)

# --------------------------------------------------
# Make Prediction
# --------------------------------------------------
if st.button("🔮 Predict"):
    try:
        preds = model.predict(input_df.values)
        if preds.shape[1] == 1:
            prediction = (preds > 0.5).astype(int).flatten()[0]
        else:
            prediction = np.argmax(preds, axis=1)[0]

        st.success(f"### ✅ Model Prediction: {prediction}")

    except Exception as e:
        st.error(f"⚠️ Prediction error: {e}")
