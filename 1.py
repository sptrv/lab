import streamlit as st
import pandas as pd
import joblib
from tensorflow.keras.models import load_model

# =========================
# 1. Завантаження моделі та ресурсів
# =========================
@st.cache_resource
def load_model_and_resources():
    model = load_model("heart_disease_model.h5", compile=False)
    scaler = joblib.load("scaler_heart.pkl")
    columns = joblib.load("columns_heart.pkl")
    return model, scaler, columns

model, scaler, columns = load_model_and_resources()

# =========================
# 2. Інтерфейс користувача
# =========================
st.title("❤️ Heart Disease Prediction")

age = st.number_input("Age", min_value=0, max_value=120, value=50, step=1)
sex = st.radio("Sex", [0, 1], format_func=lambda x: "Female" if x==0 else "Male")
cp = st.selectbox("Chest Pain Type (cp)", [0,1,2,3])
trestbps = st.number_input("Resting Blood Pressure (trestbps)", min_value=80, max_value=250, value=120)
chol = st.number_input("Cholesterol (chol)", min_value=100, max_value=600, value=200)
thalach = st.number_input("Maximum Heart Rate Achieved (thalach)", min_value=60, max_value=220, value=150)
exang = st.radio("Exercise Induced Angina (exang)", [0,1], format_func=lambda x: "No" if x==0 else "Yes")
oldpeak = st.number_input("ST Depression (oldpeak)", min_value=0.0, max_value=10.0, value=1.0, step=0.1)
slope = st.selectbox("Slope of ST Segment (slope)", [0,1,2])
ca = st.selectbox("Number of Major Vessels (ca)", [0,1,2,3,4])
thal = st.selectbox("Thalium Test Result (thal)", [0,1,2,3])

# =========================
# 3. Попередня обробка введених даних
# =========================
def preprocess_input(age, sex, cp, trestbps, chol, thalach, exang, oldpeak, slope, ca, thal, scaler, columns):
    df = pd.DataFrame({
        'age':[age], 'sex':[sex], 'cp':[cp], 'trestbps':[trestbps],
        'chol':[chol], 'thalach':[thalach], 'exang':[exang], 'oldpeak':[oldpeak],
        'slope':[slope], 'ca':[ca], 'thal':[thal]
    })
    
    categorical_cols = ['cp', 'slope', 'thal']
    numeric_cols = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
    
    # One-hot encoding категоріальних
    df = pd.get_dummies(df, columns=categorical_cols, dtype=int)
    
    # Додаємо відсутні колонки
    for col in columns:
        if col not in df.columns:
            df[col] = 0
    # Видаляємо зайві колонки
    for col in df.columns:
        if col not in columns:
            df.drop(col, axis=1, inplace=True)
    # Впорядковуємо як у тренувальних даних
    df = df[columns]
    
    # Масштабуємо числові
    df[numeric_cols] = scaler.transform(df[numeric_cols])
    return df

# =========================
# 4. Передбачення
# =========================
if st.button("Predict Heart Disease"):
    input_data = preprocess_input(age, sex, cp, trestbps, chol, thalach, exang, oldpeak, slope, ca, thal, scaler, columns)
    pred_prob = model.predict(input_data)[0][0]
    pred_class = int(pred_prob > 0.5)
    
    st.subheader("Prediction Results")
    st.write(f"Probability of heart disease: {pred_prob:.4f}")
    st.write(f"Predicted class: {'Disease' if pred_class==1 else 'No Disease'}")