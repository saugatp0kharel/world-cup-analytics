import streamlit as st
import pandas as pd
import joblib

model = joblib.load("models/match_predictor.pkl")
encoder = joblib.load("models/team_encoder.pkl")

st.title("FIFA 2026 Match Outcome Predictor")

st.write("Select two national teams and predict the match result.")

teams = list(encoder.classes_)

home_team = st.selectbox("Team 1", teams)
away_team = st.selectbox("Team 2", teams)

if st.button("Predict"):
    home_encoded = encoder.transform([home_team])[0]
    away_encoded = encoder.transform([away_team])[0]

    input_data = pd.DataFrame([{
        "home_team_encoded": home_encoded,
        "away_team_encoded": away_encoded
    }])

    prediction = model.predict(input_data)[0]
    probabilities = model.predict_proba(input_data)[0]

    st.subheader("Prediction")
    st.success(prediction)

    st.subheader("Probabilities")
    for result, prob in zip(model.classes_, probabilities):
        st.write(f"{result}: {prob:.2%}")