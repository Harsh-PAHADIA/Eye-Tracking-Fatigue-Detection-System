import streamlit as st
import pandas as pd
import joblib

model = joblib.load('models/fatigue_model.pkl')
scaler = joblib.load('models/scaler.pkl')

st.title('Eye Tracking Fatigue Detection System')

blink_rate = st.slider('Blink Rate', 0, 50, 20)
pupil_diameter = st.slider('Pupil Diameter', 1.0, 8.0, 3.5)
fixation_duration = st.slider('Fixation Duration', 50, 500, 200)
saccade_length = st.slider('Saccade Length', 1, 50, 15)
reaction_time = st.slider('Reaction Time', 0.1, 5.0, 1.0)
sleep_hours = st.slider('Sleep Hours', 0, 12, 7)
stress_score = st.slider('Stress Score', 1, 10, 5)

if st.button('Predict Fatigue Level'):
    input_data = pd.DataFrame([[blink_rate, pupil_diameter, fixation_duration,
                                saccade_length, reaction_time,
                                sleep_hours, stress_score]])

    scaled_data = scaler.transform(input_data)
    prediction = model.predict(scaled_data)[0]

    labels = {
        0: 'Focused',
        1: 'Mildly Fatigued',
        2: 'Highly Fatigued'
    }

    st.success(f'Predicted State: {labels[prediction]}')
