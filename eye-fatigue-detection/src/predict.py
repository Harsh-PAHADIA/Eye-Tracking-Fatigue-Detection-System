import joblib
import pandas as pd

model = joblib.load('models/fatigue_model.pkl')
scaler = joblib.load('models/scaler.pkl')

sample_data = pd.DataFrame([{
    'blink_rate': 22,
    'pupil_diameter': 3.8,
    'fixation_duration': 250,
    'saccade_length': 18,
    'reaction_time': 1.0,
    'sleep_hours': 6,
    'stress_score': 4
}])

scaled_data = scaler.transform(sample_data)
prediction = model.predict(scaled_data)

labels = {
    0: 'Focused',
    1: 'Mildly Fatigued',
    2: 'Highly Fatigued'
}

print('Prediction:', labels[prediction[0]])