"""Generate a 200-row synthetic eye tracking dataset with realistic distributions."""
import csv
import random
import os

random.seed(42)

rows = []
for _ in range(200):
    fatigue_level = random.choices([0, 1, 2], weights=[0.35, 0.40, 0.25])[0]
    
    if fatigue_level == 0:  # Focused
        blink_rate = random.randint(12, 22)
        pupil_diameter = round(random.uniform(2.5, 4.0), 1)
        fixation_duration = random.randint(150, 280)
        saccade_length = random.randint(8, 20)
        reaction_time = round(random.uniform(0.3, 1.0), 1)
        sleep_hours = random.randint(6, 9)
        stress_score = random.randint(1, 4)
    elif fatigue_level == 1:  # Mildly Fatigued
        blink_rate = random.randint(20, 32)
        pupil_diameter = round(random.uniform(3.5, 5.2), 1)
        fixation_duration = random.randint(250, 380)
        saccade_length = random.randint(18, 32)
        reaction_time = round(random.uniform(0.9, 2.0), 1)
        sleep_hours = random.randint(4, 7)
        stress_score = random.randint(4, 7)
    else:  # Highly Fatigued
        blink_rate = random.randint(28, 45)
        pupil_diameter = round(random.uniform(4.2, 6.5), 1)
        fixation_duration = random.randint(350, 500)
        saccade_length = random.randint(28, 48)
        reaction_time = round(random.uniform(1.8, 3.5), 1)
        sleep_hours = random.randint(2, 5)
        stress_score = random.randint(7, 10)
    
    rows.append([blink_rate, pupil_diameter, fixation_duration, saccade_length,
                 reaction_time, sleep_hours, stress_score, fatigue_level])

header = ['blink_rate', 'pupil_diameter', 'fixation_duration', 'saccade_length',
          'reaction_time', 'sleep_hours', 'stress_score', 'fatigue_level']

output_path = os.path.join(os.path.dirname(__file__), 'eye_tracking_dataset.csv')
with open(output_path, 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(header)
    writer.writerows(rows)

print(f"Generated {len(rows)} rows -> {output_path}")
