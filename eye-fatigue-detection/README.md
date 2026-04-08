# Eye Tracking Fatigue Detection System

An AI-based fatigue detection system that predicts mental fatigue levels using eye-tracking and biometric data. The project uses machine learning techniques to classify users into different fatigue categories such as Focused, Mildly Fatigued, and Highly Fatigued.

This project was developed to explore how eye movement patterns, blink rate, pupil dilation, fixation duration, reaction time, sleep hours, and stress score can be used to estimate cognitive fatigue.

---

## Author

Harshita Pahadia

---

## Project Objective

The objective of this project is to build a machine learning-based system capable of identifying fatigue levels from biometric and eye-tracking data. This project is inspired by the growing use of AI in sports science, neuroscience, healthcare, and human performance analysis.

The system takes multiple input features related to eye movement and fatigue indicators and predicts the user's current fatigue state.

---

## Features

* Predicts fatigue level using machine learning
* Classifies users into Focused, Mildly Fatigued, and Highly Fatigued categories
* Uses biometric and eye-tracking related features
* Provides an interactive Streamlit dashboard
* Saves trained model and scaler for future use
* Generates visualizations for fatigue distribution, confusion matrix, and feature importance
* Uses Random Forest classification for prediction

---

## Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* Matplotlib
* Seaborn
* Joblib
* Streamlit
* Random Forest Classifier

---

## Dataset Features

The dataset contains the following input variables:

* Blink Rate
* Pupil Diameter
* Fixation Duration
* Saccade Length
* Reaction Time
* Sleep Hours
* Stress Score

Target Variable:

* 0 = Focused
* 1 = Mildly Fatigued
* 2 = Highly Fatigued

---

## Project Structure

```text
eye-fatigue-detection/
│
├── app/
│   └── streamlit_app.py
│
├── data/
│   ├── raw/
│   │   └── eye_tracking_dataset.csv
│   ├── processed/
│   └── sample/
│
├── models/
│   ├── fatigue_model.pkl
│   └── scaler.pkl
│
├── notebooks/
│
├── outputs/
│   ├── confusion_matrix.png
│   ├── fatigue_distribution.png
│   └── feature_importance.png
│
├── src/
│   ├── predict.py
│   ├── preprocess.py
│   ├── train_model.py
│   └── visualize.py
│
├── README.md
├── requirements.txt
└── main.py
```

---

## Machine Learning Workflow

1. Load the dataset
2. Preprocess the data
3. Split into training and testing sets
4. Scale the input features
5. Train the Random Forest model
6. Save the trained model and scaler
7. Predict fatigue level using new inputs
8. Visualize important insights and performance metrics

---

## Installation

Clone the repository:

```bash
git clone <your-repository-link>
cd eye-fatigue-detection
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## How to Run the Project

Train the model:

```bash
python src/train_model.py
```

Run prediction script:

```bash
python src/predict.py
```

Generate visualizations:

```bash
python src/visualize.py
```

Run Streamlit dashboard:

```bash
streamlit run app/streamlit_app.py
```

---

## Output Files

After running the project, the following files are generated:

### Models Folder

* fatigue_model.pkl
* scaler.pkl

### Outputs Folder

* confusion_matrix.png
* fatigue_distribution.png
* feature_importance.png

---

## Future Improvements

* Add real-time webcam-based eye tracking using OpenCV
* Integrate Mediapipe for facial landmark and eye detection
* Use advanced models such as XGBoost and SVM
* Add fatigue score from 0 to 100
* Deploy the project using Streamlit Cloud or Render
* Integrate live sensor or wearable device data
* Improve dataset size and model accuracy

---

## Resume Description

AI-Based Eye Tracking Fatigue Detection System for Athletes using Python, Machine Learning, and Streamlit. Developed a system to predict mental fatigue levels using biometric and eye-tracking data such as blink rate, pupil diameter, fixation duration, sleep hours, and stress score. Applied preprocessing, feature scaling, Random Forest classification, and built an interactive dashboard for fatigue analysis.

---

## License

This project is for educational and portfolio purposes.

