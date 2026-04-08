import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import joblib

# Load dataset
df = pd.read_csv('data/raw/eye_tracking_dataset.csv')

# Features and target
X = df.drop('fatigue_level', axis=1)
y = df['fatigue_level']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Load trained model
model = joblib.load('models/fatigue_model.pkl')

# Predict
y_pred = model.predict(X_test)

# Create fatigue distribution graph
plt.figure(figsize=(6, 4))
df['fatigue_level'].value_counts().sort_index().plot(kind='bar')
plt.title('Fatigue Level Distribution')
plt.xlabel('Fatigue Level')
plt.ylabel('Count')
plt.savefig('outputs/fatigue_distribution.png')
plt.close()

# Create feature importance graph
feature_importance = model.feature_importances_
feature_names = X.columns

plt.figure(figsize=(8, 5))
plt.bar(feature_names, feature_importance)
plt.title('Feature Importance')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('outputs/feature_importance.png')
plt.close()

# Create confusion matrix graph
cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot()
plt.title('Confusion Matrix')
plt.savefig('outputs/confusion_matrix.png')
plt.close()

print("Visualization files saved successfully in outputs folder!")
