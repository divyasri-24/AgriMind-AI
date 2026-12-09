import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# Load crop dataset
data = pd.read_csv("crop_recommendation.csv")

# Display first 5 rows
print(data.head())

# Display dataset information
print(data.info())

print("Dataset loaded successfully!")

# Separate input and output data

X = data.drop("label", axis=1)

y = data["label"]

print("Input data:")
print(X.head())

print("Output data:")
print(y.head())

print("Data separation completed!")

# Split dataset into training and testing

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)

print("Dataset splitting completed!")

# Create Random Forest model

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Train the model

model.fit(X_train, y_train)

print("Model training completed successfully!")

# Test model accuracy

from sklearn.metrics import accuracy_score

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", accuracy * 100, "%")

import joblib

# Save trained model
joblib.dump(model, "crop_model.pkl")
print("Model saved successfully!")
