# train_model.py
import pandas as pd
from sklearn.linear_model import LinearRegression
import pickle

# Load dataset
df = pd.read_csv('house_price_dataset_clean.csv')

# Feature selection (make sure columns match exactly)
X = df[
    [
        "Size (sq. ft.)",
        "Bedrooms",
        "Bathrooms",
        "Age of House (Years)",
        "Distance to City Center (Miles)"
    ]
]

# Target variable
y = df["Price"]

# Initialize and train model
model = LinearRegression()
model.fit(X, y)

# Save model to file
with open("trained_model.pkl", "wb") as file:
    pickle.dump(model, file)

print("✅ Model trained and saved as trained_model.pkl")
