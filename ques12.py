import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

# Load dataset
df = pd.read_csv("/Users/shrutimishra/Downloads/Delievery_dataset - Sheet1 (1).csv")

print("Dataset Preview:")

# Features (independent variables)
X = df[["Distance_km", "Items", "Traffic_Level", "Processing_Time_hr"]]

# Target (dependent variable)
y = df["Delivery_Time_hr"]

# Split into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create and train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

print("\nActual vs Predicted:")
for actual, pred in zip(y_test, y_pred):
    print(f"Actual: {actual:.2f}, Predicted: {pred:.2f}")

# Evaluation metrics
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nMean Absolute Error:", mae)
print("R2 Score:", r2)

# Predict delivery time for a new order
new_order = pd.DataFrame({
    "Distance_km": [12],
    "Items": [4],
    "Traffic_Level": [2],
    "Processing_Time_hr": [1.5]
})

predicted_time = model.predict(new_order)
print(f"\nPredicted Delivery Time (hrs): {predicted_time[0]:.2f}")