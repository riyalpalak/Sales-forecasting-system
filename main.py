import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

# Load the dataset
df = pd.read_csv("dataset/sales.csv")

# Display first 5 rows
print(df.head())

print("Total Rows:", len(df))
print(df.head())
print(df.tail())

# Check dataset information
print("\nDataset Information:")
print(df.info())

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Check duplicate rows
print("\nDuplicate Rows:")
print(df.duplicated().sum())

df = df.drop_duplicates()
df = df.dropna()

df["Date"] = pd.to_datetime(df["Date"])

print("\nData Types:")
print(df.dtypes)
# Create new features
df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month
df["Day"] = df["Date"].dt.day
print(df.head())

# Sales Trend Graph
plt.figure(figsize=(10,5))

plt.plot(df["Date"], df["Sales"], marker="o")

plt.title("Sales Trend Over Time")
plt.xlabel("Date")
plt.ylabel("Sales")

plt.grid(True)

plt.show()
import matplotlib.pyplot as plt

# Create Month column
df["Month"] = df["Date"].dt.month

# Group sales by month
monthly_sales = df.groupby("Month")["Sales"].sum()

# Plot Bar Chart
plt.figure(figsize=(8,5))
monthly_sales.plot(kind="bar", color="skyblue")

plt.title("Monthly Sales")
plt.xlabel("Month")
plt.ylabel("Total Sales")

plt.show()

# Highest Sales Month
print("Highest Sales Month:", monthly_sales.idxmax())

# Lowest Sales Month
print("Lowest Sales Month:", monthly_sales.idxmin())

# Select Features and Target
X = df[["Year", "Month", "Day"]]
y = df["Sales"]

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training Data:", len(X_train))
print("Testing Data:", len(X_test))
# Create Model
model = RandomForestRegressor(random_state=42)

# Train Model
model.fit(X_train, y_train)

print("Model Trained Successfully!")
# Predict Sales
predictions = model.predict(X_test)

print("First 10 Predictions:")
print(predictions[:10])

# Evaluate Model
mae = mean_absolute_error(y_test, predictions)
rmse = root_mean_squared_error(y_test, predictions)

print("\nModel Evaluation")
print("MAE :", mae)
print("RMSE :", rmse)

# Actual vs Predicted Graph
plt.figure(figsize=(10,5))

plt.plot(y_test.values, label="Actual")
plt.plot(predictions, label="Predicted")

plt.title("Actual vs Predicted Sales")
plt.xlabel("Test Data")
plt.ylabel("Sales")

plt.legend()

plt.show()

# Future Sales Prediction
future = pd.DataFrame({
    "Year": [2025],
    "Month": [1],
    "Day": [1]
})

future_prediction = model.predict(future)

print("\nPredicted Sales for 1 Jan 2025:")
print(future_prediction[0])