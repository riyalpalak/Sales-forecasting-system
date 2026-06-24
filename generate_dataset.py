import pandas as pd
import numpy as np

# Create dates for one year
dates = pd.date_range(start="2024-01-01", end="2024-12-31")

# Generate realistic sales
np.random.seed(42)

sales = []

for date in dates:
    base = 5000

    # Seasonal effect
    if date.month in [11, 12]:
        base += 2500
    elif date.month in [6, 7]:
        base += 1200

    # Random variation
    value = base + np.random.randint(-500, 1000)

    sales.append(value)

# Create DataFrame
df = pd.DataFrame({
    "Date": dates,
    "Sales": sales
})

# Save CSV
df.to_csv("dataset/sales.csv", index=False)

print("Dataset created successfully!")