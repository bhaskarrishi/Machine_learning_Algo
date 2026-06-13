# =============================================================================
# Linear Regression: House Price Prediction
# =============================================================================
# Use case: Given the size of a house (in square feet), predict its sale price.
# This is one of the most classic and beginner-friendly examples of linear
# regression — a technique that finds the best straight-line relationship
# between an input variable (house size) and an output variable (price).
# =============================================================================

# --- Import required libraries ---

import numpy as np                          # NumPy: for numerical operations and array handling
import matplotlib.pyplot as plt             # Matplotlib: for plotting graphs
from sklearn.linear_model import LinearRegression   # Scikit-learn: the linear regression model
from sklearn.model_selection import train_test_split  # Utility to split data into train/test sets
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score  # Evaluation metrics

# =============================================================================
# Step 1: Generate a realistic synthetic dataset
# =============================================================================
# We create a dataset that simulates real-world house prices.
# Using a fixed random seed ensures anyone who runs this script gets
# exactly the same data — making results reproducible.

np.random.seed(42)                          # Fix the random seed for reproducibility

n_samples = 150                             # Number of houses in our dataset

# House sizes (square feet): randomly drawn between 500 and 3500 sq ft
house_sizes = np.random.randint(500, 3500, size=n_samples).astype(float)

# Base price formula: $50 per sq ft + a $30,000 base value
# We add realistic "noise" (random variation) to mimic real market fluctuations
noise = np.random.normal(loc=0, scale=15000, size=n_samples)  # Random noise with std dev $15,000
house_prices = 50 * house_sizes + 30000 + noise               # True price = 50*size + 30,000 + noise

# =============================================================================
# Step 2: Explore the data (quick summary)
# =============================================================================

print("=" * 55)
print("  House Price Prediction — Linear Regression Demo")
print("=" * 55)
print(f"\nDataset contains {n_samples} houses.")
print(f"House sizes range: {house_sizes.min():.0f} – {house_sizes.max():.0f} sq ft")
print(f"House prices range: ${house_prices.min():,.0f} – ${house_prices.max():,.0f}")

# =============================================================================
# Step 3: Prepare the data for scikit-learn
# =============================================================================
# Scikit-learn's models expect input (X) as a 2-D array (matrix), even when
# we only have one feature. We reshape house_sizes from shape (150,) to (150, 1).

X = house_sizes.reshape(-1, 1)             # Feature matrix: each row is one house's size
y = house_prices                           # Target vector: each element is that house's price

# Split the data: 80% goes to training the model, 20% is kept to test it
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,        # 20% of data → test set
    random_state=42       # Fixed seed so the split is always the same
)

print(f"\nTraining set: {len(X_train)} houses")
print(f"Test set    : {len(X_test)} houses")

# =============================================================================
# Step 4: Train the Linear Regression model
# =============================================================================
# LinearRegression finds the line y = m*x + b that best fits the training data
# by minimising the sum of squared differences between actual and predicted prices.

model = LinearRegression()                 # Create the model object
model.fit(X_train, y_train)               # Train: learn the slope (m) and intercept (b)

# Retrieve the learned parameters
slope = model.coef_[0]                    # m — how many $ the price increases per sq ft
intercept = model.intercept_              # b — base price when size = 0 (theoretical)

print("\n--- Learned Model Parameters ---")
print(f"  Price per sq ft (slope)    : ${slope:,.2f}")
print(f"  Base price (intercept)     : ${intercept:,.2f}")
print(f"  Model equation             : Price = {slope:.2f} × Size + {intercept:.2f}")

# =============================================================================
# Step 5: Make predictions
# =============================================================================
# Use the trained model to predict prices for the test set houses.

y_pred = model.predict(X_test)            # Predict prices for every house in the test set

# Also predict a few specific house sizes so we can show concrete examples
example_sizes = np.array([[800], [1500], [2200], [3000]])   # 4 example house sizes
example_prices = model.predict(example_sizes)               # Predicted prices for each

print("\n--- Example Predictions ---")
for size, price in zip(example_sizes.flatten(), example_prices):
    print(f"  House size: {size:>5} sq ft  →  Predicted price: ${price:>10,.2f}")

# =============================================================================
# Step 6: Evaluate the model
# =============================================================================
# We use three standard metrics to measure how good our predictions are:
#
#  • MAE  (Mean Absolute Error)      — average absolute difference in dollars.
#                                      Lower is better.
#  • RMSE (Root Mean Squared Error)  — similar to MAE but penalises large errors more.
#                                      Lower is better.
#  • R²   (R-squared / coefficient of determination) — proportion of price variation
#                                      explained by house size. Ranges 0–1; 1 is perfect.

mae  = mean_absolute_error(y_test, y_pred)                   # Mean Absolute Error
rmse = np.sqrt(mean_squared_error(y_test, y_pred))           # Root Mean Squared Error
r2   = r2_score(y_test, y_pred)                              # R² score

print("\n--- Model Evaluation (on test set) ---")
print(f"  Mean Absolute Error  (MAE) : ${mae:>10,.2f}")
print(f"  Root Mean Sq. Error (RMSE) : ${rmse:>10,.2f}")
print(f"  R² Score                   :  {r2:.4f}  (1.0 = perfect fit)")

# Provide a plain-English interpretation of R²
if r2 >= 0.95:
    interpretation = "Excellent fit — the model explains the data very well."
elif r2 >= 0.80:
    interpretation = "Good fit — house size is a strong predictor of price."
elif r2 >= 0.60:
    interpretation = "Moderate fit — house size partially explains price variation."
else:
    interpretation = "Weak fit — other features likely needed to improve predictions."

print(f"  Interpretation             : {interpretation}")
print("=" * 55)

# =============================================================================
# Step 7: Visualise the results
# =============================================================================
# A scatter plot of all data points, overlaid with the regression line,
# helps us see how well the line captures the trend in the data.

plt.figure(figsize=(9, 5))                # Create a figure 9 inches wide, 5 inches tall

# Plot the training data as blue dots
plt.scatter(X_train, y_train,
            color="steelblue", alpha=0.6, s=40, label="Training data")

# Plot the test data as orange dots so we can distinguish them
plt.scatter(X_test, y_test,
            color="darkorange", alpha=0.8, s=50, label="Test data")

# Draw the regression line across the full range of house sizes
x_line = np.linspace(house_sizes.min(), house_sizes.max(), 200).reshape(-1, 1)  # 200 evenly spaced sizes
y_line = model.predict(x_line)           # Predicted price for each point on the line

plt.plot(x_line, y_line,
         color="crimson", linewidth=2, label="Regression line")   # Red regression line

# Labels, title, and legend
plt.xlabel("House Size (sq ft)", fontsize=12)         # X-axis label
plt.ylabel("House Price ($)", fontsize=12)            # Y-axis label
plt.title("Linear Regression: House Price vs. Size", fontsize=14)  # Chart title
plt.legend(fontsize=10)                               # Show the legend
plt.tight_layout()                                    # Adjust spacing so nothing is clipped

# Save the plot as a PNG file in the same directory as this script
plt.savefig("linear_regression/house_price_regression.png", dpi=150)
print("\nPlot saved to: linear_regression/house_price_regression.png")

plt.show()                                            # Display the plot interactively (if possible)
