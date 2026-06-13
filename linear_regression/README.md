# Linear Regression — House Price Prediction

## What is Linear Regression?

**Linear regression** is one of the simplest and most widely used machine learning algorithms. It models the relationship between one or more *input variables* (features) and a continuous *output variable* (target) by fitting a straight line through the data.

The equation for **simple linear regression** (one feature) is:

```
y = m × x + b
```

| Symbol | Meaning |
|--------|---------|
| `y` | Predicted value (e.g., house price) |
| `x` | Input feature (e.g., house size in sq ft) |
| `m` | Slope — how much `y` changes per unit increase in `x` |
| `b` | Intercept — the value of `y` when `x = 0` |

The algorithm learns the best values for `m` and `b` by **minimising the sum of squared errors** between its predictions and the actual values in the training data.

---

## Use Case: Predicting House Prices

**Goal:** Given the size of a house in square feet, predict its sale price in dollars.

This is a classic real-world application of linear regression:

- **Feature (x):** House size (sq ft) — a single numerical input
- **Target (y):** House price ($) — the value we want to predict

### Why is this a good fit for linear regression?
- There is a clear, intuitive positive relationship: larger houses tend to cost more.
- The relationship is approximately linear over typical house sizes.
- It is easy to visualise and explain to beginners.

### Dataset
The script generates a **realistic synthetic dataset** of 150 houses:
- Sizes range from ~500 to ~3,500 sq ft
- Prices follow the rule: `price = $50 × size + $30,000 + random_noise`
- Random noise (std dev ≈ $15,000) simulates real market variation

Using a fixed random seed (`np.random.seed(42)`) ensures the data is **identical every time** the script is run.

---

## How to Run

### 1. Install dependencies

```bash
pip install numpy matplotlib scikit-learn
```

### 2. Run the script

From the **root of the repository**, run:

```bash
python linear_regression/house_price_prediction.py
```

### 3. Expected output

```
=======================================================
  House Price Prediction — Linear Regression Demo
=======================================================

Dataset contains 150 houses.
House sizes range: 521 – 3477 sq ft
House prices range: $32,588 – $245,791

Training set: 120 houses
Test set    : 30 houses

--- Learned Model Parameters ---
  Price per sq ft (slope)    : $50.06
  Base price (intercept)     : $30,449.90
  Model equation             : Price = 50.06 × Size + 30449.90

--- Example Predictions ---
  House size:   800 sq ft  →  Predicted price: $ 70,496.66
  House size:  1500 sq ft  →  Predicted price: $105,537.57
  House size:  2200 sq ft  →  Predicted price: $140,578.49
  House size:  3000 sq ft  →  Predicted price: $180,625.25

--- Model Evaluation (on test set) ---
  Mean Absolute Error  (MAE) : $ 12,303.48
  Root Mean Sq. Error (RMSE) : $ 15,785.34
  R² Score                   :  0.8685  (1.0 = perfect fit)
  Interpretation             : Good fit — house size is a strong predictor of price.
=======================================================

Plot saved to: linear_regression/house_price_regression.png
```

A plot (`house_price_regression.png`) will also be saved showing the data and the regression line.

---

## How to Interpret the Results

### Model parameters
| Parameter | What it means |
|-----------|--------------|
| **Slope (~$50/sq ft)** | Each additional square foot adds approximately $50 to the predicted price. |
| **Intercept (~$30,000)** | The theoretical base cost even before accounting for size (overhead, land, etc.). |

### Evaluation metrics
| Metric | What it means | Good value |
|--------|--------------|-----------|
| **MAE** (Mean Absolute Error) | On average, predictions are off by this many dollars | Lower is better |
| **RMSE** (Root Mean Squared Error) | Like MAE, but large errors are penalised more | Lower is better |
| **R²** (R-squared) | Fraction of price variation explained by house size alone (0 = none, 1 = perfect) | Closer to 1 |

An **R² of ~0.87** means that house size explains about **87% of the variation** in house prices in this dataset — a good result for a single-feature model.

### The regression plot
- **Blue dots** — training data (used to learn the line)
- **Orange dots** — test data (unseen during training; used for evaluation)
- **Red line** — the learned regression line

If the line passes through the middle of the data cloud, the model is capturing the trend well.

---

## Files

| File | Description |
|------|-------------|
| `house_price_prediction.py` | Main Python script — data generation, training, evaluation, and plotting |
| `house_price_regression.png` | Scatter plot with regression line (generated when the script runs) |
| `README.md` | This documentation file |
