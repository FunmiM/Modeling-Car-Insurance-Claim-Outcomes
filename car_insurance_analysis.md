# 🚗 Car Insurance Claim Prediction — Univariate Logistic Regression

## Overview

This project uses logistic regression to identify which single customer attribute best predicts whether a car insurance customer will file a claim. Rather than building one complex model, each variable is tested independently so we can clearly see which one carries the most predictive power on its own.

**Dataset:** 10,000 car insurance customers, 16 features, 1 binary outcome (`0` = no claim, `1` = claim filed).

---

## Dataset Features

| Feature | Type | Description |
|---|---|---|
| `age` | Numeric | Age group of the customer |
| `gender` | Binary | Customer gender |
| `driving_experience` | Categorical | Years of driving (e.g. 0–9y, 10–19y) |
| `education` | Categorical | Highest education level |
| `income` | Categorical | Income bracket |
| `credit_score` | Numeric | Customer credit score (0–1 scale) |
| `vehicle_ownership` | Binary | Whether the customer owns their vehicle |
| `vehicle_year` | Categorical | Whether vehicle is before/after 2015 |
| `married` | Binary | Marital status |
| `children` | Binary | Whether customer has children |
| `postal_code` | Numeric | Customer postal code |
| `annual_mileage` | Numeric | Estimated miles driven per year |
| `vehicle_type` | Categorical | Type of vehicle (e.g. sedan, sports car) |
| `speeding_violations` | Numeric | Number of speeding violations |
| `duis` | Numeric | Number of DUI offences |
| `past_accidents` | Numeric | Number of past accidents |
| `outcome` | Binary | **Target variable** — 1 if claim filed, 0 if not |

---

## Methodology

### 1. Data Cleaning
Two columns had missing values: `credit_score` and `annual_mileage`. Both were confirmed to be approximately normally distributed (bell-shaped) using summary statistics and histograms, so missing values were filled with each column's mean.

```python
df['credit_score'] = df['credit_score'].fillna(df['credit_score'].mean())
df['annual_mileage'] = df['annual_mileage'].fillna(df['annual_mileage'].mean())
```

### 2. Univariate Logistic Regression
A separate logistic regression model was fitted for each of the 16 features using the formula:

```
outcome ~ feature
```

Logistic regression is appropriate here because the target variable (`outcome`) is binary. Each model estimates the probability that a customer will file a claim based on a single attribute.

### 3. Accuracy Calculation
Model accuracy was derived from the confusion matrix produced by each model:

```
Accuracy = (True Positives + True Negatives) / Total Predictions
```

| Term | Meaning |
|---|---|
| True Positive (TP) | Correctly predicted a claim |
| True Negative (TN) | Correctly predicted no claim |
| False Positive (FP) | Predicted a claim, but none was filed |
| False Negative (FN) | Predicted no claim, but one was filed |

---

## Results

### Accuracy by Feature

| Feature | Accuracy |
|---|---|
| **driving_experience** | **77.71% ✅ Best** |
| age | 77.47% |
| income | 74.25% |
| vehicle_ownership | 73.51% |
| credit_score | 70.54% |
| annual_mileage | 69.04% |
| gender | 68.67% |
| education | 68.67% |
| vehicle_year | 68.67% |
| married | 68.67% |
| children | 68.67% |
| postal_code | 68.67% |
| vehicle_type | 68.67% |
| speeding_violations | 68.67% |
| duis | 68.67% |
| past_accidents | 68.67% |

### Best Feature

```
best_feature    best_accuracy
driving_experience    0.7771
```

**`driving_experience`** is the single best predictor of whether a customer will file a claim, achieving **77.71% accuracy** — correctly classifying roughly 4 out of every 5 customers.

---

## Key Takeaway

Customers with less driving experience are significantly more likely to file insurance claims. This finding aligns with industry intuition: less experienced drivers face higher risk. `age` is a close second (77.47%), which makes sense as the two variables are naturally correlated.

---

## How to Run

### Requirements

```bash
pip install pandas numpy statsmodels seaborn matplotlib
```

### Steps

```bash
git clone <your-repo-url>
cd <your-repo>
python analysis.py
```

Make sure `car_insurance.csv` is in the same directory as the script.

---

## Dependencies

| Library | Purpose |
|---|---|
| `pandas` | Data loading and manipulation |
| `numpy` | Numerical operations |
| `statsmodels` | Logistic regression modelling |
| `seaborn` | Distribution plots |
| `matplotlib` | Plot rendering |

---

## File Structure

```
├── analysis.py          # Main analysis script
├── car_insurance.csv    # Dataset
└── README.md            # This file
```
