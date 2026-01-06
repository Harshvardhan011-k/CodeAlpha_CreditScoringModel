# Credit Scoring Model - CodeAlpha

This project implements a complete end-to-end machine learning solution to predict an individual’s creditworthiness using the UCI Credit Card Default Dataset.

## Features
- **Data Preprocessing**: Handling missing values, categorical encoding, and feature scaling.
- **Feature Engineering**: Creation of new predictive features such as Total Bill, Total Payment, and Average Payment Delay.
- **Multiple Classifiers**: Comparison of Logistic Regression, Decision Trees, and Random Forest.
- **Interactive Dashboard**: A Streamlit web application for real-time model evaluation and manual predictions.

## Installation
1. Clone the repository:
```bash
git clone https://github.com/Harshvardhan011-k/CodeAlpha_CreditScoringModel.git
cd CodeAlpha_CreditScoringModel
```
2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage
### Running the ML Pipeline
```bash
python credit_prediction.py
```
### Running the Web Dashboard
```bash
streamlit run app.py
```

## Dataset
Uses the [UCI Credit Card Default Dataset](https://archive.ics.uci.edu/ml/datasets/default+of+credit+card+clients).
