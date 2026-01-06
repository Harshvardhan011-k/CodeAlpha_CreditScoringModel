import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import requests
import os
from io import BytesIO
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, roc_curve

# Set random seed for reproducibility
np.random.seed(42)

def load_data():
    print("--- 1. Data Loading ---")
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00350/default%20of%20credit%20card%20clients.xls"
    try:
        response = requests.get(url)
        df = pd.read_excel(BytesIO(response.content), header=1)
        print(f"Dataset Shape: {df.shape}")
        print("\nColumn Names:")
        print(df.columns.tolist())
        print("\nBasic Statistics:")
        print(df.describe().to_string())
        
        # Rename target column for convenience
        df = df.rename(columns={'default payment next month': 'target'})
        return df
    except Exception as e:
        print(f"Error loading data: {e}")
        return None

def preprocess_data(df):
    print("\n--- 2. Data Preprocessing ---")
    
    # Check for missing values
    print(f"Missing values:\n{df.isnull().sum().sum()}")
    
    # Sex (1 = male; 2 = female)
    # Education (1 = graduate school; 2 = university; 3 = high school; 4 = others)
    # Marriage (1 = married; 2 = single; 3 = others)
    
    # Handle anomalous values in categorical variables (based on dataset documentation)
    # Education: 0, 5, 6 are not documented, mapping them to 4 (others)
    df['EDUCATION'] = df['EDUCATION'].replace([0, 5, 6], 4)
    # Marriage: 0 is not documented, mapping to 3 (others)
    df['MARRIAGE'] = df['MARRIAGE'].replace(0, 3)
    
    # Features and Target
    X = df.drop(['ID', 'target'], axis=1)
    y = df['target']
    
    # Train-Test Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Scaling numerical features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train, X_test, X_train_scaled, X_test_scaled, y_train, y_test

def feature_engineering(X_train, X_test):
    print("\n--- 3. Feature Engineering ---")
    
    # Copy to avoid modifying original
    X_train_fe = X_train.copy()
    X_test_fe = X_test.copy()
    
    # Define bill and pay columns
    bill_cols = [f'BILL_AMT{i}' for i in range(1, 7)]
    pay_cols = [f'PAY_AMT{i}' for i in range(1, 7)]
    pay_delay_cols = [f'PAY_{i}' for i in [0, 2, 3, 4, 5, 6]]
    
    # Total Bill Amount
    X_train_fe['TOTAL_BILL'] = X_train_fe[bill_cols].sum(axis=1)
    X_test_fe['TOTAL_BILL'] = X_test_fe[bill_cols].sum(axis=1)
    
    # Total Payment Amount
    X_train_fe['TOTAL_PAY'] = X_train_fe[pay_cols].sum(axis=1)
    X_test_fe['TOTAL_PAY'] = X_test_fe[pay_cols].sum(axis=1)
    
    # Avg Payment Delay
    X_train_fe['AVG_DELAY'] = X_train_fe[pay_delay_cols].mean(axis=1)
    X_test_fe['AVG_DELAY'] = X_test_fe[pay_delay_cols].mean(axis=1)
    
    # Credit Utilization (Latest Bill / Credit Limit)
    X_train_fe['UTILIZATION'] = X_train_fe['BILL_AMT1'] / X_train_fe['LIMIT_BAL']
    X_test_fe['UTILIZATION'] = X_test_fe['BILL_AMT1'] / X_test_fe['LIMIT_BAL']
    
    # Scale FE features
    scaler = StandardScaler()
    X_train_fe_scaled = scaler.fit_transform(X_train_fe)
    X_test_fe_scaled = scaler.transform(X_test_fe)
    
    return X_train_fe, X_test_fe, X_train_fe_scaled, X_test_fe_scaled

def build_and_evaluate_models(X_train, X_test, y_train, y_test):
    print("\n--- 4 & 5. Model Building and Evaluation ---")
    
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
    }
    
    results = []
    plt.figure(figsize=(10, 8))
    
    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        
        metrics = {
            "Model": name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred),
            "Recall": recall_score(y_test, y_pred),
            "F1-Score": f1_score(y_test, y_pred),
            "ROC-AUC": roc_auc_score(y_test, y_prob)
        }
        results.append(metrics)
        
        # ROC Curve
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        plt.plot(fpr, tpr, label=f'{name} (AUC = {metrics["ROC-AUC"]:.2f})')
        
        # Confusion Matrix
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title(f'Confusion Matrix - {name}')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        filename = f'cm_{name.lower().replace(" ", "_")}.png'
        plt.savefig(filename)
        print(f"Saved confusion matrix to {filename}")
        plt.close()

    # Finalize ROC plot
    plt.figure(1)
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves')
    plt.legend()
    plt.savefig('roc_curves.png')
    print("Saved ROC curves to roc_curves.png")
    
    return pd.DataFrame(results), models

def explain_model(best_model, feature_names):
    print("\n--- 7. Model Explainability ---")
    
    if hasattr(best_model, 'feature_importances_'):
        importances = best_model.feature_importances_
    elif hasattr(best_model, 'coef_'):
        importances = np.abs(best_model.coef_[0])
    else:
        print("Model does not support extraction of importances/coefficients.")
        return

    feat_imp = pd.Series(importances, index=feature_names).sort_values(ascending=False)
    
    plt.figure(figsize=(10, 6))
    feat_imp.head(10).plot(kind='barh')
    plt.title("Top 10 Important Features")
    plt.gca().invert_yaxis()
    plt.savefig('feature_importance.png')
    print("Saved feature importance to feature_importance.png")
    
    print("\nTop 5 Important Features:")
    print(feat_imp.head(5))

def main():
    df = load_data()
    if df is not None:
        X_train, X_test, X_train_s, X_test_s, y_train, y_test = preprocess_data(df)
        X_train_fe, X_test_fe, X_train_fe_s, X_test_fe_s = feature_engineering(X_train, X_test)
        
        # Using engineered features for modeling
        results_df, models = build_and_evaluate_models(X_train_fe_s, X_test_fe_s, y_train, y_test)
        
        print("\n--- 6. Model Comparison ---")
        print(results_df.to_string(index=False))
        
        best_model_name = results_df.sort_values(by='F1-Score', ascending=False).iloc[0]['Model']
        print(f"\nBest Model based on F1-Score: {best_model_name}")
        
        explain_model(models[best_model_name], X_train_fe.columns)
        
        print("\n--- Conclusion ---")
        print(f"The {best_model_name} model was selected as it provides the best balance between precision and recall (F1-score).")
        print("Payment history (delay features) and credit utilization are among the most significant indicators of creditworthiness.")

if __name__ == "__main__":
    main()
