import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import requests
from io import BytesIO
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, roc_curve

st.set_page_config(page_title="Creditworthiness Predictor", layout="wide")

st.title("💳 Credit Card Default Prediction Dashboard")
st.markdown("""
This application predicts whether a credit card client will default on payment using real-world data from the UCI Machine Learning Repository.
""")

@st.cache_data
def load_data():
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00350/default%20of%20credit%20card%20clients.xls"
    response = requests.get(url)
    df = pd.read_excel(BytesIO(response.content), header=1)
    df = df.rename(columns={'default payment next month': 'target'})
    return df

@st.cache_data
def preprocess_and_feature_engineering(df):
    # Data Cleaning
    df['EDUCATION'] = df['EDUCATION'].replace([0, 5, 6], 4)
    df['MARRIAGE'] = df['MARRIAGE'].replace(0, 3)
    
    # Feature Engineering
    bill_cols = [f'BILL_AMT{i}' for i in range(1, 7)]
    pay_cols = [f'PAY_AMT{i}' for i in range(1, 7)]
    pay_delay_cols = [f'PAY_{i}' for i in [0, 2, 3, 4, 5, 6]]
    
    df['TOTAL_BILL'] = df[bill_cols].sum(axis=1)
    df['TOTAL_PAY'] = df[pay_cols].sum(axis=1)
    df['AVG_DELAY'] = df[pay_delay_cols].mean(axis=1)
    df['UTILIZATION'] = df['BILL_AMT1'] / df['LIMIT_BAL']
    
    X = df.drop(['ID', 'target'], axis=1)
    y = df['target']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train, X_test, X_train_scaled, X_test_scaled, y_train, y_test, X.columns

# Sidebar for options
st.sidebar.header("Settings")
show_raw_data = st.sidebar.checkbox("Show Raw Data")

# Load and Preprocess
try:
    with st.spinner("Loading and preprocessing data..."):
        df_raw = load_data()
        X_train, X_test, X_train_s, X_test_s, y_train, y_test, feat_names = preprocess_and_feature_engineering(df_raw)
    
    if show_raw_data:
        st.subheader("Raw Data Preview")
        st.dataframe(df_raw.head(10))

    # Model Comparison Section
    st.header("📈 Model Performance Comparison")
    
    @st.cache_resource
    def train_models(X_train_s, y_train, X_test_s, y_test):
        models = {
            "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
            "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
            "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
        }
        
        results = []
        trained_models = {}
        
        for name, model in models.items():
            model.fit(X_train_s, y_train)
            y_pred = model.predict(X_test_s)
            y_prob = model.predict_proba(X_test_s)[:, 1]
            
            metrics = {
                "Model": name,
                "Accuracy": accuracy_score(y_test, y_pred),
                "Precision": precision_score(y_test, y_pred),
                "Recall": recall_score(y_test, y_pred),
                "F1-Score": f1_score(y_test, y_pred),
                "ROC-AUC": roc_auc_score(y_test, y_prob),
                "probs": y_prob,
                "preds": y_pred
            }
            results.append(metrics)
            trained_models[name] = model
            
        return pd.DataFrame(results), trained_models

    results_df, trained_models = train_models(X_train_s, y_train, X_test_s, y_test)
    
    # Clean results for display
    display_results = results_df.drop(['probs', 'preds'], axis=1)
    st.table(display_results.style.highlight_max(axis=0, subset=['Accuracy', 'F1-Score', 'ROC-AUC'], color='lightgreen'))

    # Model Detail Section
    st.header("🔍 Model Details & Visualizations")
    selected_model_name = st.selectbox("Select a model to view details:", results_df['Model'])
    
    selected_result = results_df[results_df['Model'] == selected_model_name].iloc[0]
    model_obj = trained_models[selected_model_name]
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Confusion Matrix")
        fig_cm, ax_cm = plt.subplots()
        cm = confusion_matrix(y_test, selected_result['preds'])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax_cm)
        ax_cm.set_ylabel('Actual')
        ax_cm.set_xlabel('Predicted')
        st.pyplot(fig_cm)

    with col2:
        st.subheader("ROC Curve")
        fig_roc, ax_roc = plt.subplots()
        fpr, tpr, _ = roc_curve(y_test, selected_result['probs'])
        ax_roc.plot(fpr, tpr, label=f'AUC = {selected_result["ROC-AUC"]:.3f}')
        ax_roc.plot([0, 1], [0, 1], 'k--')
        ax_roc.set_xlabel('False Positive Rate')
        ax_roc.set_ylabel('True Positive Rate')
        ax_roc.legend()
        st.pyplot(fig_roc)

    st.header("💡 Feature Importance")
    importances = None
    if hasattr(model_obj, 'feature_importances_'):
        importances = model_obj.feature_importances_
    elif hasattr(model_obj, 'coef_'):
        importances = np.abs(model_obj.coef_[0])
        
    if importances is not None:
        feat_imp = pd.Series(importances, index=feat_names).sort_values(ascending=False).head(10)
        fig_imp, ax_imp = plt.subplots(figsize=(10, 6))
        feat_imp.plot(kind='barh', ax=ax_imp)
        ax_imp.invert_yaxis()
        ax_imp.set_title(f"Top 10 Important Features ({selected_model_name})")
        st.pyplot(fig_imp)
        
    st.sidebar.markdown("---")
    st.sidebar.info(f"**Best Model:** {results_df.sort_values(by='F1-Score', ascending=False).iloc[0]['Model']}")

    # --- Manual Prediction Section ---
    st.header("🔮 Manual Prediction")
    st.markdown("Enter client details below to predict creditworthiness.")
    
    with st.expander("Client Information Form"):
        col_m1, col_m2, col_m3 = st.columns(3)
        with col_m1:
            limit_bal = st.number_input("Credit Limit Balance", min_value=0, value=50000)
            sex = st.selectbox("Sex", options=[(1, "Male"), (2, "Female")], format_func=lambda x: x[1])[0]
            education = st.selectbox("Education", options=[(1, "Grad School"), (2, "University"), (3, "High School"), (4, "Others")], format_func=lambda x: x[1])[0]
            marriage = st.selectbox("Marriage", options=[(1, "Married"), (2, "Single"), (3, "Others")], format_func=lambda x: x[1])[0]
            age = st.slider("Age", 18, 100, 30)

        with col_m2:
            st.write("**Payment Status (Last 6 Months)**")
            st.caption("-1=Pay duly, 1=Delay 1mo, 2=Delay 2mo, etc.")
            pay_0 = st.number_input("Latest Status (PAY_0)", -2, 8, 0)
            pay_2 = st.number_input("Status -1mo (PAY_2)", -2, 8, 0)
            pay_3 = st.number_input("Status -2mo (PAY_3)", -2, 8, 0)
            pay_4 = st.number_input("Status -3mo (PAY_4)", -2, 8, 0)
            pay_5 = st.number_input("Status -4mo (PAY_5)", -2, 8, 0)
            pay_6 = st.number_input("Status -5mo (PAY_6)", -2, 8, 0)

        with col_m3:
            st.write("**Latest Bill & Payment**")
            bill_amt1 = st.number_input("Latest Bill Amount (BILL_AMT1)", value=2000)
            pay_amt1 = st.number_input("Latest Payment Amount (PAY_AMT1)", value=1000)
            st.caption("Other bill/pay amounts will be estimated as 0 for this quick check.")

    if st.button("Predict Creditworthiness"):
        # Create input array (23 base features)
        # Note: We need to match the feature names used during training (feat_names)
        # base_features = [LIMIT_BAL, SEX, EDUCATION, MARRIAGE, AGE, PAY_0, PAY_2, PAY_3, PAY_4, PAY_5, PAY_6, 
        #                  BILL_AMT1, BILL_AMT2, BILL_AMT3, BILL_AMT4, BILL_AMT5, BILL_AMT6, 
        #                  PAY_AMT1, PAY_AMT2, PAY_AMT3, PAY_AMT4, PAY_AMT5, PAY_AMT6]
        
        # Mapping inputs to the standard 23 features
        input_data = {
            'LIMIT_BAL': limit_bal, 'SEX': sex, 'EDUCATION': education, 'MARRIAGE': marriage, 'AGE': age,
            'PAY_0': pay_0, 'PAY_2': pay_2, 'PAY_3': pay_3, 'PAY_4': pay_4, 'PAY_5': pay_5, 'PAY_6': pay_6,
            'BILL_AMT1': bill_amt1, 'BILL_AMT2': 0, 'BILL_AMT3': 0, 'BILL_AMT4': 0, 'BILL_AMT5': 0, 'BILL_AMT6': 0,
            'PAY_AMT1': pay_amt1, 'PAY_AMT2': 0, 'PAY_AMT3': 0, 'PAY_AMT4': 0, 'PAY_AMT5': 0, 'PAY_AMT6': 0
        }
        
        # Feature Engineering for the input
        bill_cols = [f'BILL_AMT{i}' for i in range(1, 7)]
        pay_cols = [f'PAY_AMT{i}' for i in range(1, 7)]
        pay_delay_cols = [f'PAY_{i}' for i in [0, 2, 3, 4, 5, 6]]
        
        # Correctly order base features
        base_feat_vals = [input_data[f] for f in feat_names[:23]]
        
        # Create a DF for easy engineering
        input_df = pd.DataFrame([base_feat_vals], columns=feat_names[:23])
        input_df['TOTAL_BILL'] = input_df[bill_cols].sum(axis=1)
        input_df['TOTAL_PAY'] = input_df[pay_cols].sum(axis=1)
        input_df['AVG_DELAY'] = input_df[pay_delay_cols].mean(axis=1)
        input_df['UTILIZATION'] = input_df['BILL_AMT1'] / input_df['LIMIT_BAL']
        
        # Scaling
        # Re-using the training scaler would be better, but we can fit on X_train for simplicity here
        scaler = StandardScaler()
        scaler.fit(X_train) # X_train from load_data
        input_scaled = scaler.transform(input_df)
        
        # Prediction
        prediction = model_obj.predict(input_scaled)[0]
        prob = model_obj.predict_proba(input_scaled)[0][1]
        
        if prediction == 1:
            st.error(f"### Prediction: **Default Likely** (Probability: {prob:.2%})")
            st.warning("Assessment: The client is considered NOT creditworthy.")
        else:
            st.success(f"### Prediction: **No Default Expected** (Probability: {1-prob:.2%})")
            st.info("Assessment: The client is considered creditworthy.")

except Exception as e:
    st.error(f"An error occurred: {e}")
    st.exception(e)
