
# Streamlit App: Bank Customer Churn

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report, roc_curve


# Load Dataset

@st.cache_data
def load_data():
    df = pd.read_csv("BankChurners.csv")
    df = df.drop(columns=['CLIENTNUM'] + [c for c in df.columns if 'Naive_Bayes' in c])
    df['target'] = df['Attrition_Flag'].map({'Attrited Customer':1, 'Existing Customer':0})
    df['revol_utilization'] = df['Total_Revolving_Bal'] / (df['Total_Trans_Amt']+1)
    df['has_dependents'] = (df['Dependent_count'] > 0).astype(int)
    return df

df = load_data()


# Sidebar

st.sidebar.title("⚙️ Options")
page = st.sidebar.radio("Select Page", ["📊 Dataset Overview", "📈 EDA", "🤖 Modeling", "🔮 Prediction"])


# Dataset Overview

if page == "📊 Dataset Overview":
    st.title("📊 Bank Customer Churn Dataset Overview")
    st.write("Dataset Shape:", df.shape)
    st.write(df.head())

    st.write("### Target Distribution")
    st.bar_chart(df['target'].value_counts())


# EDA

elif page == "📈 EDA":
    st.title("📈 Exploratory Data Analysis")

    st.write("### Age Distribution")
    fig, ax = plt.subplots()
    sns.histplot(df['Customer_Age'], kde=True, ax=ax)
    st.pyplot(fig)

    st.write("### Churn Rate by Gender")
    fig, ax = plt.subplots()
    sns.barplot(x='Gender', y='target', data=df, ax=ax)
    st.pyplot(fig)

    st.write("### Churn Rate by Income Category")
    fig, ax = plt.subplots()
    sns.barplot(x='Income_Category', y='target', data=df, ax=ax,
                order=df['Income_Category'].value_counts().index)
    plt.xticks(rotation=45)
    st.pyplot(fig)


# Modeling

elif page == "🤖 Modeling":
    st.title("🤖 Machine Learning Models")

    # Features & Target
    X = df.drop(columns=['Attrition_Flag','target'])
    y = df['target']

    cat_cols = X.select_dtypes(include='object').columns
    num_cols = X.select_dtypes(include=np.number).columns

    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), num_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore'), cat_cols)
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)

    model_choice = st.selectbox("Choose Model", ["Logistic Regression", "Random Forest"])

    if model_choice == "Logistic Regression":
        model = Pipeline([('prep', preprocessor), ('clf', LogisticRegression(max_iter=1000))])
    else:
        model = Pipeline([('prep', preprocessor), ('clf', RandomForestClassifier(n_estimators=200, random_state=42))])

    if st.button("Train Model"):
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:,1]

        st.write("**Accuracy:**", accuracy_score(y_test, y_pred))
        st.write("**ROC_AUC:**", roc_auc_score(y_test, y_proba))

        st.text("Classification Report:\n" + classification_report(y_test, y_pred))

        # ROC Curve
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        fig, ax = plt.subplots()
        ax.plot(fpr, tpr, label=model_choice)
        ax.plot([0,1],[0,1],'--')
        ax.set_xlabel("FPR")
        ax.set_ylabel("TPR")
        ax.legend()
        st.pyplot(fig)


# Prediction


elif page == "🔮 Prediction":
    st.title("🔮 Predict Customer Churn")

    st.write("Enter customer details:")

    age = st.number_input("Customer Age", 18, 100, 35)
    gender = st.selectbox("Gender", df['Gender'].unique())
    income = st.selectbox("Income Category", df['Income_Category'].unique())
    credit_limit = st.number_input("Credit Limit", 1000, 100000, 5000)
    trans_amt = st.number_input("Total Transaction Amount", 0, 20000, 5000)
    dep_count = st.number_input("Dependent Count", 0, 5, 0)

    input_data = pd.DataFrame([{
        'Customer_Age': age,
        'Gender': gender,
        'Income_Category': income,
        'Credit_Limit': credit_limit,
        'Total_Trans_Amt': trans_amt,
        'Dependent_count': dep_count,
        'revol_utilization': 0,  # simplify
        'has_dependents': 1 if dep_count>0 else 0
    }])

    if st.button("Predict"):
        # Use RF (default)
        model = Pipeline([
            ('prep', ColumnTransformer([
                ('num', StandardScaler(), input_data.select_dtypes(include=np.number).columns),
                ('cat', OneHotEncoder(handle_unknown='ignore'), input_data.select_dtypes(include='object').columns)
            ])),
            ('clf', RandomForestClassifier(n_estimators=200, random_state=42))
        ])
        model.fit(df.drop(columns=['Attrition_Flag','target']), df['target'])
        pred = model.predict(input_data)[0]
        prob = model.predict_proba(input_data)[0][1]

        st.write("### Prediction Result:")
        if pred == 1:
            st.error(f"⚠️ Likely to Churn (Probability {prob:.2f})")
        else:
            st.success(f"✅ Likely to Stay (Probability {prob:.2f})")
