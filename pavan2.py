import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Models
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB

# -------------------------
# PAGE CONFIG
# -------------------------
st.set_page_config(page_title="Student ML Dashboard", layout="wide")
st.title("🎓 Student Performance ML Dashboard")
st.markdown("---")

# -------------------------
# LOAD & CLEAN DATA
# -------------------------
@st.cache_data
def load_data():
    try:
        df = pd.read_csv("students.csv")
        # Drop rows with any missing values (or you can impute)
        df = df.dropna()
        return df
    except FileNotFoundError:
        st.error("❌ students.csv not found. Please make sure the file is in the same directory.")
        st.stop()

df = load_data()

# -------------------------
# SIDEBAR
# -------------------------
page = st.sidebar.selectbox("Navigation", [
    "Overview & EDA",
    "Data Visualization",
    "ML Models",
    "Model Comparison",
    "Predict New Case"
])

# -------------------------
# PREPROCESSING (ENCODING & SCALING)
# -------------------------
df_clean = df.copy()

# Encode categorical columns
label_encoders = {}
for col in df_clean.select_dtypes(include='object').columns:
    le = LabelEncoder()
    df_clean[col] = le.fit_transform(df_clean[col])
    label_encoders[col] = le   # store for later use in prediction

# Target selection
target = st.sidebar.selectbox("Select Target Column", df_clean.columns)

X = df_clean.drop(target, axis=1)
y = df_clean[target]

# Train-test split BEFORE scaling (to avoid data leakage)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scale features – fit on train only, then transform both
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# -------------------------
# 1. OVERVIEW & EDA
# -------------------------
if page == "Overview & EDA":
    st.header("📊 Overview & EDA")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Dataset Preview")
        st.write(df.head())
    with col2:
        st.subheader("Dataset Shape")
        st.write(df.shape)

    st.subheader("Missing Values (after dropping)")
    st.write(df.isnull().sum())  # should be all zeros now

    st.subheader("Statistical Summary")
    st.write(df.describe())

# -------------------------
# 2. DATA VISUALIZATION (with improvements)
# -------------------------
elif page == "Data Visualization":
    st.header("📈 Data Visualization")

    viz = st.selectbox("Select Visualization", [
        "Histogram", "Boxplot", "Countplot", "Heatmap",
        "Pairplot", "Scatter", "Line", "Bar", "Violin", "Distribution"
    ])

    if viz in ["Histogram", "Boxplot", "Countplot", "Line", "Bar", "Violin", "Distribution"]:
        col = st.selectbox("Select Column", df.columns)
        fig, ax = plt.subplots()
        if viz == "Histogram":
            ax.hist(df[col])
        elif viz == "Boxplot":
            sns.boxplot(x=df[col], ax=ax)
        elif viz == "Countplot":
            sns.countplot(x=df[col], ax=ax)
        elif viz == "Line":
            ax.plot(df[col])
        elif viz == "Bar":
            df[col].value_counts().plot(kind='bar', ax=ax)
        elif viz == "Violin":
            sns.violinplot(x=df[col], ax=ax)
        elif viz == "Distribution":
            sns.histplot(df[col], kde=True, ax=ax)
        st.pyplot(fig)

    elif viz == "Heatmap":
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.heatmap(df_clean.corr(), annot=True, fmt=".2f", ax=ax)
        st.pyplot(fig)

    elif viz == "Pairplot":
        st.write("Pairplot (may take a moment)")
        pair_fig = sns.pairplot(df_clean)
        st.pyplot(pair_fig.fig)   # correct way to display pairplot

    elif viz == "Scatter":
        col_x = st.selectbox("X-axis", df.columns, index=0)
        col_y = st.selectbox("Y-axis", df.columns, index=1 if len(df.columns) > 1 else 0)
        fig, ax = plt.subplots()
        ax.scatter(df[col_x], df[col_y])
        ax.set_xlabel(col_x)
        ax.set_ylabel(col_y)
        st.pyplot(fig)

# -------------------------
# 3. ML MODELS (single model)
# -------------------------
elif page == "ML Models":
    st.header("🤖 ML Models")

    model_name = st.selectbox("Choose Model", [
        "Logistic Regression", "Decision Tree", "Random Forest", "SVM", "Naive Bayes"
    ])

    if model_name == "Logistic Regression":
        model = LogisticRegression(max_iter=1000)
    elif model_name == "Decision Tree":
        model = DecisionTreeClassifier()
    elif model_name == "Random Forest":
        model = RandomForestClassifier()
    elif model_name == "SVM":
        model = SVC()
    else:
        model = GaussianNB()

    model.fit(X_train_scaled, y_train)
    preds = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, preds)

    st.subheader(f"Accuracy: {acc:.2f}")

    st.subheader("Confusion Matrix")
    cm = confusion_matrix(y_test, preds)
    fig, ax = plt.subplots()
    sns.heatmap(cm, annot=True, fmt='d', ax=ax)
    st.pyplot(fig)

    st.subheader("Classification Report")
    st.text(classification_report(y_test, preds))

# -------------------------
# 4. MODEL COMPARISON
# -------------------------
elif page == "Model Comparison":
    st.header("📊 Model Comparison")

    models = {
        "Logistic": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(),
        "Random Forest": RandomForestClassifier(),
        "SVM": SVC(),
        "Naive Bayes": GaussianNB()
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        preds = model.predict(X_test_scaled)
        results[name] = accuracy_score(y_test, preds)

    st.write("Accuracy Scores:")
    st.write(results)

    fig, ax = plt.subplots()
    ax.barh(list(results.keys()), list(results.values()))
    ax.set_xlabel("Accuracy")
    st.pyplot(fig)

    # Download results
    csv_data = pd.DataFrame(results.items(), columns=["Model", "Accuracy"]).to_csv(index=False)
    st.download_button("Download Results as CSV", csv_data, "model_results.csv", "text/csv")

# -------------------------
# 5. PREDICT NEW CASE
# -------------------------
elif page == "Predict New Case":
    st.header("🔮 Predict New Case")
    st.info("Enter numeric values for each feature (encoded categories if original was categorical).")

    # Collect input for each feature (same order as X.columns)
    input_data = []
    for col in X.columns:
        val = st.number_input(f"Enter {col}", value=0.0, step=0.1)
        input_data.append(val)

    # Train all models and pick the best (using scaled training data)
    models = {
        "Logistic": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(),
        "Random Forest": RandomForestClassifier(),
        "SVM": SVC(),
        "Naive Bayes": GaussianNB()
    }

    best_acc = 0
    best_model = None
    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        preds = model.predict(X_test_scaled)
        acc = accuracy_score(y_test, preds)
        if acc > best_acc:
            best_acc = acc
            best_model = model

    if st.button("Predict"):
        # Scale the input using the same scaler
        input_scaled = scaler.transform([input_data])
        prediction = best_model.predict(input_scaled)
        st.success(f"Prediction: {prediction[0]}")
        st.caption(f"(Best model accuracy: {best_acc:.2f})")