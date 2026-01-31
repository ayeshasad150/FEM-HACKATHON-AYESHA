import pandas as pd 
import streamlit as st
import seaborn as sns
import matplotlib.pyplot as plt

file = st.file_uploader("Upload your CSV file")
if file is not None:
    df = pd.read_csv(file)
    # Continue with your processing


if file is not None:
    df = pd.read_csv(file)

    st.subheader("📄 Dataset Preview")
    st.dataframe(df.head())

    # Dataset Summary
    st.subheader("📌 Dataset Summary")
    col1, col2, col3 = st.columns(3)
    col1.metric("Rows", df.shape[0])
    col2.metric("Columns", df.shape[1])
    col3.metric("Missing Values", df.isnull().sum().sum())

    # Check missing values per column
    st.write("Missing Values by Column:")
    st.dataframe(df.isnull().sum())

    # Duplicate check
    st.write("Duplicate Records:")
    st.write(df.duplicated().sum())

    # Drop duplicates
    df.drop_duplicates(inplace=True)
    st.write("After removing duplicates, rows:", df.shape[0])


# Target column: let's assume 'shortlisted' (1=Yes, 0=No)
st.subheader("📊 Shortlisted vs Non-Shortlisted")
if "shortlisted" in df.columns:
    st.bar_chart(df['shortlisted'].value_counts())

# Key variables
st.write("Numerical Columns:", df.select_dtypes(include=["int64","float64"]).columns.tolist())
st.write("Categorical Columns:", df.select_dtypes(include=["object"]).columns.tolist())

# defin numericals values
numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
df = pd.read_csv(file)  # or however you get your DataFrame

# Numerical features
st.header("🔹 Numerical Features Distribution")
for col in numeric_cols:
    st.subheader(f"{col} Distribution")
    fig, ax = plt.subplots(1,2, figsize=(10,4))
    sns.histplot(df[col].dropna(), ax=ax[0], kde=True)
    sns.boxplot(x=df[col], ax=ax[1])
    st.pyplot(fig)

# Categorical features
cat_cols = df.select_dtypes(include=["object"]).columns.tolist()
st.header("🔹 Categorical Features Distribution")
for col in cat_cols:
    st.subheader(f"{col} Frequency")
    fig, ax = plt.subplots(figsize=(6,4))
    df[col].value_counts().plot(kind="bar", ax=ax)
    ax.set_ylabel("Count")
    st.pyplot(fig)


st.header("🔹 Bivariate Analysis with Target")

# Example: AI Score vs Shortlisted
if "ai_score" in df.columns and "shortlisted" in df.columns:
    st.subheader("AI Score by Shortlisted")
    fig, ax = plt.subplots(figsize=(6,4))
    sns.boxplot(x="shortlisted", y="ai_score", data=df, ax=ax)
    st.pyplot(fig)

# Example: Experience vs Shortlisted
if "experience" in df.columns:
    st.subheader("Experience by Shortlisted")
    fig, ax = plt.subplots(figsize=(6,4))
    sns.boxplot(x="shortlisted", y="experience", data=df, ax=ax)
    st.pyplot(fig)


# Correlation heatmap for numeric features
st.subheader("Correlation Heatmap")
fig, ax = plt.subplots(figsize=(8,6))
sns.heatmap(df[numeric_cols].corr(), annot=True, cmap="coolwarm", ax=ax)
st.pyplot(fig)

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split

st.header("📌 Data Preprocessing")

# Encode categorical variables
le_dict = {}
for col in cat_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    le_dict[col] = le

# Scale numeric columns
scaler = StandardScaler()
df[numeric_cols] = scaler.fit_transform(df[numeric_cols])

st.write("Data after preprocessing:")
st.dataframe(df.head())


from sklearn.model_selection import cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier

X = df.drop("shortlisted", axis=1)
y = df["shortlisted"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

models = {
    "Logistic Regression": LogisticRegression(),
    "Random Forest": RandomForestClassifier(),
    "SVM": SVC(),
    "Decision Tree": DecisionTreeClassifier(),
    "KNN": KNeighborsClassifier()
}

st.header("📊 Model Performance")
results = []
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    results.append([name, acc, prec, rec, f1])

results_df = pd.DataFrame(results, columns=["Model", "Accuracy", "Precision", "Recall", "F1"])
st.dataframe(results_df)


st.header("📝 Predict Shortlisting")
if st.button("Predict Example Candidate"):
    example = X_test.iloc[0].values.reshape(1, -1)
    prediction = models["Random Forest"].predict(example)[0]
    st.write("Predicted Shortlisting:", "Yes" if prediction==1 else "No")
