import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="EDA Dashboard", layout="wide")

st.title("📊 Exploratory Data Analysis Dashboard")

# ------------------------
# Sidebar
# ------------------------
st.sidebar.header("Upload Dataset")
file = st.sidebar.file_uploader("Upload CSV file", type=["csv"])

if file is not None:
    df = pd.read_csv(file)

    st.subheader("📄 Dataset Preview")
    st.dataframe(df.head())

    # ------------------------
    # Dataset Summary
    # ------------------------
    st.subheader("📌 Dataset Summary")

    col1, col2, col3 = st.columns(3)
    col1.metric("Rows", df.shape[0])
    col2.metric("Columns", df.shape[1])
    col3.metric("Missing Values", df.isnull().sum().sum())

    st.subheader("📊 Statistical Summary")
    st.dataframe(df.describe())

    # ------------------------
    # Numeric Columns
    # ------------------------
    numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()

    if len(numeric_cols) == 0:
        st.warning("No numeric columns found.")
    else:
        # ------------------------
        # UNIVARIATE ANALYSIS
        # ------------------------
        st.header("🔹 Univariate Analysis")

        for col in numeric_cols:
            st.subheader(f"Distribution of {col}")

            fig, axes = plt.subplots(1, 2, figsize=(10, 4))

            # Histogram
            axes[0].hist(df[col].dropna(), bins=20)
            axes[0].set_title(f"{col} Histogram")
            axes[0].set_xlabel(col)
            axes[0].set_ylabel("Frequency")

            # Boxplot
            axes[1].boxplot(df[col].dropna(), vert=False)
            axes[1].set_title(f"{col} Boxplot")
            axes[1].set_xlabel(col)

            st.pyplot(fig)

        # ------------------------
        # BIVARIATE ANALYSIS
        # ------------------------
        st.header("🔹 Bivariate Analysis")

        for i in range(len(numeric_cols)):
            for j in range(i + 1, len(numeric_cols)):
                x_col = numeric_cols[i]
                y_col = numeric_cols[j]

                st.subheader(f"{x_col} vs {y_col}")

                fig, ax = plt.subplots(figsize=(5, 4))
                ax.scatter(df[x_col], df[y_col], alpha=0.6)
                ax.set_xlabel(x_col)
                ax.set_ylabel(y_col)
                ax.set_title(f"{x_col} vs {y_col}")

                st.pyplot(fig)

else:
    st.info("⬅️ Upload a CSV file to begin")