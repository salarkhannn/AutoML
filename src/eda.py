import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import streamlit as st
import numpy as np

def show_basic_info(df):
    """
    Displays basic metadata about the dataframe.
    """
    st.write("### Dataset Overview")
    st.write(f"**Shape:** {df.shape[0]} rows, {df.shape[1]} columns")
    
    st.write("**Column Data Types:**")
    st.dataframe(df.dtypes.astype(str).to_frame(name="Type").T)
    
    st.write("**Summary Statistics:**")
    st.dataframe(df.describe())

def analyze_missing_values(df):
    """
    Calculates and displays missing values.
    """
    st.write("### Missing Values Analysis")
    missing = df.isnull().sum()
    missing_percent = (missing / len(df)) * 100
    missing_df = pd.DataFrame({"Missing Count": missing, "Percentage": missing_percent})
    missing_df = missing_df[missing_df["Missing Count"] > 0].sort_values(by="Percentage", ascending=False)
    
    if not missing_df.empty:
        st.dataframe(missing_df)
        fig, ax = plt.subplots(figsize=(10, 4))
        sns.barplot(x=missing_df.index, y=missing_df["Percentage"], ax=ax)
        plt.xticks(rotation=45)
        plt.title("Missing Values Percentage per Column")
        st.pyplot(fig)
    else:
        st.success("No missing values found!")

def detect_outliers(df):
    """
    Detects outliers using IQR method for numerical columns.
    """
    st.write("### Outlier Detection (IQR Method)")
    numerical_cols = df.select_dtypes(include=[np.number]).columns
    outlier_info = {}
    
    for col in numerical_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]
        if not outliers.empty:
            outlier_info[col] = len(outliers)
            
    if outlier_info:
        st.write(f"Found outliers in {len(outlier_info)} columns:")
        st.json(outlier_info)
    else:
        st.success("No significant outliers detected using IQR.")

def plot_correlation(df):
    """
    Plots correlation heatmap for numerical columns.
    """
    st.write("### Correlation Heatmap")
    numerical_df = df.select_dtypes(include=[np.number])
    if not numerical_df.empty:
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(numerical_df.corr(), annot=True, cmap="coolwarm", fmt=".2f", ax=ax)
        st.pyplot(fig)
    else:
        st.info("Not enough numerical columns for correlation heatmap.")

def plot_distributions(df):
    """
    Plots histograms for numerical columns.
    """
    st.write("### Numerical Distributions")
    numerical_cols = df.select_dtypes(include=[np.number]).columns
    if len(numerical_cols) > 0:
        col_to_plot = st.selectbox("Select Numerical Column to Visualize", numerical_cols, key="num_dist")
        fig, ax = plt.subplots()
        sns.histplot(df[col_to_plot], kde=True, ax=ax)
        st.pyplot(fig)

def plot_categorical_distributions(df):
    """
    Plots bar charts for categorical columns.
    """
    st.write("### Categorical Distributions")
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns
    if len(categorical_cols) > 0:
        col_to_plot = st.selectbox("Select Categorical Column to Visualize", categorical_cols, key="cat_dist")
        fig, ax = plt.subplots()
        sns.countplot(y=df[col_to_plot], order=df[col_to_plot].value_counts().index, ax=ax)
        st.pyplot(fig)

def show_class_distribution(df, target_col):
    """
    Displays class distribution for the target variable.
    """
    if target_col in df.columns:
        st.write(f"### Class Distribution for Target: '{target_col}'")
        fig, ax = plt.subplots()
        sns.countplot(x=df[target_col], ax=ax)
        st.pyplot(fig)
        st.write(df[target_col].value_counts(normalize=True))
