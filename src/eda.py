import pandas as pd
import streamlit as st
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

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
    Calculates and displays missing values with an interactive bar chart.
    """
    st.write("### Missing Values Analysis")
    missing = df.isnull().sum()
    missing_percent = (missing / len(df)) * 100
    missing_df = pd.DataFrame({"Missing Count": missing, "Percentage": missing_percent})
    missing_df = missing_df[missing_df["Missing Count"] > 0].sort_values(by="Percentage", ascending=False)
    
    if not missing_df.empty:
        st.dataframe(missing_df)
        
        fig = px.bar(
            missing_df.reset_index(),
            x='index',
            y='Percentage',
            title='Missing Values Percentage per Column',
            labels={'index': 'Column', 'Percentage': 'Missing %'},
            color='Percentage',
            color_continuous_scale='Reds'
        )
        fig.update_layout(
            xaxis_tickangle=-45,
            showlegend=False,
            template='plotly_dark',
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)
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
    Plots interactive correlation heatmap for numerical columns.
    """
    st.write("### Correlation Heatmap")
    numerical_df = df.select_dtypes(include=[np.number])
    if not numerical_df.empty:
        corr_matrix = numerical_df.corr()
        
        fig = go.Figure(data=go.Heatmap(
            z=corr_matrix.values,
            x=corr_matrix.columns.tolist(),
            y=corr_matrix.columns.tolist(),
            colorscale='RdBu_r',
            zmin=-1,
            zmax=1,
            text=np.round(corr_matrix.values, 2),
            texttemplate='%{text}',
            textfont={"size": 10},
            hovertemplate='%{x} vs %{y}<br>Correlation: %{z:.3f}<extra></extra>'
        ))
        
        fig.update_layout(
            title='Correlation Matrix',
            template='plotly_dark',
            height=600,
            xaxis_tickangle=-45
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Not enough numerical columns for correlation heatmap.")

def plot_distributions(df):
    """
    Plots interactive histograms for numerical columns.
    """
    st.write("### Numerical Distributions")
    numerical_cols = df.select_dtypes(include=[np.number]).columns
    if len(numerical_cols) > 0:
        col_to_plot = st.selectbox("Select Numerical Column to Visualize", numerical_cols, key="num_dist")
        
        fig = px.histogram(
            df,
            x=col_to_plot,
            marginal="box",
            title=f'Distribution of {col_to_plot}',
            labels={col_to_plot: col_to_plot},
            color_discrete_sequence=['#667eea']
        )
        fig.update_layout(
            template='plotly_dark',
            height=450,
            showlegend=False
        )
        st.plotly_chart(fig, use_container_width=True)

def plot_categorical_distributions(df):
    """
    Plots interactive bar charts for categorical columns.
    """
    st.write("### Categorical Distributions")
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns
    if len(categorical_cols) > 0:
        col_to_plot = st.selectbox("Select Categorical Column to Visualize", categorical_cols, key="cat_dist")
        
        value_counts = df[col_to_plot].value_counts().reset_index()
        value_counts.columns = [col_to_plot, 'Count']
        
        fig = px.bar(
            value_counts,
            y=col_to_plot,
            x='Count',
            orientation='h',
            title=f'Distribution of {col_to_plot}',
            color='Count',
            color_continuous_scale='Viridis'
        )
        fig.update_layout(
            template='plotly_dark',
            height=max(300, len(value_counts) * 25),
            showlegend=False
        )
        st.plotly_chart(fig, use_container_width=True)

def show_class_distribution(df, target_col):
    """
    Displays interactive class distribution for the target variable.
    """
    if target_col in df.columns:
        st.write(f"### Class Distribution for Target: '{target_col}'")
        
        value_counts = df[target_col].value_counts().reset_index()
        value_counts.columns = [target_col, 'Count']
        
        fig = px.bar(
            value_counts,
            x=target_col,
            y='Count',
            title=f'Class Distribution: {target_col}',
            color=target_col,
            color_discrete_sequence=px.colors.qualitative.Set2
        )
        fig.update_layout(
            template='plotly_dark',
            height=400,
            showlegend=False
        )
        st.plotly_chart(fig, use_container_width=True)
        
        st.write(df[target_col].value_counts(normalize=True))
