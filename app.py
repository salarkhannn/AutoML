import streamlit as st
import pandas as pd
from src.data_loader import load_csv
from src.eda import (
    show_basic_info, analyze_missing_values, detect_outliers, 
    plot_correlation, plot_distributions, plot_categorical_distributions,
    show_class_distribution
)

def main():
    st.set_page_config(page_title="AutoML Classification", page_icon="🤖", layout="wide")
    
    st.title("🤖 AutoML System for Classification")
    
    # Sidebar for navigation
    st.sidebar.title("Navigation")
    options = st.sidebar.radio("Go to", ["Upload & Info", "EDA", "Preprocessing", "Modeling", "Results"])

    if options == "Upload & Info":
        st.header("Upload Dataset")
        uploaded_file = st.file_uploader("Upload your CSV file", type=["csv"])
        
        if uploaded_file is not None:
            df = load_csv(uploaded_file)
            if df is not None:
                st.session_state['df'] = df
                st.success("File uploaded successfully!")
        
        if 'df' in st.session_state:
            st.header("Dataset Overview")
            show_basic_info(st.session_state['df'])
            
            # Target Column Selection
            st.subheader("Select Target Column")
            all_columns = st.session_state['df'].columns.tolist()
            
            # Try to guess target column if it's the last one, otherwise default to first
            default_index = len(all_columns) - 1 if len(all_columns) > 0 else 0
            
            target_col = st.selectbox(
                "Select the target variable for classification:", 
                all_columns,
                index=default_index
            )
            st.session_state['target_col'] = target_col
            
            if target_col:
                show_class_distribution(st.session_state['df'], target_col)

    elif options == "EDA":
        if 'df' in st.session_state:
            st.header("Exploratory Data Analysis")
            df = st.session_state['df']
            
            tab1, tab2, tab3, tab4 = st.tabs(["Missing Values", "Outliers", "Correlation", "Visualizations"])
            
            with tab1:
                analyze_missing_values(df)
            
            with tab2:
                detect_outliers(df)
            
            with tab3:
                plot_correlation(df)
            
            with tab4:
                col1, col2 = st.columns(2)
                with col1:
                    plot_distributions(df)
                with col2:
                    plot_categorical_distributions(df)
        else:
            st.warning("Please upload a dataset first in the 'Upload & Info' section.")

    elif options == "Preprocessing":
        st.write("Preprocessing module coming soon...")

    elif options == "Modeling":
        st.write("Modeling module coming soon...")

    elif options == "Results":
        st.write("Results module coming soon...")

if __name__ == "__main__":
    main()
