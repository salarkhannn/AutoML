import streamlit as st
import pandas as pd
import numpy as np
import os
from typing import Dict, Any, List

from src.config import config
from src.preprocessing import DataQualityInspector, DataPreprocessor, split_data
from src.models import ModelTrainer, get_results_df
# Assuming these exist and are clean enough, or we just import what we need. 
# If src.eda or src.data_loader use "AI-isms" we might want to check them, but for now we focus on the requested scope.
# I'll re-implement critical loading logic to be safe and clean.
from src.eda import show_basic_info, analyze_missing_values, detect_outliers, plot_correlation, plot_distributions, show_class_distribution
from src.ui import load_custom_css

# Page Config
st.set_page_config(page_title=config.APP_TITLE, layout="wide")

class AutoMLApp:
    def __init__(self):
        self.trainer = ModelTrainer()
        if 'df' not in st.session_state:
            st.session_state.df = None
        if 'processing_log' not in st.session_state:
            st.session_state.processing_log = []

    def run(self):
        load_custom_css()
        st.title(config.APP_TITLE)
        
        # Sidebar Navigation
        st.sidebar.title("Navigation")
        options = ["Upload & Info", "EDA", "Preprocessing", "Modeling", "Results"]
        choice = st.sidebar.radio("Go to", options)

        if choice == "Upload & Info":
            self.render_upload_section()
        elif choice == "EDA":
            self.render_eda_section()
        elif choice == "Preprocessing":
            self.render_preprocessing_section()
        elif choice == "Modeling":
            self.render_modeling_section()
        elif choice == "Results":
            self.render_results_section()

    def render_upload_section(self):
        st.header("Load Dataset")
        source = st.radio("Choose data source:", ["Upload CSV", "Use Sample Dataset"], horizontal=True)
        
        if source == "Upload CSV":
            file = st.file_uploader("Upload CSV", type=["csv"])
            if file:
                try:
                    df = pd.read_csv(file)
                    st.session_state.df = df
                    st.sidebar.success(f"Loaded {file.name}")
                except Exception as e:
                    st.error(f"Failed to load file: {e}")
        else:
            if st.button("Load Sample Dataset", type="primary"):
                # Fallback to creating a sample if file doesn't exist
                try:
                    sample_path = "sample_data/loan_classification.csv"
                    if os.path.exists(sample_path):
                        st.session_state.df = pd.read_csv(sample_path)
                    else:
                        st.error("Sample dataset not found.")
                except Exception as e:
                    st.error(f"Error loading sample: {e}")

        if st.session_state.df is not None:
            st.markdown("### Dataset Overview")
            st.write(f"Shape: {st.session_state.df.shape}")
            st.dataframe(st.session_state.df.head())
            
            # Target Selection
            cols = st.session_state.df.columns.tolist()
            target = st.selectbox("Select Target Column", cols, index=len(cols)-1)
            st.session_state.target_col = target

    def render_eda_section(self):
        if st.session_state.df is None:
            st.warning("Please load a dataset first.")
            return

        st.header("Exploratory Data Analysis")
        df = st.session_state.df
        
        tabs = st.tabs(["Overview", "Distributions", "Correlations", "Missing/Outliers"])
        
        with tabs[0]:
            show_basic_info(df)
            if hasattr(st.session_state, 'target_col'):
                st.subheader("Target Distribution")
                show_class_distribution(df, st.session_state.target_col)

        with tabs[1]:
            plot_distributions(df)
            
        with tabs[2]:
            plot_correlation(df)
            
        with tabs[3]:
            col1, col2 = st.columns(2)
            with col1:
                st.subheader("Missing Values")
                analyze_missing_values(df)
            with col2:
                st.subheader("Outliers")
                detect_outliers(df)

    def render_preprocessing_section(self):
        if st.session_state.df is None:
            st.warning("Please load a dataset first.")
            return

        st.header("Data Preprocessing")
        df = st.session_state.df
        target_col = st.session_state.get('target_col')

        if not target_col:
            st.error("Please select a target column in the Upload section.")
            return

        # 1. Inspection
        inspector = DataQualityInspector(df, target_col)
        issues = inspector.run_all_checks()
        
        if not issues:
             st.info("No significant data quality issues found.")
        
        # Display Issues
        decisions = {}
        
        # Missing Values
        miss = issues['missing_values']
        if miss:
            st.subheader("Missing Values")
            decisions['missing_values'] = {}
            for m in miss:
                with st.expander(f"{m['column']} ({m['severity']}) - {m['description']}"):
                    st.write(f"Suggestion: {m['suggested_fix']}")
                    opts = ["No action", "Drop column", "Drop rows with missing", "Impute with mean", "Impute with median", "Impute with mode"]
                    # Smart default
                    def_idx = 0
                    if m['suggested_fix'] == 'drop_column': def_idx = 1
                    elif m['suggested_fix'] == 'impute_median': def_idx = 4
                    elif m['suggested_fix'] == 'impute_mode': def_idx = 5
                    
                    decisions['missing_values'][m['column']] = st.selectbox(
                        f"Action for {m['column']}", opts, index=def_idx, key=f"miss_{m['column']}"
                    )

        # Outliers
        outs = issues['outliers']
        if outs:
            st.subheader("Outliers")
            decisions['outliers'] = {}
            for o in outs:
                with st.expander(f"{o['column']} ({o['severity']}) - {o['description']}"):
                    st.write(f"Suggestion: {o['suggested_fix']}")
                    opts = ["No action", "Remove outlier rows", "Cap at bounds"]
                    def_idx = 0
                    if o['suggested_fix'] == 'remove': def_idx = 1
                    elif o['suggested_fix'] == 'cap': def_idx = 2
                    
                    action = st.selectbox(f"Action for {o['column']}", opts, index=def_idx, key=f"out_{o['column']}")
                    decisions['outliers'][o['column']] = {
                        "action": action, 
                        "lower_bound": o['details'].get('lower_bound'),
                        "upper_bound": o['details'].get('upper_bound')
                    }

        # Apply Button
        st.divider()
        col1, col2 = st.columns(2)
        with col1:
            scale_opt = st.checkbox("Apply Standard Scaling", value=True)
        with col2:
            encode_opt = st.checkbox("Apply One-Hot Encoding", value=True)
            
        if st.button("Apply Preprocessing", type="primary"):
            try:
                processor = DataPreprocessor(df)
                
                # Clean
                df_clean = processor.apply_cleaning(decisions)
                
                # Scale
                if scale_opt:
                    df_clean, _ = processor.apply_scaling(df_clean)
                    processor.log.append("Applied Standard Scaling")
                    
                # Encode
                if encode_opt:
                    df_clean, _ = processor.apply_encoding(df_clean, target_col=target_col)
                    processor.log.append("Applied One-Hot Encoding")

                # Split
                X_train, X_test, y_train, y_test = split_data(
                    df_clean, target_col, test_size=config.TEST_SIZE, random_state=config.RANDOM_SEED
                )

                # Store state
                st.session_state.processed_data = {
                    "X_train": X_train, "X_test": X_test, 
                    "y_train": y_train, "y_test": y_test,
                    "df_clean": df_clean
                }
                st.session_state.processing_log = processor.log
                st.success("Preprocessing Complete")
                st.rerun()
                
            except Exception as e:
                st.error(f"Preprocessing failed: {e}")

        if 'processed_data' in st.session_state:
            st.success("Data is ready for modeling.")
            with st.expander("Processing Log"):
                for line in st.session_state.processing_log:
                    st.write(f"- {line}")

    def render_modeling_section(self):
        if 'processed_data' not in st.session_state:
            st.warning("Please complete preprocessing first.")
            return

        st.header("Model Training")
        data = st.session_state.processed_data
        
        # Model Selection
        avail_models = list(self.trainer.models.keys()) # From initialized trainer
        selected = st.multiselect("Select Models", avail_models, default=avail_models)
        
        do_tuning = st.checkbox("Enable Hyperparameter Tuning", value=False) # Default to false for speed in this demo
        
        if st.button("Train Models", type="primary"):
            with st.spinner("Training models..."):
                results = self.trainer.train_and_evaluate(
                    data['X_train'], data['y_train'], 
                    data['X_test'], data['y_test'],
                    selected_models=selected,
                    use_tuning=do_tuning
                )
                st.session_state.model_results = results
                st.success("Training Complete")
        
        if 'model_results' in st.session_state:
            res_df = get_results_df(st.session_state.model_results)
            st.subheader("Results Summary")
            st.dataframe(res_df, use_container_width=True)

    def render_results_section(self):
        if 'model_results' not in st.session_state:
            st.warning("No models trained yet.")
            return

        st.header("Detailed Results")
        results = st.session_state.model_results
        
        for name, model_data in results.items():
            with st.expander(f"{name} Results"):
                m = model_data.metrics
                c1, c2, c3 = st.columns(3)
                c1.metric("Accuracy", f"{m.accuracy:.4f}")
                c2.metric("F1 Score", f"{m.f1_score:.4f}")
                c3.metric("Precision", f"{m.precision:.4f}")
                
                if m.classification_report:
                    st.text("Classification Report:")
                    st.json(m.classification_report) # Cleaner than raw text

if __name__ == "__main__":
    app = AutoMLApp()
    app.run()
