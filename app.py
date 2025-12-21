import streamlit as st
import pandas as pd
import numpy as np
import os
import plotly.express as px
import plotly.graph_objects as go
from src.data_loader import load_csv
from src.eda import (
    show_basic_info, analyze_missing_values, detect_outliers, 
    plot_correlation, plot_distributions, plot_categorical_distributions,
    show_class_distribution, plot_pairplot, plot_boxplots, plot_violin,
    plot_feature_importance_preview, plot_scatter_with_target, 
    plot_data_overview, plot_missing_heatmap
)
from src.preprocessing import (
    detect_issues, clean_data, apply_scaling, apply_encoding, 
    train_test_split_data, get_preprocessing_summary
)
from src.models import (
    get_models, get_hyperparameter_grids, train_all_models,
    get_best_model, get_results_dataframe, evaluate_model
)
from src.report import (
    generate_pdf_report, generate_html_report, get_report_data_from_session
)
from src.chat import get_chat_assistant

def main():
    st.set_page_config(
        page_title="AutoML Classification Platform",
        page_icon="🤖",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Custom CSS for professional styling
    st.markdown("""
        <style>
        /* Main content area - light background */
        .main .block-container {
            background-color: #ffffff;
            padding: 2rem;
        }
        
        /* Headers in main content */
        .main h1, .main h2, .main h3 {
            font-family: 'Inter', 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
            color: #1e293b !important;
            font-weight: 600;
        }
        
        /* Buttons */
        .stButton>button {
            border-radius: 6px;
            font-weight: 500;
            text-transform: none;
        }
        
        /* Metrics styling */
        [data-testid="stMetric"] {
            background-color: #f8f9fa;
            padding: 1rem;
            border-radius: 8px;
            border: 1px solid #e2e8f0;
        }
        [data-testid="stMetricLabel"] {
            color: #475569 !important;
        }
        [data-testid="stMetricValue"] {
            color: #1e293b !important;
        }
        
        /* Main content text */
        .main p, .main span, .main li {
            color: #374151 !important;
        }
        
        /* Subheaders in main content */
        .main [data-testid="stSubheader"] {
            color: #1e293b !important;
        }
        
        /* Expander styling */
        .main .streamlit-expanderHeader {
            color: #1e293b !important;
            background-color: #f8f9fa;
        }
        
        /* Dataframe text */
        .main .stDataFrame {
            color: #1e293b !important;
        }
        
        /* Custom info/success/warning boxes - keep their default colors */
        .stAlert {
            border-radius: 8px;
        }
        
        /* Ensure sidebar keeps its original styling */
        [data-testid="stSidebar"] {
            background-color: #262730;
        }
        [data-testid="stSidebar"] * {
            color: inherit;
        }
        </style>
    """, unsafe_allow_html=True)
    
    # Sidebar for navigation
    st.sidebar.title("AutoML")
    options = st.sidebar.radio(
        "Navigate to:", 
        ["Upload & Data Info", "Exploratory Analysis", "Data Preprocessing", "Model Training", "Results & Reports", "Data Insights Chat"]
    )

    if options == "Upload & Data Info":
        st.header("Load Dataset")
        
        # Option to use sample dataset or upload
        data_source = st.radio(
            "Choose data source:",
            ["Upload CSV File", "Use Sample Dataset"],
            horizontal=True
        )
        
        if data_source == "Upload CSV File":
            uploaded_file = st.file_uploader("Upload your CSV file", type=["csv"])
            
            if uploaded_file is not None:
                df = load_csv(uploaded_file)
                if df is not None:
                    st.session_state['df'] = df
                    st.success(f"File uploaded successfully: {uploaded_file.name}")
        else:
            # Use sample dataset
            sample_path = "sample_data/loan_classification.csv"
            if os.path.exists(sample_path):
                if st.button("Load Sample Dataset", type="primary"):
                    df = pd.read_csv(sample_path)
                    st.session_state['df'] = df
                    st.success("Sample dataset loaded: Loan Classification")
                
                with st.expander("About Sample Dataset"):
                    st.markdown("""
                    **Loan Classification Dataset** (50 samples)
                    
                    This sample dataset contains loan application data with various data quality issues for testing:
                    - **Missing values** in `income` and `employment_years` columns
                    - **Outliers** in `age` and `income` columns  
                    - **Mixed data types** - numerical and categorical features
                    - **Target variable**: `loan_approved` (binary classification)
                    
                    **Features:**
                    - `customer_id`: Unique identifier (high cardinality)
                    - `age`: Applicant age
                    - `income`: Annual income
                    - `employment_years`: Years of employment
                    - `loan_amount`: Requested loan amount
                    - `credit_score`: Credit score
                    - `education`: Education level (categorical)
                    - `employment_type`: Type of employment (categorical)
                    - `marital_status`: Marital status (categorical)
                    - `loan_approved`: Target variable (0/1)
                    
                    Use this dataset to explore all features of the AutoML system!
                    """)
            else:
                st.error("Sample dataset not found at 'sample_data/loan_classification.csv'")
        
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

    elif options == "Exploratory Analysis":
        if 'df' in st.session_state:
            st.header("Exploratory Data Analysis")
            df = st.session_state['df']
            
            # Build enhanced EDA summary for report
            eda_summary = {
                'missing_values': {},
                'outliers': {},
                'correlations': [],
                'numerical_stats': {},
                'categorical_stats': {},
                'data_types': {}
            }
            
            # Collect missing values info
            missing = df.isnull().sum()
            for col in missing[missing > 0].index:
                eda_summary['missing_values'][col] = {
                    'count': int(missing[col]),
                    'percentage': round(missing[col] / len(df) * 100, 2)
                }
            
            # Numerical columns analysis
            numerical_cols = df.select_dtypes(include=['number']).columns.tolist()
            for col in numerical_cols:
                # Statistics
                eda_summary['numerical_stats'][col] = {
                    'mean': round(float(df[col].mean()), 2),
                    'std': round(float(df[col].std()), 2),
                    'min': round(float(df[col].min()), 2),
                    'max': round(float(df[col].max()), 2)
                }
                # Outliers
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                outliers = ((df[col] < Q1 - 1.5 * IQR) | (df[col] > Q3 + 1.5 * IQR)).sum()
                if outliers > 0:
                    eda_summary['outliers'][col] = int(outliers)
            
            # Correlation analysis
            if len(numerical_cols) > 1:
                corr_matrix = df[numerical_cols].corr()
                for i in range(len(numerical_cols)):
                    for j in range(i+1, len(numerical_cols)):
                        corr_val = corr_matrix.iloc[i, j]
                        if abs(corr_val) > 0.5:
                            eda_summary['correlations'].append({
                                'feature1': numerical_cols[i],
                                'feature2': numerical_cols[j],
                                'correlation': round(float(corr_val), 3)
                            })
            
            # Categorical columns analysis
            categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
            for col in categorical_cols:
                eda_summary['categorical_stats'][col] = {
                    'unique_values': int(df[col].nunique()),
                    'most_common': str(df[col].mode().iloc[0]) if len(df[col].mode()) > 0 else 'N/A',
                    'most_common_count': int(df[col].value_counts().iloc[0]) if len(df[col].value_counts()) > 0 else 0
                }
            
            # Data types summary
            eda_summary['data_types'] = {
                'numerical': len(numerical_cols),
                'categorical': len(categorical_cols),
                'total_features': len(df.columns)
            }
            
            # Store EDA summary in session state
            st.session_state['eda_summary'] = eda_summary
            
            # Get target column for visualizations
            target_col = st.session_state.get('target_col')
            
            tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
                " Overview", 
                " Missing Values", 
                " Distributions", 
                " Correlations",
                " Advanced Plots",
                " Target Analysis"
            ])
            
            with tab1:
                plot_data_overview(df)
                st.markdown("---")
                show_basic_info(df)
            
            with tab2:
                analyze_missing_values(df)
                st.markdown("---")
                plot_missing_heatmap(df)
            
            with tab3:
                col1, col2 = st.columns(2)
                with col1:
                    plot_distributions(df)
                with col2:
                    plot_categorical_distributions(df)
                st.markdown("---")
                detect_outliers(df)
            
            with tab4:
                plot_correlation(df)
                st.markdown("---")
                if target_col:
                    plot_feature_importance_preview(df, target_col)
                else:
                    st.info("Select a target column in 'Upload & Data Info' to see feature relevance.")
            
            with tab5:
                viz_type = st.radio(
                    "Select visualization type:",
                    ["Scatter Plot", "Box Plot", "Violin Plot", "Pairplot"],
                    horizontal=True
                )
                
                if viz_type == "Scatter Plot":
                    plot_scatter_with_target(df, target_col)
                elif viz_type == "Box Plot":
                    plot_boxplots(df, target_col)
                elif viz_type == "Violin Plot":
                    plot_violin(df, target_col)
                elif viz_type == "Pairplot":
                    plot_pairplot(df, target_col)
            
            with tab6:
                if target_col:
                    show_class_distribution(df, target_col)
                    st.markdown("---")
                    # Show target vs features summary
                    st.write("### Target Variable Summary")
                    col1, col2 = st.columns(2)
                    with col1:
                        st.write("**Value Counts:**")
                        st.dataframe(df[target_col].value_counts().to_frame("Count"))
                    with col2:
                        st.write("**Proportions:**")
                        st.dataframe(df[target_col].value_counts(normalize=True).round(3).to_frame("Proportion"))
                else:
                    st.warning("Please select a target column in 'Upload & Data Info' section to see target analysis.")
        else:
            st.warning("Please upload a dataset first in the 'Upload & Data Info' section.")

    elif options == "Data Preprocessing":
        if 'df' not in st.session_state:
            st.warning("Please upload a dataset first in the 'Upload & Data Info' section.")
        else:
            df = st.session_state['df']
            target_col = st.session_state.get('target_col', None)
            
            st.header("Issue Detection & Data Quality")
            
            # Check if target column is selected
            if not target_col:
                st.warning("Please select a target column in the 'Upload & Data Info' section for complete issue detection.")
            
            # Detect all issues (pass target_col for class imbalance detection)
            all_issues = detect_issues(df, target_col)
            
            # Store all issues in session state for report generation
            # Flatten all issues into a single list
            all_issues_list = []
            for issue_type, issues in all_issues.items():
                if isinstance(issues, list):
                    all_issues_list.extend(issues)
                elif issues is not None:  # Single issue like class_imbalance
                    all_issues_list.append(issues)
            st.session_state['issues_detected'] = all_issues_list
            
            # --- Missing Values Issues ---
            st.subheader("Missing Values")
            missing_issues = all_issues.get("missing_values", [])
            
            if not missing_issues:
                st.success("No missing values detected")
            else:
                st.warning(f"Found {len(missing_issues)} column(s) with missing values")
                
                for issue in missing_issues:
                    severity = issue["severity"].upper()
                    
                    with st.expander(f"[{severity}] {issue['column']} - {issue['missing_percent']}% missing ({issue['missing_count']} values)"):
                        st.write(f"**Suggested Fix:** {issue['fix_description']}")
                        
                        # User decision for this column
                        fix_key = f"fix_missing_{issue['column']}"
                        
                        if issue['suggested_fix'] == "drop_column":
                            options_list = ["No action", "Drop column"]
                        else:
                            options_list = ["No action", "Impute with mean", "Impute with median", "Impute with mode", "Drop column", "Drop rows with missing"]
                        
                        # Find recommended option index
                        recommended_map = {
                            "impute_median": "Impute with median",
                            "impute_mode": "Impute with mode", 
                            "drop_column": "Drop column"
                        }
                        recommended_option = recommended_map.get(issue['suggested_fix'], "No action")
                        default_idx = options_list.index(recommended_option) if recommended_option in options_list else 0
                        
                        user_choice = st.selectbox(
                            f"Choose action for '{issue['column']}':",
                            options_list,
                            index=default_idx,
                            key=fix_key
                        )
                        
                        # Store user decision
                        if 'preprocessing_decisions' not in st.session_state:
                            st.session_state['preprocessing_decisions'] = {}
                        if 'missing_values' not in st.session_state['preprocessing_decisions']:
                            st.session_state['preprocessing_decisions']['missing_values'] = {}
                        
                        st.session_state['preprocessing_decisions']['missing_values'][issue['column']] = user_choice
            
            # --- Outlier Issues ---
            st.subheader("Outlier Detection")
            
            # Let user choose outlier detection method
            outlier_method = st.radio(
                "Select outlier detection method:",
                ["IQR Method", "Z-score Method"],
                horizontal=True,
                key="outlier_method"
            )
            
            if outlier_method == "IQR Method":
                outlier_issues = all_issues.get("outliers_iqr", [])
                method_desc = "IQR (values beyond Q1-1.5*IQR or Q3+1.5*IQR)"
            else:
                outlier_issues = all_issues.get("outliers_zscore", [])
                method_desc = "Z-score (values beyond ±3 standard deviations)"
            
            st.caption(f"Using {method_desc}")
            
            if not outlier_issues:
                st.success("No significant outliers detected")
            else:
                st.warning(f"Found outliers in {len(outlier_issues)} column(s)")
                
                for issue in outlier_issues:
                    severity = issue["severity"].upper()
                    
                    with st.expander(f"[{severity}] {issue['column']} - {issue['outlier_percent']}% outliers ({issue['outlier_count']} values)"):
                        # Show bounds info
                        if issue['method'] == 'IQR':
                            st.write(f"**Bounds:** Lower = {issue['lower_bound']}, Upper = {issue['upper_bound']}")
                        else:
                            st.write(f"**Mean:** {issue['mean']}, **Std:** {issue['std']}, **Threshold:** ±{issue['z_threshold']} std")
                        
                        st.write(f"**Suggested Fix:** {issue['fix_description']}")
                        
                        # User decision for this column
                        fix_key = f"fix_outlier_{issue['column']}_{issue['method']}"
                        
                        options_list = ["No action", "Remove outlier rows", "Cap at bounds"]
                        
                        # Find recommended option index
                        recommended_map = {
                            "remove": "Remove outlier rows",
                            "cap": "Cap at bounds"
                        }
                        recommended_option = recommended_map.get(issue['suggested_fix'], "No action")
                        default_idx = options_list.index(recommended_option) if recommended_option in options_list else 0
                        
                        user_choice = st.selectbox(
                            f"Choose action for '{issue['column']}':",
                            options_list,
                            index=default_idx,
                            key=fix_key
                        )
                        
                        # Store user decision
                        if 'preprocessing_decisions' not in st.session_state:
                            st.session_state['preprocessing_decisions'] = {}
                        if 'outliers' not in st.session_state['preprocessing_decisions']:
                            st.session_state['preprocessing_decisions']['outliers'] = {}
                        
                        st.session_state['preprocessing_decisions']['outliers'][issue['column']] = {
                            "action": user_choice,
                            "method": issue['method'],
                            "lower_bound": issue.get('lower_bound'),
                            "upper_bound": issue.get('upper_bound'),
                            "mean": issue.get('mean'),
                            "std": issue.get('std'),
                            "z_threshold": issue.get('z_threshold')
                        }
            
            # --- Class Imbalance Issues ---
            st.subheader("Class Imbalance Detection")
            
            if not target_col:
                st.info("Select a target column in 'Upload & Data Info' to check for class imbalance.")
            else:
                imbalance_issue = all_issues.get("class_imbalance", None)
                
                if imbalance_issue is None:
                    st.success(f"No significant class imbalance detected in '{target_col}'")
                else:
                    severity = imbalance_issue["severity"].upper()
                    
                    st.warning(f"Class imbalance detected in target column '{target_col}'")
                    
                    with st.expander(f"[{severity}] Imbalance Ratio: {imbalance_issue['imbalance_ratio']:.2%} (minority/majority)"):
                        # Show class distribution
                        st.write("**Class Distribution:**")
                        dist_data = []
                        for cls, info in imbalance_issue['class_distribution'].items():
                            dist_data.append({
                                "Class": cls,
                                "Count": info['count'],
                                "Percentage": f"{info['percent']}%"
                            })
                        st.dataframe(pd.DataFrame(dist_data), use_container_width=True)
                        
                        st.write(f"**Minority Class:** {imbalance_issue['minority_class']} ({imbalance_issue['minority_count']} samples)")
                        st.write(f"**Majority Class:** {imbalance_issue['majority_class']} ({imbalance_issue['majority_count']} samples)")
                        st.write(f"**Suggested Fix:** {imbalance_issue['fix_description']}")
                        
                        # User decision
                        fix_key = "fix_class_imbalance"
                        options_list = ["No action", "Use class weights", "Apply SMOTE oversampling", "Apply random undersampling"]
                        
                        recommended_map = {
                            "class_weight": "Use class weights",
                            "smote": "Apply SMOTE oversampling"
                        }
                        recommended_option = recommended_map.get(imbalance_issue['suggested_fix'], "No action")
                        default_idx = options_list.index(recommended_option) if recommended_option in options_list else 0
                        
                        user_choice = st.selectbox(
                            "Choose action for class imbalance:",
                            options_list,
                            index=default_idx,
                            key=fix_key
                        )
                        
                        # Store user decision
                        if 'preprocessing_decisions' not in st.session_state:
                            st.session_state['preprocessing_decisions'] = {}
                        
                        st.session_state['preprocessing_decisions']['class_imbalance'] = {
                            "action": user_choice,
                            "imbalance_ratio": imbalance_issue['imbalance_ratio'],
                            "minority_class": imbalance_issue['minority_class'],
                            "majority_class": imbalance_issue['majority_class']
                        }
            
            # --- High Cardinality Issues ---
            st.subheader("High Cardinality Categorical Features")
            
            cardinality_issues = all_issues.get("high_cardinality", [])
            
            if not cardinality_issues:
                st.success("No high cardinality categorical features detected")
            else:
                st.warning(f"Found {len(cardinality_issues)} column(s) with high cardinality")
                st.caption("High cardinality can cause issues with one-hot encoding (creates too many features)")
                
                for issue in cardinality_issues:
                    severity = issue["severity"].upper()
                    
                    with st.expander(f"[{severity}] {issue['column']} - {issue['n_unique']} unique values ({issue['cardinality_ratio']:.1%} of rows)"):
                        st.write(f"**Unique Values:** {issue['n_unique']} out of {issue['n_rows']} rows")
                        
                        # Show top values
                        st.write("**Top 5 Values:**")
                        top_vals_df = pd.DataFrame([
                            {"Value": k, "Count": v} for k, v in issue['top_values'].items()
                        ])
                        st.dataframe(top_vals_df, use_container_width=True)
                        
                        st.write(f"**Suggested Fix:** {issue['fix_description']}")
                        
                        # User decision
                        fix_key = f"fix_cardinality_{issue['column']}"
                        options_list = ["No action", "Use ordinal encoding", "Use one-hot encoding anyway", "Drop column"]
                        
                        recommended_map = {
                            "ordinal_encode": "Use ordinal encoding",
                            "drop_column": "Drop column"
                        }
                        recommended_option = recommended_map.get(issue['suggested_fix'], "No action")
                        default_idx = options_list.index(recommended_option) if recommended_option in options_list else 0
                        
                        user_choice = st.selectbox(
                            f"Choose action for '{issue['column']}':",
                            options_list,
                            index=default_idx,
                            key=fix_key
                        )
                        
                        # Store user decision
                        if 'preprocessing_decisions' not in st.session_state:
                            st.session_state['preprocessing_decisions'] = {}
                        if 'high_cardinality' not in st.session_state['preprocessing_decisions']:
                            st.session_state['preprocessing_decisions']['high_cardinality'] = {}
                        
                        st.session_state['preprocessing_decisions']['high_cardinality'][issue['column']] = user_choice
            
            # --- Constant/Near-Constant Features ---
            st.subheader("Constant or Near-Constant Features")
            
            constant_issues = all_issues.get("constant_features", [])
            
            if not constant_issues:
                st.success("No constant or near-constant features detected")
            else:
                st.warning(f"Found {len(constant_issues)} column(s) with constant or near-constant values")
                st.caption("These features provide little to no predictive value")
                
                for issue in constant_issues:
                    severity = issue["severity"].upper()
                    
                    if issue['is_constant']:
                        title = f"[{severity}] {issue['column']} - CONSTANT (value: {issue['constant_value']})"
                    else:
                        title = f"[{severity}] {issue['column']} - {issue['dominant_percent']}% same value"
                    
                    with st.expander(title):
                        if issue['is_constant']:
                            st.write(f"**Constant Value:** {issue['constant_value']}")
                            st.write("This column has only one unique value and provides no information.")
                        else:
                            st.write(f"**Dominant Value:** {issue['dominant_value']}")
                            st.write(f"**Dominant Percentage:** {issue['dominant_percent']}%")
                            st.write(f"**Unique Values:** {issue['n_unique']}")
                        
                        st.write(f"**Suggested Fix:** {issue['fix_description']}")
                        
                        # User decision
                        fix_key = f"fix_constant_{issue['column']}"
                        options_list = ["No action", "Drop column", "Keep column"]
                        
                        # Default to drop for constant, no action for near-constant
                        default_idx = 1 if issue['is_constant'] else 0
                        
                        user_choice = st.selectbox(
                            f"Choose action for '{issue['column']}':",
                            options_list,
                            index=default_idx,
                            key=fix_key
                        )
                        
                        # Store user decision
                        if 'preprocessing_decisions' not in st.session_state:
                            st.session_state['preprocessing_decisions'] = {}
                        if 'constant_features' not in st.session_state['preprocessing_decisions']:
                            st.session_state['preprocessing_decisions']['constant_features'] = {}
                        
                        st.session_state['preprocessing_decisions']['constant_features'][issue['column']] = user_choice
            
            # Show current decisions summary
            st.subheader("Current Decisions Summary")
            
            has_decisions = False
            
            # Missing values decisions
            if 'preprocessing_decisions' in st.session_state and st.session_state['preprocessing_decisions'].get('missing_values'):
                missing_decisions = [
                    {"Type": "Missing Values", "Column": col, "Action": action}
                    for col, action in st.session_state['preprocessing_decisions']['missing_values'].items()
                    if action != "No action"
                ]
                if missing_decisions:
                    has_decisions = True
            else:
                missing_decisions = []
            
            # Outlier decisions
            if 'preprocessing_decisions' in st.session_state and st.session_state['preprocessing_decisions'].get('outliers'):
                outlier_decisions = [
                    {"Type": f"Outliers ({info['method']})", "Column": col, "Action": info['action']}
                    for col, info in st.session_state['preprocessing_decisions']['outliers'].items()
                    if info['action'] != "No action"
                ]
                if outlier_decisions:
                    has_decisions = True
            else:
                outlier_decisions = []
            
            # Class imbalance decisions
            if 'preprocessing_decisions' in st.session_state and st.session_state['preprocessing_decisions'].get('class_imbalance'):
                imbalance_info = st.session_state['preprocessing_decisions']['class_imbalance']
                if imbalance_info['action'] != "No action":
                    imbalance_decisions = [{"Type": "Class Imbalance", "Column": target_col or "Target", "Action": imbalance_info['action']}]
                    has_decisions = True
                else:
                    imbalance_decisions = []
            else:
                imbalance_decisions = []
            
            # High cardinality decisions
            if 'preprocessing_decisions' in st.session_state and st.session_state['preprocessing_decisions'].get('high_cardinality'):
                cardinality_decisions = [
                    {"Type": "High Cardinality", "Column": col, "Action": action}
                    for col, action in st.session_state['preprocessing_decisions']['high_cardinality'].items()
                    if action != "No action"
                ]
                if cardinality_decisions:
                    has_decisions = True
            else:
                cardinality_decisions = []
            
            # Constant feature decisions
            if 'preprocessing_decisions' in st.session_state and st.session_state['preprocessing_decisions'].get('constant_features'):
                constant_decisions = [
                    {"Type": "Constant Feature", "Column": col, "Action": action}
                    for col, action in st.session_state['preprocessing_decisions']['constant_features'].items()
                    if action != "No action"
                ]
                if constant_decisions:
                    has_decisions = True
            else:
                constant_decisions = []
            
            all_decisions = missing_decisions + outlier_decisions + imbalance_decisions + cardinality_decisions + constant_decisions
            
            if has_decisions and all_decisions:
                decisions_df = pd.DataFrame(all_decisions)
                st.dataframe(decisions_df, use_container_width=True)
            else:
                st.info("No actions selected yet")
            
            # --- Preprocessing Options ---
            st.markdown("---")
            st.header("Preprocessing Options")
            
            col1, col2 = st.columns(2)
            
            with col1:
                # Scaling options
                st.subheader("Feature Scaling")
                scaling_method = st.selectbox(
                    "Select scaling method for numerical features:",
                    ["None", "StandardScaler (Z-score)", "MinMaxScaler (0-1)"],
                    key="scaling_method"
                )
                
                # Get numerical columns (excluding target)
                numerical_cols = df.select_dtypes(include=['number']).columns.tolist()
                if target_col and target_col in numerical_cols:
                    numerical_cols.remove(target_col)
                
                if numerical_cols:
                    st.caption(f"Will apply to: {', '.join(numerical_cols[:5])}{'...' if len(numerical_cols) > 5 else ''}")
                else:
                    st.caption("No numerical columns to scale")
            
            with col2:
                # Encoding options
                st.subheader("Categorical Encoding")
                encoding_method = st.selectbox(
                    "Select encoding method for categorical features:",
                    ["One-Hot Encoding", "Ordinal Encoding"],
                    key="encoding_method"
                )
                
                # Get categorical columns (excluding target)
                categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
                if target_col and target_col in categorical_cols:
                    categorical_cols.remove(target_col)
                
                if categorical_cols:
                    st.caption(f"Will apply to: {', '.join(categorical_cols[:5])}{'...' if len(categorical_cols) > 5 else ''}")
                else:
                    st.caption("No categorical columns to encode")
            
            # Train-test split
            st.subheader("Train-Test Split")
            col1, col2 = st.columns(2)
            
            with col1:
                test_size = st.slider(
                    "Test set size (%):",
                    min_value=10,
                    max_value=40,
                    value=20,
                    step=5,
                    key="test_size"
                )
            
            with col2:
                random_state = st.number_input(
                    "Random seed:",
                    min_value=0,
                    max_value=9999,
                    value=42,
                    key="random_state"
                )
            
            st.caption(f"Split: {100-test_size}% training / {test_size}% testing")
            
            # Store preprocessing options
            st.session_state['preprocessing_options'] = {
                'scaling_method': scaling_method,
                'encoding_method': encoding_method,
                'test_size': test_size / 100,
                'random_state': int(random_state),
                'numerical_cols': numerical_cols,
                'categorical_cols': categorical_cols
            }
            
            # Apply Preprocessing Button
            st.markdown("---")
            
            if not target_col:
                st.error("Please select a target column in 'Upload & Data Info' before applying preprocessing.")
            else:
                if st.button("Apply Preprocessing", type="primary", use_container_width=True):
                    with st.spinner("Applying preprocessing..."):
                        try:
                            # Step 1: Clean data based on decisions
                            decisions = st.session_state.get('preprocessing_decisions', {})
                            df_clean, action_log = clean_data(df, decisions)
                            
                            # Step 2: Apply scaling
                            options = st.session_state.get('preprocessing_options', {})
                            if options.get('scaling_method') and options['scaling_method'] != "None":
                                scale_method = 'standard' if 'Standard' in options['scaling_method'] else 'minmax'
                                # Only scale columns that still exist
                                cols_to_scale = [c for c in options['numerical_cols'] if c in df_clean.columns]
                                df_clean, scaler = apply_scaling(df_clean, cols_to_scale, method=scale_method)
                                if cols_to_scale:
                                    action_log.append(f"Applied {options['scaling_method']} to {len(cols_to_scale)} numerical columns")
                            
                            # Step 3: Apply encoding
                            if options.get('encoding_method'):
                                encode_method = 'onehot' if 'One-Hot' in options['encoding_method'] else 'ordinal'
                                # Only encode columns that still exist
                                cols_to_encode = [c for c in options['categorical_cols'] if c in df_clean.columns]
                                df_clean, encoder = apply_encoding(df_clean, cols_to_encode, method=encode_method, target_col=target_col)
                                if cols_to_encode:
                                    action_log.append(f"Applied {options['encoding_method']} to {len(cols_to_encode)} categorical columns")
                            
                            # Step 4: Train-test split
                            test_size = options.get('test_size', 0.2)
                            random_state = options.get('random_state', 42)
                            
                            X_train, X_test, y_train, y_test = train_test_split_data(
                                df_clean, target_col, test_size=test_size, random_state=random_state
                            )
                            
                            action_log.append(f"Split data: {len(X_train)} training, {len(X_test)} testing samples")
                            
                            # Store results in session state
                            st.session_state['df_processed'] = df_clean
                            st.session_state['X_train'] = X_train
                            st.session_state['X_test'] = X_test
                            st.session_state['y_train'] = y_train
                            st.session_state['y_test'] = y_test
                            st.session_state['preprocessing_log'] = action_log
                            st.session_state['preprocessing_complete'] = True
                            
                            # Get summary
                            summary = get_preprocessing_summary(df, df_clean, action_log)
                            st.session_state['preprocessing_summary'] = summary
                            
                            st.success("Preprocessing completed successfully")
                            st.rerun()
                            
                        except Exception as e:
                            st.error(f"Error during preprocessing: {str(e)}")
            
            # Show preprocessing results if available
            if st.session_state.get('preprocessing_complete'):
                st.markdown("---")
                st.header("Preprocessing Results")
                
                summary = st.session_state.get('preprocessing_summary', {})
                
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Original Rows", summary.get('original_shape', (0,0))[0])
                with col2:
                    st.metric("Processed Rows", summary.get('processed_shape', (0,0))[0])
                with col3:
                    st.metric("Original Columns", summary.get('original_shape', (0,0))[1])
                with col4:
                    st.metric("Processed Columns", summary.get('processed_shape', (0,0))[1])
                
                # Show action log
                st.subheader("Action Log")
                for action in st.session_state.get('preprocessing_log', []):
                    st.write(f"• {action}")
                
                # Show train/test split info
                st.subheader("Train/Test Split")
                col1, col2 = st.columns(2)
                with col1:
                    X_train = st.session_state.get('X_train')
                    if X_train is not None:
                        st.write(f"**Training set:** {len(X_train)} samples, {X_train.shape[1]} features")
                with col2:
                    X_test = st.session_state.get('X_test')
                    if X_test is not None:
                        st.write(f"**Test set:** {len(X_test)} samples, {X_test.shape[1]} features")
                
                # Preview processed data
                st.subheader("Preview Processed Data")
                df_processed = st.session_state.get('df_processed')
                if df_processed is not None:
                    st.dataframe(df_processed.head(10), use_container_width=True)
                
                st.info("Data is ready for modeling! Go to the 'Model Training' section to train models.")

    elif options == "Model Training":
        st.header("Model Training & Hyperparameter Optimization")
        
        # Check if preprocessing is complete
        if not st.session_state.get('preprocessing_complete'):
            st.warning("Please complete preprocessing first in the 'Data Preprocessing' section.")
            st.info("Steps: Upload data → Select target → Apply preprocessing → Then train models")
        else:
            # Get the preprocessed data
            X_train = st.session_state.get('X_train')
            X_test = st.session_state.get('X_test')
            y_train = st.session_state.get('y_train')
            y_test = st.session_state.get('y_test')
            
            st.success(f"Data ready: {len(X_train)} training samples, {len(X_test)} test samples, {X_train.shape[1]} features")
            
            # Model Selection
            st.subheader("Select Models to Train")
            
            available_models = list(get_models().keys())
            
            col1, col2 = st.columns(2)
            with col1:
                select_all = st.checkbox("Select All Models", value=True)
            
            if select_all:
                selected_models = available_models
            else:
                selected_models = st.multiselect(
                    "Choose models:",
                    available_models,
                    default=["Logistic Regression", "Random Forest", "Baseline (Majority)"]
                )
            
            st.caption(f"Selected: {len(selected_models)} model(s)")
            
            # Hyperparameter Tuning Options
            st.subheader("Hyperparameter Tuning Options")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                use_hpo = st.checkbox("Enable Hyperparameter Tuning", value=True)
            
            with col2:
                if use_hpo:
                    search_type = st.selectbox(
                        "Search Strategy:",
                        ["Grid Search", "Randomized Search"],
                        help="Grid Search is exhaustive, Randomized Search is faster"
                    )
                else:
                    search_type = "Grid Search"
                    st.caption("Using default parameters")
            
            with col3:
                cv_folds = st.selectbox(
                    "Cross-Validation Folds:",
                    [3, 5, 10],
                    index=1,
                    help="Number of CV folds for hyperparameter tuning"
                )
            
            # Class imbalance handling
            st.subheader("Class Imbalance Handling")
            use_class_weights = st.checkbox(
                "Use Class Weights (for imbalanced data)",
                value=False,
                help="Automatically adjusts weights inversely proportional to class frequencies"
            )
            
            # Show hyperparameter grids if HPO enabled
            if use_hpo:
                with st.expander("View Hyperparameter Search Spaces"):
                    param_grids = get_hyperparameter_grids()
                    for model_name in selected_models:
                        if model_name in param_grids and param_grids[model_name]:
                            st.write(f"**{model_name}:**")
                            st.json(param_grids[model_name])
                        elif model_name == "Baseline":
                            st.write(f"**{model_name}:** No hyperparameters (baseline model)")
            
            # Train Models Button
            st.markdown("---")
            
            if not selected_models:
                st.error("Please select at least one model to train.")
            else:
                if st.button("Train Models", type="primary", use_container_width=True):
                    with st.spinner("Training models... This may take a few minutes."):
                        try:
                            # Convert search type
                            search_method = "grid" if "Grid" in search_type else "random"
                            
                            # Train all selected models
                            results = train_all_models(
                                X_train=X_train,
                                y_train=y_train,
                                X_test=X_test,
                                y_test=y_test,
                                use_hyperparameter_tuning=use_hpo,
                                search_type=search_method,
                                cv=cv_folds,
                                selected_models=selected_models,
                                use_class_weights=use_class_weights
                            )
                            
                            # Store results in session state
                            st.session_state['model_results'] = results
                            st.session_state['training_complete'] = True
                            
                            st.success("Model training completed")
                            st.rerun()
                            
                        except Exception as e:
                            st.error(f"Error during training: {str(e)}")
                            import traceback
                            st.code(traceback.format_exc())
            
            # Show results if training is complete
            if st.session_state.get('training_complete'):
                results = st.session_state.get('model_results', {})
                
                st.markdown("---")
                st.header("Training Results")
                
                # Results comparison table
                st.subheader("Model Comparison")
                results_df = get_results_dataframe(results)
                st.dataframe(results_df, use_container_width=True)
                
                # Highlight best model
                best_name, best_result = get_best_model(results, metric="f1_score")
                if best_name:
                    st.success(f"Best Model (by F1-Score): {best_name} with F1={best_result['f1_score']:.4f}")
                
                # Download results as CSV
                csv = results_df.to_csv(index=False)
                st.download_button(
                    label="Download Results as CSV",
                    data=csv,
                    file_name="model_comparison_results.csv",
                    mime="text/csv"
                )
                
                # Detailed results for each model
                st.subheader("Detailed Model Results")
                
                model_tabs = st.tabs(list(results.keys()))
                
                for idx, (model_name, result) in enumerate(results.items()):
                    with model_tabs[idx]:
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            # Metrics
                            st.write("**Performance Metrics:**")
                            metrics_df = pd.DataFrame({
                                "Metric": ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"],
                                "Value": [
                                    f"{result['accuracy']:.4f}",
                                    f"{result['precision']:.4f}",
                                    f"{result['recall']:.4f}",
                                    f"{result['f1_score']:.4f}",
                                    f"{result['roc_auc']:.4f}" if result['roc_auc'] else "N/A"
                                ]
                            })
                            st.dataframe(metrics_df, use_container_width=True, hide_index=True)
                            
                            # Best hyperparameters
                            if result.get('tuning_performed') and result.get('best_params'):
                                 st.write("**Best Hyperparameters:**")
                                 st.json(result['best_params'])
                            
                            # Training info
                            st.write(f"**Training Time:** {result['training_time']:.2f} seconds")
                            if result.get('cv_score'):
                                st.write(f"**CV Score (F1):** {result['cv_score']:.4f}")
                        
                        with col2:
                            # Confusion Matrix
                            if 'confusion_matrix' in result and result['confusion_matrix'] is not None:
                                st.write("**Confusion Matrix:**")
                                cm = result['confusion_matrix']
                                fig = px.imshow(
                                    cm,
                                    text_auto=True,
                                    color_continuous_scale='Blues',
                                    labels=dict(x="Predicted", y="Actual", color="Count"),
                                    title=f'{model_name} - Confusion Matrix'
                                )
                                st.plotly_chart(fig, use_container_width=True)
                            else:
                                st.warning("Confusion matrix not available for this model.")
                        
                        # ROC Curve (if available)
                        if result.get('fpr') is not None and result.get('tpr') is not None:
                            st.write("**ROC Curve:**")
                            fig = go.Figure()
                            fig.add_trace(go.Scatter(
                                x=result['fpr'], 
                                y=result['tpr'],
                                mode='lines',
                                name=f'ROC (AUC = {result["roc_auc"]:.4f})',
                                line=dict(color='blue', width=2)
                            ))
                            fig.add_trace(go.Scatter(
                                x=[0, 1], 
                                y=[0, 1],
                                mode='lines',
                                name='Random',
                                line=dict(color='black', width=2, dash='dash')
                            ))
                            fig.update_layout(
                                title=f'{model_name} - ROC Curve',
                                xaxis_title='False Positive Rate',
                                yaxis_title='True Positive Rate',
                                showlegend=True
                            )
                            st.plotly_chart(fig, use_container_width=True)
                
                # Metrics comparison charts
                st.subheader("Visual Comparison")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    # Bar chart of F1 scores
                    models_sorted = results_df.sort_values('F1-Score', ascending=True).reset_index(drop=True)
                    
                    # Create color list based on whether it's the best model
                    bar_colors = ['green' if m == best_name else 'steelblue' for m in models_sorted['Model']]
                    
                    fig = go.Figure(go.Bar(
                        x=models_sorted['F1-Score'].tolist(),
                        y=models_sorted['Model'].tolist(),
                        orientation='h',
                        marker_color=bar_colors,
                        text=[f"{v:.3f}" for v in models_sorted['F1-Score']],
                        textposition='outside',
                        textfont=dict(size=12)
                    ))
                    fig.update_layout(
                        title='Model Comparison by F1-Score',
                        xaxis_title='F1-Score',
                        yaxis_title='Model',
                        xaxis=dict(range=[0, min(1.1, max(models_sorted['F1-Score']) + 0.15)]),
                        showlegend=False
                    )
                    st.plotly_chart(fig, use_container_width=True)
                
                with col2:
                    # Grouped bar chart of all metrics
                    metrics_data = []
                    for _, row in results_df.iterrows():
                        for metric in ['Accuracy', 'Precision', 'Recall', 'F1-Score']:
                            metrics_data.append({
                                'Model': row['Model'],
                                'Metric': metric,
                                'Value': row[metric]
                            })
                    
                    metrics_df = pd.DataFrame(metrics_data)
                    fig = px.bar(
                        metrics_df,
                        x='Model',
                        y='Value',
                        color='Metric',
                        barmode='group',
                        title='All Metrics by Model',
                        labels={'Value': 'Score'},
                    )
                    fig.update_layout(yaxis=dict(range=[0, 1]))
                    st.plotly_chart(fig, use_container_width=True)
                
                st.info("Training complete! Go to 'Results & Reports' section for the final summary and report generation.")

    elif options == "Results & Reports":
        st.header("Results & Report Generation")
        
        # Check if training is complete
        if not st.session_state.get('training_complete'):
            st.warning("No training results available. Please complete the following steps first:")
            st.info("""
            1. **Upload & Data Info**: Upload your dataset and select target column
            2. **Exploratory Analysis**: Review exploratory data analysis
            3. **Data Preprocessing**: Apply data preprocessing
            4. **Model Training**: Train and evaluate models
            """)
        else:
            # Get all data for report
            model_results = st.session_state.get('model_results', {})
            best_model_name, best_result = get_best_model(model_results, metric="f1_score")
            
            # Store best model name in session for report
            st.session_state['best_model_name'] = best_model_name
            
            # Executive Summary
            st.subheader("Executive Summary")
            
            if best_model_name and best_result:
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric("Best Model", best_model_name)
                with col2:
                    st.metric("Accuracy", f"{best_result.get('accuracy', 0):.2%}")
                with col3:
                    st.metric("F1-Score", f"{best_result.get('f1_score', 0):.4f}")
                with col4:
                    roc = best_result.get('roc_auc')
                    st.metric("ROC-AUC", f"{roc:.4f}" if roc else "N/A")
                
                st.success(f"Recommendation: Deploy {best_model_name} for production use based on highest F1-Score.")
            
            st.markdown("---")
            
            # Dataset Summary
            st.subheader("Dataset Summary")
            
            df = st.session_state.get('df')
            target_col = st.session_state.get('target_col')
            
            if df is not None:
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Total Samples", len(df))
                with col2:
                    st.metric("Total Features", len(df.columns) - 1 if target_col else len(df.columns))
                with col3:
                    st.metric("Target Column", target_col or "N/A")
                
                if target_col:
                    st.write("**Class Distribution:**")
                    class_dist = df[target_col].value_counts()
                    col1, col2 = st.columns([1, 2])
                    with col1:
                        st.dataframe(class_dist, use_container_width=True)
                    with col2:
                        fig = px.bar(
                            x=class_dist.values,
                            y=class_dist.index,
                            orientation='h',
                            title='Class Distribution',
                            labels={'x': 'Count', 'y': target_col}
                        )
                        st.plotly_chart(fig, use_container_width=True)
            
            st.markdown("---")
            
            # Preprocessing Summary
            st.subheader("Preprocessing Summary")
            
            preprocessing_summary = st.session_state.get('preprocessing_summary')
            if preprocessing_summary:
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Original Shape", str(preprocessing_summary.get('original_shape', 'N/A')))
                with col2:
                    st.metric("Processed Shape", str(preprocessing_summary.get('processed_shape', 'N/A')))
                with col3:
                    st.metric("Actions Taken", preprocessing_summary.get('actions_taken', 0))
                
                if 'action_log' in preprocessing_summary and preprocessing_summary['action_log']:
                    with st.expander("View Preprocessing Actions"):
                        for i, action in enumerate(preprocessing_summary['action_log'], 1):
                            st.write(f"{i}. {action}")
            else:
                st.info("Preprocessing summary not available.")
            
            st.markdown("---")
            
            # Model Comparison Summary
            st.subheader("Model Comparison Summary")
            
            if model_results:
                results_df = get_results_dataframe(model_results)
                st.dataframe(results_df, use_container_width=True)
                
                # Visual comparison
                col1, col2 = st.columns(2)
                
                with col1:
                    models_sorted = results_df.sort_values('F1-Score', ascending=True).reset_index(drop=True)
                    
                    # Create color list based on whether it's the best model
                    bar_colors = ['#27ae60' if m == best_model_name else '#3498db' for m in models_sorted['Model']]
                    
                    fig = go.Figure(go.Bar(
                        x=models_sorted['F1-Score'].tolist(),
                        y=models_sorted['Model'].tolist(),
                        orientation='h',
                        marker_color=bar_colors,
                        text=[f"{v:.3f}" for v in models_sorted['F1-Score']],
                        textposition='outside',
                        textfont=dict(size=12)
                    ))
                    fig.update_layout(
                        title='Model Ranking by F1-Score',
                        xaxis_title='F1-Score',
                        yaxis_title='Model',
                        xaxis=dict(range=[0, min(1.1, max(models_sorted['F1-Score']) + 0.15)]),
                        showlegend=False
                    )
                    st.plotly_chart(fig, use_container_width=True)
                
                with col2:
                    # Radar/spider chart style comparison for top 3
                    top3 = results_df.head(3)
                    
                    metrics_data = []
                    for _, row in top3.iterrows():
                        for metric in ['Accuracy', 'Precision', 'Recall', 'F1-Score']:
                            metrics_data.append({
                                'Model': row['Model'],
                                'Metric': metric,
                                'Value': row[metric]
                            })
                    
                    metrics_df_top3 = pd.DataFrame(metrics_data)
                    fig = px.bar(
                        metrics_df_top3,
                        x='Model',
                        y='Value',
                        color='Metric',
                        barmode='group',
                        title='Top 3 Models - All Metrics',
                        labels={'Value': 'Score'},
                        color_discrete_map={
                            'Accuracy': '#3498db',
                            'Precision': '#e74c3c',
                            'Recall': '#2ecc71',
                            'F1-Score': '#9b59b6'
                        }
                    )
                    fig.update_layout(yaxis=dict(range=[0, 1.1]))
                    st.plotly_chart(fig, use_container_width=True)
            
            st.markdown("---")
            
            # Report Generation
            st.subheader("Generate Report")
            
            st.write("Generate a comprehensive report of the entire AutoML pipeline.")
            
            col1, col2 = st.columns(2)
            
            # Prepare report data
            report_data = get_report_data_from_session(st.session_state)
            
            # Ensure EDA summary is available (compute if not already done)
            if report_data.get('eda_summary') is None and df is not None:
                eda_summary = {
                    'missing_values': {},
                    'outliers': {},
                    'correlations': [],
                    'numerical_stats': {},
                    'categorical_stats': {},
                    'data_types': {}
                }
                
                # Missing values
                missing = df.isnull().sum()
                for col in missing[missing > 0].index:
                    eda_summary['missing_values'][col] = {
                        'count': int(missing[col]),
                        'percentage': round(missing[col] / len(df) * 100, 2)
                    }
                
                # Outliers detection
                numerical_cols = df.select_dtypes(include=['number']).columns.tolist()
                for col in numerical_cols:
                    Q1 = df[col].quantile(0.25)
                    Q3 = df[col].quantile(0.75)
                    IQR = Q3 - Q1
                    outliers = ((df[col] < Q1 - 1.5 * IQR) | (df[col] > Q3 + 1.5 * IQR)).sum()
                    if outliers > 0:
                        eda_summary['outliers'][col] = int(outliers)
                
                # Correlation analysis (top correlated pairs)
                if len(numerical_cols) > 1:
                    corr_matrix = df[numerical_cols].corr()
                    for i in range(len(numerical_cols)):
                        for j in range(i+1, len(numerical_cols)):
                            corr_val = corr_matrix.iloc[i, j]
                            if abs(corr_val) > 0.5:  # Only show significant correlations
                                eda_summary['correlations'].append({
                                    'feature1': numerical_cols[i],
                                    'feature2': numerical_cols[j],
                                    'correlation': round(corr_val, 3)
                                })
                
                # Numerical statistics
                for col in numerical_cols:
                    eda_summary['numerical_stats'][col] = {
                        'mean': round(df[col].mean(), 2),
                        'std': round(df[col].std(), 2),
                        'min': round(df[col].min(), 2),
                        'max': round(df[col].max(), 2)
                    }
                
                # Categorical statistics
                categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
                for col in categorical_cols:
                    eda_summary['categorical_stats'][col] = {
                        'unique_values': int(df[col].nunique()),
                        'most_common': str(df[col].mode().iloc[0]) if len(df[col].mode()) > 0 else 'N/A',
                        'most_common_count': int(df[col].value_counts().iloc[0]) if len(df[col].value_counts()) > 0 else 0
                    }
                
                # Data types summary
                eda_summary['data_types'] = {
                    'numerical': len(numerical_cols),
                    'categorical': len(categorical_cols),
                    'total_features': len(df.columns)
                }
                
                report_data['eda_summary'] = eda_summary
            
            # Ensure issues are available (detect if not already done)
            issues_detected = st.session_state.get('issues_detected', [])
            if not issues_detected and df is not None and target_col:
                all_issues = detect_issues(df, target_col)
                for issue_type, issues in all_issues.items():
                    if isinstance(issues, list):
                        issues_detected.extend(issues)
                    elif issues is not None:
                        issues_detected.append(issues)
            report_data['issues_detected'] = issues_detected
            report_data['best_model_name'] = best_model_name
            
            with col1:
                st.write("Download PDF Report")
                st.caption("Comprehensive PDF report with all pipeline details")
                
                try:
                    pdf_bytes = generate_pdf_report(**report_data)
                    st.download_button(
                        label="Download PDF Report",
                        data=pdf_bytes,
                        file_name="automl_classification_report.pdf",
                        mime="application/pdf",
                        use_container_width=True
                    )
                except Exception as e:
                    st.error(f"Error generating PDF: {str(e)}")
                    st.info("Try installing fpdf: pip install fpdf")
            
            with col2:
                st.write("Download HTML Report")
                st.caption("Interactive HTML report for web viewing")
                
                try:
                    html_content = generate_html_report(**report_data)
                    st.download_button(
                        label="Download HTML Report",
                        data=html_content,
                        file_name="automl_classification_report.html",
                        mime="text/html",
                        use_container_width=True
                    )
                except Exception as e:
                    st.error(f"Error generating HTML: {str(e)}")
            
            st.markdown("---")
            
            # Best Model Details
            st.subheader("Best Model Details")
            
            if best_model_name and best_result:
                col1, col2 = st.columns(2)
                
                with col1:
                    st.write("**Performance Metrics:**")
                    metrics_data = {
                        "Metric": ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "Training Time"],
                        "Value": [
                            f"{best_result.get('accuracy', 0):.4f}",
                            f"{best_result.get('precision', 0):.4f}",
                            f"{best_result.get('recall', 0):.4f}",
                            f"{best_result.get('f1_score', 0):.4f}",
                            f"{best_result.get('roc_auc', 0):.4f}" if best_result.get('roc_auc') else "N/A",
                            f"{best_result.get('training_time', 0):.2f}s"
                        ]
                    }
                    st.dataframe(pd.DataFrame(metrics_data), use_container_width=True, hide_index=True)
                    
                    if best_result.get('best_params'):
                        st.write("**Optimized Hyperparameters:**")
                        st.json(best_result['best_params'])
                
                with col2:
                    if best_result.get('confusion_matrix') is not None:
                        st.write("**Confusion Matrix:**")
                        cm = best_result['confusion_matrix']
                        fig = px.imshow(
                            cm,
                            text_auto=True,
                            color_continuous_scale='Blues',
                            labels=dict(x="Predicted", y="Actual", color="Count"),
                            title=f'{best_model_name} - Confusion Matrix'
                        )
                        st.plotly_chart(fig, use_container_width=True)
            
            st.markdown("---")
            
            # Recommendations
            st.subheader("Recommendations")
            
            if best_model_name and best_result:
                f1 = best_result.get('f1_score', 0)
                
                if f1 >= 0.9:
                    st.success("Excellent Performance! The model is ready for deployment.")
                    recommendation = "The model shows excellent predictive performance. Consider deploying with monitoring."
                elif f1 >= 0.8:
                    st.info("Good Performance! The model can be deployed with monitoring.")
                    recommendation = "The model shows good performance. Deploy with regular monitoring for drift."
                elif f1 >= 0.7:
                    st.warning("Acceptable Performance. Consider improvements before deployment.")
                    recommendation = "The model shows acceptable performance. Consider feature engineering or collecting more data."
                else:
                    st.error("Performance Needs Improvement. Review data and features.")
                    recommendation = "The model performance is below expectations. Review data quality, features, and consider alternative approaches."
                
                st.write(recommendation)
                
                st.write("**Next Steps:**")
                st.markdown("""
                1. Validate the model on new, unseen data
                2. Monitor model performance in production
                3. Consider periodic retraining with new data
                4. Document model decisions for stakeholders
                5. Implement appropriate model governance
                """)

    elif options == "Data Insights Chat":
        # Custom CSS for chat interface
        st.markdown("""
        <style>
        /* Center the title */
        .chat-title {
            text-align: center;
            font-size: 3rem;
            font-weight: 700;
            color: #f8fafc;
            margin-bottom: 2rem;
        }
        
        /* Remove border from text input and style it */
        div[data-testid="stTextInput"] > div > div {
            border: none !important;
            box-shadow: none !important;
        }
        
        div[data-testid="stTextInput"] > div > div:focus-within {
             box-shadow: none !important;
        }
        
        /* Hide the label completely */
        label[data-testid="stWidgetLabel"] {
            display: none;
        }
        
        /* Remove default chat input styling */
        div[data-testid="stChatInput"] {
             background-color: transparent !important;
        }

        div[data-testid="stChatInput"] > div {
             border: 1px solid #334155 !important;
             border-radius: 20px !important;
             background-color: #1e293b !important;
             box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1) !important;
        }
        
        div[data-testid="stChatInput"] textarea {
            background-color: transparent !important;
            border: none !important;
            color: #f8fafc !important;
        }
        
        div[data-testid="stChatInput"] > div:focus-within {
            border: 1px solid #3b82f6 !important;
            box-shadow: 0 0 0 2px rgba(59, 130, 246, 0.3) !important;
        }
        </style>
        """, unsafe_allow_html=True)
        
        # Check if dataset is loaded
        if 'df' not in st.session_state:
            st.warning("Please upload a dataset first in the 'Upload & Data Info' section.")
            st.info("""
            ### How to get started:
            1. Go to **Upload & Data Info** section
            2. Upload a CSV file or load the sample dataset
            3. Return here to start analyzing your data with AI
            """)
        else:
            df = st.session_state['df']
            
            # Initialize chat assistant
            if 'chat_assistant' not in st.session_state:
                assistant = get_chat_assistant()
                if isinstance(assistant, tuple):  # Error occurred
                    st.error(f"Failed to initialize chat assistant: {assistant[1]}")
                    st.info("Please ensure GROQ_API_KEY is set in your .env file")
                    st.stop()
                st.session_state['chat_assistant'] = assistant
            
            # Initialize chat history
            if 'chat_history' not in st.session_state:
                st.session_state['chat_history'] = []
            
            # Initialize dataset context
            if 'dataset_context' not in st.session_state or st.session_state.get('last_df_shape') != df.shape:
                st.session_state['dataset_context'] = st.session_state['chat_assistant'].prepare_dataset_context(df)
                st.session_state['last_df_shape'] = df.shape
            
            # Main Chat Interface
            
            # Header with Clear Button
            col1, col2 = st.columns([6, 1])
            with col1:
                st.subheader("AI Assistant for your data")
            with col2:
                if st.button("Clear Chat", use_container_width=True, type="secondary"):
                    st.session_state['chat_history'] = []
                    st.rerun()

            # Empty State
            if len(st.session_state['chat_history']) == 0:
                st.write("")
                st.write("")
                st.markdown('<h1 class="chat-title">Talk to your data</h1>', unsafe_allow_html=True)
                st.write("")
                
                # Suggested Questions Pills
                st.markdown("""
                    <style>
                    div.stButton > button:first-child {
                        border-radius: 20px;
                        border: 1px solid #334155;
                        background-color: #1e293b;
                        color: #f8fafc;
                        font-weight: 500;
                    }
                    div.stButton > button:hover {
                        border-color: #3b82f6;
                        color: #3b82f6;
                        background-color: #0f172a;
                    }
                    </style>
                """, unsafe_allow_html=True)
                
                col1, col2, col3 = st.columns(3)
                suggestions = [
                    "Show data summary", 
                    "Check for missing values", 
                    "Plot correlation heatmap"
                ]
                
                selected_suggestion = None
                with col1:
                    if st.button(suggestions[0], use_container_width=True):
                        selected_suggestion = suggestions[0]
                with col2:
                    if st.button(suggestions[1], use_container_width=True):
                        selected_suggestion = suggestions[1]
                with col3:
                    if st.button(suggestions[2], use_container_width=True):
                        selected_suggestion = suggestions[2]
                
                if selected_suggestion:
                    # Add user message to history
                    st.session_state['chat_history'].append({
                        'role': 'user',
                        'content': selected_suggestion
                    })
                    
                    # Get AI response immediately
                    with st.spinner("Thinking..."):
                        try:
                            response = st.session_state['chat_assistant'].chat(
                                selected_suggestion,
                                st.session_state['chat_history'][:-1],
                                st.session_state['dataset_context']
                            )
                            
                            st.session_state['chat_history'].append({
                                'role': 'assistant',
                                'content': response
                            })
                            
                        except Exception as e:
                            st.error(f"Error: {str(e)}")
                            st.session_state['chat_history'].pop()
                            
                    st.rerun()

            # Display Chat History
            for message in st.session_state['chat_history']:
                role = message['role']
                content = message['content']
                
                if role == "user":
                    # User message - right aligned, no emoji
                    st.markdown(
                        f'<div style="display: flex; justify-content: flex-end; margin: 10px 0;">'
                        f'<div style="background-color: #1e293b; color: #f8fafc; padding: 10px 15px; border-radius: 15px; max-width: 80%; text-align: left; border: 1px solid #334155;">'
                        f'{content}'
                        f'</div>'
                        f'</div>',
                        unsafe_allow_html=True
                    )
                else:
                    # Assistant message - no emoji avatar, clean text
                    with st.container():
                        # Extract and display code blocks separately
                        code_blocks = st.session_state['chat_assistant'].extract_code_from_response(content)
                        
                        # Display the text content (without code blocks)
                        text_content = content
                        for code in code_blocks:
                            text_content = text_content.replace(f'```python\n{code}```', '')
                        
                        if text_content.strip():
                            st.markdown(text_content)
                        
                        # Execute and display visualizations
                        if code_blocks:
                            for code in code_blocks:
                                with st.expander("View Code", expanded=False):
                                    st.code(code, language="python")
                                
                                # Try to execute the code
                                success, result = st.session_state['chat_assistant'].execute_visualization_code(code, df)
                                
                                if success:
                                    st.plotly_chart(result, use_container_width=True)
                                else:
                                    st.error(f"Failed to generate visualization: {result}")
            
            # User Input
            if prompt := st.chat_input("Ask something about your data..."):
                # Add user message to history
                st.session_state['chat_history'].append({
                    "role": "user",
                    "content": prompt
                })
                
                # Display user message immediately using custom HTML
                st.markdown(
                    f'<div style="display: flex; justify-content: flex-end; margin: 10px 0;">'
                    f'<div style="background-color: #1e293b; color: #f8fafc; padding: 10px 15px; border-radius: 15px; max-width: 80%; text-align: left; border: 1px solid #334155;">'
                    f'{prompt}'
                    f'</div>'
                    f'</div>',
                    unsafe_allow_html=True
                )
                
                # Generate and display assistant response
                with st.container():
                    with st.spinner("Thinking..."):
                        try:
                            response = st.session_state['chat_assistant'].chat(
                                prompt,
                                st.session_state['chat_history'][:-1],
                                st.session_state['dataset_context']
                            )
                            
                            # Add assistant response to history
                            st.session_state['chat_history'].append({
                                "role": "assistant",
                                "content": response
                            })
                            
                            # Rerun to update the UI
                            st.rerun()
                            
                        except Exception as e:
                            st.error(f"Error: {str(e)}")
                            # Remove the failed user message so they can try again
                            if st.session_state['chat_history'] and st.session_state['chat_history'][-1]['role'] == 'user':
                                st.session_state['chat_history'].pop()
 
if __name__ == "__main__":
    main()
