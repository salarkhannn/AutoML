import streamlit as st
import pandas as pd
from src.data_loader import load_csv
from src.eda import (
    show_basic_info, analyze_missing_values, detect_outliers, 
    plot_correlation, plot_distributions, plot_categorical_distributions,
    show_class_distribution
)
from src.preprocessing import detect_issues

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
        if 'df' not in st.session_state:
            st.warning("Please upload a dataset first in the 'Upload & Info' section.")
        else:
            df = st.session_state['df']
            target_col = st.session_state.get('target_col', None)
            
            st.header("🔍 Issue Detection & Data Quality")
            
            # Check if target column is selected
            if not target_col:
                st.warning("⚠️ Please select a target column in the 'Upload & Info' section for complete issue detection.")
            
            # Detect all issues (pass target_col for class imbalance detection)
            all_issues = detect_issues(df, target_col)
            
            # --- Missing Values Issues ---
            st.subheader("Missing Values Issues")
            missing_issues = all_issues.get("missing_values", [])
            
            if not missing_issues:
                st.success("✅ No missing values detected!")
            else:
                st.warning(f"⚠️ Found {len(missing_issues)} column(s) with missing values")
                
                for issue in missing_issues:
                    severity_color = {"high": "🔴", "medium": "🟡", "low": "🟢"}
                    severity_icon = severity_color.get(issue["severity"], "⚪")
                    
                    with st.expander(f"{severity_icon} {issue['column']} - {issue['missing_percent']}% missing ({issue['missing_count']} values)"):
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
            st.subheader("Outlier Detection Issues")
            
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
                st.success("✅ No significant outliers detected!")
            else:
                st.warning(f"⚠️ Found outliers in {len(outlier_issues)} column(s)")
                
                for issue in outlier_issues:
                    severity_color = {"high": "🔴", "medium": "🟡", "low": "🟢"}
                    severity_icon = severity_color.get(issue["severity"], "⚪")
                    
                    with st.expander(f"{severity_icon} {issue['column']} - {issue['outlier_percent']}% outliers ({issue['outlier_count']} values)"):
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
                st.info("ℹ️ Select a target column in 'Upload & Info' to check for class imbalance.")
            else:
                imbalance_issue = all_issues.get("class_imbalance", None)
                
                if imbalance_issue is None:
                    st.success(f"✅ No significant class imbalance detected in '{target_col}'!")
                else:
                    severity_color = {"high": "🔴", "medium": "🟡", "low": "🟢"}
                    severity_icon = severity_color.get(imbalance_issue["severity"], "⚪")
                    
                    st.warning(f"⚠️ Class imbalance detected in target column '{target_col}'")
                    
                    with st.expander(f"{severity_icon} Imbalance Ratio: {imbalance_issue['imbalance_ratio']:.2%} (minority/majority)"):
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
                st.success("✅ No high cardinality categorical features detected!")
            else:
                st.warning(f"⚠️ Found {len(cardinality_issues)} column(s) with high cardinality")
                st.caption("High cardinality can cause issues with one-hot encoding (creates too many features)")
                
                for issue in cardinality_issues:
                    severity_color = {"high": "🔴", "medium": "🟡", "low": "🟢"}
                    severity_icon = severity_color.get(issue["severity"], "⚪")
                    
                    with st.expander(f"{severity_icon} {issue['column']} - {issue['n_unique']} unique values ({issue['cardinality_ratio']:.1%} of rows)"):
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
                st.success("✅ No constant or near-constant features detected!")
            else:
                st.warning(f"⚠️ Found {len(constant_issues)} column(s) with constant or near-constant values")
                st.caption("These features provide little to no predictive value")
                
                for issue in constant_issues:
                    severity_color = {"high": "🔴", "medium": "🟡", "low": "🟢"}
                    severity_icon = severity_color.get(issue["severity"], "⚪")
                    
                    if issue['is_constant']:
                        title = f"{severity_icon} {issue['column']} - CONSTANT (value: {issue['constant_value']})"
                    else:
                        title = f"{severity_icon} {issue['column']} - {issue['dominant_percent']}% same value"
                    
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
            st.subheader("📋 Current Decisions Summary")
            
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
                st.info("No actions selected yet.")

    elif options == "Modeling":
        st.write("Modeling module coming soon...")

    elif options == "Results":
        st.write("Results module coming soon...")

if __name__ == "__main__":
    main()
