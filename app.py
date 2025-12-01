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
            
            st.header("🔍 Issue Detection & Data Quality")
            
            # Detect all issues
            all_issues = detect_issues(df)
            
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
            
            # Show current decisions summary
            if 'preprocessing_decisions' in st.session_state and st.session_state['preprocessing_decisions'].get('missing_values'):
                st.subheader("📋 Current Decisions Summary")
                decisions_df = pd.DataFrame([
                    {"Column": col, "Action": action}
                    for col, action in st.session_state['preprocessing_decisions']['missing_values'].items()
                    if action != "No action"
                ])
                if not decisions_df.empty:
                    st.dataframe(decisions_df, use_container_width=True)
                else:
                    st.info("No actions selected yet.")

    elif options == "Modeling":
        st.write("Modeling module coming soon...")

    elif options == "Results":
        st.write("Results module coming soon...")

if __name__ == "__main__":
    main()
