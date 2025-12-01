import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler, OneHotEncoder, OrdinalEncoder


def detect_missing_values(df):
    """
    Detects columns with missing values and returns issue details.
    
    Returns:
        list: List of dictionaries containing issue details for each column with missing values.
              Each dict has: column, missing_count, missing_percent, suggested_fix
    """
    issues = []
    
    for col in df.columns:
        missing_count = df[col].isnull().sum()
        if missing_count > 0:
            missing_percent = (missing_count / len(df)) * 100
            dtype = df[col].dtype
            
            # Suggest fix based on data type and missing percentage
            if missing_percent > 50:
                suggested_fix = "drop_column"
                fix_description = f"Drop column (>{missing_percent:.1f}% missing)"
            elif np.issubdtype(dtype, np.number):
                suggested_fix = "impute_median"
                fix_description = "Impute with median (recommended for numerical)"
            else:
                suggested_fix = "impute_mode"
                fix_description = "Impute with mode (recommended for categorical)"
            
            issues.append({
                "type": "missing_values",
                "column": col,
                "missing_count": int(missing_count),
                "missing_percent": round(missing_percent, 2),
                "suggested_fix": suggested_fix,
                "fix_description": fix_description,
                "severity": "high" if missing_percent > 20 else "medium" if missing_percent > 5 else "low"
            })
    
    return issues


def detect_issues(df):
    """
    Flags potential data quality issues.
    
    Returns:
        dict: Dictionary containing all detected issues categorized by type.
    """
    issues = {
        "missing_values": detect_missing_values(df),
    }
    return issues

def clean_data(df, decisions):
    """
    Applies preprocessing based on user decisions.
    """
    pass
