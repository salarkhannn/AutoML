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


def detect_outliers_iqr(df):
    """
    Detects outliers using the IQR (Interquartile Range) method for numerical columns.
    
    Returns:
        list: List of dictionaries containing outlier issue details for each column.
              Each dict has: column, outlier_count, outlier_percent, bounds, suggested_fix
    """
    issues = []
    numerical_cols = df.select_dtypes(include=[np.number]).columns
    
    for col in numerical_cols:
        # Skip columns with all NaN values
        if df[col].dropna().empty:
            continue
            
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        outlier_mask = (df[col] < lower_bound) | (df[col] > upper_bound)
        outlier_count = outlier_mask.sum()
        
        if outlier_count > 0:
            outlier_percent = (outlier_count / len(df)) * 100
            
            # Suggest fix based on outlier percentage
            if outlier_percent > 10:
                suggested_fix = "cap"
                fix_description = "Cap outliers at bounds (recommended for high outlier %)"
            else:
                suggested_fix = "remove"
                fix_description = "Remove outlier rows (recommended for low outlier %)"
            
            issues.append({
                "type": "outliers",
                "column": col,
                "method": "IQR",
                "outlier_count": int(outlier_count),
                "outlier_percent": round(outlier_percent, 2),
                "lower_bound": round(float(lower_bound), 4),
                "upper_bound": round(float(upper_bound), 4),
                "suggested_fix": suggested_fix,
                "fix_description": fix_description,
                "severity": "high" if outlier_percent > 15 else "medium" if outlier_percent > 5 else "low"
            })
    
    return issues


def detect_outliers_zscore(df, threshold=3):
    """
    Detects outliers using the Z-score method for numerical columns.
    
    Args:
        df: DataFrame to analyze
        threshold: Z-score threshold (default 3 = 3 standard deviations)
    
    Returns:
        list: List of dictionaries containing outlier issue details for each column.
    """
    issues = []
    numerical_cols = df.select_dtypes(include=[np.number]).columns
    
    for col in numerical_cols:
        # Skip columns with all NaN values or zero std
        col_data = df[col].dropna()
        if col_data.empty or col_data.std() == 0:
            continue
        
        mean = col_data.mean()
        std = col_data.std()
        
        z_scores = np.abs((df[col] - mean) / std)
        outlier_mask = z_scores > threshold
        outlier_count = outlier_mask.sum()
        
        if outlier_count > 0:
            outlier_percent = (outlier_count / len(df)) * 100
            
            # Suggest fix based on outlier percentage
            if outlier_percent > 10:
                suggested_fix = "cap"
                fix_description = "Cap outliers at ±3 std (recommended for high outlier %)"
            else:
                suggested_fix = "remove"
                fix_description = "Remove outlier rows (recommended for low outlier %)"
            
            issues.append({
                "type": "outliers",
                "column": col,
                "method": "Z-score",
                "outlier_count": int(outlier_count),
                "outlier_percent": round(outlier_percent, 2),
                "z_threshold": threshold,
                "mean": round(float(mean), 4),
                "std": round(float(std), 4),
                "suggested_fix": suggested_fix,
                "fix_description": fix_description,
                "severity": "high" if outlier_percent > 15 else "medium" if outlier_percent > 5 else "low"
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
        "outliers_iqr": detect_outliers_iqr(df),
        "outliers_zscore": detect_outliers_zscore(df),
    }
    return issues

def clean_data(df, decisions):
    """
    Applies preprocessing based on user decisions.
    """
    pass
