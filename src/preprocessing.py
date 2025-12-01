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


def detect_class_imbalance(df, target_col, imbalance_threshold=0.2):
    """
    Detects class imbalance in the target column for classification tasks.
    
    Args:
        df: DataFrame to analyze
        target_col: Name of the target column
        imbalance_threshold: Minimum ratio of minority to majority class to consider balanced (default 0.2 = 20%)
    
    Returns:
        dict or None: Issue details if imbalance detected, None otherwise.
    """
    if target_col not in df.columns:
        return None
    
    class_counts = df[target_col].value_counts()
    total_samples = len(df)
    n_classes = len(class_counts)
    
    if n_classes < 2:
        return None
    
    # Calculate imbalance ratio (minority / majority)
    min_class_count = class_counts.min()
    max_class_count = class_counts.max()
    imbalance_ratio = min_class_count / max_class_count
    
    # Calculate the class distribution
    class_distribution = {str(cls): {"count": int(count), "percent": round((count / total_samples) * 100, 2)} 
                          for cls, count in class_counts.items()}
    
    minority_class = class_counts.idxmin()
    majority_class = class_counts.idxmax()
    
    if imbalance_ratio < imbalance_threshold:
        # Determine severity
        if imbalance_ratio < 0.05:
            severity = "high"
            suggested_fix = "smote"
            fix_description = "Apply SMOTE oversampling (recommended for severe imbalance)"
        elif imbalance_ratio < 0.1:
            severity = "medium"
            suggested_fix = "class_weight"
            fix_description = "Use class weights during training (recommended)"
        else:
            severity = "low"
            suggested_fix = "class_weight"
            fix_description = "Consider using class weights or stratified sampling"
        
        return {
            "type": "class_imbalance",
            "column": target_col,
            "n_classes": n_classes,
            "imbalance_ratio": round(imbalance_ratio, 4),
            "minority_class": str(minority_class),
            "minority_count": int(min_class_count),
            "majority_class": str(majority_class),
            "majority_count": int(max_class_count),
            "class_distribution": class_distribution,
            "suggested_fix": suggested_fix,
            "fix_description": fix_description,
            "severity": severity
        }
    
    return None


def detect_high_cardinality(df, target_col=None, cardinality_threshold=20, cardinality_ratio_threshold=0.5):
    """
    Detects categorical columns with high cardinality (too many unique values).
    High cardinality can cause issues with one-hot encoding (too many features).
    
    Args:
        df: DataFrame to analyze
        target_col: Target column to exclude from analysis
        cardinality_threshold: Absolute number of unique values to flag (default 20)
        cardinality_ratio_threshold: Ratio of unique values to total rows (default 0.5 = 50%)
    
    Returns:
        list: List of dictionaries containing high cardinality issue details.
    """
    issues = []
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns
    
    for col in categorical_cols:
        # Skip target column
        if col == target_col:
            continue
        
        n_unique = df[col].nunique()
        n_rows = len(df)
        cardinality_ratio = n_unique / n_rows
        
        # Flag if exceeds absolute threshold OR ratio threshold
        is_high_cardinality = n_unique > cardinality_threshold or cardinality_ratio > cardinality_ratio_threshold
        
        if is_high_cardinality:
            # Get top values for context
            top_values = df[col].value_counts().head(5).to_dict()
            
            # Determine severity and suggestion
            if cardinality_ratio > 0.9:  # Nearly unique (like IDs)
                severity = "high"
                suggested_fix = "drop_column"
                fix_description = "Drop column (appears to be an ID or unique identifier)"
            elif n_unique > 50:
                severity = "high"
                suggested_fix = "ordinal_encode"
                fix_description = "Use ordinal encoding or consider dropping"
            elif n_unique > 20:
                severity = "medium"
                suggested_fix = "ordinal_encode"
                fix_description = "Use ordinal encoding instead of one-hot"
            else:
                severity = "low"
                suggested_fix = "ordinal_encode"
                fix_description = "Consider ordinal encoding to reduce features"
            
            issues.append({
                "type": "high_cardinality",
                "column": col,
                "n_unique": int(n_unique),
                "n_rows": int(n_rows),
                "cardinality_ratio": round(cardinality_ratio, 4),
                "top_values": {str(k): int(v) for k, v in top_values.items()},
                "suggested_fix": suggested_fix,
                "fix_description": fix_description,
                "severity": severity
            })
    
    return issues


def detect_constant_features(df, target_col=None, near_constant_threshold=0.95):
    """
    Detects constant or near-constant features that provide no predictive value.
    
    Args:
        df: DataFrame to analyze
        target_col: Target column to exclude from analysis
        near_constant_threshold: Threshold for dominant value percentage (default 0.95 = 95%)
    
    Returns:
        list: List of dictionaries containing constant/near-constant feature details.
    """
    issues = []
    
    for col in df.columns:
        # Skip target column
        if col == target_col:
            continue
        
        n_unique = df[col].nunique(dropna=True)
        n_rows = len(df)
        
        # Check for constant feature (only 1 unique value)
        if n_unique <= 1:
            constant_value = df[col].dropna().iloc[0] if not df[col].dropna().empty else "N/A"
            issues.append({
                "type": "constant_feature",
                "column": col,
                "is_constant": True,
                "n_unique": int(n_unique),
                "constant_value": str(constant_value),
                "dominant_percent": 100.0,
                "suggested_fix": "drop_column",
                "fix_description": "Drop column (constant - provides no information)",
                "severity": "high"
            })
        else:
            # Check for near-constant feature
            value_counts = df[col].value_counts(normalize=True)
            most_common_value = value_counts.index[0]
            dominant_percent = value_counts.iloc[0]
            
            if dominant_percent >= near_constant_threshold:
                issues.append({
                    "type": "constant_feature",
                    "column": col,
                    "is_constant": False,
                    "n_unique": int(n_unique),
                    "dominant_value": str(most_common_value),
                    "dominant_percent": round(dominant_percent * 100, 2),
                    "suggested_fix": "drop_column",
                    "fix_description": f"Consider dropping (near-constant, {dominant_percent:.1%} same value)",
                    "severity": "medium" if dominant_percent >= 0.99 else "low"
                })
    
    return issues


def detect_issues(df, target_col=None):
    """
    Flags potential data quality issues.
    
    Args:
        df: DataFrame to analyze
        target_col: Name of the target column for classification (optional)
    
    Returns:
        dict: Dictionary containing all detected issues categorized by type.
    """
    issues = {
        "missing_values": detect_missing_values(df),
        "outliers_iqr": detect_outliers_iqr(df),
        "outliers_zscore": detect_outliers_zscore(df),
        "class_imbalance": detect_class_imbalance(df, target_col) if target_col else None,
        "high_cardinality": detect_high_cardinality(df, target_col),
        "constant_features": detect_constant_features(df, target_col),
    }
    return issues

def clean_data(df, decisions):
    """
    Applies preprocessing based on user decisions.
    """
    pass
