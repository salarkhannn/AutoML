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
    
    Args:
        df: DataFrame to preprocess
        decisions: Dictionary containing user decisions for each issue type
            - missing_values: {column: action}
            - outliers: {column: {action, method, bounds}}
            - high_cardinality: {column: action}
            - constant_features: {column: action}
    
    Returns:
        DataFrame: Preprocessed DataFrame
        dict: Log of actions taken
    """
    df_clean = df.copy()
    action_log = []
    
    # 1. Handle constant features first (drop columns)
    if 'constant_features' in decisions:
        for col, action in decisions['constant_features'].items():
            if action == "Drop column" and col in df_clean.columns:
                df_clean = df_clean.drop(columns=[col])
                action_log.append(f"Dropped constant feature: {col}")
    
    # 2. Handle high cardinality (drop columns marked for dropping)
    if 'high_cardinality' in decisions:
        for col, action in decisions['high_cardinality'].items():
            if action == "Drop column" and col in df_clean.columns:
                df_clean = df_clean.drop(columns=[col])
                action_log.append(f"Dropped high cardinality column: {col}")
    
    # 3. Handle missing values
    if 'missing_values' in decisions:
        for col, action in decisions['missing_values'].items():
            if col not in df_clean.columns:
                continue
                
            if action == "Drop column":
                df_clean = df_clean.drop(columns=[col])
                action_log.append(f"Dropped column with missing values: {col}")
            elif action == "Drop rows with missing":
                rows_before = len(df_clean)
                df_clean = df_clean.dropna(subset=[col])
                rows_dropped = rows_before - len(df_clean)
                action_log.append(f"Dropped {rows_dropped} rows with missing values in: {col}")
            elif action == "Impute with mean":
                mean_val = df_clean[col].mean()
                df_clean[col] = df_clean[col].fillna(mean_val)
                action_log.append(f"Imputed missing values with mean ({mean_val:.2f}) in: {col}")
            elif action == "Impute with median":
                median_val = df_clean[col].median()
                df_clean[col] = df_clean[col].fillna(median_val)
                action_log.append(f"Imputed missing values with median ({median_val:.2f}) in: {col}")
            elif action == "Impute with mode":
                mode_val = df_clean[col].mode().iloc[0] if not df_clean[col].mode().empty else None
                if mode_val is not None:
                    df_clean[col] = df_clean[col].fillna(mode_val)
                    action_log.append(f"Imputed missing values with mode ({mode_val}) in: {col}")
    
    # 4. Handle outliers
    if 'outliers' in decisions:
        for col, info in decisions['outliers'].items():
            if col not in df_clean.columns:
                continue
                
            action = info.get('action', 'No action')
            method = info.get('method', 'IQR')
            
            if action == "Remove outlier rows":
                rows_before = len(df_clean)
                if method == 'IQR':
                    lower = info.get('lower_bound')
                    upper = info.get('upper_bound')
                    if lower is not None and upper is not None:
                        df_clean = df_clean[(df_clean[col] >= lower) & (df_clean[col] <= upper)]
                else:  # Z-score
                    mean = info.get('mean')
                    std = info.get('std')
                    threshold = info.get('z_threshold', 3)
                    if mean is not None and std is not None:
                        z_scores = np.abs((df_clean[col] - mean) / std)
                        df_clean = df_clean[z_scores <= threshold]
                rows_removed = rows_before - len(df_clean)
                action_log.append(f"Removed {rows_removed} outlier rows from: {col}")
                
            elif action == "Cap at bounds":
                if method == 'IQR':
                    lower = info.get('lower_bound')
                    upper = info.get('upper_bound')
                    if lower is not None and upper is not None:
                        df_clean[col] = df_clean[col].clip(lower=lower, upper=upper)
                        action_log.append(f"Capped outliers in {col} at [{lower:.2f}, {upper:.2f}]")
                else:  # Z-score
                    mean = info.get('mean')
                    std = info.get('std')
                    threshold = info.get('z_threshold', 3)
                    if mean is not None and std is not None:
                        lower = mean - threshold * std
                        upper = mean + threshold * std
                        df_clean[col] = df_clean[col].clip(lower=lower, upper=upper)
                        action_log.append(f"Capped outliers in {col} at ±{threshold} std")
    
    return df_clean, action_log


def apply_scaling(df, numerical_cols, method='standard'):
    """
    Applies scaling to numerical columns.
    
    Args:
        df: DataFrame to scale
        numerical_cols: List of numerical column names to scale
        method: 'standard' for StandardScaler, 'minmax' for MinMaxScaler
    
    Returns:
        DataFrame: Scaled DataFrame
        scaler: Fitted scaler object
    """
    df_scaled = df.copy()
    
    if not numerical_cols:
        return df_scaled, None
    
    # Filter to only existing columns
    cols_to_scale = [col for col in numerical_cols if col in df_scaled.columns]
    
    if not cols_to_scale:
        return df_scaled, None
    
    if method == 'standard':
        scaler = StandardScaler()
    else:  # minmax
        scaler = MinMaxScaler()
    
    df_scaled[cols_to_scale] = scaler.fit_transform(df_scaled[cols_to_scale])
    
    return df_scaled, scaler


def apply_encoding(df, categorical_cols, method='onehot', target_col=None):
    """
    Applies encoding to categorical columns.
    
    Args:
        df: DataFrame to encode
        categorical_cols: List of categorical column names to encode
        method: 'onehot' for OneHotEncoder, 'ordinal' for OrdinalEncoder
        target_col: Target column to exclude from encoding
    
    Returns:
        DataFrame: Encoded DataFrame
        encoder: Fitted encoder object (or dict of encoders for ordinal)
    """
    df_encoded = df.copy()
    
    if not categorical_cols:
        return df_encoded, None
    
    # Filter to only existing columns and exclude target
    cols_to_encode = [col for col in categorical_cols if col in df_encoded.columns and col != target_col]
    
    if not cols_to_encode:
        return df_encoded, None
    
    if method == 'onehot':
        # Use pandas get_dummies for simplicity
        df_encoded = pd.get_dummies(df_encoded, columns=cols_to_encode, drop_first=False)
        return df_encoded, None
    else:  # ordinal
        encoder = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
        df_encoded[cols_to_encode] = encoder.fit_transform(df_encoded[cols_to_encode].astype(str))
        return df_encoded, encoder


def train_test_split_data(df, target_col, test_size=0.2, random_state=42):
    """
    Splits data into training and testing sets.
    
    Args:
        df: DataFrame to split
        target_col: Name of target column
        test_size: Proportion of data for testing (default 0.2)
        random_state: Random seed for reproducibility
    
    Returns:
        X_train, X_test, y_train, y_test: Split data
    """
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import LabelEncoder
    
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in DataFrame")
    
    X = df.drop(columns=[target_col])
    y = df[target_col].copy()
    
    # Encode target if it's categorical/string
    label_encoder = None
    if y.dtype == 'object' or str(y.dtype) == 'category':
        label_encoder = LabelEncoder()
        y = pd.Series(label_encoder.fit_transform(y), index=y.index)
    
    # Check if we have at least 2 classes
    n_classes = y.nunique()
    if n_classes < 2:
        raise ValueError(f"Target column '{target_col}' has only {n_classes} class(es). "
                        f"Need at least 2 classes for classification.")
    
    # Check minimum samples per class for stratification
    class_counts = y.value_counts()
    min_class_samples = class_counts.min()
    
    # Use stratify only if minimum class has at least 2 samples
    if min_class_samples >= 2:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
    else:
        # Can't stratify with only 1 sample in a class
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
    
    return X_train, X_test, y_train, y_test


def get_preprocessing_summary(df_original, df_processed, action_log):
    """
    Generates a summary of preprocessing changes.
    
    Args:
        df_original: Original DataFrame
        df_processed: Processed DataFrame
        action_log: List of actions taken
    
    Returns:
        dict: Summary statistics
    """
    return {
        "original_shape": df_original.shape,
        "processed_shape": df_processed.shape,
        "rows_removed": df_original.shape[0] - df_processed.shape[0],
        "columns_removed": df_original.shape[1] - df_processed.shape[1],
        "actions_taken": len(action_log),
        "action_log": action_log
    }
