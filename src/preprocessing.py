from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple, Union
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler, OneHotEncoder, OrdinalEncoder
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from .config import config

@dataclass
class DataIssue:
    """Represents a data quality issue found in a dataset."""
    type: str
    column: str
    severity: str
    description: str
    suggested_fix: str
    details: Dict[str, Any] = field(default_factory=dict)

class DataQualityInspector:
    """Detects data quality issues in a DataFrame."""

    def __init__(self, df: pd.DataFrame, target_col: Optional[str] = None):
        self.df = df
        self.target_col = target_col
        self.issues: List[DataIssue] = []

    def run_all_checks(self) -> Dict[str, List[Dict[str, Any]]]:
        """Runs all configured checks and returns a summary dictionary."""
        self.issues = []
        self._check_missing_values()
        self._check_outliers()
        if self.target_col:
            self._check_class_imbalance()
        self._check_high_cardinality()
        self._check_constant_features()
        
        # Convert to dictionary format for frontend compatibility/serialization
        results = {
            "missing_values": [i.__dict__ for i in self.issues if i.type == "missing_values"],
            "outliers": [i.__dict__ for i in self.issues if i.type == "outliers"],
            "class_imbalance": next((i.__dict__ for i in self.issues if i.type == "class_imbalance"), None),
            "high_cardinality": [i.__dict__ for i in self.issues if i.type == "high_cardinality"],
            "constant_features": [i.__dict__ for i in self.issues if i.type == "constant_feature"],
        }
        return results

    def _check_missing_values(self):
        for col in self.df.columns:
            missing_count = self.df[col].isnull().sum()
            if missing_count > 0:
                missing_percent = (missing_count / len(self.df)) * 100
                severity = "high" if missing_percent > 20 else "medium" if missing_percent > 5 else "low"
                
                if missing_percent > 50:
                    suggested_fix = "drop_column"
                    fix_desc = f"Drop column (>{missing_percent:.1f}% missing)"
                elif np.issubdtype(self.df[col].dtype, np.number):
                    suggested_fix = "impute_median"
                    fix_desc = "Impute with median"
                else:
                    suggested_fix = "impute_mode"
                    fix_desc = "Impute with mode"

                self.issues.append(DataIssue(
                    type="missing_values",
                    column=col,
                    severity=severity,
                    description=f"{missing_count} missing values ({missing_percent:.1f}%)",
                    suggested_fix=suggested_fix,
                    details={
                        "missing_count": int(missing_count),
                        "missing_percent": round(missing_percent, 2),
                        "fix_description": fix_desc
                    }
                ))

    def _check_outliers(self):
        numerical_cols = self.df.select_dtypes(include=[np.number]).columns
        for col in numerical_cols:
            if self.df[col].dropna().empty:
                continue
                
            # IQR Method
            Q1 = self.df[col].quantile(0.25)
            Q3 = self.df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - 1.5 * IQR
            upper = Q3 + 1.5 * IQR
            
            outliers = self.df[(self.df[col] < lower) | (self.df[col] > upper)]
            count = len(outliers)
            
            if count > 0:
                percent = (count / len(self.df)) * 100
                severity = "high" if percent > 15 else "medium" if percent > 5 else "low"
                suggested_fix = "cap" if percent > 10 else "remove"
                
                self.issues.append(DataIssue(
                    type="outliers",
                    column=col,
                    severity=severity,
                    description=f"{count} outliers detected (IQR method)",
                    suggested_fix=suggested_fix,
                    details={
                        "method": "IQR",
                        "outlier_count": count,
                        "outlier_percent": round(percent, 2),
                        "lower_bound": round(float(lower), 4),
                        "upper_bound": round(float(upper), 4),
                        "fix_description": f"Cap at bounds or remove rows"
                    }
                ))

    def _check_class_imbalance(self):
        if self.target_col not in self.df.columns:
            return
            
        counts = self.df[self.target_col].value_counts()
        if len(counts) < 2:
            return

        imbalance_ratio = counts.min() / counts.max()
        if imbalance_ratio < config.IMBALANCE_THRESHOLD:
            severity = "high" if imbalance_ratio < 0.05 else "medium" if imbalance_ratio < 0.1 else "low"
            suggested_fix = "smote" if severity == "high" else "class_weight"
            
            self.issues.append(DataIssue(
                type="class_imbalance",
                column=self.target_col,
                severity=severity,
                description=f"Class imbalance detected (ratio: {imbalance_ratio:.2f})",
                suggested_fix=suggested_fix,
                details={
                    "imbalance_ratio": round(imbalance_ratio, 4),
                    "minority_class": str(counts.idxmin()),
                    "majority_class": str(counts.idxmax()),
                    "classes": {str(k): int(v) for k, v in counts.items()},
                    "fix_description": "Use class weights or resampling"
                }
            ))

    def _check_high_cardinality(self):
        cat_cols = self.df.select_dtypes(include=['object', 'category']).columns
        for col in cat_cols:
            if col == self.target_col:
                continue
                
            n_unique = self.df[col].nunique()
            ratio = n_unique / len(self.df)
            
            if n_unique > config.CARDINALITY_THRESHOLD or ratio > config.CARDINALITY_RATIO_THRESHOLD:
                if ratio > 0.9:
                    severity = "high"
                    suggested_fix = "drop_column"
                    desc = "Likely unique identifier"
                else:
                    severity = "medium" if n_unique > 50 else "low"
                    suggested_fix = "ordinal_encode"
                    desc = "High number of unique categories"

                self.issues.append(DataIssue(
                    type="high_cardinality",
                    column=col,
                    severity=severity,
                    description=f"{n_unique} unique values ({ratio:.1%})",
                    suggested_fix=suggested_fix,
                    details={
                        "n_unique": int(n_unique),
                        "ratio": round(ratio, 4),
                        "fix_description": desc
                    }
                ))

    def _check_constant_features(self):
        for col in self.df.columns:
            if col == self.target_col:
                continue
                
            if self.df[col].nunique(dropna=True) <= 1:
                self.issues.append(DataIssue(
                    type="constant_feature",
                    column=col,
                    severity="high",
                    description="Column has only one unique value",
                    suggested_fix="drop_column",
                    details={"is_constant": True, "fix_description": "Drop column"}
                ))
            else:
                counts = self.df[col].value_counts(normalize=True)
                if counts.iloc[0] >= config.NEAR_CONSTANT_THRESHOLD:
                    self.issues.append(DataIssue(
                        type="constant_feature",
                        column=col,
                        severity="medium",
                        description=f"Near constant: {counts.iloc[0]:.1%} are '{counts.index[0]}'",
                        suggested_fix="drop_column",
                        details={"is_constant": False, "dominant_percent": round(counts.iloc[0]*100, 2)}
                    ))

class DataPreprocessor:
    """Handles data transformation and cleaning."""

    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.log: List[str] = []

    def apply_cleaning(self, decisions: Dict[str, Dict[str, Any]]) -> pd.DataFrame:
        """Applies data cleaning steps based on decisions."""
        df_clean = self.df.copy()
        
        # Order matters: Drop -> Rows -> Impute -> Outliers
        
        # 1. Drops
        cols_to_drop = []
        for issue_type in ['constant_features', 'high_cardinality', 'missing_values']:
            if issue_type in decisions:
                for col, action in decisions[issue_type].items():
                    if action == "Drop column":
                        cols_to_drop.append(col)
        
        if cols_to_drop:
            df_clean = df_clean.drop(columns=cols_to_drop, errors='ignore')
            self.log.append(f"Dropped columns: {', '.join(cols_to_drop)}")

        # 2. Row drops (Missing)
        if 'missing_values' in decisions:
            for col, action in decisions['missing_values'].items():
                if col in df_clean.columns and action == "Drop rows with missing":
                    before = len(df_clean)
                    df_clean = df_clean.dropna(subset=[col])
                    self.log.append(f"Dropped {before - len(df_clean)} rows (missing in {col})")

        # 3. Imputation
        if 'missing_values' in decisions:
            for col, action in decisions['missing_values'].items():
                if col in df_clean.columns:
                    if action == "Impute with mean":
                        val = df_clean[col].mean()
                        df_clean[col] = df_clean[col].fillna(val)
                        self.log.append(f"Imputed {col} with mean {val:.2f}")
                    elif action == "Impute with median":
                        val = df_clean[col].median()
                        df_clean[col] = df_clean[col].fillna(val)
                        self.log.append(f"Imputed {col} with median {val:.2f}")
                    elif action == "Impute with mode":
                        val = df_clean[col].mode()[0]
                        df_clean[col] = df_clean[col].fillna(val)
                        self.log.append(f"Imputed {col} with mode {val}")

        # 4. Outliers
        if 'outliers' in decisions:
            for col, info in decisions['outliers'].items():
                if col in df_clean.columns:
                    action = info.get('action', 'No action')
                    if action == "Remove outlier rows":
                        # Simplification: Re-calculate bounds to be safe or use passed bounds
                        # Using passed bounds for consistency with UI
                        lower = info.get('lower_bound')
                        upper = info.get('upper_bound')
                        if lower is not None and upper is not None:
                            before = len(df_clean)
                            df_clean = df_clean[(df_clean[col] >= lower) & (df_clean[col] <= upper)]
                            self.log.append(f"Removed {before - len(df_clean)} outliers from {col}")
                    elif action == "Cap at bounds":
                        lower = info.get('lower_bound')
                        upper = info.get('upper_bound')
                        if lower is not None and upper is not None:
                            df_clean[col] = df_clean[col].clip(lower, upper)
                            self.log.append(f"Capped outliers in {col}")

        return df_clean

    def apply_scaling(self, df: pd.DataFrame, method: str = 'standard') -> Tuple[pd.DataFrame, Any]:
        df_scaled = df.copy()
        numeric_cols = df_scaled.select_dtypes(include=[np.number]).columns
        
        if len(numeric_cols) == 0:
            return df_scaled, None

        scaler = StandardScaler() if method == 'standard' else MinMaxScaler()
        df_scaled[numeric_cols] = scaler.fit_transform(df_scaled[numeric_cols])
        return df_scaled, scaler

    def apply_encoding(self, df: pd.DataFrame, target_col: Optional[str] = None) -> Tuple[pd.DataFrame, Any]:
        df_encoded = df.copy()
        cat_cols = df_encoded.select_dtypes(include=['object', 'category']).columns
        cols_to_encode = [c for c in cat_cols if c != target_col]
        
        if not cols_to_encode:
            return df_encoded, None

        # Using pandas get_dummies for simplicity in this context
        df_encoded = pd.get_dummies(df_encoded, columns=cols_to_encode, drop_first=False)
        return df_encoded, None


def split_data(df: pd.DataFrame, target_col: str, test_size: float = 0.2, random_state: int = 42):
    """Splits data into train and test sets."""
    if target_col not in df.columns:
        raise ValueError(f"Target {target_col} not found")

    X = df.drop(columns=[target_col])
    y = df[target_col]

    # Handle categorical target
    if y.dtype == 'object' or str(y.dtype) == 'category':
        le = LabelEncoder()
        y = pd.Series(le.fit_transform(y))

    stratify = y if y.nunique() > 1 and y.value_counts().min() > 1 else None
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=stratify)

# Backward compatibility functions (wrappers) if needed temporarily
# or we just update app.py immediately.
# We will update app.py, so no wrappers needed.
