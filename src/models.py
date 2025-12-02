import time
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)


def get_models():
    """
    Returns a dictionary of models to train.
    """
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "KNN": KNeighborsClassifier(),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Naive Bayes": GaussianNB(),
        "Random Forest": RandomForestClassifier(random_state=42),
        "SVM": SVC(probability=True, random_state=42),
        "Baseline": DummyClassifier(strategy="most_frequent", random_state=42)
    }
    return models


def get_hyperparameter_grids():
    """
    Returns hyperparameter grids for each model for tuning.
    """
    param_grids = {
        "Logistic Regression": {
            "C": [0.01, 0.1, 1, 10],
            "penalty": ["l2"],
            "solver": ["lbfgs", "liblinear"]
        },
        "KNN": {
            "n_neighbors": [3, 5, 7, 9, 11],
            "weights": ["uniform", "distance"],
            "metric": ["euclidean", "manhattan"]
        },
        "Decision Tree": {
            "max_depth": [3, 5, 7, 10, None],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 2, 4],
            "criterion": ["gini", "entropy"]
        },
        "Naive Bayes": {
            "var_smoothing": [1e-9, 1e-8, 1e-7, 1e-6]
        },
        "Random Forest": {
            "n_estimators": [50, 100, 200],
            "max_depth": [3, 5, 7, 10, None],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 2, 4]
        },
        "SVM": {
            "C": [0.1, 1, 10],
            "kernel": ["linear", "rbf"],
            "gamma": ["scale", "auto"]
        },
        "Baseline": {}  # No hyperparameters to tune
    }
    return param_grids


def train_model(model, X_train, y_train):
    """
    Trains a single model.
    """
    model.fit(X_train, y_train)
    return model


def train_with_hyperparameter_tuning(model_name, model, X_train, y_train, 
                                      param_grid=None, search_type="grid", 
                                      cv=5, n_iter=10, scoring="f1_weighted"):
    """
    Trains a model with hyperparameter tuning using GridSearchCV or RandomizedSearchCV.
    
    Args:
        model_name: Name of the model
        model: Sklearn model instance
        X_train: Training features
        y_train: Training labels
        param_grid: Dictionary of hyperparameters to search
        search_type: "grid" for GridSearchCV, "random" for RandomizedSearchCV
        cv: Number of cross-validation folds
        n_iter: Number of iterations for RandomizedSearchCV
        scoring: Scoring metric for optimization
    
    Returns:
        dict: Results including best model, best params, cv scores, and training time
    """
    from sklearn.model_selection import StratifiedKFold
    
    start_time = time.time()
    
    # If no param_grid or empty, just train the model directly
    if param_grid is None or len(param_grid) == 0:
        model.fit(X_train, y_train)
        training_time = time.time() - start_time
        return {
            "model_name": model_name,
            "best_model": model,
            "best_params": {},
            "cv_score": None,
            "training_time": training_time,
            "tuning_performed": False
        }
    
    # Check class distribution and adjust CV folds if needed
    unique_classes, class_counts = np.unique(y_train, return_counts=True)
    min_class_count = class_counts.min()
    
    # Ensure cv doesn't exceed minimum class count
    actual_cv = min(cv, min_class_count)
    if actual_cv < 2:
        # Not enough samples for cross-validation, train directly
        model.fit(X_train, y_train)
        training_time = time.time() - start_time
        return {
            "model_name": model_name,
            "best_model": model,
            "best_params": {},
            "cv_score": None,
            "training_time": training_time,
            "tuning_performed": False,
            "warning": f"Not enough samples for CV (min class has {min_class_count} samples)"
        }
    
    # Use StratifiedKFold to ensure each fold has samples from all classes
    cv_strategy = StratifiedKFold(n_splits=actual_cv, shuffle=True, random_state=42)
    
    try:
        # Perform hyperparameter search with n_jobs=1 to avoid parallel issues
        if search_type == "grid":
            search = GridSearchCV(
                model, param_grid, cv=cv_strategy, scoring=scoring, 
                n_jobs=1, return_train_score=True, error_score=0
            )
        else:
            search = RandomizedSearchCV(
                model, param_grid, n_iter=min(n_iter, 10), cv=cv_strategy, 
                scoring=scoring, n_jobs=1, random_state=42,
                return_train_score=True, error_score=0
            )
        
        search.fit(X_train, y_train)
        training_time = time.time() - start_time
        
        return {
            "model_name": model_name,
            "best_model": search.best_estimator_,
            "best_params": search.best_params_,
            "cv_score": search.best_score_,
            "cv_results": search.cv_results_,
            "training_time": training_time,
            "tuning_performed": True,
            "actual_cv_folds": actual_cv
        }
    except Exception as e:
        # If hyperparameter tuning fails, fall back to training without tuning
        model.fit(X_train, y_train)
        training_time = time.time() - start_time
        return {
            "model_name": model_name,
            "best_model": model,
            "best_params": {},
            "cv_score": None,
            "training_time": training_time,
            "tuning_performed": False,
            "warning": f"HPO failed, trained with defaults: {str(e)[:100]}"
        }


def evaluate_model(model, X_test, y_test, model_name="Model"):
    """
    Evaluates a trained model and returns comprehensive metrics.
    
    Args:
        model: Trained sklearn model
        X_test: Test features
        y_test: Test labels
        model_name: Name of the model
    
    Returns:
        dict: Dictionary containing all evaluation metrics
    """
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Get probabilities if available (for ROC-AUC)
    y_prob = None
    roc_auc = None
    fpr, tpr, thresholds = None, None, None
    
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)
        # Handle binary and multiclass
        n_classes = len(np.unique(y_test))
        if n_classes == 2:
            try:
                # Encode string labels to numeric for ROC-AUC calculation
                from sklearn.preprocessing import LabelEncoder
                le = LabelEncoder()
                y_test_encoded = le.fit_transform(y_test)
                roc_auc = roc_auc_score(y_test_encoded, y_prob[:, 1])
                fpr, tpr, thresholds = roc_curve(y_test_encoded, y_prob[:, 1])
            except Exception as e:
                # If encoding fails, try direct calculation (for numeric labels)
                try:
                    roc_auc = roc_auc_score(y_test, y_prob[:, 1])
                    fpr, tpr, thresholds = roc_curve(y_test, y_prob[:, 1])
                except:
                    roc_auc = None
        else:
            try:
                # Encode string labels for multiclass
                from sklearn.preprocessing import LabelEncoder
                le = LabelEncoder()
                y_test_encoded = le.fit_transform(y_test)
                roc_auc = roc_auc_score(y_test_encoded, y_prob, multi_class="ovr", average="weighted")
            except:
                roc_auc = None
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    
    # Handle multiclass - use weighted average
    precision = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    recall = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    
    # Classification report as dict
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    
    return {
        "model_name": model_name,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "roc_auc": roc_auc,
        "confusion_matrix": cm,
        "classification_report": report,
        "y_pred": y_pred,
        "y_prob": y_prob,
        "fpr": fpr,
        "tpr": tpr,
        "thresholds": thresholds
    }


def train_all_models(X_train, y_train, X_test, y_test, 
                     use_hyperparameter_tuning=True, 
                     search_type="grid", cv=5, 
                     selected_models=None,
                     use_class_weights=False):
    """
    Trains all models and returns comprehensive results.
    
    Args:
        X_train, y_train: Training data
        X_test, y_test: Test data
        use_hyperparameter_tuning: Whether to perform HPO
        search_type: "grid" or "random"
        cv: Cross-validation folds
        selected_models: List of model names to train (None = all)
        use_class_weights: Whether to use class weights for imbalanced data
    
    Returns:
        dict: Results for all models including metrics and trained models
    """
    # Check if we have at least 2 classes in training data
    unique_train_classes = np.unique(y_train)
    if len(unique_train_classes) < 2:
        raise ValueError(f"Training data contains only {len(unique_train_classes)} class(es). "
                        f"Need at least 2 classes for classification. "
                        f"Classes found: {unique_train_classes.tolist()}")
    
    # Check class distribution
    unique_classes, class_counts = np.unique(y_train, return_counts=True)
    min_class_count = class_counts.min()
    
    # Adjust CV folds based on minimum class count
    actual_cv = min(cv, min_class_count)
    if actual_cv < 2:
        actual_cv = 2  # Minimum 2 folds
        use_hyperparameter_tuning = False  # Disable HPO if not enough samples
    
    models = get_models()
    param_grids = get_hyperparameter_grids()
    
    # Filter models if selection provided
    if selected_models:
        models = {k: v for k, v in models.items() if k in selected_models}
    
    # Apply class weights if requested
    if use_class_weights:
        for name, model in models.items():
            if hasattr(model, 'class_weight'):
                model.set_params(class_weight='balanced')
    
    results = {}
    
    for model_name, model in models.items():
        try:
            # Train model (with or without HPO)
            if use_hyperparameter_tuning and model_name != "Baseline":
                train_result = train_with_hyperparameter_tuning(
                    model_name=model_name,
                    model=model,
                    X_train=X_train,
                    y_train=y_train,
                    param_grid=param_grids.get(model_name, {}),
                    search_type=search_type,
                    cv=actual_cv
                )
            else:
                start_time = time.time()
                model.fit(X_train, y_train)
                training_time = time.time() - start_time
                train_result = {
                    "model_name": model_name,
                    "best_model": model,
                    "best_params": {},
                    "cv_score": None,
                    "training_time": training_time,
                    "tuning_performed": False
                }
            
            # Evaluate model
            eval_result = evaluate_model(
                train_result["best_model"], 
                X_test, y_test, 
                model_name
            )
            
            # Combine results
            results[model_name] = {
                **train_result,
                **eval_result
            }
        except Exception as e:
            # If a model fails, record the error but continue with other models
            results[model_name] = {
                "model_name": model_name,
                "error": str(e),
                "best_model": None,
                "accuracy": 0,
                "precision": 0,
                "recall": 0,
                "f1_score": 0,
                "roc_auc": None,
                "training_time": 0,
                "tuning_performed": False
            }
    
    return results


def get_best_model(results, metric="f1_score"):
    """
    Returns the best model based on a specified metric.
    
    Args:
        results: Dictionary of model results from train_all_models
        metric: Metric to use for comparison (accuracy, precision, recall, f1_score, roc_auc)
    
    Returns:
        tuple: (model_name, model_results)
    """
    best_name = None
    best_score = -1
    
    for name, result in results.items():
        score = result.get(metric)
        if score is not None and score > best_score:
            best_score = score
            best_name = name
    
    return best_name, results.get(best_name)


def get_results_dataframe(results):
    """
    Converts model results to a pandas DataFrame for easy comparison.
    
    Args:
        results: Dictionary of model results from train_all_models
    
    Returns:
        pd.DataFrame: Comparison table of all models
    """
    rows = []
    for name, result in results.items():
        rows.append({
            "Model": name,
            "Accuracy": round(result["accuracy"], 4),
            "Precision": round(result["precision"], 4),
            "Recall": round(result["recall"], 4),
            "F1-Score": round(result["f1_score"], 4),
            "ROC-AUC": round(result["roc_auc"], 4) if result["roc_auc"] else "N/A",
            "Training Time (s)": round(result["training_time"], 2),
            "Tuned": "Yes" if result.get("tuning_performed") else "No"
        })
    
    df = pd.DataFrame(rows)
    # Sort by F1-Score descending
    df = df.sort_values("F1-Score", ascending=False).reset_index(drop=True)
    return df
