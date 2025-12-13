import time
import logging
from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)
from .config import config

# Setup logging
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

@dataclass
class ModelEvaluationMetrics:
    """Standardized metrics for model evaluation."""
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    roc_auc: Optional[float] = None
    confusion_matrix: Optional[np.ndarray] = None
    classification_report: Optional[Dict[str, Any]] = None
    training_time: float = 0.0
    tuning_performed: bool = False
    
    # Validation curves
    fpr: Optional[np.ndarray] = None
    tpr: Optional[np.ndarray] = None
    thresholds: Optional[np.ndarray] = None

@dataclass
class TrainedModel:
    """Wrapper for a trained model and its metadata."""
    name: str
    model: BaseEstimator
    params: Dict[str, Any]
    metrics: ModelEvaluationMetrics

class ModelTrainer:
    """Manages model training, hyperparameter tuning, and evaluation."""
    
    def __init__(self, random_seed: int = config.RANDOM_SEED):
        self.random_seed = random_seed
        self.models: Dict[str, BaseEstimator] = self._initialize_models()
        self.param_grids: Dict[str, Dict[str, Any]] = self._initialize_param_grids()

    def _initialize_models(self) -> Dict[str, BaseEstimator]:
        return {
            "Logistic Regression": LogisticRegression(max_iter=1000, random_state=self.random_seed),
            "KNN": KNeighborsClassifier(),
            "Decision Tree": DecisionTreeClassifier(random_state=self.random_seed),
            "Naive Bayes": GaussianNB(),
            "Random Forest": RandomForestClassifier(random_state=self.random_seed),
            "SVM": SVC(probability=True, random_state=self.random_seed),
            "Baseline": DummyClassifier(strategy="most_frequent", random_state=self.random_seed)
        }

    def _initialize_param_grids(self) -> Dict[str, Dict[str, Any]]:
        return {
            "Logistic Regression": {"C": [0.01, 0.1, 1, 10], "solver": ["lbfgs", "liblinear"]},
            "KNN": {"n_neighbors": [3, 5, 7, 9], "weights": ["uniform", "distance"]},
            "Decision Tree": {"max_depth": [3, 5, 7, 10], "min_samples_split": [2, 5, 10]},
            "Random Forest": {"n_estimators": [50, 100], "max_depth": [3, 5, 7, None]},
            "SVM": {"C": [0.1, 1, 10], "kernel": ["linear", "rbf"]},
        }

    def train_and_evaluate(
        self,
        X_train: Union[pd.DataFrame, np.ndarray],
        y_train: Union[pd.Series, np.ndarray],
        X_test: Union[pd.DataFrame, np.ndarray],
        y_test: Union[pd.Series, np.ndarray],
        selected_models: Optional[List[str]] = None,
        use_tuning: bool = True,
        cv_folds: int = config.CV_FOLDS
    ) -> Dict[str, TrainedModel]:
        
        results = {}
        models_to_train = {k: v for k, v in self.models.items() if not selected_models or k in selected_models}
        
        # Adjust CV folds based on data size
        min_class_samples = pd.Series(y_train).value_counts().min()
        actual_cv = min(cv_folds, min_class_samples)
        if actual_cv < 2:
            logger.warning("Not enough samples for Cross Validation. Disabling HPO.")
            use_tuning = False

        for name, model in models_to_train.items():
            logger.info(f"Training {name}...")
            start_time = time.time()
            
            try:
                best_model = model
                best_params = {}
                tuned = False

                if use_tuning and name in self.param_grids and self.param_grids[name]:
                    grid = self.param_grids[name]
                    search = GridSearchCV(
                        model, grid, cv=actual_cv, scoring=config.SCORING_METRIC, n_jobs=1
                    )
                    search.fit(X_train, y_train)
                    best_model = search.best_estimator_
                    best_params = search.best_params_
                    tuned = True
                else:
                    best_model.fit(X_train, y_train)
                
                duration = time.time() - start_time
                metrics = self._evaluate(best_model, X_test, y_test)
                metrics.training_time = duration
                metrics.tuning_performed = tuned
                
                results[name] = TrainedModel(
                    name=name,
                    model=best_model,
                    params=best_params,
                    metrics=metrics
                )
                
            except Exception as e:
                logger.error(f"Failed to train {name}: {e}")
                # We could store a failed model state or just skip
                continue
                
        return results

    def _evaluate(self, model: BaseEstimator, X_test: Any, y_test: Any) -> ModelEvaluationMetrics:
        y_pred = model.predict(X_test)
        
        # Metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
        rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
        f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
        cm = confusion_matrix(y_test, y_pred)
        
        roc_auc = None
        fpr, tpr, thresh = None, None, None
        
        if hasattr(model, "predict_proba"):
            try:
                y_prob = model.predict_proba(X_test)
                if len(np.unique(y_test)) == 2:
                    pos_probs = y_prob[:, 1]
                    roc_auc = roc_auc_score(y_test, pos_probs)
                    fpr, tpr, thresh = roc_curve(y_test, pos_probs)
                else:
                   roc_auc = roc_auc_score(y_test, y_prob, multi_class="ovr", average="weighted") 
            except Exception:
                pass # ROC calculation can be finicky with format

        return ModelEvaluationMetrics(
            accuracy=acc,
            precision=prec,
            recall=rec,
            f1_score=f1,
            roc_auc=roc_auc,
            confusion_matrix=cm,
            classification_report=classification_report(y_test, y_pred, output_dict=True, zero_division=0),
            fpr=fpr, tpr=tpr, thresholds=thresh
        )

def get_results_df(results: Dict[str, TrainedModel]) -> pd.DataFrame:
    """Converts results to DataFrame for display."""
    rows = []
    for name, data in results.items():
        m = data.metrics
        rows.append({
            "Model": name,
            "Accuracy": m.accuracy,
            "Precision": m.precision,
            "Recall": m.recall,
            "F1-Score": m.f1_score,
            "ROC-AUC": m.roc_auc if m.roc_auc else 0.0,
            "Time (s)": m.training_time,
            "Tuned": "Yes" if m.tuning_performed else "No"
        })
    return pd.DataFrame(rows).sort_values("F1-Score", ascending=False)
