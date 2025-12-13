from dataclasses import dataclass, field
from typing import List, Dict, Any

@dataclass
class AppConfig:
    """Application configuration settings."""
    APP_TITLE: str = "AutoML System for Classification"
    RANDOM_SEED: int = 42
    TEST_SIZE: float = 0.2
    
    # Preprocessing Thresholds
    IMBALANCE_THRESHOLD: float = 0.2
    CARDINALITY_THRESHOLD: int = 20
    CARDINALITY_RATIO_THRESHOLD: float = 0.5
    NEAR_CONSTANT_THRESHOLD: float = 0.95
    OUTLIER_Z_SCORE_THRESHOLD: float = 3.0

    # Model Hyperparameters
    CV_FOLDS: int = 5
    N_ITER_SEARCH: int = 10
    SCORING_METRIC: str = "f1_weighted"
    
config = AppConfig()
