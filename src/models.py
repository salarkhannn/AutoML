from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.dummy import DummyClassifier

def get_models():
    """
    Returns a dictionary of models to train.
    """
    models = {
        "Logistic Regression": LogisticRegression(),
        "KNN": KNeighborsClassifier(),
        "Decision Tree": DecisionTreeClassifier(),
        "Naive Bayes": GaussianNB(),
        "Random Forest": RandomForestClassifier(),
        "SVM": SVC(probability=True),
        "Baseline": DummyClassifier(strategy="most_frequent")
    }
    return models

def train_model(model, X_train, y_train):
    """
    Trains a single model.
    """
    model.fit(X_train, y_train)
    return model
