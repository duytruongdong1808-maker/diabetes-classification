from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


def get_models() -> dict:
    return {
        'Logistic Regression': LogisticRegression(max_iter=1000),
        'KNN': KNeighborsClassifier(n_neighbors=5),
        'Decision Tree': DecisionTreeClassifier(random_state=42),
        'SVM': SVC(kernel='rbf', probability=True, random_state=42),
    }


def train_models(models: dict, X_train, y_train) -> dict:
    fitted_models = {}
    for model_name, model in models.items():
        fitted_models[model_name] = model.fit(X_train, y_train)
    return fitted_models
