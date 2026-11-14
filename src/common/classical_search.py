"""
src/common/classical_search.py

The nested-CV grid search for the classical models (SVM, RF), shared by the experiment drivers that rerun them.
"""
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC


def build_search(model_name, inner_cv, Xtr, ytr, gtr, seed, n_jobs=1, rf_n_jobs=1):
    # GridSearchCV's own n_jobs deadlocks under repeated calls in a detached process
    # on Windows -- keep at 1. RandomForestClassifier's own n_jobs (tree-building
    # within one fit) is a different joblib path and is safe to raise; use rf_n_jobs.
    if model_name == "SVM":
        pipe = Pipeline([("clf", SVC(kernel="rbf", class_weight="balanced", cache_size=500))])
        grid = {"clf__C": [1, 5, 10], "clf__gamma": ["scale"]}
    elif model_name == "RF":
        pipe = Pipeline([("clf", RandomForestClassifier(
            class_weight="balanced", random_state=seed, n_jobs=rf_n_jobs))])
        grid = {"clf__n_estimators": [200, 400, 500], "clf__max_depth": [None, 10]}
    else:
        raise ValueError(model_name)
    return GridSearchCV(pipe, grid, scoring="f1_macro",
                        cv=list(inner_cv.split(Xtr, ytr, groups=gtr)),
                        n_jobs=n_jobs, refit=True)
