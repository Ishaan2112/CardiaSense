"""Trains and evaluates the model.   Run:  python -m cardiasense.model"""
import json
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, log_loss, roc_auc_score
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from cardiasense.data import BINARY, CATEGORICAL, FEATURES, NUMERIC, load

def pipeline(classifier):
    """Cleaning steps travel with the model, so they are learned from training rows only."""
    prepare = ColumnTransformer([
        ("numbers", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
        ("yes_no", "passthrough", BINARY),
        ("groups", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                 OneHotEncoder(handle_unknown="ignore")), CATEGORICAL),
    ])
    return Pipeline([("prepare", prepare), ("model", classifier)])

def candidates():
    folds = StratifiedKFold(5, shuffle=True, random_state=42)
    def tuned(model, grid, scoring="roc_auc"):
        return GridSearchCV(pipeline(model), grid, cv=folds, scoring=scoring)
    return {
        "Logistic regression": tuned(LogisticRegression(max_iter=5000), {"model__C": np.logspace(-2.5, 1.5, 17)},
                                     scoring="neg_log_loss"),   # rewards accurate percentages
        "K nearest neighbours": tuned(KNeighborsClassifier(), {"model__n_neighbors": range(3, 31, 2)}),
        "Random forest": tuned(RandomForestClassifier(n_estimators=200, random_state=42),
                               {"model__max_depth": [3, 5, None], "model__min_samples_leaf": [1, 5, 15]}),
    }

def evaluate():
    df = load()
    x, y = df[FEATURES], df["target"]
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, stratify=y, random_state=42)
    repeated = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=7)
    report = {}
    for name, search in candidates().items():
        # Tuning happens inside each fold, so no score is inflated by the tuning.
        auc = cross_val_score(search, x, y, cv=repeated, scoring="roc_auc", n_jobs=-1)
        search.fit(x_train, y_train)
        tn, fp, fn, tp = confusion_matrix(y_test, search.predict(x_test)).ravel()
        report[name] = {
            "cv_auc": round(float(auc.mean()), 3), "cv_auc_spread": round(float(auc.std()), 3),
            "test_accuracy": round(float((tp + tn) / len(y_test)), 3),
            "test_auc": round(float(roc_auc_score(y_test, search.predict_proba(x_test)[:, 1])), 3),
            "test_log_loss": round(float(log_loss(y_test, search.predict_proba(x_test)[:, 1])), 3),
            "sick_found": f"{tp} of {tp + fn}", "healthy_flagged": f"{fp} of {fp + tn}",
        }
    return report

def train_for_app():
    """The website uses logistic regression fitted on every row: simple and explainable."""
    df = load()
    search = candidates()["Logistic regression"].fit(df[FEATURES], df["target"])
    model = search.best_estimator_
    background = model["prepare"].transform(df[FEATURES])
    background = background.toarray() if hasattr(background, "toarray") else background
    return model, background.mean(axis=0)

def explain(model, average, row):
    """How far each answer pushes this estimate up or down, compared with the average patient."""
    values = model["prepare"].transform(row[FEATURES])
    values = values.toarray() if hasattr(values, "toarray") else values
    push = model["model"].coef_[0] * (values[0] - average)
    totals = dict.fromkeys(FEATURES, 0.0)
    for column, amount in zip(model["prepare"].get_feature_names_out(), push):
        name = column.split("__")[1]
        feature = next(f for f in FEATURES if name == f or name.startswith(f + "_"))
        totals[feature] += float(amount)
    return totals

if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
