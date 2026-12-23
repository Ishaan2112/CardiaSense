"""Compares ways of improving the model.  Run:  python -m cardiasense.experiments  (about 8 minutes on 2 cores)"""
import time
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import GridSearchCV, StratifiedKFold, RepeatedStratifiedKFold, cross_validate
from cardiasense.data import FEATURES, load
from cardiasense.model import pipeline

df = load(); x, y = df[FEATURES], df["target"]
inner = StratifiedKFold(5, shuffle=True, random_state=42)
outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=7)
g = lambda m, grid: GridSearchCV(pipeline(m), grid, cv=inner, scoring="neg_log_loss")
lr = lambda: LogisticRegression(max_iter=5000)
C = np.logspace(-2.5, 1.5, 17)
models = {
 "current (LR L2, picked by AUC)": GridSearchCV(pipeline(lr()), {"model__C": np.logspace(-2,2,15)}, cv=inner, scoring="roc_auc"),
 "LR L2, picked by log loss": g(lr(), {"model__C": C}),
 "LR L1": g(LogisticRegression(solver="liblinear", l1_ratio=1), {"model__C": C}),
 "LR elastic net": g(LogisticRegression(solver="saga", max_iter=20000), {"model__C": C[::2], "model__l1_ratio":[.2,.5,.8]}),
 "SVM": g(SVC(probability=True, random_state=0), {"model__C":[.1,.3,1,3,10], "model__gamma":[.01,.03,.1]}),
 "Naive Bayes": g(GaussianNB(), {"model__var_smoothing":np.logspace(-9,0,10)}),
 "Extra trees": g(ExtraTreesClassifier(200, random_state=0), {"model__min_samples_leaf":[1,5,10]}),
 "Boosted trees": g(HistGradientBoostingClassifier(random_state=0, max_iter=100), {"model__learning_rate":[.02,.05], "model__max_depth":[1,2], "model__min_samples_leaf":[10,25]}),
 "Blend LR+SVM+trees": pipeline(VotingClassifier([("lr",LogisticRegression(C=.2,max_iter=5000)),("svm",SVC(C=1,gamma=.03,probability=True,random_state=0)),("et",ExtraTreesClassifier(200,min_samples_leaf=5,random_state=0))], voting="soft")),
}
base = None
for name, m in models.items():
    t=time.time()
    r = cross_validate(m, x, y, cv=outer, scoring=["roc_auc","accuracy","neg_log_loss","recall","neg_brier_score"], n_jobs=-1)
    a = r["test_roc_auc"]; base = a if base is None else base
    print(f"{name:34s} auc {a.mean():.4f} (vs current {np.mean(a-base):+.4f}, better on {np.mean(a>base):.0%}) acc {r['test_accuracy'].mean():.3f} recall {r['test_recall'].mean():.3f} logloss {-r['test_neg_log_loss'].mean():.4f} brier {-r['test_neg_brier_score'].mean():.4f} [{time.time()-t:.0f}s]", flush=True)
