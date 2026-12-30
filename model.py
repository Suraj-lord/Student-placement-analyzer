"""Train the placement model. Usage: python model.py [your_data.csv]"""
import sys, joblib, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SKILLS = ["python", "java", "sql", "dsa", "web_dev", "ml", "cloud", "communication", "aptitude"]
PROFILE = ["cgpa", "internships", "projects", "certifications", "backlogs"]
FEATURES = PROFILE + SKILLS

def sample_data(n=3000, seed=42):
    """Synthetic students, for demonstration only."""
    r = np.random.default_rng(seed)
    ability = r.normal(0, 1, n)
    d = pd.DataFrame({
        "cgpa": np.clip(7.2 + .8 * ability + r.normal(0, .6, n), 4, 10).round(2),
        "internships": np.clip(r.poisson(.8, n), 0, 4),
        "projects": np.clip(r.poisson(2, n), 0, 6),
        "certifications": np.clip(r.poisson(1.2, n), 0, 5),
        "backlogs": np.clip(r.poisson(np.exp(-ability - 1)), 0, 6)})
    for s in SKILLS:
        d[s] = np.clip(np.round(5 + 1.2 * ability + r.normal(0, 1.8, n)), 0, 10)
    z = (.9*(d.cgpa-7.2) + .6*d.internships + .3*d.projects + .15*d.certifications
         - .7*d.backlogs + .25*(d.dsa-5) + .25*(d.communication-5) + .2*(d.aptitude-5)
         + .08*(d[["python","java","sql","web_dev","ml","cloud"]].sum(axis=1)-30) - 1.2)
    d["placed"] = (r.random(n) < 1/(1+np.exp(-z))).astype(int)
    return d

def train(path=None):
    d = pd.read_csv(path) if path else sample_data()
    missing = set(FEATURES + ["placed"]) - set(d.columns)
    if missing:
        raise SystemExit(f"CSV is missing columns: {sorted(missing)}")
    d = d.dropna(subset=FEATURES + ["placed"])
    X_tr, X_te, y_tr, y_te = train_test_split(d[FEATURES], d.placed, test_size=.2,
                                              stratify=d.placed, random_state=42)
    candidates = {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "Random Forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=5, random_state=42)}
    scores = {k: cross_val_score(m, X_tr, y_tr, cv=5, scoring="roc_auc").mean()
              for k, m in candidates.items()}
    name = max(scores, key=scores.get)
    m = candidates[name].fit(X_tr, y_tr)
    bundle = {"model": m, "name": name, "cv": scores, "rows": len(d), "synthetic": path is None,
              "accuracy": accuracy_score(y_te, m.predict(X_te)),
              "auc": roc_auc_score(y_te, m.predict_proba(X_te)[:, 1])}
    joblib.dump(bundle, "model.joblib")
    return bundle

if __name__ == "__main__":
    b = train(sys.argv[1] if len(sys.argv) > 1 else None)
    print(f"{b['name']}: test accuracy {b['accuracy']:.3f}, ROC-AUC {b['auc']:.3f}, CV {b['cv']}")
