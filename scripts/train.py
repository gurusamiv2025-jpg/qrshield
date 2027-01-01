"""Compare models, measure each feature family, and save the final detector.

    python scripts/train.py

Protocol
  1. 20% of the data is held out by domain and used once, at the end.
  2. Model choice, the feature ablation and the thresholds use 5-fold
     cross-validation on the other 80%, also split by domain.
  3. The text column is always produced out of fold (see qrshield/hybrid.py).
"""

import json
import os
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from qrshield.hybrid import (ALL_FEATURES, FAMILIES, TEXT_FEATURES, TextPatternModel,  # noqa: E402
                             out_of_fold_text_scores)

SEED = 42
WORKERS = max(1, min(10, (os.cpu_count() or 2) // 3))
TEXT = TEXT_FEATURES[0]
URL, QR = FAMILIES["URL structure"], FAMILIES["QR image"]
ABLATION = {
    "QR image only": QR, "URL structure only": URL, "Text patterns only": TEXT_FEATURES,
    "URL + QR": URL + QR, "URL + text": URL + TEXT_FEATURES, "All three (hybrid)": ALL_FEATURES,
}


def make_model(name: str):
    if name == "Logistic regression":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=SEED))
    if name == "Random forest":
        return RandomForestClassifier(400, min_samples_leaf=2, max_features="sqrt", n_jobs=2, random_state=SEED)
    if name == "XGBoost":
        return XGBClassifier(n_estimators=450, learning_rate=0.04, max_depth=5, min_child_weight=3, subsample=0.8,
                             colsample_bytree=0.7, reg_lambda=2.0, n_jobs=2, random_state=SEED, eval_metric="logloss")
    if name == "LightGBM":
        return LGBMClassifier(n_estimators=450, learning_rate=0.04, num_leaves=24, min_child_samples=25, subsample=0.8,
                              subsample_freq=1, colsample_bytree=0.7, reg_lambda=2.0, n_jobs=2, random_state=SEED,
                              verbose=-1)
    raise ValueError(name)


MODELS = ["Logistic regression", "Random forest", "XGBoost", "LightGBM"]


def metrics(y, p, threshold=0.5) -> dict:
    hat = p >= threshold
    tn, fp, fn, tp = confusion_matrix(y, hat, labels=[0, 1]).ravel()
    return {"accuracy": accuracy_score(y, hat), "precision": precision_score(y, hat, zero_division=0),
            "recall": recall_score(y, hat), "f1": f1_score(y, hat), "false_positive_rate": fp / (fp + tn),
            "roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p), "brier": brier_score_loss(y, p)}


def fold_with_text(df: pd.DataFrame, fit: np.ndarray, hold: np.ndarray):
    """Add the text column: nested out-of-fold for the fitting part, unseen for the rest."""
    a, b = df.iloc[fit].copy(), df.iloc[hold].copy()
    a[TEXT] = out_of_fold_text_scores(a["url"], a["label"].to_numpy(), a["domain"].to_numpy())
    b[TEXT] = TextPatternModel().fit(a["url"], a["label"]).score(b["url"])
    return a, b


def fit_score(a, b, model_name, columns):
    model = make_model(model_name).fit(a[columns], a["label"])
    return model.predict_proba(b[columns])[:, 1]


def summarise(folds, predictions) -> dict:
    rows = pd.DataFrame([metrics(b["label"], p) for (_, b), p in zip(folds, predictions)])
    return {k: {"mean": rows[k].mean(), "std": rows[k].std()} for k in rows}


def domain_bootstrap(test: pd.DataFrame, p: np.ndarray, rounds: int = 500) -> dict:
    """95% interval that resamples whole domains, because URLs of one site are not independent."""
    rng = np.random.default_rng(SEED)
    members = list(test.reset_index(drop=True).groupby("domain").indices.values())
    y, out = test["label"].to_numpy(), []
    for _ in range(rounds):
        index = np.concatenate([members[i] for i in rng.integers(len(members), size=len(members))])
        yy, hat = y[index], p[index] >= 0.5
        out.append((np.mean(yy == hat), f1_score(yy, hat), roc_auc_score(yy, p[index])))
    low, high = np.percentile(out, [2.5, 97.5], axis=0)
    return {k: [low[i], high[i]] for i, k in enumerate(("accuracy", "f1", "roc_auc"))}


def pick_thresholds(y, p) -> dict:
    """Upper: at most 3% of legitimate codes above it. Lower: at most 5% of phishing codes below it."""
    upper = float(np.quantile(p[y == 0], 0.97))
    lower = float(np.quantile(p[y == 1], 0.05))
    return {"suspicious": min(lower, upper), "malicious": max(lower, upper)}


def main() -> None:
    start = time.time()
    df = pd.read_parquet(ROOT / "data" / "features.parquet")
    y, groups = df["label"].to_numpy(), df["domain"].to_numpy()
    dev_idx, test_idx = next(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(df, y, groups))
    dev, test = df.iloc[dev_idx].reset_index(drop=True), df.iloc[test_idx].reset_index(drop=True)
    assert not set(dev["domain"]) & set(test["domain"])

    pool = Parallel(n_jobs=WORKERS)
    by_domain = list(StratifiedGroupKFold(5, shuffle=True, random_state=1).split(dev, dev["label"], dev["domain"]))
    at_random = list(StratifiedKFold(5, shuffle=True, random_state=1).split(dev, dev["label"]))
    prepared = pool(delayed(fold_with_text)(dev, a, b) for a, b in by_domain + at_random)
    folds, random_folds = prepared[:5], prepared[5:]

    jobs = [(m, ALL_FEATURES) for m in MODELS]
    flat = pool(delayed(fit_score)(a, b, m, c) for m, c in jobs for a, b in folds)
    cv = {m: flat[i * 5:(i + 1) * 5] for i, (m, _) in enumerate(jobs)}
    comparison = {m: summarise(folds, p) for m, p in cv.items()}
    # Only tree models are candidates: SHAP values are exact for them.
    best = max(MODELS[1:], key=lambda m: comparison[m]["roc_auc"]["mean"])

    flat = pool([delayed(fit_score)(a, b, best, c) for c in ABLATION.values() for a, b in folds]
                + [delayed(fit_score)(a, b, best, ALL_FEATURES) for a, b in random_folds])
    ablation = {n: summarise(folds, flat[i * 5:(i + 1) * 5]) for i, n in enumerate(ABLATION)}
    random_split = summarise(random_folds, flat[-5:])

    thresholds = pick_thresholds(np.concatenate([b["label"] for _, b in folds]), np.concatenate(cv[best]))

    dev_final, test_final = fold_with_text(df, dev_idx, test_idx)
    text_model = TextPatternModel().fit(dev["url"], dev["label"])
    model = make_model(best).fit(dev_final[ALL_FEATURES], dev_final["label"])
    p = model.predict_proba(test_final[ALL_FEATURES])[:, 1]
    yt = test_final["label"].to_numpy()

    bands = {}
    for name, mask in (("safe", p < thresholds["suspicious"]), ("malicious", p >= thresholds["malicious"])):
        bands[name] = {"legitimate": int((mask & (yt == 0)).sum()), "phishing": int((mask & (yt == 1)).sum())}
    middle = (p >= thresholds["suspicious"]) & (p < thresholds["malicious"])
    bands["suspicious"] = {"legitimate": int((middle & (yt == 0)).sum()), "phishing": int((middle & (yt == 1)).sum())}

    fpr, tpr, _ = roc_curve(yt, p)
    keep = np.unique(np.linspace(0, len(fpr) - 1, 200).astype(int))
    report = {
        "data": {"rows": len(df), "phishing": int(y.sum()), "domains": int(df["domain"].nunique()),
                 "development_rows": len(dev), "test_rows": len(test), "features": len(ALL_FEATURES)},
        "best_model": best, "model_comparison": comparison, "ablation": ablation,
        "split_effect": {"by_domain": comparison[best], "at_random": random_split},
        "test": metrics(yt, p), "test_interval": domain_bootstrap(test_final, p),
        "confusion": confusion_matrix(yt, p >= 0.5).tolist(), "thresholds": thresholds, "bands": bands,
        "roc": {"fpr": fpr[keep].tolist(), "tpr": tpr[keep].tolist()},
    }
    (ROOT / "reports" / "metrics.json").write_text(json.dumps(report, indent=2))
    legit = dev_final[dev_final["label"] == 0]
    joblib.dump({"model": model, "model_name": best, "text_model": text_model, "features": ALL_FEATURES,
                 "thresholds": thresholds, "typical_legitimate": legit[ALL_FEATURES].median().to_dict()},
                ROOT / "models" / "qrshield.joblib", compress=3)
    test_final.assign(probability=p).to_parquet(ROOT / "data" / "test_predictions.parquet", index=False)

    show = ["accuracy", "precision", "recall", "f1", "false_positive_rate", "roc_auc"]
    def table(d):
        return pd.DataFrame({k: {m: f"{v[m]['mean']:.4f}±{v[m]['std']:.3f}" for m in show} for k, v in d.items()}).T
    print("Cross-validation, split by domain\n", table(comparison).to_string())
    print(f"\nAblation with {best}\n", table(ablation).to_string())
    print("\nSplit effect\n", table(report["split_effect"]).to_string())
    print("\nHeld-out test", {k: round(v, 4) for k, v in report["test"].items()})
    print("95% interval", {k: [round(x, 4) for x in v] for k, v in report["test_interval"].items()})
    print("Thresholds", thresholds, "\nBands", bands, f"\n{time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
