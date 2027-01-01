"""Check that the explanations are faithful and measure global importance.

    python scripts/evaluate_explanations.py

Additivity: base value + SHAP values must equal the model output.
Deletion test: neutralise the features SHAP ranks highest (set them to the typical
legitimate value). If the ranking is right, the score falls much faster than when
the same number of random features is neutralised.
"""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from qrshield.explain import FAMILY_OF, LABELS, Explainer  # noqa: E402


def main() -> None:
    bundle = joblib.load(ROOT / "models" / "qrshield.joblib")
    model, features = bundle["model"], bundle["features"]
    test = pd.read_parquet(ROOT / "data" / "test_predictions.parquet")
    X, p = test[features].astype(float), test["probability"].to_numpy()
    explainer = Explainer(model, features)
    values = explainer.values(X)

    log_odds = np.log(np.clip(p, 1e-9, 1) / np.clip(1 - p, 1e-9, 1))
    gap = np.abs(values.sum(axis=1) + explainer.base - log_odds)

    caught = np.flatnonzero((test["label"] == 1) & (p >= 0.5))
    sample, shap_values = X.iloc[caught].to_numpy(), values[caught]
    typical = np.array([bundle["typical_legitimate"][f] for f in features])
    ranked = np.argsort(-shap_values, axis=1)
    rng = np.random.default_rng(0)
    shuffled = np.array([rng.permutation(len(features)) for _ in caught])

    def after_removal(order, k):
        changed = sample.copy()
        rows = np.arange(len(changed))[:, None]
        changed[rows, order[:, :k]] = typical[order[:, :k]]
        return float(model.predict_proba(pd.DataFrame(changed, columns=features))[:, 1].mean())

    steps = [0, 1, 2, 3, 5, 8, 12]
    share = np.abs(values).mean(axis=0)
    importance = sorted(({"feature": f, "label": LABELS[f], "family": FAMILY_OF[f], "importance": float(s)}
                         for f, s in zip(features, share)), key=lambda d: -d["importance"])
    families = pd.DataFrame(importance).groupby("family")["importance"].sum()
    report = {
        "samples": len(caught), "additivity_max_gap": float(gap.max()), "steps": steps,
        "shap_order": [after_removal(ranked, k) for k in steps],
        "random_order": [after_removal(shuffled, k) for k in steps],
        "importance": importance, "family_share": (families / families.sum()).to_dict(),
    }
    (ROOT / "reports" / "explanations.json").write_text(json.dumps(report, indent=2))
    print(f"Largest additivity gap {gap.max():.5f}")
    for k, a, b in zip(steps, report["shap_order"], report["random_order"]):
        print(f"remove {k:2d}: SHAP order {a:.3f}   random order {b:.3f}")
    print({k: round(v, 3) for k, v in report["family_share"].items()})
    print([(d["label"], round(d["importance"], 2)) for d in importance[:12]])


if __name__ == "__main__":
    main()
