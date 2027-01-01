"""Test the full pipeline on degraded QR images, and the effect of the domain rules.

    python scripts/evaluate_system.py

Each condition imitates one real-world problem. Reported: the share of codes that
decode correctly, and how often the verdict matches the one for the clean text.
"""

import io
import json
import os
import sys
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
import segno
from joblib import Parallel, delayed
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from qrshield.qr_features import extract_qr_features, training_error_level  # noqa: E402
from qrshield.qr_reader import read_qr_codes  # noqa: E402
from qrshield.trust import apply_rule, assess  # noqa: E402

SAMPLE = 300


def render(url: str) -> np.ndarray:
    buffer = io.BytesIO()
    segno.make(url, error=training_error_level(url), micro=False, boost_error=False).save(buffer, kind="png", scale=8, border=4)
    return np.array(Image.open(buffer).convert("L"))


def degrade(img: np.ndarray, kind: str, rng: np.random.Generator) -> np.ndarray:
    h, w = img.shape
    if kind == "rotated 20°":
        matrix = cv2.getRotationMatrix2D((w / 2, h / 2), 20, 0.75)
        return cv2.warpAffine(img, matrix, (w, h), borderValue=255)
    if kind == "blurred":
        return cv2.GaussianBlur(img, (0, 0), 2.5)
    if kind == "noisy":
        return np.clip(img + rng.normal(0, 40, img.shape), 0, 255).astype(np.uint8)
    if kind == "tilted":
        source = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        target = np.float32([[w * .12, h * .08], [w * .92, 0], [w, h], [0, h * .94]])
        return cv2.warpPerspective(img, cv2.getPerspectiveTransform(source, target), (w, h), borderValue=255)
    if kind == "dim, low contrast":
        return (img * 0.35 + 40).astype(np.uint8)
    if kind == "JPEG quality 15":
        return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 15])[1], cv2.IMREAD_GRAYSCALE)
    return img


CONDITIONS = ["clean", "rotated 20°", "tilted", "blurred", "noisy", "dim, low contrast", "JPEG quality 15"]


def one(index: int, url: str) -> list[dict | None]:
    cv2.setNumThreads(1)
    rng, image = np.random.default_rng(index), render(url)
    out = []
    for kind in CONDITIONS:
        found = [d for d in read_qr_codes(degrade(image, kind, rng)) if d.payload == url]
        out.append(extract_qr_features(found[0].matrix) if found else None)
    return out


def main() -> None:
    bundle = joblib.load(ROOT / "models" / "qrshield.joblib")
    limits, features = bundle["thresholds"], bundle["features"]
    test = pd.read_parquet(ROOT / "data" / "test_predictions.parquet")

    def band(p):
        return np.where(p >= limits["malicious"], "malicious", np.where(p >= limits["suspicious"], "suspicious", "safe"))

    test["model"] = band(test["probability"].to_numpy())
    rules = [(assess(u) or {}).get("rule") for u in test["url"]]
    test["system"] = [apply_rule(v, r) for v, r in zip(test["model"], rules)]
    effect = {"rules_applied": pd.Series(rules).value_counts().to_dict()}
    for stage in ("model", "system"):
        legit, phish = test[test["label"] == 0][stage], test[test["label"] == 1][stage]
        effect[stage] = {
            "legitimate": legit.value_counts().to_dict(), "phishing": phish.value_counts().to_dict(),
            "legitimate_called_malicious": float((legit == "malicious").mean()),
            "legitimate_flagged_at_all": float((legit != "safe").mean()),
            "phishing_called_safe": float((phish == "safe").mean()),
        }

    sample = test.groupby("label").sample(SAMPLE // 2, random_state=0).reset_index(drop=True)
    workers = max(1, min(10, (os.cpu_count() or 2) // 3))
    results = Parallel(n_jobs=workers)(delayed(one)(i, u) for i, u in enumerate(sample["url"]))
    robustness = []
    for c, kind in enumerate(CONDITIONS):
        read = [i for i, r in enumerate(results) if r[c]]
        same = float("nan")
        if read:
            frame = sample.loc[read, features].astype(float).reset_index(drop=True)
            measured = pd.DataFrame([results[i][c] for i in read])
            frame[measured.columns] = measured
            same = float((band(bundle["model"].predict_proba(frame[features])[:, 1]) == sample.loc[read, "model"].to_numpy()).mean())
        robustness.append({"condition": kind, "decoded": len(read) / len(sample), "same_verdict": same})
    report = {"rules": effect, "sample": len(sample), "robustness": robustness}
    (ROOT / "reports" / "system.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(effect, indent=1))
    print(pd.DataFrame(robustness).round(3).to_string())


if __name__ == "__main__":
    main()
