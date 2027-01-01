"""Build the hybrid feature table from the raw URL dataset.

    python scripts/prepare_data.py
"""

import sys
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from qrshield.hybrid import base_features  # noqa: E402
from qrshield.qr_features import make_matrix, training_error_level  # noqa: E402
from qrshield.url_features import normalised_text, parse_url  # noqa: E402


def featurise(url: str) -> dict:
    return base_features(url, make_matrix(url, training_error_level(url)))


def main() -> None:
    raw = pd.concat([pd.read_parquet(ROOT / "data" / "raw" / f"{part}.parquet", columns=["url", "status"])
                     for part in ("train", "test")], ignore_index=True)
    raw["label"] = (raw["status"] == "phishing").astype(int)
    raw["key"] = raw["url"].map(normalised_text)
    conflicting = raw.groupby("key")["label"].transform("nunique") > 1
    clean = raw[~conflicting].drop_duplicates("key").reset_index(drop=True)
    clean["domain"] = clean["url"].map(lambda u: parse_url(u).registered_domain)

    features = pd.DataFrame(Parallel(n_jobs=-1, batch_size=64)(delayed(featurise)(u) for u in clean["url"]))
    table = pd.concat([clean[["url", "label", "domain"]], features], axis=1)
    out = ROOT / "data" / "features.parquet"
    table.to_parquet(out, index=False)
    print(f"{len(raw)} URLs read, {len(raw) - len(clean)} duplicate or conflicting removed")
    print(f"{len(table)} rows, {features.shape[1]} features, {table['domain'].nunique()} domains -> {out.name}")


if __name__ == "__main__":
    main()
