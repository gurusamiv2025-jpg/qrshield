"""Family 3 (text patterns) and the joining of all three feature families.

The text model reads the URL as overlapping 3 to 5 character pieces. Its single
output becomes one column beside the URL and QR features, so SHAP can compare it
with them, and its weights show which characters raised the score.

During training that column is produced out of fold: each row is scored by a text
model that never saw that row or its domain. Without this, the column would look
far more reliable in training than it is on new URLs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

from .qr_features import QR_FEATURES, extract_qr_features, make_matrix
from .url_features import URL_FEATURES, extract_url_features, normalised_text

TEXT_FEATURES = ["text_pattern_score"]
ALL_FEATURES = URL_FEATURES + QR_FEATURES + TEXT_FEATURES
FAMILIES = {"URL structure": URL_FEATURES, "QR image": QR_FEATURES, "Text patterns": TEXT_FEATURES}


class TextPatternModel:
    def __init__(self, C: float = 4.0, seed: int = 42):
        self.vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=4,
                                          max_features=60_000, sublinear_tf=True, lowercase=False)
        self.classifier = LogisticRegression(C=C, solver="liblinear", random_state=seed)

    def fit(self, urls, y):
        self.classifier.fit(self.vectorizer.fit_transform(map(normalised_text, urls)), y)
        return self

    def score(self, urls) -> np.ndarray:
        """Log-odds of phishing according to the text alone."""
        return self.classifier.decision_function(self.vectorizer.transform(map(normalised_text, urls)))

    def character_weights(self, url: str) -> tuple[str, np.ndarray]:
        """Share each piece's contribution equally among the characters it covers."""
        text = normalised_text(url)
        row = self.vectorizer.transform([text])
        contribution = dict(zip(row.indices, row.data * self.classifier.coef_[0][row.indices]))
        vocabulary = self.vectorizer.vocabulary_
        weights = np.zeros(len(text))
        for size in range(3, 6):
            starts: dict[int, list[int]] = {}
            for i in range(len(text) - size + 1):
                index = vocabulary.get(text[i:i + size])
                if index in contribution:
                    starts.setdefault(index, []).append(i)
            for index, positions in starts.items():
                for i in positions:
                    weights[i:i + size] += contribution[index] / (len(positions) * size)
        return text, weights


def base_features(url: str, matrix: np.ndarray | None = None) -> dict[str, float]:
    """URL and QR families for one code."""
    return {**extract_url_features(url),
            **extract_qr_features(make_matrix(url) if matrix is None else matrix)}


def out_of_fold_text_scores(urls: pd.Series, y: np.ndarray, groups: np.ndarray, folds: int = 5) -> np.ndarray:
    scores = np.zeros(len(urls))
    splitter = StratifiedGroupKFold(folds, shuffle=True, random_state=7)
    for fit, hold in splitter.split(urls, y, groups):
        scores[hold] = TextPatternModel().fit(urls.iloc[fit], y[fit]).score(urls.iloc[hold])
    return scores
