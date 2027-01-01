"""The complete pipeline: image -> decoded content -> features -> verdict -> reasons."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .explain import Explainer, Reason, suspicious_pieces
from .hybrid import FAMILIES, TEXT_FEATURES, base_features
from .payload import Payload, parse_payload
from .qr_features import make_matrix
from .qr_reader import DecodedQR, load_image, read_qr_codes
from .trust import apply_rule, assess

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "qrshield.joblib"
_RISK_TO_VERDICT = {"low": "safe", "medium": "suspicious", "high": "malicious"}
_SEVERITY = {"safe": 0, "suspicious": 1, "malicious": 2}
MAX_QR_BYTES = 2331  # largest payload at error-correction level M


@dataclass
class LinkResult:
    url: str
    score: float                 # model output, 0 to 1
    model_verdict: str
    verdict: str                 # after the domain rule, if one applied
    rule: str | None
    rule_text: str | None
    reasons: list[Reason]
    family_impact: dict[str, float]
    characters: list[tuple[str, float]]
    pieces: list[str]


@dataclass
class ScanResult:
    payload: Payload
    verdict: str
    matrix: np.ndarray
    corners: np.ndarray | None = None
    matrix_measured: bool = False
    links: list[LinkResult] = field(default_factory=list)

    @property
    def decided_by(self) -> str:
        if self.payload.kind != "url":
            return "written rules"
        changed = any(link.verdict != link.model_verdict for link in self.links)
        return "a domain rule, overriding the model" if changed else "the machine-learning model"


class Detector:
    def __init__(self, path: Path = MODEL_PATH):
        if not Path(path).exists():
            raise FileNotFoundError("No trained model found. Run: python scripts/train.py")
        bundle = joblib.load(path)
        self.model, self.text_model = bundle["model"], bundle["text_model"]
        self.features, self.thresholds = bundle["features"], bundle["thresholds"]
        self.model_name = bundle["model_name"]
        self.explainer = Explainer(self.model, self.features)

    def _band(self, score: float) -> str:
        if score >= self.thresholds["malicious"]:
            return "malicious"
        return "suspicious" if score >= self.thresholds["suspicious"] else "safe"

    def feature_row(self, url: str, matrix: np.ndarray | None = None) -> dict[str, float]:
        row = base_features(url, matrix)
        row[TEXT_FEATURES[0]] = float(self.text_model.score([url])[0])
        return row

    def check_link(self, url: str, matrix: np.ndarray | None = None) -> LinkResult:
        row = self.feature_row(url, matrix)
        score = float(self.model.predict_proba(pd.DataFrame([row])[self.features])[0, 1])
        reasons = self.explainer.reasons(row, url)
        fact = assess(url)
        band = self._band(score)
        text, weights = self.text_model.character_weights(url)
        return LinkResult(
            url=url, score=score, model_verdict=band, verdict=apply_rule(band, fact and fact["rule"]),
            rule=fact and fact["rule"], rule_text=fact and fact["text"], reasons=reasons,
            family_impact={f: sum(r.impact for r in reasons if r.family == f) for f in FAMILIES},
            characters=list(zip(text, weights.tolist())), pieces=suspicious_pieces(self.text_model, url))

    def scan_text(self, text: str, decoded: DecodedQR | None = None) -> ScanResult:
        payload = parse_payload(text)
        if not payload.raw:
            raise ValueError("There is nothing to check.")
        if decoded is None and len(payload.raw.encode()) > MAX_QR_BYTES:
            raise ValueError("This text is too long to fit in a QR code.")
        matrix = decoded.matrix if decoded else make_matrix(payload.raw)
        # The QR features describe the whole symbol, so they only fit a link that fills it.
        links = [self.check_link(u, matrix if payload.kind == "url" else None) for u in payload.urls[:5]
                 if len(u.encode()) <= MAX_QR_BYTES]
        verdicts = [link.verdict for link in links]
        if payload.risk:
            verdicts.append(_RISK_TO_VERDICT[payload.risk])
        return ScanResult(payload=payload, verdict=max(verdicts, key=_SEVERITY.get), matrix=matrix, links=links,
                          corners=decoded.corners if decoded else None,
                          matrix_measured=bool(decoded and decoded.matrix_measured))

    def scan_image(self, data: bytes) -> tuple[np.ndarray, list[ScanResult]]:
        rgb = load_image(data)
        return rgb, [self.scan_text(d.payload, d) for d in read_qr_codes(rgb)]
