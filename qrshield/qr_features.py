"""Family 2: structural features measured on the QR symbol itself.

Input is the module matrix (True = dark), one cell per module, without quiet zone.
Generation for training and detection from a photo both produce this same matrix,
so the features mean the same thing in both places.
"""

from __future__ import annotations

import hashlib

import numpy as np
import segno

_EC_FROM_BITS = {0b01: "L", 0b00: "M", 0b11: "Q", 0b10: "H"}
EC_RECOVERY = {"L": "7%", "M": "15%", "Q": "25%", "H": "30%"}


def make_matrix(payload: str, error: str = "m") -> np.ndarray:
    code = segno.make(payload, error=error, micro=False, boost_error=False)
    return np.array([list(row) for row in code.matrix], dtype=bool)


def training_error_level(url: str) -> str:
    """Pick an error-correction level by hash, independent of the label.

    Real codes use every level. Assigning it by class would leak the label into the image.
    """
    return "lmqh"[hashlib.sha256(url.encode()).digest()[0] % 4]


def version_of(matrix: np.ndarray) -> int:
    return (matrix.shape[0] - 17) // 4


def error_level_of(matrix: np.ndarray) -> str:
    """Read the error-correction level from the symbol's own format bits."""
    bits = (int(matrix[8, 0]) << 1 | int(matrix[8, 1])) ^ 0b10
    return _EC_FROM_BITS[bits]


def _mean_run_length(rows: np.ndarray) -> float:
    changes = np.count_nonzero(rows[:, 1:] != rows[:, :-1])
    return rows.size / (changes + rows.shape[0])


def _data_mask(n: int) -> np.ndarray:
    """Modules outside the three finder patterns, which are the same in every code."""
    mask = np.ones((n, n), dtype=bool)
    mask[:9, :9] = mask[:9, -8:] = mask[-8:, :9] = False
    return mask


def extract_qr_features(matrix: np.ndarray) -> dict[str, float]:
    m = np.asarray(matrix, dtype=bool)
    n = m.shape[0]
    if m.ndim != 2 or n != m.shape[1] or n < 21 or (n - 17) % 4:
        raise ValueError(f"Not a QR module matrix: shape {m.shape}")
    data = _data_mask(n)

    blocks = (m[:-1, :-1] * 8 + m[:-1, 1:] * 4 + m[1:, :-1] * 2 + m[1:, 1:]).astype(int)
    inside = data[:-1, :-1] & data[1:, 1:]
    counts = np.bincount(blocks[inside], minlength=16).astype(float)
    probs = counts[counts > 0] / counts.sum()

    half = n // 2
    quads = [(slice(0, half), slice(half, n)), (slice(half, n), slice(0, half)),
             (slice(half, n), slice(half, n))]
    densities = [m[q][data[q]].mean() for q in quads]

    return {
        "qr_version": version_of(m),
        "qr_dark_ratio": float(m[data].mean()),
        "qr_run_rows": _mean_run_length(m[9:-8]),
        "qr_run_cols": _mean_run_length(m[:, 9:-8].T),
        "qr_solid_blocks": float((counts[0] + counts[15]) / counts.sum()),
        "qr_pattern_entropy": float(-(probs * np.log2(probs)).sum()),
        "qr_density_spread": float(np.std(densities)),
    }


QR_FEATURES = list(extract_qr_features(make_matrix("https://example.com/")))
