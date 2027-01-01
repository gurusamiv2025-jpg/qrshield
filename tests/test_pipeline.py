import io
import json
import math
from pathlib import Path

import numpy as np
import pytest
import segno
from PIL import Image

from qrshield.explain import LABELS
from qrshield.qr_features import make_matrix
from qrshield.qr_reader import ImageError

SAMPLES = Path(__file__).resolve().parents[1] / "samples"
EXPECTED = {
    "wikipedia.png": "safe", "railway.png": "safe", "official_login.png": "safe", "wifi_wpa.png": "safe",
    "fake_paypal.png": "malicious", "fake_kyc.png": "malicious", "lookalike.png": "malicious",
    "upi_scam.png": "malicious", "wifi_open.png": "malicious", "sms_link.png": "malicious", "shortened.png": "suspicious",
}


def png(content, **options):
    buffer = io.BytesIO()
    segno.make(content, error="m", micro=False, boost_error=False).save(buffer, kind="png", **{"scale": 8, "border": 4, **options})
    return buffer.getvalue()


@pytest.mark.parametrize("item", json.loads((SAMPLES / "index.json").read_text(encoding="utf-8")), ids=lambda i: i["file"])
def test_samples(detector, item):
    _, results = detector.scan_image((SAMPLES / item["file"]).read_bytes())
    assert len(results) == 1
    assert results[0].payload.raw == item["content"]
    assert results[0].verdict == EXPECTED[item["file"]]


def test_image_and_typed_text_agree(detector):
    url = "https://example.org/menu/today?table=4"
    _, [scanned] = detector.scan_image(png(url))
    typed = detector.scan_text(url)
    assert scanned.matrix_measured and np.array_equal(scanned.matrix, make_matrix(url))
    assert scanned.links[0].score == pytest.approx(typed.links[0].score)


def test_reasons_add_up_to_the_score(detector):
    link = detector.scan_text("http://verify-account.example/login.php").links[0]
    total = detector.explainer.base + sum(r.impact for r in link.reasons)
    assert 1 / (1 + math.exp(-total)) == pytest.approx(link.score, abs=1e-3)
    assert {r.feature for r in link.reasons} == set(detector.features) == set(LABELS)
    assert sum(link.family_impact.values()) == pytest.approx(sum(r.impact for r in link.reasons))


def test_character_weights_match_text_model(detector):
    url = "http://verify-account.example/login.php"
    text, weights = detector.text_model.character_weights(url)
    assert len(text) == len(weights)
    bias = detector.text_model.classifier.intercept_[0]
    assert weights.sum() + bias == pytest.approx(detector.text_model.score([url])[0], abs=1e-6)


def test_two_codes_in_one_picture(detector):
    a, b = (Image.open(io.BytesIO(png(u))).convert("L") for u in ("https://example.org/a", "WIFI:T:WPA;S:Home;P:x;;"))
    sheet = Image.new("L", (a.width + b.width + 60, max(a.height, b.height)), 255)
    sheet.paste(a, (0, 0))
    sheet.paste(b, (a.width + 60, 0))
    buffer = io.BytesIO()
    sheet.save(buffer, "PNG")
    _, results = detector.scan_image(buffer.getvalue())
    assert {r.payload.kind for r in results} == {"url", "wifi"}


@pytest.mark.parametrize("options", [{"dark": "white", "light": "black"}, {"light": None}, {"dark": "darkblue", "light": "#ffe9a8"}, {"border": 0}])
def test_unusual_code_styles(detector, options):
    _, results = detector.scan_image(png("https://example.org/a", **options))
    assert [r.payload.raw for r in results] == ["https://example.org/a"]


def test_picture_without_code(detector):
    buffer = io.BytesIO()
    Image.new("RGB", (300, 300), "white").save(buffer, "PNG")
    assert detector.scan_image(buffer.getvalue())[1] == []


def test_bad_input(detector):
    with pytest.raises(ImageError):
        detector.scan_image(b"not an image")
    with pytest.raises(ValueError):
        detector.scan_text("   ")
    with pytest.raises(ValueError):
        detector.scan_text("https://example.com/" + "a" * 5000)
