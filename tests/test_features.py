import numpy as np
import pytest

from qrshield.payload import parse_payload
from qrshield.qr_features import error_level_of, extract_qr_features, make_matrix, version_of
from qrshield.trust import apply_rule, assess
from qrshield.url_features import (extract_url_features, find_brand_misuse, find_lookalike, normalised_text, parse_url)


def test_parse_url_parts():
    p = parse_url("https://user@www.login.shop.example.co.uk:8443/a/b?x=1#f")
    assert (p.host, p.registered_domain, p.subdomain, p.port) == ("login.shop.example.co.uk", "example.co.uk", "login.shop", 8443)
    assert p.has_userinfo and not p.is_ip


@pytest.mark.parametrize("url", ["", "http://", "http://[broken", "https://a:notaport/", "::::", "http://%%%", "http://ex ample", "https://пример.рф/"])
def test_malformed_urls_never_crash(url):
    assert all(np.isfinite(v) for v in extract_url_features(url).values())


def test_www_makes_no_difference():
    assert extract_url_features("https://www.example.com/a") == extract_url_features("https://example.com/a")
    assert normalised_text("https://WWW.Example.com/a") == "example.com/a"


def test_individual_flags():
    assert extract_url_features("http://192.0.2.10/x")["ip_as_host"] == 1
    assert extract_url_features("http://paypal.com.evil.example/")["tld_in_subdomain"] == 1
    assert extract_url_features("https://x.example/app.apk")["risky_file"] == 1
    assert extract_url_features("https://me.github.io/")["free_hosting"] == 1


def test_brand_checks():
    assert find_brand_misuse(parse_url("https://paypal-help.example")) == "paypal"
    assert find_brand_misuse(parse_url("https://www.paypal.com/login")) is None
    assert find_lookalike(parse_url("https://paypa1.example")) == "paypal"
    assert find_lookalike(parse_url("https://arnazon.example")) == "amazon"
    assert find_lookalike(parse_url("https://amazon.in")) is None


@pytest.mark.parametrize("level", "lmqh")
def test_error_level_is_read_from_symbol(level):
    assert error_level_of(make_matrix("https://example.com/path", level)) == level.upper()


def test_qr_features():
    m = make_matrix("https://example.com/" + "a" * 100)
    f = extract_qr_features(m)
    assert f["qr_version"] == version_of(m) and 0.3 < f["qr_dark_ratio"] < 0.7
    with pytest.raises(ValueError):
        extract_qr_features(np.zeros((20, 20), dtype=bool))


@pytest.mark.parametrize("raw,kind,risk", [
    ("https://example.com", "url", None), ("example.com/menu", "url", None),
    ("WIFI:T:nopass;S:Free;;", "wifi", "high"), ("WIFI:T:WPA;S:Home;P:x;;", "wifi", "low"),
    ("upi://pay?pa=shop@okbank&pn=Shop", "upi", "medium"), ("upi://pay?pa=bad&tn=refund", "upi", "high"),
    ("tel:+911234567890", "phone", "low"), ("tel:**21*999%23", "phone", "high"),
    ("SMSTO:12345:JOIN", "sms", "medium"), ("mailto:a@example.com?subject=Hi", "email", "low"),
    ("MATMSG:TO:a@example.com;SUB:Hi;BODY:Yo;;", "email", "low"),
    ("javascript:alert(1)", "script", "high"), ("bitcoin:abc?amount=1", "crypto", "high"),
    ("BEGIN:VCARD\nFN:A\nEND:VCARD", "contact", "low"), ("Table 12", "text", "low"), ("intent://x#Intent;end", "app", "medium"),
])
def test_payload_types(raw, kind, risk):
    p = parse_payload(raw)
    assert (p.kind, p.risk) == (kind, risk)


def test_link_inside_message_is_found():
    assert parse_payload("SMSTO:+1:Pay at http://x.example/pay.").urls == ["http://x.example/pay"]


@pytest.mark.parametrize("url,rule", [
    ("https://accounts.google.com/signin", "official_domain"),
    ("http://accounts.google.com/signin", None),
    ("https://google.com.evil.example/", None),
    ("https://google.com@evil.example/", None),
    ("https://sites.google.com/view/x", None),
    ("https://www.google.com/url?q=https://evil.example", None),
    ("https://github.com/login", "official_domain"),
    ("https://github.com/someone/tool", "user_content"),
    ("https://bit.ly/abc", "hidden_destination"),
    ("https://notpaypal.com/", None),
])
def test_domain_rules_cannot_be_tricked(url, rule):
    assert (assess(url) or {}).get("rule") == rule


def test_rules_never_raise_trust_wrongly():
    assert apply_rule("malicious", None) == "malicious"
    assert apply_rule("malicious", "user_content") == "suspicious"
    assert apply_rule("safe", "hidden_destination") == "suspicious"
