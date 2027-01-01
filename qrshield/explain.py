"""Turn SHAP values into something a person can read.

SHAP splits a prediction (in log-odds) into one signed amount per feature. The
amounts add up exactly to the model output, so nothing is left out of the account.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import shap

from .hybrid import FAMILIES, TextPatternModel
from .url_features import (find_brand_misuse, find_lookalike, parse_url, sensitive_words)

FAMILY_OF = {f: family for family, names in FAMILIES.items() for f in names}

LABELS = {
    "url_length": "Link length", "host_length": "Site name length", "path_length": "Path length",
    "query_length": "Parameter text length", "subdomain_count": "Subdomains", "path_depth": "Folder depth",
    "param_count": "Parameters", "host_hyphens": "Hyphens in site name", "path_hyphens": "Hyphens in path",
    "special_chars": "Special characters", "digit_ratio": "Share of digits", "host_digits": "Digits in site name",
    "host_entropy": "Randomness of site name", "path_entropy": "Randomness of path",
    "domain_name_length": "Domain name length", "domain_vowel_ratio": "Vowels in domain name",
    "longest_host_word": "Longest word in site name", "longest_path_word": "Longest word in path",
    "uses_https": "HTTPS", "ip_as_host": "Number instead of a name", "custom_port": "Unusual port",
    "at_symbol": "@ symbol in address", "punycode": "Foreign look-alike letters", "double_slash_path": "Double slash in path",
    "shortener": "Link shortener", "free_hosting": "Free hosting", "suspicious_tld": "Often-abused ending",
    "tld_in_subdomain": "Fake ending in subdomain", "domain_in_path": "Another domain in path",
    "sensitive_words": "Sensitive words", "brand_misuse": "Brand name misuse", "brand_lookalike": "Brand look-alike",
    "risky_file": "Risky download", "server_script": "Script page", "text_pattern_score": "Text patterns",
    "qr_version": "QR size", "qr_dark_ratio": "QR dark modules", "qr_run_rows": "QR row texture",
    "qr_run_cols": "QR column texture", "qr_solid_blocks": "QR solid blocks", "qr_pattern_entropy": "QR pattern variety",
    "qr_density_spread": "QR density balance",
}


@dataclass
class Reason:
    feature: str
    label: str
    family: str
    value: float
    impact: float  # log-odds; positive pushes towards malicious
    text: str


def _plural(n: float, word: str) -> str:
    return f"{int(n) or 'no'} {word}{'' if int(n) == 1 else 's'}"


def describe(feature: str, value: float, url: str) -> str:
    """State the measured fact. Direction and strength come from SHAP, not from this text."""
    p = parse_url(url)
    v = value
    yes = {
        "ip_as_host": f"The link uses the numeric address {p.host} instead of a site name.",
        "custom_port": f"The link connects to unusual port {p.port}.",
        "at_symbol": "The address contains an @ symbol, which can hide the real site.",
        "punycode": "The site name uses encoded foreign letters that can imitate normal ones.",
        "double_slash_path": "The path contains a double slash, often used in redirects.",
        "shortener": f"{p.host} is a link shortener, so the destination is hidden.",
        "free_hosting": f"{p.host} is on a service where anyone can publish a page for free.",
        "suspicious_tld": f"The ending “.{p.tld}” is often abused.",
        "tld_in_subdomain": f"“{p.subdomain}” looks like a site address, but the real domain is {p.registered_domain}.",
        "domain_in_path": "Another site's address appears inside the path.",
        "brand_misuse": f"The site name mentions “{find_brand_misuse(p)}”, but {p.registered_domain} is not that brand's domain.",
        "brand_lookalike": f"The site name imitates “{find_lookalike(p)}” with a small spelling change.",
        "risky_file": "The link downloads a file that can install or run software.",
        "server_script": "The link points to a server script page such as .php or .asp.",
    }
    no = {
        "ip_as_host": "The link uses a site name, not a bare number.", "custom_port": "The link uses a normal port.",
        "at_symbol": "There is no @ trick in the address.", "punycode": "The site name has no encoded letters.",
        "double_slash_path": "The path has no double slash.", "shortener": "The link is not shortened.",
        "free_hosting": "The site is not on a known free hosting service.",
        "suspicious_tld": f"The ending “.{p.tld}” is not on the often-abused list.",
        "tld_in_subdomain": "The subdomain does not imitate another address.",
        "domain_in_path": "No other site's address is hidden in the path.",
        "brand_misuse": "No known brand name is misused in the site name.",
        "brand_lookalike": "The site name does not imitate a known brand.",
        "risky_file": "The link does not download a program.", "server_script": "The link does not point to a script page.",
    }
    if feature in yes:
        return yes[feature] if v else no[feature]
    if feature == "uses_https":
        return "The connection is encrypted (HTTPS)." if v else "The link does not use HTTPS, so the connection is not encrypted."
    if feature == "sensitive_words":
        words = sensitive_words(url)
        return ("The link contains words typical of login or payment lures: " + ", ".join(words[:5]) + "."
                if words else "The link has no login or payment lure words.")
    if feature == "text_pattern_score":
        return ("Letter patterns in the link resemble known phishing links." if v > 0
                else "Letter patterns in the link resemble legitimate links.")
    return {
        "url_length": f"The link is {_plural(v, 'character')} long.",
        "host_length": f"The site name is {_plural(v, 'character')} long.",
        "path_length": f"The path is {_plural(v, 'character')} long." if v else "The link has no path.",
        "query_length": f"The parameters take up {_plural(v, 'character')}." if v else "The link carries no parameters.",
        "subdomain_count": f"The site name has {_plural(v, 'subdomain')}." if v else "The site name has no subdomain.",
        "path_depth": f"The page is {_plural(v, 'folder')} deep." if v else "The link points to the home page.",
        "param_count": f"The link carries {_plural(v, 'parameter')}.",
        "host_hyphens": f"The site name contains {_plural(v, 'hyphen')}.",
        "path_hyphens": f"The path contains {_plural(v, 'hyphen')}.",
        "special_chars": f"The link contains {_plural(v, 'special character')}.",
        "digit_ratio": f"Digits make up {v:.0%} of the link.",
        "host_digits": f"The site name contains {_plural(v, 'digit')}.",
        "host_entropy": f"The site name has a randomness of {v:.1f} bits per character.",
        "path_entropy": f"The path has a randomness of {v:.1f} bits per character.",
        "domain_name_length": f"The main domain name is {_plural(v, 'character')} long.",
        "domain_vowel_ratio": f"Vowels make up {v:.0%} of the domain name.",
        "longest_host_word": f"The longest word in the site name has {_plural(v, 'character')}.",
        "longest_path_word": f"The longest word in the path has {_plural(v, 'character')}.",
        "qr_version": f"The symbol is version {int(v)}, {int(v) * 4 + 17} × {int(v) * 4 + 17} modules.",
        "qr_dark_ratio": f"{v:.0%} of the data modules are dark.",
        "qr_run_rows": f"Same-coloured runs average {v:.2f} modules along rows.",
        "qr_run_cols": f"Same-coloured runs average {v:.2f} modules along columns.",
        "qr_solid_blocks": f"{v:.0%} of 2 × 2 blocks are one solid colour.",
        "qr_pattern_entropy": f"The variety of 2 × 2 patterns is {v:.2f} out of 4 bits.",
        "qr_density_spread": f"Dark-module density differs by {v:.1%} between regions.",
    }[feature]


class Explainer:
    def __init__(self, model, features: list[str]):
        self.features = features
        self._shap = shap.TreeExplainer(model)

    def values(self, frame: pd.DataFrame) -> np.ndarray:
        values = np.asarray(self._shap.shap_values(frame[self.features]))
        return values[..., 1] if values.ndim == 3 else values

    @property
    def base(self) -> float:
        return float(np.ravel(self._shap.expected_value)[-1])

    def reasons(self, row: dict[str, float], url: str) -> list[Reason]:
        impacts = self.values(pd.DataFrame([row]))[0]
        result = [Reason(f, LABELS[f], FAMILY_OF[f], row[f], float(i), describe(f, row[f], url))
                  for f, i in zip(self.features, impacts)]
        return sorted(result, key=lambda r: -abs(r.impact))


def suspicious_pieces(text_model: TextPatternModel, url: str, limit: int = 3) -> list[str]:
    """The longest stretches of characters that pushed the text score up the most."""
    text, weights = text_model.character_weights(url)
    if not len(weights) or weights.max() <= 0:
        return []
    strong, spans, start = weights > weights.max() * 0.3, [], None
    for i, flag in enumerate([*strong, False]):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            if i - start >= 3:
                spans.append((weights[start:i].sum(), text[start:i]))
            start = None
    return [s for _, s in sorted(spans, reverse=True)[:limit]]
