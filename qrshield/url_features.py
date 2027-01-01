"""Family 1: lexical and host features computed from the decoded URL.

Everything here is computed offline from the text of the URL. The link is never
opened, so scanning a malicious code cannot trigger it.

`www.` is removed before any feature is computed. In the training data it occurs
in 67% of legitimate and 21% of phishing URLs, which reflects how the URLs were
collected, not how dangerous they are. A model that sees it learns that shortcut.
"""

from __future__ import annotations

import ipaddress
import math
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from urllib.parse import urlsplit

SHORTENERS = {
    "bit.ly", "tinyurl.com", "goo.gl", "t.co", "ow.ly", "is.gd", "buff.ly", "adf.ly",
    "cutt.ly", "rb.gy", "rebrand.ly", "shorturl.at", "tiny.cc", "t.ly", "v.gd", "bit.do",
    "s.id", "qrco.de", "lnkd.in", "soo.gd", "x.co", "tr.im", "cli.gs", "u.to", "shorte.st",
}

# Services where anyone can publish a page, so the domain says little about the author.
FREE_HOSTING = {
    "000webhostapp.com", "weebly.com", "wixsite.com", "blogspot.com", "wordpress.com",
    "github.io", "netlify.app", "vercel.app", "web.app", "firebaseapp.com", "herokuapp.com",
    "codesandbox.io", "glitch.me", "pages.dev", "workers.dev", "ngrok.io", "sites.google.com",
    "docs.google.com", "forms.gle", "forms.office.com", "drive.google.com", "godaddysites.com",
    "webflow.io", "strikingly.com", "yolasite.com", "umbler.net", "azurewebsites.net",
}

SUSPICIOUS_TLDS = {
    "tk", "ml", "ga", "cf", "gq", "xyz", "top", "club", "work", "live", "icu", "buzz", "cam",
    "rest", "click", "link", "surf", "online", "site", "website", "space", "fun", "monster",
    "cyou", "cfd", "sbs", "quest", "zip", "mov", "bid", "loan", "men", "win", "vip", "shop",
}

SENSITIVE_WORDS = (
    "login", "log-in", "signin", "sign-in", "logon", "verify", "verification", "secure",
    "account", "update", "confirm", "password", "passwd", "credential", "banking", "wallet",
    "billing", "payment", "invoice", "suspend", "unlock", "recover", "webscr", "authenticate",
    "validate", "refund", "reward", "bonus", "kyc", "otp",
)

BRANDS = (
    "paypal", "apple", "icloud", "appleid", "microsoft", "office365", "outlook", "google",
    "gmail", "facebook", "instagram", "whatsapp", "netflix", "amazon", "ebay", "linkedin",
    "twitter", "dropbox", "adobe", "chase", "wellsfargo", "citibank", "hsbc", "barclays",
    "santander", "dhl", "fedex", "usps", "coinbase", "binance", "blockchain", "steam",
    "sbi", "onlinesbi", "hdfcbank", "icicibank", "axisbank", "paytm", "phonepe", "flipkart",
    "irctc", "aadhaar", "yahoo", "alibaba", "spotify", "telegram", "metamask", "runescape",
)
# Short names collide with ordinary words, so they must match a whole token.
_WHOLE_TOKEN_BRANDS = {b for b in BRANDS if len(b) <= 5}

# Extra domains that brands own under a different name.
BRAND_OWNED = {
    "sbi": {"onlinesbi.sbi", "sbi.co.in", "onlinesbi.com"}, "apple": {"icloud.com"},
    "google": {"withgoogle.com", "googleapis.com", "googleusercontent.com", "youtube.com"},
    "amazon": {"amazonaws.com"}, "microsoft": {"live.com", "office.com", "microsoftonline.com"},
}

MULTI_PART_SUFFIXES = {
    f"{second}.{cc}"
    for cc in ("uk", "in", "au", "nz", "za", "br", "jp", "kr", "cn", "tr", "mx", "ar", "sg", "my",
               "id", "th", "il", "pk", "bd", "lk", "ng", "ke", "eg", "sa", "ae", "hk", "tw", "ua",
               "pl", "ru", "ir", "vn", "ph", "np", "pe", "co", "ve", "ec")
    for second in ("co", "com", "org", "net", "gov", "ac", "edu", "gob", "nic", "res", "ne", "or", "go")
}

RISKY_EXTENSIONS = (".apk", ".exe", ".scr", ".bat", ".msi", ".js", ".vbs", ".jar", ".dmg",
                    ".zip", ".rar", ".iso", ".cmd", ".ps1")
_COMMON_TLD_TOKENS = {"com", "net", "org", "edu", "gov", "co"}
_LOOKALIKE = str.maketrans({"0": "o", "1": "l", "3": "e", "4": "a", "5": "s", "7": "t", "8": "b", "$": "s", "@": "a"})
_SCHEME = re.compile(r"^[a-z][a-z0-9+.\-]*://", re.I)


@dataclass(frozen=True)
class ParsedURL:
    scheme: str
    host: str          # lower case, without "www." or port
    port: int | None
    path: str
    query: str
    fragment: str
    has_userinfo: bool
    is_ip: bool
    registered_domain: str
    subdomain: str
    tld: str


def _is_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host.strip("[]"))
        return True
    except ValueError:
        # Browsers also accept addresses written as one integer or in hexadecimal.
        return bool(re.fullmatch(r"\d{8,10}|0x[0-9a-f]{6,8}", host))


def parse_url(url: str) -> ParsedURL:
    """Split a URL without raising on malformed input."""
    url = url.strip()
    if not _SCHEME.match(url):
        url = "http://" + url
    try:
        parts = urlsplit(url)
        netloc, scheme, path, query, fragment = (
            parts.netloc, parts.scheme, parts.path, parts.query, parts.fragment)
    except ValueError:  # for example an unbalanced "[" in the host
        scheme, rest = url.split("://", 1)
        netloc, _, path = rest.partition("/")
        path, query, fragment = "/" + path, "", ""

    userinfo, at, hostport = netloc.rpartition("@")
    match = re.fullmatch(r"(\[.*\]|[^:]*)(?::(\d*))?", hostport)
    host = (match.group(1) if match else hostport).lower().rstrip(".")
    port = int(match.group(2)) if match and match.group(2) else None
    if host.startswith("www."):
        host = host[4:]

    is_ip = _is_ip(host)
    if is_ip:
        registered, subdomain, tld = host, "", ""
    else:
        labels = host.split(".")
        keep = 3 if ".".join(labels[-2:]) in MULTI_PART_SUFFIXES else 2
        registered = ".".join(labels[-keep:])
        subdomain = ".".join(labels[:-keep])
        tld = labels[-1] if len(labels) > 1 else ""
    return ParsedURL(scheme.lower(), host, port, path, query, fragment, bool(at), is_ip,
                     registered, subdomain, tld)


def normalised_text(url: str) -> str:
    """URL text for the character n-gram model: no scheme, no `www.`, lower case."""
    text = _SCHEME.sub("", url.strip()).lower()
    return text[4:] if text.startswith("www.") else text


def entropy(text: str) -> float:
    if not text:
        return 0.0
    n = len(text)
    return sum(-c / n * math.log2(c / n) for c in Counter(text).values())


def _tokens(text: str) -> list[str]:
    return [t for t in re.split(r"[^a-z0-9]+", text.lower()) if t]


def _owns_brand(registered: str, brand: str) -> bool:
    """True when the registered name is the brand itself, e.g. paypal.com or paypal.co.uk."""
    return registered.split(".")[0] == brand or registered in BRAND_OWNED.get(brand, ())


def find_brand_misuse(p: ParsedURL) -> str | None:
    """A well-known brand appears in the host although the brand does not own the domain."""
    if p.is_ip or any(_owns_brand(p.registered_domain, b) for b in BRANDS):
        return None
    tokens = set(_tokens(p.host))
    for brand in BRANDS:
        hit = brand in tokens if brand in _WHOLE_TOKEN_BRANDS else any(brand in t for t in tokens)
        if hit:
            return brand
    return None


@lru_cache(maxsize=65536)
def _within_one_edit(a: str, b: str) -> bool:
    if abs(len(a) - len(b)) > 1:
        return False
    i = 0
    while i < min(len(a), len(b)) and a[i] == b[i]:
        i += 1
    if len(a) == len(b):
        return a[i + 1:] == b[i + 1:]
    return a[i + 1:] == b[i:] if len(a) > len(b) else a[i:] == b[i + 1:]


def find_lookalike(p: ParsedURL) -> str | None:
    """A host token that imitates a brand by a swapped digit or one edit (paypa1, arnazon)."""
    if p.is_ip or any(_owns_brand(p.registered_domain, b) for b in BRANDS):
        return None
    for token in _tokens(p.host):
        plain = token.translate(_LOOKALIKE).replace("rn", "m").replace("vv", "w")
        for brand in BRANDS:
            if len(brand) < 6 or brand in token:
                continue
            if plain == brand or _within_one_edit(token, brand):
                return brand
    return None


def is_shortener(p: ParsedURL) -> bool:
    return p.registered_domain in SHORTENERS or p.host in SHORTENERS


def is_free_hosting(p: ParsedURL) -> bool:
    return any(p.host == h or p.host.endswith("." + h) for h in FREE_HOSTING)


def sensitive_words(url: str) -> list[str]:
    text = normalised_text(url)
    return [w for w in SENSITIVE_WORDS if w in text]


def extract_url_features(url: str) -> dict[str, float]:
    p = parse_url(url)
    text = normalised_text(url)
    host_tokens, path_tokens = _tokens(p.host), _tokens(p.path)
    sub_tokens = _tokens(p.subdomain)
    letters_digits = sum(c.isalnum() for c in text) or 1
    name = p.registered_domain.split(".")[0]

    return {
        "url_length": len(text),
        "host_length": len(p.host),
        "path_length": len(p.path),
        "query_length": len(p.query),
        "subdomain_count": 0 if not p.subdomain else p.subdomain.count(".") + 1,
        "path_depth": len([s for s in p.path.split("/") if s]),
        "param_count": len([s for s in p.query.split("&") if s]),
        "host_hyphens": p.host.count("-"),
        "path_hyphens": p.path.count("-"),
        "special_chars": sum(text.count(c) for c in "%=&_~$!*,;+"),
        "digit_ratio": sum(c.isdigit() for c in text) / letters_digits,
        "host_digits": sum(c.isdigit() for c in p.host),
        "host_entropy": entropy(p.host),
        "path_entropy": entropy(p.path),
        "domain_name_length": len(name),
        "domain_vowel_ratio": sum(c in "aeiou" for c in name) / max(len(name), 1),
        "longest_host_word": max(map(len, host_tokens), default=0),
        "longest_path_word": max(map(len, path_tokens), default=0),
        "uses_https": float(p.scheme == "https"),
        "ip_as_host": float(p.is_ip),
        "custom_port": float(p.port not in (None, 80, 443)),
        "at_symbol": float(p.has_userinfo or "@" in p.path),
        "punycode": float("xn--" in p.host),
        "double_slash_path": float("//" in p.path),
        "shortener": float(is_shortener(p)),
        "free_hosting": float(is_free_hosting(p)),
        "suspicious_tld": float(p.tld in SUSPICIOUS_TLDS),
        "tld_in_subdomain": float(any(t in _COMMON_TLD_TOKENS for t in sub_tokens)),
        "domain_in_path": float(bool(re.search(r"\b(www\.|[a-z0-9-]+\.(com|net|org)\b)", p.path.lower()))),
        "sensitive_words": len(sensitive_words(url)),
        "brand_misuse": float(find_brand_misuse(p) is not None),
        "brand_lookalike": float(find_lookalike(p) is not None),
        "risky_file": float(p.path.lower().endswith(RISKY_EXTENSIONS)),
        "server_script": float(bool(re.search(r"\.(php|asp|aspx|jsp|cgi)\b", p.path.lower()))),
    }


URL_FEATURES = list(extract_url_features("https://example.com/"))
