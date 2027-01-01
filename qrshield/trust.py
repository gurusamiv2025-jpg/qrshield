"""Domain knowledge the model cannot learn from the text of a URL.

The model sees `accounts.google.com/signin` and `accounts-google.example/signin`
as similar text. Who owns a domain is a fact to look up, so it lives here, in the
open, and is applied after the model. Every use is shown to the user together with
the model's own score, and reports/system.json measures its effect separately.
"""

from __future__ import annotations

import re

from .url_features import is_free_hosting, is_shortener, parse_url

# Only organisations that do not let the public publish pages on the same domain.
OFFICIAL = {
    "google.com": "Google", "google.co.in": "Google", "microsoft.com": "Microsoft", "live.com": "Microsoft",
    "microsoftonline.com": "Microsoft", "office.com": "Microsoft", "apple.com": "Apple", "icloud.com": "Apple",
    "amazon.com": "Amazon", "amazon.in": "Amazon", "amazon.co.uk": "Amazon", "flipkart.com": "Flipkart",
    "myntra.com": "Myntra", "paypal.com": "PayPal", "stripe.com": "Stripe", "visa.com": "Visa",
    "mastercard.com": "Mastercard", "netflix.com": "Netflix", "spotify.com": "Spotify", "adobe.com": "Adobe",
    "oracle.com": "Oracle", "ibm.com": "IBM", "intel.com": "Intel", "samsung.com": "Samsung", "hp.com": "HP",
    "dell.com": "Dell", "github.com": "GitHub", "python.org": "Python", "wikipedia.org": "Wikipedia",
    "sbi.co.in": "State Bank of India", "onlinesbi.sbi": "State Bank of India", "hdfcbank.com": "HDFC Bank",
    "icicibank.com": "ICICI Bank", "axisbank.com": "Axis Bank", "rbi.org.in": "Reserve Bank of India",
    "npci.org.in": "NPCI", "paytm.com": "Paytm", "phonepe.com": "PhonePe", "irctc.co.in": "IRCTC",
    "uidai.gov.in": "UIDAI (Aadhaar)", "incometax.gov.in": "Income Tax Department", "india.gov.in": "Government of India",
    "chase.com": "Chase", "bankofamerica.com": "Bank of America", "wellsfargo.com": "Wells Fargo",
    "hsbc.com": "HSBC", "barclays.co.uk": "Barclays", "dhl.com": "DHL", "fedex.com": "FedEx", "ups.com": "UPS",
    "usps.com": "USPS", "zomato.com": "Zomato", "swiggy.com": "Swiggy", "uber.com": "Uber",
}
# GitHub hosts public repositories, so only its own account pages count as official.
_GITHUB_PAGES = re.compile(r"^/(login|signup|settings|about|features|pricing)?/?$")

PLATFORMS = {
    "facebook.com": "Facebook", "instagram.com": "Instagram", "youtube.com": "YouTube", "youtu.be": "YouTube",
    "twitter.com": "X", "x.com": "X", "linkedin.com": "LinkedIn", "wa.me": "WhatsApp", "whatsapp.com": "WhatsApp",
    "t.me": "Telegram", "linktr.ee": "Linktree", "github.com": "GitHub", "medium.com": "Medium",
    "tumblr.com": "Tumblr", "reddit.com": "Reddit", "pinterest.com": "Pinterest",
}
_REDIRECT = re.compile(r"(?:^|&)[^=&]{1,24}=(?:https?(?::|%3a)|%2f%2f|//)", re.I)


def assess(url: str) -> dict | None:
    """Return {"rule", "text"} when a fact about the domain should adjust the verdict."""
    p = parse_url(url)
    if is_shortener(p):
        return {"rule": "hidden_destination",
                "text": f"{p.registered_domain} is a link shortener. The real destination is hidden, so this code cannot be judged from its address."}
    if p.has_userinfo or p.port not in (None, 80, 443) or _REDIRECT.search(p.query):
        return None
    if is_free_hosting(p):
        return None
    domain = next((d for d in (p.registered_domain, p.host) if d in OFFICIAL), None)
    if domain and p.scheme == "https" and (domain != "github.com" or _GITHUB_PAGES.match(p.path)):
        return {"rule": "official_domain", "text": f"{domain} is an official {OFFICIAL[domain]} domain, reached over HTTPS."}
    if p.registered_domain in PLATFORMS:
        return {"rule": "user_content",
                "text": f"The link really goes to {PLATFORMS[p.registered_domain]}, but anyone can post there. Judge the person or page, not the site."}
    return None


def apply_rule(verdict: str, rule: str | None) -> str:
    if rule == "official_domain":
        return "safe"
    if rule == "hidden_destination":
        return "suspicious"
    if rule == "user_content" and verdict == "malicious":
        return "suspicious"
    return verdict
