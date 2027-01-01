"""Work out what a QR code contains, and check the contents that are not web links.

The machine-learning model is trained on URLs only. Wi-Fi logins, UPI payment
requests, SMS and so on are judged by the written rules below, and the app says so.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from urllib.parse import parse_qs, unquote, urlsplit

LOW, MEDIUM, HIGH = "low", "medium", "high"
_ORDER = {LOW: 0, MEDIUM: 1, HIGH: 2}

_URL_IN_TEXT = re.compile(r"https?://[^\s<>\"']+", re.I)
_BARE_DOMAIN = re.compile(r"(?:[a-z0-9](?:[a-z0-9\-]*[a-z0-9])?\.)+[a-z]{2,24}(?::\d+)?(?:[/?#]\S*)?", re.I)
_URGENT = re.compile(r"\b(urgent|immediately|suspend|blocked|verify|refund|prize|winner|kyc|otp|expire|lottery|cashback)", re.I)

KIND_NAMES = {
    "url": "Web link", "wifi": "Wi-Fi login", "phone": "Phone number", "sms": "Text message",
    "email": "Email", "contact": "Contact card", "geo": "Map location", "upi": "UPI payment",
    "crypto": "Cryptocurrency payment", "calendar": "Calendar event", "script": "Script or embedded data",
    "app": "App link", "otp": "Authenticator secret", "text": "Plain text",
}


@dataclass
class Payload:
    raw: str
    kind: str
    details: dict[str, str] = field(default_factory=dict)
    risk: str | None = None              # rule-based level; None for plain URLs
    reasons: list[str] = field(default_factory=list)
    urls: list[str] = field(default_factory=list)  # links for the model to score

    @property
    def kind_name(self) -> str:
        return KIND_NAMES[self.kind]

    def _flag(self, level: str, reason: str) -> None:
        self.reasons.append(reason)
        if self.risk is None or _ORDER[level] > _ORDER[self.risk]:
            self.risk = level


def _wifi_fields(text: str) -> dict[str, str]:
    fields = {}
    for part in re.split(r"(?<!\\);", text[5:]):
        key, sep, value = part.partition(":")
        if sep:
            fields[key.strip().upper()] = re.sub(r"\\(.)", r"\1", value)
    return fields


def _parse_wifi(p: Payload) -> None:
    f = _wifi_fields(p.raw)
    security = (f.get("T") or "none").upper()
    p.details = {"Network": f.get("S", "(missing)"), "Security": security,
                 "Hidden network": "yes" if f.get("H", "").lower() == "true" else "no"}
    if security in ("NONE", "NOPASS"):
        p._flag(HIGH, "The network has no password, so others nearby can read or alter unprotected traffic.")
    elif security == "WEP":
        p._flag(HIGH, "The network uses WEP, an encryption method that can be broken in minutes.")
    else:
        p._flag(LOW, f"The network uses {security} encryption.")
    if f.get("H", "").lower() == "true":
        p._flag(MEDIUM, "The network is hidden, which is unusual for a public hotspot.")
    p._flag(LOW, "Join only if you trust whoever put up this code: the network owner can see which sites you visit.")


def _parse_upi(p: Payload) -> None:
    q = {k: v[0] for k, v in parse_qs(urlsplit(p.raw).query).items()}
    payee, amount, note = q.get("pa", ""), q.get("am", ""), q.get("tn", "")
    p.details = {"Pays to": payee or "(missing)", "Name shown": q.get("pn", "(not given)"),
                 "Amount": f"{q.get('cu', 'INR')} {amount}" if amount else "you enter it", "Note": note or "(none)"}
    p._flag(MEDIUM, "Scanning this starts a payment from your account. You never need to scan a code or enter a PIN to receive money.")
    if not re.fullmatch(r"[\w.\-]{2,}@[a-z][a-z0-9]+", payee, re.I):
        p._flag(HIGH, "The payee UPI ID is missing or malformed.")
    if amount:
        p._flag(MEDIUM, "The amount is already filled in. Check it before you approve.")
    if _URGENT.search(note):
        p._flag(HIGH, f"The payment note uses pressure or reward wording: “{note}”.")
    p._flag(LOW, "The displayed name is typed by whoever made the code. Trust only the name your UPI app shows.")


def _parse_message(p: Payload) -> None:
    raw = p.raw
    if p.kind == "email":
        parts = urlsplit(raw)
        q = parse_qs(parts.query)
        target, body = parts.path, " ".join(q.get("subject", []) + q.get("body", []))
        if raw.upper().startswith("MATMSG:"):
            f = dict(x.split(":", 1) for x in raw[7:].split(";") if ":" in x)
            target, body = f.get("TO", ""), f"{f.get('SUB', '')} {f.get('BODY', '')}".strip()
    else:
        rest = raw.split(":", 1)[1]
        target, _, body = rest.partition("?" if "?" in rest else ":")
        body = parse_qs(body).get("body", [""])[0] if "?" in rest else body
    p.details = {"To": unquote(target), "Message": body or "(none)"}
    p._flag(LOW, "Your phone will show the draft before anything is sent.")
    digits = re.sub(r"\D", "", target)
    if p.kind == "sms" and 3 <= len(digits) <= 6:
        p._flag(MEDIUM, "It writes to a short code, which may charge a premium rate or start a subscription.")
    if _URGENT.search(body):
        p._flag(MEDIUM, "The prepared message uses pressure or reward wording.")


def _parse_phone(p: Payload) -> None:
    number = p.raw.split(":", 1)[1]
    p.details = {"Number": number}
    decoded = unquote(number)
    if "*" in decoded or "#" in decoded:
        p._flag(HIGH, "This is a carrier or device code, not a normal number. Such codes can forward your calls or change settings.")
    elif re.match(r"\+?(1?900|0?900|190)", decoded):
        p._flag(HIGH, "The number starts with a premium-rate prefix.")
    else:
        p._flag(LOW, "This is an ordinary phone number. Your phone asks before calling.")


def parse_payload(raw: str) -> Payload:
    raw = raw.strip()
    low = raw.lower()
    p = Payload(raw=raw, kind="text")

    if low.startswith(("http://", "https://")) and not re.search(r"\s", raw):
        p.kind, p.urls = "url", [raw]
        return p
    if low.startswith(("javascript:", "data:", "vbscript:", "file:")):
        p.kind = "script"
        p._flag(HIGH, "It contains code or embedded data instead of a web address. Legitimate printed codes do not need this.")
    elif low.startswith("wifi:"):
        p.kind = "wifi"
        _parse_wifi(p)
    elif low.startswith("upi:"):
        p.kind = "upi"
        _parse_upi(p)
    elif low.startswith(("sms:", "smsto:", "mms:", "mmsto:")):
        p.kind = "sms"
        _parse_message(p)
    elif low.startswith(("mailto:", "matmsg:")):
        p.kind = "email"
        _parse_message(p)
    elif low.startswith("tel:"):
        p.kind = "phone"
        _parse_phone(p)
    elif low.startswith(("begin:vcard", "mecard:")):
        p.kind = "contact"
        p._flag(LOW, "This is a contact card. Nothing is saved until you confirm.")
    elif low.startswith("geo:"):
        p.kind = "geo"
        p._flag(LOW, "This opens a location in your map app.")
    elif low.startswith("otpauth"):
        p.kind = "otp"
        p._flag(MEDIUM, "This holds a two-factor login secret. Scan it only in your authenticator app, and only during a setup you started.")
    elif low.startswith("begin:vevent") or low.startswith("begin:vcalendar"):
        p.kind = "calendar"
        p._flag(LOW, "This adds a calendar event after you confirm.")
    elif re.match(r"(bitcoin|ethereum|litecoin|dogecoin|monero|solana|tron):", low):
        p.kind = "crypto"
        p._flag(HIGH, "This asks for a cryptocurrency payment, which cannot be reversed or refunded.")
    elif _BARE_DOMAIN.fullmatch(raw):
        p.kind, p.urls = "url", [raw]
        return p
    elif re.match(r"[a-z][a-z0-9+.\-]*://", low) or low.startswith(("intent:", "market:")):
        p.kind = "app"
        p._flag(MEDIUM, "This opens an app directly instead of a web page, so you cannot check the address first.")
    else:
        p._flag(LOW, "This is plain text. It cannot open anything by itself.")
        if _URGENT.search(raw):
            p._flag(MEDIUM, "The text uses pressure or reward wording that is common in scams.")

    p.urls = [u.rstrip(").,;") for u in _URL_IN_TEXT.findall(raw)]
    return p
