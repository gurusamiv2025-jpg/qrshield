"""Create the example QR codes. Malicious ones are invented and use reserved names.

    python scripts/make_samples.py
"""

import json
from pathlib import Path

import segno

OUT = Path(__file__).resolve().parents[1] / "samples"
SAMPLES = [
    ("Wikipedia article", "wikipedia.png", "https://en.wikipedia.org/wiki/QR_code"),
    ("Railway ticket site", "railway.png", "https://www.irctc.co.in/nget/train-search"),
    ("Fake PayPal login", "fake_paypal.png", "http://paypal.com.account-verify.secure-login.example/webscr.php?cmd=login"),
    ("Fake bank KYC update", "fake_kyc.png", "http://192.0.2.10/sbi/kyc-update.php"),
    ("Look-alike brand name", "lookalike.png", "https://secure-paypa1.example/login"),
    ("Shortened link", "shortened.png", "https://bit.ly/example"),
    ("Official login page", "official_login.png", "https://accounts.google.com/signin"),
    ("UPI refund scam", "upi_scam.png", "upi://pay?pa=refund.desk@examplebank&pn=Refund%20Desk&am=4999&cu=INR&tn=Claim%20refund%20immediately"),
    ("Open Wi-Fi network", "wifi_open.png", "WIFI:T:nopass;S:Free_Airport_WiFi;;"),
    ("Protected Wi-Fi network", "wifi_wpa.png", "WIFI:T:WPA;S:CafeGuest;P:coffee-and-cake;;"),
    ("SMS with a link", "sms_link.png", "SMSTO:+10000000000:Parcel held. Verify now http://dhl-parcel.verify-address.example/login.php"),
]

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for _, name, content in SAMPLES:
        segno.make(content, error="m", micro=False).save(str(OUT / name), scale=8, border=4)
    (OUT / "index.json").write_text(json.dumps([{"title": t, "file": f, "content": c} for t, f, c in SAMPLES], indent=2), encoding="utf-8")
    print(f"{len(SAMPLES)} example codes written to {OUT.name}/")
