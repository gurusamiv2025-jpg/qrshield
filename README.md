# QRShield: Explainable AI-Based Detection of Malicious QR Codes Using Hybrid Feature Analysis

QRShield reads a QR code, decides whether its content is dangerous, and shows the reasons. It never opens a link by itself.
It is a web app that runs on your own computer.

## Run it

Needs Python 3.12 or newer. Run these one at a time:

```powershell
git clone https://github.com/gurusamiv2025-jpg/qrshield.git
```

```powershell
cd qrshield
```

```powershell
python -m pip install -r requirements.txt
```

```powershell
python -m streamlit run app.py
```

The browser opens at http://localhost:8501. The trained model is included, so no training is needed first.

## What it does

- Reads codes from an uploaded image or the camera, or checks typed content. Several codes in one picture work too.
- Scores web links with a hybrid model: 34 URL features, 7 QR image features and 1 text-pattern score.
- Explains each score with SHAP: written reasons, a chart, and the characters that raised the risk.
- Checks Wi-Fi, UPI, SMS, phone, email and other content with written rules.
- Saves the result as a JSON report.

## Results

Tested on 2,249 real links from domains that were not used in training:

| Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|
| 92.1% | 91.2% | 92.9% | 92.0% | 0.979 |

[docs/PROJECT_REPORT.md](docs/PROJECT_REPORT.md) has the method, all experiments, the limits and likely viva questions.

## Repeat the experiments

```powershell
python scripts/prepare_data.py
```

```powershell
python scripts/train.py
```

```powershell
python scripts/evaluate_explanations.py
```

```powershell
python scripts/evaluate_system.py
```

```powershell
python -m pytest -q
```

On a 32-thread PC each takes under a minute.

## Files

| Path | Purpose |
|---|---|
| `app.py`, `app_pages/` | Web app |
| `qrshield/qr_reader.py` | Finds and decodes QR codes in images |
| `qrshield/url_features.py` | URL structure features |
| `qrshield/qr_features.py` | QR image features |
| `qrshield/hybrid.py` | Text-pattern model and joining of the families |
| `qrshield/explain.py` | SHAP explanations and their wording |
| `qrshield/trust.py` | Known-domain rules applied after the model |
| `qrshield/payload.py` | Rules for Wi-Fi, UPI, SMS and other content |
| `qrshield/detector.py` | The whole pipeline |
| `scripts/` | Data preparation, training, evaluation, example codes |
| `reports/` | Measured results, as shown in the app |
| `tests/` | Automated tests |

## Data

Hannousse, A. and Yahiouche, S. (2021), *Web page phishing detection*, Mendeley Data, V3, doi:10.17632/c2gw7fy2j4.3,
licence CC BY 4.0. Downloaded from the Hugging Face copy `pirocheto/phishing-url`. Only the URL and label are used;
QR codes are generated from the URLs.

`data/raw` contains real phishing addresses. Do not open them.
