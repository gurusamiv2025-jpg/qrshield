# Explainable AI-Based Detection of Malicious QR Codes Using Hybrid Feature Analysis

## Abstract

A QR code hides its content from the person who scans it, and attackers use this to spread phishing links. This project
reads a QR code from an image and classifies its link with a hybrid of URL structure, text-pattern and QR image features,
using XGBoost. SHAP explains every decision. On 2,249 real links from unseen domains the model reaches 92.1% accuracy and
a ROC AUC of 0.979. A deletion test confirms that the explanations reflect what the model uses. The system runs as a web app.

## 1. Problem and objectives

People cannot read a QR code by eye, and most scanners show little or no warning. Existing detectors often return only a
label. The objectives are to:

1. decode QR codes from real images, including tilted, blurred and dim ones;
2. detect malicious links with features from more than one source;
3. explain each decision in plain language, and test whether the explanations are correct;
4. measure performance in a way that predicts behaviour on new sites.

## 2. System design

```
image -> decode QR -> identify content --(not a link)--> written rules -----------------+
             |              |                                                           |
             |              +-> URL structure (34) --+                                  v
             |              +-> text patterns (1)  --+-> XGBoost -> domain rules -> verdict + reasons
             +----------------> QR image (7)       --+      |                           ^
                                                            +-> SHAP explanation -------+
```

| Module | Method |
|---|---|
| Decoding | OpenCV detector, retried with padding, scaling, smoothing, thresholding, contrast and inversion |
| URL structure | Length, entropy, subdomains, brand misuse and look-alikes, free hosting, sensitive words and others |
| QR image | Version, dark share, run lengths, solid blocks, pattern variety, density balance, from the module grid |
| Text patterns | TF-IDF of 3 to 5 character pieces with logistic regression; its log-odds become one feature |
| Classifier | XGBoost, compared with LightGBM, random forest and logistic regression |
| Explanation | SHAP TreeExplainer, plus character-level weights from the text model |

## 3. Data

The Hannousse and Yahiouche dataset has 11,430 URLs, half phishing. After removing 188 duplicate or conflicting entries,
11,242 URLs from 6,619 domains remain. A QR code is generated for each URL. Its error-correction level is chosen by a hash,
so it carries no information about the label.

Two sources of misleading results were found and handled:

- **Repeated sites.** The published train and test files share 577 hosts. A model can then recognise a site rather than
  learn what phishing looks like. Here all splits are made by domain.
- **The `www.` shortcut.** `www.` appears in 67% of legitimate and 21% of phishing URLs because of how they were collected.
  It is removed before features are computed.

## 4. Experiments

20% of the data was held out for the final test. Everything else used 5-fold cross-validation on the remaining 80%.
Values are mean ± standard deviation.

### 4.1 Models

| Model | Accuracy | F1 | ROC AUC |
|---|---|---|---|
| Logistic regression | 0.900 ± 0.025 | 0.898 ± 0.023 | 0.962 ± 0.015 |
| Random forest | 0.913 ± 0.029 | 0.913 ± 0.026 | 0.967 ± 0.015 |
| **XGBoost** | 0.912 ± 0.030 | 0.912 ± 0.027 | **0.970 ± 0.015** |
| LightGBM | 0.912 ± 0.030 | 0.912 ± 0.027 | 0.969 ± 0.016 |

XGBoost has the highest AUC, but the gaps between models are smaller than the spread between folds.

### 4.2 Feature families

| Features | Accuracy | ROC AUC |
|---|---|---|
| QR image only | 0.581 ± 0.018 | 0.622 ± 0.018 |
| URL structure only | 0.851 ± 0.026 | 0.930 ± 0.023 |
| Text patterns only | 0.875 ± 0.027 | 0.946 ± 0.016 |
| URL + QR | 0.849 ± 0.027 | 0.929 ± 0.022 |
| URL + text | 0.916 ± 0.030 | 0.970 ± 0.015 |
| All three (hybrid) | 0.912 ± 0.030 | 0.970 ± 0.015 |

Joining URL structure with text patterns clearly helps. **QR image features add nothing measurable.** The module pattern
is computed from the text by a fixed standard, so it holds no information that the text lacks. Alone it scores slightly
above chance, mostly because longer links need larger codes. This is a finding of the project and should be reported as one.

### 4.3 Effect of the split

| Split | Accuracy | ROC AUC |
|---|---|---|
| Random | 0.940 ± 0.007 | 0.984 ± 0.003 |
| By domain | 0.912 ± 0.030 | 0.970 ± 0.015 |

A random split overstates accuracy by about 3 points. Keep this in mind when comparing with papers that use one.

### 4.4 Final test

| Accuracy | Precision | Recall | F1 | False positive rate | ROC AUC |
|---|---|---|---|---|---|
| 0.921 | 0.912 | 0.929 | 0.920 | 0.087 | 0.979 |

95% intervals, resampling whole domains: accuracy 0.882 to 0.948, F1 0.852 to 0.956, AUC 0.960 to 0.990.

### 4.5 Three verdicts and domain rules

The app uses two thresholds (0.32 and 0.89) chosen by cross-validation. The model cannot know who owns a domain: it scores
`accounts.google.com/signin` at 0.99. A short, visible list of official domains, social platforms and link shorteners
therefore adjusts the verdict afterwards. The app always shows the model's own score as well.

| | Model only | With domain rules |
|---|---|---|
| Legitimate links called malicious | 1.6% | 0.8% |
| Legitimate links flagged at all | 12.0% | 10.8% |
| Phishing links given no warning | 4.5% | 4.5% |

The list was written after looking at some of the model's errors, including errors on the test set. The right-hand column
is therefore slightly optimistic. The figures in 4.4 are for the model alone and are not affected.

### 4.6 Are the explanations correct?

- **Additivity:** base value plus SHAP values equals the model output, with a largest gap of 0.0003 log-odds.
- **Deletion test:** in 1,027 detected phishing links, features were reset to a typical legitimate value.

| Features reset | Highest SHAP first | Random order |
|---|---|---|
| 0 | 0.957 | 0.957 |
| 1 | 0.302 | 0.937 |
| 3 | 0.086 | 0.899 |
| 5 | 0.046 | 0.864 |

The text-pattern score is the strongest single feature. It is itself a model, so the app also shows which characters drove it.

### 4.7 Damaged images

300 test codes were rotated, tilted, blurred, made noisy, dimmed or heavily compressed. At least 99% were decoded in every
condition, and at least 98% of the decoded codes kept the same verdict. The damage was artificial; real photos were not tested.

## 5. Limitations

- The URLs date from May 2020. Phishing changes, so real use needs recent data and regular retraining.
- Half the training data is phishing, far more than in real life. The score is a ranking of risk, not a real-life probability.
- Only the address is analysed. A hacked page on a normal-looking site can pass.
- Link shorteners hide the destination, so they are always marked suspicious.
- The rules for Wi-Fi, UPI, SMS and other content follow common safety advice and were not measured on a dataset.
- A sticker placed over a genuine code cannot be recognised from the image.

## 6. Future work

Recent and Indian phishing data; safe expansion of short links in a sandbox; domain age and certificate checks;
an Android version; a user study of whether the explanations help people decide.

## 7. Likely viva questions

**Why is it called hybrid if QR image features do not help?** It joins three feature families, and two of them
complement each other. The ablation was done to test each family, and it showed that the third adds nothing on this task.

**Why not feed the QR image to a CNN?** The image is a fixed encoding of the text. A CNN would have to rediscover the
decoding step, while decoding gives the exact text directly.

**Why is accuracy lower than the 95% or more in some papers?** The test uses only unseen domains and only the URL. With a
random split the same model reaches 94.0%.

**What does a SHAP value mean here?** It is how far one feature moved this prediction from the average, in log-odds.
All values and the average add up to the output.

**What is data leakage, and how was it avoided?** It is test information reaching training. Splits are by domain, the text
score is produced out of fold, and the error-correction level is independent of the label.

**Why is a false negative worse than a false positive?** A missed phishing link can cost money or an account, while a false
alarm costs a moment of checking. The middle “suspicious” level exists for uncertain cases.

## References

1. A. Hannousse, S. Yahiouche, “Towards benchmark datasets for machine learning based website phishing detection: An
   experimental study”, *Engineering Applications of Artificial Intelligence*, vol. 104, 2021. arXiv:2010.12847.
2. F. Trad, A. Chehab, “Detecting Quishing Attacks with Machine Learning Techniques Through QR Code Analysis”, 2025. arXiv:2505.03451.
3. S. Lundberg, S.-I. Lee, “A Unified Approach to Interpreting Model Predictions”, *NeurIPS*, 2017.
4. T. Chen, C. Guestrin, “XGBoost: A Scalable Tree Boosting System”, *KDD*, 2016.
5. ISO/IEC 18004, QR Code bar code symbology specification.
