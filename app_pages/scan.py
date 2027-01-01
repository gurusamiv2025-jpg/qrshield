import html
import json

import altair as alt
import cv2
import numpy as np
import pandas as pd
import streamlit as st

from qrshield.detector import LinkResult, ScanResult
from qrshield.qr_features import EC_RECOVERY, error_level_of, version_of
from qrshield.qr_reader import ImageError
from qrshield.ui import ROOT, colors, get_detector

HEADLINE = {
    "safe": (st.success, ":material/check_circle:", "No warning signs found"),
    "suspicious": (st.warning, ":material/warning:", "Suspicious: check before you open it"),
    "malicious": (st.error, ":material/dangerous:", "Likely malicious: do not open it"),
}
BADGE = {"safe": ("green", ":material/check:"), "suspicious": ("orange", ":material/warning:"),
         "malicious": ("red", ":material/dangerous:")}
ADVICE = {
    "safe": "This lowers the risk but does not guarantee safety. Still check that the address is the one you expect.",
    "suspicious": "Confirm the source another way, such as typing the official address yourself.",
    "malicious": "Do not enter passwords, card details or an OTP. If the code was on a poster or a bill, tell the owner.",
}


def outlined(rgb: np.ndarray, results: list[ScanResult]) -> np.ndarray:
    picture = rgb.copy()
    for r in results:
        if r.corners is not None:
            cv2.polylines(picture, [r.corners.round().astype(np.int32)], True, (37, 125, 224),
                          max(2, round(max(picture.shape[:2]) / 150)))
    return picture


def matrix_image(matrix: np.ndarray) -> np.ndarray:
    framed = np.pad(~matrix, 2, constant_values=True)
    return np.kron(framed, np.ones((8, 8), dtype=bool)).astype(np.uint8) * 255


def highlighted(link: LinkResult) -> str:
    top = max((abs(w) for _, w in link.characters), default=0) or 1
    spans = []
    for char, weight in link.characters:
        rgb = "236,70,71" if weight > 0 else "37,125,224"
        spans.append(f'<span style="background:rgba({rgb},{min(abs(weight) / top, 1) * .55:.2f})">{html.escape(char)}</span>')
    return ('<div style="font-family:monospace;font-size:1.05rem;line-height:1.9;overflow-wrap:anywhere">'
            + "".join(spans) + "</div>")


def impact_chart(link: LinkResult, count: int = 10) -> alt.LayerChart:
    c = colors()
    rows = pd.DataFrame([{"Feature": r.label, "Impact": r.impact, "What was measured": r.text, "Family": r.family,
                          "Effect": "Raises risk" if r.impact > 0 else "Lowers risk"} for r in link.reasons[:count]])
    reach = rows["Impact"].abs().max() * 1.25 or 1
    base = alt.Chart(rows).encode(
        y=alt.Y("Feature:N", sort=None, title=None, axis=alt.Axis(labelLimit=220, ticks=False, domain=False)),
        x=alt.X("Impact:Q", title="Effect on the score (SHAP value, log-odds)", scale=alt.Scale(domain=[-reach, reach])),
        tooltip=["Feature", "Family", "What was measured", alt.Tooltip("Impact:Q", format="+.2f")])
    bars = base.mark_bar(size=16, cornerRadiusEnd=4).encode(
        color=alt.Color("Effect:N", scale=alt.Scale(domain=["Raises risk", "Lowers risk"], range=[c["red"], c["blue"]]),
                        legend=alt.Legend(orient="top", title=None)))
    up = base.transform_filter("datum.Impact > 0").mark_text(align="left", dx=5, color=c["ink"]).encode(
        text=alt.Text("Impact:Q", format="+.2f"))
    down = base.transform_filter("datum.Impact <= 0").mark_text(align="right", dx=-5, color=c["ink"]).encode(
        text=alt.Text("Impact:Q", format="+.2f"))
    return (bars + up + down).properties(height=34 * len(rows) + 60)


def as_report(result: ScanResult) -> str:
    return json.dumps({
        "content": result.payload.raw, "type": result.payload.kind_name, "verdict": result.verdict,
        "rule_reasons": result.payload.reasons, "details": result.payload.details,
        "links": [{"url": link.url, "model_score": round(link.score, 4), "model_verdict": link.model_verdict,
                   "final_verdict": link.verdict, "domain_rule": link.rule_text,
                   "reasons": [{"feature": r.feature, "value": round(float(r.value), 4), "impact": round(r.impact, 4),
                                "meaning": r.text} for r in link.reasons]} for link in result.links]},
        indent=2, ensure_ascii=False)


def show_reasons(title: str, reasons, color: str, icon: str) -> None:
    with st.container(border=True, height="stretch"):
        st.markdown(f":{color}[{icon}] **{title}**")
        for r in reasons:
            st.text(r.text)
        if not reasons:
            st.caption("Nothing significant.")


def percent(score: float) -> str:
    return "under 1%" if score < 0.01 else "over 99%" if score > 0.99 else f"{score:.0%}"


def show_link(link: LinkResult, key: str) -> None:
    if link.rule_text:
        changed = link.verdict != link.model_verdict
        st.info(f"{link.rule_text} " + (f"This changed the verdict from “{link.model_verdict}” to “{link.verdict}”." if changed
                                        else "The model reached the same verdict on its own."),
                title="Known domain", icon=":material/fact_check:")
    with st.container(horizontal=True):
        st.metric("Model risk score", percent(link.score), border=True,
                  help="The model's output on a scale from 0% to 100%. It is trained on half phishing and half "
                       "legitimate links, so it is not the real-life chance that this code is malicious.")
        for family, impact in link.family_impact.items():
            st.metric(family, f"{impact:+.2f}", border=True, help="Combined effect of this feature family. "
                      "Positive raises the risk score, negative lowers it.")

    raises = [r for r in link.reasons if r.impact > 0.05][:5]
    lowers = [r for r in link.reasons if r.impact < -0.05][:5]
    st.subheader("Why the model gave this score")
    left, right = st.columns(2)
    with left:
        show_reasons("Raised the risk", raises, "red", ":material/arrow_upward:")
    with right:
        show_reasons("Lowered the risk", lowers, "blue", ":material/arrow_downward:")

    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown("**Strongest features**")
        st.altair_chart(impact_chart(link), alt="Bar chart of the ten features with the largest effect on this score")
    with right:
        st.markdown("**Characters the text model reacted to**")
        st.html(highlighted(link))
        st.caption("Red characters raised the risk and blue lowered it. The start of the address (http, www) is not used here.")
    with st.expander("All 42 features"):
        st.dataframe(pd.DataFrame([{"Feature": r.label, "Family": r.family, "Value": float(r.value), "Effect": r.impact,
                                    "Meaning": r.text} for r in link.reasons]), hide_index=True, key=f"table-{key}",
                     column_config={"Value": st.column_config.NumberColumn(format="%.3f"),
                                    "Effect": st.column_config.NumberColumn(format="%+.3f")})


def show(result: ScanResult, key: str) -> None:
    alert, icon, title = HEADLINE[result.verdict]
    alert(ADVICE[result.verdict], title=title, icon=icon)
    left, right = st.columns([3, 1], gap="large")
    with left:
        with st.container(horizontal=True, vertical_alignment="center"):
            st.badge(result.payload.kind_name, color="gray", icon=":material/qr_code_2:")
            st.caption(f"Decided by {result.decided_by}")
        st.code(result.payload.raw, language=None, wrap_lines=True)
        if result.payload.details:
            st.table(pd.DataFrame(result.payload.details.items(), columns=["Field", "Content"]).set_index("Field"))
        for reason in result.payload.reasons:
            st.text("•  " + reason)
    with right:
        level = error_level_of(result.matrix)
        st.image(matrix_image(result.matrix), alt="Module grid of the QR code", width=170)
        st.caption(f"Version {version_of(result.matrix)}, error correction {level} "
                   f"(repairs up to {EC_RECOVERY[level]}). "
                   + ("Grid measured from your image." if result.matrix_measured else "Grid generated from the text."))
    for n, link in enumerate(result.links):
        if result.payload.kind != "url":
            color, badge_icon = BADGE[link.verdict]
            st.subheader("Link inside the message")
            st.badge(link.verdict.capitalize(), color=color, icon=badge_icon)
            st.code(link.url, language=None, wrap_lines=True)
        show_link(link, f"{key}-{n}")
    st.download_button("Download this report (JSON)", as_report(result), f"qr-report-{key}.json", "application/json",
                       icon=":material/download:", key=f"download-{key}")


st.title("Check a QR code before you open it")
st.caption("The code is read and analysed on this computer. The link inside is never opened.")

detector = get_detector()
source = st.segmented_control("Source", ["Upload an image", "Use the camera", "Type the content", "Try an example"],
                              default="Upload an image", required=True)
image_bytes = text = None
if source == "Upload an image":
    upload = st.file_uploader("Photo or screenshot of a QR code", type=["png", "jpg", "jpeg", "webp", "bmp"])
    image_bytes = upload.getvalue() if upload else None
elif source == "Use the camera":
    photo = st.camera_input("Hold the code steady and fill most of the frame")
    image_bytes = photo.getvalue() if photo else None
elif source == "Type the content":
    with st.form("typed", border=False):
        typed = st.text_input("Link or other QR content", placeholder="https://example.com/login")
        if st.form_submit_button("Check", type="primary", icon=":material/search:"):
            st.session_state.typed_content = typed
    text = st.session_state.get("typed_content")
else:
    index = json.loads((ROOT / "samples" / "index.json").read_text(encoding="utf-8"))
    names = {item["title"]: item["file"] for item in index}
    choice = st.selectbox("Example code", list(names))
    st.caption("The malicious examples are invented and use reserved addresses that lead nowhere.")
    image_bytes = (ROOT / "samples" / names[choice]).read_bytes()

try:
    if image_bytes:
        rgb, results = detector.scan_image(image_bytes)
        if not results:
            st.image(rgb, alt="The image you provided", width=300)
            st.warning("Try a sharper, closer photo with the whole code and its white border visible.",
                       title="No readable QR code found")
        else:
            with st.expander("Image that was read", expanded=False):
                st.image(outlined(rgb, results), alt="Your image with each detected QR code outlined", width=320)
            if len(results) == 1:
                show(results[0], "1")
            else:
                st.caption(f"{len(results)} codes found in this image.")
                for tab, (n, r) in zip(st.tabs([f"Code {n + 1}: {r.verdict}" for n, r in enumerate(results)]),
                                       enumerate(results)):
                    with tab:
                        show(r, str(n + 1))
    elif text and text.strip():
        show(detector.scan_text(text), "typed")
except (ImageError, ValueError) as problem:
    st.error(str(problem), title="This could not be checked")
