import streamlit as st

from qrshield.ui import get_detector

d = get_detector()
st.title("How it works")
st.graphviz_chart("""digraph {
  rankdir=LR; bgcolor="transparent"; node [shape=box, style="rounded,filled", fillcolor="#eef4fc", color="#257de0", fontcolor="#191919", fontname="sans-serif", fontsize=11];
  edge [color="#8a8a8a"];
  A [label="Image or photo"]; B [label="Find and decode\\nQR code"]; C [label="Identify content"];
  R [label="Written rules\\nWi-Fi, UPI, SMS, ..."]; U [label="URL structure\\n34 features"]; Q [label="QR image\\n7 features"]; T [label="Text patterns\\n1 score"];
  M [label="Hybrid model\\n(%s)"]; S [label="SHAP\\nexplanation"]; D [label="Domain rules"]; V [label="Verdict\\nand reasons"];
  A->B->C; C->R [label=" not a link", fontsize=9, fontcolor="#8a8a8a"]; C->U; C->T; B->Q; U->M; Q->M; T->M; M->D->V; M->S->V; R->V;
}""" % d.model_name)

left, right = st.columns(2, gap="large")
with left:
    st.subheader("Three feature families")
    st.markdown("""
- **URL structure:** 34 measurements such as length, subdomains, brand misuse and free hosting.
- **Text patterns:** a second model reads the link in pieces of 3 to 5 characters and gives one score.
- **QR image:** 7 measurements of the module grid, such as its size and dark share.
""")
    st.subheader("Verdict levels")
    st.markdown(f"""
| Risk score | Verdict |
|---|---|
| below {d.thresholds['suspicious']:.0%} | No warning signs found |
| {d.thresholds['suspicious']:.0%} to {d.thresholds['malicious']:.0%} | Suspicious |
| {d.thresholds['malicious']:.0%} and above | Likely malicious |
""")
    st.caption("Chosen by cross-validation so that at most 3% of legitimate links are called malicious and at most 5% of phishing links get no warning.")
with right:
    st.subheader("Limits to know about")
    st.markdown("""
- The training links are from May 2020. Newer attack styles can be missed, so retrain with recent data before real use.
- Only the address is judged. A hacked page on a normal-looking site can pass.
- A shortened link hides its destination, so it is always marked suspicious.
- Content other than links is judged by written rules. Those have not been measured on a dataset.
- A sticker placed over a genuine code cannot be seen from the image. Check for one by touch.
""")
