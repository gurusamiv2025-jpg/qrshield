import altair as alt
import pandas as pd
import streamlit as st

from qrshield.ui import colors, report

m, x, s, c = report("metrics.json"), report("explanations.json"), report("system.json"), colors()
FAMILY = alt.Scale(domain=["URL structure", "Text patterns", "QR image"], range=[c["blue"], c["orange"], c["aqua"]])


def dots(scores: dict, metric: str, title: str, highlight: str) -> alt.LayerChart:
    rows = pd.DataFrame([{"Name": n, "Mean": v[metric]["mean"], "Low": v[metric]["mean"] - v[metric]["std"],
                          "High": min(1, v[metric]["mean"] + v[metric]["std"]), "Used": n == highlight}
                         for n, v in scores.items()]).sort_values("Mean", ascending=False)
    base = alt.Chart(rows).encode(y=alt.Y("Name:N", sort=None, title=None, axis=alt.Axis(labelLimit=220, ticks=False)))
    ink = alt.condition("datum.Used", alt.value(c["blue"]), alt.value(c["muted"]))
    lines = base.mark_rule(strokeWidth=2).encode(x=alt.X("Low:Q", title=title, scale=alt.Scale(zero=False)), x2="High:Q", color=ink)
    points = base.mark_circle(size=110, opacity=1).encode(
        x="Mean:Q", color=ink, tooltip=["Name", alt.Tooltip("Mean:Q", format=".4f"), alt.Tooltip("Low:Q", format=".4f"),
                                        alt.Tooltip("High:Q", format=".4f")])
    labels = base.mark_text(dy=-13, color=c["ink"]).encode(x="Mean:Q", text=alt.Text("Mean:Q", format=".3f"))
    return (lines + points + labels).properties(height=46 * len(rows) + 50)


st.title("Model results")
t, ci, data = m["test"], m["test_interval"], m["data"]
st.caption(f"{data['rows']:,} real links from {data['domains']:,} domains. All results below are on domains the model never "
           f"saw in training. Final test: {data['test_rows']:,} links.")
with st.container(horizontal=True):
    st.metric("Accuracy", f"{t['accuracy']:.1%}", border=True, help=f"95% interval {ci['accuracy'][0]:.1%} to {ci['accuracy'][1]:.1%}")
    st.metric("Precision", f"{t['precision']:.1%}", border=True)
    st.metric("Recall", f"{t['recall']:.1%}", border=True)
    st.metric("F1 score", f"{t['f1']:.1%}", border=True, help=f"95% interval {ci['f1'][0]:.1%} to {ci['f1'][1]:.1%}")
    st.metric("ROC AUC", f"{t['roc_auc']:.3f}", border=True, help=f"95% interval {ci['roc_auc'][0]:.3f} to {ci['roc_auc'][1]:.3f}")

left, right = st.columns(2, gap="large")
with left:
    st.subheader("Which model")
    st.altair_chart(dots(m["model_comparison"], "roc_auc", "ROC AUC (mean ± 1 SD over 5 folds)", m["best_model"]),
                    alt="ROC AUC of four models")
    st.caption(f"{m['best_model']} is used. The differences are smaller than the spread between folds.")
with right:
    st.subheader("What each feature family adds")
    st.altair_chart(dots(m["ablation"], "roc_auc", "ROC AUC (mean ± 1 SD over 5 folds)", "All three (hybrid)"),
                    alt="ROC AUC for each combination of feature families")
    st.caption("Joining URL structure with text patterns helps. The QR image family adds nothing measurable, because the "
               "pattern of a QR code is determined by the text it holds.")

left, right = st.columns(2, gap="large")
with left:
    st.subheader("Verdicts on the test links")
    order = ["safe", "suspicious", "malicious"]
    stage = s["rules"]["system"]
    st.table(pd.DataFrame({"Legitimate": [stage["legitimate"].get(k, 0) for k in order],
                           "Phishing": [stage["phishing"].get(k, 0) for k in order]},
                          index=["No warning", "Suspicious", "Likely malicious"]))
    st.caption(f"{stage['legitimate_called_malicious']:.1%} of legitimate links are called malicious "
               f"({s['rules']['model']['legitimate_called_malicious']:.1%} before the domain rules). "
               f"{stage['phishing_called_safe']:.1%} of phishing links get no warning.")
with right:
    st.subheader("Reading damaged images")
    rows = pd.DataFrame(s["robustness"]).rename(columns={"condition": "Image", "decoded": "Decoded", "same_verdict": "Same verdict"})
    rows["Image"] = rows["Image"].str[:1].str.upper() + rows["Image"].str[1:]
    st.dataframe(rows, hide_index=True, column_config={k: st.column_config.NumberColumn(format="percent") for k in ("Decoded", "Same verdict")})
    st.caption(f"{s['sample']} test codes, damaged artificially. Real photos can be harder.")

left, right = st.columns(2, gap="large")
with left:
    st.subheader("Most important features")
    top = pd.DataFrame(x["importance"][:12])
    st.altair_chart(alt.Chart(top).mark_bar(size=16, cornerRadiusEnd=4).encode(
        y=alt.Y("label:N", sort=None, title=None, axis=alt.Axis(labelLimit=220, ticks=False)),
        x=alt.X("importance:Q", title="Average size of effect (mean |SHAP|, log-odds)"),
        color=alt.Color("family:N", scale=FAMILY, legend=alt.Legend(orient="top", title=None)),
        tooltip=[alt.Tooltip("label:N", title="Feature"), alt.Tooltip("family:N", title="Family"),
                 alt.Tooltip("importance:Q", title="Effect", format=".3f")]).properties(height=420),
        alt="Bar chart of the twelve most important features")
with right:
    st.subheader("Can the explanations be trusted?")
    lines = pd.DataFrame({"Features removed": x["steps"], "Most important first": x["shap_order"], "Random order": x["random_order"]}
                         ).melt("Features removed", var_name="Order", value_name="Average risk score")
    st.altair_chart(alt.Chart(lines).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=70)).encode(
        x=alt.X("Features removed:Q", axis=alt.Axis(values=x["steps"])),
        y=alt.Y("Average risk score:Q", scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("Order:N", scale=alt.Scale(domain=["Most important first", "Random order"], range=[c["blue"], c["orange"]]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=["Order", "Features removed", alt.Tooltip("Average risk score:Q", format=".3f")]).properties(height=360),
        alt="Average risk score as features are removed")
    st.caption(f"In {x['samples']} detected phishing links, features were reset to a typical legitimate value. Resetting the ones "
               "SHAP ranks highest lowers the score far faster than resetting random ones, so the ranking reflects what the model uses.")
