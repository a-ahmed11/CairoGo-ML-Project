"""CairoGo dashboard starter (V4, Streamlit).  Run from the team folder:   streamlit run dashboard/app.py
Reads the team's own files (results.json, holdout_predictions.csv, decisions.csv, segments.csv, dashboard/summary.json).
All sections show the team's real results. Allowed alternatives: Gradio (dashboard/app.py) or static HTML (dashboard/index.html).
Graded (0.30): the app starts (0.10), dashboard/summary.json matches decisions.csv (0.05), screenshot checklist (0.15)."""
import json, os
import pandas as pd
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rd = lambda f: os.path.join(ROOT, f)
res = json.load(open(rd("results.json"))) if os.path.exists(rd("results.json")) else {}
dec = pd.read_csv(rd("decisions.csv")) if os.path.exists(rd("decisions.csv")) else pd.DataFrame(columns=["trip_id", "action", "p_fail", "est_benefit"])
summ = json.load(open(rd("dashboard/summary.json"))) if os.path.exists(rd("dashboard/summary.json")) else {}

st.set_page_config(page_title="CairoGo Operations", layout="wide")
st.title("CairoGo Operations - risk and recommended actions")
st.warning("All money figures are ESTIMATES under the published decision assumptions (simulated, not observed profit).")

a, b, c, d = st.columns(4)
a.metric("Requests", summ.get("n_requests", len(dec)))
b.metric("Actions used / capacity", f"{summ.get('n_actions', 0)} / {summ.get('capacity', '?')}")
c.metric("Budget used (EGP)", f"{summ.get('total_cost', 0):,.0f} / {summ.get('budget', 0):,.0f}")
d.metric("Estimated benefit (EGP)", f"{summ.get('est_benefit_total', 0):,.0f}")

st.header("1. Failure-risk summary and model comparison")
v = res.get("validation", {})
rows = [{"model": k, "AUC": m.get("auc"), "recall@15%": m.get("recall_at_15")} for k, m in v.items() if isinstance(m, dict) and "auc" in m]
if rows:
    st.dataframe(pd.DataFrame(rows))
else:
    st.info("Model comparison not found in results.json (run task3_compare.py and assemble_results.py).")

st.header("2. Requests to act on first")
st.dataframe(dec[dec.action != "NO_ACTION"].sort_values("est_benefit", ascending=False).head(10))

st.header("3. Recommended actions and budget")
eb = (res.get("decision", {}).get("public_holdout", {}) or {}).get("est_benefit", {})

if eb:
    benefit_df = pd.DataFrame([eb]).T.rename(
        columns={0: "estimated benefit (EGP)"}
    )
    st.dataframe(benefit_df)
else:
    st.info(
        "Policy baselines not found in results.json "
        "(run Part2_analysis.py and assemble_results.py)."
    )


st.header("4. Customer segments")
seg = res.get("segmentation", {})
interp = res.get("segment_interpretations", {})
sa = (res.get("decision", {}) or {}).get("segments_analysis", {}) or {}
if interp:
    st.caption(f"K-means with k = {seg.get('k')} on {len(seg.get('features', []))} customer features "
               f"(silhouette {seg.get('silhouette', 0):.2f}, stability ARI {seg.get('stability_ari', 0):.2f}).")
    st.dataframe(pd.DataFrame([{"cluster": int(k), "profile": v} for k, v in interp.items()]))
    if sa.get("segment_table"):
        st.dataframe(pd.DataFrame(sa["segment_table"]).rename(columns={"cluster": "cluster (-1 = unknown customer)"}))
    st.write(f"Did segments help the decisions? Claim: **{sa.get('claim', 'n/a')}** - simulated benefit "
             f"{sa.get('policy_with_segments_sim', 0):,.0f} EGP with segments vs {sa.get('policy_without_segments_sim', 0):,.0f} EGP without "
             f"(difference {sa.get('difference', 0):,.0f}, std {sa.get('difference_std', 0):,.1f}; validation data, simulated).")
else:
    st.info("Segments not found in results.json (run cairogo_task4_task5.py and assemble_results.py).")

st.header("5. Recommendation")
dd = res.get("decision", {}) or {}
ph = dd.get("public_holdout", {}) or {}
ebg = dd.get("error_by_group", {}) or {}
worst = ebg.get("worst_group", "n/a")
st.success(
    f"Recommendation: use the model every batch and give the {ph.get('capacity', summ.get('capacity', '?'))} reviews to the requests with the highest "
    f"estimated benefit (best-value action per request: contact, reassign driver or incentive), staying within the budget of "
    f"{summ.get('budget', 0):,.0f} EGP. This gives an estimated (simulated) benefit of {summ.get('est_benefit_total', 0):,.0f} EGP, versus "
    f"{(ph.get('est_benefit', {}) or {}).get('top_risk_contact', 0):,.0f} EGP for simply contacting the riskiest 15%. "
    f"Segments did not improve the decisions, so keep the policy segment-free and use the segments only to monitor customers. "
    f"The model misses the most failures in '{worst}' zones ({(ebg.get('miss_rate', {}) or {}).get(worst, 0):.0%} of failures outside the top 15%): "
    f"review those zones manually or retrain with more data there."
)