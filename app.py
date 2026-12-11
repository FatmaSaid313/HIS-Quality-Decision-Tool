"""HIS Root Cause Analysis: Decision Tool (Streamlit app).

Run with:  streamlit run app.py
Synthetic data by default; upload your own defect log (CSV or Excel) if you have one.
"""
import io

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import model as m

NAVY, TEAL, LIGHT_TEAL, AMBER = "#0F2A3D", "#1F6F78", "#8FB3B6", "#B8741A"

st.set_page_config(page_title="HIS Root Cause Analysis Tool", page_icon="🏥", layout="wide")


def egp(x):
    return "n/a" if pd.isna(x) else f"EGP {x:,.0f}"


def pct(x):
    return f"{x * 100:.1f}%"


@st.cache_data
def synthetic_log():
    return m.generate_synthetic_log()


# ------------------------------------------------------------------ sidebar
st.sidebar.title("Inputs")
source = st.sidebar.radio("Defect data", ["Synthetic demo data", "Upload my own data"])
uploaded = None
if source == "Upload my own data":
    uploaded = st.sidebar.file_uploader("CSV or Excel file", type=["csv", "xlsx"])
    st.sidebar.caption("Required column: Root cause. Optional: Date, HIS module, Defect ID, IT hours, Disruption hours. "
                       "Missing hours are filled from the root-cause table below.")
st.sidebar.download_button("Download the data template (CSV)", synthetic_log().to_csv(index=False).encode("utf-8"),
                           "defect_log_template.csv", "text/csv")

st.sidebar.subheader("Cost rates (EGP)")
p = dict(m.DEFAULT_PARAMS)
p["it_rate"] = st.sidebar.number_input("IT correction cost per hour", 0.0, value=p["it_rate"], step=50.0)
p["clinical_rate"] = st.sidebar.number_input("Clinical disruption cost per hour", 0.0, value=p["clinical_rate"], step=250.0)
p["liability_rate"] = st.sidebar.number_input("Expected liability per disruption hour", 0.0, value=p["liability_rate"], step=250.0,
                                              help="Expected exposure (probability x impact). Not a legal liability.")
st.sidebar.subheader("Evaluation")
p["discount"] = st.sidebar.slider("Discount rate", 0.0, 0.20, p["discount"], 0.005, format="%.3f")
p["horizon"] = st.sidebar.slider("Horizon (years)", 3, 10, p["horizon"])
p["effectiveness"] = st.sidebar.slider("Effectiveness of preventive actions", 0.1, 1.5, 1.0, 0.05,
                                       help="100% = assumed reductions. 50% halves every action's effect.")
p["gate"] = st.sidebar.slider("Phase 2 release gate (min. reduction after Phase 1)", 0.0, 0.8, p["gate"], 0.01)

with st.sidebar.expander("Advanced assumptions"):
    st.caption("Hours per incident by root cause (used when the data has no hours)")
    causes_in = st.data_editor(m.CAUSES, num_rows="dynamic", key="causes")
    st.caption("Preventive actions (reduction in %)")
    acts_view = m.ACTIONS.copy()
    acts_view["Reduction"] = acts_view["Reduction"] * 100
    acts_ed = st.data_editor(acts_view.rename(columns={"Reduction": "Reduction (%)"}), num_rows="dynamic",
                             key="actions")
    actions_in = acts_ed.rename(columns={"Reduction (%)": "Reduction"}).dropna(subset=["Target cause"]).copy()
    actions_in["Reduction"] = actions_in["Reduction"].astype(float) / 100

# ------------------------------------------------------------------ data
st.title("Hospital Information System: Root Cause Analysis Tool")
st.caption("Pareto and Fishbone analysis, prevention vs. repeated correction, 7-year cost and a Go/No-Go note. "
           "Project BIS-TD-44-HS No. 218 · Prototype with synthetic data · all values in EGP")

try:
    if source == "Upload my own data" and uploaded is not None:
        raw = pd.read_csv(uploaded) if uploaded.name.lower().endswith(".csv") else pd.read_excel(uploaded)
        st.info(f"Using your file: {uploaded.name} ({len(raw):,} rows).")
        log, causes, warns = m.prepare_log(raw, causes_in.dropna(subset=["Root cause"]))
        auto_years = m.estimate_years(log)
        years = st.sidebar.number_input("Years of data in the file", 0.25, 20.0, float(auto_years), 0.25,
                                        help="Detected from the Date column. Incidents are divided by this to get a yearly rate.")
    else:
        if source == "Upload my own data":
            st.warning("No file uploaded yet, so the synthetic demo data is shown.")
        log, causes, warns = m.prepare_log(synthetic_log(), causes_in.dropna(subset=["Root cause"]))
        years = 1.0
    res = m.evaluate(log, causes, actions_in, p, years)
except Exception as e:  # show a readable message instead of a stack trace
    st.error(f"Could not run the analysis: {e}")
    st.stop()

for w in warns + res["warnings"]:
    st.warning(w)

par, acts, cash, kpi = res["pareto"], res["actions"], res["cash"], res["kpi"]
tabs = st.tabs(["Board note", "Pareto", "Fishbone", "Prevention", "7-year model", "Data and export"])

# ------------------------------------------------------------------ Board note
with tabs[0]:
    if res["decision"].startswith("GO"):
        st.success(f"Recommendation: {res['decision']}")
    else:
        st.error(f"Recommendation: {res['decision']}")
    c = st.columns(4)
    c[0].metric("Annual cost of recurring defects", egp(kpi["Annual cost of recurring defects (EGP)"]))
    c[1].metric("Recurrence reduction", pct(kpi["Recurrence reduction"]),
                f"{kpi['Defects per year before prevention']:.0f} → {kpi['Defects per year after prevention']:.1f} a year", delta_color="off")
    c[2].metric("NPV of prevention", egp(kpi["Net present value (EGP)"]))
    c[3].metric("Benefit/cost (discounted)", f"{kpi['Benefit/cost ratio (discounted)']:.2f}x")
    c = st.columns(4)
    c[0].metric("Cost of recurrence avoided", egp(kpi["Cost of recurrence avoided, undiscounted (EGP)"]), f"over {p['horizon']} years", delta_color="off")
    c[1].metric("Cost per incident avoided", egp(kpi["Cost per incident avoided (EGP)"]),
                f"vs {egp(kpi['Average cost to absorb one incident (EGP)'])} to absorb one", delta_color="off")
    c[2].metric("Payback", f"{kpi['Payback (months)']:.1f} months")
    c[3].metric("Top 3 causes: share of cost", pct(kpi["Top 3 causes: share of cost"]))
    st.subheader("Phased plan")
    ph = res["phases"].copy()
    st.dataframe(ph.style.format({"Capex (EGP)": "{:,.0f}", "Incidents avoided per year": "{:,.1f}",
                                  "Annual savings (EGP)": "{:,.0f}", "Reduction in all incidents": "{:.1%}"}), hide_index=True)
    st.write(f"Phase 1 cuts incidents by **{pct(res['gate_reduction'])}** against a gate of {pct(p['gate'])}: **{res['gate_result']}**.")
    st.subheader("Stress tests")
    st.dataframe(res["sensitivity"].style.format({"NPV (EGP)": "{:,.0f}", "Benefit/cost (x)": "{:.2f}"}), hide_index=True)
    st.caption(f"Break-even: the case holds until effectiveness falls to {pct(kpi['Break-even effectiveness (share of benefit needed)'])} "
               "of the assumed level.")
    st.markdown("**Governance:** report incidents, disruption hours and cost monthly; keep corrective runbooks until the controls are proven.")
    st.markdown("**Limits:** synthetic data and hypothetical assumptions unless you uploaded your own; reductions after prevention are a "
                "simulated association, not proof of cause; liability is expected exposure, not a legal determination.")

# ------------------------------------------------------------------ Pareto
with tabs[1]:
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    colors = [TEAL if i < 3 else LIGHT_TEAL for i in range(len(par))]
    fig.add_bar(x=par["Root cause"], y=par["% of cost"] * 100, name="% of cost", marker_color=colors)
    fig.add_scatter(x=par["Root cause"], y=par["Cumulative % of cost"] * 100, name="Cumulative % of cost", mode="lines+markers+text",
                    text=[f"{v * 100:.1f}%" for v in par["Cumulative % of cost"]], textposition="top center",
                    line=dict(color=AMBER, width=3), secondary_y=True)
    fig.update_yaxes(range=[0, 105], title_text="% of cost", secondary_y=False)
    fig.update_yaxes(range=[0, 105], title_text="Cumulative %", secondary_y=True)
    fig.update_layout(title="Pareto by annual cost", legend=dict(orientation="h", y=-0.2), height=470)
    st.plotly_chart(fig)
    bc = par.sort_values("Rank by count")
    fig2 = make_subplots(specs=[[{"secondary_y": True}]])
    fig2.add_bar(x=bc["Root cause"], y=bc["% of incidents"] * 100, name="% of incidents", marker_color=TEAL)
    fig2.add_scatter(x=bc["Root cause"], y=bc["Cumulative % of incidents"] * 100, name="Cumulative % of incidents",
                     mode="lines+markers", line=dict(color=AMBER, width=3), secondary_y=True)
    fig2.update_yaxes(range=[0, 105], title_text="% of incidents", secondary_y=False)
    fig2.update_yaxes(range=[0, 105], title_text="Cumulative %", secondary_y=True)
    fig2.update_layout(title="Pareto by incident count", legend=dict(orientation="h", y=-0.2), height=420)
    st.plotly_chart(fig2)
    st.info(f"Top 3 causes by cost make up {pct(kpi['Top 3 causes: share of cost'])} of cost; "
            f"the top 4 by count make up {pct(kpi['Top 4 causes: share of incidents'])} of incidents. "
            "Ranking by cost, not frequency, shows where a limited budget matters most.")
    show = par[["Rank by cost", "Root cause", "Fishbone category", "Incidents per year", "Annual cost (EGP)", "% of cost",
                "Cumulative % of cost", "Rank by count"]]
    st.dataframe(show.style.format({"Incidents per year": "{:,.1f}", "Annual cost (EGP)": "{:,.0f}", "% of cost": "{:.1%}",
                                    "Cumulative % of cost": "{:.1%}"}), hide_index=True)

# ------------------------------------------------------------------ Fishbone
with tabs[2]:
    cat = par.groupby("Fishbone category").agg(**{"Incidents per year": ("Incidents per year", "sum"),
                                                  "Annual cost (EGP)": ("Annual cost (EGP)", "sum")}).reset_index()
    cat = cat.sort_values("Annual cost (EGP)", ascending=True)
    fig3 = go.Figure(go.Bar(x=cat["Annual cost (EGP)"], y=cat["Fishbone category"], orientation="h", marker_color=TEAL))
    fig3.update_layout(title="Annual cost by Fishbone category", height=360, xaxis_title="EGP per year")
    st.plotly_chart(fig3)
    st.markdown("**Contributing factors (hypotheses to confirm with incident evidence)**")
    st.data_editor(m.FACTORS, num_rows="dynamic", key="factors", hide_index=True)
    st.markdown("**Root cause (5 Whys):** changes reach live systems without automated tests or staged release, "
                "so one change breaks interfaces and the same defects return.")

# ------------------------------------------------------------------ Prevention
with tabs[3]:
    fig4 = go.Figure()
    fig4.add_bar(x=acts["ID"] + ": " + acts["Target cause"], y=acts["Baseline incidents"], name="Before", marker_color=LIGHT_TEAL)
    fig4.add_bar(x=acts["ID"] + ": " + acts["Target cause"], y=acts["Incidents after"], name="After", marker_color=TEAL)
    fig4.update_layout(barmode="group", title="Incidents per year before and after prevention", height=400)
    st.plotly_chart(fig4)
    cols = ["ID", "Preventive action", "Phase", "Baseline incidents", "Reduction applied", "Incidents after", "Incidents avoided per year",
            "Annual savings (EGP)", "Capex (EGP)", "Opex per year (EGP)", "Cost per incident avoided (EGP)"]
    st.dataframe(acts[cols].style.format({"Baseline incidents": "{:,.1f}", "Reduction applied": "{:.0%}", "Incidents after": "{:,.1f}",
                                          "Incidents avoided per year": "{:,.1f}", "Annual savings (EGP)": "{:,.0f}", "Capex (EGP)": "{:,.0f}",
                                          "Opex per year (EGP)": "{:,.0f}", "Cost per incident avoided (EGP)": "{:,.0f}"}),
                 hide_index=True)
    st.caption("Per incident avoided, rare and very costly causes (like database capacity) can look expensive; compare each action with "
               "the cost of the incidents it removes. Reductions are simulated assumptions, not proof of cause.")
    st.write(f"Defects per month: {kpi['Defects per year before prevention'] / 12:.1f} before, "
             f"{kpi['Defects per year after prevention'] / 12:.1f} after.")

# ------------------------------------------------------------------ 7-year model
with tabs[4]:
    fig5 = go.Figure()
    fig5.add_scatter(x=cash["Year"], y=cash["Cumulative corrective cost (EGP)"], name="Corrective only", line=dict(color=AMBER, width=3))
    fig5.add_scatter(x=cash["Year"], y=cash["Cumulative cost with prevention (EGP)"], name="With prevention", line=dict(color=TEAL, width=3))
    fig5.update_layout(title="Cumulative cost: corrective vs. preventive", height=420, yaxis_title="EGP")
    st.plotly_chart(fig5)
    fig6 = go.Figure(go.Bar(x=cash["Year"], y=cash["Net cash flow (EGP)"], marker_color=TEAL))
    fig6.update_layout(title="Net cash flow per year (savings - capex - opex)", height=340, yaxis_title="EGP")
    st.plotly_chart(fig6)
    money = [c for c in cash.columns if "EGP" in c]
    st.dataframe(cash.drop(columns=["Year number"]).style.format({**{c: "{:,.0f}" for c in money}, "Discount factor": "{:.4f}"}),
                 hide_index=True)
    st.write(f"Corrective only: **{egp(kpi['Corrective-only cost over horizon (EGP)'])}** over {p['horizon']} years. "
             f"With prevention: **{egp(kpi['Cost with prevention over horizon (EGP)'])}**.")

# ------------------------------------------------------------------ Data and export
with tabs[5]:
    st.write(f"{len(log):,} defects in the analysis ({years:g} year(s) of data).")
    st.dataframe(m.add_costs(log, p), hide_index=True)
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        pd.DataFrame({"Measure": list(kpi.keys()), "Value": list(kpi.values())}).to_excel(xw, sheet_name="KPIs", index=False)
        par.to_excel(xw, sheet_name="Pareto", index=False)
        acts.to_excel(xw, sheet_name="Prevention", index=False)
        cash.to_excel(xw, sheet_name="7-Year Model", index=False)
        res["sensitivity"].to_excel(xw, sheet_name="Sensitivity", index=False)
        res["phases"].to_excel(xw, sheet_name="Phases", index=False)
        m.add_costs(log, p).to_excel(xw, sheet_name="Defect Log", index=False)
    st.download_button("Download results (Excel)", buf.getvalue(), "his_rca_results.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
