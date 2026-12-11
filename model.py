"""Calculation engine for the HIS Root Cause Analysis decision tool.

Pure Python/pandas, no web code, so it can be tested on its own.
All data is synthetic by default; all money is in EGP.
"""
from __future__ import annotations

import random
from datetime import date, timedelta

import numpy as np
import pandas as pd

DEFAULT_PARAMS = {
    "it_rate": 600.0,          # EGP per IT correction hour
    "clinical_rate": 4000.0,   # EGP per clinical disruption hour
    "liability_rate": 1500.0,  # EGP expected liability per disruption hour
    "discount": 0.08,
    "horizon": 7,
    "effectiveness": 1.0,      # scenario lever applied to every action
    "gate": 0.30,              # Phase 2 release gate
}

CAUSES = pd.DataFrame(
    [
        ("Release regression", "Process", 6.0, 4.0),
        ("Interface mapping", "Technology", 4.0, 3.0),
        ("Database capacity", "Technology", 8.0, 8.0),
        ("Patient data", "Data", 2.0, 1.5),
        ("Changing needs", "Requirements", 5.0, 2.0),
        ("Access roles", "Process", 1.0, 1.0),
        ("Training gaps", "People", 0.5, 0.5),
    ],
    columns=["Root cause", "Fishbone category", "IT hours", "Disruption hours"],
)

ACTIONS = pd.DataFrame(
    [
        ("A", "Interface validation and automated tests", "Interface mapping", 600_000, 80_000, 0.65, "Phase 1"),
        ("B", "Staged releases, rollback and change control", "Release regression", 500_000, 60_000, 0.60, "Phase 1"),
        ("C", "Database monitoring and failover", "Database capacity", 700_000, 90_000, 0.70, "Phase 2"),
        ("D", "Patient-ID matching and data validation", "Patient data", 250_000, 40_000, 0.50, "Phase 1"),
    ],
    columns=["ID", "Preventive action", "Target cause", "Capex (EGP)", "Opex per year (EGP)", "Reduction", "Phase"],
)

FACTORS = pd.DataFrame(
    [
        ("Process", "Patches skip staging tests"), ("Process", "Weak change approval"),
        ("Technology", "Fragile HL7 field mapping"), ("Technology", "No automated regression testing"),
        ("Requirements", "Interface specs not agreed between departments"), ("Requirements", "Late scope changes"),
        ("People", "Single on-call engineer"), ("People", "Knowledge gaps after new releases"),
        ("Data", "Duplicate patient records"), ("Data", "Unvalidated code tables"),
    ],
    columns=["Category", "Contributing factor"],
)

SYNTH_COUNTS = {"Release regression": 48, "Interface mapping": 62, "Database capacity": 12, "Patient data": 40,
                "Changing needs": 26, "Access roles": 34, "Training gaps": 18}
MODULES = ["Registration", "Medical records", "Scheduling", "Laboratory", "Pharmacy", "Billing"]
DESCRIPTIONS = {
    "Release regression": "Patch broke a previously working function",
    "Interface mapping": "HL7 field mapping error between modules",
    "Database capacity": "Database slowdown or outage under load",
    "Patient data": "Duplicate or incorrect patient record",
    "Changing needs": "Late requirement change not reflected in system",
    "Access roles": "User role or access configuration error",
    "Training gaps": "Workflow error after release or new staff",
}
REQUIRED_COLUMN = "Root cause"
SYNONYMS = {
    "root cause": "Root cause", "rootcause": "Root cause", "cause": "Root cause", "root_cause": "Root cause",
    "date": "Date", "defect date": "Date", "incident date": "Date",
    "his module": "HIS module", "module": "HIS module",
    "defect id": "Defect ID", "id": "Defect ID", "incident id": "Defect ID",
    "it hours": "IT hours", "it_hours": "IT hours", "correction hours": "IT hours", "it effort (hours)": "IT hours",
    "disruption hours": "Disruption hours", "disruption_hours": "Disruption hours",
    "downtime hours": "Disruption hours", "clinical disruption hours": "Disruption hours",
}


# ---------------------------------------------------------------- data
def generate_synthetic_log(seed: int = 7) -> pd.DataFrame:
    """240 synthetic defects for one year (no patient data)."""
    rnd = random.Random(seed)
    pool = [c for c, n in SYNTH_COUNTS.items() for _ in range(n)]
    rnd.shuffle(pool)
    days = sorted(rnd.sample(range(365), len(pool)))
    seen, rows = set(), []
    for i, (cause, d) in enumerate(zip(pool, days)):
        rows.append({
            "Defect ID": f"D-{i + 1:03d}", "Date": date(2026, 1, 1) + timedelta(days=d),
            "HIS module": rnd.choice(MODULES), "Root cause": cause, "Description": DESCRIPTIONS[cause],
            "Recurrence": "Yes" if cause in seen else "No",
        })
        seen.add(cause)
    return pd.DataFrame(rows)


def prepare_log(raw: pd.DataFrame, causes: pd.DataFrame):
    """Clean a defect log (synthetic or uploaded). Returns (log, causes, warnings)."""
    warns: list[str] = []
    df = raw.copy()
    df = df.rename(columns={c: SYNONYMS[str(c).strip().lower()] for c in df.columns if str(c).strip().lower() in SYNONYMS})
    if REQUIRED_COLUMN not in df.columns:
        raise ValueError("The file needs a 'Root cause' column (one row per defect).")
    df[REQUIRED_COLUMN] = df[REQUIRED_COLUMN].astype(str).str.strip()
    blank = df[REQUIRED_COLUMN].isin(["", "nan", "None", "NaN"])
    if blank.any():
        warns.append(f"{int(blank.sum())} rows without a root cause were ignored.")
        df = df[~blank].copy()
    if df.empty:
        raise ValueError("No usable rows were found.")
    causes = causes.copy()
    canon = {c.lower(): c for c in causes["Root cause"]}
    df[REQUIRED_COLUMN] = df[REQUIRED_COLUMN].map(lambda c: canon.get(c.lower(), c))
    for col in ("IT hours", "Disruption hours"):
        df[col] = pd.to_numeric(df[col], errors="coerce") if col in df.columns else np.nan
    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    unknown = [c for c in df[REQUIRED_COLUMN].unique() if c not in set(causes["Root cause"])]
    for c in unknown:
        sub = df[df[REQUIRED_COLUMN] == c]
        it = sub["IT hours"].mean() if sub["IT hours"].notna().any() else 1.0
        di = sub["Disruption hours"].mean() if sub["Disruption hours"].notna().any() else 1.0
        causes = pd.concat([causes, pd.DataFrame([{"Root cause": c, "Fishbone category": "Other",
                                                   "IT hours": it, "Disruption hours": di}])], ignore_index=True)
    if unknown:
        warns.append("New root causes added with category 'Other' (edit hours in Advanced assumptions): " + ", ".join(unknown))
    for col in ("IT hours", "Disruption hours"):
        df[col] = df[col].fillna(df[REQUIRED_COLUMN].map(causes.set_index("Root cause")[col]))
    if "HIS module" not in df.columns:
        df["HIS module"] = "Unspecified"
    if "Defect ID" not in df.columns:
        df["Defect ID"] = [f"D-{i + 1:04d}" for i in range(len(df))]
    return df.reset_index(drop=True), causes, warns


def estimate_years(log: pd.DataFrame) -> float:
    """Years covered by the log, from its dates (1.0 if there are none)."""
    if "Date" in log.columns and log["Date"].notna().any():
        span = (log["Date"].max() - log["Date"].min()).days + 1
        return max(round(span / 365.25, 2), 0.25)
    return 1.0


# ---------------------------------------------------------------- analysis
def add_costs(log: pd.DataFrame, p: dict) -> pd.DataFrame:
    df = log.copy()
    df["Cost (EGP)"] = df["IT hours"] * p["it_rate"] + df["Disruption hours"] * (p["clinical_rate"] + p["liability_rate"])
    df["Cost excl. liability (EGP)"] = df["IT hours"] * p["it_rate"] + df["Disruption hours"] * p["clinical_rate"]
    return df


def pareto_table(log: pd.DataFrame, causes: pd.DataFrame, p: dict, years: float) -> pd.DataFrame:
    df = add_costs(log, p)
    g = df.groupby(REQUIRED_COLUMN).agg(
        n=(REQUIRED_COLUMN, "size"), it=("IT hours", "sum"), dis=("Disruption hours", "sum"),
        cost=("Cost (EGP)", "sum"), cost_nl=("Cost excl. liability (EGP)", "sum")).reset_index()
    g = g.rename(columns={"n": "Incidents per year", "it": "IT hours per year", "dis": "Disruption hours per year",
                          "cost": "Annual cost (EGP)", "cost_nl": "Annual cost excl. liability (EGP)"})
    for c in ["Incidents per year", "IT hours per year", "Disruption hours per year", "Annual cost (EGP)",
              "Annual cost excl. liability (EGP)"]:
        g[c] = g[c] / years
    g = g.merge(causes[[REQUIRED_COLUMN, "Fishbone category"]], on=REQUIRED_COLUMN, how="left")
    g["% of incidents"] = g["Incidents per year"] / g["Incidents per year"].sum()
    g["% of cost"] = g["Annual cost (EGP)"] / g["Annual cost (EGP)"].sum()
    g = g.sort_values("Annual cost (EGP)", ascending=False, kind="stable").reset_index(drop=True)
    g["Rank by cost"] = g.index + 1
    g["Cumulative % of cost"] = g["% of cost"].cumsum()
    by_count = g.sort_values("Incidents per year", ascending=False, kind="stable").reset_index(drop=True)
    by_count["Rank by count"] = by_count.index + 1
    by_count["Cumulative % of incidents"] = by_count["% of incidents"].cumsum()
    return g.merge(by_count[[REQUIRED_COLUMN, "Rank by count", "Cumulative % of incidents"]], on=REQUIRED_COLUMN)


def evaluate_actions(par: pd.DataFrame, actions: pd.DataFrame, p: dict):
    rows, warns = [], []
    for _, a in actions.iterrows():
        m = par[par[REQUIRED_COLUMN] == a["Target cause"]]
        if m.empty:
            warns.append(f"Action {a['ID']} targets '{a['Target cause']}', which is not in the data (baseline 0).")
            base = cpi = cpi_nl = 0.0
        else:
            base = float(m["Incidents per year"].iloc[0])
            cpi = float(m["Annual cost (EGP)"].iloc[0]) / base
            cpi_nl = float(m["Annual cost excl. liability (EGP)"].iloc[0]) / base
        red = min(1.0, float(a["Reduction"]) * p["effectiveness"])
        avoided = base * red
        spend = float(a["Capex (EGP)"]) + float(a["Opex per year (EGP)"]) * p["horizon"]
        avoided_h = avoided * p["horizon"]
        rows.append({
            "ID": a["ID"], "Preventive action": a["Preventive action"], "Target cause": a["Target cause"], "Phase": a["Phase"],
            "Baseline incidents": base, "Reduction applied": red, "Incidents after": base - avoided,
            "Incidents avoided per year": avoided, "Cost per incident (EGP)": cpi,
            "Annual savings (EGP)": avoided * cpi, "Annual savings excl. liability (EGP)": avoided * cpi_nl,
            "Capex (EGP)": float(a["Capex (EGP)"]), "Opex per year (EGP)": float(a["Opex per year (EGP)"]),
            "Spend over horizon (EGP)": spend, "Incidents avoided over horizon": avoided_h,
            "Cost per incident avoided (EGP)": spend / avoided_h if avoided_h > 0 else float("nan"),
        })
    return pd.DataFrame(rows), warns


def evaluate(log: pd.DataFrame, causes: pd.DataFrame, actions: pd.DataFrame, p: dict, years: float = 1.0) -> dict:
    par = pareto_table(log, causes, p, years)
    acts, warns = evaluate_actions(par, actions, p)
    H, r = int(p["horizon"]), p["discount"]
    total_cost = float(par["Annual cost (EGP)"].sum())
    total_inc = float(par["Incidents per year"].sum())
    savings, savings_nl = float(acts["Annual savings (EGP)"].sum()), float(acts["Annual savings excl. liability (EGP)"].sum())
    capex, opex = float(acts["Capex (EGP)"].sum()), float(acts["Opex per year (EGP)"].sum())
    avoided = float(acts["Incidents avoided per year"].sum())

    rows = []
    for t in range(H + 1):
        corrective = total_cost if t > 0 else 0.0
        residual = (total_cost - savings) if t > 0 else 0.0
        cap = capex if t == 0 else 0.0
        ox = opex if t > 0 else 0.0
        sv = savings if t > 0 else 0.0
        df_t = 1 / (1 + r) ** t
        rows.append({"Year": f"Year {t}", "Year number": t, "Corrective-only cost (EGP)": corrective,
                     "Cost with prevention (EGP)": residual + cap + ox, "Savings (EGP)": sv, "Capex (EGP)": cap,
                     "Opex (EGP)": ox, "Net cash flow (EGP)": sv - cap - ox, "Discount factor": df_t,
                     "PV of benefits (EGP)": sv * df_t, "PV of costs (EGP)": (cap + ox) * df_t})
    cash = pd.DataFrame(rows)
    cash["Discounted net cash flow (EGP)"] = cash["Net cash flow (EGP)"] * cash["Discount factor"]
    cash["Cumulative corrective cost (EGP)"] = cash["Corrective-only cost (EGP)"].cumsum()
    cash["Cumulative cost with prevention (EGP)"] = cash["Cost with prevention (EGP)"].cumsum()
    cash["Cumulative net cash flow (EGP)"] = cash["Net cash flow (EGP)"].cumsum()

    pv_b, pv_c = float(cash["PV of benefits (EGP)"].sum()), float(cash["PV of costs (EGP)"].sum())
    annuity = float(cash.loc[cash["Year number"] > 0, "Discount factor"].sum())
    net_annual = savings - opex
    spend = capex + opex * H
    kpi = {
        "Annual cost of recurring defects (EGP)": total_cost,
        "Top 3 causes: share of cost": float(par["% of cost"].head(3).sum()),
        "Top 4 causes: share of incidents": float(par.sort_values("Rank by count")["% of incidents"].head(4).sum()),
        "Defects per year before prevention": total_inc,
        "Defects per year after prevention": total_inc - avoided,
        "Recurrence reduction": avoided / total_inc if total_inc else 0.0,
        "Corrective-only cost over horizon (EGP)": float(cash["Corrective-only cost (EGP)"].sum()),
        "Cost with prevention over horizon (EGP)": float(cash["Cost with prevention (EGP)"].sum()),
        "Cost of recurrence avoided, undiscounted (EGP)": float(cash["Corrective-only cost (EGP)"].sum() - cash["Cost with prevention (EGP)"].sum()),
        "Net present value (EGP)": pv_b - pv_c,
        "PV of benefits (EGP)": pv_b, "PV of costs (EGP)": pv_c,
        "Benefit/cost ratio (discounted)": pv_b / pv_c if pv_c else float("nan"),
        "Payback (months)": capex / net_annual * 12 if net_annual > 0 else float("nan"),
        "Cost per incident avoided (EGP)": spend / (avoided * H) if avoided > 0 else float("nan"),
        "Average cost to absorb one incident (EGP)": total_cost / total_inc if total_inc else float("nan"),
        "Total investment: capex (EGP)": capex, "Total opex per year (EGP)": opex,
    }
    sens = pd.DataFrame([
        ("Base case (current inputs)", pv_b - pv_c, pv_b / pv_c),
        ("Half the effectiveness of every action", 0.5 * pv_b - pv_c, 0.5 * pv_b / pv_c),
        ("Liability exposure excluded", savings_nl * annuity - pv_c, savings_nl * annuity / pv_c),
    ], columns=["Scenario", "NPV (EGP)", "Benefit/cost (x)"])
    kpi["Break-even effectiveness (share of benefit needed)"] = pv_c / pv_b if pv_b else float("nan")

    ph = []
    for name in sorted(acts["Phase"].unique()):
        s = acts[acts["Phase"] == name]
        ph.append({"Phase": name, "Actions": ", ".join(s["ID"]), "Capex (EGP)": float(s["Capex (EGP)"].sum()),
                   "Incidents avoided per year": float(s["Incidents avoided per year"].sum()),
                   "Annual savings (EGP)": float(s["Annual savings (EGP)"].sum()),
                   "Reduction in all incidents": float(s["Incidents avoided per year"].sum()) / total_inc if total_inc else 0.0})
    phases = pd.DataFrame(ph)
    p1 = phases[phases["Phase"] == "Phase 1"]
    gate_pct = float(p1["Reduction in all incidents"].iloc[0]) if len(p1) else 0.0
    decision = "GO (phased)" if kpi["Net present value (EGP)"] > 0 and kpi["Benefit/cost ratio (discounted)"] > 1 else "NO-GO"
    return {"pareto": par, "actions": acts, "cash": cash, "kpi": kpi, "sensitivity": sens, "phases": phases,
            "decision": decision, "gate_reduction": gate_pct,
            "gate_result": "Release Phase 2" if gate_pct >= p["gate"] else "Hold Phase 2", "warnings": warns}
