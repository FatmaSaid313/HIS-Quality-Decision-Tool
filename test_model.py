"""Checks that the Python engine reproduces the Excel workbook (HIS_RCA_Decision_Tool.xlsx)."""
import math
import model as m

P = dict(m.DEFAULT_PARAMS)

def run():
    log, causes, _ = m.prepare_log(m.generate_synthetic_log(), m.CAUSES)
    return m.evaluate(log, causes, m.ACTIONS, P, years=1.0)

def test_pareto_matches_workbook():
    r = run(); par = r["pareto"]
    assert round(par["Annual cost (EGP)"].sum()) == 3_990_500
    assert list(par["Root cause"].head(3)) == ["Release regression", "Interface mapping", "Database capacity"]
    assert math.isclose(r["kpi"]["Top 3 causes: share of cost"], 0.7482, abs_tol=5e-4)
    assert math.isclose(r["kpi"]["Top 4 causes: share of incidents"], 0.7667, abs_tol=5e-4)

def test_recurrence_before_after():
    k = run()["kpi"]
    assert k["Defects per year before prevention"] == 240
    assert math.isclose(k["Defects per year after prevention"], 142.5, abs_tol=1e-6)

def test_financials_match_workbook():
    k = run()["kpi"]
    assert round(k["Cost of recurrence avoided, undiscounted (EGP)"]) == 10_745_090
    assert abs(k["Net present value (EGP)"] - 7_466_568) < 2
    assert math.isclose(k["Benefit/cost ratio (discounted)"], 3.16, abs_tol=0.01)
    assert math.isclose(k["Payback (months)"], 13.46, abs_tol=0.05)
    assert round(k["Cost per incident avoided (EGP)"]) == 5773
    assert round(k["Average cost to absorb one incident (EGP)"]) == 16627

def test_decision_and_gate():
    r = run()
    assert r["decision"] == "GO (phased)"
    assert math.isclose(r["gate_reduction"], 0.371, abs_tol=0.002)
    assert r["gate_result"] == "Release Phase 2"

def test_upload_with_unknown_cause_and_row_hours():
    import pandas as pd
    raw = pd.DataFrame({"cause": ["Release regression", "New cause", "New cause"], "downtime hours": [4, 2, 4],
                        "Date": ["2026-01-01", "2026-06-30", "2026-12-31"]})
    log, causes, warns = m.prepare_log(raw, m.CAUSES)
    assert "New cause" in set(causes["Root cause"]) and warns
    r = m.evaluate(log, causes, m.ACTIONS, P, years=m.estimate_years(log))
    assert r["kpi"]["Annual cost of recurring defects (EGP)"] > 0

def test_stress_tests():
    s = run()["sensitivity"].set_index("Scenario")["NPV (EGP)"]
    assert abs(s["Half the effectiveness of every action"] - 2_005_000) < 20_000
    assert s["Liability exposure excluded"] > 0
