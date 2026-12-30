"""Try the seven retention actions on every customer who is still active.

Run after train.py:

    python src/compare_actions.py

One customer can be an odd case, so this scores each action across the whole
simulated customer base and saves the averages to reports/actions.json. It also
measures how far off lifetime value is when this month's churn rate is assumed
to last forever.
"""

from __future__ import annotations

import numpy as np

from simulate import ROOT, Economics, Model, evaluate_actions, expected_value, hazards
from train import CUSTOMERS, SEED, WINDOW_MONTHS, simulate_histories, write_json


def main() -> None:
    # Same seed as train.py, so these are the same customers.
    customers, _ = simulate_histories(CUSTOMERS, WINDOW_MONTHS, np.random.default_rng(SEED))
    active = customers[~customers["churned"]].drop(columns="churned").reset_index(drop=True)
    model, economics = Model.load(), Economics()

    scored = evaluate_actions(active, model, economics)
    summary = (
        scored.assign(
            churn_change=scored["churn_after"] - scored["churn_before"],
            pays=scored["net_value"] > 0,
            lowers_churn_but_loses=(scored["churn_after"] < scored["churn_before"])
            & (scored["net_value"] < 0),
        )
        .groupby(["key", "action"], sort=False)
        .agg(
            customers=("customer", "size"),
            churn_change=("churn_change", "mean"),
            value_gain=("value_gain", "mean"),
            cost=("cost", "mean"),
            net_value=("net_value", "mean"),
            pays=("pays", "mean"),
            lowers_churn_but_loses=("lowers_churn_but_loses", "mean"),
        )
        .reset_index()
        .sort_values("net_value", ascending=False)
    )

    margin = active["monthly_charges"].to_numpy() * economics.gross_margin
    hazard = hazards(active, model, economics.horizon_months)
    fixed = np.repeat(hazard[:, :1], economics.horizon_months, axis=1)
    gap = expected_value(fixed, margin, economics) / expected_value(hazard, margin, economics) - 1.0
    first_months = (active["tenure_months"] <= 3).to_numpy()

    results = {
        "customers": len(active),
        "economics": {
            "gross_margin": economics.gross_margin,
            "annual_discount_rate": economics.annual_discount_rate,
            "horizon_months": economics.horizon_months,
        },
        "actions": [
            {
                "key": r.key,
                "action": r.action,
                "customers_it_applies_to": int(r.customers),
                "average_churn_change_points": round(float(100 * r.churn_change), 2),
                "average_value_gain": round(float(r.value_gain), 2),
                "average_cost": round(float(r.cost), 2),
                "average_net_value": round(float(r.net_value), 2),
                "share_where_it_pays": round(float(r.pays), 4),
                "share_that_lower_churn_but_lose_money": round(float(r.lowers_churn_but_loses), 4),
            }
            for r in summary.itertuples()
        ],
        "holding_churn_fixed": {
            "customers_in_first_three_months": int(first_months.sum()),
            "average_error_percent_first_three_months": round(float(100 * gap[first_months].mean()), 2),
            "average_error_percent_everyone_else": round(float(100 * gap[~first_months].mean()), 2),
        },
    }
    write_json(ROOT / "reports" / "actions.json", results)

    print(f"{len(active):,} active customers, {economics.horizon_months}-month forecast\n")
    print(f"{'action':<36}{'churn':>9}{'net value':>12}{'pays for':>11}")
    for a in results["actions"]:
        print(
            f"{a['action']:<36}{a['average_churn_change_points']:>7.1f}pt"
            f"{a['average_net_value']:>12,.0f}{a['share_where_it_pays']:>11.0%}"
        )
    print("\nHolding churn fixed:", results["holding_churn_fixed"])


if __name__ == "__main__":
    main()
