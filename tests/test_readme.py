"""Keeps the numbers quoted in the README in step with the saved results."""

import json

from simulate import ROOT

README = (ROOT / "README.md").read_text(encoding="utf-8")


def load(name):
    return json.loads((ROOT / "reports" / name).read_text(encoding="utf-8"))


def test_readme_numbers_match_the_saved_results():
    fit, study, money = load("results.json"), load("recovery_study.json"), load("actions.json")
    actions = {a["key"]: a for a in money["actions"]}
    discount, one_year = actions["discount"], actions["one_year_contract"]
    scores = fit["held_out_scores"]
    quoted = [
        f"{fit['customer_months']:,} rows from {fit['customers']:,} customers",
        f"| {fit['mean_absolute_coefficient_error']:.3f} |",
        f"| {study['coverage_of_95_intervals']:.1%} |",
        f"over {study['repeats']} repeats",
        f"AUC on {fit['customers_held_out']:,} customers the model never saw | {scores['logistic']['auc']:.3f} |",
        f"AUC for gradient boosting on the same customers | {scores['gradient_boosting']['auc']:.3f} |",
        f"true chance of leaving | {scores['true_churn_chances']['auc']:.3f} |",
        f"kept {-discount['average_churn_change_points']:.1f} more customers out of every 100",
        f"it cost ${-discount['average_net_value']:.0f} per customer",
        f"the {money['customers']:,} active customers",
        f"worth ${one_year['average_net_value']:.0f} each, after a ${one_year['average_cost']:.0f} incentive",
        f"by {-money['holding_churn_fixed']['average_error_percent_first_three_months']:.0f}% on average",
    ]
    missing = [text for text in quoted if text not in README]
    assert not missing
    assert discount["share_where_it_pays"] == 0
    assert all(a["average_churn_change_points"] < 0 for a in money["actions"])
    assert sum(a["average_net_value"] < 0 for a in money["actions"]) == 2
