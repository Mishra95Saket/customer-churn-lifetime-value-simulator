"""Checks on the Python model, from first principles where possible."""

import json
from inspect import signature

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from features import FEATURES, Customer, design_matrix
from simulate import (
    ACTIONS,
    ROOT,
    Economics,
    Model,
    drivers,
    evaluate_actions,
    expected_value,
    hazards,
    rank_actions,
    simulate_value,
    survival,
)
from train import fit_logistic, history_inputs, simulate_histories

MODEL = Model.load()
ECONOMICS = Economics()
CUSTOMERS = [
    Customer(),
    Customer(tenure_months=40, contract="two-year", autopay=True, logins_per_month=20, support_tickets=0),
    Customer(tenure_months=0, monthly_charges=140, late_payments=4, support_tickets=6, on_promo=True),
    Customer(tenure_months=15, contract="one-year", addons=5),
]


def results(name):
    return json.loads((ROOT / "reports" / name).read_text(encoding="utf-8"))


def test_exact_value_matches_the_formula_when_churn_never_changes():
    rate, margin, months = 0.03, 50.0, ECONOMICS.horizon_months
    value = expected_value(np.full((1, months), rate), margin, ECONOMICS)[0]
    keep = (1 - rate) * ECONOMICS.discount[1]
    assert value == pytest.approx(margin * (1 - keep**months) / (1 - keep))


@pytest.mark.parametrize("customer", CUSTOMERS)
def test_simulation_agrees_with_the_exact_average(customer):
    hazard = hazards(customer.frame(), MODEL, ECONOMICS.horizon_months)
    margin = customer.monthly_charges * ECONOMICS.gross_margin
    exact = expected_value(hazard, margin, ECONOMICS)[0]
    simulated = simulate_value(customer, MODEL, ECONOMICS, runs=100_000)
    assert abs(simulated.mean - exact) < 4 * simulated.standard_error
    assert simulated.p10 <= simulated.p50 <= simulated.p90


@pytest.mark.parametrize("customer", CUSTOMERS)
def test_risk_falls_with_tenure(customer):
    hazard = hazards(customer.frame(), MODEL, 36)[0]
    assert np.all(np.diff(hazard) < 0)
    assert np.all(np.diff(survival(hazard[None, :])[0]) < 0)


@pytest.mark.parametrize("customer", CUSTOMERS)
def test_drivers_add_up_to_the_gap_from_the_average_customer(customer):
    row = design_matrix(customer.frame())[0]
    average = np.array([MODEL.reference[name] for name in FEATURES])
    assert drivers(customer, MODEL).sum() == pytest.approx((row - average) @ MODEL.vector)


def test_a_price_cut_lowers_churn_but_comes_out_of_margin():
    row = rank_actions(Customer(), MODEL, ECONOMICS).set_index("key").loc["discount"]
    assert row["churn_after"] < row["churn_before"]
    assert row["net_value"] < 0


def test_actions_are_only_offered_when_they_apply():
    settled = Customer(contract="two-year", autopay=True, addons=5, support_tickets=0)
    offered = set(rank_actions(settled, MODEL, ECONOMICS)["key"])
    assert offered == {"usage_coaching", "discount"}
    assert len(ACTIONS) == 7


def test_our_fit_matches_scikit_learn():
    customers, history = simulate_histories(1_500, 24, np.random.default_rng(1))
    X, y = history_inputs(customers, history), history["churned"].to_numpy()
    ours, _ = fit_logistic(X, y)
    # Newer scikit-learn versions replace C with alpha, which is 1 / C. Both settings here mean almost no penalty.
    weak = {"alpha": 1e-10} if "alpha" in signature(LogisticRegression).parameters else {"C": 1e10}
    theirs = LogisticRegression(**weak, tol=1e-10, max_iter=10_000).fit(X, y)
    np.testing.assert_allclose(ours, [*theirs.intercept_, *theirs.coef_[0]], atol=1e-3)


def test_active_customers_are_cut_off_rather_than_labelled_as_loyal():
    customers, history = simulate_histories(2_000, 24, np.random.default_rng(2))
    months = history.groupby("customer").size()
    assert (customers["tenure_months"] == months).all()
    # Exactly one leaving event for those who left, none for those still active.
    assert (history.groupby("customer")["churned"].sum() == customers["churned"]).all()


def test_saved_results_support_the_readme():
    saved = results("results.json")
    assert saved["mean_absolute_coefficient_error"] < 0.10
    assert sum(r["inside_95_interval"] for r in saved["recovery"]) >= 8
    assert 0.93 <= results("recovery_study.json")["coverage_of_95_intervals"] <= 0.97


def test_bad_input_is_rejected():
    with pytest.raises(ValueError):
        Customer(contract="weekly")
    with pytest.raises(ValueError):
        Customer(addons=-1)


def test_every_action_is_scored_for_a_whole_group():
    customers, _ = simulate_histories(300, 12, np.random.default_rng(3))
    scored = evaluate_actions(customers, MODEL, ECONOMICS)
    assert set(scored["key"]) == {a.key for a in ACTIONS}
    assert np.isfinite(scored["net_value"]).all()
