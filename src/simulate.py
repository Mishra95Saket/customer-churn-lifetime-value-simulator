"""Lifetime value, churn drivers and retention actions for a fitted model.

The timing is the same everywhere: a customer who is active today pays at the
start of each month, then may leave at the end of it.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from features import FEATURES, Customer, design_matrix

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "model.json"


def expit(x):
    return 1.0 / (1.0 + np.exp(-x))


@dataclass(frozen=True)
class Model:
    """Fitted coefficients, plus the average customer used to explain a score."""

    intercept: float
    coefficients: dict[str, float]
    reference: dict[str, float]

    @classmethod
    def load(cls, path: Path = MODEL_PATH) -> Model:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(data["intercept"], data["coefficients"], data["reference"])

    @property
    def vector(self) -> np.ndarray:
        return np.array([self.coefficients[name] for name in FEATURES])


@dataclass(frozen=True)
class Economics:
    gross_margin: float = 0.65
    annual_discount_rate: float = 0.10
    horizon_months: int = 36

    @property
    def discount(self) -> np.ndarray:
        """What a dollar in each future month is worth today."""
        monthly = (1.0 + self.annual_discount_rate) ** (1.0 / 12.0)
        return monthly ** -np.arange(self.horizon_months, dtype=float)


def hazards(customers: pd.DataFrame, model: Model, horizon: int) -> np.ndarray:
    """Chance of leaving in each coming month, given the customer is still here.

    Only tenure moves over the forecast. Everything else stays as it is today.
    """
    fixed = model.intercept + design_matrix(customers, tenure_months=0) @ model.vector
    tenure = customers["tenure_months"].to_numpy(dtype=float)[:, None] + np.arange(horizon)
    return expit(fixed[:, None] + model.coefficients["log_tenure"] * np.log1p(tenure))


def survival(hazard: np.ndarray) -> np.ndarray:
    """Chance of still being a customer at the start of each month, plus the end."""
    start = np.ones((hazard.shape[0], 1))
    return np.concatenate([start, np.cumprod(1.0 - hazard, axis=1)], axis=1)


def expected_value(hazard: np.ndarray, margin, economics: Economics) -> np.ndarray:
    """Average lifetime value, added up exactly instead of simulated."""
    paying = survival(hazard)[:, :-1]
    return np.asarray(margin) * (paying * economics.discount).sum(axis=1)


@dataclass(frozen=True)
class Simulation:
    values: np.ndarray  # lifetime value in each simulated future
    months_paid: np.ndarray  # how long the customer lasted in each one
    worth: np.ndarray  # lifetime value after 0, 1, 2... months paid
    mean: float
    standard_error: float
    p10: float
    p50: float
    p90: float


def simulate_value(
    customer: Customer,
    model: Model,
    economics: Economics = Economics(),
    runs: int = 20_000,
    seed: int = 0,
) -> Simulation:
    """Play out the customer's future month by month, many times over."""
    horizon = economics.horizon_months
    hazard = hazards(customer.frame(), model, horizon)[0]
    leaves = np.random.default_rng(seed).random((runs, horizon)) < hazard
    months_paid = np.where(leaves.any(axis=1), leaves.argmax(axis=1) + 1, horizon)

    margin = customer.monthly_charges * economics.gross_margin
    worth = margin * np.concatenate([[0.0], np.cumsum(economics.discount)])
    values = worth[months_paid]
    p10, p50, p90 = np.percentile(values, [10, 50, 90])
    return Simulation(
        values=values,
        months_paid=months_paid,
        worth=worth,
        mean=float(values.mean()),
        standard_error=float(values.std(ddof=1) / np.sqrt(runs)),
        p10=float(p10),
        p50=float(p50),
        p90=float(p90),
    )


def constant_churn_value(customer: Customer, model: Model, economics: Economics) -> dict[str, float]:
    """The usual shortcuts, which hold this month's churn rate fixed forever.

    `textbook` is margin divided by churn rate. `same_horizon` applies the same
    fixed rate but stops at the forecast horizon and discounts, so any gap to
    the model comes only from churn changing with tenure.
    """
    rate = hazards(customer.frame(), model, 1)[0, 0]
    margin = customer.monthly_charges * economics.gross_margin
    fixed = np.full((1, economics.horizon_months), rate)
    return {
        "textbook": float(margin / rate),
        "same_horizon": float(expected_value(fixed, margin, economics)[0]),
    }


DRIVER_LABELS = {
    "Tenure": ("log_tenure",),
    "Monthly charges": ("monthly_charges_z",),
    "Contract": ("contract_one_year", "contract_two_year"),
    "Logins": ("logins_z",),
    "Add-ons": ("addons",),
    "Support tickets": ("support_tickets",),
    "Late payments": ("late_payments",),
    "Autopay": ("autopay",),
    "Promotion": ("on_promo",),
}


def drivers(customer: Customer, model: Model) -> pd.Series:
    """How each input moves this customer's churn score away from the average.

    Each figure is coefficient x (this customer - average customer) on the
    log-odds scale. They add up exactly to the difference between the two
    scores, so nothing has to be approximated.
    """
    row = dict(zip(FEATURES, design_matrix(customer.frame())[0]))
    effect = {
        label: sum(model.coefficients[f] * (row[f] - model.reference[f]) for f in names)
        for label, names in DRIVER_LABELS.items()
    }
    series = pd.Series(effect)
    return series.reindex(series.abs().sort_values(ascending=False).index)


@dataclass(frozen=True)
class Action:
    """Something you could do to keep a customer. The costs are assumptions."""

    key: str
    label: str
    applies: Callable[[pd.DataFrame], pd.Series]
    change: Callable[[pd.DataFrame], dict]
    one_time_cost: float = 0.0
    monthly_cost: float = 0.0
    price_cut: float = 0.0


ACTIONS = (
    Action(
        key="one_year_contract",
        label="Move to a one-year contract",
        applies=lambda c: c["contract"] == "month-to-month",
        change=lambda c: {"contract": "one-year"},
        one_time_cost=30.0,
    ),
    Action(
        key="two_year_contract",
        label="Move to a two-year contract",
        applies=lambda c: c["contract"] != "two-year",
        change=lambda c: {"contract": "two-year"},
        one_time_cost=80.0,
    ),
    Action(
        key="autopay",
        label="Turn on autopay",
        applies=lambda c: ~c["autopay"].astype(bool),
        change=lambda c: {"autopay": True},
        one_time_cost=10.0,
    ),
    Action(
        key="free_addon",
        label="Give one free add-on",
        applies=lambda c: c["addons"] < 5,
        change=lambda c: {"addons": c["addons"] + 1},
        monthly_cost=3.0,
    ),
    Action(
        key="fix_support",
        label="Resolve two support issues",
        applies=lambda c: c["support_tickets"] >= 1,
        change=lambda c: {"support_tickets": (c["support_tickets"] - 2).clip(lower=0)},
        one_time_cost=45.0,
    ),
    Action(
        key="usage_coaching",
        label="Coach the customer to log in more",
        applies=lambda c: c["logins_per_month"] <= 40,
        change=lambda c: {"logins_per_month": c["logins_per_month"] + 3},
        one_time_cost=25.0,
    ),
    Action(
        key="discount",
        label="Cut the price by 20%",
        applies=lambda c: c["monthly_charges"] > 0,
        change=lambda c: {"monthly_charges": c["monthly_charges"] * 0.80},
        price_cut=0.20,
    ),
)


def evaluate_actions(
    customers: pd.DataFrame, model: Model, economics: Economics = Economics()
) -> pd.DataFrame:
    """Score every action for every customer it applies to, one row per pair.

    Net value is the change in lifetime value minus what the action costs. The
    customer's cost to serve doesn't fall when the price does, so a price cut
    comes straight out of margin.
    """
    customers = customers.reset_index(drop=True)
    horizon = economics.horizon_months
    margin = customers["monthly_charges"].to_numpy(dtype=float) * economics.gross_margin
    before = hazards(customers, model, horizon)
    value_before = expected_value(before, margin, economics)
    left_before = 1.0 - survival(before)[:, -1]

    results = []
    for action in ACTIONS:
        changed = customers.assign(**action.change(customers))
        after = hazards(changed, model, horizon)
        paying_months = expected_value(after, 1.0, economics)
        lost_margin = customers["monthly_charges"].to_numpy(dtype=float) * action.price_cut
        value_after = (margin - lost_margin) * paying_months
        cost = action.one_time_cost + action.monthly_cost * paying_months
        results.append(
            pd.DataFrame(
                {
                    "customer": customers.index,
                    "key": action.key,
                    "action": action.label,
                    "churn_before": left_before,
                    "churn_after": 1.0 - survival(after)[:, -1],
                    "value_gain": value_after - value_before,
                    "cost": cost,
                    "net_value": value_after - value_before - cost,
                }
            )[action.applies(customers).to_numpy(dtype=bool)]
        )
    return pd.concat(results, ignore_index=True)


def rank_actions(
    customer: Customer, model: Model, economics: Economics = Economics()
) -> pd.DataFrame:
    """The actions open to one customer, best net value first."""
    scored = evaluate_actions(customer.frame(), model, economics)
    return scored.drop(columns="customer").sort_values("net_value", ascending=False, ignore_index=True)
