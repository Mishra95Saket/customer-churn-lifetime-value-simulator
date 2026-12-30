"""The model's inputs, defined in one place.

Training, simulation, the Streamlit app and the tests all import this file, so
each input has a single definition on the Python side. The browser version has
its own copy in JavaScript, and tests/test_parity.py checks that both give the
same answers.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

CONTRACTS = ("month-to-month", "one-year", "two-year")

# These are set by hand rather than estimated from the data, so nothing about
# the held-out customers can leak into training.
CHARGES_MEAN, CHARGES_SD = 70.0, 25.0
LOGINS_MEAN, LOGINS_SD = 12.0, 6.0

FEATURES = (
    "log_tenure",
    "monthly_charges_z",
    "contract_one_year",
    "contract_two_year",
    "logins_z",
    "addons",
    "support_tickets",
    "late_payments",
    "autopay",
    "on_promo",
)

_COUNTS = (
    "tenure_months",
    "monthly_charges",
    "logins_per_month",
    "addons",
    "support_tickets",
    "late_payments",
)


@dataclass(frozen=True)
class Customer:
    """One customer, described the way the apps ask for it."""

    tenure_months: int = 3
    monthly_charges: float = 80.0
    contract: str = "month-to-month"
    logins_per_month: float = 8.0
    addons: int = 1
    support_tickets: int = 2  # last 90 days
    late_payments: int = 1  # last 12 months
    autopay: bool = False
    on_promo: bool = False

    def __post_init__(self) -> None:
        if self.contract not in CONTRACTS:
            raise ValueError(f"contract must be one of {CONTRACTS}, not {self.contract!r}")
        for name in _COUNTS:
            if getattr(self, name) < 0:
                raise ValueError(f"{name} can't be negative")

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame([asdict(self)])


def design_matrix(customers: pd.DataFrame, tenure_months=None) -> np.ndarray:
    """Turn customers into model inputs, one row each, in the order of FEATURES.

    `tenure_months` replaces the customers' own tenure when it is given. Tenure
    counts completed months, so a customer in their first month has tenure 0.
    """
    tenure = customers["tenure_months"] if tenure_months is None else tenure_months
    tenure = np.broadcast_to(np.asarray(tenure, dtype=float), (len(customers),))
    contract = customers["contract"].to_numpy()
    columns = {
        "log_tenure": np.log1p(tenure),
        "monthly_charges_z": (customers["monthly_charges"] - CHARGES_MEAN) / CHARGES_SD,
        "contract_one_year": contract == "one-year",
        "contract_two_year": contract == "two-year",
        "logins_z": (customers["logins_per_month"] - LOGINS_MEAN) / LOGINS_SD,
        "addons": customers["addons"],
        "support_tickets": customers["support_tickets"],
        "late_payments": customers["late_payments"],
        "autopay": customers["autopay"],
        "on_promo": customers["on_promo"],
    }
    return np.column_stack([np.asarray(columns[name], dtype=float) for name in FEATURES])
