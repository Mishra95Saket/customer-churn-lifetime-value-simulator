"""Create simulated customers, fit the churn model and check it.

Run from the project folder:

    python src/train.py

It writes model.json (read by both apps), copies the same model into
churn_simulator.html and saves every number quoted in the README to
reports/results.json.
"""

from __future__ import annotations

import json
import re
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

from features import FEATURES, design_matrix
from simulate import MODEL_PATH, ROOT, expit

SEED = 2026
CUSTOMERS = 8_000
WINDOW_MONTHS = 48
TEST_SHARE = 0.25

# The truth the model has to find. These values create the data and are never
# shown to the fitting step.
TRUE_INTERCEPT = -3.0
TRUE_COEFFICIENTS = {
    "log_tenure": -0.35,
    "monthly_charges_z": 0.30,
    "contract_one_year": -0.80,
    "contract_two_year": -1.60,
    "logins_z": -0.40,
    "addons": -0.15,
    "support_tickets": 0.28,
    "late_payments": 0.35,
    "autopay": -0.30,
    "on_promo": 0.25,
}


def draw_customers(n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Made-up customers whose details stay the same while they are observed."""
    return pd.DataFrame(
        {
            "tenure_months": 0,
            "monthly_charges": rng.normal(70, 25, n).clip(20, 150).round(2),
            "contract": rng.choice(
                ["month-to-month", "one-year", "two-year"], size=n, p=[0.55, 0.25, 0.20]
            ),
            "logins_per_month": rng.gamma(4.0, 3.0, n).clip(0, 40).round(),
            "addons": rng.binomial(5, 0.30, n),
            "support_tickets": rng.poisson(0.8, n),
            "late_payments": rng.poisson(0.4, n),
            "autopay": rng.random(n) < 0.55,
            "on_promo": rng.random(n) < 0.25,
        }
    )


def simulate_histories(
    n: int, window_months: int, rng: np.random.Generator
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Follow each customer from sign-up until they leave or the window closes.

    Returns the customers and a table with one row per customer per month. A
    customer who is still active at the end simply stops producing rows. They
    are never labelled as someone who stayed, because we don't know that.
    """
    customers = draw_customers(n, rng)
    beta = np.array([TRUE_COEFFICIENTS[name] for name in FEATURES])
    fixed = TRUE_INTERCEPT + design_matrix(customers, tenure_months=0) @ beta
    months_available = rng.integers(1, window_months + 1, size=n)  # sign-up dates vary

    active = np.arange(n)
    rows = []
    for tenure in range(window_months):
        active = active[months_available[active] > tenure]
        hazard = expit(fixed[active] + TRUE_COEFFICIENTS["log_tenure"] * np.log1p(tenure))
        churned = rng.random(active.size) < hazard
        rows.append(
            pd.DataFrame(
                {"customer": active, "tenure_months": tenure, "churned": churned, "true_hazard": hazard}
            )
        )
        active = active[~churned]

    history = pd.concat(rows, ignore_index=True)
    last = history.groupby("customer").agg(months=("tenure_months", "size"), churned=("churned", "any"))
    customers["tenure_months"] = last["months"]
    customers["churned"] = last["churned"]
    return customers, history


def history_inputs(customers: pd.DataFrame, history: pd.DataFrame) -> np.ndarray:
    details = customers.loc[history["customer"]].reset_index(drop=True)
    return design_matrix(details, tenure_months=history["tenure_months"].to_numpy())


def fit_logistic(X: np.ndarray, y: np.ndarray, steps: int = 50) -> tuple[np.ndarray, np.ndarray]:
    """Plain logistic regression by Newton's method, with standard errors.

    With one row per customer per month, this is the maximum likelihood fit of a
    discrete-time survival model. Element 0 of each result is the intercept.
    """
    A = np.column_stack([np.ones(len(X)), X])
    y = np.asarray(y, dtype=float)
    beta = np.zeros(A.shape[1])
    beta[0] = np.log(y.mean() / (1.0 - y.mean()))
    for _ in range(steps):
        p = expit(A @ beta)
        information = (A * (p * (1.0 - p))[:, None]).T @ A
        step = np.linalg.solve(information, A.T @ (y - p))
        beta += step
        if np.abs(step).max() < 1e-10:
            return beta, np.sqrt(np.diag(np.linalg.inv(information)))
    raise RuntimeError("The logistic regression didn't converge")


def fit_boosting(X: np.ndarray, y: np.ndarray, groups: np.ndarray):
    """Gradient boosting, tuned by cross-validation that keeps customers whole."""
    folds = list(GroupKFold(n_splits=3).split(X, y, groups))
    best_loss, best = np.inf, None
    for rate, leaves, smallest in product((0.03, 0.08), (4, 8, 16), (100, 400)):
        settings = {
            "learning_rate": rate,
            "max_leaf_nodes": leaves,
            "min_samples_leaf": smallest,
            "max_iter": 150,
            "early_stopping": False,
            "random_state": SEED,
        }
        losses = []
        for train, check in folds:
            model = HistGradientBoostingClassifier(**settings).fit(X[train], y[train])
            losses.append(log_loss(y[check], model.predict_proba(X[check])[:, 1]))
        if np.mean(losses) < best_loss:
            best_loss, best = np.mean(losses), settings
    return HistGradientBoostingClassifier(**best).fit(X, y), best


def scores(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    return {
        "auc": round(float(roc_auc_score(y, p)), 4),
        "brier": round(float(brier_score_loss(y, p)), 5),
        "log_loss": round(float(log_loss(y, p)), 5),
    }


def calibration(y: np.ndarray, p: np.ndarray) -> list[dict[str, float]]:
    table = pd.DataFrame({"actual": np.asarray(y, dtype=float), "predicted": p})
    table["decile"] = pd.qcut(table["predicted"].rank(method="first"), 10, labels=range(1, 11))
    grouped = table.groupby("decile", observed=True)[["predicted", "actual"]].mean()
    return [
        {"decile": int(d), "predicted": round(float(r.predicted), 5), "actual": round(float(r.actual), 5)}
        for d, r in grouped.iterrows()
    ]


def embed_model(html_path: Path, model: dict) -> None:
    """Copy the model into the browser version so the page needs no other files."""
    if not html_path.exists():
        return
    block = re.compile(r'(<script type="application/json" id="model">).*?(</script>)', re.DOTALL)
    html = html_path.read_text(encoding="utf-8")
    new, count = block.subn(lambda m: m[1] + "\n" + json.dumps(model, indent=2) + "\n" + m[2], html)
    if count != 1:
        raise RuntimeError(f"Expected one model block in {html_path.name}, found {count}")
    html_path.write_text(new, encoding="utf-8", newline="\n")


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")


def main() -> None:
    rng = np.random.default_rng(SEED)
    customers, history = simulate_histories(CUSTOMERS, WINDOW_MONTHS, rng)
    X = history_inputs(customers, history)
    y = history["churned"].to_numpy()

    # Split by customer, not by row. Otherwise the same person's months would
    # end up on both sides and flatter the results.
    held_out = rng.permutation(CUSTOMERS)[: int(CUSTOMERS * TEST_SHARE)]
    test = history["customer"].isin(held_out).to_numpy()

    beta, se = fit_logistic(X[~test], y[~test])
    boosting, settings = fit_boosting(X[~test], y[~test], history["customer"].to_numpy()[~test])

    p_logistic = expit(beta[0] + X[test] @ beta[1:])
    p_boosting = boosting.predict_proba(X[test])[:, 1]
    p_truth = history["true_hazard"].to_numpy()[test]

    recovery = [
        {
            "feature": name,
            "true": TRUE_COEFFICIENTS[name],
            "fitted": round(float(b), 4),
            "standard_error": round(float(s), 4),
            "inside_95_interval": bool(abs(b - TRUE_COEFFICIENTS[name]) <= 1.96 * s),
        }
        for name, b, s in zip(FEATURES, beta[1:], se[1:])
    ]
    errors = [abs(r["fitted"] - r["true"]) for r in recovery]

    still_active = customers[~customers["churned"]]
    model = {
        "note": "Fitted on simulated customers by src/train.py. Don't edit by hand.",
        "intercept": float(beta[0]),
        "coefficients": {name: float(b) for name, b in zip(FEATURES, beta[1:])},
        "reference": {
            name: float(v) for name, v in zip(FEATURES, design_matrix(still_active).mean(axis=0))
        },
    }
    write_json(MODEL_PATH, model)
    embed_model(ROOT / "churn_simulator.html", model)

    results = {
        "seed": SEED,
        "customers": CUSTOMERS,
        "window_months": WINDOW_MONTHS,
        "customer_months": len(history),
        "customers_who_left": int(customers["churned"].sum()),
        "still_active_at_end": int((~customers["churned"]).sum()),
        "monthly_churn_rate": round(float(y.mean()), 5),
        "customers_in_training": CUSTOMERS - len(held_out),
        "customers_held_out": len(held_out),
        "customer_months_in_training": int((~test).sum()),
        "recovery": recovery,
        "mean_absolute_coefficient_error": round(float(np.mean(errors)), 4),
        "held_out_scores": {
            "logistic": scores(y[test], p_logistic),
            "gradient_boosting": scores(y[test], p_boosting),
            "true_churn_chances": scores(y[test], p_truth),
        },
        "gradient_boosting_settings": settings,
        "calibration": calibration(y[test], p_logistic),
    }
    write_json(ROOT / "reports" / "results.json", results)

    print(f"{len(history):,} customer-months from {CUSTOMERS:,} simulated customers")
    print(f"{results['still_active_at_end']:,} were still active when the window closed\n")
    print(f"{'input':<20}{'true':>8}{'fitted':>10}{'std error':>11}")
    for r in recovery:
        print(f"{r['feature']:<20}{r['true']:>8.2f}{r['fitted']:>10.3f}{r['standard_error']:>11.3f}")
    print(f"\nmean absolute error across the {len(recovery)} coefficients: {np.mean(errors):.3f}\n")
    print(pd.DataFrame(results["held_out_scores"]).T.to_string())


if __name__ == "__main__":
    main()
