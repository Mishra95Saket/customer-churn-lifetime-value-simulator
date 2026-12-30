"""Repeat the whole experiment 200 times to see whether the model can be trusted.

    python src/recovery_study.py

One run can look good by luck. Here the data is created and fitted again and
again, with 2,000 new customers each time. If the method works, the average
estimate should sit on the true value, and the 95% intervals should contain it
about 95% of the time.
"""

from __future__ import annotations

import numpy as np

from features import FEATURES
from simulate import ROOT
from train import (
    SEED,
    TRUE_COEFFICIENTS,
    WINDOW_MONTHS,
    fit_logistic,
    history_inputs,
    simulate_histories,
    write_json,
)

REPEATS = 200
CUSTOMERS_EACH = 2_000


def main() -> None:
    truth = np.array([TRUE_COEFFICIENTS[name] for name in FEATURES])
    fitted = np.empty((REPEATS, len(FEATURES)))
    errors = np.empty_like(fitted)
    for i, stream in enumerate(np.random.SeedSequence(SEED).spawn(REPEATS)):
        customers, history = simulate_histories(
            CUSTOMERS_EACH, WINDOW_MONTHS, np.random.default_rng(stream)
        )
        beta, se = fit_logistic(history_inputs(customers, history), history["churned"])
        fitted[i], errors[i] = beta[1:], se[1:]

    covered = np.abs(fitted - truth) <= 1.96 * errors
    results = {
        "repeats": REPEATS,
        "customers_each": CUSTOMERS_EACH,
        "coverage_of_95_intervals": round(float(covered.mean()), 4),
        "largest_average_bias": round(float(np.abs(fitted.mean(axis=0) - truth).max()), 4),
        "by_input": [
            {
                "feature": name,
                "true": float(t),
                "average_estimate": round(float(m), 4),
                "coverage": round(float(c), 3),
            }
            for name, t, m, c in zip(FEATURES, truth, fitted.mean(axis=0), covered.mean(axis=0))
        ],
    }
    write_json(ROOT / "reports" / "recovery_study.json", results)
    print(f"{REPEATS} repeats of {CUSTOMERS_EACH:,} customers")
    print(f"95% intervals contained the true value {covered.mean():.1%} of the time")
    for r in results["by_input"]:
        print(f"{r['feature']:<20}{r['true']:>7.2f}{r['average_estimate']:>9.3f}{r['coverage']:>8.1%}")


if __name__ == "__main__":
    main()
