"""Streamlit version of the simulator.

    streamlit run app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from features import CONTRACTS, Customer  # noqa: E402
from simulate import (  # noqa: E402
    Economics,
    Model,
    constant_churn_value,
    drivers,
    expected_value,
    hazards,
    rank_actions,
    simulate_value,
    survival,
)

GAIN, LOSS = "#257de0", "#ec4647"

st.set_page_config(page_title="Customer churn and lifetime value simulator", layout="wide")
start = Customer()

with st.sidebar:
    st.header("Customer")
    customer = Customer(
        tenure_months=st.slider("Months as a customer", 0, 72, start.tenure_months),
        monthly_charges=float(st.slider("Monthly charges ($)", 20, 150, int(start.monthly_charges))),
        contract=st.selectbox("Contract", CONTRACTS, index=CONTRACTS.index(start.contract)),
        logins_per_month=float(st.slider("Logins a month", 0, 40, int(start.logins_per_month))),
        addons=st.slider("Add-ons", 0, 5, start.addons),
        support_tickets=st.slider("Support tickets, last 90 days", 0, 8, start.support_tickets),
        late_payments=st.slider("Late payments, last 12 months", 0, 6, start.late_payments),
        autopay=st.checkbox("Pays by autopay", start.autopay),
        on_promo=st.checkbox("On a promotion", start.on_promo),
    )
    st.header("Money")
    economics = Economics(
        gross_margin=st.slider("Gross margin (%)", 25, 90, 65) / 100,
        annual_discount_rate=st.slider("Yearly discount rate (%)", 0, 25, 10) / 100,
        horizon_months=st.slider("Months to look ahead", 12, 60, 36, step=6),
    )
    runs = st.slider("Simulated futures", 5_000, 50_000, 20_000, step=5_000)

model = Model.load()
months = economics.horizon_months
hazard = hazards(customer.frame(), model, max(12, months))
alive = survival(hazard)[0]
margin = customer.monthly_charges * economics.gross_margin
average = float(expected_value(hazard[:, :months], margin, economics)[0])
simulation = simulate_value(customer, model, economics, runs)

st.title("Customer churn and lifetime value simulator")
st.caption("The model was trained on simulated customers, not real ones.")

a, b, c, d = st.columns([1, 1, 1, 1.4])
a.metric("Chance of leaving this month", f"{hazard[0, 0]:.1%}")
b.metric("Chance of leaving within a year", f"{1 - alive[12]:.0%}")
c.metric(f"Average value over {months} months", f"${average:,.0f}")
d.metric("Middle 80% of futures", f"${simulation.p10:,.0f} to ${simulation.p90:,.0f}")

left, right = st.columns(2)
with left:
    st.subheader("Chance they're still a customer")
    curve = pd.DataFrame({"Months from today": range(months + 1), "Still a customer": alive[: months + 1]})
    base = alt.Chart(curve).encode(
        x=alt.X(
            "Months from today:Q",
            axis=alt.Axis(values=list(range(0, months + 1, 6)), grid=False),
            scale=alt.Scale(domain=[0, months], nice=False),
        ),
        y=alt.Y("Still a customer:Q", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
        tooltip=["Months from today", alt.Tooltip("Still a customer", format=".1%")],
    )
    st.altair_chart(base.mark_area(color=GAIN, opacity=0.1) + base.mark_line(color=GAIN, strokeWidth=2))
with right:
    st.subheader("What the simulated futures are worth")
    # Group by months rather than dollars, so every bar covers the same length of time.
    edges = np.round(np.linspace(0, months, 13)).astype(int)
    low, high = simulation.worth[edges[:-1]], simulation.worth[edges[1:]]
    futures = pd.DataFrame(
        {
            "low": low,
            "high": high,
            "left": low + 0.08 * (high - low),
            "right": high - 0.08 * (high - low),
            "share": np.histogram(simulation.months_paid, bins=edges + 0.5)[0] / runs,
        }
    )
    st.altair_chart(
        alt.Chart(futures)
        .mark_rect(color=GAIN, cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("left:Q", title="Lifetime value", axis=alt.Axis(format="$,.0f", grid=False, tickCount=5)),
            x2="right:Q",
            y=alt.Y("share:Q", title="Share of futures", axis=alt.Axis(format="%")),
            y2=alt.datum(0),
            tooltip=[
                alt.Tooltip("low:Q", title="From", format="$,.0f"),
                alt.Tooltip("high:Q", title="To", format="$,.0f"),
                alt.Tooltip("share:Q", title="Share of futures", format=".1%"),
            ],
        )
    )

st.subheader("What each action is worth for this customer")
st.caption("Net value is the gain in lifetime value minus the cost. The costs are assumptions.")
ranked = rank_actions(customer, model, economics)
losers = ranked[(ranked["net_value"] < 0) & (ranked["churn_after"] < ranked["churn_before"])]
st.dataframe(
    pd.DataFrame(
        {
            "Action": ranked["action"],
            f"Leave within {months} months, before": 100 * ranked["churn_before"],
            "After": 100 * ranked["churn_after"],
            "Cost ($)": ranked["cost"],
            "Net value ($)": ranked["net_value"],
        }
    ),
    hide_index=True,
    column_config={
        f"Leave within {months} months, before": st.column_config.NumberColumn(format="%.0f%%"),
        "After": st.column_config.NumberColumn(format="%.0f%%"),
        "Cost ($)": st.column_config.NumberColumn(format="%.0f"),
        "Net value ($)": st.column_config.NumberColumn(format="%.0f"),
    },
)
if len(losers):
    st.info("Lowers churn but loses money: " + ", ".join(losers["action"].str.lower()) + ".")

st.subheader("Why the risk is what it is")
st.caption("Change in the odds of leaving, compared with the average active customer.")
reasons = drivers(customer, model).rename_axis("Detail").reset_index(name="effect")
reasons["Change in odds"] = np.exp(reasons["effect"]) - 1
st.altair_chart(
    alt.Chart(reasons)
    .mark_bar(height=16, cornerRadiusEnd=4)
    .encode(
        x=alt.X("Change in odds:Q", axis=alt.Axis(format="+%", tickCount=6), title=None),
        y=alt.Y("Detail:N", sort=None, title=None),
        color=alt.condition(alt.datum["Change in odds"] > 0, alt.value(LOSS), alt.value(GAIN)),
        tooltip=["Detail", alt.Tooltip("Change in odds", format="+.0%")],
    )
    .properties(height=28 * len(reasons))
)

fixed = constant_churn_value(customer, model, economics)
st.subheader("Compared with the usual formula")
st.table(
    pd.DataFrame(
        {
            "Method": [
                "Margin divided by this month's churn rate",
                f"The same fixed rate, stopped at {months} months and discounted",
                "This model, where the risk changes with tenure",
            ],
            "Lifetime value": [f"${v:,.0f}" for v in (fixed["textbook"], fixed["same_horizon"], average)],
        }
    ).set_index("Method")
)
st.caption(
    "The model treats the link between each action and churn as cause and effect. That hasn't been "
    "tested, so check with a real holdout group before spending money. Actions are scored one at a "
    "time, and their values can't be added together."
)
