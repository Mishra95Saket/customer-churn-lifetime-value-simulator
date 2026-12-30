# Customer Churn and Lifetime Value Simulator

This tool estimates when a customer is likely to leave and what that customer is worth until then. Enter one customer's details and you get a churn risk, a range for lifetime value, the reasons behind both, and seven retention actions ranked by what each one returns after its cost.

**All the data is simulated.** There are no real customers in it, and nothing from any employer.

![The browser version, showing one customer's risk, value and ranked actions](docs/screenshot.png)

## What it found

- **A discount lowered churn and still lost money.** A 20% price cut kept 3.0 more customers out of every 100 over 36 months, but it cost $343 per customer. It didn't pay off for a single one of the 5,447 active customers.
- **Contracts returned the most.** Moving monthly customers to a one-year contract was worth $124 each, after a $30 incentive.
- **The usual formula undervalues new customers.** In a customer's first three months, assuming today's churn rate will last forever understates 36-month value by 12% on average.

![What each action does to churn, and what it is worth](docs/actions.png)

Each bar is an average over the customers that action applies to. These findings describe simulated customers, so they depend on the effects built into the data and on the costs I assumed. You can change the costs in `src/simulate.py`.

## How it works

**It models time, not a yes or no.** A customer who is still active today may leave next month, so labeling that customer "stayed" skews the model. Instead, the data has one row per customer per month: 148,192 rows from 8,000 customers. A logistic regression then estimates the chance of leaving in each month. This is a discrete-time survival model.

**It simulates a range, not one number.** Lifetime value is often worked out as margin divided by churn rate, which assumes the rate never changes. Here the risk falls as tenure grows. The tool plays out 20,000 month-by-month futures for a customer and shows how widely they spread. The average can also be added up exactly, and a test checks that the two agree.

**It ranks actions by money.** Each action is scored as the gain in lifetime value minus its cost. All seven lower churn, so churn alone hides the fact that two of the seven lose money on average.

## Can the model be trusted?

The data was created with known effects, so there is a right answer to check against.

| Check | Result |
|---|---|
| Mean error across the 10 coefficients | 0.035 |
| 95% intervals that contained the true value, over 200 repeats | 94.7% |
| AUC on 2,000 customers the model never saw | 0.738 |
| AUC for gradient boosting on the same customers | 0.732 |
| Best possible AUC, using each customer's true chance of leaving | 0.739 |

![The model's estimates next to the true values](docs/recovery.png)

Logistic regression had a head start, because the simulated data was built from a logistic model. On real customers the order could change.

## Run it

**In a browser:** download `churn_simulator.html` and open it. There's nothing to install.

**With Streamlit:**

```bash
pip install -r requirements.txt
streamlit run app.py
```

**To rebuild every number on this page:**

```bash
python src/train.py             # creates the customers and fits the model
python src/compare_actions.py   # scores the seven actions
python src/recovery_study.py    # repeats the experiment 200 times
python src/make_figures.py      # draws the charts
python -m pytest                # runs the checks
```

The random seeds are fixed, so you should get the same results. One test compares the Python and browser versions and needs [Node.js](https://nodejs.org). It's skipped if you don't have it.

## Files

| File | What it does |
|---|---|
| `churn_simulator.html` | Browser version, works offline |
| `app.py` | Streamlit version |
| `model.json` | The fitted model, used by both |
| `src/features.py` | Defines the model's inputs in one place |
| `src/train.py` | Simulates the customers, fits the model and scores it |
| `src/simulate.py` | Lifetime value, reasons and action ranking |
| `src/compare_actions.py` | Scores the actions across all active customers |
| `src/recovery_study.py` | Repeats the experiment to test the method |
| `reports/` | Saved results behind the numbers above |
| `tests/` | Checks on the model, both apps and this page |

## Limits

- The data is simulated. The method can be reused on real data, but the numbers can't.
- The model treats the link between each action and churn as cause and effect. That hasn't been tested, so a real holdout group should come before any spending.
- Actions are scored one at a time. Their gains can't be added together.
- A customer's details stay the same over the forecast. Only tenure changes.
- The range for lifetime value leaves out the uncertainty in the model's own coefficients.

## Where else this could apply

Insurance policy lapse and health-plan membership share two features with this problem: many customers are still active when you look, and the risk changes with tenure. I haven't run this simulator on either one.

## About this version

I first built this project in August 2026, and that code is no longer available. This version was rebuilt from the original notes in December 2026. Claude, an AI assistant, wrote the code.

The first version reported 182,886 customer-months and a mean coefficient error of 0.075. Those figures can't be reproduced, so please use the ones on this page.
