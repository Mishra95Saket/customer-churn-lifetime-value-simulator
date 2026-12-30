# Customer Churn and Lifetime Value Simulator

> **Draft.** The code isn't in this repository yet. The results below come from the original run in August 2026 and will be checked again against the code before this goes public.

This tool estimates when a customer is likely to leave and what that customer is worth until then. Enter one customer's details and you get a churn risk, a range for lifetime value, the reasons behind both, and seven retention actions ranked by what each one returns after its cost.

**All the data is simulated.** There are no real customers in it, and nothing from any employer.

## What goes in, what comes out

| You enter | You get |
|---|---|
| Tenure, monthly charges and contract type | Monthly and yearly churn probability |
| Logins, add-ons, support tickets, late payments, autopay and promotions | The factors pushing this customer to stay or leave |
| Gross margin, discount rate and forecast length | Expected lifetime value, with a low, middle and high estimate (10th, 50th and 90th percentiles) |
| Number of simulation runs | Seven retention actions ranked by net dollar value |

## How it works

**It models time, not a yes or no.** A customer who is still active today may leave next month, so labeling that customer "stayed" skews the model. Instead, the data has one row per customer per month (182,886 rows), and a logistic regression estimates the chance of leaving in each month. This is a discrete-time survival model.

**It simulates instead of using the usual formula.** Lifetime value is often worked out as margin divided by churn rate, which assumes the rate never changes. Here the risk falls as tenure grows. The tool runs 20,000 month-by-month paths for a customer, updates the risk along the way and discounts future dollars. You get a spread of outcomes, not one number.

**It ranks actions by money.** Each retention action is simulated again and scored as the gain in lifetime value minus its cost. Discounts lowered churn and still came last, because they gave up too much margin.

## Checks from the August 2026 run

| Check | Result |
|---|---|
| Can the model recover the coefficients used to create the data? | Mean absolute error of 0.075 |
| AUC, logistic regression vs gradient boosting | 0.7285 vs 0.7065 |
| Brier score (lower is better), logistic regression vs gradient boosting | 0.00858 vs 0.00867 |
| Do the Python and JavaScript versions agree on lifetime value? | Within 0.2% on four test customers |

Logistic regression was always likely to win here, because the simulated data was built from a logistic model. This doesn't show which one would do better on real customers.

## Run it

In a browser, with nothing to install: open `churn_simulator.html`.

With Streamlit:

```bash
pip install -r requirements.txt
python src/train.py      # creates the data, fits the model and writes model.json
streamlit run app.py
```

To check that the Python and JavaScript versions still match:

```bash
python tests/test_parity.py
```

## Files

| File | What it does |
|---|---|
| `churn_simulator.html` | Browser version, works offline |
| `app.py` | Streamlit version |
| `model.json` | Fitted coefficients, read by both versions |
| `src/features.py` | Defines the model's inputs in one place |
| `src/train.py` | Simulates the data, fits the survival model and checks it |
| `src/simulate.py` | Lifetime value simulation, driver breakdown and action ranking |
| `tests/test_parity.py` | Checks the Python version against the JavaScript one |

## Limits

- The data is simulated. The method can be reused on real data, but the numbers can't.
- The model treats the link between each action and churn as cause and effect. That hasn't been tested, so a real holdout group should come before any spending.
- Actions are scored one at a time. Their gains can't be added together.
- Each action's effect is assumed to last for the whole forecast.
- The range for lifetime value leaves out the uncertainty in the model's own coefficients.

## Where else this could apply

Insurance policy lapse and health-plan membership share two features with this problem: many customers are still active when you look, and the risk changes with tenure. I haven't run this simulator on either one.
