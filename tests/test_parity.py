"""The Python and browser versions must give the same answers.

This pulls the JavaScript straight out of churn_simulator.html, so it always
tests the page people open. It needs Node.js and is skipped without it.
"""

import json
import re
import shutil
import subprocess
from dataclasses import asdict

import pytest

from features import Customer
from simulate import (
    MODEL_PATH,
    ROOT,
    Economics,
    Model,
    constant_churn_value,
    drivers,
    expected_value,
    hazards,
    rank_actions,
)

HTML = (ROOT / "churn_simulator.html").read_text(encoding="utf-8")
CASES = {
    "new and at risk": Customer(),
    "loyal and locked in": Customer(
        tenure_months=48, contract="two-year", autopay=True, logins_per_month=22, support_tickets=0, late_payments=0
    ),
    "about to walk": Customer(
        tenure_months=0, monthly_charges=130, logins_per_month=1, addons=0, support_tickets=7, late_payments=5, on_promo=True
    ),
    "middle of the road": Customer(
        tenure_months=14, monthly_charges=70, contract="one-year", logins_per_month=12, addons=2, support_tickets=1, late_payments=0
    ),
}
ECONOMICS = Economics()
RUNS = 100_000


def script(name: str) -> str:
    return re.search(rf'<script[^>]*id="{name}">(.*?)</script>', HTML, re.DOTALL)[1]


@pytest.fixture(scope="module")
def browser():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js isn't installed")
    program = f"""
    {script("engine")}
    const model = {script("model")};
    const e = {json.dumps(asdict(ECONOMICS))};
    const cases = {json.dumps({k: asdict(c) for k, c in CASES.items()})};
    const out = {{}};
    for (const [name, c] of Object.entries(cases)) {{
      const hazard = Engine.hazards(c, model, e.horizon_months);
      const margin = c.monthly_charges * e.gross_margin;
      const sim = Engine.simulate(c, model, e, {RUNS});
      out[name] = {{ hazard, exact: Engine.expectedValue(hazard, margin, e), simulated: sim.mean,
        fixed: Engine.constantChurn(c, model, e), drivers: Engine.drivers(c, model),
        actions: Engine.rankActions(c, model, e) }};
    }}
    console.log(JSON.stringify(out));
    """
    done = subprocess.run([node, "-e", program], capture_output=True, text=True, check=True, encoding="utf-8")
    return json.loads(done.stdout)


def test_the_page_carries_the_current_model():
    assert json.loads(script("model")) == json.loads(MODEL_PATH.read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", CASES)
def test_both_versions_agree(browser, name):
    customer, model, js = CASES[name], Model.load(), browser[name]
    hazard = hazards(customer.frame(), model, ECONOMICS.horizon_months)
    margin = customer.monthly_charges * ECONOMICS.gross_margin
    exact = expected_value(hazard, margin, ECONOMICS)[0]

    assert js["hazard"] == pytest.approx(hazard[0], rel=1e-12)
    assert js["exact"] == pytest.approx(exact, rel=1e-12)
    # The two languages draw different random numbers, so this only has to be close.
    assert js["simulated"] == pytest.approx(exact, rel=0.01)
    assert js["fixed"] == pytest.approx(constant_churn_value(customer, model, ECONOMICS), rel=1e-12)

    ours = drivers(customer, model)
    assert {d["label"]: d["effect"] for d in js["drivers"]} == pytest.approx(ours.to_dict(), abs=1e-12)

    ranked = rank_actions(customer, model, ECONOMICS)
    assert [a["key"] for a in js["actions"]] == ranked["key"].tolist()
    assert [a["net_value"] for a in js["actions"]] == pytest.approx(ranked["net_value"].tolist(), rel=1e-9)
    assert [a["cost"] for a in js["actions"]] == pytest.approx(ranked["cost"].tolist(), rel=1e-9)
