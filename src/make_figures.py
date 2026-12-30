"""Draw the two figures used in the README.

    python src/make_figures.py

Run it after train.py and compare_actions.py. It only reads their saved results.
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from simulate import ROOT

INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, RED = "#257de0", "#ec4647"

NAMES = {
    "log_tenure": "Tenure (log)",
    "monthly_charges_z": "Monthly charges",
    "contract_one_year": "One-year contract",
    "contract_two_year": "Two-year contract",
    "logins_z": "Logins",
    "addons": "Add-ons",
    "support_tickets": "Support tickets",
    "late_payments": "Late payments",
    "autopay": "Autopay",
    "on_promo": "Promotion",
}

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Inter", "Segoe UI", "Arial", "DejaVu Sans"],
        "font.size": 11,
        "text.color": INK,
        "axes.edgecolor": AXIS,
        "xtick.color": INK_2,
        "ytick.color": INK,
        "svg.fonttype": "none",
    }
)


def tidy(ax) -> None:
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def load(name: str) -> dict:
    return json.loads((ROOT / "reports" / name).read_text(encoding="utf-8"))


def recovery_figure() -> None:
    rows = sorted(load("results.json")["recovery"], key=lambda r: r["true"])
    fig, ax = plt.subplots(figsize=(8.2, 4.6), layout="constrained")
    for y, r in enumerate(rows):
        reach = 1.96 * r["standard_error"]
        ax.plot([r["fitted"] - reach, r["fitted"] + reach], [y, y], color=BLUE, linewidth=2, solid_capstyle="round")
        ax.plot(r["fitted"], y, "o", color=BLUE, markersize=8, markeredgecolor="white", markeredgewidth=1.5,
                label="Model's estimate, with its 95% interval" if y == 0 else None)
        ax.plot(r["true"], y, "|", color=INK, markersize=17, markeredgewidth=2,
                label="True value used to create the data" if y == 0 else None)
    ax.axvline(0, color=AXIS, linewidth=1)
    ax.set_yticks(range(len(rows)), [NAMES[r["feature"]] for r in rows])
    ax.set_xlabel("Effect on the odds of leaving (log scale). Left of zero means the customer is more likely to stay.",
                  color=INK_2, fontsize=10)
    tidy(ax)
    fig.legend(loc="outside upper left", frameon=False, ncols=2, fontsize=10, labelcolor=INK_2)
    fig.savefig(ROOT / "docs" / "recovery.png", dpi=170, facecolor="white")
    plt.close(fig)


def actions_figure() -> None:
    data = load("actions.json")
    rows = data["actions"][::-1]
    labels = [r["action"] for r in rows]
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.6, 3.9), sharey=True, layout="constrained")

    drop = [-r["average_churn_change_points"] for r in rows]
    left.barh(labels, drop, color=BLUE, height=0.55)
    for y, v in enumerate(drop):
        left.text(v + 0.5, y, f"{v:.1f}", va="center", fontsize=10)
    left.set_xlim(0, max(drop) * 1.14)
    left.set_title("Customers kept who would have left\n(points, over 36 months)", loc="left", fontsize=11)

    net = [r["average_net_value"] for r in rows]
    right.barh(labels, net, color=[BLUE if v >= 0 else RED for v in net], height=0.55)
    span = max(net) - min(net)
    for y, v in enumerate(net):
        right.text(v + (0.015 if v >= 0 else -0.015) * span, y, f"{'-' if v < 0 else ''}${abs(v):,.0f}",
                   va="center", ha="left" if v >= 0 else "right", fontsize=10)
    right.axvline(0, color=AXIS, linewidth=1)
    right.set_xlim(min(net) - 0.17 * span, max(net) + 0.15 * span)
    right.set_title("Net value per customer\n(after the cost of the action)", loc="left", fontsize=11)
    right.xaxis.set_major_formatter(lambda v, _: f"{'-' if v < 0 else ''}${abs(v):,.0f}")
    for ax in (left, right):
        tidy(ax)
    fig.savefig(ROOT / "docs" / "actions.png", dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    (ROOT / "docs").mkdir(exist_ok=True)
    recovery_figure()
    actions_figure()
    print("Saved docs/recovery.png and docs/actions.png")
