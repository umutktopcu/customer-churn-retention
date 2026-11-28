"""Describe how the frozen holdout rankings respond to alternative outreach capacities."""

from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser

from matplotlib.figure import Figure
import pandas as pd

from evaluate_baselines import CONTACT_CAPACITY_PERCENT
from evaluate_holdout import rank_holdout
from evaluate_logistic_models import BASELINE_NAME, CORE_NAME
from explore_training_data import DATA_PATH, split_active_customers


CAPACITY_PERCENTS = (5, CONTACT_CAPACITY_PERCENT, 15, 20)
FIGURE_PATH = DATA_PATH.parents[2] / "docs" / "figures" / "retention-capacity.png"


def compare_capacities(holdout, rankings, contact_cost, retained_value, prevented_fraction):
    churn_cases = int(holdout["Churn"].sum())
    rows = []
    for capacity_percent in CAPACITY_PERCENTS:
        contacts = len(holdout) * capacity_percent // 100
        for method, ranking in rankings.items():
            captured = int(ranking.head(contacts)["Churn"].sum())
            expected_prevented = captured * prevented_fraction
            total_cost = contacts * contact_cost
            break_even = total_cost / (captured * retained_value) if captured else float("nan")
            rows.append({
                "method": method,
                "capacity_percent": capacity_percent,
                "contacts": contacts,
                "captured": captured,
                "precision": captured / contacts,
                "recall": captured / churn_cases,
                "expected_prevented": expected_prevented,
                "net_value": expected_prevented * retained_value - total_cost,
                "break_even_fraction": break_even,
            })

    return pd.DataFrame(rows)


def save_capacity_figure(results, churn_cases):
    figure = Figure(figsize=(8.6, 4.6), layout="constrained")
    axis = figure.subplots()
    display = {
        BASELINE_NAME: ("Complaint and usage rule", "#ac582f", "s"),
        CORE_NAME: ("Logistic regression", "#236782", "o"),
    }
    for method, (label, color, marker) in display.items():
        series = results.loc[results["method"].eq(method)]
        axis.plot(series["contacts"], series["captured"], label=label, color=color, marker=marker, linewidth=2)

    capacities = results[["contacts", "capacity_percent"]].drop_duplicates()
    labels = [f"{contacts}\n({percent}%)" for contacts, percent in capacities.itertuples(index=False, name=None)]
    axis.set_xticks(capacities["contacts"], labels)
    axis.set_xlabel("Records selected (nominal share of eligible records)")
    axis.set_ylabel("Observed churn cases captured")
    axis.set_title("Churn cases captured as outreach capacity increases", weight="bold", loc="left")
    axis.set_ylim(0, churn_cases + 1)
    axis.set_axisbelow(True)
    axis.grid(axis="y", color="#dae2e8")
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, loc="lower right")
    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURE_PATH, dpi=160)


def main():
    parser = ArgumentParser(description=__doc__, formatter_class=ArgumentDefaultsHelpFormatter)
    parser.add_argument("--contact-cost", type=float, default=1.0, help="Average cost per targeted record.")
    parser.add_argument("--retained-value", type=float, default=20.0, help="Contribution per prevented departure.")
    parser.add_argument("--prevented-fraction", type=float, default=0.15,
                        help="Assumed fraction of would-be departures prevented by outreach.")
    args = parser.parse_args()
    if not 0 <= args.contact_cost < float("inf") or not 0 < args.retained_value < float("inf"):
        parser.error("Contact cost must be nonnegative and retained value must be positive and finite.")
    if not 0 <= args.prevented_fraction <= 1:
        parser.error("Prevented fraction must be between 0 and 1.")

    development, holdout = split_active_customers(pd.read_csv(DATA_PATH))
    holdout, rankings = rank_holdout(development, holdout)
    results = compare_capacities(holdout, rankings, args.contact_cost, args.retained_value, args.prevented_fraction)
    print(f"Scenario assumptions: cost {args.contact_cost:g}, value {args.retained_value:g}, "
          f"prevented fraction {args.prevented_fraction:.1%}")
    print(results.to_string(index=False, formatters={
        "precision": "{:.2%}".format,
        "recall": "{:.2%}".format,
        "expected_prevented": "{:.2f}".format,
        "net_value": "{:+.2f}".format,
        "break_even_fraction": "{:.2%}".format,
    }))
    save_capacity_figure(results, int(holdout["Churn"].sum()))


if __name__ == "__main__":
    main()
