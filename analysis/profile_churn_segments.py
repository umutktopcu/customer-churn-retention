"""Explore churn patterns in the development cohort and plot two usage measures."""

from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
import pandas as pd

from explore_training_data import DATA_PATH, split_active_customers


FIGURE_PATH = DATA_PATH.parents[2] / "docs" / "figures" / "usage-churn-no-complaint.png"
SEGMENT_FEATURES = ("Subscription Length", "Seconds of Use", "Distinct Called Numbers")


def summarize_bands(records, feature):
    """Attempt four equal-sized bands and keep equal feature values together."""
    bands = pd.qcut(records[feature], q=4, duplicates="drop")
    summary = records.groupby(bands, observed=True).agg(
        minimum=(feature, "min"),
        maximum=(feature, "max"),
        records=("Churn", "size"),
        churn_cases=("Churn", "sum"),
    )
    summary["churn_rate"] = summary["churn_cases"] / summary["records"]
    return summary.reset_index(drop=True)


def save_usage_figure(band_summaries):
    figure = Figure(figsize=(10.4, 4.4), layout="constrained")
    figure.suptitle("Observed churn among records without a complaint", weight="bold")
    axes = figure.subplots(1, 2, sharey=True)
    usage_features = ("Seconds of Use", "Distinct Called Numbers")
    max_rate = max(band_summaries[feature]["churn_rate"].max() for feature in usage_features)

    for axis, feature in zip(axes, usage_features):
        summary = band_summaries[feature]
        axis.set_title(feature)
        bars = axis.bar(summary.index, summary["churn_rate"], width=0.66, color="#236782")
        range_labels = [f"{low:,}–{high:,}" for low, high in zip(summary.minimum, summary.maximum)]
        count_labels = [f"{churn}/{total}" for churn, total in zip(summary.churn_cases, summary.records)]
        axis.set_xticks(summary.index, range_labels)
        axis.set_xlabel("Observed values in each band")
        axis.bar_label(bars, labels=count_labels, padding=4, fontsize=9)
        axis.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        axis.set_ylim(0, max_rate * 1.25)
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#dae2e8")
        axis.spines[["top", "right"]].set_visible(False)

    axes[0].set_ylabel("Churn rate")
    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURE_PATH, dpi=160)


def main():
    development, _ = split_active_customers(pd.read_csv(DATA_PATH))
    development = development.rename(columns=lambda name: " ".join(name.split()))
    no_complaint = development.loc[development["Complains"].eq(0)]
    churn_cases = no_complaint["Churn"].sum()
    print(f"Development records without a complaint: {len(no_complaint):,}, {churn_cases} churn cases")

    band_summaries = {}
    for feature in SEGMENT_FEATURES:
        summary = summarize_bands(no_complaint, feature)
        band_summaries[feature] = summary
        print(f"\n{feature} among records without a complaint")
        print(summary.to_string(index=False, formatters={"churn_rate": "{:.2%}".format}))

    print("\nSpearman correlations in development data")
    for left, right in [("Seconds of Use", "Frequency of use"), ("Frequency of SMS", "Customer Value")]:
        correlation = development[[left, right]].corr(method="spearman").loc[left, right]
        print(f"{left} and {right}: {correlation:.3f}")

    charge_counts = development["Charge Amount"].value_counts().sort_index()
    print(f"\nCharge Amount counts:\n{charge_counts.to_string()}")

    # Average within each profile so repeated rows carry the same weight as one profile.
    profile_keys = development.columns.drop("Churn").tolist()
    profile_rates = development.groupby(profile_keys, dropna=False)["Churn"].mean()
    complaint_summary = profile_rates.groupby(level="Complains").agg(profiles="size", churn_rate="mean")
    print("\nComplaint rates with one vote per profile")
    print(complaint_summary.to_string(formatters={"churn_rate": "{:.2%}".format}))
    save_usage_figure(band_summaries)


if __name__ == "__main__":
    main()
