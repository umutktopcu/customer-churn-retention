"""Measure rank associations among features and with churn in development data."""

from itertools import combinations

from matplotlib.figure import Figure
import pandas as pd

from explore_training_data import DATA_PATH, split_active_customers


FIGURE_PATH = DATA_PATH.parents[2] / "docs" / "figures" / "development-correlations.png"
DISPLAY_LABELS = {
    "Call Failure": "Call failures",
    "Complains": "Complaint",
    "Subscription Length": "Subscription length",
    "Charge Amount": "Charge band",
    "Seconds of Use": "Call duration",
    "Frequency of use": "Call frequency",
    "Frequency of SMS": "SMS frequency",
    "Distinct Called Numbers": "Distinct numbers",
    "Age Group": "Age group",
    "Tariff Plan": "Contractual plan",
    "Customer Value": "Customer value",
    "Churn": "Churn",
}


def measure_associations(development):
    fields = development.rename(columns=lambda name: " ".join(name.split()))
    # Status is constant in this cohort, and Age duplicates the recorded age groups.
    fields = fields[list(DISPLAY_LABELS)]
    development_corr = fields.corr(method="spearman")
    without_complaint = fields.loc[fields["Complains"].eq(0)].drop(columns="Complains")
    without_complaint_corr = without_complaint.corr(method="spearman")

    outcome = pd.DataFrame({
        "development": development_corr["Churn"],
        "no_complaint": without_complaint_corr["Churn"],
    }).drop(index="Churn")
    outcome = outcome.sort_values("development", key=lambda values: values.abs(), ascending=False)
    return outcome, development_corr


def save_correlation_figure(correlations):
    figure = Figure(figsize=(10.0, 8.3), layout="constrained")
    axis = figure.subplots()
    labels = [DISPLAY_LABELS[column] for column in correlations.columns]
    positions = range(len(labels))
    lower_triangle = [
        [correlations.iat[row, column] if column < row else float("nan") for column in positions]
        for row in positions
    ]
    heatmap = axis.imshow(lower_triangle, cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
    axis.set_title("Spearman correlations in the development cohort", pad=14, weight="bold")
    axis.set_xticks(positions, labels, rotation=45, ha="right")
    axis.set_yticks(positions, labels)
    axis.spines[:].set_visible(False)
    axis.tick_params(length=0)
    for row in positions:
        for column in range(row):
            value = correlations.iat[row, column]
            color = "white" if abs(value) >= 0.65 else "#20252b"
            axis.text(column, row, f"{value:.2f}", ha="center", va="center", color=color, fontsize=8)

    figure.colorbar(heatmap, ax=axis, shrink=0.73, label="Spearman rho")
    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURE_PATH, dpi=150)


def main():
    development, _ = split_active_customers(pd.read_csv(DATA_PATH))
    outcome, correlations = measure_associations(development)
    print("Spearman correlation with churn")
    print(outcome.to_string(float_format="{:+.3f}".format, na_rep="n/a"))

    input_pairs = [
        (left, right, correlations.loc[left, right])
        for left, right in combinations(outcome.index, 2)
    ]
    strongest_pairs = sorted(input_pairs, key=lambda pair: abs(pair[2]), reverse=True)[:5]
    print("\nLargest absolute correlations between input fields")
    for left, right, rho in strongest_pairs:
        print(f"{left} and {right}: {rho:+.3f}")

    save_correlation_figure(correlations)


if __name__ == "__main__":
    main()
