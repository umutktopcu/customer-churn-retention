"""Check how the two frozen churn models' raw scores agree with observed outcomes."""

from argparse import ArgumentParser
from functools import partial
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
import pandas as pd
import torch

from analyze_churn_errors import FEATURE_SET, METHODS, score_development
from evaluate_churn_workload import FEATURE_SETS, TORCH_THREADS, score_candidates
from evaluate_no_complaint_features import add_age_indicators
from evaluate_no_complaint_model_families import BOOSTING, build_xgboost
from evaluate_no_complaint_tabpfn import TABPFN, build_tabpfn, verified_checkpoint
from explore_training_data import DATA_PATH, prepare_development, split_active_customers


PREVALENCE = "Training prevalence"
SCORE_BINS = [0.0, 0.05, 0.20, 0.50, 0.80, 1.0]
SCORE_BANDS = ["0–5%", "5–20%", "20–50%", "50–80%", "80–100%"]
FIGURE_PATH = DATA_PATH.parents[2] / "docs" / "figures" / "churn-score-calibration.png"


def training_prevalence(predictions):
    """Assign each validation row the observed churn rate from its training folds."""
    churn = predictions["Churn"]
    folds = predictions["fold"]
    held_out = churn.groupby(folds).agg(churn_cases="sum", records="size")
    rates = (churn.sum() - held_out["churn_cases"]) / (len(churn) - held_out["records"])
    return folds.map(rates)


def summarize_calibration(predictions):
    churn = predictions["Churn"]
    scores = predictions[list(METHODS)].assign(**{PREVALENCE: training_prevalence(predictions)})
    errors = scores.sub(churn, axis="index").pow(2)
    totals = pd.DataFrame({
        "average_score": scores.mean(),
        "observed_rate": churn.mean(),
        "brier": errors.mean(),
        "brier_departed": errors.loc[churn.eq(1)].mean(),
        "brier_stayed": errors.loc[churn.eq(0)].mean(),
    })
    by_fold = errors.groupby(predictions["fold"]).mean()

    reliability = []
    for method in METHODS:
        bands = pd.cut(scores[method], SCORE_BINS, labels=SCORE_BANDS, include_lowest=True)
        grouped = predictions.assign(score=scores[method]).groupby(bands, observed=True)
        reliability.append(grouped.agg(
            records=("Churn", "size"),
            departures=("Churn", "sum"),
            average_score=("score", "mean"),
            observed_rate=("Churn", "mean"),
        ).assign(method=method))
    return totals, by_fold, pd.concat(reliability)


def save_reliability_figure(reliability):
    figure = Figure(figsize=(5.9, 5.3), layout="constrained")
    axis = figure.subplots()
    axis.plot([0, 1], [0, 1], linestyle="--", color="#9ba8b0", label="Perfect agreement")
    styles = [(BOOSTING, "#236782", "o"), (TABPFN, "#ac582f", "s")]
    for method, (label, color, marker) in zip(METHODS, styles, strict=True):
        points = reliability.loc[reliability["method"].eq(method)]
        axis.plot(points["average_score"], points["observed_rate"], linewidth=1.5, color=color, alpha=0.8)
        axis.scatter(
            points["average_score"], points["observed_rate"], s=36 + 0.12 * points["records"],
            color=color, marker=marker, label=label, alpha=0.85, edgecolors="white", linewidths=0.6,
            clip_on=False, zorder=3,
        )
    axis.set_xlim(0, 1.025)
    axis.set_ylim(0, 1.025)
    axis.set_aspect("equal", adjustable="box")
    axis.xaxis.set_major_formatter(PercentFormatter(xmax=1))
    axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    axis.set_xlabel("Average score in band")
    axis.set_ylabel("Observed churn rate")
    axis.set_title("Agreement between scores and outcomes", weight="bold", loc="left")
    axis.set_axisbelow(True)
    axis.grid(color="#dae2e8")
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, loc="lower right", markerscale=0.75)
    figure.savefig(FIGURE_PATH, dpi=170)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Path to tabpfn-v2-classifier-v2_default.ckpt")
    args = parser.parse_args()
    try:
        checkpoint = verified_checkpoint(args.checkpoint)
    except ValueError as error:
        parser.error(str(error))

    torch.set_num_threads(TORCH_THREADS)
    builders = {BOOSTING: build_xgboost, TABPFN: partial(build_tabpfn, checkpoint)}
    score = partial(score_candidates, builders=builders, feature_sets={FEATURE_SET: FEATURE_SETS[FEATURE_SET]})
    development, _ = split_active_customers(pd.read_csv(DATA_PATH))
    prepared, fold_by_record = prepare_development(development)
    prepared = add_age_indicators(prepared)
    predictions = score_development(prepared, fold_by_record.loc[prepared.index], score=score)
    totals, by_fold, reliability = summarize_calibration(predictions)

    print(f"Prepared development: {len(predictions)} records, {predictions['Churn'].sum()} departures.")
    print("\nScore and outcome agreement")
    print(totals.to_string(float_format="{:.5f}".format))
    print("\nBrier loss by validation fold")
    print(by_fold.to_string(float_format="{:.5f}".format))
    print("\nReliability by score range")
    print(reliability.to_string(float_format="{:.4f}".format))
    save_reliability_figure(reliability)


if __name__ == "__main__":
    main()
