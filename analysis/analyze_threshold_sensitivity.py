"""Measure how frozen churn models respond to changes in their decision cutoffs."""

from argparse import ArgumentParser
from functools import partial
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
import pandas as pd
import torch

from analyze_churn_errors import FEATURE_SET, METHODS, RECALL_TARGET
from evaluate_churn_workload import FEATURE_SETS, TORCH_THREADS, apply_cutoffs, score_candidates
from evaluate_complaint_signal import compare_recall_targets
from evaluate_no_complaint_features import add_age_indicators
from evaluate_no_complaint_model_families import BOOSTING, build_xgboost
from evaluate_no_complaint_protocol import score_inner_folds, summarize_results
from evaluate_no_complaint_tabpfn import TABPFN, build_tabpfn, verified_checkpoint
from explore_training_data import DATA_PATH, prepare_development, split_active_customers


TARGETS = (0.70, 0.75, RECALL_TARGET, 0.85, 0.90)
COUNTS = ["churn_caught", "false_alarms", "no_complaint_caught"]
FIGURE_PATH = DATA_PATH.parents[2] / "docs" / "figures" / "churn-threshold-sensitivity.png"


def omit_one_departure(inner_scores, validation, outer_scores, reference):
    """Vary only the inner cutoff sample and keep the outer predictions fixed."""
    reference_counts = reference.set_index("method")[COUNTS]
    changes = []
    for index in inner_scores.index[inner_scores["Churn"].eq(1)]:
        cutoffs = compare_recall_targets(
            inner_scores.drop(index), methods=METHODS, recall_targets=(RECALL_TARGET,),
        )
        counts = pd.DataFrame(apply_cutoffs(validation, outer_scores, cutoffs)).set_index("method")[COUNTS]
        delta = counts.sub(reference_counts)
        changes.append(delta.assign(changed=delta[["churn_caught", "false_alarms"]].ne(0).any(axis=1)))
    return pd.concat(changes)


def evaluate_sensitivity(prepared, membership, *, score):
    decisions, perturbations = [], []
    for fold, validation in prepared.groupby(membership):
        training = prepared.loc[membership.ne(fold)]
        inner_scores = score_inner_folds(training, membership, score_candidates=score)
        cutoffs = compare_recall_targets(inner_scores, methods=METHODS, recall_targets=TARGETS)
        outer_scores = score(training, validation)
        decision = pd.DataFrame(apply_cutoffs(validation, outer_scores, cutoffs))
        decisions.append(decision.assign(fold=fold, score_cutoff=cutoffs["score_cutoff"]))
        reference = decision.loc[decision["training_recall_target"].eq(RECALL_TARGET)]
        perturbations.append(omit_one_departure(inner_scores, validation, outer_scores, reference).assign(fold=fold))
        print(f"Scored fold {fold} and checked cutoff perturbations.", flush=True)
    return pd.concat(decisions, ignore_index=True), pd.concat(perturbations)


def save_sensitivity_figure(summary):
    figure = Figure(figsize=(9, 4.3), layout="constrained")
    axes = figure.subplots(1, 2, sharex=True)
    outcomes = [("churn_caught", "Departures caught"), ("false_alarms", "False alarms")]
    styles = [(BOOSTING, "#236782", "o"), (TABPFN, "#ac582f", "s")]
    for axis, (metric, title) in zip(axes, outcomes, strict=True):
        for method, (label, color, marker) in zip(METHODS, styles, strict=True):
            values = summary.xs(method, level="method")[metric]
            axis.plot(values.index, values, label=label, color=color, marker=marker, linewidth=2)
        axis.axvline(RECALL_TARGET, color="#9ba8b0", linestyle=":", linewidth=1)
        axis.set_xticks(TARGETS, [f"{target:.0%}" for target in TARGETS])
        axis.set_xlabel("Training recall target")
        axis.set_title(title, weight="bold", loc="left")
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#dae2e8")
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].yaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))
    axes[1].set_ylim(bottom=0)
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", frameon=False, ncol=2)
    figure.savefig(FIGURE_PATH, dpi=160)


def print_sensitivity(summary, decisions, perturbations):
    by_target = decisions.groupby(["training_recall_target", "method"], sort=False)
    summary = summary.join(by_target["no_complaint_caught"].sum())
    print("\nValidation outcomes at cutoffs set inside training")
    print(summary[[*COUNTS, "flagged", "observed_recall", "precision"]].to_string(float_format="{:.3f}".format))

    fold_recall = decisions["churn_caught"] / decisions["churn_cases"]
    spread = decisions.assign(observed_recall=fold_recall).groupby(["training_recall_target", "method"], sort=False)
    print("\nRanges across validation folds")
    print(spread[["score_cutoff", "observed_recall", "false_alarms"]].agg(["min", "max"])
          .sort_index(level=0, sort_remaining=False).to_string(float_format="{:.3f}".format))

    near_target = decisions.loc[decisions["training_recall_target"].between(0.75, 0.85)]
    print("\nOutcomes near the 80% training target by fold")
    print(near_target.pivot(
        index=["method", "fold"], columns="training_recall_target", values=COUNTS,
    ).to_string())

    trials = perturbations.groupby(["method", "fold"], sort=True)
    bounds = trials[COUNTS].agg(["min", "max"])
    # Include the original estimate in each reported range of changes.
    for count in COUNTS:
        bounds[(count, "min")] = bounds[(count, "min")].clip(upper=0)
        bounds[(count, "max")] = bounds[(count, "max")].clip(lower=0)
    bounds[("trials", "changed")] = trials["changed"].sum()
    bounds[("trials", "total")] = trials.size()
    print("\nChange in validation outcomes after omitting one inner departure at the 80% target")
    print(bounds.to_string())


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
    decisions, perturbations = evaluate_sensitivity(prepared, fold_by_record.loc[prepared.index], score=score)
    summary = summarize_results(decisions)
    print_sensitivity(summary, decisions, perturbations)
    save_sensitivity_figure(summary)


if __name__ == "__main__":
    main()
