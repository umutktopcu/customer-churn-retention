"""Evaluate and visualize additive churn scores on grouped development folds."""

from argparse import ArgumentParser
from math import ceil
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from interpret.glassbox import ExplainableBoostingClassifier
from matplotlib.ticker import MaxNLocator

from evaluate_complaint_signal import COMPLAINT_FIELD
from evaluate_no_complaint_protocol import (
    CANDIDATES, LINEAR, evaluate_protocol, score_logistic_candidates, summarize_results,
)
from explore_training_data import DATA_PATH, prepare_development, split_active_customers
from profile_no_complaint_patterns import CALLS, FAILURES


EBM = "Additive EBM"
RAW_INPUTS = CANDIDATES[LINEAR]
DISPLAY_NAMES = {
    "Distinct Called Numbers": "Distinct numbers called",
    "Subscription Length": "Subscription length (months)",
    "Frequency of SMS": "SMS count",
    "Call Failure": "Failed calls",
    "Frequency of use": "Total calls",
}
FIGURE_PATH = Path(__file__).resolve().parents[1] / "docs" / "figures" / "no-complaint-ebm-effects.png"


def fit_additive_model(training):
    # Limit resolution and complexity before comparing scores on the small cohort.
    model = ExplainableBoostingClassifier(
        interactions=0, feature_types=["quantile"] * len(RAW_INPUTS), max_bins=24,
        max_leaves=2, min_samples_leaf=ceil(0.04 * len(training)), max_rounds=600,
        learning_rate=0.02, greedy_ratio=0, validation_size=0, outer_bags=1,
        early_stopping_rounds=0, random_state=42, n_jobs=1,
    )
    return model.fit(training[RAW_INPUTS], training["Churn"])


def score_candidates(training, validation):
    baseline_scores = score_logistic_candidates(training, validation)
    model = fit_additive_model(training)
    return baseline_scores.assign(**{EBM: model.predict_proba(validation[RAW_INPUTS])[:, 1]})


def inspect_feature_effects(segment, membership):
    inputs = segment[RAW_INPUTS]
    quantiles = inputs.quantile([0.25, 0.5, 0.75])
    anchor = quantiles.loc[[0.5]]
    curves, changes = {}, {}
    for fold in sorted(membership.unique()):
        training = segment.loc[membership.ne(fold)]
        model = fit_additive_model(training)
        reference_terms = model.eval_terms(anchor)[0]
        effects = pd.DataFrame(
            model.eval_terms(inputs) - reference_terms, index=inputs.index, columns=RAW_INPUTS,
        )
        support = training[RAW_INPUTS]
        curves[fold] = effects.where(inputs.ge(support.min()) & inputs.le(support.max()))
        lower, upper = model.eval_terms(quantiles.loc[[0.25, 0.75]])
        changes[f"fold {fold}"] = upper - lower

    quartile_changes = quantiles.loc[[0.25, 0.75]].T.rename(columns={0.25: "Q25", 0.75: "Q75"})
    return curves, quartile_changes.assign(**changes)


def save_feature_effects(inputs, curves, figure_path):
    figure = plt.figure(figsize=(13, 11), facecolor="white")
    panels = figure.add_gridspec(3, 2, left=0.085, right=0.97, top=0.87, bottom=0.09, hspace=0.6, wspace=0.27)
    figure.text(0.085, 0.954, "How five features shift the EBM churn score", color="#182936", fontsize=24,
                weight="bold")
    subtitle = f"Active customers without a recorded complaint · {len(curves)} development fits · {len(inputs):,} records"
    figure.text(0.085, 0.913, subtitle, color="#435662", fontsize=12)
    figure.text(0.085, 0.035, "Values are centered at each feature’s development median. The band shows the range across fits.",
                color="#435662", fontsize=10)
    log_odds_span = max(0.1, *(frame.abs().max().max() for frame in curves.values())) * 1.06

    for panel, field in zip(panels, RAW_INPUTS):
        row = panel.subgridspec(2, 1, height_ratios=[3, 1], hspace=0.08)
        effect = figure.add_subplot(row[0])
        count = figure.add_subplot(row[1], sharex=effect)
        fold_scores = pd.DataFrame({fold: terms[field] for fold, terms in curves.items()})
        profile = fold_scores.groupby(inputs[field]).first()

        effect.fill_between(profile.index, profile.min(axis=1), profile.max(axis=1), step="mid",
                            color="#a7d9d3", alpha=0.65)
        effect.step(profile.index, profile.median(axis=1), where="mid", color="#11796b", linewidth=2.2)
        effect.axhline(0, color="#6b7c87", linewidth=0.8, linestyle="--")
        effect.set_ylim(-log_odds_span, log_odds_span)
        effect.yaxis.set_major_locator(MaxNLocator(4))
        effect.set_title(DISPLAY_NAMES[field], loc="left", color="#182936", fontsize=13, weight="bold")
        effect.set_ylabel("Δ log-odds", color="#435662")
        effect.tick_params(axis="x", labelbottom=False, bottom=False)

        count.hist(inputs[field], bins=min(20, inputs[field].nunique()), color="#6085a0", edgecolor="white")
        count.yaxis.set_major_locator(MaxNLocator(2, integer=True))
        count.set_ylabel("Records", fontsize=9, color="#435662")
        for axis in (effect, count):
            axis.spines[["top", "right"]].set_visible(False)
            axis.tick_params(colors="#435662", labelsize=9)

    key = figure.add_subplot(panels[-1])
    key.set_axis_off()
    key.set(xlim=(0, 1), ylim=(0, 1))
    key.text(0, 0.89, "Reading the panels", color="#182936", fontsize=13, weight="bold")
    key.plot([0, 0.12], [0.65, 0.65], color="#11796b", linewidth=2.2)
    key.fill_between([0, 0.12], 0.44, 0.52, color="#a7d9d3", alpha=0.65)
    key.fill_between([0, 0.12], 0.27, 0.35, color="#6085a0")
    key.text(0.16, 0.65, "Median contribution across the five fits", va="center", color="#435662", fontsize=10)
    key.text(0.16, 0.48, "Range across fits", va="center", color="#435662", fontsize=10)
    key.text(0.16, 0.31, "Number of observed records in each interval", va="center", color="#435662", fontsize=10)
    key.text(0, 0.05, "Above zero means higher modelled churn odds\nrelative to the feature’s median value.",
             color="#435662", fontsize=10)

    figure_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(figure_path, dpi=170)
    plt.close(figure)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--figure", type=Path, default=FIGURE_PATH, help="Path for the feature-effect figure.")
    args = parser.parse_args()
    development, _ = split_active_customers(pd.read_csv(DATA_PATH))
    prepared, fold_by_record = prepare_development(development)
    segment = prepared.loc[prepared[COMPLAINT_FIELD].eq(0)]
    membership = fold_by_record.loc[segment.index]
    decisions, results = evaluate_protocol(segment, membership, score_candidates=score_candidates)

    methods = [*CANDIDATES, EBM]
    ranking = decisions[[f"outer {method}" for method in methods]].T
    ranking.index = methods
    print("Outer AP by fold")
    print(ranking.assign(mean_ap=ranking.mean(axis=1)).to_string(float_format="{:.3f}".format))
    print("\nOutcomes at cutoffs set using training data")
    print(summarize_results(results).to_string(float_format="{:.3f}".format))
    matched = results.groupby(["method", "training_recall_target"])[
        ["reference_list_size", "churn_caught_at_reference_size"]
    ].sum()
    print("\nCases caught at equal list sizes", matched.loc[EBM, "reference_list_size"].tolist())
    print(matched["churn_caught_at_reference_size"].unstack().loc[methods].to_string())

    curves, quartile_changes = inspect_feature_effects(segment, membership)
    print("\nChange in feature contribution from Q25 to Q75, in log-odds")
    print(quartile_changes.to_string(float_format="{:.3f}".format))
    call_bands = pd.qcut(segment[CALLS], 4, duplicates="drop")
    failure_bands = pd.qcut(segment[FAILURES], 4, duplicates="drop")
    print("\nObserved churn by total-call and failed-call quartile")
    for groups in (call_bands, failure_bands, [call_bands, failure_bands]):
        counts = segment.groupby(groups, observed=True)["Churn"].agg(records="size", cases="sum")
        print(counts.to_string())
    save_feature_effects(segment[RAW_INPUTS], curves, args.figure)
    print(f"\nSaved feature effects to {args.figure}")


if __name__ == "__main__":
    main()
