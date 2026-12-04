"""Audit paired errors and evaluate frozen churn policies on the historical split."""

from argparse import ArgumentParser
from functools import partial
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import average_precision_score

from evaluate_active_churn_models import INPUTS
from evaluate_baselines import shuffle_for_ties
from evaluate_churn_workload import FEATURE_SETS, TORCH_THREADS, apply_cutoffs, score_candidates
from evaluate_complaint_signal import COMPLAINT_FIELD, compare_recall_targets
from evaluate_no_complaint_boosting import exclude_cross_fold_input_matches
from evaluate_no_complaint_features import add_age_indicators
from evaluate_no_complaint_model_families import BOOSTING, build_xgboost
from evaluate_no_complaint_tabpfn import TABPFN, build_tabpfn, verified_checkpoint
from explore_training_data import DATA_PATH, prepare_development, split_active_customers


FEATURE_SET = "8 fields"
INPUT_COLUMNS = [*INPUTS, *FEATURE_SETS[FEATURE_SET]]
METHODS = (f"{BOOSTING}, {FEATURE_SET}", f"{TABPFN}, {FEATURE_SET}")
RECALL_TARGET = 0.80


def score_development(prepared, membership, *, score):
    predictions = []
    for fold, validation in prepared.groupby(membership):
        training = prepared.loc[membership.ne(fold)]
        predictions.append(validation.join(score(training, validation)).assign(fold=fold))
    return pd.concat(predictions)


def decisions_at_target(predictions):
    cutoffs = compare_recall_targets(predictions, methods=METHODS, recall_targets=(RECALL_TARGET,))
    scores = predictions[list(METHODS)]
    flagged = scores.ge(cutoffs.set_index("method")["score_cutoff"], axis="columns")
    return cutoffs, flagged


def paired_flags(flagged):
    xgboost, tabpfn = (flagged[method] for method in METHODS)
    return pd.DataFrame({
        "Both": xgboost & tabpfn,
        "XGBoost only": xgboost & ~tabpfn,
        "TabPFN-2 only": tabpfn & ~xgboost,
        "Neither": ~xgboost & ~tabpfn,
    })


def ranking_by_fold(predictions):
    rows = []
    for fold, validation in predictions.groupby("fold"):
        no_complaint = validation.loc[validation[COMPLAINT_FIELD].eq(0)]
        for method in METHODS:
            rows.append({
                "fold": fold,
                "model": method,
                "all_ap": average_precision_score(validation["Churn"], validation[method]),
                "no_complaint_ap": average_precision_score(no_complaint["Churn"], no_complaint[method]),
            })
    return pd.DataFrame(rows).pivot(index="fold", columns="model", values=["all_ap", "no_complaint_ap"])


def print_error_profiles(predictions, paired):
    no_complaint = predictions.loc[predictions[COMPLAINT_FIELD].eq(0)]
    churn = no_complaint["Churn"].eq(1)
    pairs = paired.loc[no_complaint.index]
    tenure = pd.cut(
        no_complaint["Subscription Length"], [-1, 32, 38, float("inf")], labels=["Up to 32", "33–38", "39+"],
    )
    duration = pd.cut(
        no_complaint["Seconds of Use"], [-1, 2493, 4083, 7141, float("inf")],
        labels=["Up to 2,493", "2,494–4,083", "4,084–7,141", "7,142+"],
    )
    profiles = pairs.where(churn, False, axis=0).assign(records=1, departures=churn)
    print("\nPaired cases without complaints by tenure and call-duration band")
    print(profiles.groupby([tenure, duration], observed=True).sum().to_string())

    print("\nPaired departures without complaints by tenure, duration, and fold")
    print(pairs.loc[churn].groupby([tenure, duration, no_complaint["fold"]], observed=True).sum().to_string())


def print_development_errors(predictions, flagged):
    churn = predictions["Churn"].eq(1)
    paired = paired_flags(flagged)
    print("\nDepartures by complaint status")
    print(paired.loc[churn].groupby(predictions[COMPLAINT_FIELD]).sum().to_string())
    print("\nCustomers who stayed, by complaint status")
    print(paired.loc[~churn].groupby(predictions[COMPLAINT_FIELD]).sum().to_string())
    print("\nDepartures by fold and complaint status")
    print(paired.loc[churn].groupby([predictions["fold"], predictions[COMPLAINT_FIELD]]).sum().to_string())
    print("\nAverage precision by fold")
    print(ranking_by_fold(predictions).to_string(float_format="{:.3f}".format))
    print_error_profiles(predictions, paired)


def print_historical_results(holdout, scores, cutoffs, *, training):
    seen_profiles = pd.MultiIndex.from_frame(training[INPUT_COLUMNS])
    seen = pd.Series(pd.MultiIndex.from_frame(holdout[INPUT_COLUMNS]).isin(seen_profiles), index=holdout.index)
    print(f"\nHistorical holdout profiles seen in training: {seen.sum()} records, "
          f"{holdout.loc[seen, 'Churn'].sum()} departures")
    subsets = {"All prepared records": holdout}
    if seen.any():
        subsets["Exclude seen model inputs"] = holdout.loc[~seen]
    for name, validation in subsets.items():
        subset_scores = scores.loc[validation.index]
        churn = validation["Churn"].eq(1)
        print(f"\n{name}: {len(validation)} records, {validation['Churn'].sum()} departures")
        rows = pd.DataFrame(apply_cutoffs(validation, subset_scores, cutoffs)).set_index("method")
        rows["ap"] = [average_precision_score(churn, subset_scores[method]) for method in rows.index]
        columns = ["ap", "flagged", "churn_caught", "churn_missed", "false_alarms", "no_complaint_caught"]
        print(rows[columns].to_string(float_format="{:.3f}".format))
        flagged = subset_scores.ge(cutoffs.set_index("method")["score_cutoff"], axis="columns")
        print(paired_flags(flagged).loc[churn].groupby(validation[COMPLAINT_FIELD]).sum().to_string())

        # Use the two frozen policies' observed list sizes to compare their score rankings.
        ranked_churn = shuffle_for_ties(subset_scores, fold=0).rank(ascending=False, method="first").loc[churn]
        equal_lists = {size: ranked_churn.le(size).sum() for size in sorted(rows["flagged"].unique())}
        print("\nDepartures caught with the same number of records flagged")
        print(pd.DataFrame(equal_lists).to_string())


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
    development, holdout = split_active_customers(pd.read_csv(DATA_PATH))
    prepared, fold_by_record = prepare_development(development)
    prepared = add_age_indicators(prepared)
    predictions = score_development(prepared, fold_by_record.loc[prepared.index], score=score)
    cutoffs, flagged = decisions_at_target(predictions)
    print("\nDevelopment cutoffs for the 80% recall comparison")
    print(cutoffs[["method", "score_cutoff", "churn_caught", "flagged"]].to_string(index=False))
    print_development_errors(predictions, flagged)

    unshared = exclude_cross_fold_input_matches(prepared, fold_by_record, input_columns=INPUT_COLUMNS)
    print(f"\nCross-fold profile check: {len(unshared)} records, {unshared['Churn'].sum()} departures retained")
    clean_predictions = score_development(unshared, fold_by_record.loc[unshared.index], score=score)
    clean_cutoffs, _ = decisions_at_target(clean_predictions)
    print(clean_cutoffs[["method", "churn_caught", "flagged"]].to_string(index=False))
    print(ranking_by_fold(clean_predictions).mean().unstack().to_string(float_format="{:.3f}".format))

    holdout = holdout.rename(columns=lambda field: " ".join(field.split())).drop_duplicates(keep="first")
    holdout = add_age_indicators(holdout)
    print_historical_results(holdout, score(prepared, holdout), cutoffs, training=prepared)


if __name__ == "__main__":
    main()
