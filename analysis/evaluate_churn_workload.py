"""Compare churn capture, outreach workload, and CPU scoring time."""

from argparse import ArgumentParser
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter

import pandas as pd
import torch

from evaluate_active_feature_additions import ABLATIONS, FULL, INPUTS
from evaluate_complaint_signal import COMPLAINT_FIELD, RECALL_TARGETS, compare_recall_targets
from evaluate_no_complaint_features import add_age_indicators
from evaluate_no_complaint_model_families import BOOSTING, build_xgboost
from evaluate_no_complaint_protocol import choose_on_training, summarize_results
from evaluate_no_complaint_tabpfn import TABPFN, build_tabpfn, verified_checkpoint
from explore_training_data import DATA_PATH, prepare_development, split_active_customers


FEATURE_SETS = {"8 fields": ABLATIONS["Without tariff"], "9 fields": ABLATIONS[FULL]}
TIMED_REPEATS = 3
TORCH_THREADS = 4


def score_candidates(training, validation, *, builders, feature_sets=FEATURE_SETS, timings=None):
    scores = {}
    for model_name, build_model in builders.items():
        for feature_set, additions in feature_sets.items():
            columns = [*INPUTS, *additions]
            train_inputs = training[columns]
            validation_inputs = validation[columns]
            method = f"{model_name}, {feature_set}"
            model = build_model()
            start = perf_counter()
            model.fit(train_inputs, training["Churn"])
            fit_seconds = perf_counter() - start
            scores[method] = model.predict_proba(validation_inputs)[:, 1]
            if timings is not None:
                durations = []
                for _ in range(TIMED_REPEATS):
                    start = perf_counter()
                    model.predict_proba(validation_inputs)
                    durations.append(perf_counter() - start)
                timings.append({
                    "method": method,
                    "batch_rows": len(validation_inputs),
                    "fit_seconds": fit_seconds,
                    "score_ms": median(durations) * 1_000,
                })
    return pd.DataFrame(scores, index=validation.index)


def apply_cutoffs(validation, scores, cutoffs):
    churn = validation["Churn"].eq(1)
    without_complaint = validation[COMPLAINT_FIELD].eq(0)
    rows = []
    for row in cutoffs.itertuples(index=False):
        flagged = scores[row.method].ge(row.score_cutoff)
        caught = flagged & churn
        rows.append({
            "method": row.method,
            "training_recall_target": row.recall_target,
            "churn_cases": int(churn.sum()),
            "churn_caught": int(caught.sum()),
            "churn_missed": int((churn & ~flagged).sum()),
            "flagged": int(flagged.sum()),
            "false_alarms": int((flagged & ~churn).sum()),
            "no_complaint_caught": int((caught & without_complaint).sum()),
        })
    return rows


def evaluate_workload(prepared, membership, *, builders):
    predictions, decisions, timings = [], [], []
    score = partial(score_candidates, builders=builders)
    for fold, validation in prepared.groupby(membership):
        training = prepared.loc[membership.ne(fold)]
        _, _, cutoffs = choose_on_training(
            training, membership, score_candidates=score, recall_targets=RECALL_TARGETS,
        )
        scores = score(training, validation, timings=timings)
        predictions.append(validation[["Churn", COMPLAINT_FIELD]].join(scores).assign(fold=fold))
        decisions.extend({"fold": fold, **row} for row in apply_cutoffs(validation, scores, cutoffs))
        print(f"Scored outer fold {fold}, including thresholds learned inside training.", flush=True)
    return pd.concat(predictions), pd.DataFrame(decisions), pd.DataFrame(timings)


def print_workload(predictions, decisions, timings):
    methods = timings["method"].unique()
    diagnostic = compare_recall_targets(predictions, methods=methods, recall_targets=RECALL_TARGETS)
    diagnostic = diagnostic.set_index(["recall_target", "method"]).sort_index(level=0, sort_remaining=False)
    columns = ["churn_caught", "flagged", "false_alarms", "precision"]
    print("\nObserved workload at matched recall on pooled outer scores")
    print(diagnostic[columns].to_string(float_format="{:.3f}".format))

    applied = summarize_results(decisions)
    no_complaint = decisions.groupby(["training_recall_target", "method"])["no_complaint_caught"].sum()
    applied = applied.assign(no_complaint_caught=no_complaint)
    print("\nOuter results at thresholds learned inside each training set")
    print(applied[[*columns, "observed_recall", "no_complaint_caught"]].to_string(float_format="{:.3f}".format))
    print("\nFlagged records and churn caught by outer fold at the 80% training target")
    middle = decisions.loc[decisions["training_recall_target"].eq(0.80)]
    print(middle.pivot(index="method", columns="fold", values=["flagged", "churn_caught"]).loc[methods].to_string())

    timing_columns = ["batch_rows", "fit_seconds", "score_ms"]
    print("\nCPU timing across outer folds, median fit and warm batch score time")
    print(timings.groupby("method")[timing_columns].median().loc[methods].to_string(float_format="{:.3f}".format))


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
    development, _ = split_active_customers(pd.read_csv(DATA_PATH))
    prepared, fold_by_record = prepare_development(development)
    prepared = add_age_indicators(prepared)
    print(f"Prepared development: {len(prepared)} records, {prepared['Churn'].sum()} departures.", flush=True)
    predictions, decisions, timings = evaluate_workload(
        prepared, fold_by_record.loc[prepared.index], builders=builders,
    )
    print_workload(predictions, decisions, timings)


if __name__ == "__main__":
    main()
