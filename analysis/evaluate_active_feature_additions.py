"""Measure the value of three churn inputs by adding or removing them."""

from argparse import ArgumentParser
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import average_precision_score

from evaluate_active_churn_models import INPUTS, LOGISTIC_REGRESSION, METHODS, score_models
from evaluate_baselines import shuffle_for_ties
from evaluate_complaint_signal import COMPLAINT_FIELD, RECALL_TARGETS
from evaluate_logistic_models import score_churn_risk
from evaluate_no_complaint_boosting import exclude_cross_fold_input_matches
from evaluate_no_complaint_features import AGE_INDICATORS, add_age_indicators
from evaluate_no_complaint_protocol import choose_on_training
from evaluate_no_complaint_tabpfn import verified_checkpoint
from explore_training_data import DATA_PATH, prepare_development, split_active_customers


BASE = "Six inputs"
FULL = "Nine inputs"
FEATURE_GROUPS = {
    "duration": ["Seconds of Use"],
    "tariff": ["Tariff Plan"],
    "age group": list(AGE_INDICATORS),
}
ALL_ADDITIONS = [column for group in FEATURE_GROUPS.values() for column in group]
ADDITIONS = {
    BASE: [],
    **{f"+ {name.capitalize()}": columns for name, columns in FEATURE_GROUPS.items()},
    "+ All three": ALL_ADDITIONS,
}
ABLATIONS = {
    FULL: ALL_ADDITIONS,
    **{
        f"Without {name}": [column for column in ALL_ADDITIONS if column not in removed]
        for name, removed in FEATURE_GROUPS.items()
    },
}
MODELS = (LOGISTIC_REGRESSION, *METHODS[2:])
LIST_NAMES = ("short", "middle", "broad")
PAIRED_LISTS = ("short", "middle")


def keep_unshared_profiles(prepared, membership, variants):
    """Use the same rows for every variant after excluding any cross-fold match."""
    retained = prepared.index
    for columns in variants.values():
        unshared = exclude_cross_fold_input_matches(
            prepared, membership, input_columns=[*INPUTS, *columns],
        )
        retained = retained.intersection(unshared.index)
    return prepared.loc[retained]


def score_reference(training, validation):
    return score_churn_risk(training, validation, INPUTS).to_frame(LOGISTIC_REGRESSION)


def evaluate_feature_sets(prepared, membership, *, variants, reference, checkpoint):
    rows, list_sizes = [], []
    for fold, validation in prepared.groupby(membership):
        training = prepared.loc[membership.ne(fold)]
        _, _, cutoffs = choose_on_training(
            training, membership, score_candidates=score_reference, recall_targets=RECALL_TARGETS,
        )
        validation = shuffle_for_ties(validation, int(fold))
        churn = validation["Churn"].eq(1)
        no_complaint = validation[COMPLAINT_FIELD].eq(0)
        churn_without_complaint = no_complaint.loc[churn]
        reference_cutoffs = cutoffs.set_index("recall_target").loc[list(RECALL_TARGETS), "score_cutoff"]
        logistic_scores = score_reference(training, validation)[LOGISTIC_REGRESSION]
        sizes = {
            label: int(logistic_scores.ge(cutoff).sum())
            for label, cutoff in zip(LIST_NAMES, reference_cutoffs, strict=True)
        }
        list_sizes.append(sizes)

        comparisons = {
            name: score_models(
                training, validation, input_columns=[*INPUTS, *columns], checkpoint=checkpoint,
            )
            for name, columns in variants.items()
        }
        reference_ranks = comparisons[reference].rank(method="first", ascending=False).loc[churn]

        for name, scores in comparisons.items():
            ranks = scores.rank(method="first", ascending=False).loc[churn]
            for method in MODELS:
                captured = {label: ranks[method].le(size) for label, size in sizes.items()}
                row = {
                    "fold": fold, "variant": name, "model": method,
                    "ap": average_precision_score(churn, scores[method]),
                    "ap_no_complaint": average_precision_score(churn.loc[no_complaint], scores.loc[no_complaint, method]),
                    **{f"{label}_hits": int(hits.sum()) for label, hits in captured.items()},
                }
                for label in PAIRED_LISTS:
                    hits = captured[label]
                    previous = reference_ranks[method].le(sizes[label])
                    row[f"new_{label}_hits"] = int((hits & ~previous).sum())
                    row[f"lost_{label}_hits"] = int((previous & ~hits).sum())
                    row[f"{label}_hits_no_complaint"] = int(hits.loc[churn_without_complaint].sum())
                rows.append(row)
        print(f"Scored fold {fold} for {len(variants)} feature sets.", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(list_sizes).sum()


def print_comparison(results, list_sizes, *, variants, reference):
    variants = list(variants)
    by_variant = results.groupby(["model", "variant"])
    for metric, title in [("ap", "All active"), ("ap_no_complaint", "Without a recorded complaint")]:
        ap = by_variant[metric].mean().unstack("variant")
        print(f"\n{title} — mean outer AP")
        print(ap.loc[list(MODELS), variants].to_string(float_format="{:.3f}".format))

    for label in LIST_NAMES:
        hits = by_variant[f"{label}_hits"].sum().unstack("variant")
        print(f"\nChurn captured in {list_sizes[label]} equal-list selections")
        print(hits.loc[list(MODELS), variants].to_string())

    fold_ap = results.pivot(index=["model", "fold"], columns="variant", values="ap")
    comparison = fold_ap[variants].drop(columns=reference).sub(fold_ap[reference], axis="index")
    for direction, changes in [
        ("improved", comparison.gt(1e-12)),
        ("declined", comparison.lt(-1e-12)),
    ]:
        print(f"\nNumber of folds where overall AP {direction} versus {reference.lower()}")
        print(changes.groupby(level="model").sum().loc[list(MODELS)].to_string())

    for label in PAIRED_LISTS:
        columns = [f"new_{label}_hits", f"lost_{label}_hits", f"{label}_hits_no_complaint"]
        changes = by_variant[columns].sum()
        print(f"\nCases gained and lost versus {reference.lower()} at {list_sizes[label]} selections")
        print(changes.loc[pd.MultiIndex.from_product([MODELS, variants])].to_string())


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Path to tabpfn-v2-classifier-v2_default.ckpt")
    parser.add_argument(
        "--ablation", action="store_true", help="Remove each of the three additions from the nine-input model.",
    )
    parser.add_argument(
        "--exclude-cross-fold-input-matches", action="store_true",
        help="Drop rows whose model inputs match another fold in any of the compared feature sets.",
    )
    args = parser.parse_args()
    try:
        checkpoint = verified_checkpoint(args.checkpoint)
    except ValueError as error:
        parser.error(str(error))

    torch.set_num_threads(4)
    development, _ = split_active_customers(pd.read_csv(DATA_PATH))
    prepared, fold_by_record = prepare_development(development)
    prepared = add_age_indicators(prepared)
    variants, reference = (ABLATIONS, FULL) if args.ablation else (ADDITIONS, BASE)
    if args.exclude_cross_fold_input_matches:
        prepared = keep_unshared_profiles(prepared, fold_by_record, variants)
    print(f"Prepared development: {len(prepared)} records, {prepared['Churn'].sum()} departures.", flush=True)
    results, list_sizes = evaluate_feature_sets(
        prepared, fold_by_record.loc[prepared.index],
        variants=variants, reference=reference, checkpoint=checkpoint,
    )
    print_comparison(results, list_sizes, variants=variants, reference=reference)


if __name__ == "__main__":
    main()
