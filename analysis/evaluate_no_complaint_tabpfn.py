"""Compare a fixed TabPFN-2 checkpoint against existing churn models."""

from argparse import ArgumentParser
from functools import partial
from hashlib import file_digest
from pathlib import Path

import pandas as pd
import torch
from tabpfn import TabPFNClassifier

from evaluate_complaint_signal import COMPLAINT_FIELD
from evaluate_no_complaint_boosting import (
    LIGHTGBM, METHODS, exclude_cross_fold_input_matches, score_boosting_candidates,
)
from evaluate_no_complaint_model_families import RAW_INPUTS, print_family_comparison
from evaluate_no_complaint_protocol import SELECTED, evaluate_protocol
from explore_training_data import DATA_PATH, prepare_development, split_active_customers


TABPFN = "TabPFN-2"
COMPARISON = (*METHODS[:-1], TABPFN, SELECTED)
CHECKPOINT_SHA256 = "cf8c519c01eaf1613ee91239006d57b1c806ff5f23ac1aeb1315ba1015210e49"


def build_tabpfn(checkpoint):
    # The v2 CPU guard is a runtime limit. The full training folds exceed 1,000 rows.
    return TabPFNClassifier(
        model_path=checkpoint, device="cpu", n_estimators=4, random_state=42,
        ignore_pretraining_limits=True,
    )


def verified_checkpoint(path):
    if not path.is_file():
        raise ValueError(f"Checkpoint file not found: {path}")
    with path.open("rb") as checkpoint_file:
        if file_digest(checkpoint_file, "sha256").hexdigest() != CHECKPOINT_SHA256:
            raise ValueError("The checkpoint hash differs from the pinned TabPFN-2 classifier.")
    return path.resolve()


def score_tabpfn_candidates(training, validation, *, checkpoint):
    scores = score_boosting_candidates(training, validation)
    model = build_tabpfn(checkpoint).fit(training[RAW_INPUTS], training["Churn"])
    return scores.assign(**{TABPFN: model.predict_proba(validation[RAW_INPUTS])[:, 1]})


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Path to tabpfn-v2-classifier-v2_default.ckpt")
    parser.add_argument(
        "--exclude-cross-fold-input-matches", action="store_true",
        help="Repeat the comparison after dropping five-input profiles shared across folds.",
    )
    args = parser.parse_args()
    try:
        checkpoint = verified_checkpoint(args.checkpoint)
    except ValueError as error:
        parser.error(str(error))

    torch.set_num_threads(4)
    development, _ = split_active_customers(pd.read_csv(DATA_PATH))
    prepared, fold_by_record = prepare_development(development)
    segment = prepared.loc[prepared[COMPLAINT_FIELD].eq(0)]
    if args.exclude_cross_fold_input_matches:
        segment = exclude_cross_fold_input_matches(segment, fold_by_record)
    print(f"Development cohort: {len(segment):,} records, {segment['Churn'].sum()} churn cases", flush=True)
    decisions, results = evaluate_protocol(
        segment, fold_by_record.loc[segment.index],
        score_candidates=partial(score_tabpfn_candidates, checkpoint=checkpoint),
    )
    print_family_comparison(decisions, results, COMPARISON)

    central = results.loc[results["training_recall_target"].eq(0.62)]
    matched_counts = central.pivot(index="fold", columns="method", values="churn_caught_at_reference_size")
    print("\nLightGBM and TabPFN-2 capture at the 62% scenario's equal list sizes")
    print(matched_counts[[LIGHTGBM, TABPFN]].to_string())


if __name__ == "__main__":
    main()
