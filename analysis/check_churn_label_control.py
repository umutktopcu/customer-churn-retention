"""Check the frozen churn rankings after permuting labels inside training folds."""

from argparse import ArgumentParser
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analyze_churn_errors import FEATURE_SET, INPUT_COLUMNS, METHODS, ranking_by_fold, score_development
from evaluate_churn_workload import FEATURE_SETS, TORCH_THREADS, score_candidates
from evaluate_no_complaint_features import add_age_indicators
from evaluate_no_complaint_model_families import BOOSTING, build_xgboost
from evaluate_no_complaint_tabpfn import TABPFN, build_tabpfn, verified_checkpoint
from explore_training_data import DATA_PATH, prepare_development, split_active_customers


CONTROL_SEEDS = (2026, 2027, 2028)


def score_features(training, validation, *, score):
    return score(training, validation[INPUT_COLUMNS])


def score_permuted_labels(training, validation, *, score, random):
    shuffled = random.permutation(training["Churn"].to_numpy())
    return score(training.assign(Churn=shuffled), validation)


def mean_ap(prepared, membership, *, score, run):
    predictions = score_development(prepared, membership, score=score)
    by_model = ranking_by_fold(predictions).mean().unstack(level=0).loc[list(METHODS)]
    return by_model.assign(run=run)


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
    candidate_scores = partial(score_candidates, builders=builders, feature_sets={FEATURE_SET: FEATURE_SETS[FEATURE_SET]})
    score = partial(score_features, score=candidate_scores)
    development, _ = split_active_customers(pd.read_csv(DATA_PATH))
    prepared, fold_by_record = prepare_development(development)
    prepared = add_age_indicators(prepared)
    membership = fold_by_record.loc[prepared.index]

    results = [mean_ap(prepared, membership, score=score, run="Observed training labels")]
    print("Scored both models with the observed training labels.", flush=True)
    for seed in CONTROL_SEEDS:
        control_score = partial(score_permuted_labels, score=score, random=np.random.default_rng(seed))
        results.append(mean_ap(prepared, membership, score=control_score, run=f"Permuted labels, seed {seed}"))
        print(f"Scored both models with permuted labels, seed {seed}.", flush=True)

    print(f"\nObserved churn prevalence: {prepared['Churn'].mean():.3f}")
    print("\nMean validation AP with observed and permuted training labels")
    comparison = pd.concat(results).set_index("run", append=True).swaplevel()
    print(comparison[["all_ap", "no_complaint_ap"]].to_string(float_format="{:.3f}".format))


if __name__ == "__main__":
    main()
