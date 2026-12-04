"""Select models and score thresholds within training folds before evaluating them."""

import pandas as pd
from sklearn.metrics import average_precision_score

from evaluate_baselines import shuffle_for_ties
from evaluate_complaint_signal import COMPLAINT_FIELD, compare_recall_targets
from evaluate_logistic_models import score_churn_risk
from evaluate_no_complaint_model import ranking_by_fold
from evaluate_no_complaint_usage import USAGE_VARIANTS, add_usage_hinges
from explore_training_data import DATA_PATH, prepare_development, split_active_customers


LINEAR = "Call frequency linear"
PIECEWISE = "Call frequency piecewise"
SELECTED = "Selected inside training"
CANDIDATES = {method: USAGE_VARIANTS[method] for method in (LINEAR, PIECEWISE)}
# Preserve the previous 21-, 31-, and 41-case scenarios as training recall targets.
TRAINING_RECALL_TARGETS = (0.42, 0.62, 0.82)


def score_logistic_candidates(training, validation):
    train_features, validation_features = add_usage_hinges(training, validation)
    return pd.DataFrame({
        method: score_churn_risk(train_features, validation_features, inputs)
        for method, inputs in CANDIDATES.items()
    })


def score_inner_folds(training, membership, *, score_candidates):
    """Score each inner fold with models fitted on the other inner folds."""
    inner_folds = membership.loc[training.index]
    predictions = []
    for fold, validation in training.groupby(inner_folds):
        scores = score_candidates(training.loc[inner_folds.ne(fold)], validation)
        predictions.append(validation[["Churn"]].assign(fold=fold).join(scores))
    return pd.concat(predictions)


def choose_on_training(
    training, membership, *, score_candidates=score_logistic_candidates, recall_targets=TRAINING_RECALL_TARGETS,
):
    """Create inner validation scores and freeze the choice and cutoffs for an outer fold."""
    inner_scores = score_inner_folds(training, membership, score_candidates=score_candidates)
    methods = inner_scores.columns.drop(["Churn", "fold"]).tolist()
    inner_ap = ranking_by_fold(inner_scores, methods=methods)[methods].mean()
    # The linear candidate comes first and wins an exact tie.
    chosen = max(methods, key=inner_ap.__getitem__)
    cutoffs = compare_recall_targets(inner_scores, methods=methods, recall_targets=recall_targets)
    return chosen, inner_ap, cutoffs


def assess_outer_fold(training, validation, chosen, cutoffs, *, score_candidates=score_logistic_candidates):
    scores = score_candidates(training, validation).assign(**{SELECTED: lambda rows: rows[chosen]})
    churn = validation["Churn"].eq(1)
    ap = {method: average_precision_score(churn, values) for method, values in scores.items()}
    piecewise_cutoffs = cutoffs.loc[cutoffs["method"].eq(PIECEWISE)].set_index("recall_target")["score_cutoff"]
    reference_sizes = {target: int(scores[PIECEWISE].ge(cutoff).sum()) for target, cutoff in piecewise_cutoffs.items()}
    selection_ranks = scores.rank(method="first", ascending=False)

    selected_cutoffs = cutoffs.loc[cutoffs["method"].eq(chosen)].assign(method=SELECTED)
    metrics = []
    for row in pd.concat([cutoffs, selected_cutoffs]).itertuples(index=False):
        flagged = scores[row.method].ge(row.score_cutoff)
        caught = int((flagged & churn).sum())
        at_reference_size = selection_ranks[row.method].le(reference_sizes[row.recall_target])
        metrics.append({
            "method": row.method,
            "training_recall_target": row.recall_target,
            "score_cutoff": row.score_cutoff,
            "churn_cases": int(churn.sum()),
            "churn_caught": caught,
            "churn_missed": int(churn.sum()) - caught,
            "flagged": int(flagged.sum()),
            "false_alarms": int((flagged & ~churn).sum()),
            "reference_list_size": reference_sizes[row.recall_target],
            "churn_caught_at_reference_size": int((at_reference_size & churn).sum()),
        })
    return ap, metrics


def evaluate_protocol(segment, membership, *, score_candidates=score_logistic_candidates):
    decisions = []
    results = []
    for fold, validation in segment.groupby(membership):
        training = segment.loc[membership.ne(fold)]
        chosen, inner_ap, cutoffs = choose_on_training(training, membership, score_candidates=score_candidates)
        validation = shuffle_for_ties(validation, int(fold))
        outer_ap, metrics = assess_outer_fold(training, validation, chosen, cutoffs, score_candidates=score_candidates)
        decisions.append({
            "fold": fold,
            "churn_cases": int(validation["Churn"].sum()),
            "chosen": chosen,
            **{f"inner {method}": value for method, value in inner_ap.items()},
            **{f"outer {method}": value for method, value in outer_ap.items()},
        })
        results.extend({"fold": fold, **row} for row in metrics)
    return pd.DataFrame(decisions).set_index("fold"), pd.DataFrame(results)


def summarize_results(results):
    counts = ["churn_cases", "churn_caught", "churn_missed", "flagged", "false_alarms"]
    summary = results.groupby(["training_recall_target", "method"], sort=False)[counts].sum()
    return summary.assign(
        observed_recall=summary["churn_caught"] / summary["churn_cases"],
        precision=summary["churn_caught"] / summary["flagged"],
    ).sort_index(level="training_recall_target", sort_remaining=False)


def main():
    development, _ = split_active_customers(pd.read_csv(DATA_PATH))
    prepared, fold_by_record = prepare_development(development)
    segment = prepared.loc[prepared[COMPLAINT_FIELD].eq(0)]
    decisions, results = evaluate_protocol(segment, fold_by_record.loc[segment.index])

    print("Inner model choices and outer ranking performance")
    print(decisions.to_string(float_format="{:.3f}".format))
    print("\nMean outer average precision")
    print(decisions.filter(like="outer ").mean().to_string(float_format="{:.3f}".format))

    print("\nOuter outcomes at thresholds set entirely inside training")
    percent = "{:.1%}".format
    print(summarize_results(results).to_string(formatters={"observed_recall": percent, "precision": percent}))

    print("\nFold-level operating points at the 62% training recall target")
    central = results.loc[results["training_recall_target"].eq(0.62)].drop(columns="training_recall_target")
    print(central.to_string(index=False, formatters={"score_cutoff": "{:.5f}".format}))


if __name__ == "__main__":
    main()
