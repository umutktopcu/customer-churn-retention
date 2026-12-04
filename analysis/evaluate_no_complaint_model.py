"""Test whether training only on records without a complaint improves churn ranking."""

import pandas as pd
from sklearn.metrics import average_precision_score

from evaluate_complaint_signal import (
    COMPLAINT_FIELD, WITHOUT_COMPLAINT, compare_recall_targets, score_development_folds,
)
from evaluate_logistic_models import CORE_FEATURES, CORE_NAME, score_churn_risk
from explore_training_data import DATA_PATH, prepare_development, split_active_customers


SPECIALIST_NAME = "Logistic (no-complaint cohort only)"
METHODS = (CORE_NAME, WITHOUT_COMPLAINT, SPECIALIST_NAME)


def score_specialist_folds(development, reference_scores):
    """Train and validate the segment model within the existing fold boundaries."""
    prepared, fold_by_record = prepare_development(development)
    segment = prepared.loc[prepared[COMPLAINT_FIELD].eq(0)]
    segment_folds = fold_by_record.loc[segment.index]
    reference = reference_scores.loc[reference_scores[COMPLAINT_FIELD].eq(0)]
    features = [field for field in CORE_FEATURES if field != COMPLAINT_FIELD]
    return score_segment_variants(segment, segment_folds, reference, {SPECIALIST_NAME: features})


def score_segment_variants(segment, segment_folds, reference, feature_sets, *, transform_fold=None):
    """Fit each feature set within the same prepared training and validation folds."""
    scores = []
    for fold, validation in reference.groupby("fold"):
        training = segment.loc[segment_folds.ne(fold)]
        validation_rows = segment.loc[validation.index]
        if transform_fold is not None:
            training, validation_rows = transform_fold(training, validation_rows)
        scores.append(pd.DataFrame({
            method: score_churn_risk(training, validation_rows, features)
            for method, features in feature_sets.items()
        }))
    return reference.join(pd.concat(scores))


def ranking_by_fold(segment_scores, *, methods=METHODS):
    rows = []
    for fold, validation in segment_scores.groupby("fold"):
        results = {method: average_precision_score(validation["Churn"], validation[method]) for method in methods}
        rows.append({"fold": fold, "churn_cases": int(validation["Churn"].sum()), **results})
    return pd.DataFrame(rows).set_index("fold")


def compare_operating_points(reference_scores, segment_scores, *, methods=METHODS):
    reference_points = compare_recall_targets(reference_scores, methods=(CORE_NAME,))
    segment_churn = segment_scores.index[segment_scores["Churn"].eq(1)]
    rankings = {method: segment_scores.sort_values(method, ascending=False, kind="stable") for method in methods}
    comparisons = []
    for point in reference_points.itertuples(index=False):
        reference_flagged = reference_scores.loc[reference_scores[CORE_NAME].ge(point.score_cutoff)]
        complaint_flagged = reference_flagged.loc[reference_flagged[COMPLAINT_FIELD].eq(1)]
        segment_flagged = reference_flagged.loc[reference_flagged[COMPLAINT_FIELD].eq(0)]
        reference_hits = segment_flagged.index.intersection(segment_churn)
        segment_target = len(reference_hits) / len(segment_churn)
        same_catch = compare_recall_targets(segment_scores, methods=methods, recall_targets=(segment_target,))
        same_size_hits = {
            method: ranking.head(len(segment_flagged)).index.intersection(segment_churn)
            for method, ranking in rankings.items()
        }
        comparisons.append(same_catch.assign(
            reference_recall_target=point.recall_target,
            reference_segment_flags=len(segment_flagged),
            segment_caught_at_reference_size=same_catch["method"].map({
                method: len(hits) for method, hits in same_size_hits.items()
            }),
            gained_at_reference_size=same_catch["method"].map({
                method: len(hits.difference(reference_hits)) for method, hits in same_size_hits.items()
            }),
            lost_at_reference_size=same_catch["method"].map({
                method: len(reference_hits.difference(hits)) for method, hits in same_size_hits.items()
            }),
            combined_flagged=same_catch["flagged"] + len(complaint_flagged),
            combined_caught=same_catch["churn_caught"] + int(complaint_flagged["Churn"].sum()),
            combined_false_alarms=same_catch["false_alarms"] + int(complaint_flagged["Churn"].eq(0).sum()),
        ))
    return pd.concat(comparisons, ignore_index=True)


def main():
    development, _ = split_active_customers(pd.read_csv(DATA_PATH))
    reference_scores = score_development_folds(development)
    segment_scores = score_specialist_folds(development, reference_scores)
    print(f"Records without a complaint: {len(segment_scores):,} | Churn cases: {segment_scores['Churn'].sum()}")

    ranking = ranking_by_fold(segment_scores)
    print("\nAverage precision on records without a complaint")
    print(ranking.to_string(float_format="{:.3f}".format))
    print("\nMean average precision across folds")
    print(ranking[list(METHODS)].mean().to_string(float_format="{:.3f}".format))

    operating_points = compare_operating_points(reference_scores, segment_scores)
    columns = [
        "reference_recall_target", "method", "churn_caught", "flagged", "false_alarms",
        "reference_segment_flags", "segment_caught_at_reference_size",
        "gained_at_reference_size", "lost_at_reference_size",
        "combined_caught", "combined_flagged", "combined_false_alarms",
    ]
    print("\nMatched churn capture and list sizes on pooled development scores")
    print(operating_points[columns].to_string(index=False, formatters={"reference_recall_target": "{:.0%}".format}))


if __name__ == "__main__":
    main()
