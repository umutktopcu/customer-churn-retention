"""Compare linear and piecewise-linear call usage effects without a recorded complaint."""

import pandas as pd

from evaluate_complaint_signal import COMPLAINT_FIELD, score_development_folds
from evaluate_no_complaint_features import FEATURE_SETS, catch_at_fixed_fold_lists, select_with_fold_limits
from evaluate_no_complaint_model import (
    SPECIALIST_NAME, compare_operating_points, ranking_by_fold, score_segment_variants,
)
from explore_training_data import DATA_PATH, prepare_development, split_active_customers
from profile_no_complaint_patterns import CALLS, DURATION, TARIFF, WITH_FAILURES, middle_tenure_duration_bands


HINGE_QUANTILES = (0.50, 0.75)
USAGE_FIELDS = (DURATION, CALLS)


def hinge_columns(field):
    return [f"{field} above training q{int(quantile * 100)}" for quantile in HINGE_QUANTILES]


BASE_INPUTS = FEATURE_SETS[WITH_FAILURES]
USAGE_VARIANTS = {
    WITH_FAILURES: BASE_INPUTS,
    "Call duration linear": [*BASE_INPUTS, DURATION],
    "Call duration piecewise": [*BASE_INPUTS, DURATION, *hinge_columns(DURATION)],
    "Call frequency linear": [*BASE_INPUTS, CALLS],
    "Call frequency piecewise": [*BASE_INPUTS, CALLS, *hinge_columns(CALLS)],
}


def add_usage_hinges(training, validation):
    """Fit the two boundaries from training features and reuse them on validation rows."""
    training_terms = {}
    validation_terms = {}
    for field in USAGE_FIELDS:
        knots = training[field].quantile(list(HINGE_QUANTILES))
        for column, knot in zip(hinge_columns(field), knots, strict=True):
            training_terms[column] = training[field].sub(knot).clip(lower=0)
            validation_terms[column] = validation[field].sub(knot).clip(lower=0)
    return training.assign(**training_terms), validation.assign(**validation_terms)


def summarize_rebound_cases(segment, scores, operating_points, *, methods=USAGE_VARIANTS):
    """Track known errors as a diagnostic within the 31-case comparison."""
    prepaid = segment.loc[segment[TARIFF].eq(1)]
    bands = middle_tenure_duration_bands(prepaid, prepaid)
    third = bands.index[bands.eq(3)]
    cases = scores.loc[third, "Churn"].eq(1)
    central = operating_points.loc[operating_points["reference_recall_target"].eq(0.80)].set_index("method")
    flagged = scores.loc[third, list(central.index)].ge(central["score_cutoff"], axis="columns")
    previously_missed = cases & ~flagged[[SPECIALIST_NAME, WITH_FAILURES]].any(axis=1)
    return pd.DataFrame({
        "cases_caught_in_group": flagged.loc[cases].sum(),
        "false_alarms_in_group": flagged.loc[~cases].sum(),
        "recovered_from_shared_misses": flagged.loc[previously_missed].sum(),
    }).loc[list(methods)]


def summarize_central_fold_check(scores, operating_points):
    central = operating_points.loc[
        operating_points["reference_recall_target"].eq(0.80) & operating_points["method"].eq(WITH_FAILURES)
    ].iloc[0]
    flags = scores.loc[scores[WITH_FAILURES].ge(central["score_cutoff"])]
    limits = flags["fold"].value_counts().reindex(sorted(scores["fold"].unique()), fill_value=0)
    caught = pd.DataFrame({
        method: select_with_fold_limits(scores, method, limits).groupby("fold")["Churn"].sum()
        for method in USAGE_VARIANTS
    }).reindex(limits.index).fillna(0).astype(int)
    return caught.assign(records_selected=limits)


def main():
    development, _ = split_active_customers(pd.read_csv(DATA_PATH))
    prepared, fold_by_record = prepare_development(development)
    segment = prepared.loc[prepared[COMPLAINT_FIELD].eq(0)]
    reference = score_development_folds(development)
    reference_segment = reference.loc[reference[COMPLAINT_FIELD].eq(0)]
    methods = {**USAGE_VARIANTS, SPECIALIST_NAME: FEATURE_SETS[SPECIALIST_NAME]}
    scores = score_segment_variants(
        segment, fold_by_record.loc[segment.index], reference_segment, methods, transform_fold=add_usage_hinges
    )

    ranking = ranking_by_fold(scores, methods=USAGE_VARIANTS).drop(columns="churn_cases")
    print("Average precision by fold")
    print(ranking.T.assign(mean_ap=ranking.mean()).to_string(float_format="{:.3f}".format))

    operating_points = compare_operating_points(reference, scores, methods=methods)
    alarms = operating_points.pivot(index="method", columns="recall_target", values="false_alarms")
    print("\nFalse alarms at matched churn capture (21, 31, and 41 cases)")
    print(alarms.loc[list(USAGE_VARIANTS)].to_string())

    fixed_lists = catch_at_fixed_fold_lists(
        scores, operating_points, methods=USAGE_VARIANTS, reference_method=WITH_FAILURES
    ).pivot(index="method", columns="reference_churn_caught", values="churn_caught")
    print("\nChurn cases caught at the failed-call baseline's list size in each fold")
    print(fixed_lists.loc[list(USAGE_VARIANTS)].to_string())
    print("\nFold breakdown using the baseline's 31-case list sizes")
    print(summarize_central_fold_check(scores, operating_points).to_string())

    print("\nDiagnostic on the 13 churn cases in the previously identified usage group")
    print(summarize_rebound_cases(segment, scores, operating_points).to_string())


if __name__ == "__main__":
    main()
