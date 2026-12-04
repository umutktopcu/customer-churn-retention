"""Audit candidate fields and compare input changes for churn without a recorded complaint."""

import pandas as pd

from check_data_quality import CODE_DOMAINS
from evaluate_complaint_signal import COMPLAINT_FIELD, compare_recall_targets, score_development_folds
from evaluate_logistic_models import CORE_FEATURES, CORE_NAME
from evaluate_no_complaint_model import (
    SPECIALIST_NAME, compare_operating_points, ranking_by_fold, score_segment_variants,
)
from explore_training_data import DATA_PATH, prepare_development, split_active_customers


CORE_INPUTS = [field for field in CORE_FEATURES if field != COMPLAINT_FIELD]
AGE_GROUPS = CODE_DOMAINS["Age Group"]
AGE_INDICATORS = {f"Age group {code}": code for code in AGE_GROUPS[1:]}
FEATURE_SETS = {
    SPECIALIST_NAME: CORE_INPUTS,
    **{f"Remove {field}": [item for item in CORE_INPUTS if item != field] for field in CORE_INPUTS},
    "Add call frequency": [*CORE_INPUTS, "Frequency of use"],
    "Add call duration": [*CORE_INPUTS, "Seconds of Use"],
    "Add tariff plan": [*CORE_INPUTS, "Tariff Plan"],
    "Add call failures": [*CORE_INPUTS, "Call Failure"],
    "Add age group": [*CORE_INPUTS, *AGE_INDICATORS],
}


def add_age_indicators(segment):
    """Use one indicator per documented age group, with group 1 as the reference."""
    return segment.assign(**{name: segment["Age Group"].eq(code).astype(int) for name, code in AGE_INDICATORS.items()})


def describe_shared_errors(segment, reference_scores, scores):
    reference_point = compare_recall_targets(reference_scores, methods=(CORE_NAME,), recall_targets=(0.80,)).iloc[0]
    general_flags = scores.index[scores[CORE_NAME].ge(reference_point["score_cutoff"])]
    specialist_flags = scores.sort_values(SPECIALIST_NAME, ascending=False, kind="stable").head(len(general_flags)).index
    churn = segment["Churn"].eq(1)
    common_misses = segment.loc[churn & ~segment.index.isin(general_flags.union(specialist_flags))]
    common_alarms = segment.loc[~churn & segment.index.isin(general_flags.intersection(specialist_flags))]
    profiles = pd.DataFrame({
        f"Missed by both (n={len(common_misses)})": common_misses.median(),
        f"Flagged by both, stayed (n={len(common_alarms)})": common_alarms.median(),
    })
    print(f"\nShared errors at {len(general_flags)} flagged records per model in the segment")
    print(profiles.drop(index=["Churn", COMPLAINT_FIELD, "Status"]).round(2).to_string())


def describe_fields(segment):
    correlations = segment.corr(method="spearman")
    fields = pd.DataFrame({
        "distinct_values": segment.nunique(),
        "spearman_with_churn": correlations["Churn"],
    }).drop(index="Churn")
    print("Feature inventory in the prepared no-complaint cohort")
    print(fields.to_string(float_format="{:+.3f}".format, na_rep="constant"))
    print("\nSelected associations between candidate fields")
    for first, second in [("Frequency of use", "Seconds of Use"), ("Frequency of use", "Call Failure"),
                          ("Frequency of SMS", "Customer Value"), ("Age", "Age Group")]:
        print(f"{first} and {second}: {correlations.loc[first, second]:+.3f}")

    for field in ("Tariff Plan", "Age Group", "Charge Amount"):
        levels = segment.groupby(field)["Churn"].agg(records="size", churn_cases="sum")
        print(f"\n{field} counts")
        print(levels.to_string())

    # These descriptive call bands stay outside the feature sets.
    call_bands = pd.qcut(segment["Frequency of use"], q=3)
    any_failure = segment["Call Failure"].gt(0).rename("Any call failure")
    failure_comparison = segment.groupby([call_bands, any_failure], observed=True)["Churn"].agg(
        records="size", churn_cases="sum"
    )
    print("\nCall-failure observations within call-frequency bands")
    print(failure_comparison.to_string())


def select_with_fold_limits(scores, method, flags_by_fold):
    ranked = scores.sort_values(method, ascending=False, kind="stable")
    position_in_fold = ranked.groupby("fold").cumcount()
    return ranked.loc[position_in_fold.lt(ranked["fold"].map(flags_by_fold))]


def catch_at_fixed_fold_lists(scores, operating_points, *, methods=FEATURE_SETS, reference_method=SPECIALIST_NAME):
    reference_points = operating_points.loc[operating_points["method"].eq(reference_method)]
    rows = []
    for point in reference_points.itertuples(index=False):
        reference_flagged = scores.loc[scores[reference_method].ge(point.score_cutoff)]
        flags_by_fold = reference_flagged["fold"].value_counts().reindex(scores["fold"].unique(), fill_value=0)
        for method in methods:
            selected = select_with_fold_limits(scores, method, flags_by_fold)
            rows.append({
                "method": method,
                "reference_churn_caught": point.churn_caught,
                "churn_caught": int(selected["Churn"].sum()),
            })
    return pd.DataFrame(rows)


def main():
    development, _ = split_active_customers(pd.read_csv(DATA_PATH))
    prepared, fold_by_record = prepare_development(development)
    segment = prepared.loc[prepared[COMPLAINT_FIELD].eq(0)]
    describe_fields(segment)

    reference_scores = score_development_folds(development)
    no_complaint_reference = reference_scores.loc[reference_scores[COMPLAINT_FIELD].eq(0)]
    scores = score_segment_variants(
        add_age_indicators(segment), fold_by_record.loc[segment.index], no_complaint_reference, FEATURE_SETS
    )
    describe_shared_errors(segment, reference_scores, scores)

    ranking = ranking_by_fold(scores, methods=FEATURE_SETS).drop(columns="churn_cases")
    print("\nAverage precision by fold and mean across folds")
    ranking_table = ranking.T.assign(mean_ap=ranking.mean())
    print(ranking_table.to_string(float_format="{:.3f}".format))

    at_matched_recall = compare_operating_points(reference_scores, scores, methods=FEATURE_SETS)
    comparison = at_matched_recall.pivot(index="method", columns="recall_target", values="false_alarms")
    comparison = comparison.rename(columns=lambda recall: f"False alarms at {recall:.0%} subgroup recall")
    print("\nFalse alarms at matched churn capture in the no-complaint cohort")
    print(comparison.loc[list(FEATURE_SETS)].to_string())

    print("\nDetailed threshold comparisons")
    print(at_matched_recall[["method", "recall_target", "churn_caught", "flagged", "false_alarms"]].to_string(
        index=False, formatters={"recall_target": "{:.0%}".format},
    ))

    fixed_fold_lists = catch_at_fixed_fold_lists(scores, at_matched_recall).pivot(
        index="method", columns="reference_churn_caught", values="churn_caught"
    )
    print("\nChurn cases caught at the reference model's list size in each fold")
    print(fixed_fold_lists.loc[list(FEATURE_SETS)].to_string())


if __name__ == "__main__":
    main()
