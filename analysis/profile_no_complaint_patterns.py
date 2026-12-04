"""Investigate usage, tenure, and paired errors in the prepared no-complaint cohort."""

import pandas as pd

from evaluate_complaint_signal import COMPLAINT_FIELD, score_development_folds
from evaluate_no_complaint_features import FEATURE_SETS
from evaluate_no_complaint_model import SPECIALIST_NAME, compare_operating_points, score_segment_variants
from explore_training_data import DATA_PATH, prepare_development, split_active_customers


CALLS = "Frequency of use"
FAILURES = "Call Failure"
DURATION = "Seconds of Use"
TENURE = "Subscription Length"
TARIFF = "Tariff Plan"
TENURE_BAND = "Tenure third"
DURATION_BAND = "Call duration quartile"
WITH_FAILURES = "Add call failures"


def match_failed_calls(segment, keys):
    """Compare each churn case with all staying records that share the given inputs."""
    matches = []
    for _, group in segment.groupby(keys, observed=True):
        stayed = group.loc[group["Churn"].eq(0), FAILURES]
        if stayed.empty:
            continue
        for index, failures in group.loc[group["Churn"].eq(1), FAILURES].items():
            # Each churn case contributes one rank, regardless of its number of matches.
            rank = (stayed.lt(failures).sum() + 0.5 * stayed.eq(failures).sum()) / len(stayed)
            matches.append({"record": index, "matched_staying_records": len(stayed), "failed_call_rank": rank})
    return pd.DataFrame(matches, columns=["record", "matched_staying_records", "failed_call_rank"]).set_index("record")


def summarize_failure_matches(segment):
    with_tenure = segment.assign(**{TENURE_BAND: pd.qcut(segment[TENURE], q=3)})
    match_keys = ([CALLS], [CALLS, TARIFF], [CALLS, TARIFF, TENURE_BAND])
    comparisons = [match_failed_calls(with_tenure, keys) for keys in match_keys]
    summary = pd.DataFrame([
        {
            "match_on": ", ".join(keys),
            "churn_cases_matched": len(matches),
            "median_staying_matches": matches["matched_staying_records"].median(),
            "mean_failed_call_rank": matches["failed_call_rank"].mean(),
        }
        for keys, matches in zip(match_keys, comparisons, strict=True)
    ])
    exact_calls = comparisons[0]
    call_bands = pd.qcut(segment[CALLS], q=3).rename("Call frequency third")
    by_band = exact_calls.groupby(call_bands, observed=True)["failed_call_rank"].agg(
        churn_cases_matched="size", mean_failed_call_rank="mean"
    )
    return summary, by_band


def describe_prepaid_patterns(segment):
    prepaid = segment.loc[segment[TARIFF].eq(1)]
    tenure = pd.qcut(prepaid[TENURE], q=3).rename(TENURE_BAND)
    duration = pd.qcut(prepaid[DURATION], q=4).rename(DURATION_BAND)
    tables = []
    for fields in ([tenure, "Age Group"], [tenure, duration]):
        counts = prepaid.groupby(fields, observed=True)["Churn"].agg(records="size", churn_cases="sum")
        tables.append(counts.assign(churn_rate=counts["churn_cases"] / counts["records"]))
    return tables


def middle_tenure_duration_bands(records, bounds_source):
    """Assign the two middle duration quartiles within the middle tenure third."""
    lower, upper = bounds_source[TENURE].quantile([1 / 3, 2 / 3])
    durations = bounds_source[DURATION].quantile([0.25, 0.50, 0.75])
    middle = records.loc[records[TENURE].gt(lower) & records[TENURE].le(upper)]
    bands = pd.cut(middle[DURATION], bins=durations.to_numpy(), labels=[2, 3])
    return bands.dropna().rename(DURATION_BAND)


def summarize_duration_bands(prepaid, bands, groups):
    outcomes = prepaid.loc[bands.index, "Churn"]
    return outcomes.groupby([groups.loc[bands.index], bands], observed=True).agg(
        records="size", churn_cases="sum"
    ).unstack(DURATION_BAND)


def compare_duration_by_fold(prepaid, membership):
    fixed_bands = middle_tenure_duration_bands(prepaid, prepaid)
    other_fold_bands = pd.concat([
        middle_tenure_duration_bands(validation, prepaid.loc[membership.ne(fold)])
        for fold, validation in prepaid.groupby(membership)
    ])
    counts = pd.concat({
        "Prepared-cohort bounds": summarize_duration_bands(prepaid, fixed_bands, membership),
        "Bounds from other folds": summarize_duration_bands(prepaid, other_fold_bands, membership),
    })
    return fixed_bands, counts


def describe_duration_call_overlap(prepaid, bands):
    middle = prepaid.loc[bands.index].assign(**{DURATION_BAND: bands})
    call_ranges = middle.groupby(DURATION_BAND, observed=True)[CALLS].agg(["min", "median", "max"])
    comparisons = {}
    for fields in ([CALLS], [CALLS, TENURE]):
        represented_in_both = middle.groupby(fields)[DURATION_BAND].transform("nunique").eq(2)
        comparisons[", ".join(fields)] = middle.loc[represented_in_both].groupby(
            DURATION_BAND, observed=True
        )["Churn"].agg(records="size", churn_cases="sum")
    return call_ranges, pd.concat(comparisons)


def describe_duration_misses(segment, scores, fixed_bands, operating_points):
    # Use the earlier 80% overall recall point, which corresponds to 31 segment cases.
    central = operating_points.loc[operating_points["reference_recall_target"].eq(0.80)].set_index("method")
    methods = [SPECIALIST_NAME, WITH_FAILURES]
    flags = scores[methods].ge(central["score_cutoff"], axis="columns")
    rebound_indices = fixed_bands.index[fixed_bands.eq(3)]
    comparison = scores.loc[rebound_indices, ["Churn"]].join(flags.loc[rebound_indices])
    counts = comparison.groupby(methods)["Churn"].agg(records="size", churn_cases="sum")
    misses = scores.index[scores["Churn"].eq(1) & ~flags.any(axis=1)]
    missed_profiles = segment.loc[misses.intersection(rebound_indices), [TENURE, DURATION, CALLS, FAILURES]]
    return counts, missed_profiles, len(misses)


def compare_selection_changes(scores, operating_points):
    changes = []
    examples = []
    for recall, point in operating_points.groupby("recall_target"):
        target_cases = round(recall * scores["Churn"].sum())
        cutoffs = point.set_index("method")["score_cutoff"]
        starting = scores.index[scores[SPECIALIST_NAME].ge(cutoffs[SPECIALIST_NAME])]
        with_failures = scores.index[scores[WITH_FAILURES].ge(cutoffs[WITH_FAILURES])]
        groups = {
            "Both": starting.intersection(with_failures),
            "Starting model only": starting.difference(with_failures),
            "Failed-call model only": with_failures.difference(starting),
        }
        for name, group in groups.items():
            caught = scores.loc[group, "Churn"].eq(1)
            changes.append({
                "target_cases": target_cases,
                "selection": name,
                "churn_cases": int(caught.sum()),
                "false_alarms": int((~caught).sum()),
            })
            if name != "Both":
                examples.append(pd.DataFrame(
                    {"target_cases": target_cases, "selection": name}, index=caught.index[caught]
                ))
    return pd.DataFrame(changes), pd.concat(examples)


def main():
    development, _ = split_active_customers(pd.read_csv(DATA_PATH))
    prepared, fold_by_record = prepare_development(development)
    segment = prepared.loc[prepared[COMPLAINT_FIELD].eq(0)]

    comparisons, call_bands = summarize_failure_matches(segment)
    percentage = "{:.1%}".format
    print("Failed-call ranks among matched staying records")
    print(comparisons.to_string(index=False, formatters={"mean_failed_call_rank": percentage}))
    print("\nExact call-count matches by call frequency third")
    print(call_bands.to_string(formatters={"mean_failed_call_rank": percentage}))

    age, duration = describe_prepaid_patterns(segment)
    print("\nAge and subscription length among prepaid records without a complaint")
    print(age.to_string(formatters={"churn_rate": percentage}))
    print("\nCall duration and subscription length among prepaid records without a complaint")
    print(duration.to_string(formatters={"churn_rate": percentage}))

    prepaid = segment.loc[segment[TARIFF].eq(1)]
    membership = fold_by_record.loc[prepaid.index].rename("fold")
    fixed_bands, by_fold = compare_duration_by_fold(prepaid, membership)
    print("\nMiddle duration quartiles by validation fold within the middle tenure third")
    print(by_fold.to_string())
    print("\nMiddle duration quartiles by exact subscription length")
    print(summarize_duration_bands(prepaid, fixed_bands, prepaid[TENURE]).to_string())
    call_ranges, shared_calls = describe_duration_call_overlap(prepaid, fixed_bands)
    print("\nReported call counts within the two middle duration quartiles")
    print(call_ranges.to_string())
    print("\nMatching call counts represented in both duration quartiles")
    print(shared_calls.to_string())

    reference = score_development_folds(development)
    no_complaint = reference.loc[reference[COMPLAINT_FIELD].eq(0)]
    features = {method: FEATURE_SETS[method] for method in (SPECIALIST_NAME, WITH_FAILURES)}
    scores = score_segment_variants(segment, fold_by_record.loc[segment.index], no_complaint, features)
    operating_points = compare_operating_points(reference, scores, methods=features)
    changes, examples = compare_selection_changes(scores, operating_points)
    print("\nPaired selection changes at the same churn capture")
    print(changes.to_string(index=False))

    print("\nChurn profiles selected by just one model")
    print(examples.join(segment[[CALLS, FAILURES, TENURE]]).to_string(index=False))

    print("\nSelection outcomes in the third duration quartile at the 31-case comparison")
    outcomes, missed_profiles, all_common_misses = describe_duration_misses(
        segment, scores, fixed_bands, operating_points
    )
    print(outcomes.to_string())
    print(f"\nProfiles of {len(missed_profiles)} of the {all_common_misses} cases missed by both models")
    print(missed_profiles.to_string(index=False))


if __name__ == "__main__":
    main()
