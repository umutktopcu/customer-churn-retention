"""Measure how recorded complaints affect churn scores on prepared development data."""

import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

from evaluate_baselines import CONTACT_CAPACITY_PERCENT, shuffle_for_ties
from evaluate_logistic_models import BASELINE_NAME, CORE_FEATURES, CORE_NAME, score_churn_risk
from explore_training_data import DATA_PATH, prepare_development, split_active_customers


COMPLAINT_FIELD = "Complains"
COMPLAINT_ONLY = "Complaint only"
WITHOUT_COMPLAINT = "Logistic (without complaint)"
METHODS = (COMPLAINT_ONLY, BASELINE_NAME, WITHOUT_COMPLAINT, CORE_NAME)
CAPACITY_PERCENTS = (5, CONTACT_CAPACITY_PERCENT, 15, 20)
RECALL_TARGETS = (0.70, 0.80, 0.90)


def score_development_folds(development):
    prepared, fold_by_record = prepare_development(development)
    prepared_folds = fold_by_record.loc[prepared.index]
    noncomplaint_features = [field for field in CORE_FEATURES if field != COMPLAINT_FIELD]
    predictions = []
    for fold in sorted(prepared_folds.unique().tolist()):
        is_validation = prepared_folds.eq(fold)
        training = prepared.loc[~is_validation]
        validation = shuffle_for_ties(prepared.loc[is_validation], fold)
        complaint = validation[COMPLAINT_FIELD]
        usage_priority = -validation["Distinct Called Numbers"]
        scores = {
            COMPLAINT_ONLY: complaint,
            BASELINE_NAME: usage_priority.mask(complaint.eq(1), usage_priority.max() + 1),
            WITHOUT_COMPLAINT: score_churn_risk(training, validation, noncomplaint_features),
            CORE_NAME: score_churn_risk(training, validation, CORE_FEATURES),
        }
        predictions.append(validation[["Churn", COMPLAINT_FIELD]].assign(fold=fold, **scores))
    return pd.concat(predictions)


def summarize_ranking(predictions):
    rows = []
    for fold, validation in predictions.groupby("fold"):
        segments = {"All records": validation, "Without complaint": validation.loc[validation[COMPLAINT_FIELD].eq(0)]}
        for segment, records in segments.items():
            for method in METHODS:
                rows.append({
                    "fold": fold,
                    "segment": segment,
                    "method": method,
                    "average_precision": average_precision_score(records["Churn"], records[method]),
                })
    return pd.DataFrame(rows)


def compare_recall_targets(predictions, *, methods=(WITHOUT_COMPLAINT, CORE_NAME), recall_targets=RECALL_TARGETS):
    churn = predictions["Churn"].eq(1)
    rows = []
    for method in methods:
        scores = predictions[method]
        _, recall, thresholds = precision_recall_curve(churn, scores)
        for target in recall_targets:
            # Choose the smallest flagged set that achieves the illustrated recall target.
            threshold = thresholds[recall[:-1] >= target][-1]
            flagged = scores.ge(threshold)
            caught = int((flagged & churn).sum())
            count = int(flagged.sum())
            rows.append({
                "method": method,
                "recall_target": target,
                "score_cutoff": threshold,
                "flagged": count,
                "churn_caught": caught,
                "churn_missed": int(churn.sum()) - caught,
                "false_alarms": count - caught,
                "recall": caught / churn.sum(),
                "precision": caught / count,
            })
    return pd.DataFrame(rows)


def evaluate_contact_lists(predictions):
    rows = []
    for fold, validation in predictions.groupby("fold"):
        available_churn = validation.loc[validation["Churn"].eq(1)]
        rankings = {method: validation.sort_values(method, ascending=False, kind="stable") for method in METHODS}

        for percent in CAPACITY_PERCENTS:
            capacity = len(validation) * percent // 100
            core_hits = rankings[CORE_NAME].head(capacity).index.intersection(available_churn.index)
            for method, ranking in rankings.items():
                selected = ranking.head(capacity)
                captured = selected.loc[selected["Churn"].eq(1)]
                rows.append({
                    "fold": fold,
                    "capacity_percent": percent,
                    "method": method,
                    "contacts": len(selected),
                    "available_churn": len(available_churn),
                    "captured": len(captured),
                    "with_complaint": int(captured[COMPLAINT_FIELD].eq(1).sum()),
                    "without_complaint": int(captured[COMPLAINT_FIELD].eq(0).sum()),
                    "gained_vs_core": len(captured.index.difference(core_hits)),
                    "lost_vs_core": len(core_hits.difference(captured.index)),
                })
    return pd.DataFrame(rows)


def main():
    development, _ = split_active_customers(pd.read_csv(DATA_PATH))
    predictions = score_development_folds(development)
    ranking = summarize_ranking(predictions)
    overall = ranking.groupby(["method", "segment"])["average_precision"].mean().unstack("segment")
    print("Mean average precision across the full validation rankings")
    print(overall.loc[list(METHODS)].to_string(float_format="{:.3f}".format))
    print("\nAverage precision by fold, all records")
    all_records = ranking.loc[ranking["segment"].eq("All records")]
    by_fold = all_records.pivot(index="fold", columns="method", values="average_precision")
    print(by_fold[list(METHODS)].to_string(float_format="{:.3f}".format))

    thresholds = compare_recall_targets(predictions)
    percent_format = "{:.2%}".format
    print("\nExploratory threshold trade-offs on the pooled development scores")
    print(thresholds.to_string(index=False, formatters={
        "recall_target": "{:.0%}".format, "score_cutoff": "{:.5f}".format,
        "precision": percent_format, "recall": percent_format,
    }))

    results = evaluate_contact_lists(predictions)
    scenario = results.loc[results["capacity_percent"].eq(CONTACT_CAPACITY_PERCENT)]
    summary = scenario.drop(columns=["fold", "capacity_percent"]).groupby("method", sort=False).sum()
    summary["precision"] = summary["captured"] / summary["contacts"]
    summary["recall"] = summary["captured"] / summary["available_churn"]
    print(f"\nOutreach example at {CONTACT_CAPACITY_PERCENT}% capacity")
    print(summary.to_string(formatters={"precision": percent_format, "recall": percent_format}))

    print(f"\nChurn cases captured by fold at {CONTACT_CAPACITY_PERCENT}% capacity")
    print(scenario.pivot(index="fold", columns="method", values="captured")[list(METHODS)].to_string())

    by_capacity = results.groupby(["capacity_percent", "method"])[["contacts", "captured"]].sum()
    captured = by_capacity["captured"].unstack("method")
    captured.insert(0, "contacts", by_capacity["contacts"].unstack("method")[CORE_NAME])
    print("\nChurn cases captured as capacity changes")
    print(captured[["contacts", *METHODS]].to_string())


if __name__ == "__main__":
    main()
