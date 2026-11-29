"""Measure how recorded complaints affect outreach rankings on prepared development data."""

import pandas as pd

from evaluate_baselines import CONTACT_CAPACITY_PERCENT, rank_complaint_then_numbers, shuffle_for_ties
from evaluate_logistic_models import BASELINE_NAME, CORE_FEATURES, CORE_NAME, rank_model_contacts
from explore_training_data import DATA_PATH, prepare_development, split_active_customers


COMPLAINT_FIELD = "Complains"
COMPLAINT_ONLY = "Complaint only"
WITHOUT_COMPLAINT = "Logistic (without complaint)"
CAPACITY_PERCENTS = (5, CONTACT_CAPACITY_PERCENT, 15, 20)


def evaluate_complaint_signal(development):
    prepared, fold_by_record = prepare_development(development)
    prepared_folds = fold_by_record.loc[prepared.index]
    noncomplaint_features = [field for field in CORE_FEATURES if field != COMPLAINT_FIELD]
    rows = []
    for fold in sorted(prepared_folds.unique().tolist()):
        is_validation = prepared_folds.eq(fold)
        training = prepared.loc[~is_validation]
        validation = shuffle_for_ties(prepared.loc[is_validation], fold)
        available_churn = validation.loc[validation["Churn"].eq(1)]
        rankings = {
            COMPLAINT_ONLY: validation.sort_values(COMPLAINT_FIELD, ascending=False, kind="stable"),
            BASELINE_NAME: rank_complaint_then_numbers(validation),
            WITHOUT_COMPLAINT: rank_model_contacts(training, validation, noncomplaint_features, len(validation)),
            CORE_NAME: rank_model_contacts(training, validation, CORE_FEATURES, len(validation)),
        }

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
    results = evaluate_complaint_signal(development)
    primary = results.loc[results["capacity_percent"].eq(CONTACT_CAPACITY_PERCENT)]
    method_order = primary["method"].unique()
    summary = primary.drop(columns=["fold", "capacity_percent"]).groupby("method", sort=False).sum()
    summary["precision"] = summary["captured"] / summary["contacts"]
    summary["recall"] = summary["captured"] / summary["available_churn"]
    print(f"Development totals at {CONTACT_CAPACITY_PERCENT}% capacity")
    print(summary.to_string(formatters={"precision": "{:.2%}".format, "recall": "{:.2%}".format}))

    print("\nChurn cases captured by fold at the primary capacity")
    print(primary.pivot(index="fold", columns="method", values="captured")[method_order].to_string())

    by_capacity = results.groupby(["capacity_percent", "method"])[["contacts", "captured"]].sum()
    captured = by_capacity["captured"].unstack("method")
    captured.insert(0, "contacts", by_capacity["contacts"].unstack("method")[CORE_NAME])
    print("\nChurn cases captured as capacity changes")
    print(captured[["contacts", *method_order]].to_string())


if __name__ == "__main__":
    main()
