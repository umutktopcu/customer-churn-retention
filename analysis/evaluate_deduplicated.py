"""Compare the outreach rule and model after retaining one row per exact match."""

import pandas as pd

from check_data_quality import distinct_exceeds_calls
from evaluate_baselines import CONTACT_CAPACITY_PERCENT, rank_complaint_then_numbers, shuffle_for_ties
from evaluate_logistic_models import BASELINE_NAME, CORE_FEATURES, CORE_NAME, rank_model_contacts
from explore_training_data import DATA_PATH, prepare_development, split_active_customers


def evaluate_deduplicated(development):
    prepared, fold_by_record = prepare_development(development)
    development = development.rename(columns=lambda field: " ".join(field.split()))
    prepared_folds = fold_by_record.loc[prepared.index]
    results = []
    for fold in sorted(fold_by_record.unique().tolist()):
        original_validation = fold_by_record.eq(fold)
        prepared_validation = prepared_folds.eq(fold)
        training = development.loc[~original_validation]
        unique_training = prepared.loc[~prepared_validation]
        validation = shuffle_for_ties(prepared.loc[prepared_validation], fold)
        capacity = len(validation) * CONTACT_CAPACITY_PERCENT // 100
        reference = rank_model_contacts(unique_training, validation, CORE_FEATURES, capacity)
        reference_churn = reference.index[reference["Churn"].eq(1)]
        filtered_training = unique_training.loc[~distinct_exceeds_calls(unique_training)]
        lists = {
            BASELINE_NAME: rank_complaint_then_numbers(validation).head(capacity),
            f"{CORE_NAME}, all training rows": rank_model_contacts(training, validation, CORE_FEATURES, capacity),
            f"{CORE_NAME}, deduplicated training": reference,
            f"{CORE_NAME}, deduplicated training without flagged counts": rank_model_contacts(
                filtered_training, validation, CORE_FEATURES, capacity
            ),
        }
        for method, selected in lists.items():
            captured = selected.loc[selected["Churn"].eq(1)]
            results.append({
                "fold": fold,
                "method": method,
                "validation_records": len(validation),
                "repeats_removed": int(original_validation.sum()) - len(validation),
                "available_churn": validation["Churn"].sum(),
                "contacts": len(selected),
                "captured": len(captured),
                "captured_without_complaint": captured["Complains"].eq(0).sum(),
                "selections_replaced_vs_reference": len(selected.index.difference(reference.index)),
                "churn_replaced_vs_reference": len(captured.index.difference(reference_churn)),
            })
    return pd.DataFrame(results)


def main():
    development, _ = split_active_customers(pd.read_csv(DATA_PATH))
    results = evaluate_deduplicated(development)
    print("Development folds with one validation row per exact match")
    print("Selection changes use the model trained on deduplicated rows as the reference.")
    print(results.to_string(index=False))

    summary = results.drop(columns="fold").groupby("method", sort=False).sum()
    summary["precision"] = summary["captured"] / summary["contacts"]
    summary["recall"] = summary["captured"] / summary["available_churn"]
    print("\nTotals across folds")
    print(summary.to_string(formatters={"precision": "{:.2%}".format, "recall": "{:.2%}".format}))


if __name__ == "__main__":
    main()
