"""Compare the outreach rule and model after retaining one row per exact match."""

import pandas as pd

from evaluate_baselines import CONTACT_CAPACITY_PERCENT, rank_complaint_then_numbers, shuffle_for_ties
from evaluate_logistic_models import BASELINE_NAME, CORE_FEATURES, CORE_NAME, rank_model_contacts
from explore_training_data import DATA_PATH, grouped_splits, split_active_customers


def evaluate_deduplicated(development):
    development = development.rename(columns=lambda field: " ".join(field.split()))
    results = []
    for fold, (training_positions, validation_positions) in enumerate(grouped_splits(development), start=1):
        training = development.iloc[training_positions]
        original_validation = development.iloc[validation_positions]
        # Match all fields, including the observed outcome, within the existing partitions.
        unique_training = training.drop_duplicates(keep="first")
        unique_validation = original_validation.drop_duplicates(keep="first")
        validation = shuffle_for_ties(unique_validation, fold)
        capacity = len(validation) * CONTACT_CAPACITY_PERCENT // 100
        reference = rank_model_contacts(training, validation, CORE_FEATURES, capacity)
        reference_churn = reference.index[reference["Churn"].eq(1)]
        lists = {
            BASELINE_NAME: rank_complaint_then_numbers(validation).head(capacity),
            f"{CORE_NAME}, all training rows": reference,
            f"{CORE_NAME}, deduplicated training": rank_model_contacts(
                unique_training, validation, CORE_FEATURES, capacity
            ),
        }
        for method, selected in lists.items():
            captured = selected.loc[selected["Churn"].eq(1)]
            results.append({
                "fold": fold,
                "method": method,
                "validation_records": len(validation),
                "repeats_removed": len(original_validation) - len(validation),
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
    print(results.to_string(index=False))

    summary = results.drop(columns="fold").groupby("method", sort=False).sum()
    summary["precision"] = summary["captured"] / summary["contacts"]
    summary["recall"] = summary["captured"] / summary["available_churn"]
    print("\nTotals across folds")
    print(summary.to_string(formatters={"precision": "{:.2%}".format, "recall": "{:.2%}".format}))


if __name__ == "__main__":
    main()
