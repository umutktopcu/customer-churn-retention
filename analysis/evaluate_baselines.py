"""Compare outreach rules under the same contact budget on development data."""

from random import Random

import pandas as pd

from explore_training_data import DATA_PATH, grouped_splits, split_active_customers


CONTACT_BUDGET_PERCENT = 10
TIE_BREAK_SEED = 42


def shuffle_for_ties(records, fold):
    positions = Random(TIE_BREAK_SEED + fold).sample(range(len(records)), len(records))
    return records.iloc[positions]


def rank_complaint_then_numbers(records):
    has_complaint = records["Complains"].eq(1)
    without_complaint = records.loc[~has_complaint].sort_values(
        "Distinct Called Numbers", kind="stable"
    )
    return pd.concat([records.loc[has_complaint], without_complaint])


def evaluate_baselines(development):
    fold_results = []
    for fold, (_, validation_positions) in enumerate(grouped_splits(development), start=1):
        validation = development.iloc[validation_positions]
        record_count = len(validation)
        capacity = record_count * CONTACT_BUDGET_PERCENT // 100
        churn_cases = validation["Churn"].sum()

        # Share one random order so the rules use the same tie-break within a fold.
        random_order = shuffle_for_ties(validation, fold)
        complaint_order = random_order.sort_values("Complains", ascending=False, kind="stable")
        complaint_then_numbers = rank_complaint_then_numbers(random_order)

        fold_results.append({
            "fold": fold,
            "records": record_count,
            "contacts": capacity,
            "churn_cases": churn_cases,
            "random_hits": random_order.head(capacity)["Churn"].sum(),
            "complaint_first_hits": complaint_order.head(capacity)["Churn"].sum(),
            "complaint_then_numbers_hits": complaint_then_numbers.head(capacity)["Churn"].sum(),
            "random_expected_hits": capacity * churn_cases / record_count,
        })

    return pd.DataFrame(fold_results)


def main():
    records = pd.read_csv(DATA_PATH)
    development, _ = split_active_customers(records)
    results = evaluate_baselines(development)
    print(results.to_string(index=False, formatters={"random_expected_hits": "{:.2f}".format}))

    total_contacts = results["contacts"].sum()
    total_churn = results["churn_cases"].sum()
    print(f"\nDevelopment totals: {total_contacts} contacts, {total_churn} churn cases")

    rules = [
        ("Random selection", "random_hits"),
        ("Complaint first", "complaint_first_hits"),
        ("Complaint, then fewer distinct numbers", "complaint_then_numbers_hits"),
    ]
    for name, column in rules:
        hits = results[column].sum()
        precision = hits / total_contacts
        recall = hits / total_churn
        print(f"{name}: {hits} captured | Precision {precision:.2%} | Recall {recall:.2%}")

    expected = results["random_expected_hits"].sum()
    print(f"Expected churn captured by random selection: {expected:.2f}")


if __name__ == "__main__":
    main()
