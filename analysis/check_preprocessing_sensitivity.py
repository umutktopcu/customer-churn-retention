"""Compare two data-handling choices on the existing development folds."""

import pandas as pd

from check_data_quality import distinct_exceeds_calls
from evaluate_baselines import CONTACT_CAPACITY_PERCENT, shuffle_for_ties
from evaluate_logistic_models import CORE_FEATURES, rank_model_contacts
from explore_training_data import DATA_PATH, grouped_splits, identify_profiles, split_active_customers


def equal_profile_weights(training):
    """Give each original input profile equal total weight and keep mean row weight one."""
    profile_ids = identify_profiles(training)
    profile_sizes = profile_ids.value_counts()
    return (len(training) / len(profile_sizes)) / profile_ids.map(profile_sizes)


def compare_preprocessing(development):
    development = development.rename(columns=lambda field: " ".join(field.split()))
    rows = []
    for fold, (train_positions, validation_positions) in enumerate(grouped_splits(development), start=1):
        train = development.iloc[train_positions]
        validation = shuffle_for_ties(development.iloc[validation_positions], fold)
        capacity = len(validation) * CONTACT_CAPACITY_PERCENT // 100
        by_row = rank_model_contacts(train, validation, CORE_FEATURES, capacity)
        flagged_training = distinct_exceeds_calls(train)
        filtered_train = train.loc[~flagged_training]
        by_profile = rank_model_contacts(
            train, validation, CORE_FEATURES, capacity, training_weights=equal_profile_weights(train)
        )
        without_flagged = rank_model_contacts(filtered_train, validation, CORE_FEATURES, capacity)
        alternatives = [
            ("Equal profile weight", by_profile, 0),
            ("Exclude flagged training records", without_flagged, len(train) - len(filtered_train)),
        ]
        row_hits = by_row.index[by_row["Churn"].eq(1)]
        for method, selected, removed in alternatives:
            hits = selected.index[selected["Churn"].eq(1)]
            rows.append({
                "fold": fold,
                "method": method,
                "selected": capacity,
                "training_records_excluded": removed,
                "reference_hits": len(row_hits),
                "alternative_hits": len(hits),
                "selections_replaced": len(selected.index.difference(by_row.index)),
                "gained_churn": len(hits.difference(row_hits)),
                "lost_churn": len(row_hits.difference(hits)),
            })
    return pd.DataFrame(rows)


def main():
    development, _ = split_active_customers(pd.read_csv(DATA_PATH))
    results = compare_preprocessing(development)
    print("Development sensitivity to preprocessing choices")
    print(results.to_string(index=False))
    print("\nTotals across folds (training exclusions count fold occurrences)")
    print(results.drop(columns="fold").groupby("method", sort=False).sum().to_string())


if __name__ == "__main__":
    main()
