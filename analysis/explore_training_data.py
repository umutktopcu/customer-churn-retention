"""Reserve a grouped holdout and explore the development cohort."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "Customer Churn.csv"


def identify_profiles(records):
    """Assign the same ID to records with identical original input values."""
    feature_columns = records.columns.drop("Churn").tolist()
    return records.groupby(feature_columns, sort=False, dropna=False).ngroup()


def grouped_splits(records):
    """Yield five positional splits while keeping identical input profiles together."""
    profile_ids = identify_profiles(records)
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    for training, validation in splitter.split(records, y=records["Churn"], groups=profile_ids):
        if set(profile_ids.iloc[training]) & set(profile_ids.iloc[validation]):
            raise RuntimeError("Identical profiles overlap between split partitions.")
        yield training, validation


def split_active_customers(records):
    """Use the first grouped fold as the holdout for the active cohort."""
    active = records.loc[records["Status"].eq(1)]
    development_positions, test_positions = next(grouped_splits(active))
    return active.iloc[development_positions], active.iloc[test_positions]


def prepare_development(development):
    """Return the cleaned records and original validation fold for each source index."""
    development = development.rename(columns=lambda field: " ".join(field.split()))
    fold_by_record = pd.Series(0, index=development.index, name="validation_fold")
    for fold, (_, validation_positions) in enumerate(grouped_splits(development), start=1):
        fold_by_record.iloc[validation_positions] = fold

    # Assign folds before removing exact repeats to preserve the established partitions.
    return development.drop_duplicates(keep="first"), fold_by_record


def main():
    records = pd.read_csv(DATA_PATH)
    development, test = split_active_customers(records)

    for name, partition in [("Development", development), ("Reserved test", test)]:
        churn_cases = partition["Churn"].sum()
        churn_rate = churn_cases / len(partition)
        print(f"{name}: {len(partition):,} records, {churn_cases} churn cases ({churn_rate:.2%})")

    # Explore candidate inputs on development data to preserve the holdout.
    for feature in ["Complains", "Tariff Plan"]:
        segment = development.groupby(feature)["Churn"].agg(records="size", churn_cases="sum")
        segment["churn_rate"] = segment["churn_cases"] / segment["records"]
        print(f"\nDevelopment churn by {feature}")
        print(segment.to_string(formatters={"churn_rate": "{:.2%}".format}))


if __name__ == "__main__":
    main()
