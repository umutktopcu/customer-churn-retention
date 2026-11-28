"""Reserve a grouped holdout and explore the development cohort."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "Customer Churn.csv"


def split_active_customers(records):
    """Keep identical input profiles together and use the first fold as the holdout."""
    active = records.loc[records["Status"].eq(1)]
    feature_columns = active.columns.drop("Churn").tolist()
    profile_ids = active.groupby(feature_columns, sort=False, dropna=False).ngroup()

    # Five folds reserve about 20% of the records while keeping class ratios close.
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    development_positions, test_positions = next(
        splitter.split(active, y=active["Churn"], groups=profile_ids)
    )
    if set(profile_ids.iloc[development_positions]) & set(profile_ids.iloc[test_positions]):
        raise RuntimeError("Identical profiles overlap between development and test data.")

    return active.iloc[development_positions], active.iloc[test_positions]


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
