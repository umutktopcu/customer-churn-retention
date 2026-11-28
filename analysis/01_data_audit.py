"""Profile the UCI Iranian Churn data without modifying the source file."""

import csv
from collections import Counter, defaultdict
from pathlib import Path


DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "Customer Churn.csv"


def main():
    with DATA_PATH.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source)
        # Normalize header whitespace in memory so the source CSV stays intact.
        columns = [" ".join(column.split()) for column in next(reader)]
        rows = [tuple(row) for row in reader]

    if not rows or any(len(row) != len(columns) for row in rows):
        raise ValueError("Expected a non-empty CSV with the same number of fields in every row.")

    target_index = columns.index("Churn")
    status_index = columns.index("Status")
    missing_cells = sum(not value.strip() for row in rows for value in row)
    churn_counts = Counter(row[target_index] for row in rows)
    status_counts = Counter((row[status_index], row[target_index]) for row in rows)

    if set(churn_counts) - {"0", "1"} or {status for status, _ in status_counts} - {"1", "2"}:
        raise ValueError("Expected Churn codes 0 and 1 and Status codes 1 and 2.")

    print(f"Rows: {len(rows):,} | Columns: {len(columns)}")
    print(f"Blank fields: {missing_cells:,}")
    print(f"Churn cases: {churn_counts['1']:,} / {len(rows):,} ({churn_counts['1'] / len(rows):.2%})")
    print(f"Repeated full rows beyond the first occurrence: {len(rows) - len(set(rows)):,}")

    # Group identical feature values to detect overlap and conflicting labels.
    labels_by_features = defaultdict(Counter)
    for row in rows:
        features = row[:target_index] + row[target_index + 1:]
        labels_by_features[features][row[target_index]] += 1

    repeated_groups = [counts for counts in labels_by_features.values() if sum(counts.values()) > 1]
    conflicting_groups = sum(len(counts) > 1 for counts in repeated_groups)
    print(f"Repeated feature groups: {len(repeated_groups):,}")
    print(f"Rows in repeated feature groups: {sum(sum(counts.values()) for counts in repeated_groups):,}")
    print(f"Repeated feature groups with both labels: {conflicting_groups:,}")

    print("\nStatus       Non-churn     Churn     Total     Churn rate")
    for status, label in [("1", "Active"), ("2", "Non-active")]:
        non_churn = status_counts[status, "0"]
        churn = status_counts[status, "1"]
        total = non_churn + churn
        rate = f"{churn / total:.2%}" if total else "n/a"
        print(f"{label:<12} {non_churn:>9,} {churn:>9,} {total:>9,} {rate:>14}")


if __name__ == "__main__":
    main()
