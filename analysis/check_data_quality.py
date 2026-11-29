"""Audit published field domains, profile repetition, and usage consistency."""

import pandas as pd

from explore_training_data import DATA_PATH, identify_profiles, prepare_development, split_active_customers


COUNT_FIELDS = (
    "Call Failure", "Subscription Length", "Seconds of Use", "Frequency of use",
    "Frequency of SMS", "Distinct Called Numbers", "Age",
)
CODE_DOMAINS = {
    "Complains": (0, 1),
    "Age Group": (1, 2, 3, 4, 5),
    "Tariff Plan": (1, 2),
    "Status": (1, 2),
    "Churn": (0, 1),
}
EXPECTED_FIELDS = {*COUNT_FIELDS, *CODE_DOMAINS, "Charge Amount", "Customer Value"}
DOCUMENTED_CHARGE_CODES = range(10)


def audit_fields(raw):
    raw = raw.rename(columns=lambda field: " ".join(field.split()))
    if raw.columns.has_duplicates or set(raw.columns) != EXPECTED_FIELDS:
        missing = sorted(EXPECTED_FIELDS - set(raw.columns))
        unexpected = sorted(set(raw.columns) - EXPECTED_FIELDS)
        duplicates = raw.columns[raw.columns.duplicated()].tolist()
        raise ValueError(f"Unexpected CSV schema: missing={missing}, extra={unexpected}, duplicate={duplicates}.")
    if raw.empty:
        raise ValueError("Expected at least one data row.")

    trimmed = raw.apply(lambda column: column.str.strip())
    parsed = trimmed.apply(pd.to_numeric, errors="coerce")
    rows = []
    for field, values in parsed.items():
        blank = trimmed[field].isna() | trimmed[field].eq("")
        invalid_number = (values.isna() | values.isin([float("inf"), -float("inf")])) & ~blank
        finite = values.loc[~(blank | invalid_number)]
        invalid_domain = 0
        if field in CODE_DOMAINS:
            invalid_domain = int((~finite.isin(CODE_DOMAINS[field])).sum())
        elif field in COUNT_FIELDS or field == "Charge Amount":
            invalid_domain = int((finite.lt(0) | finite.mod(1).ne(0)).sum())

        rows.append({
            "field": field,
            "minimum": finite.min(),
            "maximum": finite.max(),
            "distinct_values": finite.nunique(),
            "blanks": int(blank.sum()),
            "nonfinite_or_nonnumeric": int(invalid_number.sum()),
            "invalid_domain": invalid_domain,
        })
    return parsed, pd.DataFrame(rows).set_index("field")


def profile_counts(records):
    profiles = records["Churn"].groupby(identify_profiles(records)).agg(records="size", labels="nunique")
    return {
        "records": len(records),
        "profiles": len(profiles),
        "repeated_profiles": int(profiles["records"].gt(1).sum()),
        "extra_identical_rows": int(records.duplicated().sum()),
        "profiles_with_both_labels": int(profiles["labels"].gt(1).sum()),
    }


def distinct_exceeds_calls(records):
    return records["Distinct Called Numbers"].gt(records["Frequency of use"])


def consistency_flags(records):
    calls = records["Frequency of use"]
    seconds = records["Seconds of Use"]
    return {
        "Undocumented charge code": int((~records["Charge Amount"].isin(DOCUMENTED_CHARGE_CODES)).sum()),
        "Distinct called numbers exceed reported calls": int(distinct_exceeds_calls(records).sum()),
        "Call failures exceed reported calls": int(records["Call Failure"].gt(calls).sum()),
        "Zero calls with positive duration": int((calls.eq(0) & seconds.gt(0)).sum()),
        "Positive calls with zero duration": int((calls.gt(0) & seconds.eq(0)).sum()),
    }


def report_repeat_order(raw):
    # The lags and row ranges below come from inspecting repeat positions in this CSV.
    lags = (50, 950, 1000)
    lag_matches = pd.DataFrame({
        lag: raw.eq(raw.shift(lag)).fillna(False).all(axis=1) for lag in lags
    })
    extra_repeats = int(raw.duplicated().sum())
    aligned_repeats = int(lag_matches.any(axis=1).sum())
    print("\nOrdered exact repeats (CSV lines count the header as line 1)")
    print(f"Earlier match at any of the lags {lags}: {aligned_repeats} of {extra_repeats} extra rows")
    block_size = 22
    for first_line, second_line in [(952, 1002), (1052, 2052)]:
        first = raw.iloc[first_line - 2 : first_line - 2 + block_size].reset_index(drop=True)
        second = raw.iloc[second_line - 2 : second_line - 2 + block_size].reset_index(drop=True)
        print(
            f"Lines {first_line}–{first_line + block_size - 1} and "
            f"{second_line}–{second_line + block_size - 1}: "
            f"same order and values={first.equals(second)}, "
            f"distinct rows in first block={len(first.drop_duplicates())}"
        )


def main():
    raw = pd.read_csv(DATA_PATH, dtype="string", keep_default_na=False)
    records, field_audit = audit_fields(raw)
    print("Field types and domains")
    print(field_audit.to_string())
    hard_checks = ["blanks", "nonfinite_or_nonnumeric", "invalid_domain"]
    if field_audit[hard_checks].sum().sum():
        raise SystemExit("Resolve the schema errors above before constructing analysis cohorts.")

    development, _ = split_active_customers(records)
    prepared, _ = prepare_development(development)
    cohorts = {
        "Full CSV": records,
        "Recorded active": records.loc[records["Status"].eq(1)],
        "Original development": development,
        "Prepared development": prepared,
    }
    print("\nProfile counts")
    print(pd.DataFrame({name: profile_counts(frame) for name, frame in cohorts.items()}).to_string())
    report_repeat_order(raw)
    print("\nFlags for source review")
    print(pd.DataFrame({name: consistency_flags(frame) for name, frame in cohorts.items()}).to_string())
    print("\nPublished age and age-group pairs")
    print(records[["Age Group", "Age"]].drop_duplicates().sort_values("Age Group").to_string(index=False))

    measures = development[[field for field in COUNT_FIELDS if field != "Age"]]
    tails = pd.DataFrame({
        "zeros": measures.eq(0).sum(),
        "median": measures.median(),
        "99th_percentile": measures.quantile(0.99),
        "maximum": measures.max(),
    })
    print("\nDevelopment measurement ranges and upper tails")
    print(tails.round(2).to_string())


if __name__ == "__main__":
    main()
