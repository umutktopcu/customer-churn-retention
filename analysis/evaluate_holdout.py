"""Evaluate the selected model and outreach rule on the reserved test cohort."""

import pandas as pd

from evaluate_baselines import CONTACT_CAPACITY_PERCENT, rank_complaint_then_numbers, shuffle_for_ties
from evaluate_logistic_models import BASELINE_NAME, CORE_FEATURES, CORE_NAME, rank_model_contacts
from explore_training_data import DATA_PATH, split_active_customers


def rank_holdout(development, holdout):
    """Return both frozen rankings with the same seeded tie order."""
    development = development.rename(columns=lambda name: " ".join(name.split()))
    holdout = holdout.rename(columns=lambda name: " ".join(name.split()))
    holdout = shuffle_for_ties(holdout, fold=0)
    rankings = {
        BASELINE_NAME: rank_complaint_then_numbers(holdout),
        CORE_NAME: rank_model_contacts(development, holdout, CORE_FEATURES, len(holdout)),
    }
    return holdout, rankings


def evaluate_holdout(development, holdout):
    holdout, rankings = rank_holdout(development, holdout)
    capacity = len(holdout) * CONTACT_CAPACITY_PERCENT // 100
    rule_contacts = rankings[BASELINE_NAME].head(capacity)
    model_contacts = rankings[CORE_NAME].head(capacity)

    outcomes = holdout[["Churn", "Complains"]].assign(
        rule_contact=holdout.index.isin(rule_contacts.index),
        model_contact=holdout.index.isin(model_contacts.index),
    )
    churn = outcomes["Churn"].eq(1)
    outcomes["rule_hit"] = outcomes["rule_contact"] & churn
    outcomes["model_hit"] = outcomes["model_contact"] & churn
    return outcomes


def main():
    development, holdout = split_active_customers(pd.read_csv(DATA_PATH))
    outcomes = evaluate_holdout(development, holdout)
    churn = outcomes["Churn"].eq(1)
    churn_cases = int(churn.sum())
    print(f"Holdout: {len(outcomes)} records, {churn_cases} observed churn cases")

    rows = []
    for method, prefix in [(BASELINE_NAME, "rule"), (CORE_NAME, "model")]:
        contacts = int(outcomes[f"{prefix}_contact"].sum())
        hits = int(outcomes[f"{prefix}_hit"].sum())
        rows.append({
            "method": method,
            "contacts": contacts,
            "captured": hits,
            "missed": churn_cases - hits,
            "precision": hits / contacts,
            "recall": hits / churn_cases,
        })
    print(pd.DataFrame(rows).to_string(index=False, formatters={
        "precision": "{:.2%}".format, "recall": "{:.2%}".format,
    }))

    rule_hits = outcomes["rule_hit"]
    model_hits = outcomes["model_hit"]
    print("\nPaired churn outcomes")
    print(f"Both: {(rule_hits & model_hits).sum()}")
    print(f"Model only: {(model_hits & ~rule_hits).sum()}")
    print(f"Rule only: {(rule_hits & ~model_hits).sum()}")
    print(f"Neither: {(churn & ~rule_hits & ~model_hits).sum()}")

    by_complaint = outcomes.groupby("Complains").agg(
        records=("Churn", "size"),
        churn=("Churn", "sum"),
        rule_contacts=("rule_contact", "sum"),
        rule_captured=("rule_hit", "sum"),
        model_contacts=("model_contact", "sum"),
        model_captured=("model_hit", "sum"),
    )
    print("\nHoldout results by complaint status")
    print(by_complaint.to_string())


if __name__ == "__main__":
    main()
