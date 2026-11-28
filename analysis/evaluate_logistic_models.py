"""Compare two logistic regression rankings with the strongest outreach rule."""

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from evaluate_baselines import CONTACT_BUDGET_PERCENT, rank_complaint_then_numbers, shuffle_for_ties
from explore_training_data import DATA_PATH, grouped_splits, split_active_customers


CORE_FEATURES = ["Complains", "Distinct Called Numbers", "Subscription Length", "Frequency of SMS"]
FEATURE_SETS = {
    "Logistic (4 features)": CORE_FEATURES,
    "Logistic (+ call duration)": [*CORE_FEATURES, "Seconds of Use"],
}
BASELINE_NAME = "Complaint then distinct numbers"


def build_model():
    """Fit feature scaling and L2-regularized logistic regression together."""
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, l1_ratio=0.0, max_iter=1000))


def score_contact_list(fold, method, validation, selected, baseline_hits):
    captured = selected.loc[selected["Churn"].eq(1)]
    return {
        "fold": fold,
        "method": method,
        "contacts": len(selected),
        "captured": len(captured),
        "captured_without_complaint": captured["Complains"].eq(0).sum(),
        "available_churn": validation["Churn"].sum(),
        "gained_vs_rule": len(captured.index.difference(baseline_hits)),
        "lost_vs_rule": len(baseline_hits.difference(captured.index)),
    }


def evaluate_models(development):
    development = development.rename(columns=lambda name: " ".join(name.split()))
    fold_results = []
    for fold, (train_positions, validation_positions) in enumerate(grouped_splits(development), start=1):
        train = development.iloc[train_positions]
        validation = shuffle_for_ties(development.iloc[validation_positions], fold)
        capacity = len(validation) * CONTACT_BUDGET_PERCENT // 100
        baseline_list = rank_complaint_then_numbers(validation).head(capacity)
        baseline_hits = baseline_list.index[baseline_list["Churn"].eq(1)]
        fold_results.append(score_contact_list(fold, BASELINE_NAME, validation, baseline_list, baseline_hits))

        for method, features in FEATURE_SETS.items():
            model = build_model().fit(train[features], train["Churn"])
            # Preserve the same seeded order when two records receive the same score.
            scores = pd.Series(model.predict_proba(validation[features])[:, 1], index=validation.index)
            ranked_indices = scores.sort_values(ascending=False, kind="stable").head(capacity).index
            selected = validation.loc[ranked_indices]
            fold_results.append(score_contact_list(fold, method, validation, selected, baseline_hits))

    return pd.DataFrame(fold_results)


def main():
    development, _ = split_active_customers(pd.read_csv(DATA_PATH))
    results = evaluate_models(development)

    method_order = [BASELINE_NAME, *FEATURE_SETS]
    captured_by_fold = results.pivot(index="fold", columns="method", values="captured")
    print("Churn captured by validation fold")
    print(captured_by_fold[method_order].to_string())

    counts = [
        "contacts", "captured", "captured_without_complaint", "available_churn", "gained_vs_rule", "lost_vs_rule",
    ]
    summary = results.groupby("method", sort=False)[counts].sum()
    summary["precision"] = summary["captured"] / summary["contacts"]
    summary["recall"] = summary["captured"] / summary["available_churn"]
    summary["missed"] = summary["available_churn"] - summary["captured"]
    print("\nDevelopment totals")
    print(summary.to_string(formatters={"precision": "{:.2%}".format, "recall": "{:.2%}".format}))


if __name__ == "__main__":
    main()
