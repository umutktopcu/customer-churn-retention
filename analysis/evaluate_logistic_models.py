"""Compare logistic regression rankings with the strongest outreach rule."""

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from evaluate_baselines import CONTACT_CAPACITY_PERCENT, rank_complaint_then_numbers, shuffle_for_ties
from explore_training_data import DATA_PATH, grouped_splits, split_active_customers


CORE_FEATURES = ["Complains", "Distinct Called Numbers", "Subscription Length", "Frequency of SMS"]
CORE_NAME = "Logistic (4 features)"
MID_VOLUME_FEATURE = "Mid-volume communication"
MID_VOLUME_NAME = "Logistic (+ mid-volume flag)"
FEATURE_SETS = {
    CORE_NAME: CORE_FEATURES,
    "Logistic (+ call duration)": [*CORE_FEATURES, "Seconds of Use"],
    MID_VOLUME_NAME: [*CORE_FEATURES, MID_VOLUME_FEATURE],
}
BASELINE_NAME = "Complaint then distinct numbers"


def build_model():
    """Fit feature scaling and L2-regularized logistic regression together."""
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, l1_ratio=0.0, max_iter=1000))


def score_churn_risk(train, validation, features, *, training_weights=None):
    """Fit the pipeline on training rows and score all validation rows."""
    model = build_model()
    fit_params = {}
    if training_weights is not None:
        fit_params = {
            "standardscaler__sample_weight": training_weights,
            "logisticregression__sample_weight": training_weights,
        }
    model.fit(train[features], train["Churn"], **fit_params)
    return pd.Series(model.predict_proba(validation[features])[:, 1], index=validation.index)


def rank_model_contacts(train, validation, features, capacity, *, training_weights=None):
    scores = score_churn_risk(train, validation, features, training_weights=training_weights)
    # Preserve the seeded validation order when two records receive the same score.
    ranked_indices = scores.sort_values(ascending=False, kind="stable").head(capacity).index
    return validation.loc[ranked_indices]


def score_contact_lists(fold, validation, selections):
    hits_by_method = {
        method: selected.loc[selected["Churn"].eq(1)] for method, selected in selections.items()
    }
    baseline_hits = hits_by_method[BASELINE_NAME].index
    core_hits = hits_by_method[CORE_NAME].index
    earlier_segment = validation["Distinct Called Numbers"].le(15) & validation["Subscription Length"].le(28)
    target_segment = validation.loc[
        validation["Complains"].eq(0) & ~earlier_segment & validation[MID_VOLUME_FEATURE].eq(1)
    ]

    for method, captured in hits_by_method.items():
        yield {
            "fold": fold,
            "method": method,
            "contacts": len(selections[method]),
            "captured": len(captured),
            "captured_without_complaint": captured["Complains"].eq(0).sum(),
            "available_churn": validation["Churn"].sum(),
            "captured_in_target_segment": len(captured.index.intersection(target_segment.index)),
            "available_in_target_segment": target_segment["Churn"].sum(),
            "gained_vs_rule": len(captured.index.difference(baseline_hits)),
            "lost_vs_rule": len(baseline_hits.difference(captured.index)),
            "gained_vs_core": len(captured.index.difference(core_hits)),
            "lost_vs_core": len(core_hits.difference(captured.index)),
        }


def evaluate_models(development):
    development = development.rename(columns=lambda name: " ".join(name.split()))
    total_communications = development["Frequency of use"] + development["Frequency of SMS"]
    # Use the fixed band from error analysis and retain the original grouping fields.
    mid_volume = total_communications.between(83, 151).astype(int)
    model_records = development.assign(**{MID_VOLUME_FEATURE: mid_volume})
    fold_results = []
    for fold, (train_positions, validation_positions) in enumerate(grouped_splits(development), start=1):
        train = model_records.iloc[train_positions]
        validation = shuffle_for_ties(model_records.iloc[validation_positions], fold)
        capacity = len(validation) * CONTACT_CAPACITY_PERCENT // 100
        selections = {BASELINE_NAME: rank_complaint_then_numbers(validation).head(capacity)}

        for method, features in FEATURE_SETS.items():
            selections[method] = rank_model_contacts(train, validation, features, capacity)

        fold_results.extend(score_contact_lists(fold, validation, selections))

    return pd.DataFrame(fold_results)


def main():
    development, _ = split_active_customers(pd.read_csv(DATA_PATH))
    results = evaluate_models(development)

    method_order = [BASELINE_NAME, *FEATURE_SETS]
    captured_by_fold = results.pivot(index="fold", columns="method", values="captured")
    print("Churn captured by validation fold")
    print(captured_by_fold[method_order].to_string())

    overall = [
        "contacts", "captured", "captured_without_complaint", "available_churn",
        "gained_vs_rule", "lost_vs_rule",
    ]
    diagnostics = ["captured_in_target_segment", "available_in_target_segment", "gained_vs_core", "lost_vs_core"]
    summary = results.groupby("method", sort=False)[overall + diagnostics].sum()
    summary["precision"] = summary["captured"] / summary["contacts"]
    summary["recall"] = summary["captured"] / summary["available_churn"]
    summary["missed"] = summary["available_churn"] - summary["captured"]
    print("\nDevelopment totals")
    metrics = overall + ["precision", "recall", "missed"]
    print(summary[metrics].to_string(formatters={"precision": "{:.2%}".format, "recall": "{:.2%}".format}))

    print("\nMid-volume error analysis and change against the four-feature model")
    print(summary[diagnostics].to_string())


if __name__ == "__main__":
    main()
