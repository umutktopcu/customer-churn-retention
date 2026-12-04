"""Compare one shallow decision tree with logistic models on the same raw inputs."""

import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text

from evaluate_complaint_signal import COMPLAINT_FIELD, score_development_folds
from evaluate_no_complaint_features import FEATURE_SETS, catch_at_fixed_fold_lists
from evaluate_no_complaint_model import (
    SPECIALIST_NAME, compare_operating_points, ranking_by_fold, score_segment_variants,
)
from evaluate_no_complaint_usage import USAGE_VARIANTS, WITH_FAILURES, add_usage_hinges, summarize_rebound_cases
from explore_training_data import DATA_PATH, prepare_development, split_active_customers


LINEAR = "Call frequency linear"
PIECEWISE = "Call frequency piecewise"
TREE = "Shallow decision tree"
COMPARISON_METHODS = (LINEAR, PIECEWISE, TREE)
TREE_FEATURES = USAGE_VARIANTS[LINEAR]
MAX_DEPTH = 3
MIN_LEAF_FRACTION = 0.05


def score_tree_folds(segment, fold_membership, reference):
    scores = []
    trees = {}
    for fold, validation in reference.groupby("fold"):
        training = segment.loc[fold_membership.ne(fold)]
        tree = DecisionTreeClassifier(max_depth=MAX_DEPTH, min_samples_leaf=MIN_LEAF_FRACTION, random_state=42)
        tree.fit(training[TREE_FEATURES], training["Churn"])
        probability = tree.predict_proba(segment.loc[validation.index, TREE_FEATURES])[:, 1]
        scores.append(pd.Series(probability, index=validation.index, name=TREE))
        trees[fold] = tree
    return pd.concat(scores), trees


def describe_trees(trees, segment, membership):
    rows = []
    for fold, tree in trees.items():
        depth = tree.get_depth()
        split = tree.tree_.feature[0]
        threshold = tree.tree_.threshold[0]
        root_field = TREE_FEATURES[split] if depth else None
        validation = segment.loc[membership.eq(fold)]
        left = validation.loc[validation[root_field].le(threshold)] if depth else validation.iloc[:0]
        leaves = tree.tree_.children_left == -1
        used_fields = sorted({TREE_FEATURES[field] for field in tree.tree_.feature[~leaves]})
        rows.append({
            "fold": fold,
            "root_feature": root_field,
            "root_threshold": threshold if depth else None,
            "depth": depth,
            "leaves": tree.get_n_leaves(),
            "smallest_training_leaf": int(tree.tree_.n_node_samples[leaves].min()),
            "validation_left_records": len(left),
            "validation_left_churn": int(left["Churn"].sum()),
            "used_features": ", ".join(used_fields),
        })
    return pd.DataFrame(rows).set_index("fold")


def describe_tree_ties(scores, operating_points):
    """Estimate hits with uniformly chosen tie members at the fixed within-fold list sizes."""
    comparison = operating_points.loc[
        operating_points["reference_recall_target"].eq(0.80) & operating_points["method"].eq(PIECEWISE)
    ].iloc[0]
    selected = scores.loc[scores[PIECEWISE].ge(comparison["score_cutoff"])]
    lists = selected["fold"].value_counts()
    rows = []
    for fold, group in scores.groupby("fold"):
        capacity = int(lists.get(fold, 0))
        ranked = group.sort_values(TREE, ascending=False, kind="stable")
        flagged = ranked.head(capacity)
        if capacity:
            cutoff = flagged[TREE].iloc[-1]
            above_cutoff = ranked.loc[ranked[TREE].gt(cutoff), "Churn"]
            tied = ranked.loc[ranked[TREE].eq(cutoff), "Churn"]
            tied_slots = capacity - len(above_cutoff)
            expected = above_cutoff.sum() + tied_slots * tied.mean()
        else:
            tied = flagged["Churn"]
            tied_slots = 0
            expected = 0.0
        rows.append({
            "fold": fold,
            "records_selected": capacity,
            "tree_cases_caught": int(flagged["Churn"].sum()),
            "tied_at_cutoff": len(tied),
            "slots_for_tied_records": tied_slots,
            "expected_cases_with_random_ties": expected,
        })
    return pd.DataFrame(rows).set_index("fold")


def main():
    development, _ = split_active_customers(pd.read_csv(DATA_PATH))
    prepared, fold_by_record = prepare_development(development)
    segment = prepared.loc[prepared[COMPLAINT_FIELD].eq(0)]
    membership = fold_by_record.loc[segment.index]
    reference = score_development_folds(development)
    reference_segment = reference.loc[reference[COMPLAINT_FIELD].eq(0)]
    logistic_features = {
        LINEAR: USAGE_VARIANTS[LINEAR], PIECEWISE: USAGE_VARIANTS[PIECEWISE],
        WITH_FAILURES: USAGE_VARIANTS[WITH_FAILURES], SPECIALIST_NAME: FEATURE_SETS[SPECIALIST_NAME],
    }
    scores = score_segment_variants(segment, membership, reference_segment, logistic_features,
                                    transform_fold=add_usage_hinges)
    tree_scores, trees = score_tree_folds(segment, membership, reference_segment)
    scores = scores.join(tree_scores)
    print("Tree structure across folds")
    print(describe_trees(trees, segment, membership).to_string())
    print("\nFirst validation fold's training tree")
    print(export_text(trees[1], feature_names=TREE_FEATURES, decimals=1, show_weights=True))

    ranking = ranking_by_fold(scores, methods=COMPARISON_METHODS).drop(columns="churn_cases")
    print("\nAverage precision by fold")
    print(ranking.T.assign(mean_ap=ranking.mean()).to_string(float_format="{:.3f}".format))

    diagnostic_methods = (*COMPARISON_METHODS, SPECIALIST_NAME, WITH_FAILURES)
    operating_points = compare_operating_points(reference, scores, methods=diagnostic_methods)
    columns = ["method", "recall_target", "flagged", "churn_caught", "false_alarms"]
    print("\nThresholds reaching at least 21, 31, or 41 churn cases")
    print(operating_points.loc[operating_points["method"].isin(COMPARISON_METHODS), columns].to_string(index=False))

    fixed = catch_at_fixed_fold_lists(
        scores, operating_points, methods=COMPARISON_METHODS, reference_method=PIECEWISE
    ).pivot(index="method", columns="reference_churn_caught", values="churn_caught")
    print("\nChurn caught at the piecewise logistic model's list size in each fold")
    print(fixed.loc[list(COMPARISON_METHODS)].to_string())
    print("\nSensitivity to tied tree scores at the 31-case list sizes")
    print(describe_tree_ties(scores, operating_points).to_string(float_format="{:.2f}".format))

    print("\nDiagnostic on the previously identified duration and tenure group")
    print(summarize_rebound_cases(segment, scores, operating_points, methods=COMPARISON_METHODS).to_string())


if __name__ == "__main__":
    main()
