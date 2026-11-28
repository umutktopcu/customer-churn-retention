# Customer Churn and Retention

This project studies how a telecom retention team could prioritize outreach when it can contact only 10% of eligible customers. In a held-out evaluation, four-feature logistic regression captured 17 of 25 observed churn cases, compared with 15 for the complaint-and-usage rule. Each list contained 47 records. [Holdout evaluation](docs/holdout-evaluation.md)

The first stage profiles the UCI Iranian Churn dataset and investigates whether its recorded activity status can serve as a proxy for campaign eligibility. The [data audit](docs/data-audit.md) explains the data source, initial findings, and how to reproduce the analysis.

The [development and test split](docs/exploratory-analysis.md) documents the active cohort, the grouped holdout, and the first exploratory comparisons.

The [outreach baselines](docs/retention-baselines.md) compare random selection and two complaint-first rules under the same contact budget.

The [logistic regression comparison](docs/logistic-regression.md) tests whether a model improves on the strongest outreach rule and whether call duration or a mid-volume usage flag adds value.
