# Retention Capacity and Campaign Design

The [primary holdout comparison](holdout-evaluation.md) assumed the team could target 10% of the cohort. Outreach capacity is the maximum number of records each method can select. The scenarios below use the same 474 records, frozen rankings, and 25 observed churn cases. The cap is rounded down to a whole number of records. A live campaign would set this limit using available resources and the outreach channel.

## Cases captured at four outreach capacities

| Share of eligible records | Records selected per method | Rule captures | Model captures | Model minus rule |
| --- | ---: | ---: | ---: | ---: |
| 5% | 23 | 12 | 17 | +5 |
| 10% | 47 | 15 | 17 | +2 |
| 15% | 71 | 19 | 17 | −2 |
| 20% | 94 | 19 | 18 | −1 |

![Observed churn cases captured by logistic regression and the complaint-and-usage rule at four outreach capacities.](figures/retention-capacity.png)

The model found 17 cases in its first 23 selections. Its next 48 selections contained zero observed churn cases in this cohort. The rule reached 19 cases by 71 selections and led at the two larger capacities. This comparison shows where each list concentrates cases. A future cohort can help validate which capacity is useful in practice.

## Illustrative costs and break-even

Let `c` be the average cost per targeted record, including labor, delivery, and expected offer costs. Let `V` be the contribution margin from one prevented departure over the evaluation horizon, before subtracting the campaign cost. Let `u` be the fraction of targeted customers who would otherwise leave and who stay because of the outreach. The scenario applies one cost, one contribution value, and one nonnegative effect assumption across both policies and all capacities.

```text
Expected departures prevented = observed churn cases captured × u
Projected net value = observed churn cases captured × u × V − records selected × c
Break-even u = records selected × c / (observed churn cases captured × V)
```

For illustration, set `c = 1` and `V = 20` in hypothetical monetary units. At 47 selected records, preventing about **13.82%** of the model's targeted would-be departures would cover its costs. The rule would need **15.67%**. The figures below vary that assumption and use the same 47 selections for both methods.

| Assumed fraction prevented | Rule net value | Model net value |
| --- | ---: | ---: |
| 5% | −32 | −30 |
| 15% | −2 | +4 |
| 25% | +28 | +38 |

These are scenario estimates in hypothetical units. Observed campaign costs, contribution margins, and outcomes are needed to inform a spending decision. A customer with a high churn score can respond differently to an offer than another customer with the same risk. [Ascarza's field experiments](https://doi.org/10.1509/jmr.16.0163)

## Measure the effect of an offer

1. **Define the population and outcome.** Use a future cohort of active customers eligible for outreach. Select the priority list using a frozen policy and capacity. Define the primary outcome as churn within 90 days of assignment.
2. **Randomize the offer.** Allocate customers on the priority list 1:1 to the offer plus standard service or standard service alone. Stratify by recorded complaint status and a small number of risk bands to balance the arms. Both arms retain access to ordinary complaint-handling channels.
3. **Measure by assigned group.** Record assignment, contact attempts, offer costs, acceptance, churn, and contribution margin. Include customers who could not be reached in their assigned group. Estimate the absolute churn reduction as the control churn rate minus the offer-group churn rate. Report each arm's counts, the difference with a confidence interval, and incremental contribution after campaign costs.
4. **Size the pilot before launch.** Use the expected control churn rate and the smallest reduction worth paying for to determine the required sample size. The pilot measures the offer's effect under the chosen targeting policy. Comparing targeting policies themselves would require random assignment to policy groups at equal capacity.

## Reproduce the scenarios

Complete the [data and environment setup](exploratory-analysis.md#reproduce-the-analysis), then run this command from the repository root. The script prints the scenario at each capacity and generates the figure.

```bash
.venv/bin/python analysis/compare_retention_scenarios.py \
  --contact-cost 1 --retained-value 20 --prevented-fraction 0.15
```
