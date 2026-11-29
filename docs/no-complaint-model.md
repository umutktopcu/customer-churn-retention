# Churn Modeling for Customers Without a Complaint

Training a separate model for customers without a recorded complaint produced a similar overall ranking to the general model. It found **44 of 50** churn cases in the broadest matched list, compared with **41 of 50** for the general model. At the smaller comparison where both models found 31 cases, the specialist reduced the list by one record.

## Experimental design

The prepared development set has **1,665 active records without a complaint**, including **50 churn cases** and **1,615 records without churn**. The specialist learns from both outcomes. It uses three fields already used by the general model: distinct called numbers, subscription length, and SMS frequency.

| Model | Training records | Inputs |
| --- | --- | --- |
| General model | All active development records | The three usage and subscription fields plus complaint status |
| General model without the complaint field | All active development records | The three usage and subscription fields |
| Specialist model | Active development records without a complaint | The three usage and subscription fields |

All three use the same logistic regression pipeline and [prepared folds](data-quality.md#prepared-data-for-subsequent-experiments). In each fold the specialist fits on 1,328–1,339 other records, including 37–43 churn cases. Each model scores the same validation records without a complaint. Scaling is fitted on the training rows for that fold. The comparison between the last two models changes the training cohort while keeping the input fields fixed.

## Quality of the full ranking

Average precision summarizes how well the model concentrates churn cases near the top of each validation ranking. Higher values indicate a better ranking.

| Fold | Churn cases | General model | General without complaint field | Specialist |
| --- | ---: | ---: | ---: | ---: |
| 1 | 13 | 0.387 | 0.382 | 0.385 |
| 2 | 9 | 0.670 | 0.669 | 0.670 |
| 3 | 11 | 0.580 | 0.567 | 0.571 |
| 4 | 7 | 0.074 | 0.078 | 0.080 |
| 5 | 10 | 0.454 | 0.459 | 0.451 |
| **Mean** | | **0.433** | **0.431** | **0.431** |

The differences between models are small alongside the variation between folds. All three struggled to rank churn cases in fold 4, which contains seven churn cases. That fold is a useful starting point for error analysis.

## Matched comparisons

The list sizes come from the [general model's threshold comparison](complaint-signal.md#trade-offs-at-different-score-thresholds). At each reference point we count how many churn cases it finds among customers without a complaint. We then find the smallest score-threshold list for each model that captures at least that many cases in this group.

| Churn cases matched out of 50 | General model flags | General without complaint field | Specialist flags |
| --- | ---: | ---: | ---: |
| 21 | 54 | 53 | 58 |
| 31 | 290 | 312 | 289 |
| 41 | 591 | 572 | 572 |

For the **31-case comparison**, the specialist had 258 false alarms and the general model had 259. Keeping the general model's decisions for customers with complaints gives a combined list of **349 instead of 350**, with 78 observed churn cases in both lists.

For the **41-case comparison**, the specialist needed 19 fewer records. At the same 591-record list size, it captured **44 cases**, the general model without the complaint field captured **42**, and the original general model captured **41**. The specialist's three additional cases came from folds 2 and 3. It also captured every case on the original list. These are exploratory comparisons on pooled development scores. The threshold and list sizes still need independent validation before use.

## Decision and next experiment

Keep the general model as the reference. The specialist's clearest gain appeared in the broadest list, while ranking quality across all validation records stayed similar. The group contains 50 churn cases, so one case changes subgroup recall by two percentage points.

For the next comparison, examine the missed churn cases and false alarms within this group. Use the same folds to remove the current inputs one at a time, then test call frequency and call duration as separate additions. Compare both full-ranking average precision and how many records each model flags to capture the same number of churn cases. Changing one input at a time helps attribute changes in the rankings.

## Reproduce

Use the [data and environment setup](../README.md#reproduce), then run the script from the repository root.

```bash
.venv/bin/python analysis/evaluate_no_complaint_model.py
```
