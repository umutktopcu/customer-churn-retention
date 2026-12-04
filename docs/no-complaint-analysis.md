# Churn Patterns Among Customers Without a Complaint

The prepared development data contains 1,665 active records without a complaint, including 50 observed churn cases. Earlier [feature experiments](no-complaint-features.md) found that failed call count improved ranking and that age group helped at some list sizes. This analysis checks the observations behind those results. It uses existing model variants for the paired error comparison and the prepared cohort for descriptive analyses.

## Do failed calls stand out at the same call volume?

For each observed churn case, compare its failed call count with the counts of all staying records with exactly the same reported call count. Count ties as half and average the comparison percentages over churn cases, giving each churn case equal weight. A value near 50% means that lower and higher counts are approximately balanced among the matched staying records.

| Match criteria | Churn cases matched | Median staying records per case | Mean comparison percentage |
| --- | ---: | ---: | ---: |
| Same number of calls | 50 | 10 | 60.8% |
| Same number of calls and same tariff plan | 50 | 10 | 60.7% |
| Same number of calls, tariff plan, and tenure third | 46 | 3 | 72.1% |

Exact call counts avoid picking a distance tolerance. Adding tariff plan checks whether the result depends on the mix of prepaid and contractual records. Adding tenure uses thirds from the observed subscription-length distribution, with cutoffs derived from tenure values alone. That restriction covers four fewer churn cases and uses fewer comparison records per case, so its result describes the narrower matched set.

The next table groups the **exact call-count matches** by call-volume thirds for interpretation. Cutoffs come from the distribution of reported calls across the prepared segment.

| Reported calls | Churn cases | Mean comparison percentage |
| --- | ---: | ---: |
| 0–51 | 30 | 64.6% |
| 52–94 | 14 | 48.0% |
| 95–255 | 6 | 72.3% |

Failed calls tended to be higher among churn cases after matching on call volume. The comparison was close to balanced at medium volume. The highest band contained only six churn cases. The results support examining whether the relationship changes with call volume. These counts describe associations in this cohort.

## Age group differences depend on subscription length

All 50 observed churn cases in this segment were on prepaid plans, so this comparison stays within the 1,500 prepaid records. Age groups 2 and 3 contain 46 of those cases and are the two largest age groups. The table compares them within thirds of subscription length in the prepaid records. The reproduction script prints the other age groups as well.

| Subscription length | Age group 2 | Age group 3 |
| --- | ---: | ---: |
| 3–32 months | 11 of 160 (6.9%) | 16 of 207 (7.7%) |
| 33–38 months | 14 of 194 (7.2%) | 3 of 279 (1.1%) |
| 39–46 months | 2 of 74 (2.7%) | 0 of 227 (0.0%) |

The two groups had similar observed rates in the shortest tenure band. The largest separation appeared at 33–38 months. The longest band contained only two churn cases across these groups. An age input can behave differently across parts of the ranking because age is associated with different churn rates at different subscription lengths. This is a hypothesis for a follow-up comparison.

## Call duration has a dip and rebound within tenure bands

Earlier [development analysis](development-segments.md#usage-and-subscription-length-without-a-complaint) observed a dip and rebound in churn across call-duration quartiles. To check whether the pattern comes from mixing customers with different subscription lengths, use the same prepaid tenure bands as above and divide call duration into quartiles within the prepaid cohort. The quartile boundaries come from recorded duration values.

| Subscription length | 0–2,493 s | 2,494–4,083 s | 4,084–7,141 s | 7,142–16,500 s |
| --- | ---: | ---: | ---: | ---: |
| 3–32 months | 24/204 (11.8%) | 0/113 (0.0%) | 4/77 (5.2%) | 0/106 (0.0%) |
| 33–38 months | 5/121 (4.1%) | 1/163 (0.6%) | 13/166 (7.8%) | 0/159 (0.0%) |
| 39–46 months | 0/50 (0.0%) | 1/100 (1.0%) | 2/131 (1.5%) | 0/110 (0.0%) |

The contrast is especially pronounced at 33–38 months of tenure. Observed churn increases from 1 of 163 in the second duration quartile to 13 of 166 in the third. This suggests testing a curved relationship between duration and risk or a duration effect that changes with tenure. The three cases in the longest-tenure band support only a limited comparison. Duration is a total across the observation window and describes a usage level.

### Check the rebound by fold and by exact tenure

The first check applies the prepared cohort's existing boundaries to each of the five validation folds. The second recalculates tenure thirds and duration quartiles using only the feature values in the other four folds and applies those boundaries to the held-out fold. Counts are reported as churn cases out of records in each band.

| Validation fold | Fixed second quartile | Fixed third quartile | Second from other folds | Third from other folds |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0/35 | 4/31 | 0/34 | 4/29 |
| 2 | 0/33 | 2/31 | 0/29 | 2/26 |
| 3 | 0/36 | 3/30 | 0/37 | 3/29 |
| 4 | 1/30 | 2/39 | 1/30 | 2/39 |
| 5 | 0/29 | 2/35 | 0/27 | 2/34 |
| **Total** | **1/163** | **13/166** | **1/157** | **13/157** |

The third quartile has a higher observed rate in all five folds under both boundary choices. With the fixed boundaries, the direction also holds at each exact tenure from 33 to 38 months. The pattern was discovered in this same development cohort, and the checks reuse its outcomes. Independent validation needs additional data.

### Check how much duration overlaps with call count

The two duration quartiles have median call counts of 59 and 84. Among exact call counts seen in both quartiles, the comparison covers 80 records with zero churn cases in the second quartile and 96 records with three churn cases in the third. Matching on exact call count and exact tenure leaves 32 and 39 records with zero observed churn cases in both. The full difference describes a usage pattern. These matched subsets contain too few churn cases to isolate an effect of duration at the same call volume and tenure.

## The same churn count can hide a change in who is flagged

At the previously reported comparison where both models caught 31 cases, the starting model flagged 289 records and the model with failed calls flagged 270. Match the selected records by their source row index to see which observations changed lists.

| Selection | Churn cases | False alarms |
| --- | ---: | ---: |
| Both models | 30 | 201 |
| Starting model only | 1 | 57 |
| Failed-call model only | 1 | 38 |

The starting model's unique churn case recorded four calls and zero failed calls. The failed-call model's unique churn case recorded 94 calls and 14 failures. The reduction of 19 false alarms combines 57 leaving the list and 38 entering it. These profiles illustrate how the list changed. The script prints the paired comparisons at the 21-, 31-, and 41-case points for context.

### The third duration quartile contains many of the remaining misses

At the same 31-case comparison, the 166 records in the third duration quartile with 33–38 months of tenure include 13 observed churn cases. The starting model caught one, and the failed-call model caught two. The two models share one caught case and **11 missed cases**. This segment accounts for **11 of the 18** churn cases that both models missed across the prepared no-complaint cohort. Flagging all 166 records in this segment would catch all 13 observed cases and flag 153 records that stayed.

The follow-up compares call duration and call count on the same baseline and measures how the shape of each feature changes the ranking. [Call usage comparison](feature-selection.md#call-volume-and-call-duration)

## Reproduce

Use the [data and environment setup](../README.md#reproduce), then run:

```bash
.venv/bin/python analysis/profile_no_complaint_patterns.py
```
