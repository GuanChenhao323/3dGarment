# Switching between alternative plans recovers half of the opportunities that exclude the first plan

[Comparison](plan-exchange.md) · [Blind selection](../scripts/propose_plan_exchange.py) · [Grading](../scripts/grade_plan_exchange.py) · [Counts](../reports/exchangeplan_counts.csv) · [Paired changes](../reports/exchangeplan_effects.csv) · [Misses](../reports/exchangeplan_gaps.csv) · [Decision](../reports/exchangeplan_gate.csv)

We kept the first proposal and selected the other three without reference access. Anchor allowed either direction of exchange between the first proposal and one of the three alternatives. Any allowed exchange between any two proposals. One exchange switches a complete component of decisions coupled by the address equations. The unchanged four New proposals remained eligible. Both methods used the original sum of local logit regrets and retained only four distinct profiles.

## Selection and evaluation

We generated the original [New lists](option-ratio-results.md) once. We used their frozen image scores for both methods. On all 500, Anchor considered 4,850 distinct assignments within images including the unchanged originals. Any considered 8,405. Of the 2,000 proposals returned by each method, 778 and 928 respectively were new combinations. The membership of the four changed on 402 and 446 images. These internal search budgets differ. Replaying blind selection reproduced every proposal, source pair and candidate rank. The independent grader checked output identities, profile selection, original scores and pooled feasibility. The score for a list is one if at least one proposal passes the stated metric. The evaluator can see the reference, the selector cannot.

| Method | Both counts / 500 | Incidence / 500 | Order / 500 | Exact contour / 500 | Order / 111 | Order / 42 |
|---|---:|---:|---:|---:|---:|---:|
| Sum | 393 | 375 | 350 | 209 | 39 | 8 |
| Base | 419 | 400 | 370 | 222 | 42 | 10 |
| New | 402 | 381 | 356 | 211 | 42 | 9 |
| Anchor | 402 | 381 | 356 | 212 | 43 | 8 |
| Any | 413 | 394 | 367 | 220 | 43 | 10 |

Anchor and Any both start from New. Against Anchor on 500 designs, Any gained 17 orders and lost six (+2.2 percentage points, 95% contour-group bootstrap interval +0.39 to +4.21). Against unchanged New, Any gained 18 and lost seven (+2.2 points, +0.22 to +4.27). Against Base, Any gained nine but lost 12 (−0.6 points, −2.48 to +1.19). All are exploratory comparisons using the same development images that motivated this test. There were 325 reference contour groups among the 500 images. A gain versus the restricted exchange control does not establish superiority over prior search methods.

## Where did the gains come from?

Among 48 designs for which a correct order could be assembled but no complete New proposal had it, Any recovered 18 and Anchor recovered two. In 34 of these 48, two parents could suffice but no successful pair included the first proposal. Anchor cannot recover such a case by construction. Any recovered **17 of 34**, including two of the three such cases on new graphs. All 17 gains over Anchor are accounted for by this subset. The remaining 17 are still misses under Any. This distinction matters because the changes cannot improve the first proposal, which is held fixed.

The new-graph result of 10/42 tied Base with one gain and one loss. It exceeded Sum by only two orders. Neither met the [requirements](plan-exchange.md) for testing command prediction. Exact contour coverage on these 42 was four for Any and five for Base. We stop total-cost exchange ranking. These tests leave the original image-to-pattern and physical claims unresolved.

## Reproduction

Use the private paths and original sealed lists from the [ratio study](option-ratio-results.md). The order of source files must remain fixed. A second full selection checks every record against the saved list. On the server, only aggregate tables belong in Git.

```bash
"${cpu[@]}" -m pytest -q -p no:cacheprovider tests/test_ratio_assembly.py tests/test_plan_exchange.py
"${cpu[@]}" scripts/propose_plan_exchange.py "${d[@]}" "$star" --first
"${cpu[@]}" scripts/propose_plan_exchange.py "${d[@]}" "$star"
"${cpu[@]}" scripts/grade_plan_exchange.py "$star" "$paired" "$refs" --first
"${cpu[@]}" scripts/grade_plan_exchange.py "$star" "$paired" "$refs"
"${cpu[@]}" scripts/grade_plan_exchange.py "$star" "$paired" "$refs" --published
```
