# The probability of a non-gather is informative even when the winning class is wrong

[Design](gather-risk-ranking.md) · [All budgets](../reports/gather_risk_ranks.csv) · [Length decision](../reports/gather_risk_gate.csv)

The hard [ease disagreement](ease-veto-results.md) selected eight requests. Rank all 2,477 requests using frozen outputs instead. At the primary 10% budget, each rule selects 247 requests. For each legal signed map, count selected non-gather addresses where predicted closure makes the reference unreachable but equality leaves it possible. Subtract selected true gathers showing the opposite behavior. Optimize this difference on one common map. These are location counts on existing closures. A partial redraw can have different effects.

| Ranking | Harmful false gathers | Useful gathers | Net | Nonmodal gathers selected | Unmatched by geometric grading |
|---|---:|---:|---:|---:|---:|
| Weak directed confidence | 19–25 | 19–22 | −3 to 6 | 62–67 | 144 |
| Interval non-gather probability | 26–28 | 12–14 | 12–16 | 44–45 | 154 |
| Free length disagreement | 6–9 | 24–27 | −21 to −15 | 65–68 | 142 |
| Joint ranks | 10–11 | 12–13 | −3 to −1 | 46–47 | 159 |

The signed columns cover the 301 compatible orders. The last column uses all 500 independent geometric assignments, which can pair other positions or fail entirely. Under the latter assignment Interval selected 32 plain seams, 18 ease seams and 43 true gathers with nonmodal reference amount. Label selection does not imply that those gathers were predicted accurately.

Neither length-based rule passed. No geometric cutoff will be tuned from this screen. The Interval-only result motivates [actual closure and projection](soft-veto.md) at the original budget, preserving adverse examples. Soft and Weak share 130 addresses. This comparison uses one development batch and cannot establish a deployment threshold.

Commit 099e47c6. Features a8ed158ec7afadb13f896ec9bd455037c5ddedaa0d402510672e56010fe1ef14. Grading 81fd71aa7b5ad94cb338e469a0def8f318ba7a9f48b7fa9f1aa531b0c10a339d.
