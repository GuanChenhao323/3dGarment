# S305–306. Coordinated changes expand search more than recovery

[Protocol](edit-margin.md) · [Coverage](../reports/edit_margin_scores.csv) · [Paired intervals](../reports/edit_margin_pairs.csv) · [New hits](../reports/edit_margin_extra.csv) · [Search](../reports/edit_margin_work.csv) · [Audit](../reports/edit_margin_audit.csv) · [Decision](../reports/edit_margin_gate.csv)

The two searches shared one initial image prediction. Sum ranked alternative graphs by excess cost. Margin divided this cost by the number of changed panel-presence and link-multiplicity decisions. Both returned four valid proposals per input, with 1,500 and 6,531 optimization calls respectively. Of 1,500 noninitial proposals per arm, 722 and 1,279 changed the stitch count. The output budgets match. Computation does not.

| Source | Graph /500 | Signed /500 | Graph /111 | Graph /42 | Signed /42 | Exact /42 |
|---|---:|---:|---:|---:|---:|---:|
| Initial Height |331|323|38|8|6|4|
| Any Sum |387|373|51|11|8|6|
| Any Margin |394|379|53|12|10|5|
| Selected Sum |336|327|38|6|5|3|
| Selected Margin |338|329|38|7|6|3|

Each Any column allows a reference to choose separately. The actual selectors shared the six other image predictors. Exact also requires free-edge structure. No variant recovered a full named instruction set on the 42.

On the 42 unfamiliar graphs, Margin gained three and lost two graph hits against Sum, +2.38 percentage points (paired 95% contour-cluster interval −7.14 to +11.90). Every discordance involved changing stitch count. In all five cases the other list lacked that total. The lists recovered ten and eight signed orders respectively. Each list reached one signed order beyond all seven [S304](degree-selection-results.md) predictors. Neither selector recovered that additional order.

The single-output comparison gained one and lost zero graphs against Sum (+2.38 points, interval 0 to +7.14). Against the shared first plan Margin gained one and lost two. The Margin failures partition into 29 missing totals, one correct total without the graph, and five missed choices. Sum had 31, zero and five. Even allowing reference selection, neither list covers as many graphs as seven independently trained predictors (14/42). The latter comparison uses different resources.

## Decision

Margin missed the two-graph net threshold. Both selectors missed ten correct graphs. Do not promote either to drawing. Diagnose the [direction of missing totals](stitch-range.md) in the combined proposal pool before investing in another search.

## Reproduction

Use the [sequential replay](edit-margin-replay.md) and [independent address checks](edit-margin-audit.md). Generation, grading and audit full receipts begin with `3f146c60a29e`, `05e7009d365f` and `5706ebddaa8f`. Run `python -B -m pytest -p no:cacheprovider -q tests/test_edit_margin*.py` for optimizer examples, graph reconstructions and table cross-checks.
