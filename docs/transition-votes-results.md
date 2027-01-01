# S456. Agreement across image comparisons rejects most useful edits

[Protocol](transition-votes.md) · [Prediction](../experiments/structure/transition_votes.py) · [Scoring](../experiments/structure/grade_transition_votes.py) · [Outcomes](../reports/transition_vote_scores.csv) · [Paired differences](../reports/transition_vote_pairs.csv) · [Decision](../reports/transition_vote_gate.csv)

## What provides an image comparison?

The [S455 dictionaries](count-transitions-results.md) were built from training designs with the same panel inventory but different stitch counts. For each distinct inventory and count vector, we averaged the normalized image descriptors and normalized the resulting mean. This gave 2,357 prototypes for 10,000 training images. Each ordered pair of prototypes on the same inventory supplies one example of the Whole action. It also supplies one example of each Connected component, possibly changing other counts at the same time. Comparisons can share endpoints.

For each compiled action from the sealed top three, take the comparisons nearest to the query by the better cosine similarity of their two endpoints. The vote is the difference in similarity between the proposed and original sides. Three requires three positive votes. One uses the nearest comparison alone. Shift replaces only the image used for voting by the one 250 ranks away. Among qualifying proposals choose the largest mean vote. Keep Height if none qualify.

## Paired decisions

| Dictionary and policy | Changes /500 | Graph gains / losses | Graph /500 | Signed /500 | Named /500 | Graph /111 | Graph /42 | Graph /26 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Height | 0 | — | 331 | 323 | 77 | 38 | 8 | 0 |
| Whole, Three | 65 | 6 / 30 | 307 | 301 | 76 | 34 | 6 | 0 |
| Whole, One | 250 | 10 / 135 | 206 | 200 | 58 | 18 | 4 | 1 |
| Whole, Shift | 120 | 6 / 76 | 261 | 253 | 61 | 28 | 5 | 0 |
| Connected, Three | 116 | 7 / 53 | 285 | 278 | 71 | 27 | 6 | 0 |
| Connected, One | 233 | 8 / 122 | 217 | 210 | 60 | 22 | 5 | 0 |
| Connected, Shift | 213 | 7 / 133 | 205 | 195 | 48 | 24 | 6 | 0 |

On the 500 images, Whole with three votes trailed Height by 4.8 percentage points in graph matches (95% paired interval −7.40 to −2.43, resampling 325 contour groups). It exceeded Shift by 9.2 points (+5.20 to +13.33). Each gained six graphs relative to Height, while Shift lost 76 and the true image lost 30. The image comparisons mainly reduced damage in aggregate. The identities of the gained cases may differ. The policies also made different numbers of changes.

## Where did the additional correct graphs disappear?

Count a design once if any proposed change recovered a graph that Height missed. For support, one such change must have at least three training comparisons. For endorsement, all three nearest comparisons must favor the same successful change.

| Group | Dictionary | Available gains | Supported | Endorsed | Selected |
|---|---|---:|---:|---:|---:|
| All 500 | Whole | 44 | 44 | 6 | 6 |
| All 500 | Connected | 26 | 26 | 7 | 7 |
| Unfamiliar graphs, 42 | Whole | 6 | 6 | 0 | 0 |
| Unfamiliar graphs, 42 | Connected | 4 | 4 | 0 | 0 |

All additional hits had enough training comparisons. The agreement requirement removed 38 of 44 Whole opportunities and every opportunity on unfamiliar graphs. The final tie breaking and ranking among endorsed actions lost none. Relaxing the requirement to one vote recovered one of the six unfamiliar Whole opportunities at the cost of five new errors on that subset.

Keep Height. A useful next comparison would train a choice between retaining and changing a plan on out-of-fold model mistakes, including the cost of changing an initially correct graph. It would need held-out training predictions and equal proposal budgets. These exploratory development results do not establish a gain on the formal paired generation test or downstream sewing.

## Reproduction

Use the [S450 environment and run_stage](repeated-presence-results.md#reproduction), with the archived S455 proposals and independent grades. The first six inputs are features, data, serial, plain, paired and root in that order.

```bash
DRAW=afef9860059e0bd7f969da29b43680ad791f1c5fc900aac246cd4fa618c8e0c4
run_stage experiments.structure.transition_votes "${inputs[@]:0:6}"
run_stage experiments.structure.grade_transition_votes "$ROOT" "$DRAW"
python -B -m pytest -q -p no:cacheprovider tests/test_transition_votes.py tests/test_transition_vote_tables.py
```

Protocol 6a2e9399, sealed votes fda6df75, grade c4608521, tables e14baa4e. The pilot and full predictions and grades replayed. Evaluation receipt `4eaffb9266fb5408aaacb8b7cbf9b523e604763179b82ca82b23d879348be59b`.
