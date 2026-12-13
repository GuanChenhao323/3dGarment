# Can five choices resolve conflicting gather amounts?

Consider a generated donor of length D and a receiver of length R. An instruction with ratio r passes when |D/r − R| ≤ 3 mm. If the independently declared ratio is t, a necessary condition for satisfying both instructions is

```text
D |1/r − 1/t| ≤ 6 mm.
```

For example, at a donor length of 360 mm, ratios 1.5 and 1.6 request receiver lengths of 240 and 225 mm respectively. Each request could be easy to satisfy on its own. Their 3 mm tolerance intervals are disjoint. A solver allowed to change D must still respect the geometry and the movement budget.

## Locating the disagreement

We use the 500 development inputs and [Receiver drawings](preclosure-allocation.md) with the original Free correspondence. Among 62 complete designs containing a gather with a reference ratio different from 1.1, 27 admit all transferred requests and all 62 admit their own predicted requests. Only three admit both at once. These tests use the linear deformation model, a per-vertex L1 movement limit of 10 mm from the Receiver drawing, and a feasibility check before independent cut and rematching tests.

For each of the 24 conflicts we relax the shared drawing to two length variables per seam. Each length can vary within its [individual interval](../scripts/minimum_seam_radius.py) for the fixed direction and curve model. We [intersect the tolerance bands](../scripts/local_request_conflict.py) for both requests with this box. A local failure certifies incompatibility within this model. A successful local test can still miss a closure conflict.

| Conflict type | Designs | Locally incompatible pairs | Designs feasible after removing only those predicted requests |
|---|---:|---:|---:|
| Correct donor, different ratios | 21 | 53 | 21 |
| Missed gather | 3 | 9 | 2 |

All 24 designs had at least one local failure. Eighteen had several. Among the 21 with amount conflicts, 11 involved one distinct reference ratio after rounding to six decimals and ten involved multiple ratios. No local witness involved a swapped donor or a spurious gather. One design remained infeasible after withdrawing all locally incompatible predictions. Every withdrawal retained all reference instructions. This [diagnostic](../reports/joint_conflicts.csv) requires the reference and cannot serve as a prediction rule.

## Blind candidate construction

We keep the original single-image prediction including all generated panels, stitch addresses, closure, gather roles and median ratios as choice one. The [proposal script](../scripts/project_ratio_sets.py) loads only prediction archives and trained heads. On each valid drawing with gathers it replays the [Separate](signed-feed.md) output and checks it against the archived distributions' decoded roles, probabilities and median indices. For an ordinary seam, the equality instruction stays fixed. Both methods can supply up to four further complete programs.

* Independent assigns one variable to each predicted gather.
* Linked uses the frozen [Peers](gather-peers.md) head to estimate pairwise agreement. It merges the pair of groups with highest minimum cross-group score when that score is at least 0.5 and the groups have a common locally admissible grid point. A common value is an inference hypothesis. The data do not identify shared drafting variables. The linked method uses an additional trained head, so this comparison measures the utility of that head and the grouping procedure together.

For each variable, average the 129 conditional probability masses over its members. Let L be the longest current donor in the group. At inverse ratio u, score the still uncovered mass at grid points v satisfying L|u−v| ≤ 3 mm. The center must admit a local solution for every member using the generated geometry alone. Greedily take the highest score and remove that window's mass. If a singleton has no admissible choice, keep its median. [Combine](../scripts/ranked_ratios.py) choices by descending product of the selected masses, excluding a duplicate of the native program. The score is a ranking heuristic. Shared vertices and changing lengths can invalidate its assumptions.

## What counts as coverage?

[Grading](../scripts/grade_ratio_sets.py) begins after sealing the predictions. Budgets of one, two and five include the initial choice. The list may be shorter. Each metric takes its own best value within **one design**. A choice that maximizes one metric need not maximize another.

* On the 24 conflicts, `recombine_bound` allows a different candidate at each seam and relaxes closure. `compatible` requires a single program to pass every local test. `resolved` requires joint feasibility with closure. `executed` tests the actual solution using both sets of instructions at the original Free addresses.
* On 62 eligible designs, `joint_possible` counts existence of a solution within the movement budget. The inference solver sees only its own instructions.
* Across 500 inputs, `verified` requires an actual output with complete matching, passing directed and T2 checks, valid cutting geometry and stable correspondence after rematching. A candidate failing an earlier necessary condition scores zero without a further rematch. The 15 generation rejections stay in the denominator. `slot_verified` always uses the specified rank, falling back to the original on a short list. `failures` counts extra programs whose solution violates at least one of their own requests.

The list metrics above budget one use hindsight. They measure the opportunity for a selector, without providing one. This study uses the development set only.

## Results

The [full table](../reports/ratio_set_coverage.csv) retains all support strata. Each method proposed four additional choices for the same 327 inputs. The linked head merged at least two slots on 280 inputs and changed the list for 16 of the 24 conflicts. Each arm used exactly 1,308 extra programs.

| Choices | Any compatible local program / 24 | Jointly feasible / 62 | Conflict actually solved / 24 | Verified / 500 |
|---|---:|---:|---:|---:|
| Original | 0 | 3 | 0 | 111 |
| Independent, first two | 2 | 5 | 1 | 111 |
| Linked, first two | 3 | 6 | 2 | 113 |
| Independent, first five | 5 | 8 | 2 | 112 |
| Linked, first five | 6 | 9 | 3 | 114 |

Allowing a separate choice per seam would clear all local conflicts on five designs for Independent and eight for Linked. Requiring one available program reduces the latter to six. All six also pass the joint feasibility check. Actual projection meets both sets of constraints on three of those six. Two of the 24 original conflicts reach independent verification with Linked. Across all inputs, Linked uniquely covers two verified designs relative to Independent and loses none at budget five. The small number of differences limits what we can infer.

### Fixed choice without hindsight

The [second-choice diagnostic](../reports/ratio_second_choice.csv) always applies the first alternative when available. We inspected this rank after the coverage comparison. It tests a deployable rule on the same development inputs. No claim of generalization follows from selecting a rank this way.

| Fixed program | Verified / 500 | Reference violations / 8,974 | Own violations / 13,078 | Directed hits / 971 |
|---|---:|---:|---:|---:|
| Original median | 111 | 999 | 112 | 138 |
| Independent second | 111 | 1,022 | 235 | 118 |
| Linked second | 113 | 1,024 | 227 | 116 |

Verified uses independent rematching. The remaining columns use fixed Free addresses. Linked adds two verified designs and loses none. Yet reference errors increase on 38 designs and decrease on 24. Its prediction violations more than double. There is a measurable cost to replacing the median everywhere. Retain the median as the baseline. A subsequent comparison should isolate whether the best locally admissible alternatives fail under closure before accepting a new selection rule. It should test a constraint on predicted violations without consulting independent declarations, and explicitly count lost verified designs.

## Reproduction

Reuse the [allocation archives](preclosure-allocation.md#reproduction), the common-start J directory and the original [Separate fit](signed-feed.md). Define PeerFit as the full training output directory containing `peers.pt` from the [Peers fit](gather-peers.md). Use a different path for that fit from the common-start J directory. Set Rset to an unused directory in the server home. The inherited `run_both` runs the pilot and then all inputs.

```bash
set -e
run_both scripts/audit_joint_conflicts.py "$H/grade" "$J/blind" "$F/draw" "$Balloc/draw" "$Balloc/capacity" "$Rset/conflicts"
run_both scripts/project_ratio_sets.py "${args[@]}" "$F/full" "$PeerFit" "$P" "$F/draw" "$Balloc/draw" "$Rset/programs"
run_both scripts/grade_ratio_sets.py "$PAIR" "$REF" "$H/grade" "$F/draw" "$Balloc/draw" "$Balloc/grade" "$Balloc/capacity" "$Rset/conflicts" "$Rset/programs" "$Rset/grade"
"${py[@]}" scripts/report_ratio_slot.py "$Rset/grade" | cmp reports/ratio_second_choice.csv -
cmp reports/joint_conflicts.csv "$Rset/conflicts/all/conflicts.csv"
cmp reports/ratio_set_coverage.csv "$Rset/grade/all/sets.csv"
PYTHONPATH="scripts:." python -B -m pytest -q -p no:cacheprovider tests/test_local_request_conflict.py tests/test_ranked_ratios.py tests/test_grade_ratio_sets.py tests/test_ratio_set_tables.py
```

Only the three aggregate CSVs are public. Input hashes, per-design programs, solutions, rejection states, local witnesses and rematching evidence remain in the sealed server archives.

The [selection test](ratio-selection.md) measures what happens when a replacement must preserve every previously passing predicted address.
