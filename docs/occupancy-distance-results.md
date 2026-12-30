# Which 8B sewing errors can be repaired on fixed outlines?

[Minimum edit protocol](occupancy-distance.md) · [Constructive solver](../experiments/structure/occupancy_distance.py) · [Independent replay](../experiments/structure/audit_occupancy.py) · [Costs](../reports/occupancy_distance.csv) · [T2 intersections](../reports/occupancy_contrast.csv)

## Fixed cycles

On the paired 500-image development set we freeze each generator's initial panel boundaries. We allow the evaluator to assign arbitrary partners, flip directions and panel names using the answer. We count individual edges that must switch between sewn and free. A self seam uses two distinct positions. Coordinate values, curves, stitch lengths and commands are outside this diagnostic.

For a predicted panel with $c$ edges, $s$ sewn, and a target with $d$ sewn, matching signed cyclic order costs $|s-d|$ changes when $d\le c$. Keep as many originally sewn positions as possible and map the target's occupied positions onto the resulting set in cyclic order. Copy all partners and flips through this map. This construction achieves the count lower bound. Minimize the sum over one-to-one panel assignments. Matching the entire discrete contour additionally requires equal boundary sizes and the minimum Hamming distance over rotations of the two masks. Reversal is forbidden. For every finite optimum we built a stitch list and compared canonical cyclic structures. Small-instance tests enumerate every assignment of four occupied positions, their pairing and flips on a triangle and quadrilateral.

| Generator | Rejected | Wrong panel count | Insufficient edges | Already signed | Rewire only | 2 changes | 4 changes | More |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Geometry | 26 | 153 | 29 | 189 | 3 | 12 | 42 | 46 |
| Program | 32 | 172 | 27 | 182 | 4 | 6 | 26 | 51 |
| Joint | 0 | 81 | 21 | 336 | 11 | 12 | 21 | 18 |

The columns partition 500 attempts per row. Rewiring without any change in occupied positions could add at most three and four signed orders to Geometry and Program. With unlimited status changes 292 and 269 could support the signed target. Keeping all free positions in the cyclic comparison reduces these ceilings to 148 and 128, including 122 and 109 already correct. Joint, a slot planner with a different training budget, could support 398 signed and 218 exact layouts. Zero-cost rewiring could add five exact layouts to Joint and none to either 8B generator.

On the 42 unfamiliar multigraphs both 8B arms initially had zero correct graphs. Each could support five signed targets after unrestricted edits. Geometry had six rejections, 28 panel-count errors and three capacity failures. Program had three, 30 and four. No zero-change rewiring worked. Up to four status changes admitted four and three signed targets respectively. Only one design per arm could even recover the exact discrete contour within that budget. Among 14 unfamiliar external adjacencies, even unlimited status edits permitted one Geometry signed order and none for Program.

## The development T2 difference

| Raw Geometry vs executed Program | Designs | Geometry signed | Program signed | Geometry complete | Program complete | Geometry procedure passes |
|---|---:|---:|---:|---:|---:|---:|
| Both pass | 71 | 65 | 63 | 57 | 53 | 70 |
| Program alone passes | 37 | 27 | 28 | 19 | 25 | 19 |
| Geometry alone passes | 9 | 8 | 7 | 7 | 4 | 9 |
| Neither passes | 383 | 89 | 84 | 58 | 44 | 11 |

Complete denotes initial geometric correspondence. The last column executes the training declaration lookup on Geometry. The primary development contrast is 108 versus 80 T2 passes. Among 37 Program-only passes, seven Program drafts have a different number of panels than the target. Two more require changing occupied positions for signed order. In the same group a training lookup on Geometry already passes 19 designs. The models generate distinct drawings, so these intersections cannot isolate the causal contribution of instructions. The reserved E1 sample is separate.

## Can local geometry choose the right edges?

[S401](occupancy-ranking.md) ranks positions by an empirical probability of being sewn. The training set supplies 734,308 chord contexts on 10,000 patterns with 603,324 sewn positions. The features are panel size, lengths relative to the mean panel chord and turning angles at both ends. We sealed the rankings before grading. The reference then supplies **how many** edges to add and remove. No knowledge of the target's panel names enters the ranking.

For each originally incorrect signed order requiring two or four status changes, we check whether the chosen positions give the right multiset of sewn counts. Any such multiset permits the target signed order with reference-assisted rewiring. We credit every optimal mask. For the random control we count compatible masks by assigning target degrees to panels. At the minimum a panel cannot both add and remove positions. For each different degree assignment the number of masks is the product of binomial coefficients choosing positions from the eligible sets. Equal-degree permutations contribute once. Divide by the total number of ways of choosing the prescribed counts from all free and occupied positions. Exact enumeration on small masks checks the calculation.

| Draft | Population | Eligible | Panel size | Rotated scores | Local geometry | Random expectation |
|---|---|---:|---:|---:|---:|---:|
| Geometry | 500 | 54 | 2 | 6 | 19 | 3.54 |
| Program | 500 | 32 | 0 | 9 | 17 | 1.96 |
| Geometry | Unfamiliar contours, 111 | 18 | 1 | 2 | 4 | 1.49 |
| Program | Unfamiliar contours, 111 | 10 | 0 | 2 | 7 | 0.79 |
| Geometry | Unfamiliar graphs, 42 | 4 | 0 | 0 | 0 | 0.31 |
| Program | Unfamiliar graphs, 42 | 3 | 0 | 0 | 1 | 0.05 |

Against the rotated control, local geometry gained 15 and lost two on Geometry and gained 12 and lost four on Program. Only three of 54 Geometry edits and two of 32 Program edits had unique optimal masks. Both arms failed the threshold of three additional signed orders on unfamiliar graphs even with privileged counts. These results cannot establish that the correct budget, partners or commands are predictable. We stopped the local ranker.

[Training and blind ranking](../experiments/structure/predict_occupancy.py) · [Counting algorithm](../experiments/structure/occupancy_ranking.py) · [Grader](../experiments/structure/grade_occupancy.py) · [Edit directions](../reports/occupancy_rank.csv) · [Paired decisions](../reports/occupancy_pairs.csv) · [Gate](../reports/occupancy_gate.csv)

## Does the generator already have reusable panels?

For [S402](panel-copy-limit.md) we set aside rejections and isolate the valid predictions with the wrong panel count. A panel's profile for signed order is its number of sewn edges. For the full discrete contour it is a cyclic word with one bit per edge indicating whether it is sewn. Two panels can agree on this word and have different shapes. We compare the profile histograms for each target and draft.

Each excess occurrence needs one deletion. Each deficit needs one extra instance, which can be copied only if that profile occurs at least once. If all needed types are available, assigning each target panel to a retained or copied panel and transporting the reference partners and flips constructs a witness. For the size control we allow new occupancy labels and ask only whether every required edge count occurs.

| Population | Draft | Too few | Too many | Signed possible | Sizes possible | Exact possible | Exact within 2 edits | Exact with other draft | Exact with displaced draft |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| All | Geometry | 103 | 50 | 33 | 38 | 10 | 3 | 15 | 12 |
| All | Program | 114 | 58 | 35 | 45 | 11 | 4 | 19 | 14 |
| Unfamiliar graphs | Geometry | 22 | 6 | 3 | 4 | 1 | 0 | 1 | 1 |
| Unfamiliar graphs | Program | 24 | 6 | 2 | 4 | 0 | 0 | 1 | 2 |

On unfamiliar graphs, 24 of 28 Geometry and 26 of 30 Program count misses lack even one instance of a required panel size. Requiring the cyclic word increases those counts to 27 and 30. Neither arm reaches the target on three cases with at most two panel edits. Borrowing profiles from the other generator for the same input, instead of one 250 ranks away, changes recovery by zero and −1. The two rows can include the same design. The table measures structural availability with privileged assignments. It gives no evidence for copying actual coordinates or for the correctness of retrieved instructions.

This eliminates two specific shortcuts on these development cases. A generation method must allow previously absent sizes or a change in segmentation to overcome the size barrier. The test leaves open whether subdividing an existing curve would suffice or whether a new outline is needed.

[Counts and transitions](../reports/panel_copy_limit.csv) · [Construction](../experiments/structure/panel_copy_limit.py) · [Replay and independent checks](../experiments/structure/audit_panel_copy.py)

## Reproduction

Use the same private development archives as the [8B transfer check](../scripts/paired8_transfer.py) and [Joint study](degree-forest-results.md#replay). VAL is the sealed paired 8B validation directory, ADR the canonical address study containing inputs/generated and grade/generated, ROOT the private slot study root and REFS the evaluation reference file. Use the single-thread environment with the repository root and scripts on PYTHONPATH. Run from a checkout with the upstream archives in place. Scores are aggregate counts. The value −1 means that the field does not apply to Joint. An add/drop pair of −1 in the ranking table denotes the pooled row.

```bash
set -e
run() { local m=$1; shift; python -B -m "experiments.structure.$m" "$@"; }
common=("$ROOT" "$VAL" "$ADR" "$REFS")
for phase in "" "--published" "--full"; do
  run audit_occupancy "${common[@]}" $phase
done
for phase in "" "--published" "--full"; do
  run predict_occupancy "$ROOT" "$VAL" --fit $phase
done
for phase in "" "--published" "--full"; do
  run predict_occupancy "$ROOT" "$VAL" $phase
done
receipt=$(sha256sum "$ROOT/occupancy_proposals/all/done.json" | cut -d" " -f1)
for phase in "" "--full"; do
  run grade_occupancy "${common[@]}" "$receipt" $phase
done
for phase in "" "--published" "--full"; do
  run audit_panel_copy "${common[@]}" $phase
done
```

For replay, replace each phase loop with one pass using `--full --published`. This recomputes the private cases and checks the published tables. Only aggregates are in version control.

| Stage | SHA-256 of all/done.json |
|---|---|
| Minimum changes | `d8f1dc1a48aadd4b0e29d6e6e56b33692fe838270479e16763a5ac7f18be9aac` |
| Local frequencies | `154c772e2e1f16c10695e8085d6e659fc9953b0d177446a73b4b84db7f47b1dc` |
| Rankings | `13bc9b19c66b4b82d54c8b80b0c3576b4e30e0ebcfaf10a9e2fe0f1125813ffa` |
| Conditional edits | `6b4836f8515f687de639e31394031df2ee84ec0be2017b59f6003abe2b722355` |
| Whole-panel sources | `4fc159b4b71c48813b20563635dd3f0b98c47f035c3dd4b1f8ab5995030b3b18` |
