# Which unfamiliar designs are missing from the generated proposals?

[Two-proposal study](paired-proposals-results.md) · [Signed tests](unfamiliar-proposals.md) · [Intact drawings](../reports/proposal_intact.csv) · [Pooled panels](../reports/proposal_panel_pool.csv)

![Intact and pooled tests on 111 unfamiliar inputs](../paper/unfamiliar_proposals.svg)

## S499. Keep the original partners

Neither predicted source achieved a Verified result on any of the 111 development inputs with an unfamiliar contour. We reconstructed both actual projections. Before testing reference lengths we gave the diagnostic every correspondence that preserves the signed cyclic order of sewn edges, ignoring unsewn spans. We checked the existence of such a map independently by canonical graph comparison and by enumerating rooted maps within connected components. Each entry below counts inputs on which at least one candidate passes. All 42 unfamiliar multigraphs are included in the 111.

| Requirement | Height + Program, all 500 | Unfamiliar 111 | New graphs 42 | Direct + Geometry lookup, unfamiliar 111 |
|---|---:|---:|---:|---:|
| Panel and seam counts | 353 | 43 | 9 | 41 |
| Same multigraph | 341 | 38 | 8 | 37 |
| Same cyclic order ignoring flips | 339 | 37 | 7 | 37 |
| Signed order | 332 | 32 | 6 | 32 |
| Signed map with all commands correct | 126 | 5 | 0 | 3 |
| Signed map with reference lengths satisfied | 121 | 3 | 0 | 2 |
| One signed map meeting both tests | 106 | 2 | 0 | 1 |
| Also obeys own program and passes cutting | 104 | 1 | 0 | 1 |

The command and length rows are parallel tests. A single map must satisfy both to count in the next row. The final row has access to the target, and omits the deployed T2 and matching stability requirements. In the official geometric assignment path the 111 inputs produced seven complete initial maps and four complete command recoveries across the two predicted sources. That path can ignore sewing order. Its matches need not be contained in the signed set. The seven Program rejections remain in the denominator.

Both unfamiliar signed orders matched by Program also occurred among the 32 matched by Height. Of those 32, only five can express every requested operation, direction and amount under any signed assignment. Even ideal choices among signed maps on the existing coordinates leave substantial error.

### Allow new partners between generated panels

We next relaxed the graph. Each target panel may take one distinct generated panel from either proposal. Free segments and original partners can be discarded. A chosen panel must retain all its sewn positions in cyclic order. For every target and generated panel pair we test each rotation. A maximum cardinality matching gives the minimum count of missing panels. Even the last row ignores agreement between two values that would meet after re-pairing, as well as the physical lengths. This measures a necessary condition for recombination with unchanged local instructions.

| Preserve cumulatively | Height | Program | Either alone | Pooled | Pooled on 42 |
|---|---:|---:|---:|---:|---:|
| Number of sewn positions | 39 | 6 | 40 | 53 | 12 |
| Flip on each position | 34 | 3 | 34 | 38 | 8 |
| Operation | 10 | 0 | 10 | 12 | 1 |
| Donor side | 10 | 0 | 10 | 10 | 0 |
| Amount at the target receiver | 5 | 0 | 5 | 5 | 0 |

The first four count columns use the 111 unfamiliar inputs. The last row leaves at least two panels without a compatible source in each of the 106 failures. Across the 1,710 target panels the matching deficit is 1,354. These are whole-panel failures. One incorrect amount can disqualify a panel with many correct seams. On this subset the pool adds zero designs beyond the five with correct commands on an intact signed map. We therefore stop re-pairing these unchanged panels and examine training support for new instructions.

## S500. Can training panels supply the missing commands?

[Protocol](panel-instruction-bank.md) · [Counts](../reports/panel_bank_support.csv) · [Finite search](../experiments/structure/panel_instruction_bank.py)

We allowed arbitrary reuse of sewn panel sequences from 10,000 training programs. The diagnostic knows the required structure, roles and numerical tolerance at each target receiver. It tests each cyclic rotation and drops unsewn spans. The two sides of each join must agree on one identical training value. This last condition is stricter than independently passing the tolerance on each side.

| Training pool | Target set | Roles on every panel | One vector per panel, ignoring conflicts | Compatible whole vectors | Separate values with agreement |
|---|---|---:|---:|---:|---:|
| Full bank | 500 | 480 | 351 | 322 | 381 |
| Full bank | 111 | 94 | 37 | 29 | 45 |
| Nearest 64 | 111 | 50 | 14 | 10 | 10 |
| Shifted 64 | 111 | 6 | 1 | 0 | 0 |
| Full bank | 42 | 36 | 7 | 5 | 10 |
| Nearest 64 | 42 | 11 | 2 | 1 | 1 |

Among the 111, eight images have individually feasible panel vectors but no compatible set of vectors. The search assigns one vector to a panel and propagates its requests to every adjacent unassigned panel. A self-stitch must agree within the vector. Selecting values independently at the same panel positions increases support by 16 designs over the consistent whole-vector test. Five gains involve new multigraphs.

Nearest refers to cosine similarity of frozen image descriptors, with a fixed tie break. Shifted uses the list from another input 250 ranks away. Both lists are computed before reading the target structure. In the smaller image-specific pool the extra numerical freedom recovers no additional whole designs. Even unlimited reuse in the full bank leaves 17 of 111 designs without suitable sequences of flips, operations and donor sides. None of these checks generates the target panel inventory, decides which edge joins another or projects geometry.

## S501. Can the generated panels actually use this support?

[Protocol](shared-panel-values.md) · [Autonomous predictor](../experiments/structure/shared_panel_values.py) · [Scores](../reports/shared_value_scores.csv) · [Paired changes](../reports/shared_value_pairs.csv)

For each generated edge we use the ordered flip, operation and donor sequence around its panel as a training key. We consider all rotations compatible with this sequence. At the two ends of each generated seam we intersect the sets of training values and multiply the two occurrence counts at each common value. The predictor chooses the value covering the most weight within 3 mm at the generated receiver's original length. Mode instead selects the largest product. Empty intersections keep the original value. No method alters a panel, stitch, type or donor. We retained all 500 inputs, including 32 Program rejections. Scoring uses the original initial matches of each drawing and the independent target receiver lengths.

| Source for numbers | Height correct seams / 10,096 | Height complete programs | Program correct seams / 7,632 | Program complete programs |
|---|---:|---:|---:|---:|
| Original | 8,586 | 96 | 6,557 | 67 |
| Full training | 8,606 | 96 | 6,572 | 69 |
| Mode | 8,563 | 94 | 6,544 | 68 |
| Nearest 64 | 8,617 | 93 | 6,582 | 68 |
| Shifted 64 | 8,574 | 94 | 6,566 | 67 |
| Reference choice per seam, including original | 9,283 | 138 | 6,880 | 96 |

These are complete instruction counts before any new solve. They require full assignment of stitches and correct commands throughout. They do not require passing projected geometry. Full training gained five and lost five complete Height programs. The same policy gained two Program outputs without losses. No autonomous method reached the five-design net threshold.

In the 111 unfamiliar cases, even the reference choice left the original full counts of four for Height and zero for Program unchanged. Height has only seven complete initial assignments on these cases. Exactly four recover every operation and side. All four already have acceptable numerical parameters. Program has no complete initial assignments. This explains why greater support on supplied reference panels cannot by itself improve these drawings. Return to generating the panel inventory, connectivity and directed operations together for unfamiliar contours. For familiar cases, selection of continuous parameters remains open.

## Reproduction

Use the [same private paths and environment](paired-proposals-results.md#reproduction). Set `FT`, `TOWER` and `CELLS` to the three frozen visual feature directories in the [contact mixture study](contact-mixture-results.md). The commands below replay the 500 examples against published aggregates. For each new study directory run first without flags for eight inputs, then only with `--published` to verify them, then only with `--full` to generate the complete archive. Use each selection archive before grading.

```sh
python -B -m experiments.structure.unfamiliar_proposals "$star" "$val" "$addr" "$refs" --full --published
python -B -m experiments.structure.panel_instruction_bank "$star" "$paired" "$FT" "$TOWER" "$CELLS" "$refs" --full --published
python -B -m experiments.structure.shared_panel_values "$star" "$paired" "$FT" "$TOWER" "$CELLS" "$val" "$addr" --full --published
python -B -m experiments.structure.grade_shared_panel_values "$star" "$val" "$addr" "$refs" 3840481a7b1155cf04cf6219c87bb128e7df65b120cff5e3468aa08b6e3a717d --full --published
python -B paper/plot_unfamiliar_proposals.py
```

Receipts in command order

```text
f1a1fc49f87aad93850e16e9a7a979846d0538e6a5fd1beeb3a4bf36a3a9623e
d5a61e4648a0db9c3e697a4e63e01b280ac4aba734094f786980be3a3c50885f
3840481a7b1155cf04cf6219c87bb128e7df65b120cff5e3468aa08b6e3a717d
c8f38a3e4b8578c55b1c1ad3f232fdd151cf57fd0acb1c7813d7ab71dcdc619f
```
