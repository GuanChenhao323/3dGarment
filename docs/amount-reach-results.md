# S332. Most extra passes required more movement than a late repair could supply

[Plan](amount-reach.md) · [Movement tests](../reports/amount_reach_scores.csv) · [Implementation](../experiments/structure/amount_reach.py)

We replayed both projections on the 54 [S331 designs](amount-timing-oracle-results.md), verified every count of commands still violated and checked the movement recorded by the solver. The diagnostic supplies exact numbers only at the failing locations. All 25 designs passing only with Early were gather designs. The joint outcome includes independent verification, full program recovery and self-compliance.

| Designs | Count | Late commands satisfied | Outside fixed-direction model | Excluded even with independent motion | Early final vertices outside 10 mm |
|---|---:|---:|---:|---:|---:|
| All | 54 | 22 | 32 | 20 | 42 |
| Both pass jointly | 21 | 21 | 0 | 0 | 9 |
| Early only | 25 | 0 | 25 | 15 | 25 |
| Neither | 8 | 1 | 7 | 5 | 8 |

**Two different tests.** The first [linear program](height-motion-results.md) minimizes the largest L1 motion, keeping stitched directions and normalized curve shapes fixed and permitting free straight edges to turn. It enforces closure and the 3 mm residual criterion. All 25 Early-only gains were outside this model at 10 mm. The second [relaxation](../experiments/structure/projection_barriers.py) drops closure and shared-vertex requirements, lets each endpoint and each original Bézier handle move independently within 10 mm L1, and permits changes of chord direction. We use separate lower and upper bounds on each attainable length. Even the most favorable lengths in those intervals leave at least one corrected request more than 3.000001 mm from its target on 15 of the 25 designs (22 seams). The relaxation leaves the other ten unresolved. This evidence applies to the specified control point representation and bounds.

**How far did early generation move?** For each panel we compare corresponding vertices of the original starting drawing to the final Early drawing, allowing a separate translation per panel. In the coordinates x+y and x−y, the L1 distance is the maximum absolute component. The smallest possible maximum residual over translations equals half the larger of the two coordinate spans. Even with this allowance all 25 gains differed by more than 10 mm, reaching 126.053 mm. This comparison does not remove rotation. The projector in each arm remained within 10 mm of its own start.

The result meets the decision to prioritize early evidence when generating coordinates. It shows a benefit from changing the initial drawing given correct commands. It cannot establish that predicted commands will have the same benefit, or that the two methods have equal total motion.

## Reproduction

After S331, use [its environment](amount-timing-oracle-results.md#reproduction). Run the command without flags for eight cases including the first eligible design. Repeat with `--published`, then use `--full` and `--full --published` in turn.

```bash
taskset -c 27 "${cpu[@]}" -m experiments.structure.amount_reach "$star"
```

Code 824ac4c9, full 6e9c02fdc33bea276ac7498b12ffc264374ddfdc3d055c062f93980cca271791.
