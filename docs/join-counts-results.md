# How much does the image tell us about parallel stitches?

Predicting positive counts from the image recovered 297 of 500 panel graphs. A training-frequency baseline with the same predicted connections and edge scores recovered 251. **The two methods recovered exactly the same six graphs on the 42 unfamiliar topologies.** Neither cleared the [predefined criteria](join-counts.md). Correct partner order and the range of possible instruction values each limit generalization, even with substantial help from the reference.

![Image-only decoding and reference-assisted checks](../paper/join_counts.svg)

## Inputs and controls

All methods start from one image in the same development split. The 111 unfamiliar contours and 42 unfamiliar graphs are subsets of the 500. We reused the [single-stitch model](atomic-edges-results.md) and trained an additional network on 10,000 images for 18 epochs with seed 1212. Its labels cover 181,942 contacts and 301,662 stitches. Of 202 named panel pairs including self joins, 155 always had the same positive count. We tested whether the image explained variation in the remaining 47. A stitch here connects two edge positions. Multiple stitches can also divide a longer seam into sections with different instructions.

[Wang et al.](https://arxiv.org/html/2607.21213v1) estimate a graph and then recover edge correspondence on supplied panels. [SewFusion](https://arxiv.org/html/2609.23548v1) represents topology with panel identities, ordered edge types and stitch tags. Here the number of connections between two named panels is a separate variable, with each connection carrying its own instruction. The panel names, maximum numbers of edges and 2,318 allowed individual stitches still come from training. The 42 unfamiliar graphs test recombination within this vocabulary.

Support adds just the positive-count restrictions to Free. The other three new arms share predicted contact odds and the same combinatorial normalization over distinct sets of stitches. Frequency uses training frequencies, Predicted uses conditional count probabilities from the image, and Shift takes these probabilities from a different image 250 rows away. Hence Predicted versus Frequency isolates the source of count probabilities. Predicted versus Free also changes model capacity and constraints. The [solver](../experiments/structure/decode_join_counts.py) can remove negative-contribution groups when a feasible score already exceeds the best possible score without stitches. Removing such a group leaves all prefixes feasible. An optimum with a single negative group would violate this lower bound. On 24 small problems, both pruned and unpruned solutions agreed with enumeration.

## Blind generation

Each of 500 proposals per method compiled successfully. Graph checks panel connectivity including self joins and multiplicity. Order adds the signed cyclic order of sewn edges. Contour includes free positions and tests discrete boundaries. Full requires a common signed correspondence, correct operations and donor sides, and every amount within 3 mm when applied to the reference receivers. Full can pass with additional free positions.

| Method | Graph / 500 | Order | Contour | Full | Graph / 111 | Full / 111 | Graph / 42 | Order / 42 | Full / 42 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Coupled | 321 | 308 | 190 | 116 | 33 | 4 | 6 | 5 | 0 |
| Bundles | 307 | 292 | 172 | 109 | 33 | 3 | 5 | 5 | 0 |
| Free | 197 | 170 | 103 | 81 | 13 | 1 | 2 | 2 | 0 |
| Support | 269 | 227 | 123 | 93 | 22 | 2 | 4 | 2 | 0 |
| Frequency | 251 | 214 | 120 | 78 | 24 | 3 | 6 | 3 | 1 |
| Predicted | 297 | 242 | 124 | 99 | 31 | 4 | 6 | 3 | 1 |
| Shift | 192 | 171 | 97 | 64 | 13 | 2 | 3 | 2 | 1 |

Predicted gained 47 graphs and lost one against Frequency (+9.2 percentage points, 95% contour-group interval +5.64 to +13.26). The full-command comparison gained 21 and lost zero. Relative to Support and Shift it gained 28 and 105 graphs net. Against Coupled it gained 26 and lost 50 graphs (−4.8 points, interval −8.49 to −1.32). The bootstrap resamples 325 groups 10,000 times. It does not account for repeated study of this development set. On unfamiliar graphs the paired gains and losses against Frequency were both zero for graph, order and full commands. The rule requiring two additional unfamiliar graphs failed. The separate thresholds of eight new graphs, six new orders, 302 graphs overall and 107 complete commands were also missed. No weight search or full drawing follows this comparison.

[All methods](../reports/join_counts.csv) · [Paired intervals](../reports/join_pairs.csv) · [Decision](../reports/join_gate.csv)

## Which local decisions survived matching?

All 8,359 reference contacts and their positive counts occurred somewhere in training. Among 2,694 contacts whose counts could vary, the raw conditional predictions were correct 2,581 times, versus 1,821 for Frequency and 1,671 for Shift. This diagnostic evaluates the conditional head only on actual contacts. A missing contact counts as wrong after global matching.

Of the 794 raw wins over Frequency, 730 survived in Predicted, 55 contacts disappeared and nine received another count. Only 54 of those 730 remained exclusive wins because the edge evidence also corrected many Frequency decisions. Across all 2,694 positions, Predicted ended with 2,426 correct counts, versus 2,345 for Frequency. Among 379 variable contacts on unfamiliar graphs, the raw comparison was 346 against 253. After matching it was 331 against 321. Predicted missed 155 of 1,403 expected contacts on those designs and introduced 97 extra ones.

Among 89 previously selected cases with the right panel names but incorrect stitch totals after removing bundle restrictions, Predicted recovered 78 graphs, 59 orders and 16 full programs. Support recovered 59 graphs and Frequency recovered 58. This subset was chosen using prior outcomes.

[Local comparisons](../reports/join_local.csv) · [Connection errors](../reports/join_detail.csv) · [Selected failures](../reports/join_recovery.csv)

## Reference-assisted diagnosis

The [second experiment](join-assistance.md) cumulatively supplied reference fields to the frozen optimizer. It used no reference operations for decoding. The two conditions with supplied counts and supplied masks can match the graph by construction. Reference endpoints and flips can be infeasible because a correct individual stitch is absent from the training dictionary. We retain every rejected design.

| Additional information | Order / 500 | Full / 500 | Graph / 42 | Order / 42 | Directed roles / 42 | Full / 42 |
|---|---:|---:|---:|---:|---:|---:|
| Image alone | 242 | 99 | 6 | 3 | 1 | 1 |
| Panel names | 256 | 104 | 6 | 3 | 1 | 1 |
| Connected pairs | 319 | 111 | 24 | 7 | 1 | 1 |
| Positive counts | 331 | 113 | 42 | 9 | 1 | 1 |
| Edge counts | 313 | 102 | 42 | 9 | 1 | 1 |
| Sewn positions | 319 | 98 | 42 | 9 | 1 | 1 |
| Exact partners and flips | 496 | 132 | 40 | 40 | 6 | 1 |

With fixed sewn positions, ignoring every flip raised correct orders from 9 to 12 on the unfamiliar graphs. Thirty still had incompatible partner assignments or cyclic order. Adding the correct number of edges to the supplied graph cost 32 orders and recovered 14 overall. Constraining more variables can change the best assignment of the remaining ones.

[Assisted totals](../reports/join_assistance.csv) · [Paired changes](../reports/join_steps.csv)

### Reading instructions at known endpoints

The [last audit](join-residuals.md) fixed names and addresses, so it permits fewer correspondences than the signed score. On 500 designs the fixed-address predictions passed 254 complete directed programs, compared with 255 under signed matching. On 42 unfamiliar graphs, 40 admitted a solution. The learned readout got all roles and sides right on six, the training mode on three. Letting the reference choose the best available label at every address gave 36. Allowing either serialization gave the same 36. Only three of the 42 could satisfy every numerical check even with this help.

Among 498 reference gathers in the 40 feasible designs, the learned readout failed first on operation type for 123, donor for 13 and amount for 288. It passed 74. With reference selection, two still lacked the correct type and 398 had no sufficiently accurate amount with the correct type and side. Only 98 passed. These are counts of individual stitches within designs. They are not independent trials.

[Fixed-address comparison](../reports/join_residuals.csv) · [Errors by operation](../reports/join_operations.csv)

## Research decision

Keep the count head as a diagnostic control. Changing flip prediction alone cannot resolve the observed order errors. The [earlier transition model](boundary-transitions-results.md) already tested joint selection on complete bundles. A distinct next comparison would condition the score of an individual stitch on the identities of its two neighboring partners around each boundary. Hold the count and operation models fixed and compare true neighbors to permuted neighbors on the same feasible domain. Check signed order before attributing any downstream gain to it. For amounts, use the [existing variable-value controls](amount-resolution-results.md) before attributing improvement to richer geometry. Correct partner assignment by itself cannot supply missing numerical values.

These tests concern discrete plans. They do not establish contour fidelity in coordinates, XPBD behavior, or the main hypothesis on the reserved E1 inputs.

## Reproduction

Use the [private CPU environment and six input arguments](heldout-choice-replay.md#commands-on-the-research-server) and the [archived Free run](atomic-edges-results.md#reproduction). The code pins archived fit and generation receipts. Serialization differences in independently retrained checkpoints require separately versioned receipts. Commands below show the pilot and full runs in the original workspace layout. Run a stage once per flag. To verify the published tables in an existing workspace, use only the last three calls with `--published` instead of the loop flag. Replaying assistance solves all six conditions again.

```bash
s=experiments/structure
for stage in join_counts execute_join_counts evaluate_join_counts assist_join_counts audit_join_residuals; do
  for flag in --first ""; do
    case "$stage" in
      join_counts|execute_join_counts) input=("${args[@]}") ;;
      assist_join_counts) input=("${args[@]}" "$refs") ;;
      *) input=("$star" "$paired" "$refs") ;;
    esac
    "${cpu[@]}" "$s/$stage.py" "${input[@]}" ${flag:+"$flag"}
  done
done
python -B -m experiments.structure.plot_join_counts
```

| Stage | Commit | Pilot receipt | Full receipt |
|---|---|---|---|
| Train | 18f4595a | 47cb5a71 | 15814b33 |
| Generate | 0ff4817c | f3572431 | bfa07aa7 |
| Grade | f7097062 | 6edb1ece | 80ae762b |
| Assisted decoding | 8014de6d | 32e44721 | 2c99fd28 |
| Residual audit | a1d4b1b4 | 4a4d6fe3 | 5a9d6a69 |

Per-image plans, grades, labels, features and weights stay on the research server. The repository contains code, protocols and aggregate results.
