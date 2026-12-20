# Sharing across repeated sewing structures

Four independently decoded image planners each returned a valid discrete proposal on every development image. For the 42 designs with panel multigraphs absent from training, sharing with matching directed operations recovered three additional graphs over Typed. The permuted control also gained three. Ignoring operation labels during sharing gained five. **None recovered all operation types on any of the 42.** The [registered criterion](recurring-structures.md) for repeating Directed was not met.

## First proposal per image

| Support | Model | Panel graph | Signed sewn order | Exact contour | All types | All donors and types | Full at 3 mm |
|---|---|---:|---:|---:|---:|---:|---:|
| 500 | Typed | 308 | 296 | 180 | 212 | 199 | 113 |
| | Directed | 313 | 299 | 180 | 207 | 197 | 107 |
| | Structure | 319 | 307 | 182 | 212 | 202 | 109 |
| | Permuted | 313 | 300 | 178 | 217 | 203 | 113 |
| Unfamiliar contours 111 | Typed | 29 | 24 | 5 | 7 | 7 | 2 |
| | Directed | 33 | 27 | 8 | 7 | 7 | 2 |
| | Structure | 34 | 29 | 7 | 7 | 7 | 2 |
| | Permuted | 35 | 28 | 8 | 7 | 7 | 3 |
| Novel graphs 42 | Typed | 5 | 4 | 3 | 0 | 0 | 0 |
| | Directed | 8 | 6 | 5 | 0 | 0 | 0 |
| | Structure | 10 | 8 | 5 | 0 | 0 | 0 |
| | Permuted | 8 | 5 | 4 | 0 | 0 | 0 |

Subsets are nested. The signed sewn order includes flips and ignores free edges. Exact contour additionally requires free-edge placement in the discrete boundary. Each instruction column uses a single signed sewn correspondence and can succeed without an exact contour. Amounts are evaluated on independent receivers. Neither drawing quality nor simulation has been measured here.

Directed preserved all five original graph matches on the 42 and all four signed orders. Its three additional graph matches overlapped two of the permuted gains. Of its 34 graph misses, 33 already had the wrong number of panels or stitches. Across all 500 it gained 25 and lost 20 graph matches, a difference of +1.0 percentage point (95% contour-group bootstrap interval −1.62 to +3.72). It gained two and lost eight full programs, −1.2 points (−2.54 to 0.00). The permitted loss was two net programs. The Structure control was strongest on novel graphs, but its comparison was exploratory and used a single seed. Even treating each graph as independent, five gains with zero losses give a two-sided exact sign probability of 2/32 = 0.0625 before any correction for testing multiple variants. Directed's three gains without a loss give 2/8 = 0.25.

Giving a reference permission to choose one of the four complete first proposals per image covers 348 graphs, 331 signed orders and 119 full programs over 500. On the 42, that falls to 11 graphs and eight signed orders, with no type-complete program. The four models thus have limited complementary coverage. These union counts use a different selection for each metric and provide no deployment rule.

[Counts and error partition](../reports/recurring_counts.csv) · [Paired changes](../reports/recurring_pairs.csv) · [Union of proposals](../reports/recurring_reach.csv) · [Decision](../reports/recurring_gate.csv)

## How much could a better structure search change?

We gave a [separate search](conditional-role-limit.md) the target, allowed all 3,050 structural options, and kept the image reader's first one or two command vectors for each option. It could select the structure and, in the two-vector case, choose separately for each bundle. It could change panel names and cyclic starting points, subject to one common signed mapping and the original stream budget. Every first-choice reader reproduced its blind instructions on its own generated structures. All unrestricted witnesses reproduced the earlier dictionary audit. No search exceeded 22 visits.

| Local ranking on 42 novel graphs | Types, first | Directed, first | Full, first | Types, two | Directed, two | Full, two |
|---|---:|---:|---:|---:|---:|---:|
| Typed | 9 | 7 | 1 | 30 | 24 | 1 |
| Directed | 11 | 9 | 1 | 31 | 26 | 2 |
| Structure | 9 | 8 | 1 | 30 | 25 | 1 |
| Permuted | 12 | 11 | 1 | 32 | 27 | 3 |
| Directed, shifted image | 5 | 4 | 1 | 16 | 11 | 2 |
| Training frequency | 12 | 10 | 0 | 32 | 27 | 2 |

All conditions permitted all 42 signed orders. With every operation available the corresponding upper bounds were 39 for types, 39 for directed roles and three full programs with the original training medians. The best unshifted model using only first choices permitted 11 directed programs. A change to structural search alone cannot recover half of the expressible directed programs with any of these readers. Directed gained 17 by allowing a second vector, but frequency alone supported 27, one more than Directed. These are ceilings with access to answers. They cannot establish an advantage for learned rankings. [All search outcomes](../reports/rolelimit_counts.csv).

The next question is whether a predictor trained to select among these alternatives can recover the missing roles across bundles. Compare to a frequency shortlist and condition choices on adjacent bundles, including shared donor patterns. Separate role recovery from [numerical support](ordered-dictionary-results.md). The three-program limit applies only to fixed medians. Avoid spending a new drawing run on a reader unless whole-program recovery improves on blind proposals.

## Replay on the research server

Use the environment, private paths, and `args` array from [the existing image experiment](heldout-choice-replay.md#commands-on-the-research-server). The last entry in that array is the paired training folder. Run one process at a time. For a fresh study in a separate prepared workspace, run each stage first with `--first` and then without it. Only the grading step and the reference search accept validation declarations. On the existing archive run

```bash
s=experiments/structure
"${cpu[@]}" "$s/recurring_structures.py" "${args[@]}" --first
"${cpu[@]}" "$s/recurring_structures.py" "${args[@]}"
"${cpu[@]}" "$s/evaluate_recurring.py" "${args[@]}" execute --published
"${cpu[@]}" "$s/evaluate_recurring.py" "${args[@]}" grade --refs "$refs" --published
"${cpu[@]}" "$s/conditional_role_limit.py" "${args[@]}" "$refs" --published
```

The 128-example, two-epoch pilot reproduced the original Typed losses and weights exactly. The three new fits used 10,000 designs for 18 epochs each. A replay checks existing training receipts and weight hashes, regenerates all 500 proposals for each method, recomputes the independent matches and checks all published tables byte for byte. Receipt prefixes for full training, generation and grading are `dff652a0`, `3b4c8b24` and `6a3def2e`. Per-image records, trained weights and target-assisted witnesses stay in private server storage.
