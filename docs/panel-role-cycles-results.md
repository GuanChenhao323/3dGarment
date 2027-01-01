# S504–506. How much does agreement across a panel help?

[Registered comparison](panel-role-cycles.md) · [Endpoint coding](physical-cycles.md) · [All scores](../reports/panel_cycles_scores.csv) · [Paired changes](../reports/panel_cycles_pairs.csv) · [Decision](../reports/panel_cycles_gate.csv)

## Development results

![Effects on discrete instructions and independent amount selection](../paper/panel_cycles.svg)

| Method | Valid | Graph | Signed | Exact | Types | Directed | Full | Directed on 111 | Full on 111 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Height | 500 | 331 | 323 | 195 | 211 | 201 | 119 | 10 | 5 |
| Shape | 500 | 331 | 323 | 195 | 211 | 201 | 119 | 10 | 5 |
| Joint | 500 | 328 | 321 | 193 | 217 | 206 | 120 | 12 | 5 |
| Counts | 500 | 331 | 323 | 195 | 218 | 207 | 121 | 12 | 5 |
| Late | 498 | 331 | 323 | 195 | 218 | 207 | 121 | 12 | 5 |

All columns before the last two count designs out of 500. Graph checks the panel multigraph. Signed adds cyclic sewing order and flip. Exact also checks intervening free edges. The last five columns start from Signed, allowing a single signed correspondence to satisfy all required operations, donor sides and numbers progressively. Full uses the independent 3 mm test. There is no drawing or projection in this comparison. Joint here is a search policy, distinct from the paper's downstream verification metric.

Height violated at least one structural sequence on 12 designs and at least one typed sequence on 72. Shape resolved all 12 structural violations by changing 12 action streams. Shape still violated a typed sequence on 66 designs. Enforcing the roles during layout search (Joint) changed 12 Shape streams, including seven changes in panel or stitch totals. It also changed operations at fixed addresses on 54 designs. Relative to Shape, Joint gained five directed matches and lost none (+1.00 percentage point, 95% interval 0.21 to 1.93). It gained only one complete program (0.20 points, 0 to 0.61) and lost two signed matches. Paired intervals use 10,000 resamples of 325 target contour groups with seed 1212.

Fixing the two predicted totals (Counts) changed 11 Shape streams and changed instructions alone on 55. Counts recovered the same signed orders as Shape and gained six directed matches without a loss (+1.20 points, 0.39 to 2.21). Complete programs gained two with no loss (+0.40 points, 0 to 0.99). Fixing all addresses (Late) produced the same aggregate gains but had two infeasible inputs. No search hit its node limit. Counting rejections as failures and retaining the order bit in the sensitivity test yielded the same signed, directed and full totals in each arm. Late then had four infeasible inputs.

Among the 111 unfamiliar contours, Shape had 32 signed agreements. Counts and Late kept 32, Joint lost one. All three methods gained two directed programs with no new full match. On the 42 novel graphs, only six designs matched signed order under each policy. None matched all operations. Of the 42 named targets, 40 had all structural sequences and 34 also had every typed sequence. Of the 111 the corresponding counts were 105 and 87. These local checks of reference support do not include any search or global compatibility test.

No arm met the five-program threshold over both comparators. The data support using local role constraints to improve discrete instructions in this generator, with no evidence here of improved geometric verification. Allowing the roles to change the layout did not improve the aggregate results over applying them after the layout was fixed.

## Generating both ends of an instruction

[Sequence constraints](../experiments/structure/panel_role_cycles.py) · [Physical interpretation](../experiments/structure/predict_physical_cycles.py) · [Independent reconstruction](../experiments/structure/grade_role_cycles.py)

On each image, Height produces logits for a mask at each panel slot and a list of stitches at each panel pair. A nonempty list can have several refinements that specify operations, donors and training median amounts. The same refinement determines both sides of every stitch in its list. In particular, a gather donor on one edge implies a gather receiver at its partner. The baseline already has this property. Our added constraint links all the decisions touching a given panel.

For example, a panel may meet two different neighbors. Suppose both training examples use the same edges and flips. One uses two equal seams, the other two gathers. The marginal predictions for the two connections may prefer one of each. Shape permits this combination. Joint can instead change one or both operations or change the layout to make all panels agree with their own local examples. The examples may come from different garments. No reference neighbor identities or coordinates enter the search. Slot names, edge indices, masks and candidate bundles still come from the training vocabulary. This experiment does not remove that restriction.

Write $z_{kr}$ for the image logit of refinement $r$ of option $k$ and $s_k=\log\sum_r \exp z_{kr}$. Options in a group $G$ compete for one panel slot or one pair of slots. The selected option and refinement cost

$$
C_G(k,r) = \max_{j\in G}s_j-s_k+\max_t z_{kt}-z_{kr}.
$$

The second difference vanishes for the best refinement of any layout choice. Thus adding refined variables alone leaves the original layout objective unchanged. For each panel choose one observed edge sequence with the selected mask. For each occupied position require its state to agree with that supplied by the selected bundle. The state records self versus external seam, physical flip, and in the typed comparison the operation and local donor or receiver role. Neighbor indices, amounts and the identity of the other panel are omitted from the state. A self-stitch contributes two positions. Free positions remain in the mask. The first edge stays fixed. We do not identify rotations during search.

Every panel sequence carries a weight in $[0,1]$. Its weights sum to the binary choice for its mask. Their sums for each position and state equal the corresponding binary bundle selections. With complete coverage, every sequence with positive weight must therefore agree with every chosen state. Fractional weights cannot combine two incompatible examples to invent a third. Zero relative MIP gap is requested. When an optimal solution already satisfies the extra constraints, we retain it. Otherwise we solve the smaller problem that omits terms above a cost cap and increase the cap until the nonnegative objective certifies optimality or all terms are included. A limit returns a failure. The output budget is matched, runtime is not.

The original action flag stores both the physical flip and which endpoint is serialized first. In the primary comparison we invert the donor side when needed and retain only physical flip. The ordered control also constrains serialization order. Given the extra bit, the sorted and serialized endpoint conventions convert into each other bijectively. We verified the selected states against an independent reading of emitted stitches, with training dictionaries rebuilt from raw geometry and labels. The two dictionaries contain 1,641 and 4,289 distinct mask sequences without and with roles in the physical version, or 1,854 and 4,726 when order is retained. These counts include observed absences.

Each reference support column checks every original named panel and every required absence. It measures local evidence for one indexed realization. The signed score allows renaming and ignores intervening free edges. A missing local example does not prove that the anonymous graph is impossible. Conversely, local support alone does not guarantee a feasible global solution with the available bundles.

## Can retrieved values close the gap?

[Support protocol](cycle-amount-witness.md) · [Numerical witnesses](../reports/cycle_amount_support.csv) · [Retrieval design](cycle-amount-retrieval.md) · [Retrieval scores](../reports/cycle_retrieval_scores.csv) · [Paired changes](../reports/cycle_retrieval_pairs.csv) · [Decision](../reports/cycle_retrieval_gate.csv)

The six newly directed Counts programs include the two new full successes. Each of the four remaining designs missed the amount tolerance on at least two panel pairs even under its best directed correspondence. We retained all passing median vectors and allowed the evaluator to replace a failing vector with an intact training observation. Each placement must keep the generated refinement, including the address and the distinction between fixed and larger gathers. All comparisons require a common signed correspondence for the entire pattern.

| Allowed numerical changes with reference access | All 500 | Unfamiliar 111 | Newly directed 6 |
|---|---:|---:|---:|
| Original Counts medians | 121 | 5 | 2 |
| One source design for all failed bundles | 162 | 8 | 3 |
| Different source per bundle | 196 | 11 | 5 |
| Same refined code across addresses | 207 | 12 | 6 |
| Also merge the two gather ranges | 207 | 12 | 6 |

The common-source check keeps a set of training design IDs for every whole-bundle match. It intersects sets across failures that occur under the same component map, unions alternatives, and requires a one-to-one assignment of connected components with a common surviving ID. It does not splice individual values inside a bundle. An exact enumeration test checks this assignment on small examples. Of 86 numerically incomplete directed programs in Counts, seven had a single bad bundle in their best mapping and 79 had at least two.

### Retrieval without target access

The first relaxation recovering three additional cases among the six was independent retrieval at each original address. We tested that condition without using the target to identify which bundles to change. Take up to 32 training designs with highest cosine similarity on the original standardized visual features among those with the identical address and refinement. Select one intact vector maximizing the number of retrieved observations it satisfies simultaneously at a nominal 150 mm receiver length with 3 mm tolerance. Break ties by image similarity and training rank. Evaluate at the reference receiver lengths, as before. A shift control uses the image 250 ranks away for retrieval but keeps all address and role predictions from the original image.

| Output or diagnostic | Counts | Shape | Counts on 111 | Counts on the new six |
|---|---:|---:|---:|---:|
| Median | 121 | 119 | 5 | 2 |
| Nearest image | 119 | 117 | 5 | 2 |
| Image vote | 115 | 114 | 5 | 1 |
| Shifted vote | 117 | 115 | 5 | 2 |
| Reference choice among retrieved vectors | 171 | 167 | 11 | 4 |

On Counts, the vote changed 349 programs. It gained none and lost six against the median (−1.20 percentage points, 95% interval −2.23 to −0.22). It gained two and lost four against the shifted vote (−0.40 points, −1.12 to 0.41). The last row gives the evaluator one choice per bundle, including those already correct. It cannot retain an unobserved median. The 171 attainable programs therefore measure coverage of the retrieved lists. The gap of 56 between list coverage and autonomous voting is not an estimate of how much additional accuracy a learned selector would achieve.

The lists contained compatible values for many designs. This retrieval rule did not select them reliably. We stop retrieval on these fixed layouts and keep the medians for this comparison. No experiment here supplies an estimate on the reserved 2,000 pairs or a test of the downstream 3D simulation.

## Reproduction

Use the [same private inputs and environment](sewn-spacing-replay.md) through the definition of `vectors`. Retain the Height and Regional archives. For each new study directory, run without flags for the first eight designs, with only `--published` to verify them, and with only `--full` to generate all 500. The commands below replay the complete results. The first grading step requires both layout receipts. The amount studies use the original sealed layouts. Inputs, weights and individual actions stay in the private research directory.

```bash
inputs=("$ft" "$data" "$serial" "$plain" "$paired" "$star" "$v/features" "$HOME/sim_outputs/visual_a15c70a/features")
"${cpu[@]}" -m experiments.structure.predict_physical_cycles "${inputs[@]}" --full --published
"${cpu[@]}" -m experiments.structure.predict_role_cycles "${inputs[@]}" --full --published
physical=07e6ade7ee5ea23144fcf7a1d785776bd3a6e9ccf87d23309cff93d475460c25
ordered=eb319404922affc89ea98d1a5f36a853ced307c1ab24c8800c4075cbaba8fa43
"${cpu[@]}" -m experiments.structure.grade_role_cycles "$star" "$paired" "$refs" "$data" "$physical" "$ordered" --full --published
"${cpu[@]}" -m experiments.structure.cycle_amount_witness "$star" "$paired" "$refs" "$data" --full --published
"${cpu[@]}" -m experiments.structure.retrieve_cycle_amounts "$star" "$paired" "$data" "$ft" "$HOME/sim_outputs/visual_a15c70a/frozen_e127656/features" "$HOME/sim_outputs/visual_a15c70a/features" --full --published
"${cpu[@]}" -m experiments.structure.grade_cycle_amounts "$star" "$paired" "$refs" dd047827e119c93cc9ed09f8d65d7d5454237d5b1b3e12b2e5d515fe09a1dca6 --full --published
```

S504 scoring receipt `b49d9090b53b750abdeb570c2a4210d1268524e93facf287c567a57d4022ddf7`.

S505 support receipt `9293642554e03810f592420402e53159adff36dabb8a48336a5833e6e1a4265f`. S506 selection and scoring receipts `dd047827e119c93cc9ed09f8d65d7d5454237d5b1b3e12b2e5d515fe09a1dca6` and `8d574c56b994984bdacef33f9979672cf98090469b2cface01c56f9b89e628a0`.

Rebuild the figure with `python -B paper/plot_panel_cycles.py`.
