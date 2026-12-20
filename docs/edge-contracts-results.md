# Do two compatible edge roles help a model choose a stitch?

[Generation protocol](edge-contracts.md) · [Model](../experiments/structure/edge_contracts.py) · [Independent evaluation](../experiments/structure/evaluate_edge_contracts.py) · [Counts](../reports/contract_counts.csv) · [Paired changes](../reports/contract_pairs.csv)

Predicting which side supplies extra material helps recover instructions compared with the same training procedure given shuffled labels. We found much less evidence for using those predictions to decide **which pieces to connect**. On 42 images with panel graphs absent from training, including the role probabilities in both training and decoding recovered six graphs, compared with eight when we kept pairing and instruction prediction separate.

## One image, two predictions per join

The classifier sees 452 possible edge addresses. It predicts a distribution of seven roles at each one, conditional on its use in a seam. The two members of an equal join should each predict equality. On a gathered join, they must select the same gather bin and opposite donor directions. For a proposed group of seams, we sum the probabilities of compatible operation vectors in the training dictionary. Each vector contributes the product of its endpoint probabilities. The model adds half the log of the sum to the structural score. This term can only penalize an option. Two uncertain edges can reduce a score even if their most probable roles agree. A feasible plan must cover each selected sewing position exactly once.

The 10,000 training examples contain 301,662 seams. Permuting instruction vectors within geometric options changed 87,616 of 603,324 endpoint labels while preserving the seven counts at every address. Each of the three matched fits used 18 epochs, seed 1212 and the same hidden layers, outputs, inputs and ordering. We tested all orders of the stored operands and both flip states through the stitch serializer, including self joins.

## Autonomous generation

All seven readouts returned valid plans on all 500 development images. Graph comparison allows a relabeling of panels and counts parallel seams and loops. Order also checks cyclic sewing order and flips. Contour includes unsewn edge positions. Roles require the correct operation and donor at every stitch under a common signed match. Full adds the 3 mm check on reference receiver lengths. These are discrete plans with numerical commands, before generating coordinates or performing a length projection.

| Readout | Both totals | Graph | Order | Contour | Roles | Full | Graph / 42 | Full / 42 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Typed | 319 | 308 | 296 | 180 | 199 | 113 | 5 | 0 |
| Marginal with modal commands | 336 | 325 | 308 | 179 | 159 | 107 | 8 | 0 |
| Coupled | 331 | 321 | 308 | 190 | 204 | 116 | 6 | 0 |
| Separate | 325 | 315 | 303 | 186 | 196 | 110 | 8 | 0 |
| Shuffled labels | 329 | 317 | 305 | 188 | 137 | 105 | 5 | 0 |
| Coupled with scoring off | 329 | 320 | 304 | 180 | 203 | 116 | 7 | 0 |
| Coupled with shifted roles | 226 | 222 | 215 | 123 | 81 | 67 | 1 | 0 |

The first two rows are archived baselines with a different output layer. The last two use the Coupled weights. Off omits the role term when choosing the graph but keeps the role predictions for emitting instructions. Shift takes just the role predictions from a different image. Its large deterioration shows sensitivity to that input. Shifting creates inconsistent evidence across the two heads.

- **Joint use versus separate prediction.** Coupled corrected 30 graphs and broke 24 relative to Separate. The difference was +1.20 percentage points (95% interval −1.71 to +3.98, resampling 325 signed contour groups 10,000 times). Its ten gains and four losses on Full also gave +1.20 points (−0.18 to +2.60). On the 111 unfamiliar contours, Coupled recovered 33 graphs and four full programs against 30 and three.
- **Role supervision.** Relative to Shuffled, Coupled gained 75 and lost eight complete sets of roles (+13.40 points, +9.24 to +17.84). Full gained 12 and lost one (+2.20 points, +0.93 to +3.67). The graph difference was +0.80 points (−1.93 to +3.51). This contrast measures the value of image-aligned supervision within geometric options. Separate also receives aligned supervision.
- **The same learned heads.** Relative to Off, Coupled gained seven graphs and lost six. The exact discrete contour changed more, with 13 gains and three losses (+2.00 points, +0.38 to +3.88). On 31 designs the named graph changed. Among those, the number of correct anonymous graphs increased from seven to eight while full programs fell from one to zero. One more full program on the other 469 designs left the total unchanged. [Named graph partitions](../reports/contract_changes.csv) allow the same graph to have different sewing addresses.
- **Unfamiliar graphs.** Of the 36 graph errors, 34 had the wrong number of panels or stitches. The other two had the right totals and wrong connections. On this stratum switching on the compatibility term changed six named graphs, lost one correct anonymous graph and fixed none. Neither [registered decision](../reports/contract_gate.csv) supports repeating this model. These development comparisons share the same designs and fit seed. The contour result is exploratory.

![Role coupling and the privileged ranking intervention](../paper/edge_roles.svg)

## What if each endpoint's most probable role were right?

The [diagnostic](contract-rank.md) replayed all 500 autonomous Coupled proposals and grades. It then used the reference to find every misclassified active endpoint. Correct swapped the probability of the predicted role with that of the reference role, preserving entropy at each address. Wrong swapped the same winner with the highest-scoring other incorrect role. It also uses references to identify the locations and exclude the correct answer. These interventions disclose which addresses were misclassified. They can move different amounts of probability and provide no deployable performance estimate.

The distribution covered all 28,532 reference endpoints. It ranked the right role first on 24,299 endpoints, on both ends of 11,400 of 14,266 seams, and everywhere on 106 designs. On the 42 novel graphs those counts were 3,411 of 4,388 endpoints, 1,535 of 2,194 seams, and zero designs. No corrected site had a tie between the winner and target. The assignment of roles at a named address is conditional on its use. The plan can omit it entirely. Conversely the allowed joint vectors can override a local prediction, and graph scoring can match a different naming.

| Images | Intervention | Both totals | Graph | Order | Roles | Full |
|---|---|---:|---:|---:|---:|---:|
| All 500 | Original | 331 | 321 | 308 | 204 | 116 |
| All 500 | Correct | 336 | 326 | 313 | 284 | 130 |
| All 500 | Wrong | 341 | 330 | 315 | 203 | 121 |
| Novel 42 | Original | 8 | 6 | 5 | 0 | 0 |
| Novel 42 | Correct | 9 | 7 | 5 | 4 | 1 |
| Novel 42 | Wrong | 10 | 8 | 6 | 0 | 0 |

[Endpoint counts](../reports/rank_probe_counts.csv) · [Paired recoveries](../reports/rank_probe_changes.csv) · [Audit code](../experiments/structure/probe_contract_rank.py)

Correct recovered 81 complete sets of directed operations and lost one. The original already had the right graph in 72 of those 81 gains. Of 14 full numerical gains, 12 also had the right graph initially. Although the correct role now ranked first at each target edge, the decoder still had to select the right edges, use allowed operation vectors and predict the numerical amounts.

For novel graphs Correct fixed two graph errors and created one. All seven correct graphs were also correct under Wrong. This fails the registered test for structural repair. The intervention recovered four complete directed programs there, three on originally correct graphs. The one new complete numerical result used reference information. Neither intervention enters the autonomous comparison.

**Decision.** Stop using a more confident local role prediction as the proposed remedy for missing structure. Keep operation evidence for predicting commands. The next structural question is which parts and joins should exist before predicting how their lengths must relate. With the current score an added stitch group pays a nonpositive compatibility term, while omitting a group incurs zero compatibility cost. Correcting the role alone need not supply the evidence to insert a missing piece. This mechanism is a limitation of this particular score. It does not exclude joint prediction with a different representation.

## Reproduction

Use the [server environment and paths](heldout-choice-replay.md#commands-on-the-research-server) with the archived Typed fits, plans, grades and training catalog specified by the evaluator. The six positional arguments below include the separate paired archive. For new output directories run each stage first with `--first` then without it, omitting `--published`. Existing model receipts check stored weights. To retrain from initialization use a fresh private output directory with the original inputs. Recheck stored outputs with

```bash
s=experiments/structure
"${cpu[@]}" "$s/edge_contracts.py" "${args[@]}" --first
"${cpu[@]}" "$s/edge_contracts.py" "${args[@]}"
"${cpu[@]}" "$s/evaluate_edge_contracts.py" "${args[@]}" execute --published
"${cpu[@]}" "$s/evaluate_edge_contracts.py" "${args[@]}" grade --refs "$refs" --published
"${cpu[@]}" "$s/probe_contract_rank.py" "${args[@]}" "$refs" --published
```

For these paths `args` contains features, training data, serial fit, plain fit, output root and paired archive. Only the last two stages read reference declarations. Run `python -B -m experiments.structure.plot_edge_contracts` from the repository root to regenerate the plot.

Training, generation, independent grading and intervention receipt prefixes were `4b647248`, `c7b99ee4`, `7f4a2cbe` and `60e7acee`. The [round-trip tests](../tests/test_probe_contract_rank.py) check both donor directions, loop and external links, the two ordering bits and all seven operation labels.
