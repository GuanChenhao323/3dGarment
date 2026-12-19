# More length passes, fewer recovered programs

[Decision fixed before training](material-choice.md) · [All 500 outcomes](../reports/mchoice_scores.csv) · [Gains and losses](../reports/mchoice_pairs.csv) · [Grouped intervals](../reports/mchoice_clusters.csv) · [Initial commands and shapes](../reports/mchoice_commands.csv)

## Decision

Keep Free as the development control. The new probability-based choice, Declared, verified five more designs. It lost four joint successes, recovered fewer complete correspondences and reduced both shape and stitch fidelity. It also increased cutting failures. These outcomes fail the predeclared adoption criteria. The comparison is on reused development images, independent of the reserved 2,000-image test.

## What differs across the four outputs

Each arm starts with the same image-generated Joint plan, Free edge vectors, curve controls and placement. The mapping to a reference pattern is recomputed independently for each closed drawing and checked again after projection. All 500 attempts in every arm produced a valid drawing, instruction sequence and solver output. Each arm made 13,992 stitch requests against 14,266 references. Identical commands on identical proposals share one solve.

- **Free** uses the existing Separate operation and amount predictors.
- **Median** chooses the most likely role, then the median inverse multiplier conditional on that direction.
- **Declared** maximizes predicted acceptance at 3 mm using the same distribution as Median. It sees program declarations only in training.
- **Measured** uses the same decision as Declared and trains on labels obtained from geometry.

The two fits used identical initialization, 31,522 parameters per readout, 10,000 training designs, 18 passes, 301,662 stitches per pass, and identical batch order hashes. Training uses the correct anonymous action sequence. Inference uses the generated plan. No model receives the correct plan, declaration or target drawing at inference. The count of parameters includes both biases of the shared network. The frozen backbone and vector head are common. The comparison with Free is an ablation under an archived planner. It is separate from the end-to-end 8B generator comparison.

| Method | Complete | T2 | Complete and T2 | Verified | Joint | Cutting failures | Panel IoU | Stitch F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Free | 184 | 181 | 118 | 115 | 60 | 80 | .740994 | .769419 |
| Median | 184 | 179 | 119 | 116 | 61 | 82 | .741053 | .765218 |
| Measured | 183 | 208 | 121 | 117 | 54 | 83 | .736279 | .765112 |
| Declared | 181 | 216 | 124 | 120 | 56 | 82 | .735151 | .763252 |

T2 permits a partial match and applies an equality fallback to unmatched generated stitches. Verification requires a complete assignment, T2, cutting compliance, directed checks and a stable rematch. Joint further requires the correct instruction set and compliance with the generated program.

## Where the T2 difference comes from

Declared gains 37 and loses two T2 passes against Free. Of the net 35 passes, six come from T2 with a complete initial assignment and **29 from T2 without one**. These are differences of totals. Some designs change their matching status. Of the 175 complete in both arms, six gain verification and one loses it. Joint gains one and loses five. None of the six newly complete or nine newly incomplete drawings changes verification status. See the [paired assignment transitions](../reports/mchoice_overlap.csv).

The T2 difference is +7.0 percentage points (95% contour bootstrap interval +4.58 to +9.57). Verification differs by +1.0 point (−0.20 to +2.27), and joint success by −0.8 points (−1.84 to 0.00). We resampled 325 signed contour groups, 10,000 draws with seed 1212. The results describe one training seed. Against Measured, Declared gains three verified designs and loses none. The corresponding 95% interval spans 0.00 to +1.40 points. On the 111 training-unseen signed contours all four verify seven designs. Joint successes are four for Free and Median, three for Measured and Declared.

## Which commands changed

Declared requests 1,404 gathers against Free's 2,477. Across 13,992 commands it adds 233, removes 1,306, reverses four and otherwise changes 1,167 amounts. Looking only at independent rematches, the number of correct gather instructions falls from 279 to 232 across the 2,592 target gathers. The [fixed-address check](material-stages-results.md) removes changes in matching from this comparison. It identifies a loss in correctly located gathers even among commands to which the model assigned high gather probability.

![Same distribution under two choices, and count-preserving alternatives](../paper/material_stages.svg)

The projected length gain partly reflects the decision to issue fewer gathers. Some targets allow equal lengths even though the construction instruction reserves ease for future edits. A length-only objective gives no credit for retaining that permission. In addition, the probability of gathering gets divided among many ratios. An equality command can win against a much larger but dispersed gather probability. Keeping the number of gathers unchanged did not recover the sites. Future choices must be evaluated for preservation of role, donor and amount as well as realized lengths.

## Reproduction

Use the same private inputs as the [assignment experiments](orbit-results.md). In order, the first five arguments below are frozen image features, the anonymous data directory containing the training labels, the serial model directory, the plain decoder fit and the pair readout directory. The next two are the **full fit directories** for Receiver and the original vector model. The last is the Joint experiment root. The paired evaluation directory and its validation reference file are only passed to the grader.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PWD/scripts:$PWD"
umask 077
common=("$features" "$anonymous" "$serial" "$plain" "$relations")
render=("${common[@]}" "$receiver/full" "$vectors/full" "$root")
nice -n19 "$py" -B scripts/train_material_choice.py "${common[@]}" "$root" --small
nice -n19 "$py" -B scripts/train_material_choice.py "${common[@]}" "$root"
for flag in --first ""; do
  nice -n19 "$py" -B scripts/draw_material_choice.py "${render[@]}" ${flag}
done
for flag in --first ""; do
  nice -n19 "$py" -B scripts/grade_material_choice.py "$root" "$paired" "$refs" ${flag}
done
```

On existing runs use `draw_material_choice.py` with `--published` to regenerate all 500 designs from the sealed weights. Use `grade_material_choice.py` with `--published` to check the source hashes, reconstruct each decision from the stored probabilities, verify the original Free records and regenerate all aggregate tables from sealed scores. Its separate `--recompute` option repeats the independent scoring. The first 16 include a fresh Free score. Elsewhere exact Free drawings, commands and solutions use their prior archived scores. Identical commands from the same generated proposal share a single solved output per garment. The [fixed-address and count diagnostics](material-stages-results.md#reproduction) have separate receipts.

The pilot/full training receipts start with `b555e792` and `0718b763`. Drawing receipts start with `2e9688d3` and `26dcb9b9`. Grading receipts start with `2664d153` and `c9580841`. The full drawing replay reproduced the original generation receipt. A separate publication check reconstructed all decisions and five tables from the sealed records.
