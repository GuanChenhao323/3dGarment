# Can a reader recover a predicted gather from the panel outlines?

[PatternGSL](https://arxiv.org/pdf/2606.24564#page=4) encodes the source and destination panel and edge of a stitch. [SewFusion](https://arxiv.org/pdf/2609.23548#page=3) predicts discrete topology and conditions continuous panel geometry on that prediction. Our experiment holds the generated connections fixed and asks what happens to the numerical sewing requests as the drawing is constructed. The controls below are interventions on our own model. They are not implementations of those systems.

## Two starting drawings from one prediction

We reuse the [width-eight role experiment](role-amount.md) at development ranks 113–500. The model predicts an anonymous contour plan, stitches and free edge vectors from each image. It also predicts gather roles and amounts. The same vectors give two starting drawings.

- **Free** closes the panel boundaries without using the predicted sewing requests.
- **Closed** uses the original predicted requests during closure. It already contains the effects of those requests before the final solver runs.

The [reader](../scripts/read_closed_amounts.py) applies the [length heuristic](paired-amounts.md), the model's types and directions with remeasured values, and the original predicted instructions to each drawing. The labels in this experiment come from the network. They include equality and gathers. The independent references also include ease. The final solver is the [same protected solver as the role study](../scripts/free_pair_readout.py), with the same 10 mm L1 movement cap measured from each respective starting drawing. We additionally use the archived all-equal projection on Free. Free and Closed have different starting coordinates. We only compare execution policies at fixed coordinates within a stage.

Each arm retains all 388 images, including 17 rejected generations. No new model was trained. Closed is a diagnostic for information already written into the outlines. It cannot serve as an independent geometry-only generator.

## Three ways to count

1. **Recovering the model's own request.** The predicted stitch index stays fixed. For predicted gather ratio p, read ratio r and the same free donor length D, a hit requires the same donor and D |1/p − 1/r| ≤ 3 mm. This check needs no reference match. It can reward the accurate recovery of an incorrect prediction.
2. **Recovering a reference instruction.** We [pin the free drawing's independent assignment](../scripts/stratify_closed_amounts.py) and reapply each proposed instruction to the same reference receiver. We require the correct type, side and amount within 3 mm. Missing addresses receive no credit. The pinned columns isolate instruction changes from correspondence changes.
3. **Verifying a design.** We use each drawing's own independent initial correspondence and require complete matching, T2, valid cuts, directed success and stable rematching after projection. Joint requires verification and full instruction recovery on that same assignment. This uses the original independent grader, with no change to the main T2 test.

## Measurement after closure recovers the model's own values

The model predicts [1,706 gathers](../reports/paired_amount_readback.csv). The length rule calls 3,506 gathers across all free stitch pairs and 1,690 on Closed. The same donor is found on 1,438 of the original requests before closure and 1,647 after closure. The number also within 3 mm rises from 142 to 1,598 (8.3% to 93.7%). If the model supplies the types and donors, the number rises from 225 to 1,651. The [paired count of directly readable requests](../reports/paired_amount_vector_effects.csv) increases on 244 designs and decreases on none. This result measures how much of the requested amount gets encoded in the drawing.

With [the same free reference assignments](../reports/paired_amount_groups.csv), measuring lengths recovers 52 reference gathers with ratios other than 1.1 before closure and 85 after it. The model's own predictions recover 87. There are 1,930 such reference gathers across the 388 designs, including missing matches. Measuring the closed shape can reconstruct most predicted requests while still missing most of the independent requirements.

![Reading back the predicted amount and verifying the design](../paper/closed_readout.svg)

## Independent outcomes

The [whole-design tables](../reports/paired_amount_vectors.csv) use fresh matching for each starting drawing. The **Equal** row reuses the [original projection](../reports/role_amount_scores.csv) on Free. **Remeasure** keeps the predicted type and donor and reads the ratio on the drawing. **Predicted** uses the model's numbers. The [1.1 control](../scripts/probe_free_constant.py) fixes the amount on every predicted gather on Free, retaining the model's role and donor decisions. It uses no reference strata during inference. Unchanged requests reuse the archived solve.

| Drawing | Requests | Complete matches | T2 | Verified | Joint | IoU | Pair F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| Free | Equal | 122 | 78 | 42 | 22 | .667344 | .677918 |
| Free | Lengths only | 122 | 0 | 0 | 0 | .671548 | .675787 |
| Free | Remeasure | 122 | 79 | 45 | 26 | .669961 | .678654 |
| Free | Fixed 1.1 | 122 | 93 | 58 | 35 | .667575 | .678318 |
| Free | Predicted | 122 | 94 | 59 | 36 | .668786 | .672406 |
| Closed | Lengths only | 120 | 124 | 73 | 27 | .664872 | .672798 |
| Closed | Remeasure | 120 | 126 | 75 | 41 | .664902 | .672362 |
| Closed | Predicted | 120 | 126 | 75 | 41 | .664795 | .671297 |

On Free, using predicted amounts [gains 14 verified designs and loses none](../reports/paired_amount_group_effects.csv) against Remeasure (+3.61 percentage points, paired 95% interval 1.80 to 5.41). Mean panel IoU falls by .001175 and stitch F1 by .006248. The number of directed residuals above 3 mm increases from 1,122 to 1,153, including 46 newly broken requirements compared with 19 for Remeasure. More whole-design passes can coincide with more local errors. On Closed the verified and joint success sets are identical for the two methods.

Thirteen of the 14 additional passes on Free come from 30 designs whose only gather ratio is 1.1. Among the 238 with any other ratio, predicted amounts raise the number of correct nonmodal requests from 41 to 87, improving 36 designs and worsening 16. Only one more design verifies. On 76 unseen target graphs the Free drawing has zero complete matches, so no final solver in this comparison can verify a design on that subset.

## A fixed ratio accounts for most of the whole-design gain

The [fixed 1.1 control](../reports/paired_amount_constant.csv) changes 1,608 predictions on 235 designs. It verifies 58 designs. Predicted verifies the same 58 and one additional design from the group containing nonmodal gathers. The [paired difference](../reports/paired_amount_constant_effects.csv) is +0.26 percentage points (95% design bootstrap interval 0 to +0.77, exact paired p = 1). Both verify 17 of the 30 designs with only 1.1 gathers. Both verify 39 designs with an exact graph. The data provide little support for a whole-design benefit from continuous ratio prediction on top of the model's role predictions.

Predicted does improve local agreement relative to 1.1. It recovers 87 of the 1,930 nonmodal reference gathers versus 12, with a higher count on 40 designs and a lower count on three. Over the 6,320 matched stitches it leaves 1,153 directed residuals above 3 mm versus 1,233. The mean change is −0.206 violations per input (95% interval −0.332 to −0.072). Compared with the constant control, mean IoU changes by +.001211 and stitch F1 by −.005912. The apparent improvement depends on the comparator, the outcome and the time at which the drawing is read.

We will carry the fixed-ratio control into the paired 8B analysis. It needs the model's predicted role and donor, so equality and the independent geometry generator remain necessary. These exploratory comparisons share a repeatedly inspected development set and cannot replace the held-out test.

## Replay

Begin with the [role experiment](role-amount.md#replay) and its existing private outputs Z. Set M to a fresh directory under the server home. The two readouts preserve ranks and sample identity, validate the earlier predictions and replay both original outcomes. The final split uses the same original training graph inventory. Unseen graphs do not establish that the design lies outside the component library.

```bash
set -euo pipefail
export PYTHONPATH="$PWD:$PWD/scripts:$HOME/GarmentCode:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for stage in first all; do
    flags=()
    if [[ $stage == first ]]; then flags+=(--first); fi
    common=("$PAIR" "$REF" "$Z/draw" "$Z/graded" "$M/control")
    nice -n19 "$PY" -B scripts/read_closed_amounts.py "${common[@]}" "${flags[@]}"
    nice -n19 "$PY" -B scripts/stratify_closed_amounts.py "${common[@]}" "$M/groups" "${flags[@]}"
done
for stage in first all; do
    flags=()
    if [[ $stage == first ]]; then flags+=(--first); fi
    nice -n19 "$PY" -B scripts/probe_free_constant.py "$PAIR" "$REF" "$Z/draw" "$M/control" "$M/groups" "$M/constant" --workers 2 "${flags[@]}"
done
cmp "$M/constant/all/scores.csv" reports/paired_amount_constant.csv
cmp "$M/constant/all/contrasts.csv" reports/paired_amount_constant_effects.csv
cmp "$M/control/all/scores.csv" reports/paired_amount_vectors.csv
cmp "$M/control/all/pairs.csv" reports/paired_amount_vector_effects.csv
cmp "$M/control/all/readback.csv" reports/paired_amount_readback.csv
cmp "$M/groups/all/strata.csv" reports/paired_amount_groups.csv
cmp "$M/groups/all/contrasts.csv" reports/paired_amount_group_effects.csv
"$PY" -B -m pytest -q -p no:cacheprovider tests/test_{read_generated_amounts,paired_vector_tables}.py
```

## Extension to the paired image decoder

This secondary comparison holds the program adapter's generated drawings, pairings, predicted roles, sides and ease caps fixed. [The intervention](../scripts/check_paired_constant.py) substitutes 1.1 on each predicted gather. It checks that the original measurements and two controls that remeasure gathers are unchanged. Rejections are retained. Designs with no change use their saved grade. The [CPU queue](../scripts/run_paired_constant.sh) waits for the [paired readout](paired-amounts.md#replay) to release its lock. The original image generation queues stay unchanged. The smoke run is an interface test only.

```bash
"$PY" -B scripts/check_paired_constant.py "$Trial/pred" "$REF" "$Read/pilot" "$Read/constant_pilot" --first --smoke
mkdir -p "$Constant"
bash scripts/run_paired_constant.sh "$PY" "$Validation" "$REF" "$Live" "$Constant" "$(git rev-parse HEAD)" >"$Constant/run.log" 2>&1
```
