# Joint supervision changes which pairs the generator chooses

[Protocol](typed-links.md) · [Matched training](../scripts/train_typed_links.py) · [Blind generation](../scripts/plan_typed_links.py) · [Independent scoring](../scripts/grade_typed_links.py)

An image might tell us how much material belongs at a seam even when its endpoints are predictable from the other panels. We tested whether preserving these local differences in the training classes helps the model choose a compatible set of panels and partners.

## What is controlled

The structural vocabulary has 3,050 options. Splitting seam bundles by their operation vectors raises the number of output logits to 4,350 for each of the three new image heads. Of 181,942 nonempty training bundle occurrences, 86,395 have more than one observed operation vector for the same local structure. These occurrences cover 124,266 of the 301,662 training stitches. The within-option shuffle changed 33,340 vectors. It preserves the number of examples of every label in every group. The direction bit in the reference pair is preserved separately from the donor of an instruction.

For an option b with operation vector r and logits z, the score sent to the exact cover solver is the log of the sum of exp(z[b,r]) over r. All three heads use that same aggregation. Marginal trains on that structural score. Typed additionally pays the negative log probability of the observed vector given b. Shuffled uses the same loss with shuffled vectors. Training uses the same initialization, minibatches and all 18 epochs. The archived Joint has fewer outputs. The difference between Typed and Joint therefore includes a change in parameter count.

## Structure recovered from one image

| Training | Correct panels | Correct stitches | Both counts | Multigraph | Oriented order | Signed contour | Novel multigraph / 42 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Joint |409|327|325|316|301|177|6|
| Marginal |413|337|336|325|308|179|8|
| Shuffled |403|325|324|314|303|180|6|
| Typed |403|320|319|308|296|180|5|

All rows have 500 valid plans. The first two columns count designs with the correct number of panels or stitches. The multigraph check preserves loops and repeated connections but allows relabeling of panels. Oriented order adds cyclic order and stitch flips. The signed contour check also includes unsewn edge subdivisions. It does not check the continuous coordinates.

Against Marginal, Typed recovered 14 graphs and lost 31. The paired difference is −3.4 percentage points (95% design interval −6.0 to −0.8, clustered by 325 signed reference graphs −6.18 to −0.79). Against Shuffled it gained 18 and lost 24 (−1.2 points, design −3.6 to +1.4, clustered −3.93 to +1.43). Both Typed and Marginal missed the graph on 11 designs despite getting both totals right. Aggregate counts do not identify which individual mistakes have the same cause.

On the 111 unseen contours, Typed recovered 29 multigraphs and five exact contours, against 35 and seven for Marginal. On the 42 novel multigraphs, Typed recovered four oriented orders and three complete signed contours. Both criteria for drawing new outlines failed. The matched comparison uses one training seed. [Two later repeats](typed-repeat-results.md) changed the sign in one fit and no longer support a consistent structural penalty. Resampling images or graphs cannot measure sensitivity to that seed. Keep the structural objective separate from instruction prediction in the next design.

[Scores](../reports/typed_scores.csv) · [Paired gains, losses and bootstrap intervals](../reports/typed_pairs.csv) · [Decision](../reports/typed_decision.csv)

## What the model learned about operations

On each Typed plan we looked up the most frequent training vector for the selected option. We compared this lookup to the image head using identical pairs, including endpoint order, with amounts estimated from the same training medians. For scoring alone we checked predicted panel names and edge indices against the reference endpoint pairs. This diagnostic ignores sewing flip and physical proximity. It is specific to the naming convention of this dataset and cannot certify a drawn garment.

| Reader on Typed plans | Matched addresses | Type and direction | Within 3 mm | Full request sets / 500 | Other gathers / 1,332 |
|---|---:|---:|---:|---:|---:|
| Training mode |9,695|8,847|7,931|66|160|
| Typed |9,695|9,096|8,146|72|158|

Of 14,266 target seams and 13,928 predictions, only 9,695 aligned by name and index. The image head recovered 281 instructions missed by the mode and lost 66. Among 130 designs with all addresses paired, eight gained a complete instruction set and two lost one. On the 42 novel graphs only one had all addresses paired and neither reader recovered its whole program. On gathers with ratios other than 1.1 there was no aggregate improvement. The result concerns availability and content of requests before execution. See the [independent fixed-drawing protocol](typed-transfer.md) for execution and rematching.

[All address counts](../reports/typed_address.csv). The Marginal internal class indices are unconstrained within a structural choice. Their diagnostic row does not represent a trained operation reader.

## Replay

Use the original private directories for the [projected image study](frozen-vision.md), the [Joint planner](conditional-links.md) and the paired validation references. The four arguments in d are projected image features, anonymous training data, serial fit and Plain fit. Set star to the Joint study root, with its original fit in the parent directory. The prediction and grading commands have separate inputs. Use one numerical thread. Run the loop only on a fresh study with upstream artifacts.

```bash
export PYTHONPATH="$PWD:$PWD/scripts:$HOME/GarmentCode"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
v="$HOME/sim_outputs/visual_a15c70a/frozen_e127656"
f="$v/project_6eb8869/full"
d=("$f/features" "$f/data" "$f/fit" "$v/plain_fb1ddfe/full/fit")
paired="$HOME/sim_outputs/stitch_program_0f9e492/paired"
refs="$HOME/sim_outputs/sft/freeze_v2_len/sft.val.jsonl"
star="$HOME/sim_outputs/anonymous_e786812/boundary_projected_99f89d8a/conditional_131e9c7c"
py="$HOME/venvs/sewable/bin/python"
twice() {
  nice -n19 "$py" -B "$@" --first && nice -n19 "$py" -B "$@"
}
twice scripts/train_typed_links.py "${d[@]}" "$paired" "$star"
twice scripts/plan_typed_links.py "${d[@]}" "$star"
twice scripts/grade_typed_links.py "$star" "$paired" "$refs"
nice -n19 "$py" -B scripts/grade_typed_links.py "$star" "$paired" "$refs" --published
```
