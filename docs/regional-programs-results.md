# Regional inputs recover more graphs but leave gaps at the sewing edges

[Protocol](regional-programs.md) · [Fit](../scripts/train_regional_programs.py) · [Decode](../scripts/decode_regional_programs.py) · [Grade](../scripts/grade_regional_programs.py) · [Tests](../tests/test_regional_programs.py)

All three new generators returned a plan for every development input. **None of the promotion criteria passed.** In particular, the 16 extra graphs for Typed relative to its projected predecessor did not translate into more complete programs. The independent instruction check uses reference receiver lengths and a 3 mm tolerance after checking the kind and direction.

## Generation from a render

| Model | Both counts | Graph | Oriented | Signed contour | Correct instructions / matched | Complete addresses | Complete programs | Novel graph / 42 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Projected Typed | 319 | 308 | 296 | 180 | 8,146 / 9,695 | 130 | 72 | 5 |
| Regional Typed | 332 | 324 | 313 | 188 | 8,375 / 9,988 | 146 | 71 | 3 |
| Regional Marginal | 336 | 329 | 315 | 187 | 8,142 / 10,006 | 149 | 69 | 6 |
| Regional Shuffled | 334 | 326 | 316 | 196 | 8,149 / 10,057 | 155 | 62 | 4 |

[Counts and failure types](../reports/regional_scores.csv) · [Paired differences](../reports/regional_effects.csv). The denominator is 500 images except where specified. The graph check allows renaming, while instruction recovery here requires complete matching at the specified panel names and edge indices. Correct instruction counts alone ignore missing stitches. The development references contain 14,266 stitches.

Regional Typed gained 46 graphs and lost 30 relative to projected Typed. The effect was +3.2 percentage points, with a 95% interval of −0.20 to +6.65 points resampling the 325 signed contour groups. Its graph differences against the matched Marginal and Shuffled models were −1.0 and −0.4 points. It gained 12 complete programs and lost three against Shuffled (+1.8 points, grouped interval +0.20 to +3.62), but gained six and lost four against Marginal (+0.4, −0.81 to +1.67). This is a single fit per condition on the development set.

Among the 324 correct graphs of Regional Typed, 178 lacked complete named stitch correspondence and another 75 had at least one instruction wrong. The other 71 passed. On 111 unfamiliar contours it recovered 35 graphs and two whole programs. On the 42 novel graphs it gained two and lost four against projected Typed. One recovery was missing from all nine previous plans. None of the three graph-correct outputs had all named stitches in place. We [check the role of cyclic indexing and free-edge subdivision separately](ordered-instructions.md).

## Hold the original predicted stitches fixed

All readers below used the original 9,695 matched stitches on the same projected Typed drawings. The two image streams were displaced by half of the bank independently. These mismatched inputs measure sensitivity to a stream. They can also create unrealistic combinations of evidence.

| Instruction reader | Correct stitches | Complete programs / 500 |
|---|---:|---:|
| Original Typed | 8,146 | 72 |
| Training mode | 7,931 | 66 |
| Regional Typed | 8,147 | 70 |
| Pixel grid displaced | 8,077 | 69 |
| Regions displaced | 7,931 | 63 |
| Both displaced | 7,822 | 63 |

[Fixed-address results](../reports/regional_readers.csv). Displacing regions cost 216 local hits and displacing pixel statistics cost 70. Yet intact regional inputs added only one correct instruction over the original reader in aggregate and lost two complete programs without gains. Keep the original reader.

## Original mistakes as supplied alternatives

On the [192 errors of the projected model](realized-graph-errors-results.md), the regional model ranked the supplied reference higher than the projected model’s actual wrong graph 81 times. A shifted image did so 75 times. Among the 67 errors with a matching counterpart, the correct assignment scored higher than swapping in 81.92% of comparisons, versus 44.78% after rotation. Both images separately preferred their correct reference in 34.28%, versus 4.48% for the original model. Conditioning on the original model's own errors disadvantages that model. [These scores](../reports/regional_confusions.csv) are separate from blind generation.

## Inputs and implementation

In [Cao et al., Section 4.1](https://arxiv.org/pdf/2601.17740#page=6), patch and semantic features both condition sewing pattern generation. Our implementation uses different features and a separate test for command recovery. A frozen Qwen3-VL tower supplies four regional averages. A second input records darkness, contrast and unsigned gradients on a 12 by 12 grid from the same render. The two paths share no weights with each other. Each quadrant uses the same learned linear map. The responses combine before structural prediction. The render digests must agree block by block.

All three models started from the same 1,713,822 parameters, seed 1212, with identical batch order for 18 epochs. Each learner saw 10,000 images, 181,942 nonempty stitch bundles and 301,662 stitches. The 4,350 logits map to 3,050 structural options. Typed observes the true local operation vector. Shuffled sees the same frequency of each vector in each structural option but 33,340 training assignments changed. Marginal uses only the structural loss and reads the modal operations from training. Comparisons to the original 1,440-channel projection change the inputs and first layer together. Comparisons among the new models have matching architectures and budgets.

The decoder chooses panel slots, sewn positions, partners and instructions. The training vocabulary limits the available local choices. Novelty in this study means absence of a sewing multigraph in training. It does not establish coverage outside the component library. We retain every input in the denominator. The fixed-address experiment reuses a previously generated plan from the same image. The graph-confusion analysis uses reference alternatives for diagnosis only.

## Reproduction

Use the [original shell variables and single-thread settings](typed-links-results.md#replay) after the [actual-error study](realized-graph-errors-results.md). The folders for the cell descriptors and raw tower descriptors must correspond to the features in `d`. These are private, precomputed features. In a fresh experiment, fit the 128-image pilot, fit the three full classifiers, decode the same pilot and full evaluation sets, then grade.

```bash
vis="$HOME/sim_outputs/visual_a15c70a"
tower="$vis/frozen_e127656/features"
cells="$vis/features"
twice scripts/train_regional_programs.py "${d[@]}" "$paired" "$star" "$tower" "$cells"
twice scripts/decode_regional_programs.py "${d[@]}" "$star" "$tower" "$cells"
twice scripts/grade_regional_programs.py "$star" "$paired" "$refs"
```

The training stage checks declared labels and the original schedule. The decode script pins the archived fit digest. For a new baseline with different weights or different serialized checkpoint bytes, establish the cause of drift and record a separate fit identity. The following commands verify the archived fit by recomputing predictions and grades from the stored weights.

```bash
nice -n19 "$py" -B scripts/decode_regional_programs.py "${d[@]}" "$star" "$tower" "$cells" --replay
nice -n19 "$py" -B scripts/grade_regional_programs.py "$star" "$paired" "$refs" --published
```
