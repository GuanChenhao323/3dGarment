# Can the image predict how many panels and stitches to draw?

The [gather substitution study](measured-distribution.md#privileged-joint-projection) left 355 valid drawings without complete correspondence. This study first checks which of those drawings could support a one-to-one assignment. It then changes the generator to test whether advance estimates of both counts help. All results are exploratory on the same 500 development designs.

## Which drawings could be reassigned?

The [structural audit](../reports/incomplete_structure_500.csv) keeps the original four failures, 355 incomplete drawings and 141 complete drawings. Of the 141, 66 verified after supplying privileged gather declarations. Complete correspondence uses geometric assignment of panels and then edges, followed by unordered stitch pairs. It does not require cyclic order or flip agreement. Seven of the 141, including one of the 66, fail both oriented tests below.

| First applicable test among incomplete drawings | Designs |
|---|---:|
| Unequal stitch counts and unequal panel counts | 216 |
| Unequal stitch counts, equal panel counts, different simple panel graphs | 29 |
| Unequal stitch counts, equal panel counts, isomorphic simple panel graphs | 19 |
| Equal stitch counts, incompatible multigraphs on participating panels | 11 |
| Compatible multigraphs only | 2 |
| Oriented match with original boundaries | 37 |
| Oriented match only after merging consecutive unstitched edges | 41 |
| Total | 355 |

The first three rows include 174 drawings with too few stitches and 90 with too many. In the CSV, `missing` and `extra` refer to stitches. The suffix `panels` indicates unequal panel counts in either direction. Simple graphs drop loops and multiplicities and include isolated panels. Multigraphs keep loops and multiplicities and exclude isolated panels. A one-to-one reassignment preserving panel incidence is impossible for the first 275 drawings. Among 104 incomplete drawings on unseen topologies, 90 differ in stitch count and five more fail the multigraph test.

An oriented match preserves cyclic successor, stitch partner and flip. We first test the full edge sequence. Where that fails we allow consecutive free edges to count as one run, including across the boundary origin. This leaves all coordinates unchanged. For the 78 aligned cases we enumerate compatible component maps under the applicable test. We minimize the sum of symmetric Chamfer distances over sewn edges, sampled at 16 parameter values relative to their panel centroids, then transfer the reference declarations.

Three questions give different numbers.

* **Does any admissible mapping work?** Under the 10 mm whole-curve L1 motion budget and 3 mm seam tolerance, 54 drawings fail even individual length intervals for every mapping. Three more fail the joint constraints. For 21 there is a feasible solution, and all 21 minimum-radius witnesses pass the cut checks. Sewn chords keep their direction, and unstitched straight edges can turn. This bound applies only to these mappings and degrees of freedom. All eight aligned, incomplete drawings on unseen structures fail individual intervals.
* **Can geometry select such a mapping?** The minimum-cost assignment gives 20 feasible cases. Fourteen of the 78 cases had multiple component choices.
* **Did the existing projections already pass under those addresses?** Across 1,820 readdressed stitches, the original drawings, equality projection and program median projection have 1,343, 470 and 454 violations. Respectively 1, 20 and 20 drawings pass all transferred length and cut checks. Equal totals need not denote identical drawings.

All three require reference structure. No diagnostic passes are added to the original score.

## Count intervention

Use the same frozen image generator and greedy legal mask for all arms. Train two residual next-event heads from the same zero final layer initialization, example orders and optimizer schedule for 18 epochs on 10,000 training designs. Each sees the 96-dimensional forward state and two counters. Only tokens strictly before the current action contribute. Closing a stitch leaves the cumulative number of openings unchanged.

| Arm | Inputs to the counters |
|---|---|
| plain | Original model without a residual head |
| prefix | Panel separators and stitch openings so far |
| forecast | Predicted totals minus counts so far |
| shifted | Same remaining-count head with predicted totals rolled by one design, wrapping around |
| true_counts | Same head supplied with the two reference totals after sealing all blind generations |

The remaining-count head learns from training totals. At inference each negative remainder saturates at zero. The counters steer logits and never force a token. The original 320-action limit remains. The image classifier uses two cross-entropies on the number of panel separators (panels minus one) and stitch openings. Its two marginal modes may give a combination absent from training. Forecasting requires additional training and parameters beyond the matched residual heads. The shifted control has exactly the same prediction cost and distribution of input count pairs as the forecast arm.

The zero-residual decoder must reproduce the original action logs for all 500 images. Before the diagnostic runs, the blind manifest binds paths, counts and drawings for all three additional blind arms. We score plan accuracy separately from output accuracy. The `plan_*` columns apply only where `guided=1`. The `both` column checks both counts on generated drawings. The `collapsed` score includes exact matches. Failures contribute zero to complete correspondence, IoU and F1. The unseen subset consists of 111 designs whose reference topologies were absent from the training inventory. It does not establish coverage outside the source component library.

## Reproduction

Use the environment, Bash arrays and private study paths defined in [the measured supervision study](measured-distribution.md#reproduction). Finish the privileged projection first. Run from the repository root with new output folders inside the home directory. Keep drawings, checkpoints and per-design records private.

```bash
set -e
dest="$j/counts"
for flag in --first ""; do
  "${py[@]}" scripts/audit_incomplete_structure.py "$PAIR" "$REF" "${inputs[@]}" "$j/privileged" "$dest/audit" $flag
done
for part in pilot full; do
  flag=""
  if [[ "$part" == pilot ]]; then flag=--small; fi
  "${py[@]}" scripts/train_remaining_counts.py "${base[@]}" "$dest/fit/$part" $flag
  args=("${base[@]}" "$d/plain_pred" "$dest/fit/$part" "$dest/decode/$part")
  "${py[@]}" scripts/predict_remaining_counts.py "${args[@]}"
  "${py[@]}" scripts/predict_remaining_counts.py "${args[@]}" --reference "$PAIR" "$REF"
  "${py[@]}" scripts/score_remaining_counts.py "$PAIR" "$REF" "$d/plain_pred" "$d/plain_score" "$dest/decode/$part" "$dest/score/$part" $flag
done
```

The pilot trains the added modules for two epochs on the first 128 examples and scores eight designs. It reuses the full frozen model. The paired tables use 10,000 bootstrap resamples of designs and two-sided sign tests on untied outcomes. Intervals are descriptive and unadjusted for multiple comparisons. The 2,000-input test remains untouched.
