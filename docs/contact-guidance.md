# Can an image guide the choice of sewing graph?

The [count-diversity experiment](requests-and-coverage.md) found many additional ways to reach a target stitch count, but few of them joined the right panels. Here we predict how often different panels touch. The new search selects ten more compatible contact graphs among 388 development designs. It adds two independently verified garments under both early policies. **Exactly the same 41 designs recover the full reference program, execute every predicted instruction and pass independent verification before and after guidance.**

![Gained and lost designs on each check](../paper/contact_guidance.svg)

## What the model sees

[SewFusion](https://arxiv.org/abs/2609.23548) models discrete topology autoregressively and continuous panel geometry with flow matching. [Learning-based Seam Correspondence Reconstruction](https://arxiv.org/abs/2607.21213) estimates coarse connectivity and fine seam correspondence from supplied panels. We ask whether an image can guide the choice of connections *during free drawing*. Auxiliary predictions for controlling sequence generation have precedent in [FUDGE](https://aclanthology.org/2021.naacl-main.276/). Our auxiliary network reads only the image descriptor. The partially drawn graph determines which count values remain possible.

The [training code](../scripts/train_contact_counts.py) uses the frozen normalized 1,440-dimensional visual descriptors and their 10,000 anonymous training plans. Each plan supplies seven counts invariant to renaming the panels and rotating boundary starts.

- The number of stitches, number of panels with at least one sewn edge and number of self-seams.
- Four counts of distinct unordered pairs of different panels sharing at least one, two, three and four stitches.

All counts are nondecreasing during generation. The model uses a 256-unit hidden layer with layer normalization and SiLU. Each count has 161 possible bins. We initialize the output bias from its empirical training marginal with 0.1 pseudocount per bin. The loss averages categorical cross-entropy across the seven heads. We train for 18 epochs with the original minibatch order, seed 1212, AdamW and cosine decay from 0.003 to 0.0003. A separate 128-item, two-epoch pilot checked the pipeline. This adds training cost to a frozen generator. It does not satisfy the matched-training-budget condition of the main comparison.

## Search and controls

For each count, let p be the predicted distribution mixed with 2% of its training marginal q. For a partial drawing containing c occurrences we use the log ratio of the upper tails p(X ≥ c) and q(X ≥ c). On completion we use the log ratio of the masses at c. Each ratio in log space is clipped to [−4, 4]. The mean of these seven terms is added to the raw cumulative log probability. This is a ranking heuristic. Dependencies between counts preclude treating the mean as a joint log likelihood.

The [decoder](../scripts/contact_guided_search.py) tracks the panel owning each pending endpoint. A pointer closes one seam and removes that owner from the live list. A connection to the current panel increments the self-seam count. Other closures update how often the current panel has touched the selected partner. Passing a panel boundary clears only the current partner multiplicities and the current panel's participation bit. The decoder recomputes each completed graph independently and checks both the counts and score. It carries raw likelihood forward so a prefix does not collect the same bonus at each step. Beam width remains eight. Selection divides the final score by the number of actions.

We use the [original image plans](role-amount.md) at ranks 113–500. Zero guidance exactly reproduced the first eight baseline beams. The [blind pass](../scripts/draw_contact_counts.py) uses either all seven heads, the seam count alone with unit weight, or all heads from the image 194 positions away modulo 388. In the shifted control only the auxiliary prediction moves. The base generator always sees the correct image. No reference graph reaches the generator. The [structural grader](../scripts/score_contact_counts.py) reads references after the draw archive is sealed.

| Policy | Completed | Any compatible graph | Selected count correct | Selected graph compatible | Exact signed graph | Compatible on 76 unseen |
|---|---:|---:|---:|---:|---:|---:|
| Original | 371 | 206 | 193 | 179 | 112 | 3 |
| Seam count alone | 374 | 205 | 206 | 186 | 112 | 2 |
| Shifted guide | 366 | 198 | 187 | 172 | 110 | 1 |
| Full guide | 370 | 208 | 205 | 189 | 115 | 4 |

[Coverage](../reports/guided_contact_plans.csv) includes empty beams. Compatibility requires isomorphism of the sewn-panel multigraph, including loops and parallel seams. [Paired changes](../reports/guided_contact_contrasts.csv) give 12 gains and two losses against the original, six gains and three losses against count alone. The former two-sided exact sign test gives p = 0.0129, the latter p = 0.508. Both are exploratory, unadjusted comparisons on repeatedly used development data. The [auxiliary predictions](../reports/guided_contact_heads.csv) get the number of participating panels right 285 times versus 28 with displaced images. This counts panels without naming their partners.

## Does the improvement require guiding every prefix?

The [post hoc cross-check](../scripts/separate_count_guidance.py) uses the original and guided beams, scoring completed candidates with and without the terminal bonus. It reproduces both pre-existing selections. The [four selections](../reports/guided_contact_split.csv) give 179 correct graphs with neither change, 179 with only prefix pruning, 188 with only terminal scoring and 189 with both. The [paired differences](../reports/guided_contact_split_pairs.csv) show that rescoring the original candidates alone gains 11 and loses two. Guiding prefixes in addition gains one and loses none. Terminal scoring accounts for most of the net gain. The full guide finds a compatible graph somewhere in only six of the 76 unseen beams. Reranking alone cannot recover the remaining 70.

## Follow the actual drawings

The full guide selects a different action sequence on 77 images. [Terminal-only selection](../scripts/draw_terminal_counts.py) changes 59. Five terminal selections need new drawings beyond the already sealed original and guided drawings. For each selection we apply both equality and predicted rules during closure, and both policies after a common free closure. We retain all rejected generations. A verified result requires full initial matching, independent directed checks, T2, valid cuts and stable rematching. The [execution and recovery test](../scripts/grade_terminal_counts.py) additionally checks the model's own instructions on the final drawing and the type, donor and amount against the independent reference at every original address.

| Selection | Early equality verified | Early predicted verified | Late equality verified | Late predicted verified | Early predicted with full recovery and execution |
|---|---:|---:|---:|---:|---:|
| Original | 61 | 75 | 42 | 59 | 41 |
| Terminal | 62 | 76 | 41 | 58 | 41 |
| Full | 63 | 77 | 41 | 58 | 41 |

The [projection scores](../reports/guided_contact_scores.csv) and [paired outcomes](../reports/guided_contact_pairs.csv) show that early learned verification gains four and loses two (two-sided p = 0.688). Mean panel IoU changes from .6648 to .6681 and stitch F1 from .6713 to .6786. [Selected graph counts](../reports/guided_contact_choices.csv) and the [complete execution table](../reports/contact_selection_execution.csv) retain the unseen stratum, where early learned verification stays at one. The [verification changes](../reports/contact_selection_effects.csv) show no swaps in the strictest 41-design intersection.

The [per-design trace](../reports/contact_change_trace.csv) explains why the gain cannot be attributed to rule learning. Early equality gains and loses exactly the same designs as early prediction. Of 12 newly compatible graphs, four attain complete initial matching, three verify and none recover and execute the entire reference program. All three verified gains in this group are designs without a reference gather. Among the nine with a gather other than 1.1, only one attains complete initial matching.

For the full guide, early prediction versus early equality gains 18 verified garments on the 30 designs with only 1.1 gathers, gains two on the 238 designs with other gather ratios and loses six on the 120 without gathers. These numbers concern independent verification. They do not establish accurate continuous ratio prediction. Keep the frozen primary comparison. Treat terminal scoring as a secondary selection baseline. Increasing search effort for the same count signal has little support here. The larger open question is how a model identifies local seam addresses and material take-up on a novel arrangement.

## Replay

Use the server-only inputs from the [original contact-order experiment](role-amount.md#replay) and the [count search](requests-and-coverage.md#reproduce-from-server-only-archives). X/grade holds its prior comparison. Use a fresh private root Y. The original archived labels for "post", "fixed", "equal" and "learned" correspond to late equality, late prediction, early equality and early prediction.

```bash
set -euo pipefail
export PYTHONPATH="$PWD:$PWD/scripts:$HOME/GarmentCode"
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
run_stages() {
    nice -n19 "$PY" -B "$@" --first
    nice -n19 "$PY" -B "$@"
}
base=("${args[@]}" "$Rcv/full/fit" "$H/full" "$F/full")
run_stages scripts/train_contact_counts.py "${args[@]:0:4}" "$Y/fit"
run_stages scripts/draw_contact_counts.py "${base[@]}" "$W/fit" "$Z/draw" "$Y/fit" "$Y/draw"
common=("$PAIR" "$REF" "$Z/draw" "$Z/graded" "$Y/draw")
run_stages scripts/score_contact_counts.py "${common[@]}" "$Y/plans"
run_stages scripts/grade_contact_counts.py "${common[@]}" "$Y/plans" "$X/grade" "$Y/grades" --workers 2
run_stages scripts/separate_count_guidance.py "${args[@]:0:4}" "$Y/fit" "${common[@]}" "$Y/plans" "$Y/split"
run_stages scripts/draw_terminal_counts.py "${base[@]}" "$Y/draw" "$Z/draw" "$Y/fit" "$Y/terminal"
run_stages scripts/grade_terminal_counts.py "${common[@]}" "$Y/grades" "$Y/split" "$Y/terminal" "$Y/final"
"$PY" -B scripts/trace_contact_changes.py "$Y/final" "$Y/split" "$Y/trace"
"$PY" -B -m pytest -q -p no:cacheprovider tests/test_{contact_guided_search,contact_guidance_tables}.py
```

Only aggregate tables, the figure, tests and code are public. The design-level traces and all weights remain under the server home directory.
