# Anonymous seam fragments and screening by image evidence

This study asks how much of the gap between known panel lengths and generation from one image can be closed by combining partial sewing graphs. It uses the same 10,000 training and 500 validation images as the [serial](anonymous-pattern-study.md) and [parallel](parallel-panel-study.md) generators. We keep the 2,000 reserved inputs out of development. The pipeline has a retrieval prior over discrete topology. Its drawing head predicts continuous panel coordinates and curve types from the image and selected sequence. No training coordinates, panel names or program declarations are copied at inference. This experiment cannot establish coverage outside the garment component library.

## The interface between two fragments

In the serial representation a boundary edge can remain free, open a seam with a flip bit or point to the opening of an unfinished seam. A pointer counts back from the most recent live opening. A cut between two panels carries an ordered list of the open seam endpoints. At a join, the new suffix reads the list supplied by the new prefix. If the two lists have the same length, every pointer in the suffix remains in range. This follows by induction because opening and closing change the length by one, and free edges leave it unchanged. The suffix ends with zero live openings. This guarantees the consistency of the references. It gives no assurance about where the resulting edges lie or whether their lengths are appropriate.

We preserve each opener's flip and endpoint ordering in the neural input. For support checks and deduplication we drop the bit identifying which endpoint was first in the source stitch record. Round-trip tests reconstruct edge pairs and flips after this operation. A fixed-order witness must match the complete action stream in source panel order. The cyclic metric used for actual output evaluation also allows panel relabeling and cyclic shifts of each boundary, preserving successor direction and flips.

## What can be assembled?

The [support study](../reports/fragment_support_500.csv) indexes whole streams, proper prefixes, proper suffixes and individual panels. It looks up each target after sealing the training-image ranking. The index uses the image embedding of the causal layout model and cosine similarity. Ties follow training order. We also rotate the validation images by one place, with wraparound. The training set is unchanged.

| Support among 111 unseen graphs | Nearest 32 | Nearest 256 | All 10,000 |
|---|---:|---:|---:|
| Ordered edge counts, one intact donor | 10 | 15 | 23 |
| Ordered edge counts, up to two fragments | 38 | 76 | 94 |
| Ordered actions and compatible seam counts, up to two fragments | 11 | 34 | 63 |
| Same check with shifted images | 0 | 5 | 63 |
| Individual panels with compatible open counts, independently retrieved | 25 | 61 | 89 |

For exact prefix and suffix matches, the suffix's net change in live count already determines the required incoming count. Dropping the interface check leaves two-piece support unchanged. The same argument does not apply to an internal panel. The [small pilot](../reports/fragment_support_pilot_32.csv) uses 128 training patterns and defines novelty relative to that smaller collection.

## Actual image-only choices

We take the first 256 neighbours, deduplicate ordered action streams and form two pools. The intact pool contains up to 64 training graphs. The mixed pool starts with 16 intact graphs and reserves 48 slots for new ordered streams from different donors. Spare slots can be filled by further intact graphs. Each splice has at most 40 panels, at most 320 events including delimiters and at least one seam. Ordered novelty is weaker than cyclic novelty.

We compare two filters for deciding which new streams enter the pool.

1. **Donor rank** orders joins by the product of the one-based image ranks of their two source garments.
2. **Image likelihood** evaluates the proposed number of panels and every panel's edge count with the parallel program model. For a prefix with p panels and suffix with q panels, the candidate has n = p + q panels. Both sides use position embeddings computed at this new n. The filter sums the log probability of n and the per-panel conditional log probabilities. Prefix sums from the front and back let us score a join without constructing its geometry. We keep the 48 best distinct new streams, breaking ties at six decimal places by rank product, ranks and cut positions.

The frozen program serial model scores the selected action sequences by mean log probability per action, before grammar masking. It redraws the top choice and reads predicted relations in both supervision conditions. We also record the graph selected by the sum of log probabilities. Only the mean-score selection is rendered. Training support and list coverage are retrospective diagnostics. Neither determines which candidate is returned.

| Development outcome | Intact | Donor rank | Image likelihood |
|---|---:|---:|---:|
| Candidate graph matches, any of up to 64, out of 500 | 344 | 294 | 303 |
| First-choice graph matches, out of 500 | 136 | 138 | 141 |
| Candidate graph matches on 111 unseen | 0 | 1 | 3 |
| First-choice graph matches on 111 unseen | 0 | 0 | 1 |
| First choices outside training under cyclic equivalence, out of 500 | 0 | 12 | 39 |

[Donor rank](../reports/fragment_grade_500.csv) and [image likelihood](../reports/fragment_screen_500.csv) both offer 7,104 candidates on the unseen subset. The [paired audit](../reports/fragment_screen_paired_500.csv) confirms distinct donors for all 34 ordered witnesses. Filtering by the new panel evidence loses the sole earlier unseen list hit and gains three others. The change in first-choice graph matches across all 500 images is four gains and one loss. The image-based filter examined 151,666,256 eligible cut pairs before deduplication and training exclusions. Its median time was 133.166 ms per image and its 95th percentile was 637.101 ms on a shared CPU, excluding network inference and rendering. The final list budget is held constant across the two mixed filters. The computation spent finding those lists differs.

## What happens to the one unseen match?

The selected graph has 20 seams. Independent geometric correspondence matches 18. The raw IoU is 0.884155 and pairing F1 is 0.900. Of 18 matched seams, 13 start outside tolerance. The program predicts equality for every matched seam, in agreement with the reference. Its two predicted gathers lie on the two unmatched seams. Their correctness is undetermined by this transfer. The common step accepts half scale for the program compared with full scale for equality. The numbers of residuals above 3 mm are 12 and one, respectively. The program loses 11 equality repairs. With the same program, independent backtracking over eight motion blocks reduces that count of 12 to four. None of these results supplies the missing correspondences. This single example motivated a paired replay on all serial images. It was selected by its graph outcome and is unsuitable for estimating prevalence.

## Reproduction

Follow the [parallel study](parallel-panel-study.md) through the causal layout fit, including the serial and parallel predictions, and retain its paths and single-thread environment. The code reads only the verified training and validation caches. Keep per-case evidence in the server home directory. Use a new output root for a fresh study.

```bash
set -eu
for part in pilot full; do
  a="$OUT/anonymous/$part"
  s="$OUT/slots/$part"
  l="$OUT/layout/$part"
  f="$OUT/fragments/$part"
  mkdir -p "$f"
  inputs=("$FEATURES" "$a/data" "$s/fit" "$l/fit")
  for flag in --first ""; do
    python -B scripts/audit_fragments.py "${inputs[@]}" "$s/pred" "$PAIR" "$REF" "$f/support" $flag
  done
  python -B scripts/predict_fragments.py "${inputs[@]}" "$a/fit" "$f/pred"
  for flag in --first ""; do
    python -B scripts/grade_fragments.py "$PAIR" "$REF" "$s/pred" "$f/pred" "$f/grade" $flag
  done
  python -B scripts/predict_screened.py "${inputs[@]}" "$a/fit" "$s/pred" "$f/pred" "$f/screen"
  for flag in --first ""; do
    python -B scripts/grade_screened.py "${inputs[@]}" "$PAIR" "$REF" "$s/pred" "$f/pred" "$f/screen" "$f/support" "$f/check" $flag
  done
done

# Full development set only
for flag in --first ""; do
  python -B scripts/score_fragments.py "$PAIR" "$REF" "$s/pred" "$f/pred" "$f/grade" "$f/score" $flag
done
args=("$PAIR" "$REF" "$s/pred" "$f/pred" "$f/screen" "$f/check" "$f/grade" "$f/score" "$f/update")
python -B scripts/score_screened.py "${args[@]}"
python -B scripts/inspect_screened_hit.py "$f/screen" "$f/check" "$f/update"
python -B scripts/score_screened.py "${args[@]}" --merge

for flag in --first ""; do
  python -B scripts/score_serial_guard.py "$PAIR" "$REF" "$a/pred" "$a/score" "$f/serial_guard" $flag
done
```

The screened replay reuses a score only when the complete drawing and both relation lists match the donor-rank or intact output for that image. It can run on changed cases while the first scoring job is running. Merge only after that job finishes. The serial guard replay uses the original serial program drawings with all 500 inputs, including the two rejected generations. The original solver checks degeneracy and residual progress. The global guard additionally checks new T1 failures. The local guard permits separate backtracking for connected sets of moving vertices. Both guarded runs for a rule set start from the same linearized step and use the same four positive step scales with zero as fallback. The comparison of global to local guards isolates the scale decision. Comparing the original directly to the local guard also changes the cut checks.

## Final 500-design solver comparison

Under predicted program operations, [whole retrieval and the initial mixed ranking](../reports/fragment_solver_summary_500.csv) reached 37 and 38 independent T2 passes and 24 stable passes each. Replacing donor ranking with [image screening](../reports/screened_solver_summary_500.csv) kept those 38 independent passes and 24 stable passes on exactly the same designs. The [paired comparison](../reports/screened_solver_contrasts_500.csv) gained four exact graphs and lost one, while mean panel IoU fell by 0.004876 (paired 95% interval −0.008019 to −0.001887). Among 111 unseen structures, screening gave one exact graph, five complete initial correspondences and zero stable passes. This retrieval experiment does not show improved sewability on new graphs.
