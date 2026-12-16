# Can the image model recover external panel layouts?

The continuous vector representation reproduces all 112 supplied reference patterns in this test. The earlier compact image model misses the target panel count on every design, including every candidate in both searches. The [8B transfer experiment](#external-8b-results) recovers the count for a few skirts. Neither 8B model reproduces a complete sewing graph. These observations leave inadequate training support, weak visual conditioning and search behavior as possible explanations.

![Panel counts, IoU and seam recovery for each external series](../paper/external_transfer.svg)

## Which structures are external?

We use front renders and paired patterns from the [NeuralTailor project](https://github.com/maria-korosteleva/Garment-Pattern-Estimation). This is our transfer test. NeuralTailor itself estimates patterns from point clouds, as described in the [paper](https://lava.kaist.ac.kr/wp-content/uploads/2022/05/NeuralTailor_Camera_ready_author_version.pdf). No NeuralTailor model is compared here.

The seven series each contain 150 sample directories. Within each series we sort directory basenames by SHA-256 and take the first 16 in round-robin order across families. The first seven designs serve as a pilot. The 112 renders have distinct byte hashes. Parameter changes within a template do not create independent tests of new topologies.

No reference has an exact unsigned contour graph in the 10,000 training examples. The graph records cyclic edge succession, subdivisions and stitch partners. Names, coordinates, curve types, flips and panel order do not enter the key. Novelty under this test alone can result from edge subdivision.

We can establish a narrower component-library difference for 16 sleeveless jackets. Each has one back and two separate fronts, with two joins per front to the back and no center-back seam. The pinned GarmentCode [default upper choices](https://github.com/maria-korosteleva/GarmentCode/blob/d449629979028123a5c4dc9e732a2ec19b7fce31/assets/design_params/default.yaml#L3-L8) use Shirt or FittedShirt when present. Each [half](https://github.com/maria-korosteleva/GarmentCode/blob/d449629979028123a5c4dc9e732a2ec19b7fce31/assets/garment_programs/bodice.py#L182-L190) has a front and back, and the [shirt construction](https://github.com/maria-korosteleva/GarmentCode/blob/d449629979028123a5c4dc9e732a2ec19b7fce31/assets/garment_programs/bodice.py#L427-L482) combines two halves. This excludes the exact three-panel decomposition from that default upper branch. A related appearance may still be achievable. We make no library-wide exclusion claim for the other series.

## Frozen prediction and independent checks

Only the front PNG enters the predictor. We reuse Plain image features, width-eight action search, mean log probability selection, vector weights and the Separate rule head. Before either transfer we reproduce the first eight in-domain beams, selections and Separate outputs. We seal predictions before reading the selected specifications for scoring. No external supervision enters the weights.

- Raw closes panels independently. Post and Fixed start from those same coordinates and project equality or predicted rules respectively.
- Equal and Separate apply equality or predicted rules during closure and project again. All five share the action plan. The 10 mm maximum vertex L1 displacement bound applies from each closed drawing to its final projection. It does not bound differences between closures.
- Shift scores the next Separate prediction in the same family against the current target, wrapping after 16. This probes sensitivity to the individual design while preserving family. It is a single deterministic control.
- For the representation check we supply the true 2D pattern, encode its boundary cycles with anonymous edge actions and continuous vectors, then reconstruct endpoints, quadratic controls and lengths within 1e-7 mm and check the unsigned graph. Placeholders for placement, flip and type carry no supervision. This checks neither 3D geometry nor the quantized 8B text model. The initial pilot used absolute quadratic controls in an offset field. We corrected the conversion and reran scoring on the sealed predictions. Only corrected results appear here.

After observing the concentration at 22 panels we tested one background intervention. For each 192 × 192 image we fit a cubic polynomial in pixel coordinates per RGB channel. Six fits start from all pixels and retain the lowest 72% of maximum absolute channel residuals after each fit. We whiten pixels with final residual at most 15 and reuse the same descriptor. This changes preprocessing, including resampling, so it cannot isolate lighting alone. The first seven renders informed this choice. The other 105 still belong to exploratory development.

## Fidelity

Hungarian matching uses centroid-aligned boundary Chamfer distance. The original IoU averages over target panels with missing matches scored zero. Our additional measure divides the same IoU sum by the larger of target and generated panel counts, counting surplus panels as zeros too. It uses the original rounded per-design IoU with at most one part per million of rounding uncertainty. We added it after observing overproduction. All IoU and F1 values are means across designs. Stitch F1 uses unordered edge pairs after panel and edge assignment. External flips and rule declarations are unavailable. Chamfer distance averages matched panels within each scored design.

| Separate, all 112 | Original | Background filtered |
|---|---:|---:|
| Output panels for 736 targets | 2,452 | 1,866 |
| Exact count in any candidate | 0 | 0 |
| Distinct selected graphs (with flip) | 8 | 9 |
| Mean IoU over targets | .545322 | .512132 |
| Mean IoU over larger count | .165495 | .208576 |
| Matched contour CD (mm) | 61.337 | 62.893 |
| Correct joins out of 1,536 reference joins | 24 | 24 |
| Generated joins | 6,776 | 5,578 |
| Mean stitch F1 | .005470 | .006290 |
| Shift correct joins | 29 | 23 |
| Shift mean stitch F1 | .006593 | .006108 |
| Pass cut checks | 109 | 90 |
| Complete stitch recovery | 0 | 0 |

All five methods returned 112 outputs in both conditions. We retain all targets, including the five references that fail the cut checks. Separate meets its own 3 mm rule residual threshold on every generated join in both conditions. The raw self-check column is an unused zero. These checks cannot establish correct sewing intent or independent T2 performance.

Filtering reduces absolute count error on 94 designs, with 18 ties. Every output still has too many panels. Larger-count IoU improves on 98 and falls on 14. Target-only IoU improves on 34 and falls on 78. F1 improves on 21, falls on 15 and ties on 76. The remaining 105 show the same divergence, with larger-count IoU moving from .165712 to .208375 and target-only IoU from .546367 to .511673. On the same raw drawing, Fixed recovers 16 versus Post's 20 joins before filtering and 30 versus 20 after filtering. These small differences do not resolve the structural failure.

An additional inventory check found no three-panel designs in training and only three five-panel designs. Across 896 candidates per condition, 54 original and 467 filtered graphs match an unsigned training key, counting repeated occurrences. The selected counts are 0 and 101 out of 112. Producing unfamiliar graphs alone says little about recovering the requested design.

The next discriminating test is to compare the likelihood and survival of canonical reference prefixes with matched in-domain examples. Check first whether each reference path obeys the actual search masks and length limit. If feasible prefixes are pruned early despite a competitive final score, change proposal search. If the model gives them negligible probability even with a correct prefix, address training coverage and image conditioning before changing the solver. Keep reference-guided probes separate from blind generation.

## Replay

Use a fresh E directory under the server home and the [frozen argument list and trained archives](fragment-votes.md#reproduction). P is the [completed prediction root](connected-panels.md#replay). The shared NeuralTailor test tree stays read-only. Keep archives and sample manifests private. For a fresh replay run both arms at the same revision. Historical original predictions were sealed at `0500ce71`, corrected grading at `5dae2931`, filtered prediction and grading at `ba12158f`, and paired analysis at `d4b2ee28`. Historical manifests bind each stage to its original code hashes.

```bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=""
inputs=("${args[@]}" "$A/full/fit" "$Rcv/full/fit" "$H/full" "$F/full" "$P" "$F/draw")
for arm in original foreground; do
  flags=()
  if [[ "$arm" == foreground ]]; then flags+=(--foreground); fi
  for pilot in --first ""; do
    "${py[@]}" scripts/draw_external_fronts.py "${inputs[@]}" "$E/$arm" "${flags[@]}" $pilot
    "${py[@]}" scripts/grade_external_fronts.py "${args[1]}" "$E/$arm" "$E/${arm}_grade" $pilot
  done
done
"${py[@]}" scripts/compare_external_fronts.py "$E/original" "$E/original_grade" "$E/foreground" "$E/foreground_grade" "$E/comparison"
PYTHONPATH="$PWD/scripts:$PWD" "${py[@]}" - "${args[1]}" "$E/original" "$E/foreground" <<'PY'
from pathlib import Path
from collections import Counter
import numpy as np,sys
from anonymous_pattern import NEXT
from measure_external_fronts import train, key, shape
from predict_stitch_program import read
data,x,y=map(Path,sys.argv[1:])
known=train(data,read(x/'protocol.json')['paired'])
with np.load(data/'shapes.npz') as z:
 a=z['steps'][:,0]
 print(len(known),sorted(Counter(map(int,np.add.reduceat((a==NEXT).astype(int),z['offsets'][:-1])+1)).items()))
for d in (x,y):
 hist=Counter()
 for i in range(1,113):
  row=read(d/f'case_{i:03d}.json')
  for j,b in enumerate(row['beam']):
   g=shape(b['actions'])
   hist['total']+=1
   if key(g) in known:hist['known']+=1
   if j==row['pick']: hist[len(g[0]),key(g) in known]+=1
 print(hist)
PY
```

The public tables are [original capacity](../reports/external_original_capacity.csv), [scores](../reports/external_original_scores.csv), [contrasts](../reports/external_original_contrasts.csv), [filtered capacity](../reports/external_foreground_capacity.csv), [scores](../reports/external_foreground_scores.csv), [contrasts](../reports/external_foreground_contrasts.csv), [transfer](../reports/external_transfer.csv) and [paired changes](../reports/external_transfer_moves.csv). Changes use filtered minus original. In the transfer table, links are correctly matched joins. In the score tables, CD uses micrometers. The graph counts in the transfer table retain predicted flip bits. Run `python -B scripts/plot_external_transfer.py` to rebuild the figure and `python -B -m pytest -q -p no:cacheprovider tests/test_external_front_tables.py` to check public totals.

## Can the paired 8B output format express these patterns?

The [token replay](../scripts/external_8b_capacity.py) supplies the source patterns. It tests two necessary conditions for generation, access to the string under the actual Qwen3-VL-8B tokenizer and grammar, and preservation of the seam addresses after decoding. We serialize with the paired integer-millimetre convention and replay each token through the grammar. The Program string uses an equality placeholder on each stitch because the external sources lack independent declarations. Neither model is asked to infer this string from an image.

All 112 patterns pass both parsers. The longest Geometry and Program outputs have 1,390 and 1,436 tokens within a budget of 8,192. The [reconstruction](../reports/external_8b_capacity.csv) retains all 1,536 undirected stitch addresses and every unsigned cyclic graph. This includes the 16 three-panel sleeveless jackets. The number of garments passing the cut checks changes from 107 to 108. Coordinates are quantized and no exact geometric or semantic equivalence follows.

### When correspondence changes a score

Against itself, every source gets full stitch F1. After serialization the geometric matcher recovers every stitch on only 80 garments. Holding panel identity fixed by source name and still estimating the edge assignment recovers all 112. The source identities are available in this diagnostic only. Reversing the enumeration of the decoded panels changes the recovered stitch count on 64 garments, with 48 complete matches after reversal.

We [enumerate panel assignments](../scripts/assignment_envelope.py) whose total centroid-aligned Chamfer cost is within 1e−8 mm of the minimum. At each step we fix one panel pair and solve the remaining rectangular assignment to bound the cost of every completion. We keep the published within-panel edge assignment. An exhaustive small-matrix test covers square and rectangular inputs in each direction. The largest observed set contains four assignments. The extrema use reference stitch information to diagnose sensitivity. Selecting the best one as the prediction score would favor the model.

| Source of drawings | Designs with ties | Scores affected | Matched stitches, low / original / high | Complete designs, low / original / high |
|---|---:|---:|---:|---:|
| Encoded reference | 80 | 80 | 1,120 / 1,440 / 1,536 | 32 / 80 / 112 |
| Separate, frozen small image model | 80 | 3 | 24 / 24 / 27 | 0 / 0 / 0 |

The [family breakdown](../reports/external_assignment_bounds.csv) gives a direct counterexample to an evaluation-only explanation. For all 16 sleeveless jackets the geometric assignment is unique. Encoding the supplied pattern recovers all 64 joins. The blind small model recovers zero. Across the seven families, the small model never predicts the correct number of joins. No tie resolution can make its recovery complete. The paired 8B model's external image performance remains unmeasured. The official paired evaluation retains its frozen correspondence rule.

### Reproduce the diagnostics

Study is the private 8B training root. Original and Grade are the sealed unfiltered prediction and score directories above. Codec and Bounds are fresh directories under the user's experiment root. Keep all private artifacts on the server.

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
for flag in --first ""; do
    python -B scripts/external_8b_capacity.py "$Study" "$Original" "$Grade" "$Codec" ${flag}
done
cmp "$Codec/all/capacity.csv" reports/external_8b_capacity.csv
for flag in --first ""; do
    python -B scripts/bound_external_assignments.py "$Original" "$Grade" "$Codec" "$Bounds" ${flag}
done
cmp "$Bounds/all/bounds.csv" reports/external_assignment_bounds.csv
python -B -m pytest -q -p no:cacheprovider tests/test_assignment_envelope.py
```

## Frozen 8B front-view transfer protocol

Use the [paired adapters](paired8-results.md) without training or selecting a checkpoint on the external images. Reuse the original 112 front views in manifest order, 16 per family. Hash each image against the blind archive. Both models use the same RGB loader, processor and image-only instruction as in development. The rendered text for every image must equal the rendered text with a neutral filename. Neither panel counts nor reference pairings enter inference. The roster is fixed and labels have been examined in earlier experiments, so this is exploratory transfer.

Keep each raw drawing. Execute equality, the length lookup and the procedure lookup on each drawing and the emitted instructions on Program. All projections use the original 10 mm vertex budget. Both streams and all blind projections must be sealed before this run reads target patterns. Keep failed inputs in all 112 denominators with zero success, IoU and F1. Report Chamfer only on scored drawings.

Measure exact agreement of the cyclic boundary and sewing graph ignoring flip, complete recovery of joins under geometric matching, stitch F1, cutting validity and panel IoU. Also penalize extra panels by multiplying IoU by the ratio of target panel count to the larger count. Bound F1 over tied minimum-cost panel assignments. If 100,000 alternatives are exceeded, mark overflow and permit any hit count from zero to the smaller stitch count. The external references do not identify construction intent. There is no T2 claim here.

Compare Program with its own operations to raw Geometry, equality, and the trained lookup on Geometry, then compare policies on the same Program drawing. Use paired image resampling for exploratory intervals. Rotate predictions by one design within each family as a descriptive image-specificity check without independent-sample intervals. Inspect the 16 three-panel sleeveless jackets separately. If neither raw model recovers these graphs, investigate structure prediction before interpreting solver effects. A graph hit with low geometric correspondence instead calls for separating boundary shape error from assignment ambiguity.

To run on the study server, set the same paths as in the diagnostics and the [reserved comparison](reserved-e1.md). Use a fresh private External directory. The serialized launcher waits for E1 and rechecks the development device. The audit alone is CPU-only.

```bash
python -B scripts/decode_external_8b.py "$Study" "$Fits" "$Validation" "$Original" "$External" audit
python -B -m pytest -q -p no:cacheprovider tests/test_external_pair.py tests/test_assignment_envelope.py tests/test_paired_endpoint.py
bash scripts/run_external_8b.sh "$(command -v python)" "$Study" "$Fits" "$Validation" "$Original" "$Grade" "$External" "$(git rev-parse HEAD)"
```

### December 16 execution order

The shared GarmentCode volume became unavailable during the separate reserved study. Its original device was also absent. The external images remained readable. We therefore ran the external launcher independently using [the outage script](../scripts/run_external_during_outage.sh) at 57dacd65 with the same positional arguments as above and revision 04a93b95. This launch requires the interrupted state and the approved A800 on slot 1. Both external arms use that device. The script retains the original locks, six idle observations per arm, prompt audit, image hashes, adapters, projection and scoring code. For a fresh run use the standard launcher above. The [reserved recovery process](../scripts/resume_reserved_input.sh) checks for the original inputs and original GPU every five minutes before waiting for the external lock. No reserved outcomes inform the external comparison.

## External 8B results

![Allocation failures on the external set and two-panel frequency against development](../paper/external_8b.svg)

| Drawing | Scored / 112 | Correct panel count | Exact graph | All joins | Cut passes | Mean IoU | Stitch F1 | Chamfer on scored (mm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Geometry raw | 88 | 8 | 0 | 0 | 88 | .2289 | .0119 | 58.33 |
| Geometry with Procedure | 88 | 8 | 0 | 0 | 88 | .2288 | .0119 | 58.33 |
| Program raw | 97 | 2 | 0 | 0 | 96 | .1818 | .0040 | 68.15 |
| Program with Emitted | 97 | 2 | 0 | 0 | 96 | .1818 | .0040 | 68.16 |

[All outcomes](../reports/external_8b_transfer_scores.csv) retain failed generations. The 8B models generated too few panels in 80 and 95 cases respectively. Every correct count was a skirt with a waistband. Every such output also had the correct number of stitches. None recovered the graph. Even taking the largest hit count across tied minimum-cost panel assignments leaves no fully matched example. The total recovered stitches under the original geometric assignment are 10 of 1,536 for Geometry raw and 4 of 1,536 for Program with Emitted. Both the cut checks and mean IoU can give partial credit to an incomplete garment.

The [paired analysis](../reports/external_8b_transfer_pairs.csv) puts the Program with Emitted minus Geometry raw IoU difference at −.0470 (exploratory image bootstrap interval −.0714 to −.0230). Rotating drawings within family lowers mean IoU from .2289 to .2003 for raw Geometry and .1818 to .1571 for Program with Emitted. This is a descriptive check on image specificity. There are only seven families and the images within each share a design template.

The [panel audit](../reports/external_8b_panel_scores.csv) finds two panels on 28/474 and 28/468 accepted development drawings. This rises to 57/88 and 90/97 on external images. For the 16 three-panel sleeveless jackets, 15 Geometry and 14 Program outputs parse. Every one has two panels and two joins, against three and four in the source. Neither model matches any of the 64 source joins, even under favorable tie resolution. The source patterns pass the earlier representation round trip.

The [prefix recognizer](../scripts/stitch_prefix.py) reads the panel and stitch counts before any panel coordinates. The next experiment should intervene at this header. A supplied panel count would be a privileged diagnostic. A deployable alternative has to predict the count from the same image. Require both count recovery and actual pairing improvements. Keep the 112 examples exploratory after this diagnosis.

```bash
for flag in --first ""; do
  python -B scripts/audit_external_panel_counts.py "$External" "$Validation" ${flag}
done
cmp "$External/counts/all/scores.csv" reports/external_8b_panel_scores.csv
python -B -m pytest -q -p no:cacheprovider tests/test_external_8b_transfer.py
python -B scripts/plot_external_8b.py
```

### Raw header audit

The [raw count audit](../reports/external_8b_header_scores.csv) includes all 112 attempted generations in each arm, including failures. All produced the count header. Geometry requested only two panels 70 times and Program 104 times. Geometry undershot the required panel count on 104 inputs and Program on 110. Neither exceeded it. All 24 and 15 rejections respectively were decoder dead ends, with no token-cap truncations. No rejected output had both counts correct. On the 16 sleeveless jackets **both arms requested two panels in all 16 headers**. This rules out an explanation based solely on filtering incomplete drawings or reaching the token cap. The data do not establish why the count predictions differ across image sources.

```bash
for flag in --first ""; do
  python -B scripts/check_external_headers.py "$External" ${flag}
done
cmp "$External/headers/all/scores.csv" reports/external_8b_header_scores.csv
```
