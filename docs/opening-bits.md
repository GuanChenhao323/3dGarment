# Predicting gathering before the opposite edge exists

We test whether an image decoder can specify a sewing operation earlier in a free panel sequence. When it first encounters one side of a seam, it has yet to generate the address of the other side. Does a predicted gather bit help it choose the remaining actions and issue better requests to the solver?

## Which information can be moved?

The [original decoder](live-address.md) has four symbols for opening a new seam. They encode the flip and which endpoint occurs first in the serialized pair. Exchanging the endpoints preserves the flip. For a directed operation it also requires exchanging the side index. We compile both versions and compare ordered physical references for ease and gather, unordered references for equality, and the actual numeric parameters. All 14,266 seams in 500 development designs passed this check.

For a second diagnostic we supplied each model with the correct history. On 93 designs with an unseen sewing graph and at least one nonmodal gather, the first mistake by Plain was an opening attribute on 29 designs. Seventeen had the wrong flip alone, twelve had both bits wrong, and none had only the wrong endpoint order. Erasing endpoint order left the count of designs with all local predictions correct at 117 across all 500 images. The [diagnostic](../reports/opening_bits_500.csv) includes shifted-image controls. These local predictions use reference histories and cannot measure autonomous generation.

## Blind generation

Each model generates all panel boundaries and seam connections from the same image representation, without receiving the chart or sewing graph at inference. Plain retains the two original bits. Canonical always emits the first endpoint before its mate, masking the two unused logits at search time. Typed replaces the order bit with a gather indicator learned from program labels. The bit is an input to later decisions. Typed does not have a dedicated ease class. All three decoders retain the flip, alphabet size, initialization, 382,737 parameters, 843,748 events per epoch, 18 epochs and the same batches of 10,000 training patterns. The small run reproduced the original weights exactly. There are 55,096 positive training labels among 301,662 openings.

We select the path with highest mean log probability in a beam of eight. We count missing outputs as failures. The any-candidate column gives an upper bound on choosing from the retained paths using knowledge of the target. A graph match preserves the direction of each boundary cycle, its edge count, sewing partners and flips, allowing panel relabeling and cyclic shifts. The oriented metric allows differences in free edges between stitched edges.

| Decoder | Valid path / 500 | Exact / 500 | Any exact / 500 | Oriented / 93 | Exact / 93 | Any exact / 93 |
|---|---:|---:|---:|---:|---:|---:|
| Plain | 485 | 183 | 269 | 2 | 0 | 3 |
| Canonical | 486 | 176 | 254 | 9 | 0 | 2 |
| Typed | 482 | 167 | 244 | 6 | 1 | 3 |

Typed gained 11 exact matches and lost 27 relative to Plain. The change of −3.2 percentage points had a 95% paired bootstrap interval of −5.6 to −0.8. Canonical gained seven oriented matches in the hard subset while leaving its exact match count at zero. All comparisons are exploratory on the same development set, with a single training seed and multiple comparisons. See [graph scores](../reports/opening_structure_500.csv), [paired counts](../reports/opening_structure_pairs_500.csv) and [beam diversity](../reports/opening_beam_500.csv).

## Restoring the input convention of the drawing network

The frozen drawing and relation heads were trained with source endpoint order. We restore that order for each selected path by running the original Plain decoder on the same image and the generated prefix. At each opening we select between two logits with the emitted flip held fixed. We check that deleting the reconstructed order gives the original normalized sequence. This extra inference cost is shared across Restored, Canonical and all Typed variants. Plain retains the archived output. Restored uses the Plain path with its order erased and inferred again. This measures how much the interface itself changes the result.

The default relation classifier reads both endpoints. The early bit can override whether to gather. A positive call uses the larger of the frozen two gather logits to select a donor, then the shared amount head for the ratio. A negative call requests equality. The independent reference retains ease and all original quantities. We first change only projection on the exact same closed drawing (Swap). Then we also change closure (Flag), checking identical predicted edge vectors before closure. We reuse any identical requests and retain the original score of every failed output.

## What changed after solving?

Verification requires a complete independent match, preserved correspondence and valid cut geometry under the existing checks, as well as meeting the seam tolerance. The exact column additionally requires the reference graph. Every row uses 500 development images. IoU and stitch F1 include failures. See the [complete table](../reports/opening_geometry_500.csv) and [pairwise effects](../reports/opening_geometry_pairs_500.csv).

| Path and policy | Complete | Verified | Verified and exact | Panel IoU | Stitch F1 | Verified / 303 nonmodal |
|---|---:|---:|---:|---:|---:|---:|
| Plain | 181 | 110 | 77 | 0.7011 | 0.7122 | 0 |
| Restored | 181 | 110 | 77 | 0.7011 | 0.7123 | 0 |
| Canonical | 179 | 112 | 79 | 0.6946 | 0.7080 | 1 |
| Typed, late classifier | 174 | 110 | 73 | 0.6928 | 0.7066 | 0 |
| Swap, early bit at projection | 174 | 110 | 74 | 0.6925 | 0.7077 | 0 |
| Flag, early bit at closure and projection | 179 | 113 | 75 | 0.6927 | 0.7109 | 0 |

Restoring Plain changed no verification decisions. On Typed paths, the early bit changed 738 requests in 178 designs. These intervention counts are repeated across rows for each cohort. On identical closed drawings, Swap gained one verification and lost one. It corrected 50 initial errors and introduced 72, compared with 19 and 6 for the late classifier. Applying the bit at both stages gained four designs and lost one relative to the late classifier. The paired difference was +0.6 percentage points with a 95% interval of −0.2 to +1.6. Against Plain the interval was −0.8 to +2.0. The results do not establish an improvement.

We also [score the calls themselves](../reports/opening_gather_500.csv) on the same 8,739 independently matched stitches out of 12,524 generated. There were 1,066 reference gathers. Changing the gate reduced false positives from 167 to 121 but increased misses from 189 to 220. Correct donor calls fell from 845 to 814. Another 1,205 late calls and 1,166 early calls had no matching reference. They have unknown correctness. On the hard 93, the early bit missed 77 of 228 matched gathers, compared with 56 for the late classifier, and false positives increased from 38 to 40.

All six arms verified zero of the 93. Typed's single exact graph in this group matched only 18 stitches in the drawing, giving F1 of 0.90. Its matched seams had zero remaining length violations. The incomplete correspondence prevented verification. This is why length error on matched pairs alone cannot establish success.

A paired check against the earlier [action-family model](live-address.md) found that both this exact graph failure and Canonical's sole verified nonmodal design repeated the earlier model's selected paths, drawings, requests and late scores on those images. These are repeated outcomes on the same inputs.

## Next decision

Typed retained 3,831 finished paths but only 2,483 distinct graphs when counting each graph once per image. Plain retained 3,165 distinct graphs from 3,867 paths. On 397 Typed images at least two paths shared a graph. This count includes any graph equivalence, so it cannot by itself attribute duplication to the gather bit.

Keep Plain as the reference. Before retraining, test whether alternative gather histories crowd out different sewing graphs. During decoding, group candidates with identical prefixes after erasing just the order or type bit, retain the highest-scoring history per group and limit the beam to eight. Apply the same procedure to Plain and Typed. Check the Canonical control for exact replay. Preserve the original ranking rule and report both candidate coverage and the single selected graph. If diversity rises without recovering exact coverage, move the type decision to a separate predictor after both endpoints exist. If coverage rises but selection fails, inspect ranking before drawing more candidates.

[SewFusion](https://arxiv.org/abs/2609.23548) separates discrete topology generation from panel geometry generation. [Rodriguez](https://arxiv.org/abs/2610.20651) predicts segment correspondences and construction properties given 2D vector patterns. The present comparison changes when a gather decision is made while constructing the sewing graph from an image. Both papers give relevant architectural context. Their performance figures use different protocols.

## Reproduction

Use the [same setup](live-address.md#reproduction) through completion of the live-address probe. Keep the original paths, including L for that experiment. Set O to a fresh directory in the researcher's server home. No raw examples, images, weights or per-design outputs belong in the repository.

```bash
set -e
export CUBLAS_WORKSPACE_CONFIG=:4096:8
mkdir -p "$O" "$HOME/cache"
export TMPDIR="$HOME/cache"
base=("${args[@]:0:4}")
for flag in --first ""; do
  "${py[@]}" scripts/probe_opening_bits.py "${base[@]}" "$A/full/fit" "$L/full" "$PAIR" "$L/probe" "$O/probe" $flag
done
for m in small full; do
  opt=()
  if test "$m" = small; then opt=(--small); fi
  "${py[@]}" scripts/train_opening_bits.py "${base[@]}" "$A/$m/fit" "$O/$m" --cuda "${opt[@]}"
  "${py[@]}" scripts/predict_opening_bits.py "${base[@]}" "$A/$m/fit" "$A/$m/pred" "$O/$m" "$O/pred/$m" --first
done
Q="$O/pred/full"
"${py[@]}" scripts/predict_opening_bits.py "${base[@]}" "$A/full/fit" "$A/full/pred" "$O/full" "$Q"
for flag in --first ""; do
  "${py[@]}" scripts/score_opening_bits.py "$PAIR" "$REF" "$Q" "$A/full/grade" "$H/grade" "$O/score" $flag
  "${py[@]}" scripts/draw_opening_bits.py "${args[@]}" "$Rcv/full/fit" "$H/full" "$A/full/fit" "$Q" "$H/draw" "$O/draw" --workers 3 $flag
done
for flag in --first ""; do
  "${py[@]}" scripts/grade_opening_bits.py "$PAIR" "$REF" "$O/score" "$O/draw" "$H/grade" "$O/grade" --workers 3 $flag
done
for flag in --first ""; do
  "${py[@]}" scripts/audit_opening_bits.py "$Q" "$O/draw" "$O/grade" "$H/draw" "$H/grade" "$O/audit" $flag
done
python -B -m unittest discover -s tests -p test_opening_tables.py
```

Run identifiers and decisions are in the [dated log](../reports/daily/2026-12-13.md). The 2,000-design evaluation remains reserved. No physical samples were made.
The [paired-state follow-up](completed-pairs.md) measures how much coverage can be recovered by merging competing histories and predicts the entire rule after both endpoints exist.
