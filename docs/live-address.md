# Can an image decoder choose sewing partners more reliably?

The [matched ratio study](matched-ratios.md) found 93 development images with both an unseen sewing graph and at least one nonmodal gather. Even when given correct quantities on matched seams, the image model verified none of these designs. A missed address cannot be repaired by changing the requested ratio. We examine the earlier decision to connect two panel edges.

## Changing only the address

The [Plain model](part-auxiliary.md) emits one action per boundary edge and one delimiter per panel. A free edge is unsewn. An opening adds a pending seam, storing two bits for endpoint order in the source record and the sewing flip. A closure references one pending opening and removes it. Only the flip affects the undirected sewing graph. Neither bit specifies a gather donor.

Plain lists all pending edges from newest to oldest. Opening several edges on one panel therefore changes the numerical addresses of every earlier panel. We test two alternative rankings of the same live edges.

* **Rounds**, the primary comparison, lists the newest pending edge from each panel, then its second newest, and so forth. Each round orders candidates from newest to oldest. When the live panel identifiers are C, C, B, A, A from newest to oldest, the resulting order of original slots is 1, 3, 4, 2, 5.
* **Recent** moves the panel selected at the previous closure on this boundary to the front. All its available edges remain in recency order, as do all remaining edges. A new panel resets this preference.

The rankings are permutations computed from previously emitted actions. They preserve the grammar, event count, legal token mask and representable graphs. Each reference stream must invert exactly before training. The models keep the original initialization, projected images, 382,737 parameters, AdamW schedule, batches and 18 passes over 10,000 training examples with 843,748 events per pass. The 128-design two-epoch smoke training reproduced all Plain weights exactly. Of 301,662 closures, Rounds changed the encoded index of 159,903. We train a separate model for each code. No alternative receives an additional feature.

Decode with the same width-eight beam and 320-event limit. Select the finished path with greatest mean log probability per event. A missing path counts as failure. For each metric we also ask whether **any** finished path meets it. This latter statistic uses reference information and can select different paths for different metrics. Convert all predictions back into Plain addresses before drawing. See the [structural scores](../reports/live_address_500.csv) and [paired comparisons](../reports/live_address_pairs.csv).

| Model | Finished / 500 | Correct seam count | Selected exact | Any exact | Selected oriented / 93 | Any oriented / 93 | Selected oriented / 62 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Plain | 485 | 287 | 183 | 269 | 2 | 16 | 1 |
| Rounds | 487 | 280 | 173 | 247 | 6 | 19 | 0 |
| Recent | 487 | 279 | 166 | 248 | 6 | 15 | 0 |

Exact checks the full cyclic graph up to panel relabeling and cyclic origin. Oriented removes unstitched edges but preserves the partner order and flip. The 62 designs have unseen oriented orders, a different criterion from the 93 unseen nonmodal graphs. Neither subset establishes coverage outside the procedural component library.

Rounds gained ten and lost twenty exact graphs against Plain on all 500 images. Its selected difference was −2.0 percentage points (95% paired bootstrap interval −4.2 to +0.2). Its any-candidate difference was −4.4 points (−7.0 to −2.0). On the 93, each variant gained four oriented matches and lost none, with two-sided sign p of 0.125. All three had zero selected exact graphs in this subset. No conclusion about a general improvement follows from these four gains.

## Where the serial decoder first goes wrong

After blind prediction we supplied each model the exact previous reference actions. At each step we ranked the legal tokens, breaking ties by lower token index. This tests the local choice in a particular serialization. It is stricter than cyclic graph matching in some respects, yet easier because previous errors never propagate. The [prefix table](../reports/live_address_prefix.csv) records the first error categories in order of precedence. A free-versus-delimiter error counts as free. Orientation of the growing sequence (open versus close) is separate from the two opening bits.

On the 93 designs, Plain's first error concerned a free edge in 45 cases, a delimiter in one, open versus close in 16, opening attributes in 29 and the closure address in only two. None was correct throughout. All 11,108 local decisions combined produced 888 errors, including 254 pointer errors. The same correct histories with images shifted by one case produced 2,916 errors. For Rounds and Recent, the aligned counts were 1,080 and 919. A correct next token fell outside the local top eight at least once in 19 Plain designs. These local ranks measure a different quantity from beam recall.

## Changing the training signal

[PatternGSL](https://arxiv.org/html/2606.24564v1) exposes edge references in a structured sewing language. [GarmentWeaver](https://arxiv.org/html/2608.30550v1) separates template structure from parameter filling. Our follow-up keeps the original free-form action vocabulary and asks whether a stronger signal for the action family helps. The opening family sums the four opening probabilities. The closure family sums probabilities for all pointer positions. Other symbols remain individual classes. For exact token t, the objective averages −log P(t) and −log P(family(t)). This halves the conditional penalty for choosing a particular opening attribute or closure pointer within the correct family. No extra parameters or template library are introduced. Training uses the original unmasked normalizer and the same budget. At inference we still use the original grammar mask and token likelihood.

We designed this comparison after examining prefix errors. [Family scores](../reports/action_family_500.csv) and [contrasts](../reports/action_family_pairs.csv) show 167 selected exact graphs (13 gains, 29 losses against Plain) and 241 among eight. On the 93 it selects six correct oriented orders (five gains, one loss) and one exact graph. The any-candidate oriented count drops from 16 to 11. It selects zero of the 62 new orders correctly. The improvement from two to six triggered the predeclared geometry follow-up, despite the overall decline.

## What reaches a drawing?

The same image and exactly the same selected actions receive the same cached outputs when present. Reuse requires identical expanded action sequences for the same input rank. Each changed path receives the frozen coordinate and gather heads. Free produces edge vectors without a length adjustment before closure. Late uses the same vectors and applies its predicted relation before closure. Both are then projected with equality or with predicted instructions. Each projection has a 10 mm vertex budget measured from its own drawing. The independent evaluator checks reference roles, residuals within 3 mm, cutting, complete stable correspondence and T2. A correct oriented graph need not produce the right geometric alignment. A fully matched set of seams need not have exact free-edge subdivisions.

See the [address drawings](../reports/live_address_geometry.csv), [paired policy changes](../reports/live_address_geometry_pairs.csv), [family drawings](../reports/action_family_geometry.csv), [family contrasts](../reports/action_family_geometry_pairs.csv) and [population audit](../reports/live_address_populations.csv). Late in the table uses predicted instructions at both stages. The Free columns give verification counts after the indicated projection.

| Decoder | Free equal | Free predicted | Late verified | Late exact verified | Late T2 | Late IoU | Late stitch F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Plain | 63 | 84 | 110 | 77 | 171 | .70109 | .71219 |
| Rounds | 63 | 84 | 109 | 75 | 168 | .69402 | .71095 |
| Recent | 63 | 85 | 108 | 72 | 168 | .69753 | .70105 |
| Family loss | 66 | 89 | 109 | 76 | 161 | .68646 | .68678 |

![Selected graphs, candidate coverage and end-to-end verification](../paper/live_address.svg)

Comparing Late with Free plus equality within each decoder yields 43 to 47 net additional verifications. This changes both closure and downstream requests. With predicted requests held fixed during projection, applying them earlier adds 20 to 26 net verifications. The first comparison does not isolate learned rules from a fixed gather heuristic. Changing the address representation alone gave no overall verification improvement. Rounds versus Plain on Late gained six and lost seven. Family loss versus Plain gained four and lost five, while stitch F1 decreased by 0.02541.

Among the 93 unseen nonmodal cases, only one of six oriented matches for each of Rounds and Recent became a complete geometric match. None did for Family loss. Its one exact topology had only 18 of 20 stitches matched after drawing. None of the four decoders had a verified design in this subset. Counting verified designs on all 111 unseen graphs gives 4, 3, 2 and 5 in table order. No new decoder verified an exact unseen graph.

### An extreme distance

Rounds under Free plus equal projection had a mean matched-panel Chamfer distance of 71.384 mm over 487 valid outputs, with a median of 15.565 mm. One failed design contributed a distance of 25,915.956 mm. An outline on that design was self-intersecting with a spike and a tiny signed area, approximately 68 millionths of its bounding box area. Its largest absolute coordinate was 484.475 mm. Its computed area centroid reached 337,252.416 mm on one axis because opposite signed areas nearly cancelled. The [centroid-aligned metric](../sewable/eval/metrics.py) is sensitive to this degeneracy. We kept the original score and failure in every table. Late with Rounds had a 15.439 mm median and 18.151 mm mean.

### Scope of the gain

The 303 nonmodal designs account for one Late verification under Family loss and zero under the other three models. Plain's gain against Free plus equality comprises 25 wins and one loss on 162 designs without gathers, and 23 wins without losses on 35 designs with only 1.10 gathers. The apparent gain in total verifications does not establish a solution for continuously varying gather requirements.

We replayed that single Family success **after selection**. Its graph occurred in training, and the generated topology was not an exact reference match. Keep its action path, donor predictions for the ratio arms, original vectors and solver settings fixed. Rerun both closure and projection. All three interventions retain the same six matched stitches, pass cutting and attain stitch F1 of 1.0.

| Requested law | Errors over 3 mm | T2 | Verified | IoU |
|---|---:|---:|---:|---:|
| Predicted | 0 | 1 | 1 | .91617 |
| Fixed 1.10 | 2 | 0 | 0 | .90513 |
| Equality | 2 | 0 | 0 | .88473 |

Both true gathers had the right predicted donor and both predicted amounts met tolerance at the original donor lengths. Fixed 1.10 missed both. This is a reproducible example of numerical benefit, selected specifically because it succeeded. It cannot estimate the average effect of using the predicted amount. The [replay](../scripts/replay_family_success.py) checks the original solution and every score before comparison.

## Decision

Retain Plain as the control. The two address permutations did not increase total coverage or overall verification. Keep position, opening attributes and partner identity as separate failure categories. For the next experiment, distinguish the arbitrary ordering of two endpoints in the original record from the physically meaningful flip and donor direction. Check whether removing that ordering information during topology generation can preserve the directed laws after reconstruction. Test the conversion on the training data before fitting another network. In parallel with topology accounting, continue reporting the 303 nonmodal designs and the 93 unseen nonmodal designs separately.

## Reproduction

Use the [part model](part-auxiliary.md#reproduction) and [panel-vector setup](panel-vectors.md#reproduction), with the same training features, paired development paths and plain checkpoint. Set A to the previously prepared root for part training, H to the vector root, L to a fresh directory under the server home. The earlier reproduction uses A/m/fit and A/m/pred for training and blind decoding. The full structural scores are in A/full/grade. Each directory below is relative to L unless it is an input from earlier stages. The GPU process trains one model at a time. The CPU-only evaluations use at most three workers per invocation.

```bash
set -e
export CUBLAS_WORKSPACE_CONFIG=:4096:8
base=("${args[@]:0:4}")
mkdir -p "$L"
for m in small full; do
  opt=()
  if test "$m" = small; then opt=(--small); fi
  "${py[@]}" scripts/train_live_address.py "${base[@]}" "$A/$m/fit" "$L/$m" --cuda "${opt[@]}"
  "${py[@]}" scripts/predict_live_address.py "${base[@]}" "$A/$m/fit" "$A/$m/pred" "$L/$m" "$L/pred/$m" --first
done
P="$L/pred/full"
"${py[@]}" scripts/predict_live_address.py "${base[@]}" "$A/full/fit" "$A/full/pred" "$L/full" "$P"
for flag in --first ""; do
  "${py[@]}" scripts/score_live_address.py "$PAIR" "$REF" "$P" "$A/full/grade" "$H/grade" "$L/score" $flag
  "${py[@]}" scripts/draw_live_address.py "${args[@]}" "$Rcv/full/fit" "$H/full" "$P" "$H/draw" "$L/draw" --workers 3 $flag
done
for flag in --first ""; do
  "${py[@]}" scripts/grade_live_address.py "$PAIR" "$REF" "$L/score" "$L/draw" "$H/grade" "$L/grade" --workers 3 $flag
  "${py[@]}" scripts/probe_live_address.py "${base[@]}" "$A/full/fit" "$L/full" "$PAIR" "$L/score" "$L/probe" $flag
done
for m in small full; do
  opt=()
  if test "$m" = small; then opt=(--small); fi
  "${py[@]}" scripts/train_action_family.py "${base[@]}" "$A/$m/fit" "$L/family/$m" --cuda "${opt[@]}"
done
F="$L/family/full"
for flag in --first ""; do
  "${py[@]}" scripts/score_action_family.py "$PAIR" "$REF" "$F" "$L/score" "$P" "$L/family/score" $flag
  "${py[@]}" scripts/draw_action_family.py "${args[@]}" "$Rcv/full/fit" "$H/full" "$P" "$H/draw" "$F" "$L/family/draw" --workers 3 $flag
done
for flag in --first ""; do
  "${py[@]}" scripts/grade_action_family.py "$PAIR" "$REF" "$L/family/score" "$L/family/draw" "$L/grade" "$L/family/grade" --workers 3 $flag
done
for flag in --first ""; do
  "${py[@]}" scripts/audit_live_address.py "$P" "$L/draw" "$L/grade" "$F" "$L/family/draw" "$L/family/grade" "$L/audit" $flag
done
"${py[@]}" scripts/replay_family_success.py "${args[@]}" "$PAIR" "$REF" "$F" "$L/family/draw" "$L/family/grade" "$L/replay"
python -B scripts/plot_live_address.py
python -B -m unittest discover -s tests -p test_live_address_tables.py
```

Pilot and full archives share the first eight case files. The [dated log](../reports/daily/2026-12-13.md) lists commits and private directory identifiers. All reported numbers use one training seed on development inputs. The reserved 2,000-design test and physical experiments were not used.

The [opening-bit experiment](opening-bits.md) separates endpoint storage order from physical flip errors and tests whether predicting gathers before selecting the other endpoint improves verification.
