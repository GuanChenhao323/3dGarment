# Parallel anonymous panels and explicit seam matching

The serial study could emit new graphs but rarely recovered a target outside training. In the [prefix intervention](../reports/anonymous_prefix_500.csv), 104 of 111 novel designs used only local ring configurations observed during training. The local retrieval test recovered zero novel graphs. We now ask whether generating panel lengths independently of the earlier panels' predicted edges separates layout errors from partner errors. The redesign changes more than serialization, so comparisons with the previous architecture are descriptive.

## Prediction and training

An image encoder predicts a panel count. Every ordinal receives the same global image evidence and embeddings of its position, reversed position and total count. A parallel head predicts each panel's edge count. Edge features depend on these panel queries and the local forward index, reversed index and edge count. The limits are 40 panels, 3 to 40 edges per boundary and 320 total edges plus panel delimiters. There is no library of named shapes. The ordinal order follows the training source and may not generalize under reordering.

The model learns a symmetric matrix S of edge logits with diagonal entries for free edges. Each training row targets its own index or a single partner. For inference each possible pair i,j receives weight Sij + Sji − Sii − Sjj. A maximum-weight matching over positive weights maximizes the sum of selected row scores subject to reciprocal, exclusive assignments. Nonpositive edges can be omitted because leaving the two endpoints free is at least as good. No minimum stitch count is imposed. Empty stitch sets fail.

The drawing head consumes the expected partner features from a row softmax. It sees predicted relation features on the two supervised arms. Neither the ground-truth partner nor the relation label enters the drawing head. Training evaluates flip and relation scores at the target endpoint addresses. At inference we read the same heads at the selected addresses. Both endpoints vote on seam direction. Before averaging relation scores we reverse the second endpoint's side for both the type logits and the amount channels. Each prediction is oriented from the earlier edge in the drawing. Tests check signs, reversed edges, matching exclusivity, binding isolation and the plain control.

The three networks share architecture, seed, batches and optimization schedule.

- **plain** skips the auxiliary labels, sets the relation input to the drawing head to zero and receives no relation gradients.
- **geometry** uses measured edge lengths to construct auxiliary labels.
- **program** uses training declarations.

All three predict continuous vertices, curves, placement, connectivity and flip. Training uses the [anonymous cache](anonymous-pattern-study.md). The output sets differ, so trainable parameter use and forward operations need not be identical. The main contrast compares the program arm with its own solved rules against plain raw and plain with equality projection. Another comparison crosses both rule sources on a single geometry. Declared constraints at validation are privileged. Their independent match must not be interpreted as an image-only prediction.

## Replication

Use the train and validation descriptors and cache prepared in the anonymous study. Set REF to the frozen **validation** source. The code checks its digest. Use one thread and retain the case records in the server home directory.

```bash
export PYTHONPATH="$PWD/scripts:$PWD:$HOME/GarmentCode"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
for part in pilot full; do
  d="$OUT/anonymous/$part/data"
  s="$OUT/slots/$part"
  python -B scripts/train_slots.py "$FEATURES" "$d" "$s/fit"
  python -B scripts/predict_slots.py "$FEATURES" "$d" "$s/fit" "$s/pred"
  python -B scripts/score_slots.py "$PAIR" "$REF" "$s/pred" "$s/grade" --first
  python -B scripts/score_slots.py "$PAIR" "$REF" "$s/pred" "$s/grade"
  python -B scripts/diagnose_slots.py "$PAIR" "$REF" "$FEATURES" "$d" "$s/fit" "$s/pred" "$s/diagnosis"
done
```

The 128-design pilot trains for six epochs and generates 32 held-out designs. Full development uses 10,000 training designs for 18 epochs and 500 validation designs. Each arm has its own weights, optimizer state and per-epoch sample-order hashes. The score pass reuses the first eight cases and records all 15 arm and repair combinations, including unmatched or rejected inputs, failed solves and the pairing after rematching. IoU and F1 use every design with zeros for failures. Chamfer distance uses valid drawings. Contrasts resample designs with replacement. The 2,000 reserved inputs are outside this study.

## Privileged diagnostics

Only after completing and hashing independent generation do we provide the panel count, then all panel lengths in reference order, then the true partner indices. In the first two interventions the model still selects all stitches and flips. In the layout table image validity requires a parsed drawing. For both privileged layout rows validity means there is a nonempty matching, with no geometry test. Ordered and unordered size matches are recorded before checking validity. Connectivity ignores flips but preserves the directed cyclic boundaries and all partners. Exact also checks flips. These tests do not establish geometric quality.

At supplied partner indices the two learned heads predict independently from the image and the specified layout. An equality-only baseline predicts zero excess. Kind accuracy checks equal, ease or gather. Directed accuracy also requires the correct side. Signed log amount is zero for equality, ±log(1+e) for ease, and ±log(r) for gathers, positive for the first side. The [relation table](../reports/slots_relations_pilot_32.csv) pools seams. The [paired contrasts](../reports/slots_effects_pilot_32.csv) first average within each eligible design, then compare program against each control. Values are in millionths. These privileged diagnostics isolate a decision under a given input. A better result is not guaranteed by supplying more reference information.

## Pilot findings

The [decode audit](../reports/slots_decode_pilot_32.csv) counts 28, 31 and 30 accepted drawings from plain, geometry and program, respectively. The [layout audit](../reports/slots_layouts_pilot_32.csv) gives ten correct panel counts per arm but zero matching ordered length vectors. Supplying the correct count yielded two matching length vectors per arm. Even after supplying the lengths, no arm recovered an entire target graph. The controls with known partners missed all 93 ease and 167 gather types in the 960 reference seams. Both heads reached the same pooled type and direction scores as the equality-only control.

Across the [15 scoring conditions](../reports/slots_scores_pilot_32.csv), no design passed the complete-match criterion. The [paired table](../reports/slots_contrasts_pilot_32.csv) retains rejections. The one plain raw T2 pass matched only one reference seam and failed the cut check. This is an interface pilot with 24 optimization steps per arm. No benefit from the proposed representation is established here.

## Where structure is lost

The [two program models](../reports/layout_control_summary_500.csv) saw the same inputs, training order and epochs. Their compute, architectures and losses differ. Of 500 validation images, serial prediction produced 498 parsed patterns and recovered 131 exact cyclic graphs. Parallel prediction produced 500 and recovered 75. It got more panel counts right (326 versus 283) but fewer whole ordered edge-count vectors (118 versus 137). Neither recovered one of the 111 target graphs outside the 10,000 training patterns. Novelty refers to the full graph including flips, with equivalence under panel relabeling and cyclic edge offsets. A graph outside this sample may still be attainable by the component library.

On those 111 images, supplying the true panel count kept the parallel model at two correct ordered vectors and zero exact graphs. Supplying every panel's edge count in source order raised its exact graph count to 14, compared with one for the serial model. The latter is constrained to emit delimiters at the prescribed positions and leave enough edges to close outstanding links. With these fixed slots, mean per-design partner F1 was 0.761 versus 0.217. The [paired difference](../reports/layout_control_contrasts_500.csv) was 0.544 with a 95% bootstrap interval of 0.500 to 0.587. Shifting images by one row with wraparound reduced the parallel score to 0.420. Here F1 checks fixed indices without flips. Geometric matching is a separate task. The lookup baseline returns the most frequent training pairing for a given ordered vector, breaking ties by first occurrence. Missing vectors count as failures. Only 23 of 111 ordered vectors occurred in training, rising to 48 when ignoring order.

[Once all partner addresses are supplied](../reports/slots_relations_500.csv), program supervision recovers 12,563 of 14,266 directed classes, compared with 11,823 using measured lengths. For gathers the ordering reverses (1,754 versus 1,861 of 2,592). The overall rate masks errors on the smaller classes.

## Predicting the layout independently

A separate 418,318-parameter network takes the same standardized image descriptors. A count classifier predicts the number of panels. A 128-unit GRU predicts each boundary length from the image embedding, the previous length, the position and the remaining count. Training minimizes the sum of count and non-padding length cross-entropy with teacher forcing. At inference we feed back each greedy prediction. All three frozen slot models receive the same proposed vector. This adds training cost to each pipeline. The comparison to the original parallel models is an intervention on the layout module, with no claim of equal compute.

Use the two studies' completed predictions. Keep their directory conventions and environment variables. The comparison reads reference geometry only after prediction digests are sealed. It checks the equality of the complete saved predictions wherever the new and original length vectors agree.

```bash
for part in pilot full; do
  a="$OUT/anonymous/$part"
  s="$OUT/slots/$part"
  l="$OUT/layout/$part"
  python -B scripts/train_layout.py "$FEATURES" "$a/data" "$s/fit" "$l/fit"
  python -B scripts/predict_layout.py "$FEATURES" "$a/data" "$s/fit" "$l/fit" "$l/pred"
  for flag in --first ""; do
    python -B scripts/compare_layout_control.py "$PAIR" "$REF" "$FEATURES" "$a/data" "$a/fit" "$a/pred" "$s/fit" "$s/pred" "$l/control" $flag
    python -B scripts/compare_layout.py "$PAIR" "$REF" "$a/data" "$s/pred" "$l/pred" "$l/check" $flag
  done
done
```

The [pilot](../reports/layout_greedy_pilot_32.csv) recovered no exact graph. On [500 development images](../reports/layout_greedy_500.csv), the shared planner recovered 141 ordered vectors. All came from the 407 with training support. For the program arm, matches increased from 75 to 85 exact graphs (14 gains and four losses), while the number of predicted ordered vectors outside training fell from 249 to 49. These counts refer to designs, including repeats. Among 111 unseen graphs the ordered count fell from two to one and exact matches stayed at zero. The same planner and plain head recovered 95 graphs overall. This experiment provides no evidence of a topology advantage for the program head.

## Does the right layout appear in the candidate list?

For each image retain the eight most likely panel counts. Run a separate width-eight beam of boundary lengths at each count. Score a sequence by adding the log probability of the count to those of the successive lengths, with no length normalization. The first eight proposals use the highest-ranked count. The pooled set has 64 candidates and need not include the greedy vector. The joint mode is the highest scoring sequence retained. At scoring time we discard candidates beyond the original event limit. All 32,000 development proposals were within it. We save the full list before reading reference layouts and check identical proposals on replay.

```bash
for part in pilot full; do
  a="$OUT/anonymous/$part"
  s="$OUT/slots/$part"
  l="$OUT/layout/$part"
  for flag in --first ""; do
    python -B scripts/beam_layout.py "$FEATURES" "$a/data" "$s/fit" "$l/fit" "$s/pred" "$l/pred" "$PAIR" "$REF" "$l/beam" $flag
  done
done
```

[Smoke run](../reports/layout_beam_pilot_32.csv) and [development run](../reports/layout_beam_500.csv). Counts below refer to images with at least one matching candidate. The last column intersects ordered matches with the 14 cases where the frozen program matcher recovers the exact graph given the correct ordered lengths. This diagnostic leaves out solutions in different panel orders. It checks neither geometry nor independent seam satisfaction.

| Selection | Ordered match of 500 | Ordered match of 111 unseen graphs | Ordered match of 88 unseen graphs with new layouts | Intersection of 14 |
|---|---:|---:|---:|---:|
| Greedy | 141 | 1 | 0 | 0 |
| Best retained by joint probability | 141 | 2 | 0 | 0 |
| Eight at the most likely count | 258 | 9 | 3 | 1 |
| All 64 | 351 | 21 | 10 | 4 |

The pool covers the panel count on 105 of 111 unseen graphs and the edge-count multiset on 27. Reordering alone cannot recover the missing 84 multisets within this pool. A reranker restricted to these candidates has little scope to recover unseen layouts. The next comparison should change the evidence or the way local candidates compose, while keeping the validation split and accounting for proposals that remain absent.
