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
