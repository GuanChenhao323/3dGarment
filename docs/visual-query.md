# Visual evidence at each boundary action

The [bounded gather comparison](pair-readout.md#bounded-comparison-with-a-common-policy-for-ease) recovered no verified designs on 111 unseen graphs. Only five preliminary drawings had complete correspondence. Here we test whether the image-conditioned generator can recover the missing topology before applying any solver.

[SewFusion](https://arxiv.org/html/2609.23548v1) distinguishes autoregressive topology from panel-level continuous geometry and conditions the latter on generated topology during part of training. We study an earlier decision in the generator. Does each action benefit from a different spatial reading of the image? We keep the original generator's drawing head and do not implement or benchmark their flow model.

## Controls and inputs

Both new heads add a residual to the next-event logits of the [plain serial model](anonymous-pattern-study.md). The frozen recurrent state depends only on the image, previous events and current counts. During training these previous events come from the training drawing. At inference every event is generated. A zero residual must reproduce the archived actions exactly. We repeat that check after removing the hook. The decoder keeps the original grammar and 320-event limit.

Reshape the same standardized 1,440 entries into a 12 by 12 array. Append normalized x, y and their squares to each ten-channel cell. A shared MLP yields 16 key and 24 value channels. Use a linear query on a layer-normalized recurrent state with dot products scaled by 1/4. The **pooled** control reuses the first recurrent state for the query. The **query** model uses the current state. In both heads the action classifier receives the current state and the attention-weighted value. Each has 20,193 trainable parameters, matched initialization, AdamW, seed 1212, the original minibatches and 18 epochs on 10,000 training images. The pilot uses 128 training images and six epochs. We did not select epochs using development labels.

## Endpoints

The [topology table](../reports/visual_query_topology_summary_500.csv) and [complete drawing scores](../reports/visual_query_full_summary_500.csv) retain all inputs. Exact agreement compares cyclic contour incidence, pairing and flips up to panel renaming, order and cyclic rotation. Novel means absent from the training inventory. The independent geometric matcher determines complete correspondence. Failed generations receive zero for both IoU and stitch F1.

| Method | Parsed / 500 | Exact | Complete | Mean IoU | Stitch F1 | Exact / 111 unseen |
|---|---:|---:|---:|---:|---:|---:|
| Original | 496 | 129 | 141 | 0.6743 | 0.6631 | 1 |
| Pooled | 500 | 128 | 148 | 0.6897 | 0.6814 | 0 |
| Query | 499 | 127 | 146 | 0.6866 | 0.6799 | 0 |

For pooled versus original, [paired design bootstrap intervals](../reports/visual_query_full_contrasts_500.csv) were +0.00773 to +0.02324 for IoU and +0.00505 to +0.03214 for F1. The query head recovered the panel count on 44 unseen inputs compared with 33 for the original model, yet all three methods recovered the panel edge-count multiset on just three. Both new heads leave five complete correspondences on unseen graphs. The observed fidelity gains do not require per-step attention. The primary unseen topology endpoint gives no reason to switch to either head.

## How much error comes from subdivision?

[Structural diagnostics](../reports/visual_query_subdivision_500.csv) retain the original exact test and separately check simple panel connectivity, ignoring multiplicity and self seams. The free column contracts each cyclic run of adjacent unstitched edges to one edge. The coarse column also contracts consecutive seams to a distinct partner panel when the partner edges are consecutive in the order specified by the shared flip. Self seams remain separate. Neither relaxation preserves geometry or proves sewability.

Among the 111 unseen designs, 33, 34 and 44 had the correct panel count, but only 18, 18 and 20 had correct simple connectivity. Contracting free runs admitted 10, 10 and 12 exact reduced graphs respectively. Contracting sewn runs added none. Across all 500, the original generator had 212 correct free-run graphs compared with 129 exact graphs. This motivates testing free-run multiplicity directly. Even perfect relabeling of existing free runs cannot fix a missing panel or a wrong partner.

## Reproduction

Use the [anonymous data setup](anonymous-pattern-study.md) and the paired plain predictions from [the readout study](pair-readout.md). Run from the repository root, inside the server environment with a new output directory under home. Endpoints in these tables use only the development set.

```bash
for part in pilot full; do
  d="$OUT/anonymous/$part"
  u="$d/visual_query"
  args=("$FEATURES" "$d/data" "$d/fit" "$d/plain")
  python -B scripts/train_visual_query.py "${args[@]}" "$u/fit"
  python -B scripts/predict_visual_query.py "${args[@]}" "$d/plain_pred" "$u/fit" "$u/pred"
  base=("$PAIR" "$REF" "$d/pred" "$d/score" "$d/plain_pred")
  for mode in "" --full; do
    python -B scripts/score_visual_query.py "${base[@]}" "$d/plain_score" "$u/pred" "$u/score" $mode
  done
done
python -B scripts/audit_query_subdivision.py "${base[@]}" "$u/pred" "$u/score" "$u/subdivision/first" --first
python -B scripts/audit_query_subdivision.py "${base[@]}" "$u/pred" "$u/score" "$u/subdivision/all"
```

## Predicting counts of consecutive free edges

We reuse the original model's image-generated action sequences. Inside each panel we reduce each consecutive unstitched run to one token, padding the final run just enough to leave at least three boundary edges. When the cyclic start splits a run, its first and last pieces remain separate. Each valid action stream must reconstruct exactly when expanded using its original counts. The frozen backbone encodes this reduced stream. Concatenate its fused state at the first token of each free run with the preceding and following states, clamping the prior index at zero. A LayerNorm and two linear layers with an intermediate 96-unit SiLU predict the number of free edges. Training includes 113,684 runs, with counts from one to five. Both heads use identical initialization, 18 epochs and the same training batches.

The blind count head receives a zero standardized image at the encoder. It still receives structure generated from the actual image. The other count head uses the image directly. Both arms use the original image to redraw panels given the updated actions. We keep failed generations in the denominator and preserve the original draft if the edited sequence exceeds 320 actions. No overflows occurred. Replacing a count must preserve the reduced action sequence and the independent cyclic graph with free runs contracted.

```bash
for part in pilot full; do
  d="$OUT/anonymous/$part"
  w="$d/free_runs"
  python -B scripts/predict_free_runs.py "$FEATURES" "$d/data" "$d/fit" "$d/plain" "$d/plain_pred" "$w/pred"
  ctrl=("$PAIR" "$REF" "$d/pred" "$d/score" "$d/plain_pred" "$d/visual_query/score")
  for mode in "" --full; do
    python -B scripts/score_free_runs.py "${ctrl[@]}" "$w/pred" "$w/score" $mode
  done
done
args=("$PAIR" "$REF" "$d/pred" "$d/score" "$d/plain_pred" "$w/pred" "$w/score")
python -B scripts/audit_free_runs.py "${args[@]}" "$w/audit/first" --first
python -B scripts/audit_free_runs.py "${args[@]}" "$w/audit/all"
```

The [blind and image heads](../reports/free_run_full_summary_500.csv) changed 46 and 49 designs. The image head gained one exact graph and lost none. The blind head gained one and lost one. The image arm gained one complete correspondence. Its [paired IoU change](../reports/free_run_full_contrasts_500.csv) was 0.00034 (−0.00019 to 0.00088) and its F1 change was 0.00082 (−0.00045 to 0.00242). Neither head added a correct unseen topology.

### Reference-only test of attainable free-run counts

For each missed exact graph with a correct reduced graph, enumerate all choices of target root for one fixed root of each generated connected component. Traverse the cyclic successor first and the sewing partner second. Comparing the resulting transition tables checks edge order, partner identities and flips. Each successful alignment maps a generated free run to a reference multiplicity. A run admits one to five edges, or two to ten if it crosses the serialization boundary and has two independently predicted pieces. Count changed cyclic runs. Assign components using minimum total cost, then reconstruct the graph and recheck exact isomorphism. The largest reachable reference uses 164 actions including separators, within the 320-event budget. This test uses reference structure and measures an upper bound on topology only.

Of the 83 [eligible failures](../reports/free_run_witness_500.csv), 73 have a feasible count assignment. Twenty-one require a change to one cyclic run and 52 require at least two. All eight reachable failures on unseen designs require multiple changes. These counts do not establish that the needed edits are predictable from the input image. A useful next control is to compare simultaneous alternatives with independent predictions at the same candidate budget and evaluate both recall and selection without reference access.
