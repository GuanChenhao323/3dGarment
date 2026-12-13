# Which generated panels can be assembled into the requested graph?

We revisit the 500 development images after [fragment voting](fragment-votes.md). The raw Plain beam has at most eight candidates and 15 empty searches. The old list used for scoring below is the union of this beam and its 64 Conditional proposals. This distinction matters because the old list always has a prediction. All searches use the same image features, and all scores of graph correctness use the independent development references after prediction. None of these trials uses the 2,000 reserved images.

## Separating rewiring from panel generation

Mark sewn positions on each cyclic boundary with ones and every other position with zeros. Take the smallest rotation of each word and keep its multiplicity. At fixed occupied positions, any exact reconstruction must match this multiset. Conversely, if it matches, a rotation and assignment of panels exists. A reference-aware procedure can then transfer all stitch partners and flips. This is a feasibility diagnostic. The actual decoder has no such assignment.

| Candidate source on 111 unseen graphs | Exact | Masks | Sizes | Degrees | Panel and stitch counts | Panel count |
|---|---:|---:|---:|---:|---:|---:|
| Plain first choice | 2 | 4 | 5 | 12 | 16 | 39 |
| Any Plain completion | 5 | 9 | 12 | 29 | 36 | 67 |
| Union of four guidance policies | 6 | 12 | 15 | 35 | 47 | 81 |
| Old list | 8 | 14 | 24 | 42 | 65 | 105 |

Each column permits its own candidate. Sizes count all edges per panel, degrees only the occupied ones. [Mixing panels](../reports/ring_capacity.csv) from the old list covers 54 target mask multisets if each mask type may occur up to its maximum multiplicity in any single candidate. That calculation ignores order and pending stitches. The decoder below constrains order and can repeat a mask beyond this diagnostic limit.

## A graph of transitions for one image

Each transition emits the complete observed action block for one panel including its terminator. It starts at a specific panel index. Typed also requires the ordered flip flags of pending stitches to agree. Count requires only their number. A closing action selects a pending edge by its relative address. Count can therefore create a different connection without changing the emitted panel. Both keep the existing limit of 320 actions.

We rank source sequences by mean log probability under the Detached decoder. Ignoring the order bit but retaining flips, we give each distinct sequence of zero-based rank r a weight of (1 + r/8)⁻². At each state we accumulate weight per distinct outgoing transition, retaining the highest-ranked source's full symbols. We normalize outgoing weights and sum negative log probabilities over paths. A backward dynamic program retains the best 64 plus the number of unique sources at every state. After filtering source sequences, overlength paths and paths without a stitch, we score up to 64 additional paths with Detached. The original path wins ties. Pruning precedes filtering, so fewer than 64 new paths can remain.

| List | Any exact / 500 | First exact / 500 | Any exact / 111 | First exact / 111 | Verified / 500 | Exact and verified / 500 |
|---|---:|---:|---:|---:|---:|---:|
| Old | 283 | 183 | 8 | 2 | 111 | 78 |
| Old plus Typed | 315 | 183 | 10 | 2 | 112 | 78 |
| Old plus Count | 306 | 183 | 9 | 2 | 112 | 78 |

The [topology audit](../reports/panel_path_topology.csv) checks every transition against its source list and reproduces the original choices. Its reachable column tests the normalized reference serialization against the transition graph before pruning. The matching graph can also occur in another serialization. The [drawing audit](../reports/panel_path_drawings.csv) reuses unchanged drawings and regenerates changed choices with Separate. Each variant changes 15 choices. Both gain one verified garment among 111 unseen graphs. The 93 unseen designs with nonmodal gathering still have no complete correspondence.

## Predicting structural similarity directly from an image

We fit three equally weighted groups of histogram features on the 10,000 training sequences.

1. Each panel contributes its cyclic binary word.
2. Each stitch contributes the two incident panel degrees, its flip flag and a self-stitch flag.
3. Each stitch also contributes the pair of binary words rotated to start at its endpoints, with the same two flags.

The two sides of each stitch are sorted. A descriptor repeated c times activates c threshold indicators. Dividing each group by the square root of three times its number of occurrences gives unit norm for the full vector. Its inner product measures normalized multiset overlap. A previously unseen descriptor contributes zero to the dot product and still counts in the normalization.

We compare rank-weighted voting over the nearest 32 training images with kernel ridge regression using exp(2 × (cosine − 1)) and diagonal regularization 0.1. Both predict an average or linear combination of structural features from the same standardized image representation. Ridge scores a candidate by the dot product with that prediction. Hybrid adds the native mean log probability with coefficient one. Identical scores prefer higher native probability. No coefficient is fitted on development outcomes.

| Scorer | Old exact | Old oriented | With Typed exact | With Typed oriented | Old oriented on 111 |
|---|---:|---:|---:|---:|---:|
| Native | 183 | 268 | 183 | 268 | 8 |
| Nearest 32 | 138 | 221 | 137 | 217 | 5 |
| Ridge | 160 | 262 | 163 | 266 | 11 |
| Hybrid | 169 | 279 | 171 | 277 | 17 |

The [paired choices](../reports/graph_kernel_choices.csv) show ten gains and one loss in oriented agreement for Hybrid on 111 unseen graphs. Only one net gain occurs on the 62 whose oriented order itself is unseen. On all 500 images Hybrid loses 35 exact choices and gains 21 on the old list.

## Which choice survives drawing?

After seeing the structural results, we tested an exploratory two-step choice on the old list. Order selects Hybrid's oriented graph, then uses the highest native score among candidates with that graph. This preserves stitch order and flips while permitting a different subdivision, panel serialization or both. We drew 218 distinct changed sequences with Separate. All 500 images contribute to each denominator.

| Choice | Oriented | Exact | Complete | T2 | Verified | Exact and verified | Panel IoU | Pair F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Native | 268 | 183 | 183 | 181 | 111 | 78 | .7170 | .7253 |
| Hybrid | 279 | 169 | 178 | 174 | 106 | 72 | .7252 | .7371 |
| Order | 279 | 184 | 184 | 177 | 111 | 77 | .7257 | .7370 |

The [whole-garment comparison](../reports/kernel_order_drawings.csv) shows three gains and three losses in verification for Order versus Native. The [paired estimates](../reports/kernel_order_pairs.csv) give mean changes of +.00870 IoU (95% percentile interval .00364 to .01397) and +.01174 F1 (.00082 to .02282). Differences use 10,000 bootstrap resamples of image pairs with seed 1212. The intervals describe these predictions and exclude variation across fits and repeated development decisions.

The [failure stages](../reports/kernel_order_stages.csv) separate two questions about the same 17 Order predictions with correct oriented graphs on 111 unseen designs.

* Structurally, one has a different free-run arrangement, 14 preserve the arrangement but subdivide the runs differently, and two have exact graphs.
* Under independent geometric matching, 14 lack full correspondence, including both exact graphs. One more fails the directed tolerance and two pass verification. Another two of the 111 pass verification without matching the oriented graph. On the 93 unseen nonmodal designs, 11 of the 12 oriented successes are incomplete and the last fails the directed test.

These are overlapping diagnoses. They cannot establish that free-run subdivision caused any specific matching error. Even on all 500 designs, 53 of 184 exact graphs fail full correspondence under Order. We keep Native for the relation study. A meaningful next intervention is to train panel geometry with the identity and signed length demand of adjacent seams while holding the generated sequence fixed. It must improve independent correspondence and preserve fidelity. Granting a graph-compatible reference assignment at inference would bypass this test.

## Related work and scope

[PatternGSL, section 3](https://arxiv.org/pdf/2606.24564) already generates explicit edge references in a free-form language. Our experiments must isolate the additional effect of executable length relations. [Learning Sewing Patterns via Latent Flow Matching of Implicit Fields](https://arxiv.org/abs/2601.17740) predicts seam endpoints as a field before estimating connections. This motivates measuring endpoint availability separately. [Learning-based Seam Correspondence Reconstruction](https://arxiv.org/abs/2607.21213) infers connectivity and detailed correspondences from existing panels. Its input differs from our generated boundaries, and its many-to-one relations exceed the current one-partner grammar. Our feasibility counts concern this grammar alone. Unseen graphs are relative to the training sample and do not establish coverage outside a component library.

## Reproduction

Use the [fragment vote environment](fragment-votes.md#reproduction). Set L to a fresh directory under the server home. Keep all per-image outputs there. The first pass fits the same estimator and saves only the first eight queries.

```bash
set -e
run_both() {
  "${py[@]}" "$@" --first
  "${py[@]}" "$@"
}
run_both scripts/audit_ring_capacity.py "$PAIR" "$REF" "$B/guided" "$B/structure" "$V/blind" "$V/topology" "$L/rings"
run_both scripts/predict_panel_paths.py "${args[@]:0:4}" "$A/full/fit" "$C/full" "$B/guided" "$V/blind" "$V/draw" "$L/propose"
run_both scripts/score_panel_paths.py "$PAIR" "$REF" "$B/guided" "$V/blind" "$V/draw" "$L/propose" "$V/grade" "$L/score"
run_both scripts/draw_panel_paths.py "${args[@]}" "$Rcv/full/fit" "$H/full" "$F/full" "$L/propose" "$V/draw" "$L/draw"
run_both scripts/grade_panel_paths.py "$PAIR" "$REF" "$L/draw" "$L/score" "$V/grade" "$L/grade"
run_both scripts/predict_graph_kernel.py "${args[@]:0:4}" "$B/guided" "$V/blind" "$V/draw" "$L/propose" "$L/kernel"
run_both scripts/score_graph_kernel.py "$PAIR" "$REF" "$B/guided" "$V/blind" "$V/draw" "$L/propose" "$L/kernel" "$L/score" "$L/choices"
run_both scripts/draw_kernel_orders.py "${args[@]}" "$Rcv/full/fit" "$H/full" "$F/full" "$B/guided" "$V/blind" "$L/kernel" "$V/draw" "$L/redraw"
run_both scripts/grade_kernel_orders.py "$PAIR" "$REF" "$L/redraw" "$L/choices" "$V/grade" "$L/recheck" --workers 3
run_both scripts/audit_kernel_orders.py "$PAIR" "$REF" "$L/redraw" "$L/recheck" "$L/audit"
python -B -m pytest -q -p no:cacheprovider tests/test_panel_paths.py tests/test_panel_path_tables.py
```
