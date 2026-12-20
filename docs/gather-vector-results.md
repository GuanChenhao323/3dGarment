# Does joint estimation improve gather instructions?

On 500 development inputs, a joint decision recovered 86 complete sewn programs. The same candidates and weights with marginal decisions also recovered 86. The archived Contour method recovered 87. Joint fixed two of Contour's errors and introduced three. Its paired change was −1 design with a 95% interval of −6 to +3. We stopped before solving, as specified in the [decision rule](gather-vector.md). This experiment addresses program recovery on frozen drawings. It does not measure geometric feasibility or establish the primary T2 result.

![Coverage and retrieval among eligible failures](../paper/gather_vectors.svg)

## Why combine contacts?

The [edit diagnostic](gather-edit-support.md) held all Shape types and directions and Contour ease amounts fixed. A single cyclic correspondence had to satisfy them simultaneously. This left 132 of the 500 Geometry outputs, including 87 complete successes. The remaining 45 failures all contained a nonmodal gather. In the [edit counts](../reports/groupedit_support.csv), 29 needed changes only on directed panel pairs with a single contact, three only on repeated contacts and 13 on both. Even allowing the most favorable assignment, 43 needed changes on at least two pairs. Pooling repeated contacts alone could add at most three designs.

Each directed panel pair in a training design supplied one multiplier and two summed arc lengths. We verified identical declarations for every one of 4,487 repeated pairs among 46,664 pairs and 55,096 training gathers. This grouping uses generated panel names. There is no guarantee of corresponding keys on unfamiliar panels. During prediction we used only the generated pairs, pre-solve measurements, frozen input image descriptors and the 10,000 training records.

## Decision and checks

A training neighbor containing every requested key contributes a box, one interval per key. At multiplier t and longest generated receiving arc L the interval extends from max(1.1, t − 3t/L) to t + 3t/L. A zero length imposes no restriction. The generated lengths are a proxy. Evaluation uses the actual target receiver and instruction for each contact.

Marginal maximizes the total accepted weight separately along each coordinate. Joint maximizes the weight of boxes containing one common vector. Any vector with positive coverage can move each coordinate to the largest lower endpoint among its covered observations without losing those observations. We enumerate lower endpoints recursively, prune when the remaining weight cannot improve the incumbent and sweep the last coordinate with closed endpoints. We keep the marginal vector on ties and search in ascending order otherwise, using a numerical tolerance of 1e-12 on normalized weights. Tests compare the optimizer with exhaustive search in one to four dimensions. The [protocol](gather-vector.md) specifies all weights and fallbacks.

Of 474 valid drawings, 317 had predicted gathers. Of these, 233 had at least ten common neighbors and 100 improved the training objective strictly. We retained all 26 invalid drawings in both program denominators. The final column counts fully correct directed pairs on the 132 eligible designs, maximizing the number under one consistent assignment. The nonmodal subset has at least one reference gather differing from 1.1 by more than 0.000001.

| Decision | Sewn / 500 | Full boundary / 500 | Nonmodal sewn / 303 | Pairs / 210 |
|---|---:|---:|---:|---:|
| Contour | 87 | 60 | 3 | 66 |
| Median | 88 | 61 | 4 | 69 |
| Image ridge | 88 | 61 | 4 | 72 |
| Independent pair lengths | 85 | 59 | 1 | 63 |
| Replace repeated groups only | 87 | 60 | 3 | 66 |
| Marginal | 86 | 60 | 2 | 61 |
| Joint | 86 | 60 | 2 | 60 |
| Joint, lengths only | 87 | 60 | 3 | 62 |
| Joint, image only | 89 | 62 | 5 | 69 |
| Joint, uniform | 88 | 60 | 4 | 64 |
| Joint, shifted image | 88 | 61 | 4 | 64 |

[All counts](../reports/vecpool_totals.csv) · [Paired design differences](../reports/vecpool_pairs.csv) · [Gate](../reports/vecpool_gate.csv)

The joint decision differed from Marginal on 33 of the 45 eligible failures. Relative to Marginal it gained and lost one program each across all 500, with an interval of −3 to +3. Adding length weights to the image weights lost three programs relative to Joint with image weights alone and gained none. Choosing the best arm after this comparison would use the same development data twice.

## Where were compatible values lost?

[Training support](../reports/vecpool_support.csv) was adequate for an individual lookup on all 45 failures. All had at least ten common training neighbors. In 15 cases no single neighbor's vector was compatible with the target under any consistent assignment. This is a limit on copying a training garment. Combining values can in principle reach additional vectors. Among the 30 with a compatible neighbor, Joint rescued two, other methods collectively rescued three further designs and all methods failed on 25. All 15 without a compatible neighbor also failed.

We [tested ranks](gather-retrieval.md) on the same 45 failures. A top-ten hit requires at least one training garment with acceptable multipliers for every group. Each query keeps its own candidates even when its image is changed. A random order would yield 6.47 expected hits. The correct image alone yielded 11 against 6.80 averaged over all 499 wrong images per design, a difference of 4.20 [0.39, 8.48]. This missed the five-design threshold. Including generated lengths gave 8 against 5.70, a difference of 2.30 [−0.50, 5.52]. We will not train another reranker on these descriptors.

Generated arc lengths alone yielded two hits. Substituting the corresponding reference arcs on both sides yielded 15 hits even for the worst eligible correspondence per design, a gain of 13 [7, 19]. The best correspondence yielded 25. We required compatibility under the very assignment that supplied the measurements. The worst assignment admitted a compatible training neighbor at any rank on just 20 designs. Reference lengths encode part of the answer by construction. The result motivates improving the geometric evidence available at generation time. It does not show that a model can predict these lengths from a single image.

[Rank counts](../reports/vecrank_summary.csv) · [Paired intervals](../reports/vecrank_pairs.csv). All intervals here are percentile intervals from 10,000 design resamples with seed 1212. These are exploratory comparisons on a repeatedly examined development set.

## Design implication

[Wang et al.](https://arxiv.org/html/2607.21213v1) use panel connectivity and local edge features to reconstruct stitch correspondences from panel geometry. [DressAgent](https://arxiv.org/html/2610.15582v1) compares simulated garments with the input using visual and measured evidence. Neither task establishes whether a generated free contour carries an accurate directed gather amount. A direct next test is to separate absolute sizing from the relative lengths of the two participating arcs, then predict only the component that changes instruction recovery. Keep generated geometry and pairing as the starting point. A target measurement can bound an intervention but cannot enter the deployable predictor.

## Reproduction

Start with the [calibration study](monotone-gathers-results.md#reproduction) and its original paths and environment. Keep private artifacts in the server account. On a fresh output tree with the prerequisites, run these stages in order. Each checks its pilot before accepting all records.

```bash
twice scripts/bound_gather_edits.py "$val" "$star"
twice scripts/fit_gather_vectors.py "$paired" "$star"
twice scripts/predict_gather_vectors.py "$paired" "${args[0]}" "$val" "$star"
twice scripts/grade_gather_vectors.py "$paired" "$val" "$addr" "$refs" "$star"
twice scripts/audit_gather_retrieval.py "$paired" "${args[0]}" "$val" "$star"
```

For existing archives compare the tables byte for byte and rebuild the plot.

```bash
nice -n19 "$py" -B scripts/bound_gather_edits.py "$val" "$star" --published
nice -n19 "$py" -B scripts/grade_gather_vectors.py "$paired" "$val" "$addr" "$refs" "$star" --published
nice -n19 "$py" -B scripts/audit_gather_retrieval.py "$paired" "${args[0]}" "$val" "$star" --published
"$py" -B scripts/plot_gather_vectors.py
"$py" -B -m pytest -q -p no:cacheprovider tests/test_gather_vectors.py
```
